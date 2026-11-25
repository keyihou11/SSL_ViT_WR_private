"""
Train an X-VLAD aggregation head on top of a FROZEN backbone, using the
foreground token features an earlier main_cmd.py run already extracted
(<features_run>/features_{train,test}/fg/<page_id>). The backbone never runs
here, so two backbones (e.g. baseline vs. SIGReg) can be compared under a
learned aggregator with everything else held fixed.

Hyperparameters default to Tim Raven's configs/main/icdar17_xvlad.yaml
(icdar17_xvlad_n4: d_model 256, 4 heads, 1 kept + 2 ghost clusters, ArcFace
s=64 m=0.2 + 10x soft-margin batch-hard triplet, 126 = 42 writers x 3 pages per
batch, AdamW wd 2e-2, cosine 2e-4 -> 1e-4). Epochs/warmup are our ICDAR17
adaptation (the paper only covers FormWR and HisFragIR20): 200 epochs x 4 passes
= 7,200 steps with 700 warmup -- the paper's 25k/4k warmups would swallow most
of training on 1,182 pages. What differs from his pipeline
is the input: frozen ViT foreground tokens instead of an end-to-end ResNet18 on
32px patches. Training subsamples tokens per page (augmentation; otherwise every
epoch sees identical inputs); evaluation uses all of a page's tokens and scores
with the same Retrieval code main_cmd.py uses.
"""
import argparse
import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from attmask import utils as attmask_utils
from misc.documentSet import DocumentSet
from gated_vlad import ArcFaceHead
from retrieval import Retrieval
from xvlad import XVLADHead


def get_args_parser():
    parser = argparse.ArgumentParser('X-VLAD head on frozen features', add_help=False)

    # data
    parser.add_argument('--features_run', type=str, required=True,
        help='Run dir holding features_train/fg and features_test/fg from main_cmd.py.')
    parser.add_argument('--train_images', type=str,
        default='/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary')
    parser.add_argument('--test_images', type=str,
        default='/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized')
    parser.add_argument('--label_authorid_stopchar', type=str, default='-')
    parser.add_argument('--output_dir', type=str, required=True)

    # head (icdar17_xvlad_n4)
    parser.add_argument('--d_model', default=256, type=int)
    parser.add_argument('--nhead', default=4, type=int)
    parser.add_argument('--xvlad_clusters', default=1, type=int)
    parser.add_argument('--xvlad_ghost_clusters', default=2, type=int)
    parser.add_argument('--dropout', default=0.3, type=float)
    parser.add_argument('--per_head_norm', default=False, type=attmask_utils.bool_flag,
        help='L2-normalize each head before concatenation (paper text) instead of only the '
             'concatenation (Tim\'s code, default). See xvlad.py.')

    # sampling
    parser.add_argument('--writers_per_batch', default=42, type=int,
        help='P; every page of each chosen writer goes in the batch (ICDAR17: 3).')
    parser.add_argument('--train_tokens_per_page', default=1024, type=int,
        help='Foreground tokens subsampled per page per step; pages with fewer use all.')

    # optimisation
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--repeat_per_epoch', default=4, type=int)
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--min_lr', default=1e-4, type=float,
        help='Final LR of the cosine; 1e-4 as in the paper (HisFragIR20) and Tim\'s base config.')
    parser.add_argument('--warmup_start_lr', default=1e-7, type=float)
    parser.add_argument('--warmup_steps', default=700, type=int)
    parser.add_argument('--weight_decay', default=2e-2, type=float)
    parser.add_argument('--arcface_scale', default=64.0, type=float)
    parser.add_argument('--arcface_margin', default=0.2, type=float)
    parser.add_argument('--arcface_weight', default=1.0, type=float)
    parser.add_argument('--triplet_weight', default=10.0, type=float)

    parser.add_argument('--eval_every', default=50, type=int,
        help='Monitoring only: the reported number is the final epoch, never the best one.')
    parser.add_argument('--eval_pca_dims', default=None, type=int,
        help='PCA-whitening dims for the final evaluation; defaults to the embedding dim.')
    parser.add_argument('--seed', default=0, type=int)
    return parser


def load_split(images, features_dir, args):
    """DocumentSet assigns page_id from a sorted listing, the same key FeatureExtraction
    wrote each page's tokens under."""
    docset = DocumentSet(images, d_patches=224, writer_id_sep=args.label_authorid_stopchar)
    feats = []
    for doc in docset.docs:
        path = os.path.join(features_dir, str(doc.page_id))
        if not os.path.isfile(path):
            raise FileNotFoundError(f'{path} missing for {doc.filename}')
        feats.append(torch.load(path, map_location='cpu').float())
    labels = torch.tensor([doc.writer_id for doc in docset.docs])
    return docset, feats, labels


def soft_margin_triplet_loss(embeddings, labels):
    """Batch-hard soft-margin triplet, as in Tim's loss_utils.batch_hard_triplet_soft_margin_loss."""
    embeddings = F.normalize(embeddings, dim=1)
    dist = torch.cdist(embeddings, embeddings, p=2)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    neg = ~same
    hardest_pos = dist.masked_fill(~pos, -float('inf')).max(dim=1).values
    hardest_neg = dist.masked_fill(~neg, float('inf')).min(dim=1).values
    valid = pos.any(dim=1) & neg.any(dim=1)
    return F.softplus(hardest_pos[valid] - hardest_neg[valid]).mean()


def lr_at(step, total_steps, args):
    if step < args.warmup_steps:
        return args.warmup_start_lr + (args.lr - args.warmup_start_lr) * step / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def batches_for_pass(writer_to_pages, args, rng):
    writers = rng.permutation(len(writer_to_pages))
    n_full = len(writers) // args.writers_per_batch
    for b in range(n_full):
        chosen = writers[b * args.writers_per_batch:(b + 1) * args.writers_per_batch]
        yield [p for w in chosen for p in writer_to_pages[w]]


def embed_pages(head, feats, pages, args, rng=None):
    """One forward per page (token counts differ and X-VLAD has no mask). With rng,
    subsample train_tokens_per_page tokens per page."""
    out = []
    for p in pages:
        tokens = feats[p]
        if rng is not None and tokens.shape[0] > args.train_tokens_per_page:
            idx = rng.choice(tokens.shape[0], args.train_tokens_per_page, replace=False)
            tokens = tokens[torch.from_numpy(idx).to(tokens.device)]
        out.append(head(tokens.cuda(non_blocking=True).unsqueeze(0)))
    return torch.cat(out)


@torch.no_grad()
def embed_all(head, feats):
    head.eval()
    embs = torch.cat([head(t.cuda(non_blocking=True).unsqueeze(0)).float().cpu() for t in feats])
    head.train()
    return embs


def main(args):
    attmask_utils.fix_random_seeds(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=out / 'results.log', level=logging.INFO, format='%(message)s')
    with (out / 'config.json').open('w') as f:
        f.write(json.dumps(vars(args), sort_keys=True, indent=2))
    print("\n".join("%s: %s" % (k, str(v)) for k, v in sorted(dict(vars(args)).items())))

    train_docset, train_feats, train_labels = load_split(
        args.train_images, os.path.join(args.features_run, 'features_train', 'fg'), args)
    test_docset, test_feats, test_labels = load_split(
        args.test_images, os.path.join(args.features_run, 'features_test', 'fg'), args)
    # Train tokens live on the GPU (~5 GB on ICDAR17) so steps don't re-copy them.
    train_feats = [t.cuda() for t in train_feats]
    num_classes = int(train_labels.max()) + 1
    writer_to_pages = [torch.nonzero(train_labels == w).flatten().tolist() for w in range(num_classes)]
    n_tokens = np.array([t.shape[0] for t in train_feats])
    print(f'{len(train_feats)} train pages / {num_classes} writers, {len(test_feats)} test pages; '
          f'train fg tokens/page median {int(np.median(n_tokens))}, min {n_tokens.min()}')

    in_dim = train_feats[0].shape[1]
    head = XVLADHead(in_dim, d_model=args.d_model, nhead=args.nhead,
                     num_clusters=args.xvlad_clusters, ghost_clusters=args.xvlad_ghost_clusters,
                     dropout=args.dropout, per_head_norm=args.per_head_norm).cuda()
    arcface = ArcFaceHead(head.out_dim, num_classes, s=args.arcface_scale, m=args.arcface_margin).cuda()
    optimizer = torch.optim.AdamW(list(head.parameters()) + list(arcface.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = args.repeat_per_epoch * (num_classes // args.writers_per_batch)
    total_steps = args.epochs * steps_per_epoch
    print(f'{steps_per_epoch} steps/epoch, {total_steps} total, {args.warmup_steps} warmup')

    rng = np.random.default_rng(args.seed)
    step = 0
    start = time.time()
    for epoch in range(args.epochs):
        sums = {'loss': 0.0, 'arcface': 0.0, 'triplet': 0.0}
        for _ in range(args.repeat_per_epoch):
            for pages in batches_for_pass(writer_to_pages, args, rng):
                for g in optimizer.param_groups:
                    g['lr'] = lr_at(step, total_steps, args)
                labels = train_labels[pages].cuda()
                emb = embed_pages(head, train_feats, pages, args, rng)
                arcface_loss = arcface(emb, labels)
                triplet_loss = soft_margin_triplet_loss(emb, labels)
                loss = args.arcface_weight * arcface_loss + args.triplet_weight * triplet_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                sums['loss'] += loss.item()
                sums['arcface'] += arcface_loss.item()
                sums['triplet'] += triplet_loss.item()
        stats = {k: v / steps_per_epoch for k, v in sums.items()}
        stats.update(epoch=epoch + 1, lr=optimizer.param_groups[0]['lr'],
                     elapsed_min=round((time.time() - start) / 60, 1))
        if (epoch + 1) % args.eval_every == 0 and epoch + 1 < args.epochs:
            top1, mAP = Retrieval.compute_top1_and_map(embed_all(head, test_feats), test_labels.tolist())
            stats.update(test_PrePCA_top1=float(top1), test_PrePCA_mAP=float(mAP))
        print(json.dumps(stats))
        with (out / 'log.txt').open('a') as f:
            f.write(json.dumps(stats) + '\n')

    torch.save({'head': head.state_dict(), 'arcface': arcface.state_dict(), 'args': vars(args)},
               out / 'checkpoint.pth')

    # Final evaluation through the same Retrieval.evaluate main_cmd.py uses (PrePCA, then
    # PCA-whitening fitted on the train split).
    for docset, feats in ((train_docset, train_feats), (test_docset, test_feats)):
        for doc, e in zip(docset.docs, embed_all(head, feats).numpy()):
            doc.encoding = e
    logging.info(f'Evaluating: fg_XVLAD ({args.features_run}, seed {args.seed})')
    Retrieval(rerank=True, dims=[args.eval_pca_dims or head.out_dim]).evaluate(train_docset, test_docset)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('X-VLAD head on frozen features', parents=[get_args_parser()])
    main(parser.parse_args())
