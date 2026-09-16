"""
Joint fine-tuning of the ViT backbone + a differentiable, gated VLAD
aggregator, supervised end-to-end with ArcFace + batch-hard triplet loss on
writer identity. Two curriculum stages (adapted to this repo's 224x224/
patch_size=16 granularity):
  - stage1 "patch-set pretraining": small sets of ink-dense windows per page.
  - stage2 "full-page fine-tuning": (capped) dense grid of windows per page.

Unlike the AttMask family in attmask/, this is a single network (backbone +
aggregator + ArcFace head), one optimizer, no teacher/EMA/DDP -- run directly
with `python train_supervised_aggregator.py ...` (no torchrun needed).
"""
import argparse
import json
import math
import os
import sys
import time
import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

import models_vit
from attmask import utils as attmask_utils
from misc.documentSet import DocumentSet
from misc.supervisedSampler import (
    WriterPageBagDataset, WriterPKBatchSampler, bag_collate_fn, build_writer_to_indices,
)
from keypoints import GridKeypoints, WhitenessFilter
from gated_vlad import GatedVLADAggregator, ArcFaceHead, batch_hard_triplet_loss
from retrieval import Retrieval


def get_args_parser():
    parser = argparse.ArgumentParser('Supervised ArcFace+Triplet aggregator fine-tuning', add_help=False)

    # data
    parser.add_argument('--train_images', type=str,
        default='/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary')
    parser.add_argument('--test_images', type=str,
        default='/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized')
    parser.add_argument('--label_authorid_stopchar', type=str, default='-',
        help="Separator character in image filenames before which everything is the writer "
             "ID (e.g. '-' for ICDAR17, '_' for BullingerDB).")
    parser.add_argument('--output_dir', default='.', type=str)

    # backbone
    parser.add_argument('--arch', default='vit_small', type=str)
    parser.add_argument('--patch_size', default=16, type=int)
    parser.add_argument('--extract_threshold_foreground', default=10, type=int,
        help='How many foreground (ink) pixels to consider a patch foreground.')
    parser.add_argument('--init_checkpoint', default=None, type=str,
        help='Pretrained SSL (AttMask/DINO) checkpoint to warm-start the backbone from. '
             'Required unless --load_from points at an existing run of this script.')
    parser.add_argument('--model_checkpoint_loadmode', default='dino', type=str, choices=['dino', 'swinv2', 'other'])
    parser.add_argument('--load_from', default=None, type=str,
        help='Resume from this script\'s own checkpoint (relative to --output_dir), if it exists.')

    # curriculum: stage 1 (patch-set pretraining)
    parser.add_argument('--stage1_grid_stride', default=112, type=int)
    parser.add_argument('--stage1_min_white_ratio', default=0.10, type=float,
        help='Minimum ink-pixel ratio for a stage-1 window to be kept (aggressive filter).')
    parser.add_argument('--stage1_num_samples', default=16, type=int, help='Windows sampled per page (M).')
    parser.add_argument('--stage1_writers_per_batch', default=32, type=int, help='P for stage 1.')
    parser.add_argument('--pages_per_writer', default=None, type=int,
        help='K: pages sampled per writer per epoch. None (default) uses ALL pages of each '
             'chosen writer, which is only safe when every writer has the same small page '
             'count (ICDAR17: 394 writers x 3). Required on skewed corpora like BullingerDB.')

    # curriculum: stage 2 (full-page fine-tuning)
    parser.add_argument('--stage2_grid_stride', default=224, type=int)
    parser.add_argument('--stage2_min_white_ratio', default=0.01, type=float,
        help='Minimum ink-pixel ratio for a stage-2 window to be kept (lenient filter, drops only blank cells).')
    parser.add_argument('--stage2_max_windows_per_page', default=48, type=int)
    parser.add_argument('--stage2_writers_per_batch', default=6, type=int, help='P for stage 2.')
    parser.add_argument('--stage2_start_epoch', default=10, type=int)

    parser.add_argument('--epochs', default=30, type=int)

    # aggregator
    parser.add_argument('--agg_num_clusters', default=64, type=int)
    parser.add_argument('--agg_top_k', default=5, type=int)
    parser.add_argument('--agg_alpha_init', default=10.0, type=float)
    parser.add_argument('--agg_proj_dim', default=384, type=int)
    parser.add_argument('--agg_use_gate', default=True, type=attmask_utils.bool_flag)
    parser.add_argument('--agg_gate_discard_modes', default=1, type=int)
    parser.add_argument('--agg_gate_init_bias', default=2.0, type=float)
    parser.add_argument('--agg_gate_keep_floor_ratio', default=0.5, type=float,
        help='Convex-mixture floor with "always mostly keep" -- proven anti-collapse guard, '
             'ported from ClusterWiseVICRegLoss\'s cluster_vicreg_learnable_ratio.')
    parser.add_argument('--agg_gate_lr_scale', default=1.0, type=float)
    parser.add_argument('--agg_kmeans_init_samples', default=50000, type=int,
        help='Foreground tokens sampled from the starting backbone to seed cluster centers via MiniBatchKMeans.')

    # losses
    parser.add_argument('--arcface_scale', default=30.0, type=float)
    parser.add_argument('--arcface_margin', default=0.30, type=float)
    parser.add_argument('--arcface_lr_scale', default=1.0, type=float)
    parser.add_argument('--arcface_weight', default=1.0, type=float,
        help='Set to 0.0 to disable ArcFace and train with batch-hard triplet only.')
    parser.add_argument('--triplet_margin', default=0.30, type=float)
    parser.add_argument('--triplet_weight', default=1.0, type=float,
        help='Set to 0.0 to disable triplet and train with ArcFace only.')

    # optim
    parser.add_argument('--optimizer', default='adamw', type=str, choices=['adamw', 'sgd'])
    parser.add_argument('--lr', default=1e-5, type=float, help='Peak LR for the backbone (fine-tuning, so kept low).')
    parser.add_argument('--min_lr', default=1e-6, type=float)
    parser.add_argument('--weight_decay', default=0.04, type=float)
    parser.add_argument('--weight_decay_end', default=0.1, type=float)
    parser.add_argument('--warmup_epochs', default=2, type=int)
    parser.add_argument('--use_fp16', default=True, type=attmask_utils.bool_flag)
    parser.add_argument('--clip_grad', default=3.0, type=float)

    # memory
    parser.add_argument('--vit_forward_chunk_size', default=128, type=int,
        help='Bounds peak memory of a single backbone forward call; does not reduce total '
             'retained activation memory across the P*K batch (triplet mining needs the whole batch).')
    parser.add_argument('--use_grad_checkpoint', default=False, type=attmask_utils.bool_flag,
        help='Gradient-checkpoint the ViT backbone blocks (trades recompute for activation '
             'memory) -- use if OOM persists after tuning P / window caps.')

    # bookkeeping / eval
    parser.add_argument('--eval_every', default=5, type=int)
    parser.add_argument('--eval_grid_stride', default=56, type=int)
    parser.add_argument('--eval_min_white_ratio', default=0.01, type=float)
    parser.add_argument('--eval_max_windows_per_page', default=256, type=int)
    parser.add_argument('--eval_batch_pages', default=4, type=int)
    parser.add_argument('--saveckp_freq', default=5, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--seed', default=0, type=int)
    return parser


def precompute_curriculum_keypoints(document_set, args):
    """Precompute stage1/stage2 keypoint sets once per Document (pixels-only,
    independent of model weights). Falls back to the unfiltered grid if the
    ink-density filter drops every keypoint on an unusually sparse page."""
    GridKeypoints(d_patches=224, d_stride=args.stage1_grid_stride)(document_set)
    raw_grid1 = {name: list(doc.keypoints) for name, doc in document_set}
    WhitenessFilter(d_patches=224, r_white=args.stage1_min_white_ratio)(document_set)
    for name, doc in document_set:
        doc.stage1_keypoints = doc.keypoints if len(doc.keypoints) > 0 else raw_grid1[name]

    GridKeypoints(d_patches=224, d_stride=args.stage2_grid_stride)(document_set)
    raw_grid2 = {name: list(doc.keypoints) for name, doc in document_set}
    WhitenessFilter(d_patches=224, r_white=args.stage2_min_white_ratio)(document_set)
    for name, doc in document_set:
        doc.stage2_keypoints = doc.keypoints if len(doc.keypoints) > 0 else raw_grid2[name]


def precompute_eval_keypoints(document_set, args):
    GridKeypoints(d_patches=224, d_stride=args.eval_grid_stride)(document_set)
    raw_grid = {name: list(doc.keypoints) for name, doc in document_set}
    WhitenessFilter(d_patches=224, r_white=args.eval_min_white_ratio)(document_set)
    for name, doc in document_set:
        doc.eval_keypoints = doc.keypoints if len(doc.keypoints) > 0 else raw_grid[name]


def forward_batch(model, aggregator, bags, args, fp16_scaler):
    """bags: list of [N_i, 3, 224, 224] tensors (variable N). Returns [B, proj_dim] embeddings."""
    sizes = [b.shape[0] for b in bags]
    windows = torch.cat(bags, dim=0).cuda(non_blocking=True)
    with torch.cuda.amp.autocast(fp16_scaler is not None):
        fg_tokens_chunks, fg_masks_chunks = [], []
        for chunk in windows.split(args.vit_forward_chunk_size):
            x, f = model.forward_features_all(chunk, return_foreground=True,
                                               use_checkpoint=args.use_grad_checkpoint)
            fg_tokens_chunks.append(x[:, 1:])
            fg_masks_chunks.append(f)
        fg_tokens = torch.cat(fg_tokens_chunks, dim=0)
        fg_masks = torch.cat(fg_masks_chunks, dim=0)

        embeddings = []
        offset = 0
        for n in sizes:
            page_tokens = fg_tokens[offset:offset + n]
            page_mask = fg_masks[offset:offset + n]
            offset += n
            flat = page_tokens[page_mask]
            if flat.shape[0] == 0:
                # degenerate: no window in this bag had any foreground token
                flat = page_tokens.reshape(-1, page_tokens.shape[-1])
            emb, _ = aggregator(flat.float())
            embeddings.append(emb)
        return torch.stack(embeddings)


@torch.no_grad()
def init_centroids_kmeans(model, aggregator, train_docset, args):
    from sklearn.cluster import MiniBatchKMeans
    model.eval()
    init_dataset = WriterPageBagDataset(
        train_docset, mode='stage1',
        stage1_num_samples=args.stage1_num_samples,
        stage2_max_windows=args.stage2_max_windows_per_page,
    )
    loader = DataLoader(init_dataset, batch_size=1, shuffle=True,
                         collate_fn=bag_collate_fn, num_workers=args.num_workers)
    pool, total = [], 0
    for bags, _, _ in loader:
        windows = bags[0].cuda(non_blocking=True)
        for chunk in windows.split(args.vit_forward_chunk_size):
            x, f = model.forward_features_all(chunk, return_foreground=True)
            tokens = x[:, 1:][f]
            if tokens.shape[0] > 0:
                pool.append(tokens.float().cpu())
                total += tokens.shape[0]
        if total >= args.agg_kmeans_init_samples:
            break
    tokens = torch.cat(pool)[:args.agg_kmeans_init_samples].numpy()
    print(f'Fitting MiniBatchKMeans on {tokens.shape[0]} tokens for {aggregator.num_clusters} clusters...')
    km = MiniBatchKMeans(n_clusters=aggregator.num_clusters, n_init=1, random_state=args.seed).fit(tokens)
    aggregator.init_centroids(torch.from_numpy(km.cluster_centers_).float())
    model.train()


@torch.no_grad()
def eval_writer_retrieval(model, aggregator, eval_dataset, args, log_as):
    model.eval()
    aggregator.eval()
    loader = DataLoader(eval_dataset, batch_size=args.eval_batch_pages,
                         collate_fn=bag_collate_fn, num_workers=args.num_workers)
    embs, wids = [], []
    for bags, writer_ids, _ in loader:
        embs.append(forward_batch(model, aggregator, bags, args, fp16_scaler=None).float().cpu())
        wids.append(writer_ids)
    embs = torch.cat(embs)
    wids = torch.cat(wids)
    top1, mAP = Retrieval.compute_top1_and_map(embs, wids)
    model.train()
    aggregator.train()
    return {f'{log_as}_Top1': top1.item(), f'{log_as}_mAP': mAP.item()}


def build_stage_loader(train_docset, writer_to_indices, stage, args, epoch):
    if stage == 'stage1':
        dataset = WriterPageBagDataset(train_docset, mode='stage1',
                                        stage1_num_samples=args.stage1_num_samples,
                                        stage2_max_windows=args.stage2_max_windows_per_page)
        P = args.stage1_writers_per_batch
    else:
        dataset = WriterPageBagDataset(train_docset, mode='stage2',
                                        stage1_num_samples=args.stage1_num_samples,
                                        stage2_max_windows=args.stage2_max_windows_per_page)
        P = args.stage2_writers_per_batch
    sampler = WriterPKBatchSampler(writer_to_indices, P, seed=args.seed,
                                   pages_per_writer=args.pages_per_writer)
    sampler.set_epoch(epoch)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=bag_collate_fn,
                         num_workers=args.num_workers, pin_memory=True)
    return loader


def main(args):
    attmask_utils.fix_random_seeds(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print("\n".join("%s: %s" % (k, str(v)) for k, v in sorted(dict(vars(args)).items())))

    print('Building train DocumentSet...')
    train_docset = DocumentSet(args.train_images, transforms=ToTensor(), d_patches=224,
                                writer_id_sep=args.label_authorid_stopchar)
    precompute_curriculum_keypoints(train_docset, args)
    precompute_eval_keypoints(train_docset, args)
    writer_to_indices = build_writer_to_indices(train_docset)
    num_classes = len(writer_to_indices)
    print(f'{len(train_docset)} training pages, {num_classes} writers.')

    print('Building test DocumentSet...')
    test_docset = DocumentSet(args.test_images, transforms=ToTensor(), d_patches=224,
                               writer_id_sep=args.label_authorid_stopchar)
    precompute_eval_keypoints(test_docset, args)

    eval_train_dataset = WriterPageBagDataset(train_docset, mode='eval',
                                               stage1_num_samples=0,
                                               stage2_max_windows=args.eval_max_windows_per_page)
    eval_test_dataset = WriterPageBagDataset(test_docset, mode='eval',
                                              stage1_num_samples=0,
                                              stage2_max_windows=args.eval_max_windows_per_page)

    model = models_vit.__dict__[args.arch](
        patch_size=args.patch_size, global_pool=False, num_classes=0,
        n_fg=args.extract_threshold_foreground,
    ).cuda()
    embed_dim = model.num_features

    load_from_path = os.path.join(args.output_dir, args.load_from) if args.load_from else None
    resuming = load_from_path is not None and os.path.isfile(load_from_path)

    if not resuming:
        assert args.init_checkpoint is not None, 'Must supply --init_checkpoint when not resuming.'
        ckpt = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        ckpt_model = ckpt['teacher'] if args.model_checkpoint_loadmode in ('dino', 'swinv2') else ckpt['model']
        ckpt_model = {k.replace('module.', '').replace('backbone.', ''): v for k, v in ckpt_model.items()}
        msg = model.load_state_dict(ckpt_model, strict=False)
        print('Loaded init checkpoint:', msg)
    model.train()

    aggregator = GatedVLADAggregator(
        dim=embed_dim, num_clusters=args.agg_num_clusters, top_k=args.agg_top_k,
        alpha_init=args.agg_alpha_init, use_gate=args.agg_use_gate,
        gate_discard_modes=args.agg_gate_discard_modes, gate_init_bias=args.agg_gate_init_bias,
        gate_keep_floor_ratio=args.agg_gate_keep_floor_ratio, proj_dim=args.agg_proj_dim,
    ).cuda()
    arcface_head = ArcFaceHead(args.agg_proj_dim, num_classes,
                                s=args.arcface_scale, m=args.arcface_margin).cuda()

    if not resuming:
        init_centroids_kmeans(model, aggregator, train_docset, args)

    params_groups = attmask_utils.get_params_groups(model)
    params_groups.append({'params': [aggregator.centroids], 'weight_decay': 0.0})
    params_groups.append({'params': [aggregator.log_alpha], 'weight_decay': 0.0})
    params_groups.append({'params': list(aggregator.proj.parameters())})
    if args.agg_use_gate:
        params_groups.append({
            'params': list(aggregator.gate.parameters()),
            'weight_decay': 0.0,
            'lr_scale': float(args.agg_gate_lr_scale),
        })
    params_groups.append({
        'params': list(arcface_head.parameters()),
        'weight_decay': 0.0,
        'lr_scale': float(args.arcface_lr_scale),
    })

    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(params_groups, lr=args.lr)
    else:
        optimizer = torch.optim.SGD(params_groups, lr=args.lr, momentum=0.9)
    fp16_scaler = torch.cuda.amp.GradScaler() if args.use_fp16 else None

    # Epoch-granularity schedule: iterations/epoch changes at the stage1->stage2
    # boundary (different P), so a per-iteration schedule would need stitching
    # two differently-sized pieces for no real benefit at this scale.
    lr_schedule = attmask_utils.cosine_scheduler(args.lr, args.min_lr, args.epochs,
                                                  niter_per_ep=1, warmup_epochs=args.warmup_epochs)
    wd_schedule = attmask_utils.cosine_scheduler(args.weight_decay, args.weight_decay_end,
                                                  args.epochs, niter_per_ep=1)

    to_restore = {'epoch': 0}
    if resuming:
        attmask_utils.restart_from_checkpoint(
            load_from_path, run_variables=to_restore,
            model=model, aggregator=aggregator, arcface_head=arcface_head,
            optimizer=optimizer, fp16_scaler=fp16_scaler,
        )
    start_epoch = to_restore['epoch']

    with (Path(args.output_dir) / 'config.json').open('w') as f:
        f.write(json.dumps(vars(args), sort_keys=True, indent=2))

    current_stage = None
    data_loader_train = None
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        stage = 'stage1' if epoch < args.stage2_start_epoch else 'stage2'
        if stage != current_stage:
            current_stage = stage
            print(f'Epoch {epoch}: switching to {stage}')
        data_loader_train = build_stage_loader(train_docset, writer_to_indices, stage, args, epoch)

        for i, param_group in enumerate(optimizer.param_groups):
            param_group['lr'] = lr_schedule[epoch] * param_group.get('lr_scale', 1.0)
            if i == 0:
                param_group['weight_decay'] = wd_schedule[epoch]

        metric_logger = attmask_utils.MetricLogger(delimiter='  ')
        header = f'Epoch: [{epoch}/{args.epochs}] ({stage})'
        for bags, writer_ids, _ in metric_logger.log_every(data_loader_train, 5, header):
            writer_ids = writer_ids.cuda(non_blocking=True)
            with torch.cuda.amp.autocast(fp16_scaler is not None):
                embeddings = forward_batch(model, aggregator, bags, args, fp16_scaler)
                arcface_loss = arcface_head(embeddings, writer_ids)
                triplet_loss = batch_hard_triplet_loss(
                    F.normalize(embeddings.float(), p=2, dim=1), writer_ids, margin=args.triplet_margin)
                loss = args.arcface_weight * arcface_loss + args.triplet_weight * triplet_loss

            if not math.isfinite(loss.item()):
                print(f'Loss is {loss.item()}, stopping training.')
                sys.exit(1)

            optimizer.zero_grad()
            if fp16_scaler is None:
                loss.backward()
                if args.clip_grad:
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()) + list(aggregator.parameters()) + list(arcface_head.parameters()),
                        args.clip_grad)
                optimizer.step()
            else:
                fp16_scaler.scale(loss).backward()
                if args.clip_grad:
                    fp16_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()) + list(aggregator.parameters()) + list(arcface_head.parameters()),
                        args.clip_grad)
                fp16_scaler.step(optimizer)
                fp16_scaler.update()

            metric_logger.update(loss=loss.item(), arcface=arcface_loss.item(), triplet=triplet_loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]['lr'])

        print('Averaged stats:', metric_logger)
        train_stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

        save_dict = {
            'model': model.state_dict(),
            'aggregator': aggregator.state_dict(),
            'arcface_head': arcface_head.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1,
            'args': args,
        }
        if fp16_scaler is not None:
            save_dict['fp16_scaler'] = fp16_scaler.state_dict()
        attmask_utils.save_on_master(save_dict, os.path.join(args.output_dir, 'checkpoint.pth'))
        if args.saveckp_freq and epoch and epoch % args.saveckp_freq == 0:
            attmask_utils.save_on_master(save_dict, os.path.join(args.output_dir, f'checkpoint{epoch:04}.pth'))

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch}
        if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
            log_stats.update(eval_writer_retrieval(model, aggregator, eval_train_dataset, args, 'train'))
            log_stats.update(eval_writer_retrieval(model, aggregator, eval_test_dataset, args, 'test'))
            print(log_stats)

        with (Path(args.output_dir) / 'log.txt').open('a') as f:
            f.write(json.dumps(log_stats) + '\n')

    total_time = time.time() - start_time
    print('Training time', str(datetime.timedelta(seconds=int(total_time))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Supervised ArcFace+Triplet aggregator fine-tuning', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
