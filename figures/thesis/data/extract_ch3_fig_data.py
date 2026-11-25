"""Data for two Chapter-3 figures (run on a GPU node via sbatch).

(A) fig_cluster_weights (Sec. 3.5.5): per-cluster statistics of the learnable-weighting Cluster-VICReg
    run (job 3920768, final checkpoint): how often cluster k is valid (Eq. 3.50), its mean invariance
    loss L_inv,k (Eq. 3.59) and the applied weight w_k (Eq. 3.55), replaying the training-time loss
    on fresh augmented batches with the trained student and centroids.
(B) fig_local_mnn (Sec. 3.4.2): real mutual-nearest-neighbour matches (Eqs. 3.12-3.13) between the two
    global crops of training windows, with the stride-128 baseline checkpoint, plus batch statistics.

Augmentation, foreground threshold, LayerNorm and the top-32 match cap follow
attmask/main_attmask_cluster_vicreg.py(.orig) exactly.
"""
import os, sys, importlib.util
import numpy as np
import torch
import torch.nn.functional as F

REPO = "/home/hpc/b292dc/b292dc24/SSL_ViT_WR"
sys.path.insert(0, os.path.join(REPO, "attmask"))
spec = importlib.util.spec_from_file_location("cvr", os.path.join(REPO, "attmask/main_attmask_cluster_vicreg.py.orig"),
                                              loader=importlib.machinery.SourceFileLoader(
                                                  "cvr", os.path.join(REPO, "attmask/main_attmask_cluster_vicreg.py.orig")))
cvr = importlib.util.module_from_spec(spec); spec.loader.exec_module(cvr)
import models
from docloader import icdar2017patcher

OUT = os.path.join(REPO, "figures/thesis/data")
LEARN = "/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_clusterinv_learnable_globalstat_vicreg_vitsmall_e100_bs128_lam001_k100_top5/checkpoint.pth"
BASE = "/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_control_vitsmall_e100_bs128/checkpoint.pth"
dev = "cuda"
torch.manual_seed(0); np.random.seed(0)


def backbone_from(ck):
    m = models.vit_small(patch_size=16, return_all_tokens=True, num_class_tokens=1)
    sd = {k[len("module.backbone."):]: v for k, v in ck["student"].items() if k.startswith("module.backbone.")}
    print(m.load_state_dict(sd, strict=False))
    return m.to(dev).eval()


def loader(args, n_batches, seed):
    ds = icdar2017patcher(args.data_path, window_size=args.window_size, overlap=args.overlap,
                          at_least_white=args.at_least_white,
                          transform=cvr.DataAugmentationMorph(args.global_crops_scale, args.local_crops_scale,
                                                               0, patch_size=16, drop_rate=0))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[: n_batches * args.batch_size_per_gpu].tolist()
    sub = torch.utils.data.Subset(ds, idx)
    return torch.utils.data.DataLoader(sub, batch_size=args.batch_size_per_gpu, num_workers=8, drop_last=True)


def tokens_and_fg(bb, crops, args):
    imgs = [c.to(dev, non_blocking=True) for c in crops[:2]]
    with torch.no_grad():
        tok = bb(torch.cat(imgs), return_attention=False)
    thr = 1.0 / 256
    fg = torch.cat([F.avg_pool2d(im, 16, 16).mean(1).flatten(1) >= thr for im in imgs])
    return tok, fg, imgs


# ---------------- (A) cluster weights ----------------
ck = torch.load(LEARN, map_location="cpu", weights_only=False)
args = ck["args"]
bb = backbone_from(ck)
cvl = cvr.ClusterWiseVICRegLoss(384, args).to(dev)
print(cvl.load_state_dict(ck["cluster_vicreg_loss"]))
K = cvl.n_clusters
valid_steps = np.zeros(K); samples = np.zeros(K); inv_sum = np.zeros(K); w_sum = np.zeros(K)
n_steps = 0; M_list = []
for crops, *_ in loader(args, 40, seed=1):
    tok, fg, _ = tokens_and_fg(bb, crops, args)
    with torch.no_grad():
        pt = F.layer_norm(tok[:, 1:].float(), (384,))
        fgm = fg.clone(); fgm[fgm.sum(1) == 0] = True
        (t1, t2), (m1, m2) = pt.chunk(2), fgm.chunk(2)
        r1, a1 = cvl._cluster_residuals(t1, m1); r2, a2 = cvl._cluster_residuals(t2, m2)
        valid = a1 & a2
        vc = torch.nonzero(valid.sum(0) > 1).flatten()
        if vc.numel() == 0:
            continue
        invs = []
        for k in vc:
            sm = valid[:, k]
            z1 = F.layer_norm(r1[sm, k], (384,)); z2 = F.layer_norm(r2[sm, k], (384,))
            invs.append(F.mse_loss(z1, z2).item())
            samples[k] += sm.sum().item()
        lw = torch.softmax(cvl.cluster_weight_logits[vc] / cvl.weight_temperature, 0)
        w = (1 - cvl.learnable_ratio) / vc.numel() + cvl.learnable_ratio * lw
        vcn = vc.cpu().numpy()
        valid_steps[vcn] += 1; inv_sum[vcn] += np.array(invs); w_sum[vcn] += w.cpu().numpy()
        n_steps += 1; M_list.append(vc.numel())
logits = ck["cluster_vicreg_loss"]["cluster_weight_logits"].float().numpy()
logit_hist = {}
for e in range(10, 100, 10):
    c = torch.load(LEARN.replace("checkpoint.pth", f"checkpoint{e:04d}.pth"), map_location="cpu", weights_only=False)
    logit_hist[e] = c["cluster_vicreg_loss"]["cluster_weight_logits"].float().numpy()
logit_hist[100] = logits
np.savez(os.path.join(OUT, "cluster_weights.npz"), valid_steps=valid_steps, samples=samples, inv_sum=inv_sum,
         w_sum=w_sum, n_steps=n_steps, M=np.array(M_list), logits=logits,
         logit_epochs=np.array(sorted(logit_hist)), logit_hist=np.stack([logit_hist[e] for e in sorted(logit_hist)]))
top = int(np.argmax(logits))
print("steps", n_steps, "mean M", np.mean(M_list), "argmax logit", top,
      "freq", valid_steps[top] / n_steps, "inv", inv_sum[top] / max(valid_steps[top], 1))
del bb, cvl; torch.cuda.empty_cache()

# ---------------- (B) mutual nearest neighbours ----------------
ckb = torch.load(BASE, map_location="cpu", weights_only=False)
argsb = ckb["args"]
bb = backbone_from(ckb)
stats = dict(n1=[], n2=[], mnn=[], sel=[])
example = None
for bi, (crops, *_) in enumerate(loader(argsb, 8, seed=2)):
    tok, fg, imgs = tokens_and_fg(bb, crops, argsb)
    pt = tok[:, 1:].float()
    (t1, t2), (m1, m2) = pt.chunk(2), fg.chunk(2)
    n1 = F.normalize(t1, dim=-1); n2 = F.normalize(t2, dim=-1)
    sim = torch.bmm(n1, n2.transpose(1, 2))
    sim.masked_fill_(~(m1.unsqueeze(2) & m2.unsqueeze(1)), -torch.inf)
    nn12 = sim.argmax(2); nn21 = sim.argmax(1)
    rows = torch.arange(196, device=dev).expand(t1.shape[0], -1)
    sc = sim.gather(2, nn12.unsqueeze(2)).squeeze(2)
    mnn = m1 & m2.gather(1, nn12) & (nn21.gather(1, nn12) == rows) & torch.isfinite(sc)
    ranked = sc.masked_fill(~mnn, -torch.inf)
    top_s, top_r = torch.topk(ranked, 32, dim=1)
    sel_valid = torch.isfinite(top_s)
    stats["n1"] += m1.sum(1).tolist(); stats["n2"] += m2.sum(1).tolist()
    stats["mnn"] += mnn.sum(1).tolist(); stats["sel"] += sel_valid.sum(1).tolist()
    if example is None:
        # a window with plenty of ink in both crops and a typical match count
        score = (m1.sum(1) > 120) & (m2.sum(1) > 120)
        cand = torch.nonzero(score).flatten()
        if cand.numel():
            b = cand[0].item()
            example = dict(img1=imgs[0][b].mean(0).cpu().numpy(), img2=imgs[1][b].mean(0).cpu().numpy(),
                           fg1=m1[b].cpu().numpy(), fg2=m2[b].cpu().numpy(),
                           mnn_rows=torch.nonzero(mnn[b]).flatten().cpu().numpy(),
                           mnn_cols=nn12[b][mnn[b]].cpu().numpy(), mnn_scores=sc[b][mnn[b]].cpu().numpy(),
                           sel_rows=top_r[b][sel_valid[b]].cpu().numpy(),
                           sel_cols=nn12[b].gather(0, top_r[b][sel_valid[b]]).cpu().numpy())
np.savez(os.path.join(OUT, "local_mnn.npz"), **example, **{k: np.array(v) for k, v in stats.items()})
print({k: float(np.mean(v)) for k, v in stats.items()})
print("example: N1", example["fg1"].sum(), "N2", example["fg2"].sum(), "MNN", len(example["mnn_rows"]),
      "selected", len(example["sel_rows"]))
