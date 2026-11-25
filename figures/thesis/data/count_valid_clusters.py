"""How many of the K=100 online Cluster-VICReg centroids are actually used, per run and epoch.

Replays the training-time assignment (LayerNorm'd unmasked student tokens, FG >= 1 ink px, top-5 nearest
centroids, softmax(-alpha d^2), active if mass >= min_mass) on 20 fresh augmented batches of 128 windows.
A cluster is 'valid' in a step if it is active in both crops of more than one page (code: valid.sum(0) > 1).
"""
import os, sys, importlib.util, importlib.machinery
import numpy as np, torch, torch.nn.functional as F

REPO = "/home/hpc/b292dc/b292dc24/SSL_ViT_WR"
sys.path.insert(0, os.path.join(REPO, "attmask"))
src = os.path.join(REPO, "attmask/main_attmask_cluster_vicreg.py.orig")
spec = importlib.util.spec_from_file_location("cvr", src, loader=importlib.machinery.SourceFileLoader("cvr", src))
cvr = importlib.util.module_from_spec(spec); spec.loader.exec_module(cvr)
import models
from docloader import icdar2017patcher

O = "/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/"
RUNS = {"mixed": "attmask_clustervicreg_vitsmall_e100_bs128_lam001_k100_top5",
        "fully cluster-wise": "attmask_cluster_independent_vicreg_vitsmall_e100_bs128_lam001_k100_top5",
        "hybrid": "attmask_clusterinv_globalstat_vicreg_vitsmall_e100_bs128_lam001_k100_top5",
        "learnable weighting": "attmask_clusterinv_learnable_globalstat_vicreg_vitsmall_e100_bs128_lam001_k100_top5"}
dev = "cuda"

ck0 = torch.load(O + RUNS["mixed"] + "/checkpoint.pth", map_location="cpu", weights_only=False)
a = ck0["args"]
ds = icdar2017patcher(a.data_path, window_size=a.window_size, overlap=a.overlap, at_least_white=a.at_least_white,
                      transform=cvr.DataAugmentationMorph(a.global_crops_scale, a.local_crops_scale, 0,
                                                           patch_size=16, drop_rate=0))
idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(3))[:20 * 128].tolist()
batches = []
for crops, *_ in torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=128, num_workers=8):
    batches.append([c.clone() for c in crops[:2]])

rows = []
for name, d in RUNS.items():
    for tag in ["checkpoint0010.pth", "checkpoint0050.pth", "checkpoint.pth"]:
        if not os.path.exists(O + d + "/" + tag):
            continue
        ck = torch.load(O + d + "/" + tag, map_location="cpu", weights_only=False)
        args = ck["args"]
        bb = models.vit_small(patch_size=16, return_all_tokens=True, num_class_tokens=1)
        bb.load_state_dict({k[16:]: v for k, v in ck["student"].items() if k.startswith("module.backbone.")},
                           strict=False)
        bb = bb.to(dev).eval()
        C = ck["cluster_vicreg_loss"]["centroids"].float().to(dev)
        K = C.shape[0]
        ever_valid = np.zeros(K, bool); ever_active = np.zeros(K, bool); Ms = []; mass_tot = np.zeros(K)
        for crops in batches:
            imgs = [c.to(dev) for c in crops]
            with torch.no_grad():
                tok = bb(torch.cat(imgs), return_attention=False)[:, 1:].float()
                tok = F.layer_norm(tok, (384,))
                fg = torch.cat([F.avg_pool2d(im, 16, 16).mean(1).flatten(1) >= 1 / 256 for im in imgs])
                fg[fg.sum(1) == 0] = True
                act = []
                for t, m in zip(tok.chunk(2), fg.chunk(2)):
                    d2 = torch.cdist(t, C.unsqueeze(0).expand(t.shape[0], -1, -1)) ** 2
                    d2 = d2.masked_fill(~m.unsqueeze(-1), torch.inf)
                    sd, si = torch.topk(d2, args.cluster_vicreg_topk, dim=-1, largest=False)
                    lg = (-args.cluster_vicreg_alpha * sd).masked_fill(~torch.isfinite(sd), -1e4)
                    w = torch.softmax(lg - lg.max(-1, keepdim=True).values, -1) * m.unsqueeze(-1).float()
                    mass = torch.zeros(t.shape[0], K, device=dev).scatter_add_(1, si.flatten(1), w.flatten(1))
                    mass_tot += mass.sum(0).cpu().numpy()
                    act.append(mass >= args.cluster_vicreg_min_mass)
                valid = act[0] & act[1]
                vc = (valid.sum(0) > 1).cpu().numpy()
                ever_valid |= vc; ever_active |= (act[0] | act[1]).any(0).cpu().numpy(); Ms.append(vc.sum())
        share = np.sort(mass_tot)[::-1] / mass_tot.sum()
        rows.append((name, int(ck["epoch"]), int(ever_active.sum()), int(ever_valid.sum()), float(np.mean(Ms)),
                     float(share[:10].sum())))
        print(rows[-1], flush=True)
        del bb; torch.cuda.empty_cache()
np.save(os.path.join(REPO, "figures/thesis/data/valid_cluster_counts.npy"), np.array(rows, dtype=object))
