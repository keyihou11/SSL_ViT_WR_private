#!/bin/bash -l
#SBATCH --job-name=rescore_pca
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/rescore_pca_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/rescore_pca_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd ~/SSL_ViT_WR
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# arXiv 2605.30235's setup section says "If the dimension is higher, it is reduced to
# 512 via PCA", fitted on the training descriptors. Every number we have reported used
# 384, so the comparison against their 78.3 / 90.3 has been off by one setting that
# costs nothing to correct -- the docsets hold the 38400-d encodings and PCA is the
# last step. This runs 384 and 512 side by side on all four replicates.
#
# Two differences remain and cannot be fixed by rescoring: they sample 2000 SIFT-keypoint
# patches per page where we take ~216 on a 224 grid, and they binarize with Gatos where
# we use Sauvola.

python3 -u - <<'PY'
import sys, joblib, numpy as np, time
sys.path.insert(0, '.')
from sklearn.decomposition import PCA
from eval_bullinger_metrics import score, load_years, year_of

V = "/anvme/workspace/b292dc24-ssl_vit_wr/SSL_ViT_WR_runs/bullingerdb/variance"
LC = "/anvme/workspace/b292dc24-ssl_vit_wr/SSL_ViT_WR_data/bullingerdb/letters.csv"
ym = load_years(LC)
res = {}
for agg in ["fg_VLAD", "fg_SuperVLAD"]:
    for r in ["r1", "r2", "r3", "r4"]:
        t0 = time.time()
        te = joblib.load(f"{V}/rep_{r}/docsets/test/{agg}")
        tr = joblib.load(f"{V}/rep_{r}/docsets/train/{agg}")
        Xtr = tr.get_all_stacked("encoding"); Xte = te.get_all_stacked("encoding")
        docs = list(te.values())
        w = np.array([d.writer_id for d in docs])
        y = np.array([year_of(d.filename, ym, '_') or -1 for d in docs])
        for dim in [384, 512]:
            Z = PCA(n_components=dim, whiten=True).fit(Xtr).transform(Xte)
            s = score(Z, w, y, chunk=512, gain='exp')
            res.setdefault((agg, dim), []).append(s)
            print(f"[{time.time()-t0:5.0f}s] {agg:13s} {r}  PCA{dim}  "
                  f"mAP {100*s['mAP']:6.2f}  nDCG {100*s['nDCG']:6.2f}  "
                  f"Top-1 {100*s['top1']:6.2f}  Top-5 {100*s['top5']:6.2f}", flush=True)
        del te, tr, Xtr, Xte

print()
print("BullingerDB test, exp gain (paper's 2^rel - 1), 4 replicates")
print(f"{'aggregation':>14s} {'PCA':>5s} {'mAP':>16s} {'nDCG':>16s} {'Top-1':>8s}")
for agg in ["fg_VLAD", "fg_SuperVLAD"]:
    for dim in [384, 512]:
        rs = res[(agg, dim)]
        m = np.array([x['mAP'] for x in rs]) * 100
        n = np.array([x['nDCG'] for x in rs]) * 100
        t = np.array([x['top1'] for x in rs]) * 100
        print(f"{agg:>14s} {dim:>5d}   {m.mean():6.2f} +- {m.std(ddof=1):.3f}   "
              f"{n.mean():6.2f} +- {n.std(ddof=1):.3f}   {t.mean():6.2f}")
print()
print("paper (in-domain SSL, Gatos, 2000 SIFT patches/page, PCA 512):")
print("  AttMask+VLAD  mAP 78.3  nDCG 90.3  Top-1 95.6")
PY
