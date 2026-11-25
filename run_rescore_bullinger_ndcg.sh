#!/bin/bash -l
#SBATCH --job-name=rescore_ndcg
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/rescore_ndcg_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/rescore_ndcg_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd ~/SSL_ViT_WR
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# Re-score the four variance replicates with the gain arXiv 2605.30235 actually
# defines. The paper's Metrics section gives
#     DCG_q = sum_k (2^rel_q(k) - 1) / log2(k+1)
# but eval_bullinger_metrics.py was written from a prose paraphrase of the relevance
# grading and used a linear numerator, so every nDCG reported so far (90.80 / 91.04)
# is on the wrong convention and is not comparable with the paper's 90.3. Everything
# else already matched: the relevance definition, T_max read from the data as 51 as
# the paper states, IDCG by sorting, the sum to N-1, and the mean over queries.
#
# Both gains are computed so the offset between conventions is on record.
#
# A GPU is requested only because alex has no CPU-only partition; --device cpu below
# leaves it idle. This exists as a batch job because an earlier attempt ran it on the
# login node, where it held 8 GB and 7 CPU-hours before being killed.

python3 -u - <<'PY'
import sys, joblib, numpy as np, time
sys.path.insert(0, '.')
from sklearn.decomposition import PCA
from eval_bullinger_metrics import score, load_years, year_of

V = "/anvme/workspace/b292dc24-ssl_vit_wr/SSL_ViT_WR_runs/bullingerdb/variance"
LC = "/anvme/workspace/b292dc24-ssl_vit_wr/SSL_ViT_WR_data/bullingerdb/letters.csv"
ym = load_years(LC)
rows = []
for agg in ["fg_VLAD", "fg_SuperVLAD"]:
    for r in ["r1", "r2", "r3", "r4"]:
        t0 = time.time()
        te = joblib.load(f"{V}/rep_{r}/docsets/test/{agg}")
        tr = joblib.load(f"{V}/rep_{r}/docsets/train/{agg}")
        X = PCA(n_components=384, whiten=True).fit(
            tr.get_all_stacked("encoding")).transform(te.get_all_stacked("encoding"))
        docs = list(te.values())
        w = np.array([d.writer_id for d in docs])
        y = np.array([year_of(d.filename, ym, '_') or -1 for d in docs])
        out = {}
        for g in ["lin", "exp"]:
            out[g] = score(X, w, y, chunk=512, gain=g)
        rows.append((agg, r, out))
        # print per combination, not at the end -- the login-node attempt produced a
        # zero-byte file for 15 minutes because everything was buffered to the finish
        print(f"[{time.time()-t0:5.0f}s] {agg:13s} {r}  "
              f"nDCG lin {100*out['lin']['nDCG']:6.2f}  exp {100*out['exp']['nDCG']:6.2f}  "
              f"mAP {100*out['exp']['mAP']:6.2f}  Top-1 {100*out['exp']['top1']:6.2f}",
              flush=True)
        del te, tr, X

print()
print("BullingerDB test (16502 pages / 632 writers), PCA^t_384, 4 replicates")
print(f"{'aggregation':>14s} {'gain':>5s} {'nDCG mean+-std':>19s} {'mAP':>8s} {'Top-1':>8s}")
for agg in ["fg_VLAD", "fg_SuperVLAD"]:
    rs = [o for a, _, o in rows if a == agg]
    for g in ["lin", "exp"]:
        nd = np.array([x[g]['nDCG'] for x in rs]) * 100
        mp = np.array([x[g]['mAP'] for x in rs]) * 100
        t1 = np.array([x[g]['top1'] for x in rs]) * 100
        print(f"{agg:>14s} {g:>5s}   {nd.mean():6.2f} +- {nd.std(ddof=1):.3f}   "
              f"{mp.mean():6.2f}   {t1.mean():6.2f}")
print()
print("paper (in-domain SSL, exp gain): mAP 78.3  nDCG 90.3  Top-1 95.6")
PY
