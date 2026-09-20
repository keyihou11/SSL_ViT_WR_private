#!/bin/bash -l
#SBATCH --job-name=var_agg
#SBATCH --gres=gpu:a40:2
#SBATCH --partition=a40
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/var_agg_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/var_agg_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd ~/SSL_ViT_WR
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# Stage 2: one aggregation+retrieval replicate. Pass the seed label as $1.
#
# Reuses the shared feature dump by symlink, so the 226 GB is stored once rather than
# per replicate. --extract=false means load_model() is never called and no GPU is used;
# the a40 request only exists because alex allocates memory strictly per CPU
# (MaxMemPerCPU=7500) and there is no CPU-only partition. --cpus-per-task=32 buys
# Two GPUs are requested only to obtain 32 CPUs: the site caps CPUs per GPU at 16
# (128 cores / 8 cards), so one card with --cpus-per-task=32 is rejected outright
# ("Too many tasks/CPUs per GPU requested"). Both cards sit idle -- aggregation never
# calls load_model() -- but 16 CPUs would cap memory at 117 GiB, and the baseline run
# already touched 107.8 GiB during its fg_VLAD pass, which is the pass repeated here.
# 234 GiB instead of the 117 GiB that killed two earlier jobs at their aggregation peak.
#
# Only fg_VLAD and fg_SuperVLAD are aggregated: they are the two top methods and the
# ones the claim rests on. The cls variants and SumPooling add hours and nothing.
#
# Nothing here is seeded on purpose. MiniBatchKMeans(n_init=1) has no random_state and
# numpy is never seeded, so each replicate draws its own codebook -- which is exactly
# the variance being measured.

SEED_LABEL=${1:?usage: sbatch run_variance_aggregate.sh <label>}
SHARED=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/bullingerdb/variance/features
DUMP=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/bullingerdb/variance/rep_${SEED_LABEL}
DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary

for d in features_train features_test; do
  if [ ! -d "$SHARED/$d" ]; then echo "ERROR: $SHARED/$d missing; run run_variance_extract.sh first"; exit 1; fi
done
mkdir -p "$DUMP"
for d in features_train features_test; do
  [ -e "$DUMP/$d" ] || ln -s "$SHARED/$d" "$DUMP/$d"
done

echo "=========================================="
echo "Variance replicate '$SEED_LABEL'"
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME   start $(date)"
echo "Features (shared): $SHARED"
echo "Output: $DUMP"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false --extract=false --aggregate=true --retrieval=true \
    --arch=vit_small --patch_size=16 \
    --extract_threshold_foreground=4 \
    --aggregate_cls=false --aggregate_fg=true --aggregate_all=false \
    --aggregate_sum=false --aggregate_vlad=true --aggregate_supervlad=true \
    --aggregate_bvlad=false --aggregate_supervised=false \
    --aggregate_vlad_centroids=100 \
    --aggregate_supervlad_topk=5 --aggregate_supervlad_alpha=10.0 \
    --stride_factor_eval=1.0 \
    --dataset_window_size=224 --model_image_size=224 \
    --checkpoint=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint.pth \
    --train_images="$DATA/train" --test_images="$DATA/test" \
    --dump_run="$DUMP" \
    --incremental_pca_batchsize=0 --eval_pca_dims=384 \
    --model_checkpoint_loadmode=dino \
    --force_single_shot=false \
    --label_authorid_stopchar=_

echo "=========================================="
echo "Finished $(date)"
grep -a "^test_" "$DUMP/results.log" || true
echo "=========================================="
