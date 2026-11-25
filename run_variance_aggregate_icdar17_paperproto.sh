#!/bin/bash -l
#SBATCH --job-name=var_agg_pp
#SBATCH --gres=gpu:a40:2
#SBATCH --partition=a40
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/var_agg_paperproto_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/var_agg_paperproto_%j.err
#SBATCH --export=NONE

# One aggregation+retrieval replicate on ICDAR17, reusing the features an earlier
# run_infer_paperprotocol_stride56.sh run already extracted (same idea as
# run_variance_aggregate.sh for BullingerDB). Paper protocol: test stride 56, codebook and
# PCA from the stride-224 train features using all their tokens (--codebook_ratio 1.0).
# --window_min_fg / --stride_factor_train only shape extraction, which is skipped here;
# they are passed anyway so results.log records the full protocol.
#
# Two a40s only buy 32 CPUs (234 GiB): at stride 56 one replicate is ~10 h
# (fg_VLAD ~4 h + fg_SuperVLAD ~6 h in the original run).
#
# Usage: sbatch run_variance_aggregate_icdar17_paperproto.sh SOURCE_RUN_NAME REP_LABEL
#   SOURCE_RUN_NAME: a run dir under SSL_ViT_WR_runs/icdar17 holding features_{train,test}
#
# Nothing is seeded on purpose: MiniBatchKMeans(n_init=1) has no random_state, the 20%
# descriptor subsample for the codebook is unseeded, and PCA(whiten=True) to 384 dims
# picks sklearn's randomized SVD. Each replicate therefore redraws all three, which is
# the evaluation noise being measured. Feature extraction is deterministic and reused.
#
# Settings match run_infer_paperprotocol_stride56.sh; only fg_VLAD and fg_SuperVLAD are
# aggregated. Reading features
# back by page_id is safe because both runs assign page_id from the same sorted listing.

set -euo pipefail
unset SLURM_EXPORT_ENV

SRC_NAME=${1:?usage: SOURCE_RUN_NAME REP_LABEL}
LABEL=${2:?usage: SOURCE_RUN_NAME REP_LABEL}
RUNS=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17
SRC=$RUNS/$SRC_NAME
DUMP=$RUNS/variance_paperproto/${SRC_NAME}/rep_${LABEL}

for d in features_train/fg features_test/fg; do
  if [ ! -d "$SRC/$d" ]; then echo "ERROR: $SRC/$d missing" >&2; exit 1; fi
done
if [ -e "$DUMP/results.log" ]; then echo "Refusing to reuse $DUMP (results.log exists)" >&2; exit 1; fi
mkdir -p "$DUMP"
for d in features_train features_test; do
  [ -e "$DUMP/$d" ] || ln -s "$SRC/$d" "$DUMP/$d"
done

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

echo "=========================================="
echo "ICDAR17 variance replicate '$LABEL' of $SRC_NAME"
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME   start $(date)"
echo "Output: $DUMP"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false --extract=false --aggregate=true --retrieval=true \
    --arch=vit_small --patch_size=16 \
    --extract_threshold_foreground=10 \
    --aggregate_cls=false --aggregate_fg=true --aggregate_all=false \
    --aggregate_sum=false --aggregate_vlad=true --aggregate_supervlad=true \
    --aggregate_bvlad=false --aggregate_supervised=false \
    --aggregate_vlad_centroids=100 \
    --aggregate_supervlad_topk=5 --aggregate_supervlad_alpha=10.0 \
    --stride_factor_eval=0.25 \
    --dataset_window_size=224 --model_image_size=224 --dataset_stride=56 \
    --window_min_fg=0.025 --stride_factor_train=1.0 --codebook_ratio=1.0 \
    --keypoint_mode=grid \
    --checkpoint=unused-extract-is-false \
    --train_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
    --test_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized \
    --dump_run="$DUMP" \
    --incremental_pca_batchsize=0 --eval_pca_dims 384 \
    --model_checkpoint_loadmode=dino \
    --force_single_shot=false \
    --label_authorid_stopchar=-

echo "=========================================="
echo "Finished $(date)"
grep -a "^Evaluating\|^test_PCA" "$DUMP/results.log" || true
echo "=========================================="
