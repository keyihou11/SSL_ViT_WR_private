#!/bin/bash -l
#SBATCH --job-name=infer_bull_supagg
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/infer_bull_supagg_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/infer_bull_supagg_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/bullingerdb

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# Direction 1: does a SUPERVISED aggregator trained on one domain transfer to another?
#
# checkpoint0050.pth is the best epoch of the e60 run (test_mAP 0.7938 on ICDAR17's own
# eval; checkpoint.pth at epoch 60 is 0.7930). It carries both the fine-tuned backbone
# ('model') and the trained GatedVLADAggregator ('aggregator'), so one --checkpoint
# covers both.
#
# Calibration on ICDAR17, same pipeline and protocol as this script:
#   AttMask baseline + VLAD   mAP 80.91  Top-1 90.89
#   sup_agg gated VLAD        mAP 79.01  Top-1 90.58
#   sup_agg nogate VLAD       mAP 78.94  Top-1 90.50
# The supervised aggregator is 1.9 points BELOW the unsupervised baseline on its own
# training domain, and the gate is worth +0.07 (noise). Expectations here are therefore
# low; the point is to measure how a learned aggregator behaves out of domain, against
# the unsupervised-VLAD transfer run (job 4260174) on exactly the same data.
#
# extract_threshold_foreground is kept at 10, the value the aggregator was trained with,
# so its centroids and gate see the token distribution they were fit to. On BullingerDB
# the threshold barely matters anyway: foreground-token fraction only moves 0.098 -> 0.113
# going from threshold 10 to 2, versus ~0.42 for ICDAR17 at any threshold. Bullinger
# letters are simply ~2x sparser in ink than ICDAR17 manuscript pages, and that is not
# fixable by thresholding or rescaling (at matched page dimensions, 1530x1292, Bullinger
# still sits at 0.172).
CHECKPOINT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/sup_agg_gatedvlad_vitsmall_e60_stage2at10/checkpoint0050.pth
DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary
DUMP_RUN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/bullingerdb/supagg_gatedvlad_icdar17xfer_nostride

N_EMPTY=$(find "$DATA/train" "$DATA/test" -type f -size 0 | wc -l)
if [ "$N_EMPTY" -ne 0 ]; then
  echo "ERROR: found $N_EMPTY zero-byte image(s); re-run run_prepare_bullinger_test_binary.sh"
  exit 1
fi

echo "=========================================="
echo "BullingerDB: supervised gated-VLAD aggregator trained on ICDAR17, applied as-is"
echo "Job ID: $SLURM_JOB_ID   Node: $SLURMD_NODENAME   Start: $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $DUMP_RUN"
echo "Paper's BullingerDB baseline (arXiv 2605.30235, AttMask+VLAD trained ON Bullinger):"
echo "  mAP 78.3  nDCG 90.3  Top-1 95.6"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false \
    --force_keypoints=true \
    --extract=true \
    --arch=vit_small \
    --patch_size=16 \
    --extract_train=true \
    --extract_test=true \
    --extract_all=false \
    --extract_threshold_foreground=10 \
    --aggregate=true \
    --aggregate_all=false \
    --aggregate_bvlad=false \
    --aggregate_supervlad=false \
    --aggregate_supervised=true \
    --aggregate_cls=false \
    --aggregate_fg=true \
    --aggregate_vlad=false \
    --aggregate_sum=false \
    --retrieval=true \
    --stride_factor_eval=1.0 \
    --dataset_window_size=224 \
    --model_image_size=224 \
    --checkpoint="$CHECKPOINT" \
    --train_images="$DATA/train" \
    --test_images="$DATA/test" \
    --dump_run="$DUMP_RUN" \
    --incremental_pca_batchsize=0 \
    --eval_pca_dims=384 \
    --model_checkpoint_loadmode=supervised \
    --force_single_shot=false \
    --label_authorid_stopchar=_

echo "=========================================="
echo "Finished: $(date)   Results: $DUMP_RUN/results.log"
echo "=========================================="
