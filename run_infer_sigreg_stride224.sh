#!/bin/bash -l
#SBATCH --job-name=infer_sigreg
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=06:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/infer_sigreg_stride224_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/infer_sigreg_stride224_%j.err
#SBATCH --export=NONE

# ICDAR17 retrieval for one AttMask+SIGReg checkpoint, with the same settings as the
# June eval of the old rawfg run (attmask_rawfgsigreg_..._lam001_s128_stride224,
# fg_VLAD PCA384 = 87.81 / 75.14): grid windows of 224 at stride 224*1.0 = 224,
# fg threshold 10, 100 centroids, Sum + VLAD on cls and fg, PCA-whitening to 384.
# SuperVLAD is added on top; it runs after Sum and VLAD, so it does not touch their results.
#
# Usage: sbatch run_infer_sigreg_stride224.sh TRAIN_OUTPUT_DIR [RUN_NAME]
#   TRAIN_OUTPUT_DIR holds checkpoint0099.pth; RUN_NAME defaults to its basename.

set -euo pipefail
unset SLURM_EXPORT_ENV

TRAIN_OUT=${1:?usage: TRAIN_OUTPUT_DIR [RUN_NAME]}
RUN_NAME=${2:-$(basename "$TRAIN_OUT")}
CHECKPOINT=$TRAIN_OUT/checkpoint0099.pth
DUMP_RUN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/${RUN_NAME}_stride224

# results.log is appended to, so never reuse a run directory.
if [ -e "$DUMP_RUN" ]; then
    echo "Refusing to overwrite existing run directory: $DUMP_RUN" >&2
    exit 1
fi

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

echo "=========================================="
echo "SIGReg checkpoint inference (stride 224)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $DUMP_RUN"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false \
    --extract=true \
    --aggregate=true \
    --retrieval=true \
    --force_keypoints=true \
    --force_single_shot=false \
    --keypoint_mode=grid \
    --arch=vit_small \
    --patch_size=16 \
    --ssl_method=dino \
    --model_checkpoint_loadmode=dino \
    --extract_train=true \
    --extract_test=true \
    --extract_all=false \
    --extract_threshold_foreground=10 \
    --aggregate_cls=true \
    --aggregate_fg=true \
    --aggregate_all=false \
    --aggregate_sum=true \
    --aggregate_vlad=true \
    --aggregate_bvlad=false \
    --aggregate_supervised=false \
    --aggregate_supervlad=true \
    --aggregate_supervlad_topk=5 \
    --aggregate_supervlad_alpha=10.0 \
    --aggregate_vlad_centroids=100 \
    --stride_factor_eval=1.0 \
    --dataset_window_size=224 \
    --model_image_size=224 \
    --dataset_stride=224 \
    --incremental_pca_batchsize=0 \
    --eval_pca_dims 384 \
    --label_authorid_stopchar=- \
    --checkpoint="$CHECKPOINT" \
    --train_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
    --test_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized \
    --dump_run="$DUMP_RUN"

echo "=========================================="
echo "Inference finished: $(date)"
echo "Results: $DUMP_RUN/results.log"
echo "=========================================="
