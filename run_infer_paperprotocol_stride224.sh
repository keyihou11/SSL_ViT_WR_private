#!/bin/bash -l
#SBATCH --job-name=infer_paperproto
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --time=08:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/infer_paperproto_stride224_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/infer_paperproto_stride224_%j.err
#SBATCH --export=NONE

# ICDAR17 retrieval under the paper's evaluation protocol (Raven et al., ICDAR 2024,
# Sec. 3.2 / 4.3 / Table 4), for the final checkpoint of a 20-epoch paper-aligned run:
#   - test windows 224 at stride 224 (S_eval = 224, the paper's default for Tables 1-3: 81.1 mAP), t_fg = 10, C = 100, PCA-whitening to 384
#   - a window is used only if MORE THAN 2.5% of its pixels are foreground (--window_min_fg)
#   - codebook (and PCA) from the train set at stride 224, i.e. non-overlapping windows
#     (--stride_factor_train 1.0), using all of their fg tokens (--codebook_ratio 1.0)
# Identical to run_infer_paperprotocol_stride56.sh except for the eval stride.
#
# Usage: sbatch run_infer_paperprotocol_stride56.sh TRAIN_OUTPUT_DIR [RUN_NAME] [CKPT_FILE]
#   CKPT_FILE defaults to checkpoint.pth, the final model (it holds epoch 20 once training
#   has finished; checkpoint0018.pth is after only 19 of the 20 epochs).

set -euo pipefail
unset SLURM_EXPORT_ENV

TRAIN_OUT=${1:?usage: TRAIN_OUTPUT_DIR [RUN_NAME] [CKPT_FILE]}
RUN_NAME=${2:-$(basename "$TRAIN_OUT")}
CHECKPOINT=$TRAIN_OUT/${3:-checkpoint.pth}
if [ ! -f "$CHECKPOINT" ]; then echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; fi
DUMP_RUN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/${RUN_NAME}_paperproto_stride224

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
echo "Paper-protocol inference (stride 224, 2.5% window filter, stride-224 codebook)"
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
    --window_min_fg=0.025 \
    --stride_factor_train=1.0 \
    --codebook_ratio=1.0 \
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
