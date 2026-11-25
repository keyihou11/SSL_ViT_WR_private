#!/bin/bash -l
#SBATCH --job-name=infer_sigreg56
#SBATCH --gres=gpu:a40:2
#SBATCH --partition=a40
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/infer_sigreg_stride56_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/infer_sigreg_stride56_%j.err
#SBATCH --export=NONE

# ICDAR17 retrieval for one checkpoint at the denser inference stride used by the earlier
# *_stride56 evals (attmask2_vitsmall_e100_bs128_stride56, attmask_paperstride32_stride56):
# grid windows of 224 at stride 224*0.25 = 56, otherwise identical to
# run_infer_sigreg_stride224.sh (fg threshold 10, 100 centroids, Sum/VLAD/SuperVLAD on cls
# and fg, PCA-whitening to 384).
#
# 16x the windows of stride 224: ~340 GB of fg features per run and a memory peak that
# reached 107.8 GiB of the 117 GiB a single GPU's 16 CPUs buy in earlier stride-56 jobs.
# Two a40s are requested only to get 32 CPUs (234 GiB), as in run_variance_aggregate.sh.
#
# Usage: sbatch run_infer_sigreg_stride56.sh TRAIN_OUTPUT_DIR [RUN_NAME] [CKPT_FILE]
#   CKPT_FILE defaults to checkpoint0099.pth (100-epoch runs); the 20-epoch paper-aligned
#   runs were always evaluated at checkpoint0018.pth.

set -euo pipefail
unset SLURM_EXPORT_ENV

TRAIN_OUT=${1:?usage: TRAIN_OUTPUT_DIR [RUN_NAME] [CKPT_FILE]}
RUN_NAME=${2:-$(basename "$TRAIN_OUT")}
CHECKPOINT=$TRAIN_OUT/${3:-checkpoint0099.pth}
if [ ! -f "$CHECKPOINT" ]; then echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; fi
DUMP_RUN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/${RUN_NAME}_stride56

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
echo "SIGReg checkpoint inference (stride 56)"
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
    --stride_factor_eval=0.25 \
    --dataset_window_size=224 \
    --model_image_size=224 \
    --dataset_stride=56 \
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
