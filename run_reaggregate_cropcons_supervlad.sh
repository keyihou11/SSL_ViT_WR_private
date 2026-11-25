#!/bin/bash -l
#SBATCH --job-name=reagg_crop_supervlad
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=06:00:00
#SBATCH --output=/home/woody/iwi5/iwi5390h/logs/reagg_crop_supervlad_%j.out
#SBATCH --error=/home/woody/iwi5/iwi5390h/logs/reagg_crop_supervlad_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/woody/iwi5/iwi5390h/logs

source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

CHECKPOINT=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_outputs/attmask_cropcons_vitsmall_e100_bs128_lam001_patch/checkpoint0099.pth
DUMP_RUN=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/attmask_cropcons_vitsmall_e100_bs128_lam001_patch_stride56

echo "=========================================="
echo "Running crop-consistency SuperVLAD re-aggregation"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURMD_NODENAME:-local}"
echo "Start time: $(date)"
echo "Existing run: $DUMP_RUN"
echo "SuperVLAD: centroids=100, top_k=5, alpha=10.0"
echo "Feature extraction: disabled; reusing existing features_train/fg and features_test/fg"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false \
    --force_keypoints=false \
    --extract=false \
    --arch=vit_small \
    --patch_size=16 \
    --extract_train=false \
    --extract_test=false \
    --extract_all=false \
    --extract_threshold_foreground=10 \
    --aggregate=true \
    --aggregate_all=false \
    --aggregate_bvlad=false \
    --aggregate_supervlad=true \
    --aggregate_supervlad_topk=5 \
    --aggregate_supervlad_alpha=10.0 \
    --aggregate_cls=false \
    --aggregate_fg=true \
    --aggregate_vlad=false \
    --aggregate_sum=false \
    --aggregate_vlad_centroids=100 \
    --retrieval=true \
    --stride_factor_eval=0.25 \
    --dataset_window_size=224 \
    --model_image_size=224 \
    --dataset_stride=56 \
    --checkpoint="$CHECKPOINT" \
    --train_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
    --test_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized \
    --dump_run="$DUMP_RUN" \
    --incremental_pca_batchsize=0 \
    --eval_pca_dims=384 \
    --model_checkpoint_loadmode=dino \
    --force_single_shot=false \
    --label_authorid_stopchar=-

echo "=========================================="
echo "SuperVLAD re-aggregation finished: $(date)"
echo "Results appended to: $DUMP_RUN/results.log"
echo "New docsets: $DUMP_RUN/docsets/train/fg_SuperVLAD and test/fg_SuperVLAD"
echo "=========================================="
