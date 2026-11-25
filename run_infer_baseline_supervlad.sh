#!/bin/bash -l
#SBATCH --job-name=infer_base_supervlad
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=12:00:00
#SBATCH --output=/home/woody/iwi5/iwi5390h/logs/infer_base2_supervlad_%j.out
#SBATCH --error=/home/woody/iwi5/iwi5390h/logs/infer_base2_supervlad_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/woody/iwi5/iwi5390h/logs
mkdir -p /home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

CHECKPOINT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint0018.pth
DUMP_RUN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/attmask_paperstride32_stride56_teacher

echo "=========================================="
echo "Running baseline ViT-Small SuperVLAD inference"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $DUMP_RUN"
echo "SuperVLAD: fg only, centroids=100, top_k=5, alpha=10.0"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false \
    --force_keypoints=false \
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
echo "Baseline SuperVLAD inference finished: $(date)"
echo "Results: $DUMP_RUN/results.log"
echo "=========================================="
