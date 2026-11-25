#!/bin/bash -l
#SBATCH --job-name=agg_cluste
#SBATCH --gres=gpu:a40:2
#SBATCH --partition=a40
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/agg_clustervicreg_overlap_vitsmall_e100_bs128_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/agg_clustervicreg_overlap_vitsmall_e100_bs128_%j.err
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
cd ~/SSL_ViT_WR
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# Aggregation + retrieval only. Jobs 4432340/4432341 already extracted every feature
# (train 1182, test 3600, both cls and fg) and then hit the 12h wall during aggregation
# -- the filesystem was still recovering from the 10-01 Lustre fault and the GPU sat at
# 4% utilisation. The features are on disk and reusable, so --extract=false skips the
# expensive half.
#
# Two a40s for 32 CPUs: aggregation calls no model, but memory is allocated strictly per
# CPU (MaxMemPerCPU=7500) and the site caps CPUs per GPU at 16.
#
# Only fg_VLAD and fg_SuperVLAD: these are the descriptors every existing ICDAR17 number
# is quoted on, and the cls variants cost hours while bearing on nothing here.

python3 -u main_cmd.py \
  --train=false --extract=false --aggregate=true --retrieval=true \
  --arch=vit_small --patch_size=16 \
  --extract_threshold_foreground=10 \
  --aggregate_cls=false --aggregate_fg=true --aggregate_all=false \
  --aggregate_sum=false --aggregate_vlad=true --aggregate_supervlad=true \
  --aggregate_bvlad=false --aggregate_supervised=false \
  --aggregate_vlad_centroids=100 --aggregate_supervlad_topk=5 --aggregate_supervlad_alpha=10.0 \
  --stride_factor_eval=0.25 --dataset_window_size=224 --model_image_size=224 \
  --checkpoint=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_clustervicreg_overlap_vitsmall_e100_bs128/checkpoint.pth \
  --train_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
  --test_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized \
  --dump_run=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/clustervicreg_overlap_vitsmall_e100_bs128_stride56 \
  --incremental_pca_batchsize=0 --eval_pca_dims=384 \
  --model_checkpoint_loadmode=dino --force_single_shot=false --label_authorid_stopchar=-

grep -a "^test_" /home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/clustervicreg_overlap_vitsmall_e100_bs128_stride56/results.log || true
