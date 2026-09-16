#!/bin/bash -l
#SBATCH --job-name=attmask_clustervic_wsqrt
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/attmask_clustervic_wsqrt_vitsmall_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/attmask_clustervic_wsqrt_vitsmall_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_clusterinv_wsqrt_globalstat_vicreg_vitsmall_e100_bs128_lam001_k100_top5

echo "=========================================="
echo "Running ViT-Small AttMask cluster-invariance/global-stat VICReg training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Output: $OUT"
echo "Cluster VICReg: per-cluster invariance, global variance/covariance"
echo "Cluster weighting: sqrt(valid sample count), power=0.5"
echo "lambda=0.01, clusters=100, topk=5, alpha=10.0"
echo "VICReg weights: inv=1.0, var=1.0, cov=0.04"
echo "saveckp_freq=100 to avoid extra checkpoint files"
echo "=========================================="

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

torchrun --nproc_per_node=1 attmask/main_attmask_cluster_vicreg.py \
  --data_path /home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
  --output_dir "$OUT" \
  --arch vit_small \
  --patch_size 16 \
  --epochs 100 \
  --warmup_epochs 10 \
  --batch_size_per_gpu 128 \
  --num_workers 8 \
  --augmentation morph \
  --eval_every 10 \
  --saveckp_freq 10 \
  --use_fp16 true \
  --use_cluster_vicreg true \
  --cluster_vicreg_lambda 0.01 \
  --cluster_vicreg_clusters 100 \
  --cluster_vicreg_topk 5 \
  --cluster_vicreg_alpha 10.0 \
  --cluster_vicreg_fg_pixels 1 \
  --cluster_vicreg_momentum 0.99 \
  --cluster_vicreg_min_mass 1e-3 \
  --cluster_vicreg_weight_power 0.5 \
  --cluster_vicreg_inv_weight 1.0 \
  --cluster_vicreg_var_weight 1.0 \
  --cluster_vicreg_cov_weight 0.04

echo "=========================================="
echo "Job finished: $(date)"
echo "Output:"
ls -lh "$OUT"
echo "=========================================="
