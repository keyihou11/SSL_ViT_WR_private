#!/bin/bash -l
#SBATCH --job-name=attmask2_s32
#SBATCH --gres=gpu:a100:2
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/attmask2_vitsmall_s32_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/attmask2_vitsmall_s32_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask2_vitsmall_w256_paperstride32_peaklr005

echo "=========================================="
echo "Running ViT-Small AttMask baseline training, paper-like windows"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Output: $OUT"
echo "Window size: 256"
echo "Stride: 32 via overlap=0.875"
echo "LR: cosine schedule, effective peak=0.005, warmup=2 epochs"
echo "Configured --lr: 0.005 because code scales by batch_size/256"
echo "Freeze last layer: 1 epoch"
echo "=========================================="

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

torchrun --standalone --nnodes=1 --nproc_per_node=2 attmask/main_attmask.py \
  --data_path /home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
  --output_dir $OUT \
  --arch vit_small \
  --patch_size 16 \
  --epochs 20 \
  --warmup_epochs 2 \
  --lr 0.005 \
  --freeze_last_layer 1 \
  --batch_size_per_gpu 128 \
  --num_workers 8 \
  --augmentation morph \
  --eval_every 10 \
  --use_fp16 true \
  --window_size 256 \
  --overlap 0.875 \
  --at_least_white 0.0

echo "=========================================="
echo "Job finished: $(date)"
echo "Output:"
ls -lh $OUT
echo "=========================================="
