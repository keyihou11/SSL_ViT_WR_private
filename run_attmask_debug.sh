#!/bin/bash -l
#SBATCH --job-name=attmask_vitsmall
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=logs/attmask_vitsmall_%j.out
#SBATCH --error=logs/attmask_vitsmall_%j.err
#SBATCH --export=NONE
#SBATCH --mail-user=<YOUR_EMAIL>@fau.de
#SBATCH --mail-type=END,FAIL

unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p logs
mkdir -p /home/woody/iwi5/iwi5390h/SSL_ViT_WR_outputs

source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "=========================================="

python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

torchrun --nproc_per_node=1 attmask/main_attmask.py \
  --data_path /home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
  --output_dir /home/woody/iwi5/iwi5390h/SSL_ViT_WR_outputs/attmask_vitsmall_e100_bs64 \
  --arch vit_small \
  --patch_size 16 \
  --epochs 100 \
  --warmup_epochs 10 \
  --batch_size_per_gpu 128 \
  --num_workers 8 \
  --augmentation morph \
  --eval_every 10 \
  --use_fp16 true

echo "=========================================="
echo "Job finished: $(date)"
echo "=========================================="