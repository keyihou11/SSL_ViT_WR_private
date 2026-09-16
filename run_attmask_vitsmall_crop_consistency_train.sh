#!/bin/bash -l
#SBATCH --job-name=attmask_cropcons
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=8:00:00
#SBATCH --output=/home/woody/iwi5/iwi5390h/logs/attmask_cropcons_vitsmall_%j.out
#SBATCH --error=/home/woody/iwi5/iwi5390h/logs/attmask_cropcons_vitsmall_%j.err
#SBATCH --export=NONE
#SBATCH --mail-user=<YOUR_EMAIL>@fau.de
#SBATCH --mail-type=END,FAIL

unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/woody/iwi5/iwi5390h/logs
mkdir -p /home/woody/iwi5/iwi5390h/SSL_ViT_WR_outputs

source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_outputs/attmask_cropcons_vitsmall_e100_bs128_lam001_patch

echo "=========================================="
echo "Running ViT-Small AttMask crop-consistency training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Output: $OUT"
echo "=========================================="

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

torchrun --nproc_per_node=1 attmask/main_attmask_local_vicreg.py \
  --data_path /home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
  --output_dir $OUT \
  --arch vit_small \
  --patch_size 16 \
  --epochs 100 \
  --warmup_epochs 10 \
  --batch_size_per_gpu 128 \
  --num_workers 8 \
  --augmentation morph \
  --eval_every 10 \
  --use_fp16 true \
  --use_crop_consistency true \
  --crop_consistency_lambda 0.01 \
  --crop_consistency_target patch \
  --crop_consistency_fg_pixels 1

echo "=========================================="
echo "Job finished: $(date)"
echo "Output:"
ls -lh $OUT
echo "=========================================="
