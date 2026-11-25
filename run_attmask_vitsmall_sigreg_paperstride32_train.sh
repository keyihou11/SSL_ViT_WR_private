#!/bin/bash -l
#SBATCH --job-name=attmask_sigreg_s32
#SBATCH --gres=gpu:a100:2
#SBATCH --partition=a100
#SBATCH --constraint=a100_80
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/attmask_sigreg_s32_vitsmall_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/attmask_sigreg_s32_vitsmall_%j.err
#SBATCH --export=NONE

# AttMask + SIGReg with the paper-aligned training setup of
# attmask_vitsmall_w256_paperstride32_peaklr005 (window 256, overlap 0.875 = stride 32,
# 20 epochs, lr 0.002, warmup 2), which is the no-SIGReg control for this run.
#
# That control ran on TWO GPUs (world_size 2, total batch 256). The lr follows the linear
# scaling rule lr * batch_size_per_gpu * world_size / 256, so one GPU would halve the peak
# lr to 0.001 -- two GPUs are required, not just faster.
#
# SIGReg settings follow the stride-128 sweep (raw fg patch tokens, 128 slices, fg_pixels 1)
# but with 2048 tokens PER GPU: lejepa's EppsPulley all-reduces the characteristic function
# across ranks and returns stat * N * world_size, i.e. it scales with the TOTAL token count.
# 2 x 2048 = 4096 keeps the loss on the same scale as the single-GPU sweep, so lambda means
# the same thing (4096 per GPU would act like doubling lambda, as tok8192 did).
#
# That control took 22.4 h at 0.59 s/it (6838 it/epoch); SIGReg's extra unmasked student forward made the
# stride-128 sweep run at 0.89 s/it, so expect ~34 h -- more than one 24 h job. Every job
# passes --load_from checkpoint.pth: restart_from_checkpoint silently starts from scratch
# when the file does not exist yet, and resumes at the saved epoch+1 otherwise. Chain jobs
# with --dependency=afterany; one that starts after training finished exits right away.
#
# Usage: sbatch run_attmask_vitsmall_sigreg_paperstride32_train.sh LAMBDA

set -euo pipefail
unset SLURM_EXPORT_ENV

LAMBDA=${1:?usage: LAMBDA}

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_sigreg_patch_vitsmall_w256_paperstride32_peaklr005_lam${LAMBDA}_s128_tok2048x2gpu_fg1

echo "=========================================="
echo "AttMask + SIGReg, paper-aligned stride-32 training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Output: $OUT"
echo "Resuming from: $( [ -f $OUT/checkpoint.pth ] && echo $OUT/checkpoint.pth || echo 'nothing (fresh start)')"
echo "=========================================="

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

# --standalone picks a free rendezvous port, so jobs sharing a node cannot collide.
torchrun --standalone --nnodes=1 --nproc_per_node=2 attmask/main_attmask.py \
  --data_path /home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
  --output_dir $OUT \
  --load_from checkpoint.pth \
  --arch vit_small \
  --patch_size 16 \
  --epochs 20 \
  --warmup_epochs 2 \
  --lr 0.002 \
  --freeze_last_layer 1 \
  --batch_size_per_gpu 128 \
  --num_workers 8 \
  --augmentation morph \
  --eval_every 10 \
  --use_fp16 true \
  --window_size 256 \
  --overlap 0.875 \
  --at_least_white 0.0 \
  --use_sigreg true \
  --sigreg_lambda $LAMBDA \
  --sigreg_target patch \
  --sigreg_num_slices 128 \
  --sigreg_num_points 17 \
  --sigreg_max_tokens 2048 \
  --sigreg_fg_pixels 1

echo "=========================================="
echo "Job finished: $(date)"
ls -lh $OUT
echo "=========================================="
