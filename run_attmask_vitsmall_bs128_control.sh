#!/bin/bash -l
#SBATCH --job-name=ctrl_bs128
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/ctrl_bs128_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/ctrl_bs128_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd /home/hpc/b292dc/b292dc24/SSL_ViT_WR_vicreg
mkdir -p /home/atuin/b292dc/b292dc24/logs
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_control_vitsmall_e100_bs128

# The batch-size control the cluster-VICReg comparison is missing.
#
# Every cluster-VICReg variant ran at batch_size_per_gpu=128 on 1 GPU, but the only
# plain baseline in the repo (attmask_vitsmall_e100_bs64) ran at 64. Everything else
# matches -- 100 epochs, lr 0.001, window 256, overlap 0.5, warmup 10, same data -- but
# main_attmask.py scales the peak LR as lr * batch * world_size / 256, so the variants
# had BOTH twice the effective batch (128 vs 64) and twice the peak LR (0.0005 vs
# 0.00025, read back from each run's own log). The reported +0.6 to +1.15 mAP therefore
# cannot be attributed to the VICReg term.
#
# This runs the SAME script as the variants with --use_cluster_vicreg left at its
# default of false, rather than main_attmask.py, so the code path is identical too.
# A diff of the two argparsers shows main_attmask_cluster_vicreg.py adds 36 arguments
# (all vicreg / crop-consistency toggles) and changes no shared default, so with the
# toggles off it should reproduce the baseline exactly.
#
# Command below is run_attmask_vitsmall_cluster_vicreg_train.sh verbatim minus the
# --cluster_vicreg_* flags.

echo "=========================================="
echo "Batch-size control for the cluster-VICReg comparison (bs=128, no VICReg)"
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME   start $(date)"
echo "Compare against (same script, --use_cluster_vicreg true):"
echo "  clustervicreg            teacher_mAP 0.8047"
echo "  clusterinv_globalstat    teacher_mAP 0.8088"
echo "and against the bs=64 baseline attmask_vitsmall_e100_bs64: 0.7973"
echo "=========================================="

torchrun --nproc_per_node=1 attmask/main_attmask_cluster_vicreg.py \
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
  --saveckp_freq 100 \
  --use_fp16 true

echo "=========================================="
echo "Finished $(date)"
ls -lh $OUT
echo "=========================================="
