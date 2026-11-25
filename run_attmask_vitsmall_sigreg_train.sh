#!/bin/bash -l
#SBATCH --job-name=attmask_sigreg
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
# The earlier rawfg run peaked at 38.9 GB on a 40 GB card; the 80 GB nodes remove that margin.
#SBATCH --constraint=a100_80
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/attmask_sigreg_vitsmall_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/attmask_sigreg_vitsmall_%j.err
#SBATCH --export=NONE

# AttMask + SIGReg (LeJEPA) training, one hyperparameter setting per job.
# Usage: sbatch run_attmask_vitsmall_sigreg_train.sh LAMBDA TARGET [SLICES] [MAX_TOKENS] [FG_PIXELS]
#   e.g. sbatch run_attmask_vitsmall_sigreg_train.sh 0.001 patch
#        sbatch run_attmask_vitsmall_sigreg_train.sh 0.0001 patch 256 8192
# Everything else matches the earlier sigreg runs (bs128, e100, w256, overlap 0.5, morph, fp16).

set -euo pipefail
unset SLURM_EXPORT_ENV

LAMBDA=${1:?usage: LAMBDA TARGET [SLICES] [MAX_TOKENS] [FG_PIXELS]}
TARGET=${2:?usage: LAMBDA TARGET [SLICES] [MAX_TOKENS] [FG_PIXELS]}
SLICES=${3:-128}
MAX_TOKENS=${4:-4096}
FG_PIXELS=${5:-1}

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_sigreg_${TARGET}_vitsmall_e100_bs128_lam${LAMBDA}_s${SLICES}_tok${MAX_TOKENS}_fg${FG_PIXELS}

echo "=========================================="
echo "Running ViT-Small AttMask + SIGReg training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Output: $OUT"
echo "SIGReg: target=$TARGET lambda=$LAMBDA slices=$SLICES max_tokens=$MAX_TOKENS fg_pixels=$FG_PIXELS"
echo "=========================================="

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

# Several sweep jobs can land on one node; the default port 29500 then collides (EADDRINUSE).
torchrun --nproc_per_node=1 --master_port=$((20000 + SLURM_JOB_ID % 20000)) attmask/main_attmask.py \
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
  --window_size 256 \
  --overlap 0.5 \
  --at_least_white 0.0 \
  --use_sigreg true \
  --sigreg_lambda $LAMBDA \
  --sigreg_target $TARGET \
  --sigreg_num_slices $SLICES \
  --sigreg_num_points 17 \
  --sigreg_max_tokens $MAX_TOKENS \
  --sigreg_fg_pixels $FG_PIXELS

echo "=========================================="
echo "Job finished: $(date)"
echo "Output:"
ls -lh $OUT
echo "=========================================="
