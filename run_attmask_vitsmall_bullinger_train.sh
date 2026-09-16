#!/bin/bash -l
#SBATCH --job-name=attmask_bullinger
#SBATCH --gres=gpu:a100:2
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/attmask_bullinger_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/attmask_bullinger_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_bullinger_binary_vitsmall_w256_stride32_peaklr002

echo "=========================================="
echo "AttMask self-supervised pretraining on BullingerDB (Sauvola-binarized)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Output: $OUT"
echo "Recipe: same as the ICDAR17 80.91%-mAP baseline (lr=0.002, epochs=20, warmup_epochs=2,"
echo "window_size=256) EXCEPT --overlap=0.375 (stride=160), density-matched to land at ~0.94x"
echo "ICDAR17's total raw grid-patch count (1.64M vs 1.75M)."
echo "NOTE: overlap=0.875 (the literal baseline stride) was tried first (job 4098751) and"
echo "measured at ~154,211 iters/epoch, ETA ~2.3 days for epoch 0 alone (~45 days for 20"
echo "epochs) -- would never finish within any reasonable SLURM time budget and produces zero"
echo "checkpoints before the first epoch completes. Killed in favor of this density-matched run."
echo "NOTE 2: job 4099383 (this recipe, but on the raw grayscale scans) collapsed to a uniform"
echo "output distribution from iteration 0 (cls loss pinned at ln(256)=5.545) and hit NaN at"
echo "epoch 1 iter 4630/6425. Root cause: --augmentation morph's Erosion/Dilation (and the"
echo "at_least_white / foreground-mask convention) assume ink=white(255)/background=black(0),"
echo "matching ICDAR17's train_binary (Sauvola-binarized, ink<threshold->255) but the OPPOSITE"
echo "of BullingerDB's raw scans (background~240/white, ink~20/dark). Dilation on the raw scans"
echo "erodes the already-sparse dark ink into the white background, destroying nearly all"
echo "learnable signal. Fix: pre-binarize BullingerDB the same way as ICDAR17 (see"
echo "run_prepare_bullinger_binary.sh / prepare_data.py, Sauvola window_size=25) and train on"
echo "that instead of the raw scans."
echo "NOTE 3: job 4105179 (this recipe, on the binarized scans) fixed the collapse -- cls loss"
echo "actually declined normally (~5.0 -> 3.45) instead of sitting at ln(256) -- but still hit"
echo "NaN at epoch 1 iter ~4320/6425, with patch loss creeping up for ~650 iters beforehand."
echo "Checked all 4396 binarized train images for corrupt/degenerate pages (ink ratio, unique"
echo "pixel values) -- all clean (ink ratio 0.05%-15.2%, strictly 2 unique values), ruling out a"
echo "single bad image. The loss goes nan inside ibot_loss's forward pass (before backward/"
echo "GradScaler even run), consistent with fp16 range/precision issues in its centering"
echo "softmax statistics drifting over iterations rather than a gradient-explosion GradScaler"
echo "could catch. Trying --use_fp16 false as the next diagnostic/fix -- same hyperparameters"
echo "otherwise, isolates whether this is fp16 numerical instability."
echo "=========================================="

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"

torchrun --standalone --nnodes=1 --nproc_per_node=2 attmask/main_attmask.py \
  --data_path /home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary/train \
  --output_dir "$OUT" \
  --label_authorid_stopchar _ \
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
  --use_fp16 false \
  --window_size 256 \
  --overlap 0.375 \
  --at_least_white 0.0

echo "=========================================="
echo "Job finished: $(date)"
echo "Output:"
ls -lh "$OUT"
echo "=========================================="
