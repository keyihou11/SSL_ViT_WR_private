#!/bin/bash -l
#SBATCH --job-name=cm1_supagg_e30
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=16:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/cm1_supagg_e30_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/cm1_supagg_e30_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

D=/home/woody/iwi5/iwi5390h/shared_cm1_data
BIN=$D/_diag_bin51
OUT=$D/_diag_supagg_gatedvlad_e30
CKPT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint0018.pth

echo "=========================================="
echo "CM1 diag: supervised gated-VLAD aggregator (our SSL_ViT_WR pipeline)"
echo "Job ID: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"
echo "=========================================="

# --- Step 1: paper-faithful Sauvola binarization (window=51), idempotent ---
python binarize_cm1.py "$D/_diag/train" "$BIN/train" --workers 16
python binarize_cm1.py "$D/_diag/val"   "$BIN/val"   --workers 16
echo "binarized: train=$(ls "$BIN/train" | wc -l)  val=$(ls "$BIN/val" | wc -l)"

# --- Step 2: supervised gated-VLAD fine-tuning (matches run_supervised_aggregator_train.sh,
#     scaled to 12 epochs; --label_authorid_stopchar _ for CM1 obj_id filenames) ---
python train_supervised_aggregator.py \
  --train_images "$BIN/train" \
  --test_images "$BIN/val" \
  --label_authorid_stopchar _ \
  --init_checkpoint "$CKPT" \
  --output_dir "$OUT" \
  --load_from checkpoint.pth \
  --arch vit_small --patch_size 16 \
  --epochs 30 --warmup_epochs 2 --lr 1e-5 --min_lr 1e-6 \
  --stage2_start_epoch 10 \
  --stage1_grid_stride 112 --stage1_min_white_ratio 0.10 --stage1_num_samples 8 --stage1_writers_per_batch 8 \
  --stage2_grid_stride 224 --stage2_min_white_ratio 0.01 --stage2_max_windows_per_page 32 --stage2_writers_per_batch 2 \
  --agg_num_clusters 64 --agg_top_k 5 --agg_use_gate true --agg_gate_discard_modes 1 --agg_gate_keep_floor_ratio 0.5 \
  --agg_kmeans_init_samples 50000 \
  --arcface_scale 30.0 --arcface_margin 0.30 --triplet_margin 0.30 --triplet_weight 1.0 \
  --vit_forward_chunk_size 128 --use_grad_checkpoint false \
  --eval_every 3 --eval_grid_stride 56 --eval_min_white_ratio 0.01 \
  --saveckp_freq 10 --num_workers 8

echo "=========================================="
echo "Finished: $(date)"
ls -lh "$OUT" 2>/dev/null
tail -5 "$OUT/log.txt" 2>/dev/null
echo "=========================================="
