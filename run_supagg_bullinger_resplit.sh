#!/bin/bash -l
#SBATCH --job-name=supagg_bull
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/supagg_bull_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/supagg_bull_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/supagg_gatedvlad_bullinger_resplit_k3
DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary-resplit

# Direction 2: the supervised aggregator underperforms on ICDAR17 -- 79.01 mAP against
# the unsupervised AttMask+VLAD baseline's 80.91, with train_mAP at 0.998 -- so it is
# overfitting, and ICDAR17 gives it only 3 pages per writer to learn from.
#
# This run changes exactly one thing: the pool of pages per writer. Batch geometry is
# held identical to the ICDAR17 runs so per-step memory and gradient noise are unchanged.
# The difference is that each writer here has a median of 15 pages, so --pages_per_writer 3
# draws a DIFFERENT triple every epoch instead of the same fixed three.
#
# The geometry below is taken from sup_agg_gatedvlad_vitsmall_e60_stage2at10/config.json,
# NOT from the argparse defaults -- job 4260661 died with a CUDA OOM at epoch 0 because it
# used the defaults (32 writers x 16 windows) on the assumption they were what that run had
# used. They are not: it ran 8 writers x 8 windows in stage 1 and 2 writers x 32 windows in
# stage 2, i.e. a constant 192 crops per batch in both stages, against the defaults' 1536
# and 864. With K=3 pages per writer the settings here reproduce that 192 exactly.
#
# Data is a writer-disjoint re-split of BullingerDB's official TEST half, built by
# make_bullinger_resplit.py: 270 train / 67 val writers, 12768 / 2834 pages. The official
# TRAINING half is unusable for this -- 164 writers of which 100 have a single page and
# five have 412-1131, with nothing in between. Because this trains on the official test
# pages, its numbers are NOT comparable to the paper's 78.3 mAP; that comparison stays
# with the official split (run_infer_bullinger_paperstride32.sh).
#
# WriterPKBatchSampler needed --pages_per_writer to exist at all: its default takes ALL
# pages of every chosen writer, which on this corpus would put 2986 pages x 16 windows
# into a single batch.

echo "=========================================="
echo "Supervised gated-VLAD on a BullingerDB writer-disjoint re-split"
echo "Job ID: $SLURM_JOB_ID   Node: $SLURMD_NODENAME   Start: $(date)"
echo "Output: $OUT"
echo "ICDAR17 reference (same script, same 192-crop batch geometry): test_mAP 0.7938"
echo "@ep50,"
echo "train_mAP 0.998 -- the gap this run is trying to close."
echo "=========================================="

python3 -u train_supervised_aggregator.py \
  --train_images "$DATA/train" \
  --test_images "$DATA/val" \
  --label_authorid_stopchar _ \
  --output_dir "$OUT" \
  --arch vit_small \
  --patch_size 16 \
  --init_checkpoint /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint0018.pth \
  --model_checkpoint_loadmode dino \
  --extract_threshold_foreground 10 \
  --pages_per_writer 3 \
  --stage1_writers_per_batch 8 \
  --stage1_num_samples 8 \
  --stage2_writers_per_batch 2 \
  --stage2_max_windows_per_page 32 \
  --stage2_start_epoch 10 \
  --epochs 30 \
  --agg_num_clusters 64 \
  --agg_top_k 5 \
  --agg_alpha_init 10.0 \
  --agg_use_gate true \
  --agg_proj_dim 384 \
  --eval_every 5

echo "=========================================="
echo "Finished: $(date)"
ls -lh "$OUT"
echo "=========================================="
