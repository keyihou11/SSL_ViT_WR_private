#!/bin/bash -l
#SBATCH --job-name=sup_agg_train_e60
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=8:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/sup_agg_train_e60_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/sup_agg_train_e60_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/sup_agg_gatedvlad_vitsmall_e60_stage2at10

echo "=========================================="
echo "Supervised ArcFace+Triplet joint fine-tuning (backbone + gated VLAD aggregator)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Output: $OUT"
echo "Warm-starting from baseline SSL checkpoint (80.91% mAP, no cluster_vicreg)"
echo "Epoch-count ablation of run_supervised_aggregator_train.sh: identical recipe, just 60"
echo "epochs total instead of 30, to test whether test mAP keeps climbing (it was still"
echo "rising, not yet plateaued/declining, at epoch 29 of the e30 run: 78.9%->79.1%->79.2%)"
echo "Stage1 epochs 0-9 (patch-set pretraining), Stage2 epochs 10-59 (full-page fine-tuning)"
echo "=========================================="

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

# No torchrun needed: single network (backbone+aggregator+ArcFace head), one
# optimizer, no teacher/EMA/DDP.
#
# NOTE: this is a fresh 60-epoch run, not a resume of the e30 run's checkpoint --
# the cosine LR/WD schedules are computed from --epochs at the start of training,
# so resuming a 30-epoch schedule's checkpoint into a script now configured for
# --epochs 60 would silently re-shape the schedule under it (epoch 29 would land
# at a different point on the new curve). Retraining from the same --init_checkpoint
# is the clean way to test "does more training help", at the cost of redoing the
# ~40min keypoint precompute + the first 30 epochs' compute again.
python train_supervised_aggregator.py \
  --init_checkpoint /home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint0018.pth \
  --output_dir "$OUT" \
  --load_from checkpoint.pth \
  --epochs 60 \
  --warmup_epochs 2 \
  --lr 1e-5 \
  --min_lr 1e-6 \
  --stage2_start_epoch 10 \
  --stage1_grid_stride 112 \
  --stage1_min_white_ratio 0.10 \
  --stage1_num_samples 8 \
  --stage1_writers_per_batch 8 \
  --stage2_grid_stride 224 \
  --stage2_min_white_ratio 0.01 \
  --stage2_max_windows_per_page 32 \
  --stage2_writers_per_batch 2 \
  --agg_num_clusters 64 \
  --agg_top_k 5 \
  --agg_use_gate true \
  --agg_gate_discard_modes 1 \
  --agg_gate_keep_floor_ratio 0.5 \
  --agg_kmeans_init_samples 50000 \
  --arcface_scale 30.0 \
  --arcface_margin 0.30 \
  --triplet_margin 0.30 \
  --triplet_weight 1.0 \
  --vit_forward_chunk_size 128 \
  --use_grad_checkpoint false \
  --eval_every 5 \
  --eval_grid_stride 56 \
  --eval_min_white_ratio 0.01 \
  --saveckp_freq 5 \
  --num_workers 8

echo "=========================================="
echo "Job finished: $(date)"
echo "Output:"
ls -lh "$OUT"
echo "=========================================="
