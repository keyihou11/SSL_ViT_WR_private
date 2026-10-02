#!/bin/bash -l
#SBATCH --job-name=s32_cv
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=a100_80
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/s32_cv_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/s32_cv_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd /home/hpc/b292dc/b292dc24/SSL_ViT_WR_vicreg
mkdir -p /home/atuin/b292dc/b292dc24/logs
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_stride32_clustervicreg_vitsmall_e20

# Does cluster-VICReg still lose under the recipe that actually produced the best
# backbone? Every cluster-VICReg run so far used overlap 0.5 for 100 epochs -- 117,776
# patches per epoch, 11.8M samples total. The best backbone in the repo
# (attmask_vitsmall_w256_paperstride32, pipeline mAP 80.91) used overlap 0.875 for only
# 20 epochs, which is 1,750,719 patches per epoch and 35M samples: 3x the training
# signal, not less. So the 71-73 mAP of the cluster-VICReg family has only ever been
# measured in the cheaper regime.
#
# This matters for the method specifically, not just for fairness. The centroids are
# estimated online by EMA over minibatch tokens, and the logs show only ~54 of 100
# clusters carrying mass at overlap 0.5 -- the same starvation that collapsed the
# fully-independent variant to 50.72. At stride 32 each epoch supplies ~15x the tokens
# and neighbouring patches overlap by 87.5%, so cluster occupancy should be far
# healthier. If the method is ever going to work, it should work here.
#
# Training recipe copied from attmask_vitsmall_w256_paperstride32's own config (20
# epochs, warmup 2, lr 0.002, bs 128 on 2 GPUs, window 256, overlap 0.875, fp16), and
# the cluster-VICReg hyperparameters from attmask_clusterinv_globalstat_vicreg's config
# (the hybrid: per-cluster invariance, global variance/covariance; lambda 0.01, 100
# clusters, topk 5, alpha 10, momentum 0.99, min_mass 1e-3). So the only difference from
# the 80.91 baseline is the auxiliary loss, and the only difference from the 71.67
# hybrid run is the training recipe -- giving a 2x2.
#
# Runs on the 80 GB a100s (--constraint=a100_80). The first attempt, job 4427434, hit a
# CUDA OOM after 65 minutes: 36.4 GB allocated of the 40 GB card. The plain stride-32
# baseline already sits near that ceiling, and cluster-VICReg adds a Python loop that
# builds a separate mse_loss and two layer_norms per active cluster, each retaining its
# activations. Dropping the batch size would have fixed it too, but batch size is the one
# thing this comparison must hold against the 80.91 baseline, so buy memory instead.
#
# --load_from checkpoint.pth is unconditional: restart_from_checkpoint returns
# immediately when the file is absent, so the first job in a chain starts fresh and any
# later one resumes. The original stride-32 run took 22h21m for 20 epochs on 2 a100s and
# cluster-VICReg adds a per-cluster loop on top, so this will not fit in one 24h job.
# Submit the follow-ups with --dependency=afterany on this job id.

echo "=========================================="
echo "cluster-VICReg (hybrid) under the stride-32 recipe"
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME   start $(date)"
echo "Output: $OUT"
echo "2x2 this completes (full-pipeline fg_SuperVLAD test PCA mAP):"
echo "                      overlap 0.5 / 100ep     overlap 0.875 / 20ep"
echo "  baseline                   79.45                   80.91"
echo "  hybrid cluster-VICReg      71.67                   <this run>"
echo "=========================================="

torchrun --standalone --nnodes=1 --nproc_per_node=2 attmask/main_attmask_cluster_vicreg.py \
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
  --saveckp_freq 3 \
  --use_fp16 true \
  --window_size 256 \
  --overlap 0.875 \
  --at_least_white 0.0 \
  --use_cluster_vicreg true \
  --cluster_vicreg_lambda 0.01 \
  --cluster_vicreg_clusters 100 \
  --cluster_vicreg_topk 5 \
  --cluster_vicreg_alpha 10.0 \
  --cluster_vicreg_fg_pixels 1 \
  --cluster_vicreg_momentum 0.99 \
  --cluster_vicreg_min_mass 1e-3 \
  --cluster_vicreg_inv_weight 1.0 \
  --cluster_vicreg_var_weight 1.0 \
  --cluster_vicreg_cov_weight 0.04

echo "=========================================="
echo "Finished $(date)"
ls -lh $OUT
echo "=========================================="
