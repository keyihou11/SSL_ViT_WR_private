#!/bin/bash -l
#SBATCH --job-name=var_extract
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --time=12:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/var_extract_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/var_extract_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# Stage 1 of the variance study: extract patch-token features ONCE and keep them.
#
# The question is whether fg_SuperVLAD's 79.74 mAP is separable from the paper's 78.3.
# Feature extraction is deterministic given the backbone, so it contributes no variance
# and must not be repeated: the only stochastic step in the pipeline is VLAD's codebook,
# aggregators.py building MiniBatchKMeans(n_init=1) with no random_state while neither
# main_cmd.py nor pipeline.py seeds numpy. Each aggregation run therefore draws a fresh
# codebook by itself, with no code change needed.
#
# Runs on a40, not a100. The baseline's identical extraction peaked at 3.3 GB of GPU
# memory at 52% utilisation -- the bottleneck is CPU-side cropping and I/O, not the
# GPU -- so a 48 GB a40 is ample. It also avoids a scheduling trap: jobs land with
# Features=a100_40, and the a100 nodes carrying free GPUs are the a100_80 half, so an
# a100 request sat Pending for four hours behind a partition that was, for its own
# feature subset, full. a40 had 16 free GPUs and nothing queued.

# Splitting extraction from aggregation is only safe because page_id -- the key under
# which features are written and read back -- is now assigned from a sorted listing
# (misc/documentSet.py). Before that it came from os.walk order, which is not guaranteed
# stable across processes and would have misaligned pages to features silently.

CHECKPOINT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint.pth
DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary
DUMP=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/bullingerdb/variance/features

N_EMPTY=$(find "$DATA/train" "$DATA/test" -type f -size 0 | wc -l)
if [ "$N_EMPTY" -ne 0 ]; then echo "ERROR: $N_EMPTY zero-byte image(s)"; exit 1; fi

echo "=========================================="
echo "Variance study, stage 1: feature extraction only"
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME   start $(date)"
echo "Output: $DUMP  (expect ~226 GB: 179 GB test + 47 GB train)"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false --extract=true --aggregate=false --retrieval=false \
    --force_keypoints=true \
    --arch=vit_small --patch_size=16 \
    --extract_train=true --extract_test=true --extract_all=false \
    --extract_threshold_foreground=4 \
    --stride_factor_eval=1.0 \
    --dataset_window_size=224 --model_image_size=224 \
    --checkpoint="$CHECKPOINT" \
    --train_images="$DATA/train" --test_images="$DATA/test" \
    --dump_run="$DUMP" \
    --model_checkpoint_loadmode=dino \
    --force_single_shot=false \
    --label_authorid_stopchar=_

echo "=========================================="
echo "Finished $(date)"
du -sh "$DUMP"/features_train "$DUMP"/features_test
echo "=========================================="
