#!/bin/bash -l
#SBATCH --job-name=bull_cap2000
#SBATCH --gres=gpu:a40:2
#SBATCH --partition=a40
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/bull_cap2000_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/bull_cap2000_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd ~/SSL_ViT_WR
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# The last alignable difference with arXiv 2605.30235.
#
# They state "We use 2000 patches per sample for aggregation" -- 2000 local embeddings
# pooled by VLAD, not 2000 crops (the sentence follows "We evaluate different aggregation
# schemes of the local patch embeddings"). This repo pools every foreground token, which
# on BullingerDB at stride 224 is a median of 5700 per page: 2.85x their budget. VLAD
# generally improves with more descriptors, so part of our margin over their 78.3 may be
# that, and capping is the only way to find out.
#
# Everything else in their AttMask row already matches, because they say "For all methods,
# we follow the schemes proposed in the original work" and "We only aggregate foreground
# tokens as proposed in the original work" -- the original work being this repo. The
# 32x32 SIFT-keypoint patches belong to their ResNet / ViT-4/8 baselines, not AttMask;
# chasing those would have cost 2-3 days and ~1.6 TB for nothing.
#
# Remaining unalignable: they binarize with Gatos, we use Sauvola.
#
# Extract once, then aggregate twice from the same features -- uncapped and capped -- so
# the two differ in exactly one setting and the comparison is paired.

BASE=/anvme/workspace/b292dc24-ssl_vit_wr/SSL_ViT_WR_runs/bullingerdb/cap_study
DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary
CKPT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint.pth

N_EMPTY=$(find "$DATA/train" "$DATA/test" -type f -size 0 | wc -l)
if [ "$N_EMPTY" -ne 0 ]; then echo "ERROR: $N_EMPTY zero-byte image(s)"; exit 1; fi

common=(--train=false --arch=vit_small --patch_size=16
        --extract_threshold_foreground=10
        --aggregate_cls=false --aggregate_fg=true --aggregate_all=false
        --aggregate_sum=false --aggregate_vlad=true --aggregate_supervlad=true
        --aggregate_bvlad=false --aggregate_supervised=false
        --aggregate_vlad_centroids=100 --aggregate_supervlad_topk=5 --aggregate_supervlad_alpha=10.0
        --stride_factor_eval=1.0 --dataset_window_size=224 --model_image_size=224
        --checkpoint="$CKPT"
        --train_images="$DATA/train" --test_images="$DATA/test"
        --incremental_pca_batchsize=0 --eval_pca_dims=384
        --model_checkpoint_loadmode=dino --force_single_shot=false
        --label_authorid_stopchar=_)

echo "########## 1/2  uncapped (all foreground tokens, ~5700/page)"
python3 -u main_cmd.py "${common[@]}" \
  --extract=true --force_keypoints=true --aggregate=true --retrieval=true \
  --aggregate_max_descriptors=0 \
  --dump_run="$BASE/uncapped"

echo
echo "########## 2/2  capped at 2000 (the paper's budget), reusing the same features"
mkdir -p "$BASE/capped2000"
for d in features_train features_test; do
  [ -e "$BASE/capped2000/$d" ] || ln -s "$BASE/uncapped/$d" "$BASE/capped2000/$d"
done
python3 -u main_cmd.py "${common[@]}" \
  --extract=false --aggregate=true --retrieval=true \
  --aggregate_max_descriptors=2000 \
  --dump_run="$BASE/capped2000"

echo
echo "########## results"
for v in uncapped capped2000; do
  echo "--- $v"; grep -aE "Evaluating|^test_" "$BASE/$v/results.log" || true
done
echo
echo "paper (in-domain SSL, Gatos, 2000 descriptors/page, PCA 512): mAP 78.3 nDCG 90.3 Top-1 95.6"
