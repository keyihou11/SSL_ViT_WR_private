#!/bin/bash -l
#SBATCH --job-name=bull_c2k_p512
#SBATCH --gres=gpu:a40:2
#SBATCH --partition=a40
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/bull_c2k_p512_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/bull_c2k_p512_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd ~/SSL_ViT_WR
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# The last cell of the 2x2: both of arXiv 2605.30235's settings at once.
#
#                         PCA 384      PCA 512
#   all tokens (~5700)     80.50        80.85      <- what we had been reporting
#   capped at 2000         79.10        THIS
#
# Capping alone cost 1.40 mAP and moving 384->512 gained 0.36, so this cell should land
# near 79.4 -- but that is arithmetic on two separate runs, and a paper cannot quote an
# estimate. Running it makes the headline comparison a measurement.
#
# Reuses cap_study/uncapped's features by symlink; nothing is re-extracted.
# Only remaining difference from the paper after this: Gatos vs Sauvola binarization.

BASE=/anvme/workspace/b292dc24-ssl_vit_wr/SSL_ViT_WR_runs/bullingerdb/cap_study
DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary
OUT="$BASE/capped2000_pca512"

for d in features_train features_test; do
  [ -d "$BASE/uncapped/$d" ] || { echo "ERROR: $BASE/uncapped/$d missing"; exit 1; }
done
mkdir -p "$OUT"
for d in features_train features_test; do
  [ -e "$OUT/$d" ] || ln -s "$BASE/uncapped/$d" "$OUT/$d"
done

python3 -u main_cmd.py \
  --train=false --extract=false --aggregate=true --retrieval=true \
  --arch=vit_small --patch_size=16 \
  --extract_threshold_foreground=10 \
  --aggregate_cls=false --aggregate_fg=true --aggregate_all=false \
  --aggregate_sum=false --aggregate_vlad=true --aggregate_supervlad=true \
  --aggregate_bvlad=false --aggregate_supervised=false \
  --aggregate_vlad_centroids=100 --aggregate_supervlad_topk=5 --aggregate_supervlad_alpha=10.0 \
  --aggregate_max_descriptors=2000 \
  --stride_factor_eval=1.0 --dataset_window_size=224 --model_image_size=224 \
  --checkpoint=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint.pth \
  --train_images="$DATA/train" --test_images="$DATA/test" \
  --dump_run="$OUT" \
  --incremental_pca_batchsize=0 --eval_pca_dims=512 \
  --model_checkpoint_loadmode=dino --force_single_shot=false \
  --label_authorid_stopchar=_

echo
echo "########## the 2x2, test mAP"
for v in uncapped capped2000 capped2000_pca512; do
  [ -f "$BASE/$v/results.log" ] && { echo "--- $v"; grep -aE "Evaluating|^test_" "$BASE/$v/results.log"; }
done
echo
echo "paper (in-domain SSL): mAP 78.3  nDCG 90.3  Top-1 95.6"
