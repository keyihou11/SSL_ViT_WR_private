#!/bin/bash -l
#SBATCH --job-name=bull_sigreg
#SBATCH --gres=gpu:a40:2
#SBATCH --partition=a40
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/bull_sigreg_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/bull_sigreg_%j.err
#SBATCH --export=NONE

# Zero-shot transfer of a train-stride-32 (+SIGReg) ICDAR17 backbone to BullingerDB,
# with every inference setting identical to the control in bullingerdb/cap_study
# (attmask_vitsmall_w256_paperstride32_peaklr005, final checkpoint), so the two are a
# paired comparison that differs only in the backbone:
#   uncapped/            all fg tokens, PCA 384    (= run_bullinger_cap2000.sh, 1/2)
#   capped2000_pca512/   2000 tokens/page, PCA 512 (= run_bullinger_cap2000_pca512.sh;
#                        the paper-aligned headline, control 79.23 / 79.03 mAP)
# then nDCG (2^rel - 1 gain) for the headline cell: score_bullinger_run.py runs
# eval_bullinger_metrics.py --pca 512 on each aggregation.
#
# Usage: sbatch run_bullinger_sigreg_transfer.sh TRAIN_OUT_DIR_NAME
#   TRAIN_OUT_DIR_NAME: a dir under SSL_ViT_WR_outputs; its final checkpoint.pth is used.

set -euo pipefail
unset SLURM_EXPORT_ENV

NAME=${1:?usage: TRAIN_OUT_DIR_NAME}
CKPT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/$NAME/checkpoint.pth
BASE=/anvme/workspace/b292dc24-ssl_vit_wr/SSL_ViT_WR_runs/bullingerdb/sigreg_transfer/$NAME
DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary

[ -f "$CKPT" ] || { echo "ERROR: $CKPT missing" >&2; exit 1; }
if [ -e "$BASE/uncapped/results.log" ]; then echo "Refusing to reuse $BASE" >&2; exit 1; fi
N_EMPTY=$(find "$DATA/train" "$DATA/test" -type f -size 0 | wc -l)
if [ "$N_EMPTY" -ne 0 ]; then echo "ERROR: $N_EMPTY zero-byte image(s)" >&2; exit 1; fi

cd ~/SSL_ViT_WR
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

echo "Bullinger transfer of $NAME   job $SLURM_JOB_ID on $SLURMD_NODENAME   $(date)"
echo "checkpoint: $CKPT ($(python3 -c "import torch;print('epoch',torch.load('$CKPT',map_location='cpu',weights_only=False).get('epoch'))"))"

common=(--train=false --arch=vit_small --patch_size=16
        --extract_threshold_foreground=10
        --aggregate_cls=false --aggregate_fg=true --aggregate_all=false
        --aggregate_sum=false --aggregate_vlad=true --aggregate_supervlad=true
        --aggregate_bvlad=false --aggregate_supervised=false
        --aggregate_vlad_centroids=100 --aggregate_supervlad_topk=5 --aggregate_supervlad_alpha=10.0
        --stride_factor_eval=1.0 --dataset_window_size=224 --model_image_size=224
        --checkpoint="$CKPT"
        --train_images="$DATA/train" --test_images="$DATA/test"
        --incremental_pca_batchsize=0
        --model_checkpoint_loadmode=dino --force_single_shot=false
        --label_authorid_stopchar=_)

echo "########## 1/3  extract + uncapped, PCA 384"
python3 -u main_cmd.py "${common[@]}" \
  --extract=true --force_keypoints=true --aggregate=true --retrieval=true \
  --aggregate_max_descriptors=0 --eval_pca_dims=384 \
  --dump_run="$BASE/uncapped"

echo "########## 2/3  capped 2000, PCA 512, same features"
mkdir -p "$BASE/capped2000_pca512"
for d in features_train features_test; do
  [ -e "$BASE/capped2000_pca512/$d" ] || ln -s "$BASE/uncapped/$d" "$BASE/capped2000_pca512/$d"
done
python3 -u main_cmd.py "${common[@]}" \
  --extract=false --aggregate=true --retrieval=true \
  --aggregate_max_descriptors=2000 --eval_pca_dims=512 \
  --dump_run="$BASE/capped2000_pca512"

echo "########## 3/3  nDCG (exp gain), PCA 512"
python3 -u score_bullinger_run.py "$BASE/capped2000_pca512" --pca 512

echo "########## results.log"
for v in uncapped capped2000_pca512; do
  echo "--- $v"; grep -aE "Evaluating|^test_" "$BASE/$v/results.log" || true
done
echo "control capped2000_pca512: fg_SuperVLAD 79.23 / fg_VLAD 79.03 mAP; paper 78.3 / nDCG 90.3 / Top-1 95.6"
