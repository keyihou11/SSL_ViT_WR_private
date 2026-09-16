#!/bin/bash -l
#SBATCH --job-name=infer_bullinger_s32
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=24:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/infer_bullinger_s32_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/infer_bullinger_s32_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/bullingerdb

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# ICDAR17-pretrained AttMask backbone, 20 epochs at window=256 / overlap=0.875 (stride 32).
# Final teacher_mAP 0.7992 (Top1 0.8604) on ICDAR17 -- the best of all runs, slightly ahead
# of the six 100-epoch runs on woody (best 0.7973).
# NOTE: the directory name says "peaklr005" but config.json and the checkpoint's own args
# both say lr=0.002. The sibling dir attmask2_vitsmall_w256_paperstride32_peaklr005 is the
# one that actually used lr=0.005 -- it collapsed at epoch 0 (mAP 0.057). Do not use it.
# Only checkpoint.pth holds the finished epoch-20 state (numbered ckpts stop at 0018).
CHECKPOINT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/attmask_vitsmall_w256_paperstride32_peaklr005/checkpoint.pth

DATA=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary
DUMP_RUN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/bullingerdb/attmask_paperstride32_icdar17xfer_nostride

# Fail early and loudly rather than silently feeding raw grayscale scans through
# .convert("1") (PIL dithers by default) and the ink=white foreground test.
if [ ! -d "$DATA/test" ]; then
  echo "ERROR: $DATA/test does not exist."
  echo "Run run_prepare_bullinger_test_binary.sh first -- the test split is not binarized yet."
  exit 1
fi
N_TEST=$(ls "$DATA/test" | wc -l)
if [ "$N_TEST" -ne 16502 ]; then
  echo "ERROR: $DATA/test holds $N_TEST files, expected 16502. Binarization incomplete."
  exit 1
fi
# Counting files is NOT sufficient. A binarization job killed mid-write leaves a 0-byte
# file that prepare_data.py's skip_existing then skips on the retry, so the count still
# matches. cv2.imread() returns None for it and keypoints.py:61 dies on img.shape with
# "'NoneType' object has no attribute 'shape'" -- 19 minutes into the run, after the
# whole train split has already been processed. This is exactly how job 4256242 failed.
N_EMPTY=$(find "$DATA/train" "$DATA/test" -type f -size 0 | wc -l)
if [ "$N_EMPTY" -ne 0 ]; then
  echo "ERROR: found $N_EMPTY zero-byte image(s) -- truncated by an interrupted binarization job:"
  find "$DATA/train" "$DATA/test" -type f -size 0
  echo "Delete them and re-run run_prepare_bullinger_test_binary.sh to regenerate."
  exit 1
fi

echo "=========================================="
echo "Cross-domain writer retrieval: ICDAR17-pretrained backbone -> BullingerDB"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $DUMP_RUN"
echo "The BullingerDB splits are writer-disjoint (164 writers / 4396 train pages vs"
echo "632 writers / 16502 test pages, zero overlap), so this is a clean transfer"
echo "evaluation -- train is used only to fit the unsupervised VLAD codebook."
echo "--label_authorid_stopchar=_ : filenames are writerID_letterID_pageNo.png"
echo "NOTE: --dataset_stride is DEAD CODE. pipeline.py:290 computes the real stride as"
echo "model_image_size * stride_factor_eval, so stride_factor_eval=1.0 -> stride 224,"
echo "i.e. non-overlapping windows. This is a deliberately cheap first pass: 16502 test"
echo "pages is ~4.6x ICDAR17's test set, so measure cost here before densifying."
echo "TIME BUDGET: aggregation is single-threaded (both VLAD and SuperVLAD hardcode"
echo "n_workers=1). Measured per-page cost over 20898 pages: cls_VLAD 0.15h, fg_VLAD"
echo "3.84h, cls_SuperVLAD 0.12h, fg_SuperVLAD 5.53h -- about 9.6h for aggregation"
echo "alone, hence the 24h limit (alex per-job maximum) rather than 12h."
echo "=========================================="

python3 -u main_cmd.py \
    --train=false \
    --force_keypoints=true \
    --extract=true \
    --arch=vit_small \
    --patch_size=16 \
    --extract_train=true \
    --extract_test=true \
    --extract_all=false \
    --extract_threshold_foreground=4 \
    --aggregate=true \
    --aggregate_all=false \
    --aggregate_bvlad=false \
    --aggregate_supervlad=true \
    --aggregate_supervised=false \
    --aggregate_cls=true \
    --aggregate_fg=true \
    --aggregate_vlad=true \
    --aggregate_sum=true \
    --aggregate_vlad_centroids=100 \
    --retrieval=true \
    --stride_factor_eval=1.0 \
    --dataset_window_size=224 \
    --model_image_size=224 \
    --checkpoint="$CHECKPOINT" \
    --train_images="$DATA/train" \
    --test_images="$DATA/test" \
    --dump_run="$DUMP_RUN" \
    --incremental_pca_batchsize=0 \
    --eval_pca_dims=384 \
    --model_checkpoint_loadmode=dino \
    --force_single_shot=false \
    --label_authorid_stopchar=_

echo "=========================================="
echo "Inference finished: $(date)"
echo "Results: $DUMP_RUN/results.log"
echo "=========================================="
