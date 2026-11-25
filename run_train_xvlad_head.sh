#!/bin/bash -l
#SBATCH --job-name=xvlad_head
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --time=04:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/xvlad_head_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/xvlad_head_%j.err
#SBATCH --export=NONE

# Train an X-VLAD head (Tim's icdar17_xvlad_n4 config) on the frozen fg tokens an
# earlier run_infer_sigreg_stride224.sh run extracted, and score it on ICDAR17 test.
#
# Usage: sbatch run_train_xvlad_head.sh SOURCE_RUN_NAME SEED VARIANT [EXTRA_ARGS...]
#   SOURCE_RUN_NAME: a run dir under SSL_ViT_WR_runs/icdar17 holding features_{train,test}
#   VARIANT: codenorm (Tim's code: one L2 over the concatenated heads) or
#            perheadnorm (paper Sec. 4.2: L2 per head before concatenating)
#   EXTRA_ARGS are passed to train_xvlad_head.py (e.g. --epochs=2 for a smoke test).

set -euo pipefail
unset SLURM_EXPORT_ENV

USAGE="usage: SOURCE_RUN_NAME SEED VARIANT [EXTRA_ARGS...]"
SRC_NAME=${1:?$USAGE}
SEED=${2:?$USAGE}
VARIANT=${3:?$USAGE}
shift 3
case "$VARIANT" in
  codenorm) PER_HEAD=false ;;
  perheadnorm) PER_HEAD=true ;;
  *) echo "ERROR: VARIANT must be codenorm or perheadnorm" >&2; exit 1 ;;
esac
RUNS=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17
SRC=$RUNS/$SRC_NAME
OUT=$RUNS/xvlad_head/${SRC_NAME}/${VARIANT}_seed${SEED}

for d in features_train/fg features_test/fg; do
  if [ ! -d "$SRC/$d" ]; then echo "ERROR: $SRC/$d missing" >&2; exit 1; fi
done
if [ -e "$OUT/results.log" ]; then echo "Refusing to reuse $OUT (results.log exists)" >&2; exit 1; fi

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

echo "=========================================="
echo "X-VLAD head ($VARIANT) on $SRC_NAME, seed $SEED"
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME   start $(date)"
echo "Output: $OUT"
echo "=========================================="

python3 -u train_xvlad_head.py \
    --features_run="$SRC" \
    --output_dir="$OUT" \
    --seed="$SEED" \
    --per_head_norm=$PER_HEAD \
    "$@"

echo "=========================================="
echo "Finished $(date)"
grep -a "^Evaluating\|^test_" "$OUT/results.log" || true
echo "=========================================="
