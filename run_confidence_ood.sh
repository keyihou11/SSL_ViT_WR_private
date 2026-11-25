#!/bin/bash -l
#SBATCH --job-name=conf_ood
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/conf_ood_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/conf_ood_%j.err
#SBATCH --export=NONE

# Out-of-domain part of the retrieval-confidence analysis: re-aggregate an in-domain run and a
# sample of another dataset's pages with ONE codebook (build_ood_encodings.py), then rank the
# foreign pages against the in-domain test gallery (analyze_retrieval_confidence.py
# --encodings_npz). Both runs must come from the same checkpoint and foreground threshold.
#
# Usage: sbatch run_confidence_ood.sh IN_RUN OOD_RUN OOD_NAME OUT_DIR [extra analyze args...]

set -euo pipefail
unset SLURM_EXPORT_ENV

IN_RUN=${1:?usage: IN_RUN OOD_RUN OOD_NAME OUT_DIR [args]}
OOD_RUN=${2:?}
OOD_NAME=${3:?}
OUT_DIR=${4:?}
shift 4

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr
cd /home/hpc/b292dc/b292dc24/SSL_ViT_WR

mkdir -p "$OUT_DIR"
if [ ! -e "$OUT_DIR/encodings.npz" ]; then
  python build_ood_encodings.py --in_run "$IN_RUN" --ood_run "$OOD_RUN" --ood_name "$OOD_NAME" \
      --out "$OUT_DIR/encodings" --workers "$SLURM_CPUS_PER_TASK"
fi
python analyze_retrieval_confidence.py --encodings_npz "$OUT_DIR/encodings.npz" --out_dir "$OUT_DIR" \
    --workers "$SLURM_CPUS_PER_TASK" "$@"
