#!/bin/bash -l
#SBATCH --job-name=conf_ana
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/conf_ana_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/conf_ana_%j.err
#SBATCH --export=NONE

# Retrieval-confidence analysis (analyze_retrieval_confidence.py) on a finished run's saved
# docsets. Post-hoc only: no training, no feature extraction. CPU work; the a40 is only there
# because alex has no CPU partition.
#
# Usage: sbatch run_confidence_analysis.sh RUN_DIR OUT_DIR [extra analyze args...]
#   e.g. sbatch run_confidence_analysis.sh $RUNS/icdar17/paperstride32_baseline_final_paperproto_stride56 \
#            $RUNS/confidence/icdar17_paperproto_stride56 --methods fg_VLAD fg_SuperVLAD --ink

set -euo pipefail
unset SLURM_EXPORT_ENV

RUN_DIR=${1:?usage: RUN_DIR OUT_DIR [args]}
OUT_DIR=${2:?usage: RUN_DIR OUT_DIR [args]}
shift 2

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr
cd /home/hpc/b292dc/b292dc24/SSL_ViT_WR

python analyze_retrieval_confidence.py --run_dir "$RUN_DIR" --out_dir "$OUT_DIR" \
    --workers "$SLURM_CPUS_PER_TASK" "$@"
