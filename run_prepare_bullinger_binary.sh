#!/bin/bash -l
#SBATCH --job-name=bullinger_binarize
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/bullinger_binarize_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/bullinger_binarize_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

IN_TRAIN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr/train
OUT_TRAIN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary/train

echo "=========================================="
echo "Sauvola-binarizing BullingerDB train split to match icdar2017-training-binary"
echo "convention (ink < local threshold -> 255/white, background -> 0/black)."
echo "window_size=25, matching prepare_data.py's process_image() used for ICDAR17."
echo "Job ID: $SLURM_JOB_ID   CPUs: $SLURM_CPUS_PER_TASK"
echo "In:  $IN_TRAIN"
echo "Out: $OUT_TRAIN"
echo "Start time: $(date)"
echo "=========================================="

python prepare_data.py "$IN_TRAIN" "$OUT_TRAIN" --window_size 25 --max_workers "$SLURM_CPUS_PER_TASK"

echo "=========================================="
echo "Job finished: $(date)"
echo "Output file count: $(ls "$OUT_TRAIN" | wc -l) (input had $(ls "$IN_TRAIN" | wc -l))"
echo "=========================================="
