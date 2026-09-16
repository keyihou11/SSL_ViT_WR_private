#!/bin/bash -l
#SBATCH --job-name=bullinger_binarize_test
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/bullinger_binarize_test_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/bullinger_binarize_test_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

IN_TEST=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr/test
OUT_TEST=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_data/bullingerdb/bullingerdb-wr-binary/test

echo "=========================================="
echo "Sauvola-binarizing BullingerDB TEST split (16502 pages), same convention as the"
echo "train split (run_prepare_bullinger_binary.sh) and as icdar2017-training-binary:"
echo "ink < local threshold -> 255/white, background -> 0/black. window_size=25."
echo "This polarity is NOT optional -- both misc/documentSet.py's .convert('1') and"
echo "models_vit.py's foreground test (avg2d(x).mean(1) >= n_fg) assume ink=white."
echo "Reference: the train split (4396 pages) took 00:16:59 on 16 CPUs, so ~1h here."
echo "prepare_data.py skips files that already exist, so re-running is safe/resumable."
echo "Job ID: $SLURM_JOB_ID   CPUs: $SLURM_CPUS_PER_TASK"
echo "In:  $IN_TEST"
echo "Out: $OUT_TEST"
echo "Start time: $(date)"
echo "=========================================="

python prepare_data.py "$IN_TEST" "$OUT_TEST" --window_size 25 --max_workers "$SLURM_CPUS_PER_TASK"

echo "=========================================="
echo "Job finished: $(date)"
echo "Output file count: $(ls "$OUT_TEST" | wc -l) (input had $(ls "$IN_TEST" | wc -l))"
echo "=========================================="
