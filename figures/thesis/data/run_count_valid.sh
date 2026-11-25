#!/bin/bash -l
#SBATCH --job-name=ch3_validk
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --time=01:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/ch3_validk_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/ch3_validk_%j.err
#SBATCH --export=NONE
set -euo pipefail
unset SLURM_EXPORT_ENV
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate ssl-vit-wr
cd /home/hpc/b292dc/b292dc24/SSL_ViT_WR
python figures/thesis/data/count_valid_clusters.py
