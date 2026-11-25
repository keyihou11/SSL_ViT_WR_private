#!/bin/bash -l
#SBATCH --job-name=agg_embed_analysis
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=2:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/agg_embed_analysis_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/agg_embed_analysis_%j.err
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/woody/iwi5/iwi5390h/logs

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

python3 -u analysis_aggregated_embeddings.py \
  --docset_name fg_VLAD \
  --split test \
  --out_dir /home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/aggregated_embedding_analysis \
  --pca_dim 384 \
  --max_writers 30 \
  --docs_per_writer 0 \
  --methods pca tsne umap \
  --perplexities 30 80 150 \
  --early_exaggeration 16 \
  --umap_neighbors 15 50 100 \
  --umap_min_dist 0.05
