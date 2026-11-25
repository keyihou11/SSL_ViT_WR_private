#!/bin/bash -l
#SBATCH --job-name=infer_regstride22
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=12:00:00
#SBATCH --output=/home/woody/iwi5/iwi5390h/logs/infer_regstride22_%j.out
#SBATCH --error=/home/woody/iwi5/iwi5390h/logs/infer_regstride22_%j.err
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/woody/iwi5/iwi5390h/logs
mkdir -p /home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17

source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

python3 -u main_cmd.py \
    --train=false \
    --force_keypoints=true \
    --extract=true \
    --arch=vit_small \
    --patch_size=16 \
    --extract_train=true \
    --extract_test=true \
    --extract_all=false \
    --extract_threshold_foreground=10 \
    --aggregate=true \
    --aggregate_all=false \
    --aggregate_bvlad=false \
    --aggregate_cls=true \
    --aggregate_fg=true \
    --aggregate_vlad=true \
    --aggregate_sum=true \
    --aggregate_vlad_centroids=100 \
    --retrieval=true \
    --stride_factor_eval=0.1 \
    --dataset_window_size=224 \
    --model_image_size=224 \
    --dataset_stride=22 \
    --checkpoint=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_outputs/attmask_rawfgsigreg_vitsmall_e100_bs128_lam0001_s128_tok4096_fp32/checkpoint0099.pth \
    --train_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
    --test_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized \
    --dump_run=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_runs/icdar17/attmask_realregvitsmall_e100_bs128_stride22 \
    --incremental_pca_batchsize=0 \
    --eval_pca_dims=384 \
    --model_checkpoint_loadmode=dino \
    --force_single_shot=false \
    --label_authorid_stopchar=-