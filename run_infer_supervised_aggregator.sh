#!/bin/bash -l
#SBATCH --job-name=infer_sup_agg
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100
#SBATCH --time=6:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/infer_sup_agg_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/infer_sup_agg_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV

cd ~/SSL_ViT_WR
mkdir -p /home/atuin/b292dc/b292dc24/logs
mkdir -p /home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# Same checkpoint carries BOTH the fine-tuned backbone ('model' key, loaded by
# pipeline.py's load_model()) and the trained aggregator ('aggregator' + 'args'
# keys, loaded by gated_vlad.SupervisedGatedVLAD) -- one --checkpoint covers both.
CHECKPOINT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/sup_agg_gatedvlad_vitsmall_e30_stage2at10/checkpoint.pth
DUMP_RUN=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_runs/icdar17/sup_agg_gatedvlad_vitsmall_e30_stage2at10

echo "=========================================="
echo "Running ViT-Small inference (supervised gated-VLAD aggregator, via main_cmd.py pipeline)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $DUMP_RUN"
echo "=========================================="

python3 -u main_cmd.py \
    --train=false \
    --force_keypoints=false \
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
    --aggregate_supervlad=false \
    --aggregate_supervised=true \
    --aggregate_cls=false \
    --aggregate_fg=true \
    --aggregate_vlad=false \
    --aggregate_sum=false \
    --retrieval=true \
    --stride_factor_eval=0.25 \
    --dataset_window_size=224 \
    --model_image_size=224 \
    --dataset_stride=56 \
    --checkpoint="$CHECKPOINT" \
    --train_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary \
    --test_images=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/test_binary/ScriptNet-HistoricalWI-2017-binarized \
    --dump_run="$DUMP_RUN" \
    --incremental_pca_batchsize=0 \
    --eval_pca_dims=384 \
    --model_checkpoint_loadmode=supervised \
    --force_single_shot=false \
    --label_authorid_stopchar=-

echo "=========================================="
echo "Inference finished: $(date)"
echo "Results: $DUMP_RUN/results.log"
echo "=========================================="
