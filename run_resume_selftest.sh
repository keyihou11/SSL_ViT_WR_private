#!/bin/bash -l
#SBATCH --job-name=resume_test
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --time=02:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/resume_test_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/resume_test_%j.err
#SBATCH --export=NONE

set -euo pipefail
unset SLURM_EXPORT_ENV
cd /home/hpc/b292dc/b292dc24/SSL_ViT_WR_vicreg
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-GNU}"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ssl-vit-wr

# End-to-end check that the stride-32 chain can actually resume. Reading the code shows
# cluster_vicreg_loss, optimizer, fp16_scaler and epoch are all in save_dict and in
# restart_from_checkpoint's kwargs, and a CPU round-trip confirmed the centroids and the
# initialized flag survive state_dict(). What that cannot confirm is whether the
# optimizer moment estimates and the GradScaler scale come back live -- if they did not,
# training would continue but the loss would jump at the resume boundary.
#
# Runs on the real 1182-page training split, not a subset. A first attempt used 24
# symlinked pages and crashed inside eval_writerretrieval with a device-side index
# assert before it ever reached the resume phase -- with that few pages the evaluation's
# page bookkeeping goes out of range. overlap 0.0 keeps each epoch to ~41k patches, so
# two epochs are still quick.
#
# So: train 2 epochs fresh, then resume in a NEW process and run 2 more. If the resume
# path works the loss at epoch 2 continues the trend from epoch 1 rather than bouncing
# back toward its value at epoch 0.

OUT=/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/_resume_selftest
DATA=/home/woody/iwi5/iwi5390h/SSL_ViT_WR_data/datasets/icdar17/train_binary/icdar2017-training-binary
rm -rf "${OUT:?}"
mkdir -p "$OUT"

COMMON="--data_path $DATA --output_dir $OUT --arch vit_small --patch_size 16
  --warmup_epochs 1 --lr 0.002 --batch_size_per_gpu 128 --num_workers 4
  --augmentation morph --eval_every 1000 --saveckp_freq 1000 --use_fp16 true
  --window_size 256 --overlap 0.0 --at_least_white 0.0
  --use_cluster_vicreg true --cluster_vicreg_lambda 0.01 --cluster_vicreg_clusters 100
  --cluster_vicreg_topk 5 --cluster_vicreg_alpha 10.0 --cluster_vicreg_fg_pixels 1
  --cluster_vicreg_momentum 0.99 --cluster_vicreg_min_mass 1e-3"

echo "########## PHASE A: 从零训练 2 epoch"
torchrun --standalone --nnodes=1 --nproc_per_node=1 attmask/main_attmask_cluster_vicreg.py \
  $COMMON --epochs 2
cp "$OUT/log.txt" "$OUT/log_phaseA.txt"
python3 -c "
import torch; c=torch.load('$OUT/checkpoint.pth',map_location='cpu',weights_only=False)
print('PHASE A 结束: epoch =', c['epoch'], '| checkpoint 内的键 =', sorted(c.keys()))
print('  质心范数均值 =', c['cluster_vicreg_loss']['centroids'].norm(dim=1).mean().item())
print('  fp16 scaler scale =', c.get('fp16_scaler',{}).get('scale'))
"

echo
echo "########## PHASE B: 新进程加载 checkpoint, 续跑到 4 epoch"
torchrun --standalone --nnodes=1 --nproc_per_node=1 attmask/main_attmask_cluster_vicreg.py \
  $COMMON --epochs 4 --load_from checkpoint.pth

echo
echo "########## 判定"
python3 - <<'PY'
import json, torch
OUT="/home/atuin/b292dc/b292dc24/SSL_ViT_WR_outputs/_resume_selftest"
rows=[json.loads(l) for l in open(f"{OUT}/log.txt")]
print(f"{'epoch':>6s} {'loss':>10s} {'cls':>9s} {'patch':>9s} {'cluster_vicreg':>15s} {'lr':>10s}")
for r in rows:
    print(f"{r['epoch']:6d} {r['train_loss']:10.4f} {r.get('train_cls',0):9.4f} {r.get('train_patch',0):9.4f} "
          f"{r.get('train_cluster_vicreg',0):15.4f} {r['train_lr']:10.6f}")
c=torch.load(f"{OUT}/checkpoint.pth",map_location='cpu',weights_only=False)
print(f"\nPHASE B 结束: epoch = {c['epoch']} (期望 4)")
print(f"  质心范数均值 = {c['cluster_vicreg_loss']['centroids'].norm(dim=1).mean().item():.6f}")
if len(rows) >= 4:
    d01 = abs(rows[1]['train_loss'] - rows[0]['train_loss'])
    d12 = abs(rows[2]['train_loss'] - rows[1]['train_loss'])
    print(f"\n  epoch0->1 loss 变化 {d01:.4f}   epoch1->2 (续训边界) 变化 {d12:.4f}")
    print(f"  判定: {'连续, 续训正常' if d12 <= 3*max(d01,1e-3) else '边界处有跳变 —— 续训可能丢了优化器状态'}")
else:
    print("  日志行数不足, 无法判定")
PY
