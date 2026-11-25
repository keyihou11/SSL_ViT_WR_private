#!/bin/bash -l
#SBATCH --job-name=migrate_ws
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --time=12:00:00
#SBATCH --output=/home/atuin/b292dc/b292dc24/logs/migrate_ws_%j.out
#SBATCH --error=/home/atuin/b292dc/b292dc24/logs/migrate_ws_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=keyi.hou@fau.de
#SBATCH --export=NONE

# Move the inode-heavy dirs off atuin ($WORK, group file quota) into the
# anvme workspace, leaving a symlink at the old path so scripts keep working.
# Safe to resubmit: rsync resumes, and dirs already turned into symlinks are skipped.

set -uo pipefail
unset SLURM_EXPORT_ENV

SRC=/home/atuin/b292dc/b292dc24
WS=$(ws_find ssl_vit_wr)
[ -n "$WS" ] || { echo "workspace ssl_vit_wr not found"; exit 1; }
cd "$SRC"

for d in SSL_ViT_WR_data SSL_ViT_WR_runs; do
  if [ -L "$d" ]; then
    echo "skip (already a symlink): $d -> $(readlink "$d")"
    continue
  fi
  echo "[$(date)] rsync $d"
  mkdir -p "$WS/$d"
  rsync -a "$d/" "$WS/$d/" || { echo "FAILED rsync: $d"; exit 1; }

  echo "[$(date)] verify $d"
  diff=$(rsync -a --dry-run --itemize-changes "$d/" "$WS/$d/")
  if [ -n "$diff" ]; then
    echo "NOT removing $d, copy differs:"; echo "$diff" | head -20
    exit 1
  fi

  echo "[$(date)] replace $d with symlink"
  rm -rf "$d" && ln -s "$WS/$d" "$d" || { echo "FAILED rm/ln: $d"; exit 1; }
  echo "done: $d -> $(readlink "$d")"
done

echo "[$(date)] all done"
ls -l "$SRC"
du --inodes -s "$SRC"
