#!/usr/bin/env bash
# 보민 v2 run 25개의 last.pt를 val_select와 ext_val(공식 test의 절반)에서 다시 잰다. 재학습 없음.
# master에서는 sbatch 제출만:  sbatch -p batch_ce_ugrad code/bomin/ext_val/extval.sbatch
#SBATCH --job-name=extval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

REPO="${REPO:-/data/$USER/capstone-kpu-main}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
ARTIFACTS="${ARTIFACTS:-/data/$USER/pm224_v2_artifacts}"
OUT="${OUT:-/data/$USER/extval_out}"
PY="${PY:-python}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
"$PY" code/bomin/ext_val/eval_extval.py \
  --runs 'results/bomin/*/*_tum_0050_*_r101_*/run.json' \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$ARTIFACTS" --out "$OUT"
