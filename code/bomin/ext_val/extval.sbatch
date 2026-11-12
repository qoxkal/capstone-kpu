#!/usr/bin/env bash
# v2 run의 last.pt를 val_select(원래 val), val_select_cs(색 변화 val), ext_val(공식 test 절반)에서 다시 잰다. 재학습 없음.
# master에서는 sbatch 제출만:  PY=/data/$USER/envs/v2/bin/python sbatch -p batch_ce_ugrad code/bomin/ext_val/extval.sbatch
# 흑백 평가 추가: EXTRA_ARGS=--gray
# 평가할 run 바꾸기: RUNS='results/bomin/ce/*_s11_r101_*P2-cos*/run.json' (따옴표 필수), 출력 폴더: OUT=...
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
RUNS="${RUNS:-results/bomin/*/*_tum_0050_*_r101_*/run.json}"
PY="${PY:-python}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
"$PY" code/bomin/ext_val/eval_extval.py \
  --runs "$RUNS" \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$ARTIFACTS" --out "$OUT" ${EXTRA_ARGS:-}
