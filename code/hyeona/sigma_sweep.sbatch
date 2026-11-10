#!/usr/bin/env bash
# 평가 색 변화 강도 sigma별 평가 (eval_sigma_sweep.py). 재학습 없음. extval.sbatch와 같은 환경 변수를 쓴다.
# master에서는 sbatch 제출만:
#   cd $REPO && REPO=... PY=/data/$USER/envs/capstone-v2/bin/python sbatch --partition=batch_ce_ugrad --account=ugrad_ce code/hyeona/sigma_sweep.sbatch
#SBATCH --job-name=sigsweep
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
OUT="${OUT:-/data/$USER/sigma_sweep_out}"
RUNS="${RUNS:-results/hyeona/*/*_tum_0050_*_r101_*P2-cos*/run.json}"
REF="${REF:-}"
PY="${PY:-python}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
"$PY" code/hyeona/eval_sigma_sweep.py \
  --runs "$RUNS" --expect-runs 30 \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$ARTIFACTS" --out "$OUT" ${REF:+--reference-csv $REF}
