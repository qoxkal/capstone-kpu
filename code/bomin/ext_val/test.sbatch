#!/usr/bin/env bash
# 희소 클래스 돌리기 최종 test 평가 (한 번만). 선택 잠금 파일이 커밋돼 있어야 실행된다. 재학습 없음.
# master에서는 sbatch 제출만:
#   RUNS='results/<owner>/<method>/*_0050_s*_r101_A_P2-cos*/run.json <다른 패턴>' PY=<python 경로> sbatch -p batch_ce_ugrad code/bomin/ext_val/test.sbatch
# 출력: OUT(기본 /data/$USER/final_test)에 run별 JSON(지표)과 logits(서버에만). 같은 OUT에서 이미 연 run은 건너뛴다.
#SBATCH --job-name=final_test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

: "${RUNS:?RUNS (따옴표로 감싼 run.json glob)}"
REPO="${REPO:-/data/$USER/capstone-kpu-main}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
ARTIFACTS="${ARTIFACTS:-/data/$USER/pm224_v2_artifacts}"
OUT="${OUT:-/data/$USER/final_test}"
PY="${PY:-python}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
read -ra RUN_GLOBS <<< "$RUNS"   # 공백으로 여러 패턴을 줄 수 있다 (패턴 자체는 python이 펼침)
"$PY" code/bomin/ext_val/eval_test.py --runs "${RUN_GLOBS[@]}" \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$ARTIFACTS" --out "$OUT"
