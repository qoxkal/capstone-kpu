#!/usr/bin/env bash
# 헷갈린 사진 미리보기 썸네일을 만든다 (ext_val만, 재학습 없음). master에서는 sbatch 제출만:
#   PY=/data/$USER/anaconda3/envs/capstone/bin/python sbatch -p batch_ce_ugrad code/hyeona/misclassified_examples.sbatch
# 기준 사진만 새로 만들기(logits 불필요): EXTRA="--refs-only"
# 출력 폴더: OUT=...  (기본 /data/$USER/misclassified_out)   방법 바꾸기: METHODS="ce:P2-cos balanced_softmax:P2-cos"
#SBATCH --job-name=misclf
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-00:40:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

REPO="${REPO:-/data/$USER/capstone-kpu-main}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
LOGITS="${LOGITS:-/data/$USER/rare_rotation_extval}"
OUT="${OUT:-/data/$USER/misclassified_out}"
METHODS="${METHODS:-ce:P2-cos balanced_softmax:P2-cos}"
PY="${PY:-python}"
EXTRA="${EXTRA:-}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
# shellcheck disable=SC2086
"$PY" code/hyeona/misclassified_examples.py --logits-root "$LOGITS" --methods $METHODS \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" --out "$OUT" $EXTRA
