#!/usr/bin/env bash
# 추가 val에서 TUM이 NORM으로 예측된 사진 그림 만들기 (view_tum_as_norm.py). 재학습 없음. 사진 읽기만 하므로 GPU는 쓰지 않지만 다른 job처럼 GPU 노드에서 돌린다.
# master에서는 sbatch 제출만:
#   cd $REPO && sbatch --partition=batch_ce_ugrad --account=ugrad_ce code/hyeona/view_tum_as_norm.sbatch
#SBATCH --job-name=tumnorm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

REPO="${REPO:-/data/$USER/capstone-kpu-main}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
LOGITS="${LOGITS:-/data/$USER/extval_all/logits}"
OUT="${OUT:-/data/$USER/tum_norm_out}"
SPLIT="${SPLIT:-}"   # ext_split.json 경로. 비우면 저장소의 code/bomin/ext_val/ext_split.json
PY="${PY:-/data/$USER/envs/capstone-v2/bin/python}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
"$PY" code/hyeona/view_tum_as_norm.py \
  --logits "$LOGITS" --out "$OUT" ${SPLIT:+--split "$SPLIT"} \
  --base "wce_*_P2-cos_*,cb_*_P2-cos_*" --strong "wce_*_P2-cos-sj-strong_*,cb_*_P2-cos-sj-strong_*" \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache"
