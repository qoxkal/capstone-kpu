#!/usr/bin/env bash
# baseline v2 학습 job 템플릿. 자원·파티션은 각자 계정에 맞게 채운다 (`show-assoc`로 확인).
#SBATCH --job-name=v2_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/%x_%j.out
# #SBATCH --partition=<내 파티션>      # 예: 튜토리얼의 표 기준. 값을 추측해서 커밋하지 않는다.
# #SBATCH -w <노드>                    # 로컬 디스크 여유가 있는 노드를 고정할 때만
#
# 사용 예 (master에서는 sbatch 제출만):
#   OWNER=hyeona METHOD=ce COND=tum_0050 SUBSET=r101 EXPOSURE=4 SOURCE=orig SEED=11 \
#     sbatch scripts/seraph/run_v2.sbatch
# 생성본(C): SOURCE=gen GEN_VERSION=dmix_v1 도 지정. Mixup(D): MIXUP=1. 가중 손실 + EXPOSURE>1: WEIGHT_BASIS=unique
set -euo pipefail

: "${OWNER:?OWNER}" "${METHOD:?METHOD}" "${COND:?COND}" "${SUBSET:?SUBSET}" "${SEED:?SEED}"
EXPOSURE="${EXPOSURE:-1}"
SOURCE="${SOURCE:-orig}"
PROTOCOL="${PROTOCOL:-configs/protocol_p2.json}"
REPO="${REPO:-/data/$USER/capstone-kpu-main}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
ARTIFACTS="${ARTIFACTS:-/data/$USER/pm224_v2_artifacts}"
WEIGHTS="${WEIGHTS:-/data/$USER/torch_home/resnet18-f37072fd.pth}"
PY="${PY:-python}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
"$PY" tools/check_data_v2.py --manifests data_manifests/pm224_v2_p11

EXTRA=()
if [ "$SOURCE" = "gen" ]; then
  : "${GEN_VERSION:?GEN_VERSION}"
  EXTRA+=(--sample-source gen --gen-root "$LOCAL/pm224_v2_generated/$GEN_VERSION"
          --gen-manifest "generated_manifests/$GEN_VERSION/$SUBSET/generated.csv"
          --gen-binding "generated_manifests/$GEN_VERSION/$SUBSET/binding_${COND}.json")
fi
if [ "${MIXUP:-0}" = 1 ]; then EXTRA+=(--mixup); fi
if [ -n "${WEIGHT_BASIS:-}" ]; then EXTRA+=(--weight-basis "$WEIGHT_BASIS"); fi
if [ "${RESUME:-0}" = 1 ]; then EXTRA+=(--resume); fi
if [ -n "${SMOKE_UPDATES:-}" ]; then EXTRA+=(--smoke-updates "$SMOKE_UPDATES"); fi

"$PY" code/v2/train.py --protocol "$PROTOCOL" --manifests data_manifests/pm224_v2_p11 \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$ARTIFACTS" --weights "$WEIGHTS" \
  --owner "$OWNER" --method "$METHOD" --cond "$COND" --subset "$SUBSET" --exposure "$EXPOSURE" --seed "$SEED" \
  "${EXTRA[@]}"
