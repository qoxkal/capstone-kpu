#!/usr/bin/env bash
# 희소 클래스 돌리기 (adi_0050..str_0050): 한 방법·프로토콜로 8개 조건 × 시드를 차례로 학습하고, 끝나면 다른 출처 val 평가까지 한다.
# 제출 개수 제한이 있어 run 여러 개를 job 하나에서 돈다. 이미 학습이 끝난 run(run.json status=trained/evaluated)은 건너뛰고,
# 중간에 끊긴 run은 --resume으로 이어서 학습한다 → 같은 명령으로 다시 제출하면 남은 것만 돈다.
#SBATCH --job-name=rare_rot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/%x_%j.out
# 파티션·노드·시간 한도는 각자 계정 기준으로 sbatch 옵션에서 정한다 (값을 추측해서 여기 커밋하지 않음).
#
# 사용 예 (master에서는 sbatch 제출만):
#   OWNER=bomin METHOD=ldam_drw PROTOCOL=configs/protocol_p2_cos.json PY=/data/$USER/envs/v2/bin/python \
#     sbatch -p <파티션> -w <노드> --time=<시간> scripts/seraph/rare_rotation.sbatch
# 평가 결과: $OUT/<method>_<protocol>/<run_id>.json (run마다 하나). 같은 폴더의 per_run.csv는 마지막 job 것만 남으니
# 요약은 summarize.py --json-dir 로 run별 JSON을 읽는다.
#   일부만: CONDS="adi_0050 back_0050" SEEDS="11" ...   평가 건너뛰기: SKIP_EVAL=1
# CutMix(학습 처리 옵션): TRAIN_ARGS로 넘기고 LABEL에 run_id의 처리 이름을 적는다 (기본 A).
#   일반 CutMix:          TRAIN_ARGS="--cutmix" LABEL=CM_x1
#   희소 클래스 붙이기:   TRAIN_ARGS="--cutmix --cutmix-source rare" LABEL=CMO_x1
#   + BS 보정 장수 조정: TRAIN_ARGS="--cutmix --cutmix-source rare --cutmix-prob 0.5 --cutmix-bs-counts effective" LABEL=CMOadj_x1
#   같은 클래스 붙이기:   TRAIN_ARGS="--cutmix --cutmix-source same --cutmix-prob 0.5" LABEL=CMS_x1
#   평가 결과는 $OUT/<method>_<protocol>_<LABEL>/ 에 따로 쌓인다 (A는 기존과 같은 $OUT/<method>_<protocol>/).
# 기본 CONDS에 tum_0050도 넣었다: 이미 학습한 TUM run은 건너뛰고 같은 평가 스크립트로만 다시 잰다 (9개 클래스가 한 표에 모임).
# 1 run 약 25분(4,200 update) 기준 새로 학습할 8조건 × 3시드 = 24 run ≈ 10시간. 시간 한도가 짧으면 CONDS를 나눠 여러 번 제출한다.
set -euo pipefail

: "${OWNER:?OWNER}" "${METHOD:?METHOD}" "${PROTOCOL:?PROTOCOL (예: configs/protocol_p2_cos.json)}"
CONDS="${CONDS:-adi_0050 back_0050 deb_0050 lym_0050 muc_0050 mus_0050 norm_0050 str_0050 tum_0050}"
SEEDS="${SEEDS:-11 22 33}"
SUBSET="${SUBSET:-r101}"
REPO="${REPO:-/data/$USER/capstone-kpu-main}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
ARTIFACTS="${ARTIFACTS:-/data/$USER/pm224_v2_artifacts}"
WEIGHTS="${WEIGHTS:-/data/$USER/torch_home/resnet18-f37072fd.pth}"
OUT="${OUT:-/data/$USER/rare_rotation_extval}"
PY="${PY:-python}"
LABEL="${LABEL:-A}"
read -ra TRAIN_EXTRA <<< "${TRAIN_ARGS:-}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
"$PY" tools/check_data_v2.py --manifests data_manifests/pm224_v2_p11
"$PY" tools/build_rare_orders.py --manifests data_manifests/pm224_v2_p11 --subsets "$SUBSET" --verify-existing
PID="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["protocol_id"])' "$PROTOCOL")"

done_run() {  # 같은 방법·조건·시드·프로토콜의 학습 완료 run.json이 있으면 0
  local f
  for f in results/"$OWNER"/"$METHOD"/"${METHOD}_${1}_s${2}_${SUBSET}_${LABEL}_${PID}_"*/run.json; do
    [ -f "$f" ] || continue
    if "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["status"] in ("trained","evaluated") else 1)' "$f"; then
      return 0
    fi
  done
  return 1
}

for COND in $CONDS; do
  for SEED in $SEEDS; do
    if done_run "$COND" "$SEED"; then
      echo "[rare_rot] skip (already trained): $METHOD $COND s$SEED $PID"
      continue
    fi
    echo "[rare_rot] train: $METHOD $COND s$SEED $PID"
    "$PY" code/v2/train.py --protocol "$PROTOCOL" --manifests data_manifests/pm224_v2_p11 \
      --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
      --artifacts-root "$ARTIFACTS" --weights "$WEIGHTS" \
      --owner "$OWNER" --method "$METHOD" --cond "$COND" --subset "$SUBSET" --seed "$SEED" --resume \
      ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"}
  done
done

if [ "${SKIP_EVAL:-0}" != 1 ]; then
  RUNS=()
  for COND in $CONDS; do
    for SEED in $SEEDS; do
      RUNS+=("results/$OWNER/$METHOD/${METHOD}_${COND}_s${SEED}_${SUBSET}_${LABEL}_${PID}_*/run.json")
    done
  done
  "$PY" code/bomin/ext_val/eval_extval.py --runs "${RUNS[@]}" \
    --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
    --artifacts-root "$ARTIFACTS" --out "$OUT/${METHOD}_${PID}$([ "$LABEL" = A ] || echo "_$LABEL")"
fi
