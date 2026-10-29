#!/usr/bin/env bash
# 계산 노드 로컬 디스크에 전달본(pathmnist224_TUM_seed11)을 준비하고 v2 manifest와 대조한다.
# 사람이 할당받은 job(srun/sbatch) 안에서 실행한다. master 노드·AI 에이전트 실행 금지 (AGENTS.md §0).
#
#   bash scripts/seraph/prep_data_v2.sh --tar-dir /data/$USER/pathmnist_tar \
#        --dest /local_datasets/$USER --repo /data/$USER/capstone-kpu-main --python "$(which python)"
#
# 하는 일 (순서대로, 하나라도 실패하면 중단하고 임시 폴더만 지운다):
#   1) SLURM job 안인지 확인  2) 노드별 lock (다른 job의 정상 작업은 지우지 않음)
#   3) tar SHA256 + tar 내부 경로/링크가 전달본 폴더 밖으로 나가지 않는지 검사 (tools/check_data_v2.py --tar-dir)
#   4) staging 폴더에 풀기  5) 픽셀 해시 전체 검사 (--pixels)  6) 같은 파일시스템 안에서 rename
#   7) 완료 서명(.v2_ready.json) = SHA256SUMS + metadata.json 해시. 서명이 같을 때만 다음 job이 건너뛴다.
set -euo pipefail

TAR_DIR="" DEST="" REPO="" PY="python" BREAK_STALE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tar-dir) TAR_DIR="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --break-stale-lock) BREAK_STALE=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
for v in TAR_DIR DEST REPO; do
  if [ -z "${!v}" ]; then echo "--${v,,} is required" >&2; exit 2; fi
done
if [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "SLURM job 밖입니다. srun/sbatch로 받은 계산 노드에서만 실행하세요 (master 노드 금지)." >&2
  exit 3
fi

MAN="$REPO/data_manifests/pm224_v2_p11"
DATA="$DEST/pathmnist224_TUM_seed11"
LOCK="$DEST/.prep_v2.lock"
STAGE="$DEST/.staging_v2_${SLURM_JOB_ID}"
SIG_FILE="$DATA/.v2_ready.json"
mkdir -p "$DEST"

sig() {
  # 기대 서명: 전달본 SHA256SUMS와 v2 metadata.json의 해시
  printf '{"sha256sums":"%s","metadata":"%s"}\n' \
    "$(sha256sum "$TAR_DIR/SHA256SUMS.txt" | cut -d' ' -f1)" "$(sha256sum "$MAN/metadata.json" | cut -d' ' -f1)"
}
EXPECTED="$(sig)"

if [ -f "$SIG_FILE" ] && [ "$(cat "$SIG_FILE")" = "$EXPECTED" ]; then
  echo "[prep_v2] $(hostname): 이미 같은 서명으로 준비됨: $DATA"
  exit 0
fi

# ---- lock: mkdir은 원자적. 남의 lock은 지우지 않는다 (--break-stale-lock은 사람이 확인한 뒤에만)
until mkdir "$LOCK" 2>/dev/null; do
  if [ "$BREAK_STALE" = 1 ]; then
    echo "[prep_v2] stale lock 제거 요청: $LOCK (owner: $(cat "$LOCK/owner" 2>/dev/null || echo unknown))"
    rm -rf "$LOCK"; BREAK_STALE=0; continue
  fi
  echo "[prep_v2] 다른 job이 준비 중 ($(cat "$LOCK/owner" 2>/dev/null || echo unknown)). 30초 대기"
  sleep 30
done
echo "job=$SLURM_JOB_ID host=$(hostname) time=$(date +%FT%T)" > "$LOCK/owner"
cleanup() {
  rm -rf "$STAGE"
  rm -rf "$LOCK"
}
trap cleanup EXIT INT TERM

if [ -f "$SIG_FILE" ] && [ "$(cat "$SIG_FILE")" = "$EXPECTED" ]; then
  echo "[prep_v2] 대기 중 다른 job이 준비를 끝냄"; exit 0
fi
if [ -e "$DATA" ]; then
  # 기존 prep_data.sh로 이미 풀어 둔 폴더: 지우지 않고 전체 픽셀 검사로 확인한 뒤에만 서명을 붙인다
  echo "[prep_v2] 기존 $DATA 를 검사합니다 (.ready 존재만으로는 신뢰하지 않음)"
  if "$PY" "$REPO/tools/check_data_v2.py" --manifests "$MAN" --pool-root "$DATA" --pixels \
       --report "$DATA/.v2_check_report.json"; then
    echo "$EXPECTED" > "$SIG_FILE"
    echo "[prep_v2] 기존 폴더 확인 완료: $DATA"
    exit 0
  fi
  echo "[prep_v2] 기존 $DATA 가 manifest와 다릅니다. 사람이 확인한 뒤 옮기거나 지우세요 (자동 삭제하지 않음)." >&2
  exit 4
fi

echo "[prep_v2] $(hostname): tar 해시·내부 경로 검사"
"$PY" "$REPO/tools/check_data_v2.py" --manifests "$MAN" --tar-dir "$TAR_DIR"

mkdir -p "$STAGE"
for t in "$TAR_DIR"/pathmnist224_TUM_seed11_part*.tar; do
  tar -xf "$t" -C "$STAGE" --no-same-owner
done

echo "[prep_v2] 픽셀 해시 전체 검사"
"$PY" "$REPO/tools/check_data_v2.py" --manifests "$MAN" --pool-root "$STAGE/pathmnist224_TUM_seed11" --pixels \
  --report "$STAGE/check_report.json"

mv "$STAGE/pathmnist224_TUM_seed11" "$DATA"
mv "$STAGE/check_report.json" "$DATA/.v2_check_report.json"
echo "$EXPECTED" > "$SIG_FILE"
echo "[prep_v2] 준비 완료: $DATA"
