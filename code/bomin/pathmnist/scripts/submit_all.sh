#!/usr/bin/bash
# 사용: bash scripts/submit_all.sh ["<cond ...>"] [train.py 추가 옵션...]
#   bash scripts/submit_all.sh                              # 기본: balanced_1000 tum_0050, scratch(B1)
#   LOSSES="arce" bash scripts/submit_all.sh                # 특정 방법만
# 계정 제한(show-qos): GPU 1장, 동시 실행 2개, 제출 10개 -> job은 하나씩 차례로 돈다.
cd /data/$USER/capstone || exit 1
CONDS=${1:-"balanced_1000 tum_0050"}
[ $# -gt 0 ] && shift
LOSSES=${LOSSES:-"ce ldam_drw arce"}
for L in $LOSSES; do
  sbatch -J cap-$L scripts/run_loss.sh $L "$CONDS" "$@"
done
squeue -u $USER
