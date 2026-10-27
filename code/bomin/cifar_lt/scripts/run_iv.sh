#!/usr/bin/bash
# ARCE 붕괴 개입 실험 (capstone 폴더에서):  sbatch -J lt-iv lt_cifar/scripts/run_iv.sh
#   점검용 짧은 실행:                        SMOKE=1 sbatch -J iv-smoke lt_cifar/scripts/run_iv.sh
# 1단계(부모): ARCE 전체(A1과 같은 설정)를 140 epoch까지 돌리고 전체 상태 저장 (seed 0,1,3)
# 2단계(갈래): 그 상태에서 이어서 200 epoch까지. 갈래마다 다른 것은 141 epoch 직전 gamma 하나뿐
#   ctrl       : 그대로
#   ctrl_rep   : ctrl을 한 번 더 (결정론 재생이 정확한지, 갈래 간 차이가 계산 잡음보다 큰지 확인)
#   ctrl_off   : 그대로, 이후 F1 피드백 끔(only_n)
#   f024       : 클래스 9 F1을 0.24로 바꿔 gamma 한 번 재계산 (정상 run이 겪고 회복한 수준). beta는 실제 F1로
#   f004       : 클래스 9 F1을 0.04로 (붕괴 run의 방아쇠 값)
#   f004_off   : f004 충격 뒤 F1 피드백 끔(only_n)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%A.out
cd /data/$USER/capstone/lt_cifar || exit 1
source /data/$USER/anaconda3/etc/profile.d/conda.sh
conda activate capstone
export TMPDIR=/tmp
export CUBLAS_WORKSPACE_CONFIG=:4096:8      # 결정론 모드에 필요
bash scripts/prep_cifar.sh || exit 1
if [ "$SMOKE" = 1 ]; then SEEDS="0"; E=10; AT=6; OUT=results_iv_smoke; else SEEDS="0 1 3"; E=200; AT=140; OUT=results_iv; fi
mkdir -p $OUT states logs_cifar
hostname; nvidia-smi --query-gpu=name,memory.used --format=csv
COMMON="--gpu 0 --workers 3 --data_root /local_datasets/$USER/cifar --root_log logs_cifar --loss_type ARCE --val_per_class 500 --epochs $E"
run() {  # 이름, 옵션...
  n=$1; shift
  [ -f $OUT/$n.json ] && { echo "[skip] $n"; return; }
  echo "[start] $n $(date +%H:%M)"
  python cifar_train.py $COMMON --exp_str $n --out_json $OUT/$n.json "$@" > logs_cifar/$n.out 2>&1
  echo "[end] $n $(date +%H:%M) exit=$? $(tail -1 logs_cifar/$n.out)"
}
export -f run; export COMMON OUT
# 1단계
for s in $SEEDS; do
  echo "IV_s${s}_parent --rand_number $s --seed $s --save_state_at $AT --state_path states/${OUT}_s$s.pt --stop_after_state"
done | xargs -P 2 -L 1 bash -c 'run "$@"' _
for s in $SEEDS; do [ -f states/${OUT}_s$s.pt ] || { echo "상태 파일 없음: s$s -> 중단"; exit 1; }; done
# 2단계
for s in $SEEDS; do
  B="--rand_number $s --seed $s --state_path states/${OUT}_s$s.pt --resume_state"
  echo "IV_s${s}_ctrl $B"
  echo "IV_s${s}_ctrl_rep $B"
  echo "IV_s${s}_ctrl_off $B --after_mode only_n"
  echo "IV_s${s}_f024 $B --inject_f1 0.24"
  echo "IV_s${s}_f004 $B --inject_f1 0.04"
  echo "IV_s${s}_f004_off $B --inject_f1 0.04 --after_mode only_n"
done | xargs -P 2 -L 1 bash -c 'run "$@"' _
echo "[all done] $(date)"
python aggregate_iv.py $OUT
