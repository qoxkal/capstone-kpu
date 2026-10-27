#!/usr/bin/bash
# 사용 (capstone 폴더에서): sbatch -J lt-L1 lt_cifar/scripts/run_cifar.sh lt_cifar/jobs/L1.txt [동시실행수=2] [추가 옵션...]
#   jobs 파일 한 줄 = "이름  cifar_train.py 옵션". 결과 JSON이 이미 있으면 건너뛴다(이어 돌리기 가능).
#   CHECK=1 을 앞에 붙이면 먼저 check_loss.py(공식 vs 우리 loss 비교)를 실행한다.
#   ResNet-32/CIFAR는 GPU를 다 못 쓰므로 한 GPU에서 2개를 동시에 돌린다.
#SBATCH -J lt-cifar
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%A.out
JOBS=$(readlink -f $1); P=${2:-2}; shift; shift; EXTRA="$@"
cd /data/$USER/capstone/lt_cifar || exit 1
source /data/$USER/anaconda3/etc/profile.d/conda.sh
conda activate capstone
export TMPDIR=/tmp
bash scripts/prep_cifar.sh || exit 1
mkdir -p results_cifar logs_cifar
[ "$CHECK" = 1 ] && { echo "== 구현 일치 검사 =="; python check_loss.py; }
hostname; nvidia-smi --query-gpu=name,memory.used --format=csv
grep -v '^#' $JOBS | grep -v '^\s*$' | while read NAME ARGS; do
  [ -f results_cifar/$NAME.json ] && { echo "[skip] $NAME" >&2; continue; }
  echo "$NAME $ARGS"
done | xargs -P $P -L 1 bash -c 'n=$0; shift; echo "[start] $n $(date +%H:%M)"; \
  python cifar_train.py --gpu 0 --workers 3 --data_root /local_datasets/$USER/cifar --root_log logs_cifar \
    --exp_str $n --out_json results_cifar/$n.json "$@" '"$EXTRA"' > logs_cifar/$n.out 2>&1; rc=$?; \
  echo "[end] $n $(date +%H:%M) exit=$rc $(tail -1 logs_cifar/$n.out)"'
echo "[all done] $(date)"
