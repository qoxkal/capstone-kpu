#!/usr/bin/bash
# 사용: sbatch -J cap-ce scripts/run_loss.sh <loss> "<cond ...>" [train.py 추가 옵션...]
#   예) sbatch -J cap-ce scripts/run_loss.sh ce "balanced_1000 tum_0050"
#       sbatch -J cap-ce-pre scripts/run_loss.sh ce "tum_0050" --pretrained
# 한 job 안에서 (조건 x seed 11 22 33 44 55)를 순서대로 돌린다 (job 수를 줄여 MaxJobsPU/MaxSubmitPU 제한을 피함).
#SBATCH -J capstone
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%A.out

LOSS=$1; CONDS=$2; shift 2
EXTRA="$@"

cd /data/$USER/capstone || exit 1
source /data/$USER/anaconda3/etc/profile.d/conda.sh
conda activate capstone
export TORCH_HOME=/data/$USER/torch_home   # --pretrained 가중치가 /home(작음)에 쌓이지 않도록
export TMPDIR=/data/$USER/tmp

bash scripts/prep_data.sh || exit 1
pwd; which python; hostname; nvidia-smi --query-gpu=name,memory.used --format=csv

SEEDS=${SEEDS:-"11 22 33 44 55"}
for COND in $CONDS; do
  for SEED in $SEEDS; do
    python train.py --loss $LOSS --cond $COND --seed $SEED $EXTRA
  done
done
exit 0
