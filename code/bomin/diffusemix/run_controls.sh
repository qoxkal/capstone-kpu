#!/usr/bin/bash
# 검수용 대조군(orig, resize_only, noprompt) 생성. gen_test.py 결과 폴더 안에 추가한다.
# 사용 (서버, capstone 폴더에서):
#   sbatch -w <노드> diffusemix/run_controls.sh <결과폴더이름> [gen_controls.py 추가 옵션...]
#   예) sbatch -w moana-u3 diffusemix/run_controls.sh v2 --n 10 --part all
# --n, --part, --pick_seed는 그 결과 폴더를 만들 때와 같게 줘야 같은 원본이 골라진다.
#SBATCH -J ip2p-ctrl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 0-2
#SBATCH -o logs/slurm-%A.out

NAME=$1; shift
[ -z "$NAME" ] && { echo "결과 폴더 이름을 주세요"; exit 1; }
cd /data/$USER/capstone || exit 1
source /data/$USER/anaconda3/etc/profile.d/conda.sh
conda activate capstone || exit 1
source /data/$USER/venvs/ip2p/bin/activate || { echo "setup_env.sh를 먼저 돌리세요"; exit 1; }
export HF_HOME=/data/$USER/hf_home
export TMPDIR=/data/$USER/tmp

bash scripts/prep_data.sh || exit 1
SRC=/local_datasets/$USER/pathmnist224_TUM_seed11/conditions/tum_0050/train/08_TUM
cd diffusemix || exit 1
python gen_controls.py --src $SRC --out /data/$USER/gen_test/$NAME "$@"
