#!/usr/bin/bash
# 프롬프트 시험 생성. setup_env.sh가 끝난 뒤 쓴다.
# 사용 (서버, capstone 폴더에서):
#   sbatch diffusemix/run_gen_test.sh <출력이름> [gen_test.py 추가 옵션...]
#   예) sbatch diffusemix/run_gen_test.sh v0 --n 10 --part 1
#       sbatch diffusemix/run_gen_test.sh v0_img2 --n 10 --part 1 --img_guidance 2.0
# 원본은 옛 데이터 tum_0050의 train TUM에서 고른다 (test는 쓰지 않음).
#SBATCH -J ip2p-test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 0-6
#SBATCH -o logs/slurm-%A.out

NAME=$1; shift
[ -z "$NAME" ] && { echo "출력 이름을 주세요"; exit 1; }
cd /data/$USER/capstone || exit 1
source /data/$USER/anaconda3/etc/profile.d/conda.sh
conda activate capstone || exit 1
source /data/$USER/venvs/ip2p/bin/activate || { echo "setup_env.sh를 먼저 돌리세요"; exit 1; }
export HF_HOME=/data/$USER/hf_home
export TMPDIR=/data/$USER/tmp

bash scripts/prep_data.sh || exit 1
SRC=/local_datasets/$USER/pathmnist224_TUM_seed11/conditions/tum_0050/train/08_TUM
python diffusemix/gen_test.py --src $SRC --prompts diffusemix/prompts_test.txt \
  --out /data/$USER/gen_test/$NAME "$@"
