#!/usr/bin/bash
# DiffuseMix용 conda 환경(ip2p) 설치 + 모델 다운로드 + 1장 생성 점검. GPU 노드에서만 돈다 (master 금지).
# 사용 (서버, capstone 폴더에서): sbatch diffusemix/setup_env.sh
# - 기존 capstone 환경을 복제해서 torch/CUDA 버전을 그대로 쓰고, diffusers 등만 더 설치한다 (capstone 환경은 건드리지 않음).
# - 모델(timbrooks/instruct-pix2pix, 약 5GB)과 pip 캐시는 /data/$USER 아래에 둔다 (/home 사용 안 함).
#SBATCH -J ip2p-setup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 0-3
#SBATCH -o logs/slurm-%A.out

cd /data/$USER/capstone || exit 1
source /data/$USER/anaconda3/etc/profile.d/conda.sh
export HF_HOME=/data/$USER/hf_home
export PIP_CACHE_DIR=/data/$USER/pip_cache
export TMPDIR=/data/$USER/tmp
mkdir -p $HF_HOME $PIP_CACHE_DIR $TMPDIR
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv

if ! conda env list | grep -q "^ip2p "; then
  echo "[setup] capstone 환경 복제 -> ip2p"
  conda create -y -n ip2p --clone capstone || exit 1
fi
conda activate ip2p
pip install "diffusers==0.30.3" "transformers==4.44.2" "accelerate==0.34.2" safetensors || exit 1
python -c "import torch, diffusers, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'diffusers', diffusers.__version__)"

echo "[setup] 모델 다운로드 (GPU 노드에서 인터넷이 안 되면 여기서 실패한다)"
python -c "
import torch
from diffusers import StableDiffusionInstructPix2PixPipeline
StableDiffusionInstructPix2PixPipeline.from_pretrained('timbrooks/instruct-pix2pix', torch_dtype=torch.float16, safety_checker=None)
print('model ok')
" || exit 1

echo "[setup] 1장 생성 점검"
bash scripts/prep_data.sh || exit 1
SRC=/local_datasets/$USER/pathmnist224_TUM_seed11/conditions/tum_0050/train/08_TUM
OUT=/data/$USER/gen_test/smoke_$(date +%m%d_%H%M)
python diffusemix/gen_test.py --src $SRC --prompts diffusemix/prompts_test.txt --out $OUT --smoke || exit 1
ls -la $OUT/grid
echo "[setup] 끝"
