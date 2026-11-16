#!/usr/bin/env bash
# 색 단서 확인: STR·MUS 50장 모델에 약한 색 변화(σ 0.05/0.10/0.20)를 입혀 ext_val을 다시 평가한다 (재학습 없음).
# master에서는 sbatch 제출만:  PY=/data/$USER/anaconda3/envs/capstone/bin/python sbatch -p batch_ce_ugrad code/hyeona/str_mus_shift.sbatch
# 출력 폴더: OUT=...  (기본 /data/$USER/str_mus_shift_out)   평가할 run 바꾸기: RUNS="..." (공백으로 구분)
#SBATCH --job-name=strmusshift
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-01:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

REPO="${REPO:-/data/$USER/capstone-kpu-main}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
ARTIFACTS="${ARTIFACTS:-/data/$USER/pm224_v2_artifacts}"
OUT="${OUT:-/data/$USER/str_mus_shift_out}"
PY="${PY:-python}"
# 기본: STR·MUS를 50장으로 줄인 run, 시드 11·22·33, CE(cosine)와 BS+색 증강
RUNS="${RUNS:-results/hyeona/ce/ce_str_0050_s*_r101_A_P2-cos_*/run.json results/hyeona/ce/ce_mus_0050_s*_r101_A_P2-cos_*/run.json results/hyeona/balanced_softmax/balanced_softmax_str_0050_s*_r101_A_P2-cos-sj-strong_*/run.json results/hyeona/balanced_softmax/balanced_softmax_mus_0050_s*_r101_A_P2-cos-sj-strong_*/run.json}"

cd "$REPO"
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
# shellcheck disable=SC2086
"$PY" code/hyeona/str_mus_shift.py --runs $RUNS \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$ARTIFACTS" --out "$OUT"
