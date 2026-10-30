#!/usr/bin/env bash
#SBATCH --job-name=mixintra_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
: "${OWNER:?Set OWNER explicitly}"
if [[ "${RESUME:-0}" != 0 || "${SMOKE_UPDATES:-0}" != 0 ]]; then
  echo 'This entry point starts a fresh full run. Resume and smoke are not supported here.'
  exit 2
fi
REPO="${REPO:-/data/$USER/capstone-kpu-main}"
source "$REPO/scripts/seraph/mixintra_env.sh"
"$PY" tools/train_mixintra.py \
  --manifests data_manifests/pm224_v2_p11 \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --bundle "$BUNDLE" \
  --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$PRIVATE/training" --results-root "$PRIVATE/results" \
  --weights "$WEIGHTS" --owner "$OWNER" \
  --exposure "${EXPOSURE:-2}" --seed "${SEED:-11}"
