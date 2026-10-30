#!/usr/bin/env bash
#SBATCH --job-name=mixintra_smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
: "${OWNER:?Set OWNER to hyeona, cheolmin, or bomin}"
REPO="${REPO:-/data/$USER/capstone-kpu-main}"
source "$REPO/scripts/seraph/mixintra_env.sh"
"$PY" tools/smoke_mixintra.py \
  --manifests data_manifests/pm224_v2_p11 \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --bundle "$BUNDLE" \
  --cache-root "$LOCAL/pm224_v2_cache" \
  --artifacts-root "$PRIVATE/smoke/$SLURM_JOB_ID" \
  --results-root "$PRIVATE/results" --weights "$WEIGHTS" \
  --owner "$OWNER" --exposure "${EXPOSURE:-2}" --seed "${SEED:-11}"
