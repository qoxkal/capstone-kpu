#!/usr/bin/env bash
#SBATCH --job-name=mixintra_gen
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
REPO="${REPO:-/data/$USER/capstone-kpu-main}"
source "$REPO/scripts/seraph/mixintra_env.sh"
"$PY" tools/gen_mixup_intra.py generate \
  --manifests data_manifests/pm224_v2_p11 \
  --pool-root "$LOCAL/pathmnist224_TUM_seed11" --bundle "$BUNDLE" \
  --gen-version "$GEN_VERSION" --n-mix "${N_MIX:-2}" \
  --gen-seed "${GEN_SEED:-20261030}" --alpha "${ALPHA:-1.0}" \
  --max-parent-weight "${MAX_PARENT_WEIGHT:-0.8}" \
  --max-attempts 100 --max-exposure 20
