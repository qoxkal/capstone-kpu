#!/usr/bin/env bash
# Source from allocated jobs only. Site resource options belong to sbatch CLI.
set -euo pipefail
: "${SLURM_JOB_ID:?An allocated Slurm job is required}"
: "${GEN_VERSION:?Set an agreed generation version explicitly}"
[[ "$GEN_VERSION" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo 'Invalid GEN_VERSION'; exit 2; }
REPO="${REPO:-/data/$USER/capstone-kpu-main}"
PY="${PY:-/data/$USER/venvs/capstone/bin/python}"
LOCAL="${LOCAL:-/local_datasets/$USER}"
TAR_DIR="${TAR_DIR:-/data/$USER/pathmnist_tar}"
PRIVATE="${PRIVATE:-/data/$USER/mixintra_explore}"
WEIGHTS="${WEIGHTS:-/data/$USER/torch_home/resnet18-f37072fd.pth}"
BUNDLE="$PRIVATE/bundles/$GEN_VERSION/r101"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
cd "$REPO"
[[ -x "$PY" ]] || { echo "Python missing: $PY"; exit 2; }
"$PY" - "$REPO" "$PRIVATE" <<'PY'
from pathlib import Path
import sys
repo, private = map(lambda p: Path(p).resolve(), sys.argv[1:])
if private == repo or repo in private.parents:
    raise SystemExit('PRIVATE must be outside the repository')
PY
echo "JOB=$SLURM_JOB_ID HOST=$(hostname)"
git rev-parse HEAD
if [[ -n "$(git status --porcelain -- code configs tools scripts)" ]]; then
  echo 'Commit code/config/tools/scripts before submission; do not discard changes automatically.'
  exit 2
fi
"$PY" --version
bash scripts/seraph/prep_data_v2.sh --tar-dir "$TAR_DIR" --dest "$LOCAL" --repo "$REPO" --python "$PY"
