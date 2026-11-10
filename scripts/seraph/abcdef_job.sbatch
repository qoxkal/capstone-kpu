#!/usr/bin/env bash
#SBATCH --job-name=pm224
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
set -euo pipefail
export PYTHONPATH="${REPO:-$PWD}/code${PYTHONPATH:+:$PYTHONPATH}"
cd "${REPO:?}"
stage=${1:?}
seeds=(11 22 33 44 55)
seed=${seeds[${SLURM_ARRAY_TASK_ID:?}]}
py=${PY:-python}
local_root=${LOCAL:-/local_datasets/$USER}
if [[ $stage == def || $stage == test ]]; then
    required=ABC
    if [[ $stage == test ]]; then required=ABCDEF; fi
    for s in "${seeds[@]}"; do
        for ((i=0; i<${#required}; i++)); do
            arm=${required:i:1}
            [[ -s "$OUT/$s/$arm/val.json" && -s "$OUT/$s/$arm/final.pt" ]] ||
                { echo "Incomplete prerequisite: seed=$s arm=$arm" >&2; exit 3; }
        done
        [[ -s "$OUT/$s/fork_balanced.pt" ]] || { echo "Missing B fork for seed=$s" >&2; exit 3; }
    done
fi
if [[ -z ${POOL:-} ]]; then
    bash scripts/seraph/prep_data_v2.sh --repo "$REPO" --dest "$local_root" \
        --tar-dir "${TAR_DIR:-/data/$USER/pathmnist_tar}" --python "$py"
    POOL="$local_root/pathmnist224_TUM_seed11"
fi
mkdir -p "$OUT/$seed"
# Duplicate submissions for the same result directory must not write concurrently.
flock -n "$OUT/$seed/worker.lock" "$py" code/cheolmin/abcdef/run.py "$stage" --seed "$seed" \
    --out "$OUT" --pool "$POOL" --cache "${CACHE:-$local_root/pm224_abcdef_cache}" \
    --weights "${WEIGHTS:-/data/$USER/torch_home/resnet18-f37072fd.pth}"

