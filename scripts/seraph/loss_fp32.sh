#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${REPO:-$PWD}/code${PYTHONPATH:+:$PYTHONPATH}"
mode=${1:-all}
export REPO=${REPO:-$PWD}
export OLD_OUT=${OLD_OUT:-/data/$USER/pm224_abcdef_results_v1}
export LOSS_OUT=${LOSS_OUT:-/data/$USER/pm224_loss_fp32_v1}
export PY=${PY:-/data/$USER/venvs/pathmnist/bin/python}
cd "$REPO"
[[ -f code/cheolmin/abcdef/run.py && -x "$PY" ]] || { echo "Check REPO and PY" >&2; exit 2; }
case "$mode" in
  collect)
    exec "$PY" code/cheolmin/loss_fp32/records.py "$OLD_OUT" "$LOSS_OUT" "${2:-all}" ;;
  main|extra|all)
    for s in 11 22 33 44 55; do
      arms=(A B D)
      if [[ $mode != main ]]; then arms+=(C E F); fi
      for a in "${arms[@]}"; do
        [[ -s "$OLD_OUT/$s/$a/test.json" ]] || { echo "Missing $OLD_OUT/$s/$a/test.json" >&2; exit 2; }
      done
    done
    mkdir -p "$LOSS_OUT/logs"
    if (( $# )); then shift; fi
    exec sbatch "$@" --gres=gpu:1 \
      --cpus-per-gpu=8 --mem-per-gpu=32G --time=02:15:00 \
      --array="0-4%${MAX_PARALLEL:-1}" --job-name="loss_$mode" --chdir="$REPO" \
      --output="$LOSS_OUT/logs/${mode}_%A_%a.log" \
      "$REPO/scripts/seraph/loss_fp32.sh" worker "$mode" ;;
  worker) mode=${2:?missing group} ;;
  *) echo "Use all, main, extra or collect" >&2; exit 2 ;;
esac

seeds=(11 22 33 44 55)
seed=${seeds[${SLURM_ARRAY_TASK_ID:?}]}
local_root=${LOCAL:-/local_datasets/$USER}
if [[ -z ${POOL:-} ]]; then
    bash scripts/seraph/prep_data_v2.sh --repo "$REPO" --dest "$local_root" \
        --tar-dir "${TAR_DIR:-/data/$USER/pathmnist_tar}" --python "$PY"
    POOL="$local_root/pathmnist224_TUM_seed11"
fi
mkdir -p "$LOSS_OUT/$seed"
flock "$LOSS_OUT/$seed/worker.lock" "$PY" code/cheolmin/loss_fp32/train.py "$mode" --seed "$seed" \
    --out "$LOSS_OUT" --old "$OLD_OUT" --pool "$POOL" \
    --cache "${CACHE:-$local_root/pm224_abcdef_cache}" \
    --weights "${WEIGHTS:-/data/$USER/torch_home/resnet18-f37072fd.pth}"
# Only collect after every element of this submission has finished evaluation.
done_dir="$LOSS_OUT/logs/done_${SLURM_ARRAY_JOB_ID:?}"
mkdir -p "$done_dir"
(
    flock 9
    touch "$done_dir/$seed"
    for s in "${seeds[@]}"; do [[ -f "$done_dir/$s" ]] || exit 0; done
    "$PY" code/cheolmin/loss_fp32/records.py "$OLD_OUT" "$LOSS_OUT" "$mode"
) 9>"$done_dir/collect.lock"

