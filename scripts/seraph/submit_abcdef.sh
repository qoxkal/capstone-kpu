#!/usr/bin/env bash
# Run at the repository root. Extra arguments are passed as sbatch options.
set -euo pipefail
export PYTHONPATH="${REPO:-$PWD}/code${PYTHONPATH:+:$PYTHONPATH}"
mode=${1:?use abc, def, test or all}
shift
export REPO=${REPO:-$PWD}
export OUT=${OUT:-/data/$USER/pm224_abcdef}
[[ $OUT == /* && $REPO == /* && -f "$REPO/code/cheolmin/abcdef/run.py" ]] || { echo "Check REPO and OUT" >&2; exit 2; }
mkdir -p "$OUT/logs"
extra=("$@")
dep=${AFTER:-}
submit() {
    local stage=$1 job opts=()
    if [[ -n $dep ]]; then opts+=("--dependency=afterok:$dep"); fi
    if [[ $stage == summary ]]; then
        job=$(sbatch --parsable "${extra[@]}" "${opts[@]}" --job-name=abcdef_report --time=00:10:00 \
            --output="$OUT/logs/summary_%j.log" --chdir="$REPO" \
            --wrap='"${PY:-python}" code/cheolmin/abcdef/summarize.py "$OUT"')
    else
        job=$(sbatch --parsable "${extra[@]}" "${opts[@]}" --job-name="pm224_$stage" \
            --array="0-4%${MAX_PARALLEL:-5}" --output="$OUT/logs/${stage}_%A_%a.log" \
            "$REPO/scripts/seraph/abcdef_job.sbatch" "$stage")
    fi
    dep=${job%%;*}
    echo "$stage $dep"
}
case "$mode" in
    abc) submit abc ;;
    def) submit def ;;
    test) submit test; submit summary ;;
    all) submit abc; submit def; submit test; submit summary ;;
    *) echo 'Expected abc, def, test or all' >&2; exit 2 ;;
esac
