#!/bin/bash
# Create the deterministic fixed-size Zhang 2020 task plan.
# Submit through submit_zhang.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=4:00:00,h_data=8G
#$ -pe shared 1

set -euo pipefail

. /u/local/Modules/default/init/modules.sh
module load mamba

REPO_DIR="${TDGL_REPO_DIR:-${SGE_O_WORKDIR:-$(pwd)}}"
ENV_PREFIX="${TDGL_ENV_PREFIX:-$HOME/.conda/envs/py-s-d-tdgl}"
RUN_ID="${TDGL_RUN_ID:?TDGL_RUN_ID is required}"
RESULT_ROOT="${TDGL_RESULT_ROOT:?TDGL_RESULT_ROOT is required}"
PRESET="${TDGL_PRESET:-paper}"
ARRAY_TASKS="${TDGL_ARRAY_TASKS:-256}"
STORAGE_BUDGET_GB="${TDGL_STORAGE_BUDGET_GB:-15}"
IMPORT_RESULT_ROOT="${TDGL_IMPORT_RESULT_ROOT:-}"
IMPORT_MODE="${TDGL_IMPORT_MODE:-copy}"
SOURCE_SNAPSHOT="${TDGL_SOURCE_SNAPSHOT:?TDGL_SOURCE_SNAPSHOT is required}"
SOURCE_DIGEST="${TDGL_SOURCE_DIGEST:?TDGL_SOURCE_DIGEST is required}"

if [[ ! "$ARRAY_TASKS" =~ ^[0-9]+$ ]]; then
    echo "TDGL_ARRAY_TASKS must be an integer in 1..256, not: $ARRAY_TASKS" >&2
    exit 2
fi
ARRAY_TASKS=$((10#$ARRAY_TASKS))
if (( ARRAY_TASKS < 1 || ARRAY_TASKS > 256 )); then
    echo "TDGL_ARRAY_TASKS must be an integer in 1..256, not: $ARRAY_TASKS" >&2
    exit 2
fi
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe TDGL_RUN_ID: $RUN_ID" >&2
    exit 2
fi
if [[ ! "$PRESET" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe TDGL_PRESET: $PRESET" >&2
    exit 2
fi
RUN_SIGNATURE="v3|preset=$PRESET|array_tasks=$ARRAY_TASKS|storage_gb=$STORAGE_BUDGET_GB|source=$SOURCE_DIGEST"
SUCCESS_MARKER="$RESULT_ROOT/_SUCCESS"
PLAN_READY_MARKER="$RESULT_ROOT/_PLAN_READY"
PLAN_READY_TMP="$RESULT_ROOT/.PLAN_READY.${JOB_ID:?JOB_ID is not set}.tmp"
LOCK_DIR="$(dirname "$SOURCE_SNAPSHOT")/locks"
mkdir -p "$LOCK_DIR"
if ! command -v flock >/dev/null 2>&1; then
    echo "flock is required to prevent concurrent planning." >&2
    exit 2
fi
exec 9>"$LOCK_DIR/plan.uge.lock"
if ! flock -n 9; then
    echo "Another planning job is already operating on $RESULT_ROOT." >&2
    exit 73
fi
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    echo "Missing environment: $ENV_PREFIX" >&2
    exit 2
fi
if [[ ! -s "$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS" ]]; then
    echo "Missing source snapshot: $SOURCE_SNAPSHOT" >&2
    exit 2
fi
if [[ -f "$SUCCESS_MARKER" ]]; then
    if grep -Fxq "status=complete" "$SUCCESS_MARKER" &&
        grep -Fxq "run_id=$RUN_ID" "$SUCCESS_MARKER" &&
        grep -Fxq "run_signature=$RUN_SIGNATURE" "$SUCCESS_MARKER"; then
        echo "$RUN_ID is already complete; keeping its existing plan."
        exit 0
    fi
    echo "Refusing an invalid or stale success marker: $SUCCESS_MARKER" >&2
    exit 2
fi
if [[ -f "$PLAN_READY_MARKER" ]]; then
    if grep -Fxq "status=ready" "$PLAN_READY_MARKER" &&
        grep -Fxq "run_id=$RUN_ID" "$PLAN_READY_MARKER" &&
        grep -Fxq "run_signature=$RUN_SIGNATURE" "$PLAN_READY_MARKER"; then
        echo "$RUN_ID has a matching wrapper marker; revalidating its driver plan."
        rm -f "$PLAN_READY_MARKER"
    else
        echo "Refusing an invalid or incompatible plan marker: $PLAN_READY_MARKER" >&2
        exit 2
    fi
fi

WORK_ROOT="${TMPDIR:?TMPDIR is not set}/py-s-d-tdgl/$RUN_ID/plan"
LOCAL_SOURCE="$WORK_ROOT/source_snapshot"
DRIVER="$LOCAL_SOURCE/my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py"
FINGERPRINT_HELPER="$LOCAL_SOURCE/my_scripts/workflows/hoffman2/zhang_2020/environment_fingerprint.py"
EXPECTED_ENV_FINGERPRINT="$(dirname "$SOURCE_SNAPSHOT")/environment_fingerprint.json"
ACTUAL_ENV_FINGERPRINT="$WORK_ROOT/environment_fingerprint.json"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$WORK_ROOT/matplotlib"
export NUMBA_CACHE_DIR="$WORK_ROOT/numba"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=1
export NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
mkdir -p "$LOCAL_SOURCE" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$RESULT_ROOT"
rsync -a "$SOURCE_SNAPSHOT/" "$LOCAL_SOURCE/"
ACTUAL_SOURCE_DIGEST=$(sha256sum "$LOCAL_SOURCE/_SOURCE_SHA256SUMS" | awk '{print $1}')
if [[ "$ACTUAL_SOURCE_DIGEST" != "$SOURCE_DIGEST" ]]; then
    echo "Node-local source manifest digest does not match the submission." >&2
    exit 2
fi
(
    cd "$LOCAL_SOURCE"
    sha256sum -c _SOURCE_SHA256SUMS >/dev/null
)
if [[ ! -f "$DRIVER" ]]; then
    echo "Snapshot is missing the Zhang reproduction driver: $DRIVER" >&2
    exit 2
fi
if [[ ! -f "$FINGERPRINT_HELPER" ]] || [[ ! -s "$EXPECTED_ENV_FINGERPRINT" ]]; then
    echo "Missing environment fingerprint prerequisite." >&2
    exit 3
fi
"$ENV_PREFIX/bin/python" "$FINGERPRINT_HELPER" \
    --source-digest "$SOURCE_DIGEST" \
    --output "$ACTUAL_ENV_FINGERPRINT"
if ! cmp -s "$ACTUAL_ENV_FINGERPRINT" "$EXPECTED_ENV_FINGERPRINT"; then
    echo "Dependency environment fingerprint changed after setup." >&2
    exit 3
fi
export PYTHONPATH="$LOCAL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

echo "Planning job $JOB_ID on $(hostname -s)"
echo "run_id=$RUN_ID"
echo "preset=$PRESET"
echo "array_tasks=$ARRAY_TASKS"
echo "storage_budget_gb=$STORAGE_BUDGET_GB"
echo "source_digest=$SOURCE_DIGEST"
echo "results=$RESULT_ROOT"
date

cd "$LOCAL_SOURCE"
"$ENV_PREFIX/bin/python" "$DRIVER" plan \
    --preset "$PRESET" \
    --output-directory "$RESULT_ROOT" \
    --max-tasks "$ARRAY_TASKS" \
    --storage-budget-gb "$STORAGE_BUDGET_GB"

if [[ -n "$IMPORT_RESULT_ROOT" ]]; then
    IMPORT_ARGS=(
        import-completed
        --output-directory "$RESULT_ROOT"
        --source-directory "$IMPORT_RESULT_ROOT"
    )
    if [[ "$IMPORT_MODE" == "move" ]]; then
        IMPORT_ARGS+=(--move --prune-incomplete-source)
    fi
    "$ENV_PREFIX/bin/python" "$DRIVER" "${IMPORT_ARGS[@]}"
fi

{
    printf '%s\n' \
        "status=ready" \
        "schema=1" \
        "run_id=$RUN_ID" \
        "job_id=$JOB_ID" \
        "run_signature=$RUN_SIGNATURE" \
        "preset=$PRESET" \
        "array_tasks=$ARRAY_TASKS" \
        "storage_budget_gb=$STORAGE_BUDGET_GB" \
        "source_digest=$SOURCE_DIGEST" \
        "planned_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$PLAN_READY_TMP"
mv "$PLAN_READY_TMP" "$PLAN_READY_MARKER"

date
echo "Plan ready: $RESULT_ROOT"
