#!/bin/bash
# Verify and aggregate all Zhang 2020 task shards after the UGE array ends.
# Submit through submit_zhang.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=4:00:00,h_data=16G
#$ -pe shared 1
#$ -m a
#$ -notify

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
SUCCESS_TMP="$RESULT_ROOT/.SUCCESS.${JOB_ID:?JOB_ID is not set}.tmp"
PLAN_READY_MARKER="$RESULT_ROOT/_PLAN_READY"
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
        echo "$RUN_ID is already complete."
        exit 0
    fi
    echo "Refusing an invalid or stale success marker: $SUCCESS_MARKER" >&2
    exit 2
fi
if [[ ! -f "$PLAN_READY_MARKER" ]] ||
    ! grep -Fxq "status=ready" "$PLAN_READY_MARKER" ||
    ! grep -Fxq "run_id=$RUN_ID" "$PLAN_READY_MARKER" ||
    ! grep -Fxq "run_signature=$RUN_SIGNATURE" "$PLAN_READY_MARKER"; then
    echo "The planning prerequisite did not produce a matching _PLAN_READY marker." >&2
    exit 3
fi

WORK_ROOT="${TMPDIR:?TMPDIR is not set}/py-s-d-tdgl/$RUN_ID/aggregate"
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
mkdir -p "$LOCAL_SOURCE" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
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
LOCK_DIR="$(dirname "$SOURCE_SNAPSHOT")/locks"
mkdir -p "$LOCK_DIR"
if ! command -v flock >/dev/null 2>&1; then
    echo "flock is required to prevent concurrent aggregation." >&2
    exit 2
fi
exec 9>"$LOCK_DIR/aggregate.uge.lock"
if ! flock -n 9; then
    echo "Another aggregate job is already operating on $RESULT_ROOT." >&2
    exit 73
fi

AGGREGATE_PID=""
SIGNAL_NAME=""

handle_signal() {
    SIGNAL_NAME="$1"
    echo "Received $SIGNAL_NAME; stopping aggregation without a success marker." >&2
    if [[ -n "$AGGREGATE_PID" ]]; then
        kill -TERM "$AGGREGATE_PID" 2>/dev/null || true
    fi
}

cleanup() {
    local status=$?
    trap - EXIT TERM INT USR1 USR2
    if [[ -n "$AGGREGATE_PID" ]]; then
        kill -TERM "$AGGREGATE_PID" 2>/dev/null || true
        wait "$AGGREGATE_PID" 2>/dev/null || true
        AGGREGATE_PID=""
    fi
    rm -f "$SUCCESS_TMP"
    exit "$status"
}

trap 'handle_signal TERM' TERM
trap 'handle_signal INT' INT
trap 'handle_signal USR1' USR1
trap 'handle_signal USR2' USR2
trap cleanup EXIT

echo "Aggregate job $JOB_ID on $(hostname -s)"
echo "run_id=$RUN_ID"
echo "preset=$PRESET"
echo "array_tasks=$ARRAY_TASKS"
echo "storage_budget_gb=$STORAGE_BUDGET_GB"
echo "source_digest=$SOURCE_DIGEST"
echo "node_local_cache=$WORK_ROOT"
echo "results=$RESULT_ROOT"
date

# All array tasks have left the queue before this job starts, so aggregation
# can safely read their shared task directories in place. Avoid copying the
# potentially enormous collection of paper-resolution checkpoints to a single
# node's scratch disk.
cd "$LOCAL_SOURCE"
"$ENV_PREFIX/bin/python" "$DRIVER" aggregate \
    --output-directory "$RESULT_ROOT" &
AGGREGATE_PID=$!

set +e
wait "$AGGREGATE_PID"
AGGREGATE_STATUS=$?
set -e

if [[ -n "$SIGNAL_NAME" ]]; then
    wait "$AGGREGATE_PID" 2>/dev/null || true
    AGGREGATE_PID=""
    echo "Aggregation interrupted by $SIGNAL_NAME; _SUCCESS was not written." >&2
    exit 75
fi
AGGREGATE_PID=""
if [[ "$AGGREGATE_STATUS" -ne 0 ]]; then
    echo "Aggregation stopped with status $AGGREGATE_STATUS." >&2
    exit "$AGGREGATE_STATUS"
fi

{
    printf '%s\n' \
        "status=complete" \
        "schema=1" \
        "run_id=$RUN_ID" \
        "job_id=$JOB_ID" \
        "run_signature=$RUN_SIGNATURE" \
        "preset=$PRESET" \
        "array_tasks=$ARRAY_TASKS" \
        "source_digest=$SOURCE_DIGEST" \
        "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$SUCCESS_TMP"
mv "$SUCCESS_TMP" "$SUCCESS_MARKER"

date
echo "Complete: $RESULT_ROOT"
