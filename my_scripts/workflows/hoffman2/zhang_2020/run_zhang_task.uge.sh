#!/bin/bash
# Run one node-local Zhang 2020 task shard from a one-core UGE array.
# Submit through submit_zhang.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=23:30:00,h_data=16G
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
RESUME="${TDGL_RESUME:-0}"
TASK_SOFT_WALL_SECONDS="${TDGL_TASK_SOFT_WALL_SECONDS:-79200}"
SOURCE_SNAPSHOT="${TDGL_SOURCE_SNAPSHOT:?TDGL_SOURCE_SNAPSHOT is required}"
SOURCE_DIGEST="${TDGL_SOURCE_DIGEST:?TDGL_SOURCE_DIGEST is required}"

if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
    echo "TDGL_RESUME must be 0 or 1, not: $RESUME" >&2
    exit 2
fi
if [[ ! "$TASK_SOFT_WALL_SECONDS" =~ ^[0-9]+$ ]] ||
    (( 10#$TASK_SOFT_WALL_SECONDS < 1 )); then
    echo "TDGL_TASK_SOFT_WALL_SECONDS must be a positive integer." >&2
    exit 2
fi
TASK_SOFT_WALL_SECONDS=$((10#$TASK_SOFT_WALL_SECONDS))
if [[ ! "$ARRAY_TASKS" =~ ^[0-9]+$ ]]; then
    echo "TDGL_ARRAY_TASKS must be an integer in 1..256, not: $ARRAY_TASKS" >&2
    exit 2
fi
ARRAY_TASKS=$((10#$ARRAY_TASKS))
if (( ARRAY_TASKS < 1 || ARRAY_TASKS > 256 )); then
    echo "TDGL_ARRAY_TASKS must be an integer in 1..256, not: $ARRAY_TASKS" >&2
    exit 2
fi
if [[ ! "${SGE_TASK_ID:-}" =~ ^[0-9]+$ ]]; then
    echo "This script must run as a UGE array task; invalid SGE_TASK_ID." >&2
    exit 2
fi
TASK_ID=$((10#$SGE_TASK_ID))
if (( TASK_ID < 1 || TASK_ID > ARRAY_TASKS )); then
    echo "SGE_TASK_ID $TASK_ID is outside the planned range 1..$ARRAY_TASKS." >&2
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
        echo "$RUN_ID is already complete; task $TASK_ID has nothing to do."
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

TASK_PAD=$(printf '%04d' "$TASK_ID")
WORK_ROOT="${TMPDIR:?TMPDIR is not set}/py-s-d-tdgl/$RUN_ID/task_$TASK_PAD"
WORK_OUTPUT="$WORK_ROOT/output"
LOCAL_SOURCE="$WORK_ROOT/source_snapshot"
DRIVER="$LOCAL_SOURCE/my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py"
FINGERPRINT_HELPER="$LOCAL_SOURCE/my_scripts/workflows/hoffman2/zhang_2020/environment_fingerprint.py"
EXPECTED_ENV_FINGERPRINT="$(dirname "$SOURCE_SNAPSHOT")/environment_fingerprint.json"
ACTUAL_ENV_FINGERPRINT="$WORK_ROOT/environment_fingerprint.json"

directory_has_files() {
    [[ -d "$1" ]] && [[ -n "$(find "$1" -mindepth 1 -print -quit)" ]]
}

if [[ "$RESUME" == "0" ]] && directory_has_files "$WORK_OUTPUT"; then
    echo "Refusing stale node-local output for a fresh run: $WORK_OUTPUT" >&2
    echo "Choose a new TDGL_RUN_ID, or set TDGL_RESUME=1." >&2
    exit 2
fi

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
mkdir -p "$WORK_OUTPUT" "$LOCAL_SOURCE" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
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

# Copy immutable root-level planning metadata, but never copy other task
# outputs. The matching task directory contains its plan record and, on a
# resume, its last synchronized checkpoint.
rsync -a --partial \
    --exclude='/tasks/***' \
    --exclude='/logs/***' \
    --exclude='/aggregate/***' \
    --exclude='_SUCCESS' \
    "$RESULT_ROOT/" "$WORK_OUTPUT/"

shopt -s nullglob
SHARED_TASK_DIRS=()
if [[ -L "$RESULT_ROOT/tasks" ]]; then
    echo "Refusing symlinked shared task root: $RESULT_ROOT/tasks" >&2
    exit 2
fi
if [[ -d "$RESULT_ROOT/tasks/task-$TASK_PAD" ]] &&
    [[ ! -L "$RESULT_ROOT/tasks/task-$TASK_PAD" ]]; then
    SHARED_TASK_DIRS+=("$RESULT_ROOT/tasks/task-$TASK_PAD")
fi
for candidate in "$RESULT_ROOT"/tasks/task-"$TASK_PAD"-*; do
    [[ -d "$candidate" ]] && [[ ! -L "$candidate" ]] &&
        SHARED_TASK_DIRS+=("$candidate")
done
if (( ${#SHARED_TASK_DIRS[@]} != 1 )); then
    echo "Expected one task directory for task $TASK_PAD; found ${#SHARED_TASK_DIRS[@]}." >&2
    exit 2
fi

TASK_BASENAME=$(basename "${SHARED_TASK_DIRS[0]}")
LOCAL_TASK_DIR="$WORK_OUTPUT/tasks/$TASK_BASENAME"
SHARED_TASK_DIR="$RESULT_ROOT/tasks/$TASK_BASENAME"
TASK_SUCCESS_TMP="$SHARED_TASK_DIR/.SUCCESS.${JOB_ID:?JOB_ID is not set}.${TASK_ID}.tmp"
LOCK_DIR="$(dirname "$SOURCE_SNAPSHOT")/locks"
mkdir -p "$LOCK_DIR"
if ! command -v flock >/dev/null 2>&1; then
    echo "flock is required to prevent concurrent task resubmissions." >&2
    exit 2
fi
exec 9>"$LOCK_DIR/task-$TASK_PAD.uge.lock"
if ! flock -n 9; then
    echo "Task $TASK_ID is already running in another UGE job; refusing overlap." >&2
    exit 73
fi
if [[ -L "$WORK_OUTPUT" ]] || [[ -L "$WORK_OUTPUT/tasks" ]] ||
    [[ -L "$LOCAL_TASK_DIR" ]]; then
    echo "Refusing symlinked node-local task path: $LOCAL_TASK_DIR" >&2
    exit 2
fi
mkdir -p "$LOCAL_TASK_DIR"
rsync -a --safe-links --partial --exclude='/.tdgl-rsync-partial/***' \
    "${SHARED_TASK_DIRS[0]}/" "$LOCAL_TASK_DIR/"

SHARED_TASKS_REAL=$(cd "$RESULT_ROOT/tasks" && pwd -P)
SHARED_TASK_REAL=$(cd "$SHARED_TASK_DIR" && pwd -P)
LOCAL_TASKS_REAL=$(cd "$WORK_OUTPUT/tasks" && pwd -P)
LOCAL_TASK_REAL=$(cd "$LOCAL_TASK_DIR" && pwd -P)
if [[ "$SHARED_TASK_REAL" != "$SHARED_TASKS_REAL/$TASK_BASENAME" ]] ||
    [[ "$LOCAL_TASK_REAL" != "$LOCAL_TASKS_REAL/$TASK_BASENAME" ]]; then
    echo "Task directory escaped its expected task root." >&2
    exit 2
fi
if [[ ! -f "$SHARED_TASK_DIR/task.json" ]] ||
    [[ -L "$SHARED_TASK_DIR/task.json" ]] ||
    [[ ! -f "$LOCAL_TASK_DIR/task.json" ]] ||
    [[ -L "$LOCAL_TASK_DIR/task.json" ]] ||
    ! cmp -s "$LOCAL_TASK_DIR/task.json" "$SHARED_TASK_DIR/task.json"; then
    echo "Shared and node-local immutable task specifications do not match." >&2
    exit 2
fi
TASK_SPEC_DIGEST=$(sha256sum "$SHARED_TASK_DIR/task.json" | awk '{print $1}')
SHARED_PARTIAL_DIR="$SHARED_TASK_DIR/.tdgl-rsync-partial"

validate_task_sync_roots() {
    [[ ! -L "$RESULT_ROOT/tasks" ]] &&
        [[ ! -L "$SHARED_TASK_DIR" ]] &&
        [[ ! -L "$LOCAL_TASK_DIR" ]] &&
        [[ "$(cd "$SHARED_TASK_DIR" && pwd -P)" == "$SHARED_TASK_REAL" ]] &&
        [[ "$(cd "$LOCAL_TASK_DIR" && pwd -P)" == "$LOCAL_TASK_REAL" ]] &&
        [[ -f "$SHARED_TASK_DIR/task.json" ]] &&
        [[ ! -L "$SHARED_TASK_DIR/task.json" ]] &&
        [[ -f "$LOCAL_TASK_DIR/task.json" ]] &&
        [[ ! -L "$LOCAL_TASK_DIR/task.json" ]] &&
        [[ "$(sha256sum "$SHARED_TASK_DIR/task.json" | awk '{print $1}')" == "$TASK_SPEC_DIGEST" ]] &&
        [[ "$(sha256sum "$LOCAL_TASK_DIR/task.json" | awk '{print $1}')" == "$TASK_SPEC_DIGEST" ]]
}

reset_shared_partial_dir() {
    if [[ -L "$SHARED_PARTIAL_DIR" ]]; then
        echo "Refusing symlinked rsync partial directory: $SHARED_PARTIAL_DIR" >&2
        return 2
    fi
    if [[ -e "$SHARED_PARTIAL_DIR" ]]; then
        if [[ ! -d "$SHARED_PARTIAL_DIR" ]] ||
            [[ "$(cd "$SHARED_PARTIAL_DIR" && pwd -P)" != "$SHARED_TASK_REAL/.tdgl-rsync-partial" ]]; then
            echo "Invalid rsync partial directory: $SHARED_PARTIAL_DIR" >&2
            return 2
        fi
        rm -rf -- "$SHARED_PARTIAL_DIR"
    fi
    mkdir "$SHARED_PARTIAL_DIR"
}

clear_shared_partial_dir() {
    if [[ -L "$SHARED_PARTIAL_DIR" ]]; then
        echo "Refusing symlinked rsync partial directory: $SHARED_PARTIAL_DIR" >&2
        return 2
    fi
    if [[ -d "$SHARED_PARTIAL_DIR" ]]; then
        rm -rf -- "$SHARED_PARTIAL_DIR"
    fi
}

sync_task() {
    if ! validate_task_sync_roots; then
        echo "Task sync root or immutable task specification changed." >&2
        return 2
    fi
    reset_shared_partial_dir || return
    if rsync -a --safe-links --partial --partial-dir="$SHARED_PARTIAL_DIR" \
        --exclude='_SUCCESS.json' --exclude='*.compact.tmp' \
        --exclude='*.resume.h5.*.tmp' \
        --exclude='/.tdgl-rsync-partial/***' \
        "$LOCAL_TASK_DIR/" "$SHARED_TASK_DIR/"; then
        clear_shared_partial_dir
    else
        return $?
    fi
}

sync_task_with_checksums() {
    if ! validate_task_sync_roots; then
        echo "Task sync root or immutable task specification changed." >&2
        return 2
    fi
    reset_shared_partial_dir || return
    if rsync -a --safe-links --checksum --partial --partial-dir="$SHARED_PARTIAL_DIR" \
        --delete --max-delete=16 \
        --exclude='_SUCCESS.json' --exclude='*.compact.tmp' \
        --exclude='*.resume.h5.*.tmp' \
        --exclude='/.tdgl-rsync-partial/***' \
        "$LOCAL_TASK_DIR/" "$SHARED_TASK_DIR/"; then
        clear_shared_partial_dir
    else
        return $?
    fi
}

publish_task_success() {
    # Completion is a commit record: it must never become visible before all
    # task data has survived the checksum sync above.
    if ! validate_task_sync_roots; then
        echo "Task publish root or immutable task specification changed." >&2
        return 2
    fi
    rsync -a --checksum "$LOCAL_TASK_DIR/_SUCCESS.json" "$TASK_SUCCESS_TMP"
    mv "$TASK_SUCCESS_TMP" "$SHARED_TASK_DIR/_SUCCESS.json"
}

SIMULATION_PID=""
SIGNAL_NAME=""
FINAL_SYNC_DONE=0

handle_signal() {
    SIGNAL_NAME="$1"
    echo "Received $SIGNAL_NAME; requesting an orderly point-level stop." >&2
    if [[ -n "$SIMULATION_PID" ]]; then
        kill -TERM "$SIMULATION_PID" 2>/dev/null || true
    fi
}

cleanup() {
    local status=$?
    trap - EXIT TERM INT USR1 USR2
    if [[ -n "$SIMULATION_PID" ]]; then
        kill -TERM "$SIMULATION_PID" 2>/dev/null || true
        wait "$SIMULATION_PID" 2>/dev/null || true
        SIMULATION_PID=""
    fi
    rm -f "$TASK_SUCCESS_TMP"
    if [[ "$FINAL_SYNC_DONE" != "1" ]] && [[ -d "$LOCAL_TASK_DIR" ]]; then
        echo "Syncing resumable task output to $RESULT_ROOT/tasks/$TASK_BASENAME"
        if ! sync_task; then
            echo "Warning: partial task-result sync failed." >&2
            status=1
        fi
    fi
    exit "$status"
}

trap 'handle_signal TERM' TERM
trap 'handle_signal INT' INT
trap 'handle_signal USR1' USR1
trap 'handle_signal USR2' USR2
trap cleanup EXIT

echo "Array job ${JOB_ID:?JOB_ID is not set} task $TASK_ID on $(hostname -s)"
echo "run_id=$RUN_ID"
echo "preset=$PRESET"
echo "task=$TASK_ID/$ARRAY_TASKS"
echo "storage_budget_gb=$STORAGE_BUDGET_GB"
echo "soft_wall_seconds=$TASK_SOFT_WALL_SECONDS"
echo "source_digest=$SOURCE_DIGEST"
echo "node_local_work=$WORK_OUTPUT"
echo "results=$RESULT_ROOT/tasks/$TASK_BASENAME"
date

cd "$LOCAL_SOURCE"
"$ENV_PREFIX/bin/python" "$DRIVER" run-task \
    --output-directory "$WORK_OUTPUT" \
    --task-id "$TASK_ID" \
    --wall-time-limit-seconds "$TASK_SOFT_WALL_SECONDS" &
SIMULATION_PID=$!

set +e
wait "$SIMULATION_PID"
SIMULATION_STATUS=$?
set -e

if [[ -n "$SIGNAL_NAME" ]]; then
    wait "$SIMULATION_PID" 2>/dev/null || true
    SIMULATION_PID=""
    echo "Task interrupted by $SIGNAL_NAME; resubmit with TDGL_RESUME=1." >&2
    exit 75
fi
SIMULATION_PID=""
if [[ "$SIMULATION_STATUS" -ne 0 ]]; then
    echo "Task $TASK_ID stopped with status $SIMULATION_STATUS." >&2
    exit "$SIMULATION_STATUS"
fi
if [[ ! -s "$LOCAL_TASK_DIR/_SUCCESS.json" ]]; then
    echo "Task $TASK_ID returned success without _SUCCESS.json." >&2
    exit 1
fi

sync_task_with_checksums
publish_task_success
FINAL_SYNC_DONE=1

date
echo "Task $TASK_ID complete: $RESULT_ROOT/tasks/$TASK_BASENAME"
