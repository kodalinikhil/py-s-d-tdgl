#!/bin/bash
# Run one field of one geometry/model branch on one UGE core.
# Submit through submit_vortex_lattice.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=23:30:00,h_data=8G
#$ -pe shared 1
#$ -m a
#$ -notify

set -euo pipefail

SOURCE_SNAPSHOT="${TDGL_SOURCE_SNAPSHOT:?TDGL_SOURCE_SNAPSHOT is required}"
SOURCE_DIGEST="${TDGL_SOURCE_DIGEST:?TDGL_SOURCE_DIGEST is required}"
if [[ -L "$SOURCE_SNAPSHOT" ]] || [[ ! -s "$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS" ]]; then
    echo "Missing regular immutable source snapshot: $SOURCE_SNAPSHOT" >&2
    exit 2
fi
ACTUAL_SOURCE_DIGEST=$(sha256sum "$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS" | awk '{print $1}')
if [[ "$ACTUAL_SOURCE_DIGEST" != "$SOURCE_DIGEST" ]]; then
    echo "Source snapshot manifest digest does not match the submission." >&2
    exit 2
fi
if [[ -n "$(find "$SOURCE_SNAPSHOT" ! -type d ! -type f -print -quit)" ]]; then
    echo "Immutable source snapshot contains a symlink or special file." >&2
    exit 2
fi
EXPECTED_FILE_COUNT=$(awk 'END {print NR}' "$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS")
ACTUAL_FILE_COUNT=$(find "$SOURCE_SNAPSHOT" -type f | wc -l | tr -d ' ')
if (( ACTUAL_FILE_COUNT != EXPECTED_FILE_COUNT + 1 )); then
    echo "Immutable source snapshot contains unmanifested or missing files." >&2
    exit 2
fi
(
    cd "$SOURCE_SNAPSHOT"
    sha256sum -c _SOURCE_SHA256SUMS >/dev/null
)
COMMON_SH="$SOURCE_SNAPSHOT/my_scripts/workflows/hoffman2/vortex_lattice_survey/workflow_common.sh"
if [[ ! -f "$COMMON_SH" ]]; then
    echo "Missing workflow helpers in the immutable source snapshot: $COMMON_SH" >&2
    exit 2
fi
. "$COMMON_SH"

. /u/local/Modules/default/init/modules.sh
module load mamba

ENV_PREFIX="${TDGL_ENV_PREFIX:-$VLS_HOFFMAN_ENV}"
RESOURCE_GROUP="${TDGL_RESOURCE_GROUP:-$VLS_RESOURCE_GROUP}"
STORAGE_BUDGET_GB="${TDGL_STORAGE_BUDGET_GB:-$VLS_MAX_STORAGE_BUDGET_GB}"
RUN_ID="${TDGL_RUN_ID:?TDGL_RUN_ID is required}"
RESULT_ROOT="${TDGL_RESULT_ROOT:?TDGL_RESULT_ROOT is required}"
PRESET="${TDGL_PRESET:-survey}"
RESUME="${TDGL_RESUME:-0}"
TASK_SOFT_WALL_SECONDS="${TDGL_TASK_SOFT_WALL_SECONDS:-79200}"
POINT_INDEX="${TDGL_POINT_INDEX:?TDGL_POINT_INDEX is required}"
FINAL_POINT_INDEX="${TDGL_FINAL_POINT_INDEX:?TDGL_FINAL_POINT_INDEX is required}"
JOB_TOKEN="${JOB_ID:?JOB_ID is required}"
PLAN_READY="$RESULT_ROOT/_PLAN_READY"
ROOT_SUCCESS="$RESULT_ROOT/_SUCCESS.json"
RUN_SIGNATURE=$(vls_run_signature "$PRESET" "$SOURCE_DIGEST" "$STORAGE_BUDGET_GB")

vls_require_boolean TDGL_RESUME "$RESUME"
vls_require_safe_token TDGL_RUN_ID "$RUN_ID"
vls_require_campus_resource_group "$RESOURCE_GROUP"
vls_require_storage_budget "$STORAGE_BUDGET_GB"
case "$PRESET" in
    smoke | quick | survey) ;;
    *) vls_die "TDGL_PRESET must be smoke, quick, or survey, not: $PRESET" ;;
esac
FIELD_WAVES=$(vls_field_wave_count "$PRESET")
EXPECTED_FINAL_POINT_INDEX=$((FIELD_WAVES - 1))
if [[ ! "$POINT_INDEX" =~ ^[0-9]+$ ]] ||
    [[ ! "$FINAL_POINT_INDEX" =~ ^[0-9]+$ ]]; then
    vls_die "TDGL_POINT_INDEX and TDGL_FINAL_POINT_INDEX must be zero-based integers."
fi
POINT_INDEX=$((10#$POINT_INDEX))
FINAL_POINT_INDEX=$((10#$FINAL_POINT_INDEX))
if (( POINT_INDEX < 0 || POINT_INDEX > EXPECTED_FINAL_POINT_INDEX )) ||
    (( FINAL_POINT_INDEX != EXPECTED_FINAL_POINT_INDEX )); then
    vls_die "Point wave is incompatible with preset $PRESET (expected indexes 0..$EXPECTED_FINAL_POINT_INDEX)."
fi
if (( POINT_INDEX == FINAL_POINT_INDEX )); then
    IS_FINAL_WAVE=1
else
    IS_FINAL_WAVE=0
fi
if [[ ! "$TASK_SOFT_WALL_SECONDS" =~ ^[0-9]+$ ]] ||
    (( 10#$TASK_SOFT_WALL_SECONDS < 1 )); then
    vls_die "TDGL_TASK_SOFT_WALL_SECONDS must be a positive integer."
fi
TASK_SOFT_WALL_SECONDS=$((10#$TASK_SOFT_WALL_SECONDS))
if [[ ! "${SGE_TASK_ID:-}" =~ ^[0-9]+$ ]]; then
    vls_die "This script must run as a UGE array task with SGE_TASK_ID in 1..16."
fi
TASK_ID=$((10#$SGE_TASK_ID))
if (( TASK_ID < 1 || TASK_ID > 16 )); then
    vls_die "SGE_TASK_ID is outside the planned range 1..16: $TASK_ID"
fi
vls_require_plan_marker "$PLAN_READY" "$RUN_ID" "$RUN_SIGNATURE"
if [[ -L "$ROOT_SUCCESS" ]]; then
    vls_die "Refusing a symlinked root success marker: $ROOT_SUCCESS"
fi
if [[ -s "$ROOT_SUCCESS" ]]; then
    echo "$RUN_ID has a root success marker; revalidating task $TASK_ID."
fi
if ! command -v timeout >/dev/null 2>&1; then
    vls_die "GNU timeout is required to stop early enough for checkpoint synchronization."
fi

TASK_PAD=$(printf '%03d' "$TASK_ID")
POINT_PAD=$(printf '%02d' "$POINT_INDEX")
WORK_ROOT="${TMPDIR:?TMPDIR is not set}/py-s-d-tdgl/$RUN_ID/point_$POINT_PAD/task_$TASK_PAD"
WORK_OUTPUT="$WORK_ROOT/output"
LOCAL_SOURCE="$WORK_ROOT/source_snapshot"
DRIVER="$LOCAL_SOURCE/my_scripts/simulations/simulate_vortex_lattice_survey.py"
FINGERPRINT="$(dirname "$SOURCE_SNAPSHOT")/environment.json"

if [[ "$RESUME" == "0" ]] && vls_directory_has_files "$WORK_OUTPUT"; then
    vls_die "Refusing stale node-local output for a fresh task: $WORK_OUTPUT"
fi

vls_pin_threads "$WORK_ROOT"
mkdir -p "$WORK_OUTPUT"
vls_stage_source "$SOURCE_SNAPSHOT" "$SOURCE_DIGEST" "$LOCAL_SOURCE"
vls_check_environment \
    "$ENV_PREFIX/bin/python" "$DRIVER" "$LOCAL_SOURCE" \
    "$FINGERPRINT" "$SOURCE_DIGEST"
export PYTHONPATH="$LOCAL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

LOCK_DIR="$(dirname "$SOURCE_SNAPSHOT")/locks"
mkdir -p "$LOCK_DIR"
if ! command -v flock >/dev/null 2>&1; then
    vls_die "flock is required to prevent overlapping task resubmissions."
fi
exec 9>"$LOCK_DIR/task-$TASK_PAD.uge.lock"
if ! flock -n 9; then
    echo "Task $TASK_ID is already running in another UGE job; refusing overlap." >&2
    exit 73
fi
exec 8>"$LOCK_DIR/storage.uge.lock"

if [[ ! -d "$RESULT_ROOT/tasks" ]] || [[ -L "$RESULT_ROOT/tasks" ]]; then
    vls_die "Missing or symlinked shared task root: $RESULT_ROOT/tasks"
fi
shopt -s nullglob
SHARED_TASK_DIRS=("$RESULT_ROOT"/tasks/task-"$TASK_PAD"-*)
if (( ${#SHARED_TASK_DIRS[@]} != 1 )) ||
    [[ ! -d "${SHARED_TASK_DIRS[0]}" ]] || [[ -L "${SHARED_TASK_DIRS[0]}" ]]; then
    vls_die "Expected one regular task-$TASK_PAD-* directory; found ${#SHARED_TASK_DIRS[@]}."
fi

TASK_BASENAME=$(basename "${SHARED_TASK_DIRS[0]}")
SHARED_TASK_DIR="$RESULT_ROOT/tasks/$TASK_BASENAME"
LOCAL_TASK_DIR="$WORK_OUTPUT/tasks/$TASK_BASENAME"
TASK_SUCCESS_TMP="$SHARED_TASK_DIR/.SUCCESS.$JOB_TOKEN.$TASK_ID.$POINT_INDEX.tmp"
SHARED_PARTIAL_DIR="$SHARED_TASK_DIR/.tdgl-rsync-partial"

# Copy immutable root planning metadata but no other branch's outputs.
rsync -a --safe-links --partial \
    --exclude='/tasks/***' \
    --exclude='/logs/***' \
    --exclude='/aggregate/***' \
    --exclude='_SUCCESS.json' \
    "$RESULT_ROOT/" "$WORK_OUTPUT/"
mkdir -p "$LOCAL_TASK_DIR"
rsync -a --safe-links --partial \
    --exclude='/.tdgl-rsync-partial/***' \
    "$SHARED_TASK_DIR/" "$LOCAL_TASK_DIR/"
if [[ -L "$LOCAL_TASK_DIR/_SUCCESS.json" ]]; then
    vls_die "Refusing a symlinked node-local task success marker."
fi
# Every wave revalidates its field.  Remove any inbound marker from an earlier
# completed campaign; only the final wave may recreate and publish it.
rm -f "$LOCAL_TASK_DIR/_SUCCESS.json"

LOCAL_MANIFEST="$WORK_OUTPUT/vortex_lattice_manifest.json"
SHARED_MANIFEST="$RESULT_ROOT/vortex_lattice_manifest.json"
if [[ ! -f "$SHARED_MANIFEST" ]] || [[ -L "$SHARED_MANIFEST" ]] ||
    [[ ! -f "$LOCAL_MANIFEST" ]] || [[ -L "$LOCAL_MANIFEST" ]] ||
    ! cmp -s "$LOCAL_MANIFEST" "$SHARED_MANIFEST"; then
    vls_die "Shared and node-local survey manifests do not match."
fi
MANIFEST_DIGEST=$(sha256sum "$SHARED_MANIFEST" | awk '{print $1}')

SHARED_TASKS_REAL=$(cd "$RESULT_ROOT/tasks" && pwd -P)
SHARED_TASK_REAL=$(cd "$SHARED_TASK_DIR" && pwd -P)
LOCAL_TASKS_REAL=$(cd "$WORK_OUTPUT/tasks" && pwd -P)
LOCAL_TASK_REAL=$(cd "$LOCAL_TASK_DIR" && pwd -P)
if [[ "$SHARED_TASK_REAL" != "$SHARED_TASKS_REAL/$TASK_BASENAME" ]] ||
    [[ "$LOCAL_TASK_REAL" != "$LOCAL_TASKS_REAL/$TASK_BASENAME" ]]; then
    vls_die "Task directory escaped its expected task root."
fi

validate_task_roots() {
    [[ ! -L "$RESULT_ROOT/tasks" ]] &&
        [[ ! -L "$SHARED_TASK_DIR" ]] &&
        [[ ! -L "$LOCAL_TASK_DIR" ]] &&
        [[ "$(cd "$SHARED_TASK_DIR" && pwd -P)" == "$SHARED_TASK_REAL" ]] &&
        [[ "$(cd "$LOCAL_TASK_DIR" && pwd -P)" == "$LOCAL_TASK_REAL" ]] &&
        [[ -f "$SHARED_MANIFEST" ]] && [[ ! -L "$SHARED_MANIFEST" ]] &&
        [[ -f "$LOCAL_MANIFEST" ]] && [[ ! -L "$LOCAL_MANIFEST" ]] &&
        [[ "$(sha256sum "$SHARED_MANIFEST" | awk '{print $1}')" == "$MANIFEST_DIGEST" ]] &&
        [[ "$(sha256sum "$LOCAL_MANIFEST" | awk '{print $1}')" == "$MANIFEST_DIGEST" ]]
}

prepare_partial_dir() {
    if [[ -L "$SHARED_PARTIAL_DIR" ]]; then
        echo "Refusing symlinked rsync partial directory: $SHARED_PARTIAL_DIR" >&2
        return 2
    fi
    if [[ -e "$SHARED_PARTIAL_DIR" ]] && [[ ! -d "$SHARED_PARTIAL_DIR" ]]; then
        echo "Invalid rsync partial path: $SHARED_PARTIAL_DIR" >&2
        return 2
    fi
    mkdir -p "$SHARED_PARTIAL_DIR"
}

clear_partial_dir() {
    if [[ -L "$SHARED_PARTIAL_DIR" ]]; then
        echo "Refusing symlinked rsync partial directory: $SHARED_PARTIAL_DIR" >&2
        return 2
    fi
    if [[ -d "$SHARED_PARTIAL_DIR" ]]; then
        rm -rf -- "$SHARED_PARTIAL_DIR"
    fi
}

invalidate_root_success() {
    if [[ -L "$ROOT_SUCCESS" ]]; then
        echo "Refusing a symlinked root success marker: $ROOT_SUCCESS" >&2
        return 2
    fi
    rm -f "$ROOT_SUCCESS"
}

sync_task_impl() {
    local checksum_mode=$1
    local sync_status=0
    local rsync_options=(
        -a --safe-links --partial
        --partial-dir="$SHARED_PARTIAL_DIR"
        --exclude=_SUCCESS.json
        --exclude='/.tdgl-rsync-partial/***'
    )

    if ! validate_task_roots; then
        echo "Task sync root or immutable manifest changed." >&2
        return 2
    fi
    prepare_partial_dir || return
    if ! flock -w 600 8; then
        echo "Timed out waiting for the campaign storage/sync lock." >&2
        clear_partial_dir || true
        return 75
    fi
    if ! vls_require_sync_headroom \
        "$RESULT_ROOT" "$LOCAL_TASK_DIR" "$STORAGE_BUDGET_GB"; then
        flock -u 8
        clear_partial_dir || true
        return 2
    fi
    # If an earlier complete branch is being replaced, hide its commit marker
    # before any new branch data becomes visible.
    if ! invalidate_root_success; then
        flock -u 8
        return 2
    fi
    rm -f "$SHARED_TASK_DIR/_SUCCESS.json"
    if [[ "$checksum_mode" == "1" ]]; then
        rsync_options+=(--checksum)
    fi
    if rsync "${rsync_options[@]}" \
        "$LOCAL_TASK_DIR/" "$SHARED_TASK_DIR/"; then
        if ! clear_partial_dir ||
            ! vls_enforce_storage_budget "$RESULT_ROOT" "$STORAGE_BUDGET_GB"; then
            sync_status=2
        fi
    else
        sync_status=$?
    fi
    flock -u 8
    return "$sync_status"
}

sync_task() {
    sync_task_impl 0
}

sync_task_with_checksums() {
    sync_task_impl 1
}

publish_task_success() {
    if ! validate_task_roots; then
        echo "Task publish root or immutable manifest changed." >&2
        return 2
    fi
    if [[ ! -f "$LOCAL_TASK_DIR/_SUCCESS.json" ]] ||
        [[ -L "$LOCAL_TASK_DIR/_SUCCESS.json" ]]; then
        echo "Missing regular node-local task success marker." >&2
        return 2
    fi
    rsync -a --checksum "$LOCAL_TASK_DIR/_SUCCESS.json" "$TASK_SUCCESS_TMP"
    mv "$TASK_SUCCESS_TMP" "$SHARED_TASK_DIR/_SUCCESS.json"
}

SIMULATION_PID=""
SIGNAL_NAME=""
FINAL_SYNC_DONE=0
TASK_READY=1

handle_signal() {
    SIGNAL_NAME=$1
    echo "Received $SIGNAL_NAME; requesting an interrupt checkpoint." >&2
    if [[ -n "$SIMULATION_PID" ]]; then
        kill -INT "$SIMULATION_PID" 2>/dev/null || true
    fi
}

cleanup() {
    local status=$?
    trap - EXIT TERM INT USR1 USR2
    if [[ -n "$SIMULATION_PID" ]]; then
        kill -INT "$SIMULATION_PID" 2>/dev/null || true
        wait "$SIMULATION_PID" 2>/dev/null || true
        SIMULATION_PID=""
    fi
    rm -f "$TASK_SUCCESS_TMP"
    if [[ "$FINAL_SYNC_DONE" != "1" ]] && [[ "$TASK_READY" == "1" ]] &&
        [[ -d "$LOCAL_TASK_DIR" ]]; then
        echo "Syncing resumable task output to $SHARED_TASK_DIR"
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

echo "Array job $JOB_TOKEN task $TASK_ID/16 on $(hostname -s)"
echo "run_id=$RUN_ID"
echo "preset=$PRESET"
echo "point_index=$POINT_INDEX"
echo "field_wave=$((POINT_INDEX + 1))/$FIELD_WAVES"
echo "resource_group=$RESOURCE_GROUP"
echo "storage_budget_gb=$STORAGE_BUDGET_GB"
echo "soft_wall_seconds=$TASK_SOFT_WALL_SECONDS"
echo "source_digest=$SOURCE_DIGEST"
echo "node_local_output=$WORK_OUTPUT"
echo "shared_task=$SHARED_TASK_DIR"
date

cd "$LOCAL_SOURCE"
timeout --foreground --signal=INT --kill-after=600 \
    "$TASK_SOFT_WALL_SECONDS" \
    "$ENV_PREFIX/bin/python" "$DRIVER" run-task \
    --output-directory "$WORK_OUTPUT" \
    --task-id "$TASK_ID" \
    --point-index "$POINT_INDEX" &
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
    echo "Task $TASK_ID stopped with status $SIMULATION_STATUS; its field-boundary progress will be synchronized." >&2
    exit "$SIMULATION_STATUS"
fi
if [[ "$IS_FINAL_WAVE" == "1" ]]; then
    if [[ ! -s "$LOCAL_TASK_DIR/_SUCCESS.json" ]] ||
        [[ -L "$LOCAL_TASK_DIR/_SUCCESS.json" ]]; then
        echo "Final field wave returned success without a regular branch marker." >&2
        exit 75
    fi
elif [[ -e "$LOCAL_TASK_DIR/_SUCCESS.json" ]] ||
    [[ -L "$LOCAL_TASK_DIR/_SUCCESS.json" ]]; then
    vls_die "A non-final field wave must not publish branch _SUCCESS.json."
fi

sync_task_with_checksums
if [[ "$IS_FINAL_WAVE" == "1" ]]; then
    publish_task_success
fi
FINAL_SYNC_DONE=1

date
echo "Task $TASK_ID field wave $((POINT_INDEX + 1))/$FIELD_WAVES complete: $SHARED_TASK_DIR"
