#!/bin/bash
# Validate and aggregate all 16 vortex-lattice survey branches.
# Submit through submit_vortex_lattice.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=2:00:00,h_data=8G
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
FIELD_WAVES=$(vls_field_wave_count "$PRESET")
STATE_ALLOCATIONS=$((FIELD_WAVES * 16))
JOB_TOKEN="${JOB_ID:?JOB_ID is required}"
PLAN_READY="$RESULT_ROOT/_PLAN_READY"
ROOT_SUCCESS="$RESULT_ROOT/_SUCCESS.json"
RUN_SIGNATURE=$(vls_run_signature "$PRESET" "$SOURCE_DIGEST" "$STORAGE_BUDGET_GB")
WORK_ROOT="${TMPDIR:?TMPDIR is not set}/py-s-d-tdgl/$RUN_ID/aggregate_$JOB_TOKEN"
LOCAL_SOURCE="$WORK_ROOT/source_snapshot"
DRIVER="$LOCAL_SOURCE/my_scripts/simulations/simulate_vortex_lattice_survey.py"
FINGERPRINT="$(dirname "$SOURCE_SNAPSHOT")/environment.json"

vls_require_safe_token TDGL_RUN_ID "$RUN_ID"
vls_require_campus_resource_group "$RESOURCE_GROUP"
vls_require_storage_budget "$STORAGE_BUDGET_GB"
case "$PRESET" in
    smoke | quick | survey) ;;
    *) vls_die "TDGL_PRESET must be smoke, quick, or survey, not: $PRESET" ;;
esac
vls_require_plan_marker "$PLAN_READY" "$RUN_ID" "$RUN_SIGNATURE"
if [[ -L "$ROOT_SUCCESS" ]]; then
    vls_die "Refusing a symlinked root success marker: $ROOT_SUCCESS"
fi
if [[ -s "$ROOT_SUCCESS" ]]; then
    echo "$RUN_ID has a root success marker; revalidating every task and checkpoint."
fi

LOCK_DIR="$(dirname "$SOURCE_SNAPSHOT")/locks"
mkdir -p "$LOCK_DIR"
if ! command -v flock >/dev/null 2>&1; then
    vls_die "flock is required to prevent concurrent aggregation."
fi
exec 9>"$LOCK_DIR/aggregate.uge.lock"
if ! flock -n 9; then
    echo "Another aggregate job is already operating on $RESULT_ROOT." >&2
    exit 73
fi

vls_pin_threads "$WORK_ROOT"
vls_stage_source "$SOURCE_SNAPSHOT" "$SOURCE_DIGEST" "$LOCAL_SOURCE"
vls_check_environment \
    "$ENV_PREFIX/bin/python" "$DRIVER" "$LOCAL_SOURCE" \
    "$FINGERPRINT" "$SOURCE_DIGEST"
export PYTHONPATH="$LOCAL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

AGGREGATE_PID=""
SIGNAL_NAME=""

handle_signal() {
    SIGNAL_NAME=$1
    echo "Received $SIGNAL_NAME; stopping aggregation without publishing completion." >&2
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
    exit "$status"
}

trap 'handle_signal TERM' TERM
trap 'handle_signal INT' INT
trap 'handle_signal USR1' USR1
trap 'handle_signal USR2' USR2
trap cleanup EXIT

echo "Aggregate job $JOB_TOKEN on $(hostname -s)"
echo "run_id=$RUN_ID"
echo "preset=$PRESET"
echo "branch_tasks=16"
echo "field_waves=$FIELD_WAVES"
echo "state_allocations=$STATE_ALLOCATIONS"
echo "resource_group=$RESOURCE_GROUP"
echo "storage_budget_gb=$STORAGE_BUDGET_GB"
echo "source_digest=$SOURCE_DIGEST"
echo "results=$RESULT_ROOT"
date

vls_enforce_storage_budget "$RESULT_ROOT" "$STORAGE_BUDGET_GB"

# The final-wave hold transitively follows every earlier field wave. Read
# branch checkpoints from shared storage instead of duplicating HDF5 in TMPDIR.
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
    echo "Aggregation interrupted by $SIGNAL_NAME; _SUCCESS.json was not published." >&2
    exit 75
fi
AGGREGATE_PID=""
if [[ "$AGGREGATE_STATUS" -ne 0 ]]; then
    echo "Aggregation stopped with status $AGGREGATE_STATUS." >&2
    exit "$AGGREGATE_STATUS"
fi
if ! vls_enforce_storage_budget "$RESULT_ROOT" "$STORAGE_BUDGET_GB"; then
    rm -f "$ROOT_SUCCESS"
    vls_die "Aggregation exceeded the campaign storage budget; root success was invalidated."
fi
if [[ ! -s "$ROOT_SUCCESS" ]] || [[ -L "$ROOT_SUCCESS" ]]; then
    vls_die "Aggregate returned success without a regular root _SUCCESS.json marker."
fi

date
echo "Survey complete: $RESULT_ROOT"
