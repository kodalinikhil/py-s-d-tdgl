#!/bin/bash
# Build and validate the deterministic 16-branch vortex-lattice survey plan.
# Submit through submit_vortex_lattice.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=1:00:00,h_data=4G
#$ -pe shared 1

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
MANIFEST="$RESULT_ROOT/vortex_lattice_manifest.json"
PLAN_READY="$RESULT_ROOT/_PLAN_READY"
PLAN_READY_TMP="$RESULT_ROOT/.PLAN_READY.$JOB_TOKEN.tmp"
ROOT_SUCCESS="$RESULT_ROOT/_SUCCESS.json"
RUN_SIGNATURE=$(vls_run_signature "$PRESET" "$SOURCE_DIGEST" "$STORAGE_BUDGET_GB")
WORK_ROOT="${TMPDIR:?TMPDIR is not set}/py-s-d-tdgl/$RUN_ID/plan_$JOB_TOKEN"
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
if [[ ! -d "$RESULT_ROOT" ]] || [[ -L "$RESULT_ROOT" ]]; then
    vls_die "Result root must be an existing, non-symlinked directory: $RESULT_ROOT"
fi

LOCK_DIR="$(dirname "$SOURCE_SNAPSHOT")/locks"
mkdir -p "$LOCK_DIR"
if ! command -v flock >/dev/null 2>&1; then
    vls_die "flock is required to prevent concurrent planning."
fi
exec 9>"$LOCK_DIR/plan.uge.lock"
if ! flock -n 9; then
    echo "Another planning job is already operating on $RESULT_ROOT." >&2
    exit 73
fi
if [[ -L "$ROOT_SUCCESS" ]]; then
    vls_die "Refusing a symlinked root success marker: $ROOT_SUCCESS"
fi
# Entering the revalidation chain invalidates prior plan/aggregate commit
# records. No task data changes until this job publishes a new ready marker,
# and only the downstream aggregate command may publish root success again.
rm -f "$ROOT_SUCCESS" "$PLAN_READY"

vls_pin_threads "$WORK_ROOT"
vls_stage_source "$SOURCE_SNAPSHOT" "$SOURCE_DIGEST" "$LOCAL_SOURCE"
vls_check_environment \
    "$ENV_PREFIX/bin/python" "$DRIVER" "$LOCAL_SOURCE" \
    "$FINGERPRINT" "$SOURCE_DIGEST"
export PYTHONPATH="$LOCAL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

cleanup() {
    local status=$?
    trap - EXIT
    rm -f "$PLAN_READY_TMP"
    exit "$status"
}
trap cleanup EXIT

echo "Planning vortex-lattice survey on $(hostname -s)"
echo "run_id=$RUN_ID"
echo "preset=$PRESET"
echo "branch_tasks_per_wave=16"
echo "field_waves=$FIELD_WAVES"
echo "state_allocations=$STATE_ALLOCATIONS"
echo "resource_group=$RESOURCE_GROUP"
echo "storage_budget_gb=$STORAGE_BUDGET_GB"
echo "source_digest=$SOURCE_DIGEST"
echo "results=$RESULT_ROOT"
date

cd "$LOCAL_SOURCE"
"$ENV_PREFIX/bin/python" "$DRIVER" plan \
    --preset "$PRESET" \
    --output-directory "$RESULT_ROOT"

if [[ ! -s "$MANIFEST" ]] || [[ -L "$MANIFEST" ]]; then
    vls_die "Planning did not create a regular manifest: $MANIFEST"
fi
read -r MANIFEST_TASK_COUNT MANIFEST_FIELD_COUNT MANIFEST_STATE_COUNT < <(
    "$ENV_PREFIX/bin/python" -c \
        'import json, sys
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
tasks = manifest.get("tasks", [])
field_count = len(manifest.get("science", {}).get("fields", []))
uniform = all(len(task.get("points", [])) == field_count for task in tasks)
print(len(tasks), field_count if uniform else -1, manifest.get("state_count", -1))' \
        "$MANIFEST"
)
if [[ "$MANIFEST_TASK_COUNT" != "16" ]] ||
    [[ "$MANIFEST_FIELD_COUNT" != "$FIELD_WAVES" ]] ||
    [[ "$MANIFEST_STATE_COUNT" != "$STATE_ALLOCATIONS" ]]; then
    vls_die "Manifest does not match the planned 16 branches x $FIELD_WAVES field waves."
fi
if [[ -L "$RESULT_ROOT/tasks" ]]; then
    vls_die "Refusing a symlinked task root: $RESULT_ROOT/tasks"
fi
mkdir -p "$RESULT_ROOT/tasks"

# The scientific driver owns task names in the manifest and creates a task
# directory when that branch first runs. Materialize the 16 empty branch
# directories here so array workers can stage and lock one unambiguous path.
PLANNED_TASK_RELATIVE_DIRS=()
while IFS= read -r relative_directory; do
    PLANNED_TASK_RELATIVE_DIRS+=("$relative_directory")
done < <(
    "$ENV_PREFIX/bin/python" -c \
        'import json, sys
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
for task in manifest.get("tasks", []):
    print(task.get("relative_directory", ""))' \
        "$MANIFEST"
)
if (( ${#PLANNED_TASK_RELATIVE_DIRS[@]} != 16 )); then
    vls_die "Manifest must declare exactly 16 task directories."
fi
for relative_directory in "${PLANNED_TASK_RELATIVE_DIRS[@]}"; do
    if [[ ! "$relative_directory" =~ ^tasks/task-[0-9][0-9][0-9]-[A-Za-z0-9._-]+$ ]]; then
        vls_die "Unsafe task directory in manifest: $relative_directory"
    fi
    mkdir -p "$RESULT_ROOT/$relative_directory"
done

shopt -s nullglob
ALL_TASK_DIRS=("$RESULT_ROOT"/tasks/task-*)
if (( ${#ALL_TASK_DIRS[@]} != 16 )); then
    vls_die "Expected exactly 16 planned task directories; found ${#ALL_TASK_DIRS[@]}."
fi
for task_id in {1..16}; do
    task_pad=$(printf '%03d' "$task_id")
    matches=("$RESULT_ROOT"/tasks/task-"$task_pad"-*)
    if (( ${#matches[@]} != 1 )) || [[ ! -d "${matches[0]}" ]] ||
        [[ -L "${matches[0]}" ]]; then
        vls_die "Expected one regular task-$task_pad-* directory; found ${#matches[@]}."
    fi
done

vls_enforce_storage_budget "$RESULT_ROOT" "$STORAGE_BUDGET_GB"

{
    printf '%s\n' \
        "status=ready" \
        "schema=1" \
        "run_id=$RUN_ID" \
        "job_id=$JOB_TOKEN" \
        "run_signature=$RUN_SIGNATURE" \
        "preset=$PRESET" \
        "branch_tasks_per_wave=16" \
        "field_waves=$FIELD_WAVES" \
        "state_allocations=$STATE_ALLOCATIONS" \
        "resource_group=$RESOURCE_GROUP" \
        "storage_budget_gb=$STORAGE_BUDGET_GB" \
        "source_digest=$SOURCE_DIGEST" \
        "planned_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$PLAN_READY_TMP"
mv "$PLAN_READY_TMP" "$PLAN_READY"

date
echo "Plan ready: $MANIFEST"
