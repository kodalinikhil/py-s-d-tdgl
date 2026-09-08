#!/bin/bash
# Submit setup, planning, sequential field-wave arrays, and aggregation.
# Run this helper from the repository root on a Hoffman2 login node.

set -euo pipefail

REPO_DIR="${TDGL_REPO_DIR:-/u/home/n/nkodali2/py-s-d-tdgl}"
REPO_DIR=$(cd "$REPO_DIR" && pwd -P)
WORKFLOW_DIR="$REPO_DIR/my_scripts/workflows/hoffman2/vortex_lattice_survey"
if [[ ! -f "$WORKFLOW_DIR/workflow_common.sh" ]]; then
    echo "Missing vortex-lattice workflow under $REPO_DIR." >&2
    exit 2
fi
. "$WORKFLOW_DIR/workflow_common.sh"

ENV_PREFIX="${TDGL_ENV_PREFIX:-$VLS_HOFFMAN_ENV}"
RUN_ID="${TDGL_RUN_ID:-vortex_lattice_$(date +%Y%m%d_%H%M%S)}"
PRESET="${TDGL_PRESET:-survey}"
RESUME="${TDGL_RESUME:-0}"
REBUILD_ENV="${TDGL_REBUILD_ENV:-0}"
RESOURCE_GROUP="${TDGL_RESOURCE_GROUP:-$VLS_RESOURCE_GROUP}"
STORAGE_BUDGET_GB="${TDGL_STORAGE_BUDGET_GB:-$VLS_MAX_STORAGE_BUDGET_GB}"
MAX_CONCURRENT="${TDGL_MAX_CONCURRENT:-16}"
TASK_H_RT="${TDGL_TASK_H_RT:-23:30:00}"
TASK_H_DATA="${TDGL_TASK_H_DATA:-8G}"
TASK_SOFT_WALL_SECONDS="${TDGL_TASK_SOFT_WALL_SECONDS:-79200}"
PLAN_H_RT="${TDGL_PLAN_H_RT:-1:00:00}"
PLAN_H_DATA="${TDGL_PLAN_H_DATA:-4G}"
SETUP_H_RT="${TDGL_SETUP_H_RT:-2:00:00}"
SETUP_H_DATA="${TDGL_SETUP_H_DATA:-4G}"
AGGREGATE_H_RT="${TDGL_AGGREGATE_H_RT:-2:00:00}"
AGGREGATE_H_DATA="${TDGL_AGGREGATE_H_DATA:-8G}"

if [[ -n "${TDGL_RESULT_ROOT:-}" ]]; then
    RESULT_ROOT="$TDGL_RESULT_ROOT"
else
    RESULT_ROOT="$VLS_HOFFMAN_RESULT_BASE/$RUN_ID"
fi

if [[ "$ENV_PREFIX" != /* ]]; then
    ENV_PREFIX="$REPO_DIR/$ENV_PREFIX"
fi
if [[ "$RESULT_ROOT" != /* ]]; then
    RESULT_ROOT="$REPO_DIR/$RESULT_ROOT"
fi

vls_require_safe_token TDGL_RUN_ID "$RUN_ID"
vls_require_boolean TDGL_RESUME "$RESUME"
vls_require_boolean TDGL_REBUILD_ENV "$REBUILD_ENV"
vls_require_campus_resource_group "$RESOURCE_GROUP"
vls_require_storage_budget "$STORAGE_BUDGET_GB"
if [[ -n "${USER:-}" ]] && [[ "$USER" != "$VLS_HOFFMAN_USER" ]]; then
    vls_die "This launcher targets Hoffman2 user $VLS_HOFFMAN_USER, not USER=$USER."
fi
if [[ -n "${LOGNAME:-}" ]] && [[ "$LOGNAME" != "$VLS_HOFFMAN_USER" ]]; then
    vls_die "This launcher targets Hoffman2 user $VLS_HOFFMAN_USER, not LOGNAME=$LOGNAME."
fi
if [[ -n "${HOME:-}" ]] && [[ "$HOME" != "$VLS_HOFFMAN_HOME" ]]; then
    vls_die "Expected Hoffman2 HOME=$VLS_HOFFMAN_HOME, not $HOME."
fi
if [[ -n "${SCRATCH:-}" ]] && [[ "$SCRATCH" != "$VLS_HOFFMAN_SCRATCH" ]]; then
    vls_die "Expected Hoffman2 SCRATCH=$VLS_HOFFMAN_SCRATCH, not $SCRATCH."
fi
case "$PRESET" in
    smoke | quick | survey) ;;
    *) vls_die "TDGL_PRESET must be smoke, quick, or survey, not: $PRESET" ;;
esac
FIELD_WAVES=$(vls_field_wave_count "$PRESET")
STATE_ALLOCATIONS=$((FIELD_WAVES * 16))
SCHEDULER_ENTRIES=$((STATE_ALLOCATIONS + 3))
if [[ "$RESUME" == "1" && "$REBUILD_ENV" == "1" ]]; then
    vls_die "TDGL_REBUILD_ENV=1 is incompatible with TDGL_RESUME=1; use a fresh run."
fi
if [[ ! "$MAX_CONCURRENT" =~ ^[0-9]+$ ]]; then
    vls_die "TDGL_MAX_CONCURRENT must be an integer in 1..16."
fi
MAX_CONCURRENT=$((10#$MAX_CONCURRENT))
if (( MAX_CONCURRENT < 1 || MAX_CONCURRENT > 16 )); then
    vls_die "TDGL_MAX_CONCURRENT must be an integer in 1..16."
fi
if [[ ! "$TASK_SOFT_WALL_SECONDS" =~ ^[0-9]+$ ]] ||
    (( 10#$TASK_SOFT_WALL_SECONDS < 1 )); then
    vls_die "TDGL_TASK_SOFT_WALL_SECONDS must be a positive integer."
fi
TASK_SOFT_WALL_SECONDS=$((10#$TASK_SOFT_WALL_SECONDS))

for runtime in "$SETUP_H_RT" "$PLAN_H_RT" "$TASK_H_RT" "$AGGREGATE_H_RT"; do
    if ! vls_is_runtime "$runtime"; then
        vls_die "Runtime values must use H+:MM:SS with two-digit minutes and seconds."
    fi
    if (( $(vls_runtime_seconds "$runtime") > 86400 )); then
        vls_die "Hoffman2 campus-account jobs cannot request more than 24:00:00."
    fi
done
TASK_H_RT_SECONDS=$(vls_runtime_seconds "$TASK_H_RT")
if (( TASK_SOFT_WALL_SECONDS > TASK_H_RT_SECONDS - 1500 )); then
    vls_die "TDGL_TASK_SOFT_WALL_SECONDS must leave 600 seconds of interrupt grace and 900 seconds for synchronization."
fi
for memory in "$SETUP_H_DATA" "$PLAN_H_DATA" "$TASK_H_DATA" "$AGGREGATE_H_DATA"; do
    if ! vls_is_memory "$memory"; then
        vls_die "Memory values must be positive UGE quantities such as 8G."
    fi
done

if ! command -v qsub >/dev/null 2>&1; then
    vls_die "qsub is unavailable; run this helper on a Hoffman2 login node."
fi
for command_name in rsync sha256sum find flock du; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
        vls_die "$command_name is required by this workflow."
    fi
done

DRIVER_LIVE="$REPO_DIR/my_scripts/simulations/simulate_vortex_lattice_survey.py"
WORKFLOW_FILES=(
    workflow_common.sh
    setup_vortex_lattice_environment.uge.sh
    plan_vortex_lattice.uge.sh
    run_vortex_lattice_task.uge.sh
    aggregate_vortex_lattice.uge.sh
    submit_vortex_lattice.uge.sh
)
for workflow_file in "${WORKFLOW_FILES[@]}"; do
    if [[ ! -f "$WORKFLOW_DIR/$workflow_file" ]]; then
        vls_die "Missing workflow file: $WORKFLOW_DIR/$workflow_file"
    fi
done
if [[ "$RESUME" == "0" ]] && [[ ! -f "$DRIVER_LIVE" ]]; then
    vls_die "Missing vortex-lattice survey driver: $DRIVER_LIVE"
fi

for value in "$REPO_DIR" "$ENV_PREFIX" "$RESULT_ROOT" "$RESOURCE_GROUP" "$STORAGE_BUDGET_GB"; do
    if [[ "$value" == *","* ]] || [[ "$value" == *$'\n'* ]]; then
        vls_die "UGE -v values may not contain commas or newlines: $value"
    fi
done

cd "$REPO_DIR"
GIT_REVISION=$(git rev-parse HEAD 2>/dev/null || printf unknown)
if [[ -z "$(git status --porcelain --untracked-files=normal 2>/dev/null)" ]]; then
    GIT_WORKTREE_STATE=clean
else
    GIT_WORKTREE_STATE=modified_or_untracked
fi

if [[ "$RESUME" == "0" ]]; then
    if [[ -L "$RESULT_ROOT" ]]; then
        vls_die "Refusing a symlink as the result root: $RESULT_ROOT"
    fi
    if vls_directory_has_files "$RESULT_ROOT"; then
        vls_die "Refusing to reuse a nonempty result directory; choose a new run or set TDGL_RESUME=1."
    fi
    mkdir -p "$RESULT_ROOT"
else
    if [[ ! -d "$RESULT_ROOT" ]] || [[ -L "$RESULT_ROOT" ]]; then
        vls_die "Cannot resume a missing or symlinked result directory: $RESULT_ROOT"
    fi
fi
RESULT_ROOT=$(cd "$RESULT_ROOT" && pwd -P)
case "$RESULT_ROOT/" in
    "$REPO_DIR/tdgl/"* | "$REPO_DIR/my_scripts/"*)
        vls_die "Place results outside tdgl/ and my_scripts/ so source snapshotting cannot recurse."
        ;;
esac
LOG_DIR="$RESULT_ROOT/logs"
mkdir -p "$LOG_DIR"

SOURCE_SNAPSHOT="$LOG_DIR/source_snapshot"
SOURCE_CHECKSUMS="$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS"
SNAPSHOT_TMP=""
SUBMISSION_RECORD=""
SUBMISSION_COMPLETE=0

append_submission_record() {
    local line
    for line in "$@"; do
        printf '%s\n' "$line" >> "$SUBMISSION_RECORD"
    done
}

job_id_from_terse() {
    local raw=$1
    local job_id

    if [[ "$raw" == *$'\n'* ]]; then
        vls_die "qsub -terse returned multiple lines: $raw"
        return
    fi
    job_id=${raw%%.*}
    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        vls_die "Could not parse the UGE job ID from qsub -terse output: $raw"
        return
    fi
    printf '%s\n' "$job_id"
}

cleanup_submit() {
    local status=$?
    trap - EXIT
    if [[ -n "$SNAPSHOT_TMP" ]] && [[ -d "$SNAPSHOT_TMP" ]]; then
        rm -rf -- "$SNAPSHOT_TMP"
    fi
    if [[ -n "$SUBMISSION_RECORD" ]] && [[ -f "$SUBMISSION_RECORD" ]] &&
        [[ "$SUBMISSION_COMPLETE" != "1" ]]; then
        {
            printf '%s\n' \
                "submission_final_status=partial_or_failed" \
                "submission_exit_status=$status" \
                "submission_ended_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        } >> "$SUBMISSION_RECORD" || true
    fi
    exit "$status"
}
trap cleanup_submit EXIT

if [[ "$RESUME" == "0" ]]; then
    SNAPSHOT_TMP="$LOG_DIR/.source_snapshot.$$.tmp"
    if [[ -n "$(find "$REPO_DIR/tdgl" "$REPO_DIR/my_scripts" -type l -print -quit)" ]]; then
        vls_die "Source trees contain a symlink; this workflow snapshots regular files only."
    fi
    mkdir -p "$SNAPSHOT_TMP/tdgl" "$SNAPSHOT_TMP/my_scripts"
    rsync -a --safe-links \
        --exclude='__pycache__' --exclude='*.py[co]' --exclude='.DS_Store' \
        "$REPO_DIR/tdgl/" "$SNAPSHOT_TMP/tdgl/"
    rsync -a --safe-links \
        --exclude='__pycache__' --exclude='*.py[co]' --exclude='.DS_Store' \
        "$REPO_DIR/my_scripts/" "$SNAPSHOT_TMP/my_scripts/"
    for root_file in setup.py pyproject.toml README.md; do
        if [[ -f "$REPO_DIR/$root_file" ]]; then
            rsync -a "$REPO_DIR/$root_file" "$SNAPSHOT_TMP/"
        fi
    done
    if [[ -n "$(find "$SNAPSHOT_TMP" ! -type d ! -type f -print -quit)" ]]; then
        vls_die "Source trees contain a symlink or special file; refusing an incompletely hashed snapshot."
    fi
    {
        printf '%s\n' \
            "schema=1" \
            "git_revision=$GIT_REVISION" \
            "git_worktree=$GIT_WORKTREE_STATE" \
            "created_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } > "$SNAPSHOT_TMP/_SOURCE_INFO"
    (
        cd "$SNAPSHOT_TMP"
        find . -type f ! -name _SOURCE_SHA256SUMS -print0 |
            LC_ALL=C sort -z |
            xargs -0 sha256sum > _SOURCE_SHA256SUMS
    )
    mv "$SNAPSHOT_TMP" "$SOURCE_SNAPSHOT"
    SNAPSHOT_TMP=""
fi

if [[ ! -s "$SOURCE_CHECKSUMS" ]]; then
    vls_die "Missing immutable source manifest: $SOURCE_CHECKSUMS"
fi
SOURCE_DIGEST=$(sha256sum "$SOURCE_CHECKSUMS" | awk '{print $1}')
vls_verify_source_snapshot "$SOURCE_SNAPSHOT" "$SOURCE_DIGEST"
vls_enforce_storage_budget "$RESULT_ROOT" "$STORAGE_BUDGET_GB"

SNAPSHOT_WORKFLOW="$SOURCE_SNAPSHOT/my_scripts/workflows/hoffman2/vortex_lattice_survey"
SNAPSHOT_DRIVER="$SOURCE_SNAPSHOT/my_scripts/simulations/simulate_vortex_lattice_survey.py"
if [[ ! -f "$SNAPSHOT_DRIVER" ]]; then
    vls_die "Immutable snapshot is missing the survey driver: $SNAPSHOT_DRIVER"
fi
for workflow_file in "${WORKFLOW_FILES[@]}"; do
    if [[ ! -f "$SNAPSHOT_WORKFLOW/$workflow_file" ]]; then
        vls_die "Immutable snapshot is missing workflow file: $workflow_file"
    fi
done

RUN_SIGNATURE=$(vls_run_signature "$PRESET" "$SOURCE_DIGEST" "$STORAGE_BUDGET_GB")
PLAN_READY="$RESULT_ROOT/_PLAN_READY"
ROOT_SUCCESS="$RESULT_ROOT/_SUCCESS.json"
if [[ -f "$PLAN_READY" ]]; then
    vls_require_plan_marker "$PLAN_READY" "$RUN_ID" "$RUN_SIGNATURE"
fi
if [[ -L "$ROOT_SUCCESS" ]]; then
    vls_die "Refusing a symlinked root success marker: $ROOT_SUCCESS"
fi
if [[ -s "$ROOT_SUCCESS" ]]; then
    if [[ ! -f "$PLAN_READY" ]]; then
        vls_die "Refusing a root success marker without a matching plan marker."
    fi
    echo "$RUN_ID has a root success marker; submitting a full integrity revalidation."
fi

COMMON_VARS="TDGL_ENV_PREFIX=$ENV_PREFIX,TDGL_REBUILD_ENV=$REBUILD_ENV,TDGL_SOURCE_SNAPSHOT=$SOURCE_SNAPSHOT,TDGL_SOURCE_DIGEST=$SOURCE_DIGEST,TDGL_RESOURCE_GROUP=$RESOURCE_GROUP"
RUN_VARS="$COMMON_VARS,TDGL_RUN_ID=$RUN_ID,TDGL_RESULT_ROOT=$RESULT_ROOT,TDGL_PRESET=$PRESET,TDGL_RESUME=$RESUME,TDGL_STORAGE_BUDGET_GB=$STORAGE_BUDGET_GB,TDGL_TASK_SOFT_WALL_SECONDS=$TASK_SOFT_WALL_SECONDS"

ACCOUNT_ENTRY_LIMIT=500
if (( SCHEDULER_ENTRIES > ACCOUNT_ENTRY_LIMIT )); then
    vls_die "This submission needs $SCHEDULER_ENTRIES scheduler entries, above the account limit of $ACCOUNT_ENTRY_LIMIT."
fi
echo "Required free scheduler entries before submission: $SCHEDULER_ENTRIES (account limit: $ACCOUNT_ENTRY_LIMIT)."
if [[ "$PRESET" == "survey" ]]; then
    echo "WARNING: do not overlap this 259-entry survey with another full 259-entry campaign; 518 exceeds the 500-entry account limit." >&2
fi

# This record is intentionally created before the first qsub and appended after
# every accepted job.  If a later qsub fails, the EXIT trap leaves the accepted
# prefix and an explicit partial/failed status for recovery with qstat/qdel.
RECORD="$LOG_DIR/submission_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
if [[ -e "$RECORD" ]] || [[ -L "$RECORD" ]]; then
    vls_die "Refusing to replace an existing submission record: $RECORD"
fi
SUBMISSION_RECORD="$RECORD"
{
    printf '%s\n' \
        "record_schema=2" \
        "submission_status=in_progress" \
        "submission_started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "run_id=$RUN_ID" \
        "preset=$PRESET" \
        "resource_group=$RESOURCE_GROUP" \
        "storage_budget_gb=$STORAGE_BUDGET_GB" \
        "branch_tasks_per_wave=16" \
        "field_waves=$FIELD_WAVES" \
        "state_allocations=$STATE_ALLOCATIONS" \
        "scheduler_entries=$SCHEDULER_ENTRIES" \
        "account_entry_limit=$ACCOUNT_ENTRY_LIMIT" \
        "required_free_scheduler_entries=$SCHEDULER_ENTRIES" \
        "max_concurrent=$MAX_CONCURRENT" \
        "setup_h_rt=$SETUP_H_RT" \
        "setup_h_data=$SETUP_H_DATA" \
        "plan_h_rt=$PLAN_H_RT" \
        "plan_h_data=$PLAN_H_DATA" \
        "task_h_rt=$TASK_H_RT" \
        "task_h_data=$TASK_H_DATA" \
        "task_soft_wall_seconds=$TASK_SOFT_WALL_SECONDS" \
        "aggregate_h_rt=$AGGREGATE_H_RT" \
        "aggregate_h_data=$AGGREGATE_H_DATA" \
        "source_digest=$SOURCE_DIGEST" \
        "source_snapshot=$SOURCE_SNAPSHOT" \
        "environment_prefix=$ENV_PREFIX" \
        "result_root=$RESULT_ROOT"
} > "$SUBMISSION_RECORD"

# `-clear` drops site/user/cwd request-file options before this complete,
# explicit request is applied.  In particular, no inherited `highp` resource
# can turn this campus-account submission into an unschedulable owned-node job.
SETUP_JOB=$(
    qsub -clear -terse -cwd -j y -hard -pe shared 1 \
        -N vls_setup -o "$LOG_DIR" \
        -l "h_rt=$SETUP_H_RT,h_data=$SETUP_H_DATA" \
        -v "$COMMON_VARS" \
        "$SNAPSHOT_WORKFLOW/setup_vortex_lattice_environment.uge.sh"
)
append_submission_record "setup_job_raw=$SETUP_JOB"
SETUP_JOB_ID=$(job_id_from_terse "$SETUP_JOB")
append_submission_record "setup_job_id=$SETUP_JOB_ID"

PLAN_JOB=$(
    qsub -clear -terse -cwd -j y -hard -pe shared 1 \
        -N vls_plan -o "$LOG_DIR" \
        -hold_jid "$SETUP_JOB_ID" \
        -l "h_rt=$PLAN_H_RT,h_data=$PLAN_H_DATA" \
        -v "$RUN_VARS" \
        "$SNAPSHOT_WORKFLOW/plan_vortex_lattice.uge.sh"
)
append_submission_record "plan_job_raw=$PLAN_JOB"
PLAN_JOB_ID=$(job_id_from_terse "$PLAN_JOB")
append_submission_record "plan_job_id=$PLAN_JOB_ID"

WAVE_JOBS=()
WAVE_JOB_IDS=()
PREVIOUS_JOB_ID="$PLAN_JOB_ID"
FINAL_POINT_INDEX=$((FIELD_WAVES - 1))
for ((point_index = 0; point_index < FIELD_WAVES; point_index++)); do
    wave_number=$((point_index + 1))
    wave_pad=$(printf '%02d' "$wave_number")
    WAVE_VARS="$RUN_VARS,TDGL_POINT_INDEX=$point_index,TDGL_FINAL_POINT_INDEX=$FINAL_POINT_INDEX"
    WAVE_JOB=$(
        qsub -clear -terse -cwd -j y -hard -pe shared 1 -m a -notify \
            -N "vls_w$wave_pad" -o "$LOG_DIR" \
            -hold_jid "$PREVIOUS_JOB_ID" \
            -t 1-16 -tc "$MAX_CONCURRENT" \
            -l "h_rt=$TASK_H_RT,h_data=$TASK_H_DATA" \
            -v "$WAVE_VARS" \
            "$SNAPSHOT_WORKFLOW/run_vortex_lattice_task.uge.sh"
    )
    append_submission_record "wave_${wave_pad}_job_raw=$WAVE_JOB"
    WAVE_JOB_ID=$(job_id_from_terse "$WAVE_JOB")
    WAVE_JOBS+=("$WAVE_JOB")
    WAVE_JOB_IDS+=("$WAVE_JOB_ID")
    append_submission_record \
        "wave_${wave_pad}_point_index=$point_index" \
        "wave_${wave_pad}_job_id=$WAVE_JOB_ID"
    PREVIOUS_JOB_ID="$WAVE_JOB_ID"
done
FINAL_WAVE_JOB_ID="$PREVIOUS_JOB_ID"

AGGREGATE_JOB=$(
    qsub -clear -terse -cwd -j y -hard -pe shared 1 -m a -notify \
        -N vls_aggregate -o "$LOG_DIR" \
        -hold_jid "$FINAL_WAVE_JOB_ID" \
        -l "h_rt=$AGGREGATE_H_RT,h_data=$AGGREGATE_H_DATA" \
        -v "$RUN_VARS" \
        "$SNAPSHOT_WORKFLOW/aggregate_vortex_lattice.uge.sh"
)
append_submission_record "aggregate_job_raw=$AGGREGATE_JOB"
AGGREGATE_JOB_ID=$(job_id_from_terse "$AGGREGATE_JOB")
append_submission_record \
    "aggregate_job_id=$AGGREGATE_JOB_ID" \
    "submission_final_status=complete" \
    "submission_ended_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
SUBMISSION_COMPLETE=1

trap - EXIT
echo "Environment job: $SETUP_JOB"
echo "Planning job: $PLAN_JOB"
for ((point_index = 0; point_index < FIELD_WAVES; point_index++)); do
    printf 'Field wave %02d/%02d (point index %d): %s\n' \
        "$((point_index + 1))" "$FIELD_WAVES" "$point_index" \
        "${WAVE_JOBS[$point_index]}"
done
echo "Aggregate job: $AGGREGATE_JOB"
echo "Run ID: $RUN_ID"
echo "Preset: $PRESET"
echo "State allocations: $FIELD_WAVES waves x 16 branches = $STATE_ALLOCATIONS"
echo "Maximum simultaneous one-core solvers: $MAX_CONCURRENT"
echo "Resource group: $RESOURCE_GROUP (highp omitted)"
echo "Storage budget: $STORAGE_BUDGET_GB GB"
echo "Results: $RESULT_ROOT"
echo "Logs: $LOG_DIR"
echo "Immutable source digest: $SOURCE_DIGEST"
echo "Resume with the same TDGL_RUN_ID, TDGL_RESULT_ROOT, TDGL_PRESET, and TDGL_STORAGE_BUDGET_GB plus TDGL_RESUME=1."
