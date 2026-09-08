#!/bin/bash
# Submit setup, planning, one-core array tasks, and aggregation on Hoffman2.
# Run this helper from the repository root.

set -euo pipefail

REPO_DIR="${TDGL_REPO_DIR:-$(pwd)}"
REPO_DIR=$(cd "$REPO_DIR" && pwd -P)
ENV_PREFIX="${TDGL_ENV_PREFIX:-$HOME/.conda/envs/py-s-d-tdgl}"
RUN_ID="${TDGL_RUN_ID:-zhang_2020_$(date +%Y%m%d_%H%M%S)}"
if [[ -n "${TDGL_RESULT_ROOT:-}" ]]; then
    RESULT_ROOT="$TDGL_RESULT_ROOT"
    RESULT_ROOT_EXPLICIT=1
elif [[ -n "${SCRATCH:-}" ]]; then
    RESULT_ROOT="$SCRATCH/py-s-d-tdgl/results/$RUN_ID"
    RESULT_ROOT_EXPLICIT=0
else
    echo "Set TDGL_RESULT_ROOT or run on Hoffman2 with SCRATCH configured." >&2
    exit 2
fi
PRESET="${TDGL_PRESET:-paper}"
ARRAY_TASKS="${TDGL_ARRAY_TASKS:-256}"
MAX_CONCURRENT="${TDGL_MAX_CONCURRENT:-256}"
STORAGE_BUDGET_GB="${TDGL_STORAGE_BUDGET_GB:-15}"
IMPORT_RESULT_ROOT="${TDGL_IMPORT_RESULT_ROOT:-}"
IMPORT_MODE="${TDGL_IMPORT_MODE:-copy}"
RESUME="${TDGL_RESUME:-0}"
REBUILD_ENV="${TDGL_REBUILD_ENV:-0}"
TASK_H_RT="${TDGL_TASK_H_RT:-23:30:00}"
TASK_H_DATA="${TDGL_TASK_H_DATA:-16G}"
TASK_SOFT_WALL_SECONDS="${TDGL_TASK_SOFT_WALL_SECONDS:-79200}"
PLAN_H_RT="${TDGL_PLAN_H_RT:-4:00:00}"
PLAN_H_DATA="${TDGL_PLAN_H_DATA:-8G}"
AGGREGATE_H_RT="${TDGL_AGGREGATE_H_RT:-4:00:00}"
AGGREGATE_H_DATA="${TDGL_AGGREGATE_H_DATA:-16G}"
WORKFLOW_DIR="$REPO_DIR/my_scripts/workflows/hoffman2/zhang_2020"
DRIVER="$REPO_DIR/my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py"

if [[ "$PRESET" == "paper" && "$RESULT_ROOT_EXPLICIT" != "1" ]]; then
    echo "The paper preset requires an explicit TDGL_RESULT_ROOT." >&2
    echo "Use adequately sized project storage, or explicitly choose SCRATCH and export promptly." >&2
    exit 2
fi

if [[ "$ENV_PREFIX" != /* ]]; then
    ENV_PREFIX="$REPO_DIR/$ENV_PREFIX"
fi
if [[ "$RESULT_ROOT" != /* ]]; then
    RESULT_ROOT="$REPO_DIR/$RESULT_ROOT"
fi

is_bounded_count() {
    [[ "$1" =~ ^[0-9]+$ ]] && (( 10#$1 >= 1 && 10#$1 <= 256 ))
}

is_runtime() {
    [[ "$1" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]
}

is_memory() {
    [[ "$1" =~ ^[1-9][0-9]*[KkMmGgTt]?$ ]]
}

is_positive_decimal() {
    [[ "$1" =~ ^([1-9][0-9]*([.][0-9]*)?|0[.][0-9]*[1-9][0-9]*)$ ]]
}

if ! command -v qsub >/dev/null 2>&1; then
    echo "qsub is not available; run this helper on a Hoffman2 login node." >&2
    exit 2
fi
if [[ ! -f "$DRIVER" ]]; then
    echo "Missing Zhang reproduction driver: $DRIVER" >&2
    exit 2
fi
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "TDGL_RUN_ID may contain only letters, digits, dot, underscore, and dash." >&2
    exit 2
fi
if [[ ! "$PRESET" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Unsafe TDGL_PRESET: $PRESET" >&2
    exit 2
fi
case "$PRESET" in
    smoke | quick | paper) ;;
    *)
        echo "TDGL_PRESET must be smoke, quick, or paper, not: $PRESET" >&2
        exit 2
        ;;
esac
if ! is_bounded_count "$ARRAY_TASKS"; then
    echo "TDGL_ARRAY_TASKS must be an integer in 1..256, not: $ARRAY_TASKS" >&2
    exit 2
fi
if ! is_bounded_count "$MAX_CONCURRENT"; then
    echo "TDGL_MAX_CONCURRENT must be an integer in 1..256, not: $MAX_CONCURRENT" >&2
    exit 2
fi
if ! is_positive_decimal "$STORAGE_BUDGET_GB"; then
    echo "TDGL_STORAGE_BUDGET_GB must be a positive decimal, not: $STORAGE_BUDGET_GB" >&2
    exit 2
fi
ARRAY_TASKS=$((10#$ARRAY_TASKS))
MAX_CONCURRENT=$((10#$MAX_CONCURRENT))
if (( MAX_CONCURRENT > ARRAY_TASKS )); then
    echo "TDGL_MAX_CONCURRENT cannot exceed TDGL_ARRAY_TASKS." >&2
    exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
    echo "TDGL_RESUME must be 0 or 1, not: $RESUME" >&2
    exit 2
fi
if [[ "$REBUILD_ENV" != "0" && "$REBUILD_ENV" != "1" ]]; then
    echo "TDGL_REBUILD_ENV must be 0 or 1, not: $REBUILD_ENV" >&2
    exit 2
fi
if [[ "$RESUME" == "1" && "$REBUILD_ENV" == "1" ]]; then
    echo "TDGL_REBUILD_ENV=1 is incompatible with TDGL_RESUME=1." >&2
    echo "Use a new run ID/result directory for a rebuilt dependency stack." >&2
    exit 2
fi
if [[ "$IMPORT_MODE" != "copy" && "$IMPORT_MODE" != "move" ]]; then
    echo "TDGL_IMPORT_MODE must be copy or move." >&2
    exit 2
fi
if [[ -n "$IMPORT_RESULT_ROOT" ]]; then
    if [[ "$IMPORT_RESULT_ROOT" != /* ]] || [[ ! -d "$IMPORT_RESULT_ROOT" ]]; then
        echo "TDGL_IMPORT_RESULT_ROOT must be an existing absolute directory." >&2
        exit 2
    fi
    IMPORT_RESULT_ROOT=$(cd "$IMPORT_RESULT_ROOT" && pwd -P)
fi
if ! is_runtime "$TASK_H_RT" || ! is_runtime "$PLAN_H_RT" ||
    ! is_runtime "$AGGREGATE_H_RT"; then
    echo "Runtime values must use H+:MM:SS with two-digit minutes/seconds." >&2
    exit 2
fi
if [[ ! "$TASK_SOFT_WALL_SECONDS" =~ ^[0-9]+$ ]] ||
    (( 10#$TASK_SOFT_WALL_SECONDS < 1 )); then
    echo "TDGL_TASK_SOFT_WALL_SECONDS must be a positive integer." >&2
    exit 2
fi
TASK_SOFT_WALL_SECONDS=$((10#$TASK_SOFT_WALL_SECONDS))
IFS=: read -r TASK_HOURS TASK_MINUTES TASK_SECONDS <<< "$TASK_H_RT"
TASK_H_RT_SECONDS=$((10#$TASK_HOURS * 3600 + 10#$TASK_MINUTES * 60 + 10#$TASK_SECONDS))
IFS=: read -r PLAN_HOURS PLAN_MINUTES PLAN_SECONDS <<< "$PLAN_H_RT"
PLAN_H_RT_SECONDS=$((10#$PLAN_HOURS * 3600 + 10#$PLAN_MINUTES * 60 + 10#$PLAN_SECONDS))
IFS=: read -r AGG_HOURS AGG_MINUTES AGG_SECONDS <<< "$AGGREGATE_H_RT"
AGGREGATE_H_RT_SECONDS=$((10#$AGG_HOURS * 3600 + 10#$AGG_MINUTES * 60 + 10#$AGG_SECONDS))
if (( TASK_H_RT_SECONDS > 86400 || PLAN_H_RT_SECONDS > 86400 || AGGREGATE_H_RT_SECONDS > 86400 )); then
    echo "Campus-account jobs cannot request more than 24:00:00." >&2
    exit 2
fi
if (( TASK_SOFT_WALL_SECONDS > TASK_H_RT_SECONDS - 900 )); then
    echo "TDGL_TASK_SOFT_WALL_SECONDS must leave at least 900 seconds for checkpoint sync." >&2
    exit 2
fi
if ! is_memory "$TASK_H_DATA" || ! is_memory "$PLAN_H_DATA" ||
    ! is_memory "$AGGREGATE_H_DATA"; then
    echo "Memory values must be positive UGE quantities such as 16G." >&2
    exit 2
fi

for value in "$REPO_DIR" "$ENV_PREFIX" "$RESULT_ROOT" "$STORAGE_BUDGET_GB" "$IMPORT_RESULT_ROOT"; do
    if [[ "$value" == *","* ]] || [[ "$value" == *$'\n'* ]]; then
        echo "UGE -v values may not contain commas or newlines: $value" >&2
        exit 2
    fi
done

cd "$REPO_DIR"
if [[ "$RESUME" == "0" ]] && [[ -d "$RESULT_ROOT" ]] &&
    [[ -n "$(find "$RESULT_ROOT" -mindepth 1 -print -quit)" ]]; then
    echo "Refusing to reuse nonempty result directory: $RESULT_ROOT" >&2
    exit 2
fi
if [[ "$RESUME" == "1" ]] && [[ ! -d "$RESULT_ROOT" ]]; then
    echo "Cannot resume missing result directory: $RESULT_ROOT" >&2
    exit 2
fi

LOG_DIR="$RESULT_ROOT/logs"
mkdir -p "$LOG_DIR"

# Freeze the Python sources used by every queued stage. The shared environment
# supplies third-party dependencies only; PYTHONPATH points at this snapshot,
# so a later edit or another editable checkout cannot mix code revisions.
SOURCE_SNAPSHOT="$LOG_DIR/source_snapshot"
SOURCE_CHECKSUMS="$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS"
if [[ "$RESUME" == "0" ]]; then
    SNAPSHOT_TMP="$LOG_DIR/.source_snapshot.$$.tmp"
    mkdir -p \
        "$SNAPSHOT_TMP/tdgl" \
        "$SNAPSHOT_TMP/my_scripts/reproductions" \
        "$SNAPSHOT_TMP/my_scripts/workflows/hoffman2/zhang_2020"
    rsync -a --exclude='__pycache__' --exclude='*.py[co]' \
        "$REPO_DIR/tdgl/" "$SNAPSHOT_TMP/tdgl/"
    rsync -a --exclude='__pycache__' --exclude='*.py[co]' \
        "$REPO_DIR/my_scripts/reproductions/" \
        "$SNAPSHOT_TMP/my_scripts/reproductions/"
    rsync -a "$WORKFLOW_DIR/environment_fingerprint.py" \
        "$SNAPSHOT_TMP/my_scripts/workflows/hoffman2/zhang_2020/"
    {
        printf 'schema=1\n'
        printf 'git_revision=%s\n' "$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || printf unknown)"
        if [[ -n "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
            printf 'git_worktree=dirty\n'
        else
            printf 'git_worktree=clean\n'
        fi
        printf 'created_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } > "$SNAPSHOT_TMP/_SOURCE_INFO"
    (
        cd "$SNAPSHOT_TMP"
        find tdgl my_scripts _SOURCE_INFO -type f -print0 |
            LC_ALL=C sort -z |
            xargs -0 sha256sum > _SOURCE_SHA256SUMS
    )
    mv "$SNAPSHOT_TMP" "$SOURCE_SNAPSHOT"
fi
if [[ ! -s "$SOURCE_CHECKSUMS" ]]; then
    echo "Missing immutable source manifest: $SOURCE_CHECKSUMS" >&2
    exit 2
fi
SOURCE_DIGEST=$(sha256sum "$SOURCE_CHECKSUMS" | awk '{print $1}')
(
    cd "$SOURCE_SNAPSHOT"
    sha256sum -c _SOURCE_SHA256SUMS >/dev/null
)

RUN_SIGNATURE="v3|preset=$PRESET|array_tasks=$ARRAY_TASKS|storage_gb=$STORAGE_BUDGET_GB|source=$SOURCE_DIGEST"
SUCCESS_MARKER="$RESULT_ROOT/_SUCCESS"
if [[ -f "$SUCCESS_MARKER" ]]; then
    if grep -Fxq "status=complete" "$SUCCESS_MARKER" &&
        grep -Fxq "run_id=$RUN_ID" "$SUCCESS_MARKER" &&
        grep -Fxq "run_signature=$RUN_SIGNATURE" "$SUCCESS_MARKER"; then
        echo "$RUN_ID is already complete: $RESULT_ROOT"
        exit 0
    fi
    echo "Refusing an invalid or stale success marker: $SUCCESS_MARKER" >&2
    exit 2
fi

COMMON_VARS="TDGL_REPO_DIR=$REPO_DIR,TDGL_ENV_PREFIX=$ENV_PREFIX,TDGL_REBUILD_ENV=$REBUILD_ENV,TDGL_SOURCE_SNAPSHOT=$SOURCE_SNAPSHOT,TDGL_SOURCE_DIGEST=$SOURCE_DIGEST"
RUN_VARS="$COMMON_VARS,TDGL_RUN_ID=$RUN_ID,TDGL_RESULT_ROOT=$RESULT_ROOT,TDGL_PRESET=$PRESET,TDGL_ARRAY_TASKS=$ARRAY_TASKS,TDGL_STORAGE_BUDGET_GB=$STORAGE_BUDGET_GB,TDGL_TASK_SOFT_WALL_SECONDS=$TASK_SOFT_WALL_SECONDS,TDGL_RESUME=$RESUME"
if [[ -n "$IMPORT_RESULT_ROOT" ]]; then
    RUN_VARS="$RUN_VARS,TDGL_IMPORT_RESULT_ROOT=$IMPORT_RESULT_ROOT,TDGL_IMPORT_MODE=$IMPORT_MODE"
fi

SETUP_JOB=$(
    qsub -terse -N z20_setup -o "$LOG_DIR" -v "$COMMON_VARS" \
        "$WORKFLOW_DIR/setup_zhang_environment.uge.sh"
)
SETUP_JOB_ID="${SETUP_JOB%%.*}"

PLAN_JOB=$(
    qsub -terse -N z20_plan -o "$LOG_DIR" -hold_jid "$SETUP_JOB_ID" \
        -l "h_rt=$PLAN_H_RT,h_data=$PLAN_H_DATA" \
        -v "$RUN_VARS" "$WORKFLOW_DIR/plan_zhang.uge.sh"
)
PLAN_JOB_ID="${PLAN_JOB%%.*}"

ARRAY_JOB=$(
    qsub -terse -N z20_task -o "$LOG_DIR" -hold_jid "$PLAN_JOB_ID" \
        -t "1-$ARRAY_TASKS" -tc "$MAX_CONCURRENT" \
        -l "h_rt=$TASK_H_RT,h_data=$TASK_H_DATA" \
        -v "$RUN_VARS" "$WORKFLOW_DIR/run_zhang_task.uge.sh"
)
ARRAY_JOB_ID="${ARRAY_JOB%%.*}"

AGGREGATE_JOB=$(
    qsub -terse -N z20_aggregate -o "$LOG_DIR" -hold_jid "$ARRAY_JOB_ID" \
        -l "h_rt=$AGGREGATE_H_RT,h_data=$AGGREGATE_H_DATA" \
        -v "$RUN_VARS" "$WORKFLOW_DIR/aggregate_zhang.uge.sh"
)

SUBMISSION_RECORD="$LOG_DIR/submission_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
{
    printf '%s\n' \
        "run_id=$RUN_ID" \
        "preset=$PRESET" \
        "array_tasks=$ARRAY_TASKS" \
        "max_concurrent=$MAX_CONCURRENT" \
        "storage_budget_gb=$STORAGE_BUDGET_GB" \
        "plan_h_rt=$PLAN_H_RT" \
        "plan_h_data=$PLAN_H_DATA" \
        "task_h_rt=$TASK_H_RT" \
        "task_h_data=$TASK_H_DATA" \
        "task_soft_wall_seconds=$TASK_SOFT_WALL_SECONDS" \
        "aggregate_h_rt=$AGGREGATE_H_RT" \
        "aggregate_h_data=$AGGREGATE_H_DATA" \
        "import_result_root=$IMPORT_RESULT_ROOT" \
        "import_mode=$IMPORT_MODE" \
        "source_digest=$SOURCE_DIGEST" \
        "source_snapshot=$SOURCE_SNAPSHOT" \
        "setup_job=$SETUP_JOB" \
        "plan_job=$PLAN_JOB" \
        "array_job=$ARRAY_JOB" \
        "aggregate_job=$AGGREGATE_JOB" \
        "result_root=$RESULT_ROOT" \
        "submitted_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$SUBMISSION_RECORD"

echo "Environment job: $SETUP_JOB"
echo "Planning job: $PLAN_JOB"
echo "Array job: $ARRAY_JOB (at most $MAX_CONCURRENT one-core tasks at once)"
echo "Aggregate job: $AGGREGATE_JOB"
echo "Run ID: $RUN_ID"
echo "Results: $RESULT_ROOT"
echo "Storage budget: $STORAGE_BUDGET_GB GB"
echo "Logs: $LOG_DIR"
echo "Immutable source digest: $SOURCE_DIGEST"
echo "Resume with the same TDGL_RUN_ID, TDGL_RESULT_ROOT, TDGL_PRESET, TDGL_ARRAY_TASKS, and TDGL_STORAGE_BUDGET_GB plus TDGL_RESUME=1."
