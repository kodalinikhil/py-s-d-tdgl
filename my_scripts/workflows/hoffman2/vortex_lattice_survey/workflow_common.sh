#!/bin/bash
# Shared helpers for the Hoffman2 vortex-lattice survey workflow.

# Account-specific Hoffman2 defaults.  Keep the resource-group label as
# provenance only: campus jobs are selected by omitting the `highp` resource.
VLS_HOFFMAN_USER=nkodali2
VLS_HOFFMAN_HOME=/u/home/n/nkodali2
VLS_HOFFMAN_REPO=/u/home/n/nkodali2/py-s-d-tdgl
VLS_HOFFMAN_SCRATCH=/u/scratch/n/nkodali2
VLS_HOFFMAN_RESULT_BASE=/u/scratch/n/nkodali2/py-s-d-tdgl/results/vortex_lattice_survey
VLS_HOFFMAN_ENV=/u/home/n/nkodali2/.conda/envs/py-s-d-tdgl
VLS_RESOURCE_GROUP=campus
VLS_MAX_STORAGE_BUDGET_GB=15

vls_die() {
    echo "$*" >&2
    return 2
}

vls_require_safe_token() {
    local name=$1
    local value=$2
    if [[ ! "$value" =~ ^[A-Za-z0-9._-]+$ ]]; then
        vls_die "$name may contain only letters, digits, dot, underscore, and dash."
    fi
}

vls_require_boolean() {
    local name=$1
    local value=$2
    if [[ "$value" != "0" && "$value" != "1" ]]; then
        vls_die "$name must be 0 or 1, not: $value"
    fi
}

vls_require_campus_resource_group() {
    local value=$1
    if [[ "$value" != "$VLS_RESOURCE_GROUP" ]]; then
        vls_die "TDGL_RESOURCE_GROUP must be campus; this account has no highp access."
    fi
}

vls_require_storage_budget() {
    local value=$1
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]] ||
        (( 10#$value > VLS_MAX_STORAGE_BUDGET_GB )); then
        vls_die "TDGL_STORAGE_BUDGET_GB must be an integer in 1..$VLS_MAX_STORAGE_BUDGET_GB."
    fi
}

vls_storage_used_kib() {
    local root=$1
    local used_kib

    if [[ -L "$root" ]] || [[ ! -d "$root" ]]; then
        vls_die "Cannot audit a missing or symlinked directory: $root"
        return
    fi
    if ! command -v du >/dev/null 2>&1; then
        vls_die "du is required to enforce the campaign storage budget."
        return
    fi
    if ! used_kib=$(du -sk "$root" | awk '{print $1}'); then
        vls_die "Could not measure storage under $root."
        return
    fi
    if [[ ! "$used_kib" =~ ^[0-9]+$ ]]; then
        vls_die "Could not parse measured storage under $root."
        return
    fi
    printf '%s\n' "$used_kib"
}

vls_enforce_storage_budget() {
    local root=$1
    local budget_gb=$2
    local used_kib
    local limit_kib

    vls_require_storage_budget "$budget_gb" || return
    used_kib=$(vls_storage_used_kib "$root") || return
    # du -k reports KiB; the user-supplied cap is decimal GB.
    limit_kib=$((10#$budget_gb * 1000000000 / 1024))
    if (( used_kib > limit_kib )); then
        vls_die "Campaign uses ${used_kib} KiB, above its ${budget_gb} GB storage budget."
        return
    fi
    printf 'storage_used_kib=%s storage_limit_kib=%s\n' "$used_kib" "$limit_kib"
}

vls_require_sync_headroom() {
    local result_root=$1
    local incoming_tree=$2
    local budget_gb=$3
    local used_kib
    local incoming_kib
    local limit_kib

    vls_require_storage_budget "$budget_gb" || return
    used_kib=$(vls_storage_used_kib "$result_root") || return
    incoming_kib=$(vls_storage_used_kib "$incoming_tree") || return
    limit_kib=$((10#$budget_gb * 1000000000 / 1024))
    # rsync may temporarily keep the prior shared file and its replacement.
    # Counting the entire incoming task tree is deliberately conservative.
    if (( used_kib + incoming_kib > limit_kib )); then
        vls_die "Sync needs up to $((used_kib + incoming_kib)) KiB, above the ${budget_gb} GB campaign budget."
        return
    fi
    printf 'storage_pre_sync_kib=%s incoming_task_kib=%s storage_limit_kib=%s\n' \
        "$used_kib" "$incoming_kib" "$limit_kib"
}

vls_field_wave_count() {
    case "$1" in
        smoke) printf '1\n' ;;
        quick) printf '5\n' ;;
        survey) printf '16\n' ;;
        *) vls_die "Unknown vortex-lattice preset: $1" ;;
    esac
}

vls_is_runtime() {
    [[ "$1" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]
}

vls_is_memory() {
    [[ "$1" =~ ^[1-9][0-9]*[KkMmGgTt]?$ ]]
}

vls_runtime_seconds() {
    local hours minutes seconds
    IFS=: read -r hours minutes seconds <<< "$1"
    printf '%d\n' "$((10#$hours * 3600 + 10#$minutes * 60 + 10#$seconds))"
}

vls_directory_has_files() {
    [[ -d "$1" ]] && [[ -n "$(find "$1" -mindepth 1 -print -quit)" ]]
}

vls_pin_threads() {
    local work_root=$1
    export MPLBACKEND=Agg
    export MPLCONFIGDIR="$work_root/matplotlib"
    export NUMBA_CACHE_DIR="$work_root/numba"
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export LOKY_MAX_CPU_COUNT=1
    export NUMBA_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1
    export BLIS_NUM_THREADS=1
    mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
}

vls_verify_source_snapshot() {
    local source_snapshot=$1
    local expected_digest=$2
    local actual_digest
    local actual_file_count
    local expected_file_count

    if [[ -L "$source_snapshot" ]] || [[ ! -d "$source_snapshot" ]] ||
        [[ -L "$source_snapshot/_SOURCE_SHA256SUMS" ]] ||
        [[ ! -s "$source_snapshot/_SOURCE_SHA256SUMS" ]]; then
        vls_die "Missing immutable source snapshot: $source_snapshot"
        return
    fi
    if ! command -v sha256sum >/dev/null 2>&1; then
        vls_die "sha256sum is required to verify the immutable source snapshot."
        return
    fi
    actual_digest=$(sha256sum "$source_snapshot/_SOURCE_SHA256SUMS" | awk '{print $1}')
    if [[ "$actual_digest" != "$expected_digest" ]]; then
        vls_die "Source snapshot manifest digest does not match the submission."
        return
    fi
    if [[ -n "$(find "$source_snapshot" ! -type d ! -type f -print -quit)" ]]; then
        vls_die "Immutable source snapshot contains a symlink or special file."
        return
    fi
    expected_file_count=$(awk 'END {print NR}' "$source_snapshot/_SOURCE_SHA256SUMS")
    actual_file_count=$(find "$source_snapshot" -type f | wc -l | tr -d ' ')
    if (( actual_file_count != expected_file_count + 1 )); then
        vls_die "Immutable source snapshot contains unmanifested or missing files."
        return
    fi
    (
        cd "$source_snapshot"
        sha256sum -c _SOURCE_SHA256SUMS >/dev/null
    )
}

vls_stage_source() {
    local source_snapshot=$1
    local expected_digest=$2
    local local_source=$3

    mkdir -p "$local_source"
    rsync -a --safe-links "$source_snapshot/" "$local_source/"
    vls_verify_source_snapshot "$local_source" "$expected_digest"
}

vls_check_environment() {
    local python=$1
    local driver=$2
    local source_root=$3
    local fingerprint=$4
    local source_digest=$5

    if [[ ! -x "$python" ]]; then
        vls_die "Missing Python environment: $python"
        return
    fi
    if [[ ! -f "$driver" ]]; then
        vls_die "Source snapshot is missing the survey driver: $driver"
        return
    fi
    if [[ -L "$fingerprint" ]] || [[ ! -s "$fingerprint" ]]; then
        vls_die "Missing environment fingerprint prerequisite: $fingerprint"
        return
    fi
    PYTHONPATH="$source_root${PYTHONPATH:+:$PYTHONPATH}" \
        "$python" "$driver" environment \
        --output "$fingerprint" \
        --source-digest "$source_digest" \
        --check
}

vls_run_signature() {
    local preset=$1
    local source_digest=$2
    local storage_budget_gb=$3
    local field_waves
    field_waves=$(vls_field_wave_count "$preset") || return
    printf 'vls-v3|preset=%s|branches=16|field_waves=%s|storage_gb=%s|resource_group=campus|source=%s\n' \
        "$preset" "$field_waves" "$storage_budget_gb" "$source_digest"
}

vls_require_plan_marker() {
    local marker=$1
    local run_id=$2
    local signature=$3

    if [[ -L "$marker" ]] || [[ ! -f "$marker" ]] ||
        ! grep -Fxq "status=ready" "$marker" ||
        ! grep -Fxq "run_id=$run_id" "$marker" ||
        ! grep -Fxq "run_signature=$signature" "$marker"; then
        vls_die "The planning prerequisite did not produce a matching _PLAN_READY marker."
    fi
}
