#!/bin/bash
# Create or verify the dependency environment for the vortex-lattice survey.
# Submit through submit_vortex_lattice.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=2:00:00,h_data=4G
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
REBUILD_ENV="${TDGL_REBUILD_ENV:-0}"
JOB_TOKEN="${JOB_ID:?JOB_ID is required}"
FINGERPRINT="$(dirname "$SOURCE_SNAPSHOT")/environment.json"
FINGERPRINT_TMP="$FINGERPRINT.$JOB_TOKEN.tmp"
WORK_ROOT="${TMPDIR:?TMPDIR is not set}/py-s-d-tdgl/vortex_lattice/setup_$JOB_TOKEN"
LOCAL_SOURCE="$WORK_ROOT/source_snapshot"
DRIVER="$LOCAL_SOURCE/my_scripts/simulations/simulate_vortex_lattice_survey.py"
INSTALL_REQUIRED=0
RUNTIME_PACKAGES=(
    cloudpickle
    h5py
    ipython
    joblib
    matplotlib
    meshpy
    numba
    numpy
    pint
    scipy
    shapely
    tqdm
)

vls_require_boolean TDGL_REBUILD_ENV "$REBUILD_ENV"
vls_require_campus_resource_group "$RESOURCE_GROUP"
vls_verify_source_snapshot "$SOURCE_SNAPSHOT" "$SOURCE_DIGEST"
if ! command -v flock >/dev/null 2>&1; then
    vls_die "flock is required to serialize dependency-environment updates."
fi

ENV_PARENT=$(dirname "$ENV_PREFIX")
ENV_NAME=$(basename "$ENV_PREFIX")
mkdir -p "$ENV_PARENT"
exec 9>"$ENV_PARENT/.$ENV_NAME.vortex-lattice.uge.lock"
if ! flock -n 9; then
    echo "Another job is updating $ENV_PREFIX; retry this setup job later." >&2
    exit 73
fi

if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    mamba create -y -p "$ENV_PREFIX" python=3.12 pip
    INSTALL_REQUIRED=1
fi
if ! "$ENV_PREFIX/bin/python" -c \
    'import cloudpickle, h5py, IPython, joblib, matplotlib, meshpy, numba, numpy, pint, scipy, shapely, tqdm' \
    >/dev/null 2>&1; then
    INSTALL_REQUIRED=1
fi
if [[ "$REBUILD_ENV" == "1" ]] || [[ "$INSTALL_REQUIRED" == "1" ]]; then
    # Prefer conda-forge binaries on Hoffman2 rather than compiling the
    # scientific stack against the production nodes' system toolchain.
    mamba install -y -p "$ENV_PREFIX" "${RUNTIME_PACKAGES[@]}"
else
    echo "Reusing $ENV_PREFIX (set TDGL_REBUILD_ENV=1 to reinstall dependencies)."
fi

vls_pin_threads "$WORK_ROOT"
vls_stage_source "$SOURCE_SNAPSHOT" "$SOURCE_DIGEST" "$LOCAL_SOURCE"
if [[ ! -f "$DRIVER" ]]; then
    vls_die "Source snapshot is missing the survey driver: $DRIVER"
fi
export PYTHONPATH="$LOCAL_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

"$ENV_PREFIX/bin/python" -c \
    'import cloudpickle, h5py, IPython, joblib, matplotlib, meshpy, numba, numpy, pint, scipy, shapely, tdgl, tqdm'

trap 'rm -f "$FINGERPRINT_TMP"' EXIT
if [[ -L "$FINGERPRINT" ]] || [[ -L "$FINGERPRINT_TMP" ]]; then
    vls_die "Refusing a symlinked environment fingerprint path."
fi
rm -f "$FINGERPRINT_TMP"
if [[ -s "$FINGERPRINT" ]]; then
    "$ENV_PREFIX/bin/python" "$DRIVER" environment \
        --output "$FINGERPRINT" \
        --source-digest "$SOURCE_DIGEST" \
        --check
else
    "$ENV_PREFIX/bin/python" "$DRIVER" environment \
        --output "$FINGERPRINT_TMP" \
        --source-digest "$SOURCE_DIGEST"
    if [[ ! -s "$FINGERPRINT_TMP" ]]; then
        vls_die "The driver did not create an environment fingerprint."
    fi
    mv "$FINGERPRINT_TMP" "$FINGERPRINT"
    "$ENV_PREFIX/bin/python" "$DRIVER" environment \
        --output "$FINGERPRINT" \
        --source-digest "$SOURCE_DIGEST" \
        --check
fi

echo "Environment ready: $ENV_PREFIX"
echo "Environment fingerprint: $FINGERPRINT"
