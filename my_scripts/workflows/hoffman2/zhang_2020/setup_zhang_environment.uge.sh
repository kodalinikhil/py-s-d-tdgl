#!/bin/bash
# Create or update the Python environment used by the Zhang 2020 workflow.
# Submit through submit_zhang.uge.sh from the repository root.
#$ -cwd
#$ -j y
#$ -l h_rt=2:00:00,h_data=4G
#$ -pe shared 1

set -euo pipefail

. /u/local/Modules/default/init/modules.sh
module load mamba

REPO_DIR="${TDGL_REPO_DIR:-${SGE_O_WORKDIR:-$(pwd)}}"
ENV_PREFIX="${TDGL_ENV_PREFIX:-$HOME/.conda/envs/py-s-d-tdgl}"
REBUILD_ENV="${TDGL_REBUILD_ENV:-0}"
SOURCE_SNAPSHOT="${TDGL_SOURCE_SNAPSHOT:?TDGL_SOURCE_SNAPSHOT is required}"
SOURCE_DIGEST="${TDGL_SOURCE_DIGEST:?TDGL_SOURCE_DIGEST is required}"
FINGERPRINT_HELPER="$SOURCE_SNAPSHOT/my_scripts/workflows/hoffman2/zhang_2020/environment_fingerprint.py"
ENV_FINGERPRINT="$(dirname "$SOURCE_SNAPSHOT")/environment_fingerprint.json"
ENV_FINGERPRINT_TMP="$ENV_FINGERPRINT.${JOB_ID:?JOB_ID is not set}.tmp"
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

if [[ "$REBUILD_ENV" != "0" && "$REBUILD_ENV" != "1" ]]; then
    echo "TDGL_REBUILD_ENV must be 0 or 1, not: $REBUILD_ENV" >&2
    exit 2
fi
if [[ ! -d "$REPO_DIR" ]]; then
    echo "Missing repository directory: $REPO_DIR" >&2
    exit 2
fi
if [[ ! -s "$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS" ]]; then
    echo "Missing source snapshot: $SOURCE_SNAPSHOT" >&2
    exit 2
fi
if [[ ! -f "$FINGERPRINT_HELPER" ]]; then
    echo "Missing environment fingerprint helper: $FINGERPRINT_HELPER" >&2
    exit 2
fi
ACTUAL_SOURCE_DIGEST=$(sha256sum "$SOURCE_SNAPSHOT/_SOURCE_SHA256SUMS" | awk '{print $1}')
if [[ "$ACTUAL_SOURCE_DIGEST" != "$SOURCE_DIGEST" ]]; then
    echo "Source snapshot manifest digest does not match the submission." >&2
    exit 2
fi
(
    cd "$SOURCE_SNAPSHOT"
    sha256sum -c _SOURCE_SHA256SUMS >/dev/null
)
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    mamba create -y -p "$ENV_PREFIX" python=3.12 pip
    INSTALL_REQUIRED=1
fi

if ! "$ENV_PREFIX/bin/python" -c \
    'import h5py, matplotlib, meshpy, numba, numpy, scipy, shapely' \
    >/dev/null 2>&1; then
    INSTALL_REQUIRED=1
fi

if [[ "$REBUILD_ENV" == "1" ]] || [[ "$INSTALL_REQUIRED" == "1" ]]; then
    # Use conda-forge binaries for Hoffman2's compiled scientific stack.
    mamba install -y -p "$ENV_PREFIX" "${RUNTIME_PACKAGES[@]}"
else
    echo "Reusing $ENV_PREFIX (set TDGL_REBUILD_ENV=1 to reinstall packages)."
fi

# The environment supplies dependencies only. Import tdgl from the immutable
# per-run snapshot rather than racing a shared editable-install pointer.
PYTHONPATH="$SOURCE_SNAPSHOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$ENV_PREFIX/bin/python" -c \
    'import h5py, matplotlib, meshpy, numba, numpy, scipy, shapely, tdgl'

trap 'rm -f "$ENV_FINGERPRINT_TMP"' EXIT
"$ENV_PREFIX/bin/python" "$FINGERPRINT_HELPER" \
    --source-digest "$SOURCE_DIGEST" \
    --output "$ENV_FINGERPRINT_TMP"
if [[ -f "$ENV_FINGERPRINT" ]]; then
    if ! cmp -s "$ENV_FINGERPRINT_TMP" "$ENV_FINGERPRINT"; then
        echo "Dependency environment changed since this run was initialized." >&2
        echo "Use a new run ID/result directory rather than mixing task runtimes." >&2
        exit 2
    fi
    rm -f "$ENV_FINGERPRINT_TMP"
else
    mv "$ENV_FINGERPRINT_TMP" "$ENV_FINGERPRINT"
fi

echo "Environment ready: $ENV_PREFIX"
echo "Environment fingerprint: $ENV_FINGERPRINT"
