#!/bin/bash
set -euo pipefail
root=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -P -- "$root/../../.." && pwd -P)
exec "${DELTA_STAGE_PYTHON:-$repo/.venv/bin/python}" -B "$root/mac.py" "$@"
