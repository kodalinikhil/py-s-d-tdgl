#!/bin/bash
set -euo pipefail
module load python/miniforge3_pytorch/2.10.0
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 TDGL_REQUIRE_CUDA=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 NUMEXPR_NUM_THREADS=32 NUMBA_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 VECLIB_MAXIMUM_THREADS=32
export MPLBACKEND=Agg MPLCONFIGDIR="$(mktemp -d)"
exec srun --ntasks=1 --cpus-per-task=32 --gpus-per-task=1 --gpu-bind=closest /projects/project/cluster_user/conda/bdg-gpu-20261013-r1/bin/python -B "$1/scheduler.py" worker "$2" "$3"
