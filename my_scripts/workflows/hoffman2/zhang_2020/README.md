# Zhang *et al.* PRB 101, 064501 on Hoffman2

This directory contains the Hoffman2/UGE launcher for
`my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py`. It prepares
and submits the calculation; it does not run a production calculation while
the repository is being developed or tested.

The launcher submits four dependent stages:

1. create or verify a shared mamba environment;
2. create a deterministic production plan with exactly `N` shards;
3. run shards as `N` independent one-core UGE array tasks; and
4. aggregate only after the complete array has left the queue.

The default is `N=256` with `-tc 256`. This can occupy at most 256 cores, but
each solver process requests one core (`-pe shared 1`) and all numerical
thread pools are pinned to one thread. This is an array of serial solvers, not
one 256-thread solver. Lower `TDGL_MAX_CONCURRENT` if the account allocation
or cluster load calls for a smaller instantaneous request.

## Submit

Run this from the repository root on a Hoffman2 login node:

```bash
TDGL_RESULT_ROOT=/path/to/adequately-sized/project/storage/zhang_2020_run \
  bash my_scripts/workflows/hoffman2/zhang_2020/submit_zhang.uge.sh
```

The setup stage is an asynchronous prerequisite, so this one command also
works when the Python environment does not exist yet. The production preset
is the default and requires an explicit `TDGL_RESULT_ROOT`. Do not point a
paper run at the repository when the checkout is under Hoffman's comparatively
small home quota. Prefer adequately sized persistent project storage. To make
a smaller scheduler smoke run, use a different driver preset and fewer shards:

```bash
TDGL_PRESET=smoke TDGL_ARRAY_TASKS=8 TDGL_MAX_CONCURRENT=8 \
  bash my_scripts/workflows/hoffman2/zhang_2020/submit_zhang.uge.sh
```

For non-paper presets, the fallback result path is
`$SCRATCH/py-s-d-tdgl/results/<run-id>`. Hoffman `$SCRATCH` is shared/global
temporary storage (about a 2 TB user quota), not node-local storage, and files
are subject to the site's roughly 14-day purge policy. An explicitly selected
scratch result directory has the same limitation: monitor quota and age, and
export irreplaceable results promptly. Long paper campaigns should use project
storage because queue plus run time can approach the purge window.

`TDGL_ARRAY_TASKS` and `TDGL_MAX_CONCURRENT` must both be in `1..256`, and the
concurrency cap cannot exceed the number of array tasks.

## Storage budget

The paper plan contains 472 numerical points. A solver checkpoint initially
contains the seed and final frames (about 17.2 MiB per point), but the driver
atomically rewrites every completed static checkpoint to retain only its final
frame. Continuation, aggregation, and later field plotting remain supported;
the discarded initial/history frames are not needed for these equilibrium
results. The expected clean checkpoint tree is about 4.26 GB (3.97 GiB).

The manifest uses a deliberately conservative peak estimate: compacted final
checkpoints, one two-frame interrupted checkpoint for every numerical array
task, space for rsync to stage every replacement beside the preceding shared
partial, and a 1 GB allowance for JSON, logs, and the immutable source
snapshot. For the default paper plan this is 14.57 GB, below the default 15 GB
decimal cap.
Outbound sync uses one workflow-owned partial directory per locked task. It is
excluded from inbound copies and reset before each attempt, so repeated hard
interruptions cannot accumulate unbounded hidden rsync checkpoint copies.
Planning fails before any solver starts if the estimate exceeds
`TDGL_STORAGE_BUDGET_GB`, and aggregation measures the complete shared result
tree before publishing `_SUCCESS`. An interrupted checkpoint is synchronized
for failure diagnosis, then discarded before its deterministic replacement is
started; unusable partial files therefore do not accumulate across resumes.

The submission helper prints every UGE job ID, the run ID, result directory,
log directory, and immutable source digest. Scheduler logs and a checksummed
snapshot of `tdgl/` plus the reproduction scripts are kept in
`<result-directory>/logs/`; scientific outputs and the plan remain under the
result directory. Every queued stage copies and verifies that snapshot in its
job-specific node-local `$TMPDIR`, then sets `PYTHONPATH` to it. Editing the
live checkout or reusing the dependency environment from another checkout
therefore cannot mix source revisions within an array. Setup also atomically
records Python and scientific-package versions (plus available conda build
records); plan, task, and aggregate jobs recompute and require the same
environment fingerprint before doing work.

For strongest isolation, give each production campaign its own
`TDGL_ENV_PREFIX`. Fingerprinting detects dependency drift at every job start,
but a separate prefix also prevents an unrelated administrator or workflow
from mutating packages while a long-running solver already has the environment
open.

`_SUCCESS` is written atomically only after the driver has verified and
aggregated all planned shards. `_PLAN_READY` is written only after successful
driver-level plan validation, and downstream jobs require its preset, shard
count, and source digest. A UGE dependency waits for completion, not success,
so the aggregate job may start after a failed array task; in that case the
driver's completeness check fails and `_SUCCESS` is deliberately absent.

## Resume

Every array task runs in job-specific node-local `$TMPDIR` and synchronizes
only its own task directory back to shared result storage. Advisory `flock`
locks prevent concurrent submissions from writing the same shard. Signal
handling forwards `SIGTERM` to the driver, which preserves all completed
aspect-ratio points, and the wrapper performs a final partial sync. After
the held array leaves the queue, aggregation reads the completed shared task
tree in place; it does not copy hundreds of paper-resolution checkpoints onto
one node. Resume with the exact run ID, result path, preset, shard count, and
storage budget printed by the original submission:

```bash
TDGL_RUN_ID=zhang_2020_YYYYMMDD_HHMMSS \
TDGL_RESULT_ROOT=/absolute/path/to/results/hoffman2/zhang_2020_YYYYMMDD_HHMMSS \
TDGL_PRESET=paper TDGL_ARRAY_TASKS=256 TDGL_STORAGE_BUDGET_GB=15 \
TDGL_RESUME=1 \
  bash my_scripts/workflows/hoffman2/zhang_2020/submit_zhang.uge.sh
```

The complete fixed-range array is resubmitted. Completed task shards and
completed continuation points are idempotent and return quickly. An
interrupted in-progress aspect-ratio checkpoint is discarded, then restarted
from the preceding completed continuation point (or its deterministic initial
seed); it is not resumed from the interrupted solver frame. Planning always
re-runs the driver's idempotent plan validation before republishing
`_PLAN_READY`; a conflicting or corrupt manifest, preset, shard count, or
source snapshot must fail rather than mix results.
`TDGL_MAX_CONCURRENT` may be changed on a resume because it does not alter the
scientific plan. A resume reuses and verifies the original source snapshot; it
does not silently adopt current checkout changes. `TDGL_REBUILD_ENV=1` is
rejected on resume; choose a new run ID and result directory for a rebuilt
dependency stack. Keep the original `TDGL_STORAGE_BUDGET_GB` value on resume.

## Configuration

The submission helper accepts these environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `TDGL_PRESET` | `paper` | Driver preset (`smoke`, `quick`, or `paper`) |
| `TDGL_ARRAY_TASKS` | `256` | Exact number of deterministic task shards |
| `TDGL_MAX_CONCURRENT` | `256` | UGE `-tc` cap for simultaneously running shards |
| `TDGL_STORAGE_BUDGET_GB` | `15` | Decimal-GB cap checked during planning and aggregation |
| `TDGL_RUN_ID` | timestamped | Safe identifier used in scratch and result paths |
| `TDGL_RESULT_ROOT` | required for `paper`; otherwise `$SCRATCH/.../<run-id>` | Shared result directory |
| `TDGL_ENV_PREFIX` | `$HOME/.conda/envs/py-s-d-tdgl` | Shared mamba environment |
| `TDGL_REBUILD_ENV` | `0` | Reinstall packages for a new run; forbidden on resume |
| `TDGL_RESUME` | `0` | Set to `1` to resume an existing result directory |
| `TDGL_TASK_H_RT` | `23:30:00` | Wall-time request for each array task |
| `TDGL_TASK_H_DATA` | `16G` | Memory request for each array task |
| `TDGL_AGGREGATE_H_RT` | `4:00:00` | Wall-time request for aggregation |
| `TDGL_AGGREGATE_H_DATA` | `16G` | Memory request for aggregation |

`TDGL_REPO_DIR`, `TDGL_RESULT_ROOT`, and `TDGL_ENV_PREFIX` are passed through
UGE with `-v`; commas and newlines are therefore rejected in those values.
The repository and result directory must be visible from all execution nodes.

## Driver contract

The workflow intentionally keeps scheduling separate from the scientific
driver. It relies on this 1-based command-line interface:

```bash
python my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py \
  plan --preset PRESET --output-directory OUTPUT --max-tasks N \
  --storage-budget-gb 15

python my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py \
  run-task --output-directory OUTPUT --task-id TASK_ID

python my_scripts/reproductions/reproduce_zhang_et_al_prb101_064501.py \
  aggregate --output-directory OUTPUT
```

With `--max-tasks N`, `plan` must create exactly `N` task records, even when
some shards are empty. Whole continuation branches may be assigned to shards,
but a branch must not be split across independently scheduled tasks. Planning
metadata needed by `run-task` must live at the output root; mutable task state
must live exclusively in one matching `tasks/task-NNNN-*` directory. A
successful task writes `tasks/task-NNNN-*/_SUCCESS.json` atomically. Empty
shards also succeed and write that marker. `run-task` must be idempotent and
checkpoint-aware. `aggregate` must return nonzero if any expected shard is
missing or failed.

The array wrapper excludes `_SUCCESS.json` from every bulk and emergency
sync. It checksum-syncs task data first, copies the local marker to a temporary
shared filename, and renames that file last. Thus a killed `rsync` cannot make
an incomplete shared task appear complete.

These constraints let each array task copy only the immutable plan plus its
own state to node-local scratch, avoiding concurrent writes and large
all-to-all copies during the solve.
