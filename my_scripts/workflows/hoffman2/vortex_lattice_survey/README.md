# Vortex-lattice survey on Hoffman2

This directory submits the finite-film survey implemented by
`my_scripts/simulations/simulate_vortex_lattice_survey.py` to Hoffman2's
Unified Grid Engine (UGE). It prepares jobs but does not run a production
calculation during development or testing. The checked defaults target account
`nkodali2`, repository `/u/home/n/nkodali2/py-s-d-tdgl`, home
`/u/home/n/nkodali2`, and scratch `/u/scratch/n/nkodali2`.

The workflow has four dependent stages:

1. create or verify a shared mamba dependency environment;
2. create a deterministic manifest with exactly 16 continuation branches;
3. run one 16-task, one-core UGE array (`-t 1-16`) for each field, with every
   wave held on completion of the preceding wave; and
4. validate and aggregate all completed branches.

The 16 tasks are the Cartesian product of four film geometries (square,
regular octagon, regular hexagon, and circle) and four order-parameter models
(s, s+d, d+d-prime, and s+s). Each task owns one geometry/model branch and
advances through that branch's field values. The `survey` preset contains 16
fields from 0 through 2.5 in the reference-field normalization, for
16 x 16 = 256 equilibrium states. It is submitted as 16 sequential field
waves, hence 256 one-state compute allocations and 259 scheduler entries after
including setup, plan, and aggregate. `quick` uses 5 waves (80 states) and
`smoke` uses 1 wave (16 states).

Each solver process requests one core (`-pe shared 1`), and numerical thread
pools are pinned to one thread. `TDGL_MAX_CONCURRENT=16` therefore means at
most 16 independent serial solvers, not one 16-thread solve. Every array has
only 16 tasks, far below this account's 200,000-task array ceiling, and the
16-task concurrency cap is far below its 500 simultaneous-job ceiling. The
full dependency chain nevertheless occupies 259 queued scheduler entries. It
must not overlap another full 259-entry campaign on this account: together
they would require 518 entries and exceed the 500-entry limit. The launcher
prints the required free-entry count but deliberately does not guess account
headroom by parsing `qstat`; check the current queue before submitting.

## Scientific design and interpretation

The production field grid is exactly
`0, 0.1, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.04, 1.125, 1.26,
1.5, 1.75, 2.0, 2.5`. The added quarter-step midpoints improve sampling of
mesoscopic vortex entry and rearrangement while retaining the literature
anchors.
The stored axis name is `B_applied / Bc2_reference`. The reference value is
computed from the common layer coherence length; it is not asserted to be the
physical, model-specific upper critical field of every multicomponent model.

All models use a prescribed applied vector potential with
`include_screening=False`. This is the common solver mode supported by all
four equations (in particular, finite-film d+d-prime does not support magnetic
screening), but it omits self-field and demagnetization effects. Every branch
is an ascending-field continuation: a converged state seeds the next field.
The results are stationary local minima reached by that protocol, not a proof
of the global thermodynamic ground state, and they are not a down-sweep
hysteresis calculation. The four shapes fit inside the same 8 xi by 8 xi box;
the radius-4 circle and circumradius-4 regular polygons consequently have
different areas from the 8 xi square.

The production mesh uses an equilateral-lattice target side length of `0.1 xi`
and boundary samples no farther than `0.09 xi` apart. The signed manifest records
the target, median, 95th-percentile, minimum, and maximum edge length for every
geometry. The median generated edge is required to agree with `0.1 xi` within
0.2%; a small number of boundary-conforming Delaunay edges may be longer (up to
about `0.14 xi` in the current square mesh).
Because explicit diffusive stability scales approximately with the square of
the mesh spacing, the production equilibrium window and save/progress cadence
are increased fourfold to 4,000 and 40,000 accepted steps, respectively. This
keeps convergence and output sampling closer to their original physical-time
meaning at the finer resolution.

The parameter records are embedded in the signed manifest. Their provenance
and non-microscopic choices are:

- **s:** `SingleBandModel(gamma=10)` with `u=5.79`, following the published
  pyTDGL numerical convention in
  [Bishop-Van Horn, *Computer Physics Communications* 291, 108799
  (2023)](https://doi.org/10.1016/j.cpc.2023.108799). These coefficients set
  TDGL relaxation; they are not a material fit.
- **s+d:** `eta_s=2`, `eta_v=1`, `nu=-2`, `tau1=8/3`, `tau3=16/3`,
  `tau4=2`, and `beta_em=1`. This is the published microscopically motivated
  8 xi_d square-film set from
  [Goncalves *et al.*, *Journal of Mathematical Physics* 55, 041501
  (2014)](https://doi.org/10.1063/1.4870874), whose microscopic antecedent is
  [Ren, Xu, and Ting, *Physical Review Letters* 74, 3680
  (1995)](https://doi.org/10.1103/PhysRevLett.74.3680). The dissipative clock
  and framework electromagnetic normalization remain numerical choices.
- **d+d-prime:** `alpha=0.5`, unit relaxation and electromagnetic coupling,
  and zero orbital-Zeeman coupling. The functional follows the weak-coupling
  derivation of
  [Lei, Aruna, and Wang, *Physical Review B* 62, 8687
  (2000)](https://doi.org/10.1103/PhysRevB.62.8687). `alpha=0.5` is a
  representative point in the mixed `1/3 < alpha < 1` regime, not a material
  fit; the unknown orbital-Zeeman coefficient is deliberately set to zero.
- **s+s:** `a1=-2`, `a2=0.5`, `b1=2`, `b2=0.2`, `k2/k1=1`, and Josephson
  coupling `0.35`, with other cross-couplings zero. This is the condensate
  energy mapping of the phase-locked two-band example in
  [Babaev, Carlstrom, and Speight, *Physical Review Letters* 105, 067003
  (2010)](https://doi.org/10.1103/PhysRevLett.105.067003). Relaxation rates and
  the TDGL electromagnetic normalization are numerical choices.

The common layer uses `xi=1`, `lambda=2`, and thickness `0.1`. Thus kappa=2 is
the Goncalves benchmark and a controlled comparison convention for the other
three models, not a claim that their cited materials share one kappa.

## Submit

Run the following on a Hoffman2 login node. The account-specific defaults need
no path overrides:

```bash
cd /u/home/n/nkodali2/py-s-d-tdgl
bash my_scripts/workflows/hoffman2/vortex_lattice_survey/submit_vortex_lattice.uge.sh
```

The default output is
`/u/scratch/n/nkodali2/py-s-d-tdgl/results/vortex_lattice_survey/<run-id>`.
Set an explicit absolute `TDGL_RESULT_ROOT` only when a different shared
scratch or persistent project directory is intended. Never point this workflow
at the `zhang_2020` result tree.

The default preset is `survey`. A small end-to-end scheduler check can use:

```bash
TDGL_PRESET=smoke \
TDGL_RUN_ID=vls_smoke \
TDGL_RESULT_ROOT=/u/scratch/n/nkodali2/py-s-d-tdgl/results/vortex_lattice_survey/vls_smoke \
TDGL_MAX_CONCURRENT=4 \
  bash my_scripts/workflows/hoffman2/vortex_lattice_survey/submit_vortex_lattice.uge.sh
```

Hoffman `$SCRATCH` is shared temporary storage, is subject to purge, and should
not be the only copy of a completed production campaign. In contrast,
`$TMPDIR` is job-local storage. Workers solve and checkpoint under `$TMPDIR`
and synchronize only their own continuation branch into the shared result
tree. Plan metadata, locks, logs, and final results must remain shared so later
field waves and aggregation can see them.

Useful submission variables are:

| Variable | Default | Purpose |
| --- | --- | --- |
| `TDGL_PRESET` | `survey` | `smoke`, `quick`, or `survey` |
| `TDGL_RUN_ID` | timestamped | Stable safe name for the campaign |
| `TDGL_MAX_CONCURRENT` | `16` | Array concurrency cap in `1..16` |
| `TDGL_REPO_DIR` | `/u/home/n/nkodali2/py-s-d-tdgl` | Live checkout used only to build the immutable snapshot |
| `TDGL_RESULT_ROOT` | `/u/scratch/n/nkodali2/py-s-d-tdgl/results/vortex_lattice_survey/<run-id>` | Shared campaign tree |
| `TDGL_ENV_PREFIX` | `/u/home/n/nkodali2/.conda/envs/py-s-d-tdgl` | Shared dependency environment |
| `TDGL_RESOURCE_GROUP` | `campus` | Provenance guard; it is not passed as `-P` |
| `TDGL_STORAGE_BUDGET_GB` | `15` | Integer decimal-GB campaign cap in `1..15` |
| `TDGL_TASK_H_RT` | `23:30:00` | Per-state UGE wall time |
| `TDGL_TASK_H_DATA` | `8G` | Per-state memory request |
| `TDGL_TASK_SOFT_WALL_SECONDS` | `79200` | Interrupt after 22 hours, leaving sync time |
| `TDGL_RESUME` | `0` | Set to `1` when resubmitting the same campaign |
| `TDGL_REBUILD_ENV` | `0` | Reinstall dependencies for a fresh campaign |

Setup, plan, and aggregate resource requests can likewise be overridden with
`TDGL_SETUP_H_RT`, `TDGL_SETUP_H_DATA`, `TDGL_PLAN_H_RT`,
`TDGL_PLAN_H_DATA`, `TDGL_AGGREGATE_H_RT`, and
`TDGL_AGGREGATE_H_DATA`. The launcher rejects requests above Hoffman2's
24-hour campus-account limit and requires the task soft wall to leave at least
10 minutes for orderly interrupt handling followed by at least 15 minutes for
synchronization.

This is a campus-resource-group workflow. It intentionally makes no `-P`
request and never requests the `highp` complex. Every submission starts with
`qsub -clear` and then supplies its complete `-cwd`, output, dependency,
one-core parallel-environment, runtime, and memory request. This prevents a
user or working-directory default request file from silently adding `highp`.
The setup/plan/task/aggregate memory defaults are 4G/4G/8G/8G; `h_data` is a
RAM reservation and is separate from the 15 GB result-storage budget.

The launcher measures the result tree after snapshot creation and planning,
and each worker serializes its shared-filesystem sync through a campaign lock.
Before a sync it conservatively reserves room for the complete incoming task
tree alongside the current shared tree, covering rsync replacement staging;
it checks the measured tree again before publishing the branch marker.
Aggregation checks before and after writing products and removes root success
if the cap is exceeded. Scheduler logs are external writers, so also monitor
the account with `myquota`; the guard is not a replacement for filesystem
quota monitoring. Based on compact HDF5 and preview sizes measured during local
validation at `0.1 xi` spacing, the 256 final state artifacts are estimated at
about 1 GB and should remain below 2 GB; this is an estimate, excludes transient
checkpoints and scheduler-log growth, and leaves substantial margin below the
15 GB campaign cap.

Submission provenance is written incrementally under `<result>/logs` before
the first `qsub`. Every accepted setup, plan, wave, and aggregate job ID is
appended immediately. If a later submission fails, the EXIT trap marks that
record `partial_or_failed`, so inspect the recorded IDs with `qstat` and cancel
the accepted prefix with `qdel` before retrying if those jobs should not run.

## Reproducibility and output

The first submission stores a checksummed snapshot of `tdgl/`, `my_scripts/`,
and the package metadata under `<result>/logs/source_snapshot`. Every queued
stage verifies and runs that snapshot from its node-local `$TMPDIR`; editing
the live checkout after submission cannot mix revisions within the campaign.
The launcher rejects source symlinks and later rejects extra, missing, or
special files, so every runnable snapshot file is covered by the checksum
manifest.
The environment contains third-party dependencies only. A driver-generated
dependency fingerprint is checked at the start of plan, task, and aggregate
jobs.

The main output contract is:

```text
<result>/
  vortex_lattice_manifest.json
  tasks/
    task-001-.../
      _SUCCESS.json
    ...
    task-016-.../
      _SUCCESS.json
  aggregate/
    ...
  _SUCCESS.json
  logs/
    source_snapshot/
    environment.json
```

The driver owns the scientific manifest, branch markers, aggregate products,
and root `_SUCCESS.json`. Non-final field waves are forbidden from creating or
publishing a branch marker. The final wave publishes each branch marker only
after a checksum sync of that branch's node-local output. The aggregate driver
publishes root success only after validating all 16 branch markers and every
planned state. UGE dependencies wait for jobs to leave the queue rather than
for successful exit. A failed state therefore releases the next wave, whose
driver prerequisite check fails because the preceding field is uncommitted;
the failure propagates through the waves and aggregation leaves root
`_SUCCESS.json` absent.

Each point directory contains a compact final `solution.h5`, identity and
diagnostic records, and `preview.png`. A preview shows every component density
and, for two-component models, their relative phase; open white circles mark
positive gauge-covariant winding and red crosses mark negative winding. After
success, open `aggregate/gallery/index.html` to browse all states. The
aggregate directory also contains `states.json`, a flat `states.csv`, and
`vortex_counts.png`. The `smoke` preset validates this artifact pipeline but
is intentionally too short and coarse for physical interpretation.

## Resume and interruption behavior

Each state allocation runs in a job-specific `$TMPDIR`. Its continuation-branch
directory is synchronized to shared storage on normal exit, solver failure, or
a scheduler notification. A per-branch `flock` prevents overlapping
resubmissions from writing the same branch, while a separate campaign lock
serializes quota-checked syncs. The wrapper sends `SIGINT` at its soft wall so
the finite-film solver can close before synchronization. Resume granularity is
one fully committed field. On resubmission, all field waves are queued again;
completed equilibria validate and return quickly, while the first uncommitted
field reruns using the latest committed predecessor as its seed. This
finite-film backend does not resume inside an accepted TDGL step. If one field
cannot finish before the soft wall, repeated submission will not advance it;
increase the permitted task time within the 24-hour limit or use a cheaper
numerical preset.

Resume with the original run ID, result path, and preset:

```bash
TDGL_RUN_ID=<original-run-id> \
TDGL_RESULT_ROOT=/u/scratch/n/nkodali2/py-s-d-tdgl/results/vortex_lattice_survey/<original-run-id> \
TDGL_PRESET=survey \
TDGL_STORAGE_BUDGET_GB=15 \
TDGL_RESUME=1 \
  bash my_scripts/workflows/hoffman2/vortex_lattice_survey/submit_vortex_lattice.uge.sh
```

The original source snapshot and environment fingerprint are reused. Every
task and checkpoint is revalidated, even when root `_SUCCESS.json` already
exists. As soon as the plan stage acquires its run lock, it atomically removes
that old root marker before validation or task output can change; only
successful re-aggregation publishes it again. Completed tasks return without
rerunning their equilibria.
Incomplete branches restart at their first uncommitted field. Keep the original
storage-budget value on resume; it is part of the signed run identity. Array
concurrency may change because it does not change the scientific plan. Do not
combine `TDGL_REBUILD_ENV=1` with a resume. For strongest isolation between
campaigns, give each production run its own `TDGL_ENV_PREFIX`.
