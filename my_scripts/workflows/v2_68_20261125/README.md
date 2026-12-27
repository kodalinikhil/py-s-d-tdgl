# v2 worker release (68×68): source, instance builder, adapters

This folder builds the v2 worker release of production plan v2 (adopted 25 November 2026). One source runs everywhere. Each submission is a separate immutable instance with its own pin, inputs and protocol. Built instances go to `output/v2_68_20261125`, which is not part of the repository.

Before building or submitting anything, replace the cluster placeholders with your own values: `cluster_user`, `pi_group`, `project` and `project-dtai-gh` (in `prepare.py`, `hoffman/launch.py`, `delta/`, `packaging/hoffman_packaging.py` and the controls in `../hoffman2/continuations_20261108`). `packaging/hoffman_packaging.py` is checked by hash, so update `HELPER_SHA` in `prepare.py` after editing it.

Building from seeds also needs the wave-0 parent records under `output/production_plan_v2_20261119`, which are not included here.

## Source (shipped in every instance)

- `tdgl/bdg`: the pairing-extension engine. Every entry point checks identity `fcf934…`.
- `tdgl/vortexlattice`: symmetry operations, reduced twist quadrature and Krylov stability spectra.
- `v2_68/`, the worker package:
  - `common.py`: frozen settings. These are k_BT = 0.01; gap criteria 1e−10 + 1e−8·max|Δ|, density 1e−8 and energy 1e−10 per site; ladder 4 → 8 → 12, with the pilot to grid 8; the observation probe; and the probe window |E| ≤ 0.45.
  - `rows.py`: the 15 v2 rows (A1–A6 with both chiralities of A5 and A6, B1, B2, S1, S2). It builds problems and seeds from the wave-0-qualified parents, re-verifies inputs, and binds returned checkpoints.
  - `gap.py`: restartable gap solves.
    - Every evaluation inside `tdgl.bdg.solve` goes through the T(1,1) × I reduced quadrature, which refuses any gap or problem that breaks the symmetry.
    - Checkpoints are atomic and written every iteration, under a wall-budget clock.
    - Plain linear mixing confirms the final grid.
  - `stability.py`: sector spectra (G3), with verdicts under the sector-split rule D3 (margin 10 × the Ritz tolerance).
  - `observe.py`: observation lanes.
    - Maps on all sites (G and LDOS, 251 biases).
    - Probe-site weights |u|² and |v|² in float32 for |E| ≤ 0.45 at the symmetry-closed probe set (Q8).
    - A window check: the probe-site conductance rebuilt from the float32 weights must match the full map to ≤ 1e−6.
    - Partial maps per lane, which the Mac sums after checking that every orbit was counted exactly once.

## Adapters

- `hoffman/launch.py`: the square-models launcher of 17 November (job 1957612 ran through every stage). It handles upload, stage, held submission, separate release, compact return and fetch, with the shared 256-core guard and the two-host lease. The changes are:
  - the v2 engine identity;
  - an instance specification written in at build time;
  - a return bound per instance;
  - a runtime gate that imports the shipped engine and package before any numerical work.
- `packaging/`: the bundle and archive helpers, the login-stage template and the slim `tdgl/__init__.py` that every instance ships.
- `delta/`: stability and gap instances on one GH200 at a time, adapted from the 16 November release. Stages are check, preview, upload, submit, resume (stability only), fetch and collect. Gap instances (`kind: gap`, added 19 December for S3) run `v2_68.gap.solve_row` with the dense GPU backend; their audit is `my_scripts/reports/v2_gates.py --delta`.
  - Every task runs the 71-case CUDA parity suite before it reads an input.
  - An array runs one task at a time (`%1`) and is refused while any other owned GPU job is queued or running.
- `prepare.py`: builds instances (refuses an existing folder).
  - `source` prints the source pin.
  - `gap-wave1` and `obs-timing` build the two instances defined so far.
  - `hoffman --spec` builds continuation and observation instances from bound checkpoints.
  - `stability --spec` builds Delta instances from audited endpoints.
  - `delta-gap --spec` builds a Delta gap instance (rows, ladder, job name, purpose).
- [`my_scripts/reports/v2_gates.py`](../../reports/v2_gates.py): the Mac audit of a fetched gap return (G1b, G2, G4, G5). Its per-row record is the `audit` that binding requires.

## Hand-off chain

1. Gap instance (Hoffman CPU).
2. Fetch, then `v2_gates.py` on the Mac.
3. Bind the audited checkpoint, then build a Delta stability instance (G3) or a Hoffman observation instance.
4. A row that stops at its wall budget continues exactly from its last checkpoint in a new gap instance.

Only an audited stationary checkpoint can enter stability or observation: `load_endpoint` and `observe.endpoint` both refuse anything else.

## Tests

- `tdgl/test/test_v2_68_workers.py`, on 12×12 fixture cells:
  - the gap ladder with interruption, exact resume and plain confirmation, against an unreduced solve;
  - sector spectra against the full grid, with resume;
  - observation lane sums against a direct full-grid average;
  - the probe window;
  - refusals.
- `tdgl/test/test_v2_68_stages.py`:
  - the Hoffman entry points;
  - a fixture Delta instance through its own `check` and `preview`;
  - the fail-closed submission ledger;
  - the snapshot and inventory round trip;
  - the gate audit.
