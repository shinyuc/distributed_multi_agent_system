# Circular toy example: OSQP accuracy audit (2026-11-09)

The step-39187 stop was a **solver stopping-tolerance event**, not local-QP
infeasibility or unexpected mismatch dynamics. Replaying the recorded QP with
the unchanged default settings reproduces its returned control exactly. Use
`eps_abs = eps_rel = 1e-8`, polishing off, explicitly in the toy runner for the
limited circular validation. The normalized alert remains **1e-6**.

## Exact reconstruction and cause

Source: `outputs/toy_examples/circle_validation_20261109/circle_100s/failures/`
`step0039187_agent0_solved.json`. This is the rejected agent-0 QP at
t=39.187 s; its control was **not applied**. The suffix `solved` records the
solver/LP classification, not satisfaction of the independent residual guard.

The record contains all raw and controller-scaled rows/bounds, positions,
canonical allocation variables, w, all dual blocks, and the runtime spectrum.
Reconstruction through the active builder gives exact floating-point equality
for every row, bound, label, lambda2 and v2. The unchanged objective supplies
P=I2, q=0 and OSQP lower bounds -infinity. Redundant neighbor-cache components
are omitted from the record; the QP reads live neighbor self-components, so
their omission does not prevent exact reconstruction. No new trajectory replay
or targeted logging was necessary. Complete data, provenance hashes and all
six solver comparisons are saved under
`outputs/toy_examples/solver_accuracy_20261109/replay/`.

At this state:

- x0=(-0.9598675759070204, 0.38394709675312666),
  x1=(-0.9598675759070204, -0.3839470967531267).
- Pair/connectivity allocations are zero; CLF allocations are
  (-8.471316889242883e-22, +8.471316889242883e-22), retained as recorded.
- lambda2=1.3101590665022944, v2=(+1/sqrt(2), -1/sqrt(2)).
- The CLF row is
  (-0.9126168510612855, 0.3650468035466833) u <= -0.0009802800653196191.
  Its norm is 0.982918453189616 and q_CLF=0.5687611363827745.
- The original control is
  (0.0009167497520374605, -0.00036652787245183756).
  Independent LP m=-s*=0.38035546342419263; its binding margin rows are pairwise
  and connectivity. A positive margin establishes existence of a feasible
  input, not feasibility of the returned OSQP input.

Let Ar, br denote raw rows. The controller supplies A=Ar/s and b=br/s,
where s=max(||Ar||2, |br|, 1e-8) row by row. Reported raw residuals are Ar u-br;
diagnostic normalized residuals are (Ar u-br)/||Ar||2. These differ from
A u-b for rows dominated by |br| or the scaling floor. For this **CLF row**,
s=||Ar||2, so diagnostic normalized and solver-row residuals coincide.
Its gradient is far from zero: neither underflow nor ill-conditioned CLF
normalization explains this event.

OSQP 1.1.1 uses the builtin direct float64 solver, a fresh instance per QP,
max_iter=10000, scaling=10, scaled_termination=0, check_termination=25,
check_dualgap=1, adaptive_rho=1 with interval 50, alpha=1.6, rho=0.1 and
sigma=1e-6. Internal scaling is undone for termination, but controller row
scaling is not. The installed OSQP source (`src/auxil.c` in its codegen package)
checks primal, dual and duality-gap tolerances. In particular,

    ||A u-z_OSQP||inf < eps_abs + eps_rel max(||A u||inf, ||z_OSQP||inf).

Here z_OSQP is the solver's constraint projection variable, **not** the
distributed mismatch. The recorded/replayed primal residual is
1.0009950594314412e-5; the computed primal threshold is
1.000997315761179e-5. Bounds on the unexported z_OSQP give that same threshold
to displayed precision. The dual residual is 2.6860074311117234e-7 and the
absolute duality gap is 1.020575938414951e-8, also below their tolerances.
Thus OSQP legitimately terminates at 25 iterations. The previous applied step
39186 used 50 iterations. Crossing this discrete stopping boundary causes the
residual jump; `optimal` does not imply satisfaction to 1e-6 or exactly.

The actual-allocation Proposition P witness is
(0.0009259844156220388, -0.0003703938302955672), with computed CLF residual
zero and all other raw residuals strictly negative. It is also the minimum-norm
projection onto the CLF halfspace, and hence the QP optimum since it satisfies
every other row. Its objective is 4.973193637479551e-7. This independently
distinguishes a feasible mathematical QP from its inaccurate returned control.

## Identical-QP comparisons

Every comparison uses the exact same P, q, A, lower bounds and b; no warm start
or formulation changes. All six statuses are `solved` (`optimal` in the
controller). Timings are medians of 101 fresh solves after one warm-up, in
microseconds. The residuals were identical across all repetitions. Both raw and
normalized maxima occur in the CLF row. Full per-row residuals, dual residuals,
duality gaps, effective settings, controls and timing percentiles are in
`replay/comparison.json`.

| eps_abs=eps_rel | Polish | Iterations | Max raw residual | Max normalized residual | Objective | OSQP setup+solve+polish (us) | Python setup+solve (us) |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 1e-5 | off | 25 | +9.838965e-6 | +1.000995e-5 | 4.873863946e-7 | 7.50 | 123.46 |
| 1e-7 | off | 50 | +8.985395e-8 | +9.141547e-8 | 4.972281978e-7 | 9.87 | 124.29 |
| 1e-8 | off | 75 | +2.917436e-14 | +2.968137e-14 | 4.973193637e-7 | 12.67 | 127.42 |
| 1e-5 | on | 25 | -2.168404e-19 | -2.206088e-19 | 4.973193637e-7 | 9.75 | 125.13 |
| 1e-7 | on | 50 | -2.168404e-19 | -2.206088e-19 | 4.973193637e-7 | 12.50 | 128.33 |
| 1e-8 | on | 75 | -2.168404e-19 | -2.206088e-19 | 4.973193637e-7 | 14.96 | 130.58 |

Polishing succeeds in every tested setting (`status_polish=1`) and identifies
the single active CLF row. It is optional; these results do not establish that
active-set identification will always succeed. The slightly smaller objectives
without polishing reflect a positive CLF residual, not better feasible
solutions.

Choose **1e-8 with polishing off**: 1e-7 passes this QP but offers less numerical
headroom; 1e-8 costs about 4 us more Python wall time per replay than the old
default. Keep every-step LP/residual guards. Solver tolerances are not a global
bound on the differently normalized diagnostic residuals, especially near very
small gradients. The unusually small residual at this QP is an observation,
not a guarantee for every future solve.

The toy runner now accepts `--osqp-eps` and `--osqp-polishing`; only explicit
options change solver settings. The core has no per-instance settings API, so
the wrapper temporarily replaces its settings object and restores it in a
`finally` block. Use a separate process per run, as with the existing recorder
hooks. Actual settings appear in `run_meta.json` and `toy_monitor.json`; the
latter also retains the original defaults. Other experiments still use 1e-5.
No equation, core controller file, original YAML or batch input was changed.

## Limited validation

The focused and relevant regression suites passed **196 tests** in 6.69 s.
Added checks cover the exact stopped-QP reconstruction, all requested accuracy
settings and polishing, detection of an altered allocation, restoration after
exceptions, effective metadata, and a subsequent run with unchanged defaults.
Existing sparse/dense equivalence, residual retention, LP checks and
stop-before-application tests remain passing.

Both validation runs use the original circular initial conditions, zero w/z/y,
dt=0.001, 20 fast substeps, snapshots every 100 steps, and every-step LP,
solver-status, raw/normalized residual, mismatch and symmetry checks. The
five-second gate passed before starting the 45-second run. Certificates use
only actual snapshot allocations, without interpolation. All small positive
residuals remain in the aggregate statistics.

Validation measurements are recorded in `smoke_5s/toy_analysis/summary.json`
and `circle_45s/toy_analysis/summary.json` under the audit output directory.

| Measurement | 5 seconds | 45 seconds |
|---|---:|---:|
| Applied QPs / optimal / LP feasible | 10,000 / 10,000 / 10,000 | 90,000 / 90,000 / 90,000 |
| OSQP iterations per solve | 75 | 75 |
| Minimum LP margin m=-s* | 0.3786534491371914 | 0.3786534491371914 |
| Maximum positive raw CLF residual | 5.2443075924e-14 | 5.2443075924e-14 |
| Maximum positive normalized CLF residual | 4.4044020466e-14 | 4.4044020466e-14 |
| Normalized alerts >1e-6 | 0 | 0 |
| Positive CLF residuals retained | 10,000 | 90,000 |
| P checks at actual snapshots / passes | 100 / 100 | 900 / 900 |
| Maximum P normalized residual | 3.723145e-19 | 3.945435e-19 |
| Maximum absolute mismatch | 0 | 1.8501234782e-20 |
| Maximum physical reflection error | 0 | 5.5511151231e-17 |
| Target entry observed | Neither agent | Neither agent |
| Simulation elapsed / peak RSS | 15.12 s / 142.4 MiB | 136.64 s / 214.6 MiB |
| Analysis elapsed / peak RSS | 3.17 s / 195.8 MiB | 18.53 s / 231.0 MiB |

The 45-second run passed step 39187 with both controls applied, 75 iterations
per QP, and maximum normalized CLF residual 2.9681019542e-14. Its local LP
margin there is 0.3803556388. This is a fresh closed-loop run, so its state at
39.187 s differs slightly from the original stopped state; the identical-data
comparison above remains the isolated test of solver accuracy.

Every pairwise, obstacle, connectivity and actuator residual is negative.
Over the full 45 seconds, the maxima by family are:

| Family | Raw maximum | Diagnostic normalized maximum |
|---|---:|---:|
| Pairwise | -0.2567444641 | -0.3552737654 |
| Obstacle | -15.4400904861 | -2.7713347336 |
| Connectivity | -0.5815101224 | -0.3827593287 |
| Actuator | -0.9988689240 | -0.9988689240 |

The minimum LP margin occurs initially for both agents, with pairwise and
connectivity binding in the margin LP. The analyzer reports agent 0 as the
first tie. It does not infer applied-control feasibility from this margin.
Minimum separation is 0.7636467584 (>0.2), minimum obstacle surface clearance
is 2.5856776554, and minimum weighted lambda2 is 1.2616455278 (>0.1).
Maximum applied input magnitude is 0.0012182062 in L2 and 0.0011310760 in
infinity norm (<1).

Pair/connectivity mismatches and corresponding dual differences stay zero in
the every-step records. CLF mismatch z0 ranges from -1.8057749810e-20 to
+1.8501234782e-20; z1 has the opposite range. At 45 s they are
(+1.0635407130e-21, -1.0635407130e-21). The maximum shared CLF-dual difference
is 1.5178830415e-18; obstacle/actuator dual reflection differences remain zero.
Maximum w reflection error is 1.0842021725e-18. No value was forced to zero or
discarded from the aggregate statistics.

Final positions are (-0.95455844799, +0.38182337920) and
(-0.95455844799, -0.38182337920), with q_CLF=0.55697092353, still above the
outer-target threshold 0.5. Thus no target-entry time has been measured. The
exact symmetric continuous-time reference predicts approximately 76.248 s,
outside this authorized horizon.

LP, spectrum, raw-residual and physical-update reconstruction differences are
zero. The first five seconds of the 45-second run exactly match the separate
five-second run in recorded positions, margins, residuals and statuses. Against
the previous default-tolerance five-second run, maximum position-component
change is 5.0115e-7 and control-component change is 1.0290e-7. These small
differences follow from solving the same mathematical QPs more accurately.
Peak memory is below the unchanged 1024 MiB guard; no resource issue appeared.
`validation_results.json` records these gates and signed mismatch ranges.

Changed files for this audit: the toy runner (explicit scoped solver options),
toy tests and README; added the saved-QP replay utility, the small
`tests/fixtures/toy_circle_step39187.json` regression fixture, and this report.
The streaming analyzer itself is unchanged. Hashes verify that all 14 protected
controller/simulator/original example files match the previous validation.

## Reproduction and limits

Run from the repository root; use fresh output directories. No new dependency
is required. Set a writable Matplotlib cache if needed.

```bash
export MPLCONFIGDIR=/tmp/tcns_mpl
.venv/bin/python -m analysis.audit_toy_osqp --record outputs/toy_examples/circle_validation_20261109/circle_100s/failures/step0039187_agent0_solved.json --config experiments/toy_examples/configs/same_side_circle.yaml --out outputs/toy_examples/osqp_replay_new
.venv/bin/python -m pytest -q tests/test_toy_examples.py tests/test_local_qp_osqp.py tests/test_pilot_runner.py tests/test_termination_reporting.py tests/test_fast_substeps.py
.venv/bin/python -m diagnostics.run_toy_example --config experiments/toy_examples/configs/same_side_circle.yaml --out outputs/toy_examples/circle_accuracy_5s_new --max-steps 5000 --snapshot-every 100 --osqp-eps 1e-8 --osqp-polishing off
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/circle_accuracy_5s_new
# Only after checking the five-second gate:
.venv/bin/python -m diagnostics.run_toy_example --config experiments/toy_examples/configs/same_side_circle.yaml --out outputs/toy_examples/circle_accuracy_45s_new --max-steps 45000 --snapshot-every 100 --osqp-eps 1e-8 --osqp-polishing off
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/circle_accuracy_45s_new
```

These are finite sampled floating-point tests of the submitted-model controller,
which omits the later positive connectivity robustness margin. They do not
establish an analytical all-time guarantee, exact constraint satisfaction or
validation of the revised robust controller. No new 100-second circular run,
elliptical long run, or commit is part of this audit.
