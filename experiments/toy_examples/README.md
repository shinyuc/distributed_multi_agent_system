# Same-side two-agent examples

These inputs run the existing **submitted-model distributed controller**, including
all local-QP rows and the complete projected auxiliary dynamics. They do **not**
implement or validate the later robust connectivity revision with positive
`delta_c`. Finite sampled simulations and floating-point certificate checks are
distinct from an analytical all-time feasibility theorem.

## Files and reuse

```text
experiments/toy_examples/
  README.md
  batch.yaml                      # both scenarios, deliberately smoke-only
  configs/
    same_side_ellipse.yaml
    same_side_circle.yaml
analysis/analyze_toy_examples.py   # postprocessing; no simulator/controller copy
analysis/audit_toy_osqp.py         # exact saved-QP replay and solver comparison
analysis/plot_toy_trajectory.py   # reusable publication figures from saved runs
diagnostics/run_toy_example.py    # streaming observers and stop guards
tests/test_toy_examples.py
outputs/toy_examples/<batch>/      # generated, ignored by git
  scenarios/{ellipse,circle}/
    scenario.yaml                 # exact merged input
    run/                          # standard diagnostics and full snapshots
      toy_analysis/               # additional plots, CSVs, NPZ, summary
```

The batch uses `diagnostics.run_batch` and the existing
`diagnostics.study48.run_pilot` wrapper around `diagnostics.run_feasibility`.
Despite its historical directory name, this wrapper accepts arbitrary configs.
Its strict OSQP/LP disagreement guard is enabled, with no warm start. All agents
start with **every component of w, z, and y zero**, including obstacle and box
duals and stored pair-neighbor components, through
`Simulator.initialize_fast_states`. Nothing resets z or imposes symmetry.

Analysis reuses `CertModel` / `AugmentedRows.local_qp` for the active raw rows,
`local_feasibility` for independent HiGHS LPs, `plot_trajectories` for target
geometry, and `plot_run` for standard feasibility diagnostics. It does not invoke
the older Method B certificate in `diagnostics.certificate`; Proposition P is
evaluated separately. The active implementation is in the top-level packages;
the older `src/dmasim` scaffold is not used. Run commands from the repository root.

For long validation, `diagnostics.run_toy_example` wraps the same pilot pipeline.
It streams every actual QP row to `raw_rows.csv.gz` and signed z/dual/reflection
measurements at every physical step to `auxiliary_monitor.csv.gz`. It stops
before applying a control if a QP is not LP-verified, its normalized residual
exceeds 1e-6, a mismatch/reflection error exceeds 1e-8, or process peak RSS exceeds
1024 MiB. These are diagnostic stop conditions, not changes to any constraint,
allocation, or applied input. `toy_monitor.json` and the rolling
`toy_progress.json` record the guards and resource measurements.

Optional `--osqp-eps VALUE` sets both absolute and relative OSQP tolerances;
`--osqp-polishing {on,off}` selects polishing for that toy run only. Omitted
options retain the core defaults (1e-5, polishing off). Both effective settings
and the original defaults are recorded. Since the core exposes no per-controller
settings API, the wrapper scopes an in-process settings override and restores it
on success or exception. Run each experiment in its own process; these hooks
are not thread safe. No core source or input YAML is changed. The circular
accuracy validation uses **1e-8, polishing off**; see
[the solver accuracy report](solver_accuracy_audit.md).

## Parameters and model audit

Sources inspected locally before implementation:

- `~/Documents/TCNS_Feasibility_Research/manuscript/original_submission.pdf`,
  especially the distributed rows (17), projected system (18), and Section VI.A.
- `~/Documents/TCNS_Feasibility_Research/note/research_note_same_side_two_agent_example.md`.
- `~/Documents/TCNS_Feasibility_Research/note/general_pointwise_feasibility_condition.md`,
  Proposition P, Section 2.2.

No separate circular same-side note was found in that note directory. The circle
therefore retains the same-side note's continuous parameters, changing only
Sigma to the requested identity matrix. This provenance is explicit rather than
attributing the circle parameters to an unavailable note.

| Parameter | Both examples unless specified |
|---|---|
| Initial positions | (-1, 0.4), (-1, -0.4) |
| Target | center (0,0), outer boundary x' Sigma x = 1, epsilon = 0.5 |
| Sigma | ellipse diag(2,0.25); circle I2 |
| Obstacles | (0,3), (0,-3), each radius 0.2 |
| Minimum separation / input box | d0 = 0.2; abs(u_x), abs(u_y) <= 1 |
| Rates | gamma1 = gamma2 = 2; gamma3 = 0.01; connectivity rate = 1 |
| Communication | dc = 2.1, epsilon_c = 0.1, D = 2 |
| Weighted connectivity threshold | chi = 0.1 (`fast_dynamics.eta`) |
| Auxiliary | tau = 0.002, xi = 0.5; all initial variables zero |
| Couplings | alpha_clf = alpha_connectivity = 1; `gated`; debug disabling off |
| Integration | physical dt = 0.001 s; 20 synchronous fast substeps |
| Horizons | config: 300 s; batch override: 1000 steps = 1 s |

The larger communication range and unit actuator bound are the same-side note's
choices, not alterations made to rescue a simulation. With the manuscript's
original dc=0.9, D=0.8 equals the initial separation and the weighted connectivity
row at zero allocation would be infeasible. The connectivity weight bandwidth is
computed by existing code as `D**4/log(2)`. `nominal_gain` and target `radius` are
required schema fields; the distributed objective is minimum norm and target
geometry uses Sigma. No nominal attractive controller is substituted.

The step sizes are new numerical choices: dt_fast/tau = 0.025. They are not
continuous-time theorem hypotheses or a proved discretization stability bound.
The configured 300 s accommodates the reference target-entry times below; the
batch deliberately limits execution until longer runs are reviewed.

For residual convention **g <= 0**, write q_i=x_i' Sigma x_i-0.5,
sigma_i=exp(-1/q_i) for q_i>0 (zero otherwise), W_i=q_i sigma_i,
a_i=2 sigma_i(1+1/q_i) Sigma x_i. The following were compared with the
submitted equations and checked against both `local_qp.py` and `fast_dynamics.py`:

| Row / update | Active coefficients |
|---|---|
| Pair | h_ij[-2(x_i-x_j)'u_i - (gamma1/2)(distance²-d0²) + z_i^ij-z_j^ij] |
| Obstacle | -2(x_i-s_k)'u_i - gamma2(distance²-r_k²) |
| Connectivity | -grad_i(lambda2)'u_i -(lambda2-chi)/2 + sum_j h_ij(z_i^c-z_j^c) |
| CLF | a_i'u_i + gamma3 W_i + sum_j h_ij sigma_i sigma_j(z_i^clf-z_j^clf) |
| Actuator | +u_x-c, +u_y-c, -u_x-c, -u_y-c |
| Primal auxiliary | tau wdot = -w-Psi' y |
| Mismatches | tau zdot = -xi z-Theta' y, using h for pair/connectivity and h sigma_i sigma_j for CLF |
| Dual auxiliary | tau ydot = [Psi w+Theta z+phi]^+_y, including all obstacle/actuator rows |

Here h_ij=exp[-1/(dc-distance)] inside its support. Weighted lambda2 comes from
edge weights exp[(D²-distance²)²/(D⁴/log 2)]-1 within D, zero outside; the exact
runtime eigensystem supplies its gradient. The submitted model assumes access
to these quantities. This is not a distributed estimator implementation.
The later note includes positive estimator error bounds and
delta_c=sqrt(2)*0.001+0.01/2; neither is enabled in these runs.

The submitted PDF contains inconsistent repeated expressions in Section V:
its local CLF restatement has different signs/gating, and a repeated connectivity
dual update uses u instead of w. The active code follows the earlier gated CLF
definition and (18f) at **w**, consistent with the research note's auxiliary
system. Thus “submitted-model compatible” here refers to (17)–(18) and Section
VI.A, not a claim that every repeated formula in the PDF agrees. No manuscript
or code equation was edited. The simulator uses explicit physical Euler steps
and projected synchronous fast Euler substeps with the physical state frozen;
this discretization is not the exact continuous projected flow.

## Reproduction

Use the existing environment with NumPy, SciPy/HiGHS, OSQP, CVXPY, PyYAML,
Matplotlib and pytest. No new dependency is required. Output directories must be
new; change the run name when repeating these commands.

```bash
.venv/bin/python -m pytest -q tests/test_toy_examples.py
.venv/bin/python -m diagnostics.run_batch --spec experiments/toy_examples/batch.yaml --out outputs/toy_examples/smoke_20261109 --workers 2
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/smoke_20261109/scenarios/ellipse/run
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/smoke_20261109/scenarios/circle/run
```

For an individual smoke run:

```bash
.venv/bin/python -m diagnostics.study48.run_pilot --config experiments/toy_examples/configs/same_side_ellipse.yaml --out outputs/toy_examples/ellipse_smoke_new --snapshot-every 1 --max-steps 1000 --log-first-qps 2
```

For sparse circular validation, first run and analyze a five-second smoke test:

```bash
.venv/bin/python -m diagnostics.run_toy_example --config experiments/toy_examples/configs/same_side_circle.yaml --out outputs/toy_examples/circle_smoke_new --max-steps 5000 --snapshot-every 100 --osqp-eps 1e-8 --osqp-polishing off
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/circle_smoke_new
```

The earlier limited solver-accuracy validation used a 45-second circular horizon:

```bash
.venv/bin/python -m diagnostics.run_toy_example --config experiments/toy_examples/configs/same_side_circle.yaml --out outputs/toy_examples/circle_45s_new --max-steps 45000 --snapshot-every 100 --osqp-eps 1e-8 --osqp-polishing off
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/circle_45s_new
```

The YAMLs and original batch remain unchanged. These commands override the
run length, recording interval, and explicit solver tolerances. The subsequent
100-second circular validation is complete; reproducing its figures below
requires no simulation. `MPLCONFIGDIR` may be set to a writable cache
directory; numerical-library thread counts can be limited to one for reproducible
resource comparisons.

## Reproducing publication trajectory figures

The existing `analysis/plot_toy_trajectory.py` is the reusable plotting entry
point. From the repository root, run:

```bash
MPLCONFIGDIR=/tmp/tcns_mpl .venv/bin/python -m analysis.plot_toy_trajectory \
  --data outputs/toy_examples/circle_full_20261109/run \
  --output-dir outputs/toy_examples/circle_full_20261109/figures
```

This reads all recorded positions, including the final frame, and writes
`circle_trajectories_100s.pdf` (vector), `circle_trajectories_100s.png` (600 dpi),
and a JSON provenance sidecar in `figures/`. Repeating the command replaces only
those generated plot files. `--data` also accepts the experiment directory or
its `run/trajectories.json`; the original `--run` option remains an alias.
Omitting `--output-dir` defaults to the experiment's `figures/` directory.

Geometry is read first from a saved `scenario.yaml`, then from the configuration
snapshot in `run/toy_analysis/summary.json`, with a checksum-verified original
YAML as fallback. The circular run uses its saved analysis configuration.
Changing the data/output paths also supports the recorded elliptical example:
Sigma, target center, obstacles and initial positions are not hardcoded; the
filename automatically uses `ellipse` and the actual recorded duration.
The script reuses `visualization.plotter.plot_trajectories`, preserves equal
aspect ratios in the overview/detail panels, and draws only the outer target.
No controller or simulator is initialized or run. Existing figures outside
`figures/` are left intact.

## Long-approach circular example

`configs/same_side_circle_long_approach.yaml` changes only the initial positions
to (-2,+/-0.4) and the CLF gain to 0.04. The original circular and elliptical
configurations and their recorded results are preserved. The independently
derived target-entry time is **92.9346571064 s**. The complete all-time
geometric, CBF, actuator, Proposition P and full auxiliary-symmetry arguments
are in [long_approach_analysis.md](long_approach_analysis.md).

The five-second smoke run must pass before starting the full 120-second run.
Commands below use fresh output directories and the unchanged guarded runner:

```bash
export MPLCONFIGDIR=/tmp/tcns_mpl
.venv/bin/python -m diagnostics.run_toy_example --config experiments/toy_examples/configs/same_side_circle_long_approach.yaml --out outputs/toy_examples/circle_long_approach_20261109/smoke --max-steps 5000 --snapshot-every 100 --osqp-eps 1e-8 --osqp-polishing off --alert 1e-6
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/circle_long_approach_20261109/smoke --alert 1e-6
# After the analytical and smoke checks pass:
.venv/bin/python -m diagnostics.run_toy_example --config experiments/toy_examples/configs/same_side_circle_long_approach.yaml --out outputs/toy_examples/circle_long_approach_20261109/run --max-steps 120000 --snapshot-every 100 --osqp-eps 1e-8 --osqp-polishing off --alert 1e-6
.venv/bin/python -m analysis.analyze_toy_examples --run outputs/toy_examples/circle_long_approach_20261109/run --alert 1e-6
.venv/bin/python -m analysis.plot_toy_trajectory --data outputs/toy_examples/circle_long_approach_20261109/run --output-dir outputs/toy_examples/circle_long_approach_20261109/figures --zoom together
```

The existing plotting script's optional `--zoom together` produces exactly two
panels: the full scenario and a shared zoom containing both recorded paths.
Its default `--zoom individual` preserves the earlier three-panel layout.
Both derive geometry and limits from the saved configuration and trajectories;
neither draws communication links or the inner target. The full-run exports
are `figures/circle_trajectories_120s.pdf` and `.png`.

## Reading the diagnostics

- `trajectories.png`: actual physical samples with the Sigma-defined outer target
  and both obstacles. Short runs move only millimeters; the full workspace plot
  is intentionally not evidence of target entry. Target levels and both control
  norms are shown in `controls_certificates.png`.
- `auxiliary_geometry.png`, `auxiliary_and_geometry.npz`: all six **signed**
  canonical mismatch coordinates, three shared-row dual differences, obstacle
  and actuator dual reflection differences, w/physical reflection drift,
  inter-agent separation, and each agent/obstacle surface clearance. Auxiliary
  arrays have their own `auxiliary_t` and `snapshot_steps`; they are not aligned
  one-to-one with every physical sample when snapshots are sparse. Pair
  neighbor fields are caches, not additional independent z coordinates.
- `controls_certificates.png`: weighted lambda2, applied input magnitudes,
  independent LP margins, Proposition P omitted-row/box slacks and residuals,
  and raw residuals by family. The two norms differ: the actuator constraint is
  the infinity norm; the L2 norm is bounded by sqrt(2)c.
- `solver_status.png`: every agent's solver-status transitions and normalized
  residual maxima. The standard `../feasibility_diagnostics.png` also shows recorder
  classifications and feasibility margins. Unapplied terminal QPs are retained.
- `qp_metrics.csv.gz`: every per-QP status, independent LP result, applied flag,
  input, original residual/slack fields, and certificate availability.
- `certificates.csv.gz`: P witness, gradient/offset/slacks, and status **only at
  snapshot times with recorded QPs**. Other QPs explicitly have status
  `not_evaluated_missing_snapshot`. A final snapshot without a recorded QP is
  retained as auxiliary data but is not counted as a QP certificate.
- `row_residuals.csv.gz`: **every raw row** at the actual returned control and
  at the P witness when available, including separate obstacles and all actuator
  bounds. Missing P residuals are NaN, never interpolated. These CSVs are streamed
  one QP at a time. `qp_series.npz` holds compact numeric arrays for plots.
- `summary.json`: extrema, status counts, configuration/hash, observed entry
  times, drift, and explicit numerical scope. `fast_snapshots.pkl` is a trusted
  local pickle; never analyze untrusted pickle files. Aggregate statistics count
  **every positive residual**, including values below the 1e-6 normalized alert
  threshold. Nonfinite/unavailable values are counted and prevent a successful
  analysis verdict. Residual/margin plots use max/min bins, preserving spikes;
  aggregation always uses the full unbinned records. The every-step auxiliary
  monitor supplies extrema even between full snapshots.

The LP **minimizes s**, relaxing normalized non-actuator rows while keeping the
box hard: s* < -1e-6 is strict feasibility, s* > 1e-6 is infeasibility, and the
intermediate band is borderline. We plot m=-s* (positive means feasible).
The minimum across agents/time is **-max(s*)**, not min(s*). A small CLF residual
at the optimizer is an active constraint, not a small feasibility margin.
Raw residuals are `A_raw @ u - b_raw`, positive for violation; solver success
does not imply exact inequality satisfaction. Independent LP results are retained
at every QP and recomputed at snapshot times using the actual recorded allocation.
The analyzer never substitutes an interpolated allocation. Older sparse pilot
runs without `raw_rows.csv.gz` use the signed singleton group slacks for the two
agents' pair/connectivity/CLF rows and the allocation-independent obstacle/box
rows; unrecoverable constant-row residuals are explicitly marked unavailable.

P selects the CLF row, with ell=-b_raw and eta=(-ell_CLF)+, giving
u_cert=-a_i (ell_CLF)+/||a_i||². It checks the box and **all** other active-model
rows at the actual z; no zero-mismatch substitution is made. The empty selection
is used only for an exactly inactive CLF (q<=0, zero gradient). A positive-q
gradient that underflows is reported **unresolved**, and constant rows are sign
checked even if tiny. Scaling before division avoids squared-gradient underflow.
“pass_with_tolerance” uses a 1e-9 control-space residual/box tolerance; it is a
floating-point application of the unchanged Proposition P, not an interval
proof and not a certificate for the revised robust rows. Failure of this
particular witness does not prove QP infeasibility.

## Circular sparse validation: stopped for numerical accuracy

The streaming/sparse update passed 15 focused tests and 35 related regression
tests. A fresh five-second circular smoke run matched the prior run exactly in
positions, LP margins, residuals and statuses: 10,000 QPs, 51 auxiliary snapshots,
100 snapshot-time P checks (all passed), and no alerts. All 10,000 positive CLF
residuals remained in the aggregates. Peak RSS was 145.1 MiB for simulation and
206.1 MiB for analysis; analysis took 3.12 s, versus about 10.6 s and 360 MiB in
the earlier implementation.

The subsequent **100-second circular attempt stopped at t=39.187 s**, before
applying the agent-0 control at step 39187. OSQP switched from 50 to 25 iterations
and returned `optimal`, but the normalized CLF residual jumped to
1.0009950594e-5, above the 1e-6 validation threshold. Its raw CLF residual was
9.8389651547e-6. The absolute-plus-relative OSQP primal threshold was at least
1.0009973158e-5, so this is consistent with the solver's stopping rule. The LP
still found that local QP strictly feasible (m=0.3803554634). No tolerance was
relaxed and no retry or elliptical long run was performed.

| Observed result before stopping | Value |
|---|---:|
| Completed physical steps | 39,187 |
| Recorded / applied local QPs | 78,375 / 78,374 |
| Minimum independent LP margin | 0.3786534491 |
| Maximum applied-control raw CLF residual | 1.3279996052e-7 |
| Maximum applied-control normalized residual | 1.1153129514e-7 |
| Pair, obstacle, connectivity, actuator residuals | All negative |
| Maximum absolute mismatch | 3.0018782891e-20 (CLF block only) |
| Maximum physical reflection error | 5.5511151231e-17 |
| Maximum w reflection error | 1.5178830415e-18 |
| Maximum shared CLF-dual difference | 1.7347234760e-18 |
| Target entry | Neither agent entered before termination |
| Simulation peak RSS / elapsed time | 217.3 MiB / 120.6 s |

Small nonzero CLF mismatch/reflection values were measured, not reset. Pair and
connectivity mismatch coordinates and their dual differences stayed zero in the
recorded monitor. Full-run certificate postprocessing was not started after the
alert; only a bounded review of the stop record and retained logs was performed.
Thus this attempt does not establish 100-second validation or a target-entry time.
The subsequent solver-accuracy investigation and limited 45-second validation
are documented in [the accuracy report](solver_accuracy_audit.md).

Artifacts: `outputs/toy_examples/circle_validation_20261109/validation_gate.json`,
`smoke/toy_analysis/summary.json`, and `circle_100s/{toy_monitor.json,summary.json,
stop_review.json}`. The exact rejected QP and actual auxiliary state are in
`circle_100s/failures/step0039187_agent0_solved.json`; despite the historical file
suffix `solved`, its residual triggered the stop and its control was not applied.

## Validated smoke results (2026-11-09)

Both examples completed 1000 physical steps (1 s, 2000 local QPs each), with
2000 `optimal` solver statuses, 2000 LP-verified feasible classifications, and
2000 P `pass_with_tolerance` results each. All reconstruction differences (LP,
weighted spectrum, logged raw residual, and applied control) were zero.
The recorded run is `outputs/toy_examples/smoke_20261109/`; its latest analysis
artifacts are in `scenarios/{ellipse,circle}/run/toy_analysis_v2/`.

| Sampled quantity | Ellipse | Circle |
|---|---:|---:|
| Minimum LP feasibility margin m=-s* | 0.378653449 | 0.378653449 |
| Minimum weighted lambda2 | 1.261645528 | 1.261645528 |
| Minimum inter-agent distance | 0.799767713 | 0.799097588 |
| Minimum obstacle surface clearance | 2.584953912 | 2.585677655 |
| Maximum applied input L2 norm | 0.002330545 | 0.001218095 |
| Maximum raw CLF residual | +2.743e-6 | +1.328e-7 |
| Maximum normalized residual | +7.948e-7 | +1.115e-7 |
| Minimum P omitted-row/box normalized slack | 0.374760773 | 0.374070970 |
| Maximum P normalized residual | 1.01e-18 | 3.66e-19 |
| Maximum absolute auxiliary dual | 0.002630786 | 0.001513047 |
| Maximum absolute z / dual difference / reflection drift | 0 / 0 / 0 | 0 / 0 / 0 |
| Maximum reference F-identity error | 3.379e-6 | 8.894e-7 |

Nonzero duals coexist with exactly zero recorded dual differences and mismatch.
Both agents move rightward and toward the horizontal axis. The final upper-agent
positions are (-0.997679474, 0.399883857) and (-0.998871980, 0.399548794),
respectively; the lower-agent positions are their exact recorded reflections.
Neither run enters the outer target in one second. Every sampled pair, obstacle,
connectivity and actuator residual is negative. The small **positive CLF
residuals** are solver accuracy errors: the actual controls differ from the
P witnesses by up to 7.938e-7 and 1.029e-7 per component. They are not exact
continuous-time CLF solutions despite `optimal` status. No symmetry drift was
observed in these short runs; none was suppressed.

Validation: 12 focused toy tests and 274 relevant existing tests passed. The
existing suites exercised OSQP, CLF coupling, obstacle rows, fast substeps,
runner hooks, batch execution, termination reporting, and row-model consistency:

```bash
.venv/bin/python -m pytest -q tests/test_local_qp_osqp.py tests/test_clf_coupling.py tests/test_obstacle_constraints.py tests/test_fast_substeps.py tests/test_pilot_runner.py tests/test_run_batch.py tests/test_termination_reporting.py tests/test_certificate.py
```

The standard runner labels the one-second override horizon “completed”; this
does **not** mean the input YAML's 300 s horizon was completed. The toy summary
records both horizons explicitly. This original one-second stage ran no longer
horizon; the subsequent stopped circular attempt is documented above.

## Analytical references and limits

For the exact symmetric zero-allocation CLF-active path, both matrices give
qdot=-0.01 q²/(q+1), so F(q(t))-F(q(0))=0.01t for F(q)=1/q-log(q).
Writing x_1=(-R,b), the path relation is b=0.4 R^(1/8) for the ellipse and
b=0.4 R for the circle. The initial q values are 1.54 and 0.66. These yield
outer-target reference entry times about 247.558 s and 76.248 s, respectively.
The numerical audit records deviations from these identities without integrating
a separate CLF-only simulator or replacing any actual control. The streaming
analyzer reports the first recorded target-entry time and whether all subsequent
recorded positions remain inside; it does not interpolate a crossing time.

The ellipse note supplies its own continuous-time all-time argument. Applying
its symmetry argument to the submitted model still requires the complete
auxiliary system, not an assumption that the duals vanish. For the circle, the
analogous radial path has limiting separation 0.8 sqrt(0.5/1.16), approximately
0.5252, above d0. These analytic references motivate the experiments; observed
small drift or a finite set of P passes does not establish invariance, uniqueness,
inter-sample safety, or all-time numerical feasibility.

Before long runs, review smoke summaries, solver residuals, reconstruction checks
and memory use. The snapshot hook still retains Python objects, so use sparse
snapshots for long runs. The updated analyzer streams trajectory JSON and CSV
records, retains compact numeric plotting arrays, and reconstructs P only at
snapshot steps. It does not retain per-QP or per-row dictionaries for the entire
run. Existing diagnostic detail investigation remains expensive if many alerts
occur; the new runner stops on the first significant alert to avoid that growth.
Near the inner target, monitor gradient underflow and solver tolerances rather
than silently treating the CLF as inactive. Future runs of the revised robust
model require a separate, explicitly reviewed implementation.
