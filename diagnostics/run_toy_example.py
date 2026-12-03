"""Existing pilot pipeline with streamed residuals/auxiliary monitoring and guards.

No constraint, state or input is changed. Solver tolerances/polishing can be
explicitly overridden for this run only; absent options preserve core defaults.
Guards terminate before the current control is applied. Each run must use a
fresh process/output folder. The scoped hooks are not thread safe.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import gzip
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from analysis.analyze_toy_examples import auxiliary_values, normalized_residuals, raw_residuals
from controller import local_qp
from diagnostics.feasibility import CLASS_CODE, VERIFIED_SOLVED
from diagnostics.recorder import FeasibilityRecorder
from diagnostics.study48 import run_pilot
from simulation.simulator import Simulator


class ToyAuditGuard(RuntimeError):
    """An observed numerical condition invalidates further validation."""


@contextmanager
def toy_osqp_settings(eps=None, polishing=None):
    """Scope numerical settings to the toy pipeline, including run metadata.

    The core has no per-instance solver-setting API. Replace its settings object
    temporarily, then restore the original object even if a run raises. Never
    change the mathematical rows or other processes/experiment defaults.
    """
    if eps is not None and (not np.isfinite(eps) or eps <= 0):
        raise ValueError("OSQP epsilon must be finite and positive")
    if polishing not in (None, "on", "off"):
        raise ValueError("OSQP polishing must be on or off")
    original = local_qp._OSQP_SETTINGS
    settings = dict(original)
    if eps is not None:
        settings.update(eps_abs=eps, eps_rel=eps)
    if polishing is not None:
        settings["polishing"] = polishing == "on"
    try:
        local_qp._OSQP_SETTINGS = settings
        yield dict(settings)
    finally:
        local_qp._OSQP_SETTINGS = original


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def guard_reason(cls, residual, zmax, symmetry, rss, *, alert=1e-6, symmetry_tol=1e-8, max_rss=2**30):
    if cls not in VERIFIED_SOLVED:
        return f"local QP not verified: {cls}"
    if not np.isfinite(residual) or residual > alert:
        return f"normalized residual {residual} exceeds alert {alert} or is nonfinite"
    if not np.isfinite(zmax) or zmax > symmetry_tol:
        return f"unexpected mismatch magnitude {zmax} (limit {symmetry_tol})"
    if not np.isfinite(symmetry) or symmetry > symmetry_tol:
        return f"unexpected reflection/dual difference {symmetry} (limit {symmetry_tol})"
    if rss > max_rss:
        return f"peak RSS {rss} exceeds budget {max_rss} bytes"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--snapshot-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--alert", type=float, default=1e-6)
    ap.add_argument("--symmetry-tol", type=float, default=1e-8)
    ap.add_argument("--max-rss-mib", type=float, default=1024)
    ap.add_argument("--osqp-eps", type=float, help="set eps_abs and eps_rel for this toy run only")
    ap.add_argument("--osqp-polishing", choices=("on", "off"), help="override polishing for this toy run only")
    args = ap.parse_args(argv)
    if args.snapshot_every < 1 or min(args.alert, args.symmetry_tol, args.max_rss_mib) <= 0:
        ap.error("positive snapshot interval and guard limits are required")
    if args.osqp_eps is not None and (not np.isfinite(args.osqp_eps) or args.osqp_eps <= 0):
        ap.error("--osqp-eps must be finite and positive")
    started = time.perf_counter()
    report = dict(alert=args.alert, symmetry_tol=args.symmetry_tol, max_rss_mib=args.max_rss_mib,
                  snapshot_every=args.snapshot_every, stop=None, progress=[],
                  max_abs_z=0., max_symmetry_error=0., auxiliary_records=0,
                  positive_raw_rows=0, positive_normalized_rows=0, row_records=0,
                  solver_overrides=dict(eps=args.osqp_eps, polishing=args.osqp_polishing),
                  default_solver_settings=dict(local_qp._OSQP_SETTINGS))
    streams, writers = {}, {}
    last_aux_step = [-1]
    original_call, original_run = FeasibilityRecorder.__call__, Simulator.run
    # Pilot hooks are also restored so in-process tests cannot leak them.
    original_history = Simulator._record_fast_history_snapshot

    def write(name, record):
        if name not in writers:
            streams[name] = gzip.open(args.out / name, "wt", newline="")
            writers[name] = csv.DictWriter(streams[name], fieldnames=list(record))
            writers[name].writeheader()
        writers[name].writerow(record)

    def monitor(k, dt, fs, positions):
        if k == last_aux_step[0]:
            return
        z, dy, other, werr = auxiliary_values(fs)
        x = np.asarray(positions)
        physical = float(np.max(abs(x[0] - x[1]*[1, -1])))
        sym = float(np.max(np.abs(np.r_[physical, dy, other, werr])))
        zm = float(np.max(abs(z)))
        record = dict(step=k, t=k*dt, physical_reflection_error=physical,
                      w_reflection_error=float(np.max(abs(werr))),
                      other_dual_reflection_error=float(np.max(abs(other))))
        record.update(zip(["z_pair_0", "z_pair_1", "z_c_0", "z_c_1", "z_clf_0", "z_clf_1"], map(float, z)))
        record.update(zip(["dy_pair", "dy_c", "dy_clf"], map(float, dy)))
        write("auxiliary_monitor.csv.gz", record)
        report["max_abs_z"] = max(report["max_abs_z"], zm)
        report["max_symmetry_error"] = max(report["max_symmetry_error"], sym)
        report["auxiliary_records"] += 1
        last_aux_step[0] = k
        if k % 1000 == 0:
            progress = dict(step=k, t=k*dt, peak_rss_bytes=peak_rss_bytes(),
                            elapsed_s=time.perf_counter()-started, max_abs_z=report["max_abs_z"],
                            max_symmetry_error=report["max_symmetry_error"])
            report["progress"].append(progress)
            (args.out / "toy_progress.json").write_text(json.dumps(progress))

    def call(self, **kw):
        original_call(self, **kw)  # unchanged independent LP, status and residual checks
        k, i = kw["step_idx"], kw["agent_id"]
        if not isinstance(k, int):
            return
        fs = kw["qp_kwargs"]["all_fast_states"]
        positions = [a.position for _, a in sorted(kw["qp_kwargs"]["all_agent_states"].items())]
        monitor(k, self.dt, fs, positions)
        qp, solved = kw["qp_data"], kw["solve_result"]
        u = np.asarray(solved.u) if solved.success else np.full(2, np.nan)
        g = raw_residuals(qp, u); gn = normalized_residuals(qp, g)
        for label, raw, norm in zip(qp.row_labels, g, gn):
            write("raw_rows.csv.gz", dict(step=k, agent=i, row=label,
                  raw_residual=float(raw), normalized_residual=float(norm)))
            report["row_records"] += 1
            report["positive_raw_rows"] += int(raw > 0)
            report["positive_normalized_rows"] += int(norm > 0)
        cls = next(name for name, code in CLASS_CODE.items() if code == self.a_class[k, self.col[i]])
        z, dy, other, werr = auxiliary_values(fs)
        symmetry = np.max(np.abs(np.r_[np.asarray(positions)[0]-np.asarray(positions)[1]*[1, -1], dy, other, werr]))
        reason = guard_reason(cls, float(np.max(gn)), float(np.max(abs(z))), float(symmetry), peak_rss_bytes(),
                              alert=args.alert, symmetry_tol=args.symmetry_tol, max_rss=args.max_rss_mib*2**20)
        if reason:
            report["stop"] = dict(step=k, agent=i, reason=reason)
            raise ToyAuditGuard(reason)

    def run(self):
        before = time.perf_counter()
        result = original_run(self)
        report["simulation_wall_s"] = time.perf_counter()-before
        monitor(result.steps_completed, self.dt, self.fast_states, result.trajectories[-1])
        report.update(steps_completed=result.steps_completed, termination_reason=result.termination_reason)
        return result

    FeasibilityRecorder.__call__, Simulator.run = call, run
    code = 1
    try:
        forwarded = ["--config", args.config, "--out", str(args.out),
                     "--snapshot-every", str(args.snapshot_every), "--viol-tol", str(args.alert),
                     "--feas-tol", "1e-6", "--progress-every", "1000"]
        if args.max_steps is not None:
            forwarded += ["--max-steps", str(args.max_steps)]
        with toy_osqp_settings(args.osqp_eps, args.osqp_polishing) as settings:
            report["effective_solver_settings"] = settings
            code = run_pilot.main(forwarded)
    finally:
        FeasibilityRecorder.__call__, Simulator.run = original_call, original_run
        Simulator._record_fast_history_snapshot = original_history
        for f in streams.values():
            f.close()
        if streams:
            report.update(total_wall_s=time.perf_counter()-started, peak_rss_bytes=peak_rss_bytes())
            (args.out / "toy_monitor.json").write_text(json.dumps(report, indent=2)+"\n")
    return 2 if report["stop"] or report.get("termination_reason") != "completed" else code


if __name__ == "__main__":
    sys.exit(main())
