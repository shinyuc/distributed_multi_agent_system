"""Replay one saved toy QP on identical data; never integrate the controller.

Run with --record <failure.json> --config <original.yaml> --out <fresh-directory>.
The raw and positively scaled rows must reconstruct exactly before comparisons.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import osqp
import scipy.sparse as sp

from analysis.analyze_toy_examples import (normalized_residuals, proposition_p,
                                         raw_residuals, read_config)
from controller.local_qp import _OSQP_ALGEBRA, _OSQP_SETTINGS, solve_local_qp_detailed
from diagnostics.certificate import CertModel
from diagnostics.feasibility import Tolerances, local_feasibility


def reconstruct(record, config):
    model = CertModel(config)
    rows = model.rows([record["positions"][str(i)] for i in range(2)])
    states = model.sim.initialize_fast_states()
    for i, state in states.items():
        saved = record["fast_states"][str(i)]
        for key in ("w", "z_c", "z_clf", "y_c", "y_clf", "y_obs", "y_u"):
            setattr(state, key, saved[key])
        for key in ("z_pair", "y_pair"):
            for j, edge in getattr(state, key).items():
                edge.self_component = saved[key + "_self"][str(j)]
                # The record omits neighbor caches. QP construction reads the
                # neighbor's live self_component, never these redundant caches.
                edge.neighbor_component = record["fast_states"][str(j)][key + "_self"][str(i)]
    qp = rows.local_qp(record["agent"], states)
    for name, saved in (("A", "A_scaled"), ("b", "b_scaled"), ("A_raw", "A_raw"), ("b_raw", "b_raw")):
        np.testing.assert_array_equal(getattr(qp, name), record[saved], err_msg=name)
    assert qp.row_labels == record["row_labels"]
    assert rows.lam2 == record["lambda_2"]
    assert rows.v2 == {int(i): v for i, v in record["v2"].items()}
    return qp, rows.q[record["agent"]]


def compare(qp, eps, polishing, repetitions=101):
    P, q, A, b = map(np.asarray, (qp.P, qp.q, qp.A, qp.b))
    settings = dict(_OSQP_SETTINGS, eps_abs=eps, eps_rel=eps, polishing=polishing)
    runs, wall, setup, solve, polish, total = [], [], [], [], [], []
    # First replay warms imports/allocator and is excluded from timing summaries.
    for index in range(repetitions + 1):
        started = time.perf_counter()
        solver = osqp.OSQP(algebra=_OSQP_ALGEBRA)
        solver.setup(sp.csc_matrix(P), q, sp.csc_matrix(A), np.full(len(b), -np.inf), b, **settings)
        result = solver.solve(raise_error=False)
        elapsed = time.perf_counter() - started
        if index:
            raw = raw_residuals(qp, result.x)
            norm = normalized_residuals(qp, raw)
            runs.append(float(max(norm)))
            wall.append(elapsed); setup.append(result.info.setup_time)
            solve.append(result.info.solve_time); polish.append(result.info.polish_time)
            total.append(result.info.run_time)
    info, u, y = result.info, result.x, result.y
    ax = A @ u
    # z_OSQP is not exported. Bounds suffice to verify the stopping threshold:
    # ||Ax-z||inf = rprim, and z <= b imply ||z|| >= max((-b)+).
    scale_lo = max(max(abs(ax)), max(np.maximum(-b, 0)))
    scale_hi = max(abs(ax)) + info.prim_res
    effective = {k: getattr(solver.settings, k) for k in dir(solver.settings)
                 if not k.startswith("_") and isinstance(getattr(solver.settings, k), (int, float, str, bool))}
    return dict(eps_abs=eps, eps_rel=eps, polishing=polishing, effective_settings=effective,
                status=info.status, status_val=info.status_val, iterations=info.iter,
                status_polish=info.status_polish, u=u.tolist(), y=y.tolist(),
                objective=float(.5*u@P@u+q@u), osqp_objective=info.obj_val,
                raw_residual=raw.tolist(), normalized_residual=norm.tolist(),
                solver_row_residual=(ax-b).tolist(), max_raw_residual=float(max(raw)),
                max_normalized_residual=float(max(norm)), max_solver_row_residual=float(max(ax-b)),
                primal_residual=info.prim_res, dual_residual=info.dual_res, duality_gap=info.duality_gap,
                primal_threshold_bounds=[eps+eps*scale_lo, eps+eps*scale_hi],
                dual_threshold=eps+eps*max(max(abs(P@u)), max(abs(A.T@y)), max(abs(q))),
                gap_threshold=eps+eps*max(abs(u@P@u), abs(q@u), abs(b@y)),
                repeated_max_normalized_range=[min(runs), max(runs)], repetitions=repetitions,
                times_us={key: {"median": float(np.median(values)*1e6), "p95": float(np.percentile(values, 95)*1e6)}
                          for key, values in (("python_setup_solve", wall), ("osqp_setup", setup),
                                              ("osqp_solve", solve), ("osqp_polish", polish), ("osqp_total", total))})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repetitions", type=int, default=101)
    args = ap.parse_args(argv)
    if args.repetitions < 1:
        ap.error("repetitions must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    record = json.loads(args.record.read_text())
    config = read_config(args.config)
    qp, clf_q = reconstruct(record, config)
    replay = solve_local_qp_detailed(qp)
    np.testing.assert_array_equal(replay.u, record["u_returned"])
    certificate = proposition_p(qp, clf_q, config.controller.u_max)
    certificate["u"] = certificate["u"].tolist()
    certificate["residual"] = certificate["residual"].tolist()
    certificate["normalized_residual"] = normalized_residuals(qp, certificate["residual"]).tolist()
    certificate["objective"] = float(.5*np.dot(certificate["u"], certificate["u"]))
    lp = local_feasibility(np.asarray(qp.A_raw), np.asarray(qp.b_raw), qp.row_labels,
                           config.controller.u_max, Tolerances())
    result = dict(record=str(args.record), config=str(args.config), osqp_version=osqp.__version__,
                  record_sha256=hashlib.sha256(args.record.read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  reconstruction="exact equality of all raw/scaled rows, bounds, labels and spectrum",
                  default_settings=dict(_OSQP_SETTINGS), original_replay=asdict(replay),
                  clf_q=clf_q, lp=lp, certificate=certificate,
                  comparisons=[compare(qp, eps, polish, args.repetitions)
                               for polish in (False, True) for eps in (1e-5, 1e-7, 1e-8)])
    # Save complete replay data, including P/q supplied by the unchanged builder.
    payload = dict(record, P=qp.P, q=qp.q, lower_bounds=["-inf"]*len(qp.b))
    (args.out / "reconstructed_qp.json").write_text(json.dumps(payload, indent=2)+"\n")
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    print("eps polish iterations max_raw max_normalized objective osqp_total_us python_total_us")
    for r in result["comparisons"]:
        print(r["eps_abs"], r["polishing"], r["iterations"], r["max_raw_residual"],
              r["max_normalized_residual"], r["objective"],
              r["times_us"]["osqp_total"]["median"], r["times_us"]["python_setup_solve"]["median"])


if __name__ == "__main__":
    main()
