"""Obstacle-active toy postprocessing: exact active sets, rank/LICQ, switching certificates, KKT signs.

Reads a trusted local run of ``diagnostics.run_toy_example``; it never integrates or alters
the controller and never resets or symmetrizes any variable. For EVERY recorded local QP:

* the repository rows are rebuilt (``CertModel``/``AugmentedRows.local_qp``) at the recorded
  position and the recorded allocation z (``auxiliary_monitor.csv.gz``, every step; checked
  against the full fast snapshots) and verified against the streamed raw residuals;
* the same QP is solved exactly in R^2 (``analysis.toy_certificates.exact_min_norm_qp``):
  exact active set, KKT multipliers (NNLS on the active rows), LICQ of the complete active set;
* the switching certificate (``switching_certificate``: I={CLF}, else I={CLF, violated
  obstacle}, eta=0) is evaluated with its rank, box and omitted-row checks; the KKT sign check is
  reported separately and compared with the exact optimizer and the applied OSQP control;
* the fixed selections {CLF}, {CLF, obs0}, {CLF, obs1} are also evaluated everywhere;
* every row's signed raw and normalized residual at the applied control is summarized.

Finite floating-point checks at sampled states. They do not prove rank, LICQ, feasibility or
symmetry in continuous time. A failed certificate is not QP infeasibility (see the LP margin).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
from scipy.optimize import nnls

from analysis.analyze_toy_examples import _json_safe, auxiliary_values, read_config, snapshot_map, trajectory_frames
from analysis.toy_certificates import PASS, exact_min_norm_qp, selected_certificate, switching_certificate
from diagnostics.certificate import CertModel
from diagnostics.feasibility import Tolerances, local_feasibility

Z_FIELDS = ["z_pair_0", "z_pair_1", "z_c_0", "z_c_1", "z_clf_0", "z_clf_1"]
DY_FIELDS = ["dy_pair", "dy_c", "dy_clf"]
SHORT = ["pair", "obs0", "obs1", "conn", "clf", "box+x", "box-x", "box+y", "box-y"]
CERT = ["pass", "fails_box", "fails_omitted_row", "rank_deficient_selection", "unresolved_nonfinite",
        "unresolved_clf_underflow"]
KKT = ["optimal", "feasible_not_optimal", "none"]
RULE = ["clf_only", "clf_plus_obstacle", "other"]
KKT_TOL = 1e-12          # normalized multipliers >= -KKT_TOL count as nonnegative (reported separately)
ANALYTIC_ENTRY = 92.93465710643433  # 25(2-50/183+log(183/25)); q(t) is obstacle independent (see analysis note)


def _code(table, value):
    return table.index(value) if value in table else len(table) - 1


_MODEL = None


def _init_worker(config_path):
    global _MODEL
    _MODEL = CertModel(read_config(Path(config_path)))


def _p_vector(rows, z):
    p = np.zeros(rows.n)
    p[rows.izp[(0, 1)]], p[rows.izp[(1, 0)]] = z[0], z[1]
    p[rows.izc[0]], p[rows.izc[1]] = z[2], z[3]
    p[rows.izl[0]], p[rows.izl[1]] = z[4], z[5]
    return p


def _process_chunk(args):
    steps, X, Z, U, G_rec, act_tol, osqp_act_tol, cert_tol = args
    model = _MODEL
    u_max = model.cfg.controller.u_max
    obstacles = [(np.asarray(o.center, float), float(o.radius)) for o in model.env.obstacles]
    n, R = len(steps), 9
    f = lambda *shape, v=np.nan, dt=float: np.full((n, 2, *shape), v, dtype=dt)
    out = dict(recon_diff=f(), u_exact=f(2), du=f(), exact_feasible=f(v=False, dt=bool),
               active=f(R, v=False, dt=bool), weak=f(R, v=False, dt=bool), lam=f(R, v=0.0),
               osqp_active=f(R, v=False, dt=bool), n_active=f(v=0, dt=int), rank=f(v=0, dt=int),
               smin_act_norm=f(), smin_act_raw=f(), licq=f(v=False, dt=bool), kkt_res=f(),
               sel_sv_raw=f(2, 2), sel_sv_norm=f(2, 2), sin_theta=f(2), phi=f(2), H=f(2),
               clf_grad_norm=f(), q=f(),
               fixed_cert=f(3, v=-1, dt=int), fixed_kkt=f(3, v=-1, dt=int),
               sw_rule=f(v=-1, dt=int), sw_status=f(v=-1, dt=int), sw_kkt=f(v=-1, dt=int), sw_near=f(v=-1, dt=int),
               sw_lam=f(2), sw_smin_norm=f(), sw_smin_raw=f(), sw_omitted=f(), sw_box=f(), sw_selres=f(),
               sw_u=f(2), sw_minus_exact=f(), sw_minus_osqp=f(), labels=None)
    for m, k in enumerate(steps):
        rows = model.rows(X[m])
        fs = rows.from_vec(_p_vector(rows, Z[m]), np.zeros(len(rows.b)))
        for i in range(2):
            qp = rows.local_qp(i, fs)
            A, b = np.asarray(qp.A_raw, float), np.asarray(qp.b_raw, float)
            if A.shape[0] != R:
                raise ValueError(f"Unexpected row count {A.shape[0]} at step {k}")
            if out["labels"] is None and i == 0:
                out["labels"] = list(qp.row_labels)
            short = [l.split("(")[0] for l in qp.row_labels]
            k_clf, k_obs0 = short.index("clf"), short.index("obstacle")
            nrm = np.hypot(A[:, 0], A[:, 1])
            u = U[m, i]
            g = A @ u - b
            out["recon_diff"][m, i] = float(np.max(np.abs(g - G_rec[m, i])) / max(1.0, np.max(np.abs(G_rec[m, i]))))
            gn = np.divide(g, nrm, out=g.copy(), where=nrm > 0)
            out["osqp_active"][m, i] = (gn >= -osqp_act_tol) & (nrm > 0)
            q = rows.q[i]
            out["q"][m, i], out["clf_grad_norm"][m, i] = q, nrm[k_clf]
            ue = exact_min_norm_qp(A, b)
            if ue is not None:
                out["exact_feasible"][m, i] = True
                out["u_exact"][m, i] = ue
                out["du"][m, i] = float(np.max(np.abs(ue - u)))
                ge = A @ ue - b
                gen = np.divide(ge, nrm, out=ge.copy(), where=nrm > 0)
                act = (np.abs(gen) <= act_tol) & (nrm > 0)
                S = np.flatnonzero(act)
                out["active"][m, i], out["n_active"][m, i] = act, len(S)
                if len(S):
                    An = A[S] / nrm[S, None]
                    lam, res = nnls(An.T, -ue)
                    out["lam"][m, i, S], out["kkt_res"][m, i] = lam, res
                    out["weak"][m, i, S] = lam <= KKT_TOL
                    svn = np.linalg.svd(An, compute_uv=False)
                    rank = int(np.sum(svn > 1e-10 * max(1.0, svn[0])))
                    out["rank"][m, i], out["licq"][m, i] = rank, rank == len(S)
                    out["smin_act_norm"][m, i] = svn[-1] if len(S) <= 2 else 0.0
                    out["smin_act_raw"][m, i] = np.linalg.svd(A[S], compute_uv=False)[-1] if len(S) <= 2 else 0.0
                else:
                    out["licq"][m, i], out["kkt_res"][m, i] = True, float(np.hypot(*ue))
            # fixed selections: {CLF}, {CLF, obs0}, {CLF, obs1}
            for c, sel in enumerate(([k_clf], [k_clf, k_obs0], [k_clf, k_obs0 + 1])):
                eta = [max(float(b[k_clf]), 0.0)] if len(sel) == 1 else None  # (-ell)_+ with ell=-b_raw
                r = selected_certificate(A, b, sel, u_max, eta=eta, tol=cert_tol, kkt_tol=KKT_TOL)
                out["fixed_cert"][m, i, c] = _code(CERT, r["status"])
                out["fixed_kkt"][m, i, c] = _code(KKT, r["kkt"] or "none")
            # switching certificate
            sw = switching_certificate(qp, q, u_max, tol=cert_tol)
            out["sw_rule"][m, i] = _code(RULE, sw["rule"])
            out["sw_status"][m, i] = _code(CERT, sw["status"])
            if sw["status"] == PASS:  # re-derive the KKT label with the reporting tolerance
                lam = np.atleast_1d(sw["lambda_normalized"])
                sw["kkt"] = "optimal" if np.all(lam >= -KKT_TOL) and np.all(
                    (np.asarray(sw["eta"]) == 0) | (np.abs(lam) <= KKT_TOL)) else "feasible_not_optimal"
            out["sw_kkt"][m, i] = _code(KKT, sw["kkt"] or "none")
            near = sw.get("near_obstacle_row")
            out["sw_near"][m, i] = -1 if near is None else near - k_obs0
            lam = dict(zip(sw["selection"], np.atleast_1d(sw["lambda_normalized"])))
            out["sw_lam"][m, i] = (lam.get(k_clf, np.nan), lam.get(near, np.nan) if near is not None else np.nan)
            out["sw_smin_norm"][m, i], out["sw_smin_raw"][m, i] = sw["sigma_min_normalized"], sw["sigma_min_raw"]
            out["sw_omitted"][m, i], out["sw_box"][m, i] = sw["min_omitted_slack"], sw["box_slack"]
            out["sw_selres"][m, i], out["sw_u"][m, i] = sw["max_selected_abs_residual"], sw["u"]
            if ue is not None and np.all(np.isfinite(sw["u"])):
                out["sw_minus_exact"][m, i] = float(np.max(np.abs(sw["u"] - ue)))
            out["sw_minus_osqp"][m, i] = float(np.max(np.abs(sw["u"] - u)))
            # selected-matrix geometry for both obstacles
            for ko, (s, r) in enumerate(obstacles):
                Asel = A[[k_clf, k_obs0 + ko]]
                out["sel_sv_raw"][m, i, ko] = np.linalg.svd(Asel, compute_uv=False)
                Aseln = Asel / np.hypot(Asel[:, 0], Asel[:, 1])[:, None]
                out["sel_sv_norm"][m, i, ko] = np.linalg.svd(Aseln, compute_uv=False)
                out["sin_theta"][m, i, ko] = abs(Aseln[0, 0] * Aseln[1, 1] - Aseln[0, 1] * Aseln[1, 0])
                e = X[m, i] - s
                sh = s / np.linalg.norm(s)
                out["phi"][m, i, ko] = math.degrees(math.atan2(sh[0] * e[1] - sh[1] * e[0], sh @ e))
                out["H"][m, i, ko] = e @ e - r * r
    return out


def _intervals(mask, dt):
    """[start, end, count] of maximal runs of True (step-sampled times)."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [(float(a * dt), float(e * dt), int(e - a + 1)) for a, e in zip(starts, ends)]


def _f_inverse(target, lo=1e-12, hi=1e3):
    """q with F(q)=1/q-log(q)=target (F strictly decreasing), vectorized bisection."""
    lo, hi = np.full_like(target, lo), np.full_like(target, hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        above = (1 / mid - np.log(mid)) > target
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return 0.5 * (lo + hi)


def _counts(table, codes):
    return {table[c] if 0 <= c < len(table) else "n/a": int(v) for c, v in zip(*np.unique(codes, return_counts=True))}


def _row_stats(G, GN, mask, t):
    out = {}
    for j, name in enumerate(SHORT):
        g, gn = G[:, :, j][mask], GN[:, :, j][mask]
        if g.size == 0:
            continue
        kk = np.unravel_index(np.nanargmax(np.where(mask, GN[:, :, j], -np.inf)), mask.shape)
        out[name] = dict(max_raw=float(np.nanmax(g)), max_normalized=float(np.nanmax(gn)),
                         min_normalized=float(np.nanmin(gn)), positive_count=int(np.sum(g > 0)),
                         normalized_above_alert_1e6=int(np.sum(gn > 1e-6)), records=int(g.size),
                         argmax=dict(t=float(t[kk[0]]), agent=int(kk[1])))
    return out


def analyze(run_dir: Path, out_dir: Path | None = None, *, act_tol=1e-10, osqp_act_tol=1e-7, cert_tol=1e-9,
            workers=4, plots=True, proof: Path | None = None):
    started = time.perf_counter()
    run_dir = run_dir.resolve()
    source = json.loads((run_dir / "summary.json").read_text())
    pilot = json.loads((run_dir / "pilot_runner.json").read_text())
    config_path = Path(pilot["config"]).resolve()
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if config_hash != pilot["config_sha256"]:
        raise ValueError("Configuration changed since the run")
    cfg = read_config(config_path)
    dt, completed = cfg.simulation.dt, int(source["steps_completed"])
    out = (out_dir or run_dir / "obstacle_analysis").resolve()
    out.mkdir(parents=True, exist_ok=False)
    x = np.empty((completed + 1, 2, 2))
    count = 0
    for k, frame in enumerate(trajectory_frames(run_dir / "trajectories.json")):
        x[k] = frame
        count += 1
    if count != completed + 1:
        raise ValueError("Missing physical frames")
    with np.load(run_dir / "arrays.npz", allow_pickle=False) as data:
        lam2 = data["lambda2"]
    mon = {key: [] for key in ["step", "physical_reflection_error", "w_reflection_error",
                               "other_dual_reflection_error", *Z_FIELDS, *DY_FIELDS]}
    with gzip.open(run_dir / "auxiliary_monitor.csv.gz", "rt") as fh:
        for row in csv.DictReader(fh):
            for key in mon:
                mon[key].append(float(row[key]))
    mon = {key: np.asarray(v) for key, v in mon.items()}
    if not np.array_equal(mon["step"], np.arange(completed + 1)):
        raise ValueError("Auxiliary monitor must contain every step 0..completed")
    Zm = np.stack([mon[f] for f in Z_FIELDS], axis=1)
    with (run_dir / "fast_snapshots.pkl").open("rb") as fh:
        saved = pickle.load(fh)  # trusted local run
    snapshots = snapshot_map(saved, completed)
    for k, fs in snapshots.items():
        np.testing.assert_array_equal(auxiliary_values(fs)[0], Zm[k])
    nq = completed + 1
    U = np.full((nq, 2, 2), np.nan)
    sstar = np.full((nq, 2), np.nan)
    status = np.empty((nq, 2), object)
    klass = np.empty((nq, 2), object)
    binding = np.empty((nq, 2), object)
    with gzip.open(run_dir / "qp_log.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            k, i = int(r["step"]), int(r["agent"])
            U[k, i] = float(r["u_x"]), float(r["u_y"])
            sstar[k, i] = float(r["s_star"])
            status[k, i], klass[k, i], binding[k, i] = r["solver_status"], r["class"], r["binding_rows"]
    G, GN = np.full((nq, 2, 9), np.nan), np.full((nq, 2, 9), np.nan)
    with gzip.open(run_dir / "raw_rows.csv.gz", "rt") as fh:
        cnt = Counter()
        for r in csv.DictReader(fh):
            k, i = int(r["step"]), int(r["agent"])
            G[k, i, cnt[(k, i)]] = float(r["raw_residual"])
            GN[k, i, cnt[(k, i)]] = float(r["normalized_residual"])
            cnt[(k, i)] += 1
    steps = np.flatnonzero(np.all(np.isfinite(U[:, :, 0]), axis=1))
    if not np.array_equal(steps, np.arange(len(steps))):
        raise ValueError("QP log steps are not contiguous")
    nq = len(steps)
    U, sstar, G, GN, status, klass, binding = (a[:nq] for a in (U, sstar, G, GN, status, klass, binding))
    chunks = np.array_split(steps, max(1, workers * 8))
    jobs = [(c, x[c], Zm[c], U[c], G[c], act_tol, osqp_act_tol, cert_tol) for c in chunks if len(c)]
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(config_path),)) as ex:
        parts = list(ex.map(_process_chunk, jobs))
    res = {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key != "labels"}
    labels0 = parts[0]["labels"]
    t = steps * dt
    obs = [(np.asarray(o["center"], float), float(o["radius"])) for o in cfg.obstacles.obstacles]
    lp_margin = -sstar
    feasible_lp = sstar < -1e-6
    summary = dict(model="submitted model; delta_c absent; obstacle-active symmetric example",
                   config_path=str(config_path), config_sha256=config_hash, run_dir=str(run_dir),
                   steps_completed=completed, simulated_seconds=completed * dt, qp_records=int(2 * nq),
                   labels=labels0, short_labels=SHORT,
                   tolerances=dict(exact_active_normalized=act_tol, osqp_active_normalized=osqp_act_tol,
                                   certificate=cert_tol, kkt_multiplier=KKT_TOL, rank_relative=1e-10),
                   solver_status_counts=dict(Counter(status.ravel())),
                   recorder_class_counts=dict(Counter(klass.ravel())),
                   max_row_reconstruction_difference=float(np.nanmax(res["recon_diff"])),
                   exact_qp_feasible_all=bool(res["exact_feasible"].all()),
                   max_osqp_minus_exact_control_inf=float(np.nanmax(res["du"])),
                   max_kkt_stationarity_residual=float(np.nanmax(res["kkt_res"])),
                   osqp_vs_exact_active_set_mismatch_qps=int(np.sum(np.any(res["osqp_active"] != res["active"], axis=2))))
    # ---------------------------------------------------------------- active sets, rank, phases
    phase = np.zeros((nq, 2), int)  # 0 before obstacle activity, 1 obstacle active, 2 after
    per_agent, transitions = [], []
    for i in range(2):
        near = i
        act = res["active"][:, i]
        on = act[:, 1 + near]
        if on.any():
            first, last = np.flatnonzero(on)[[0, -1]]
            phase[first:last + 1, i], phase[last + 1:, i] = 1, 2
        sets = ["+".join(SHORT[j] for j in np.flatnonzero(a)) or "none" for a in act]
        for m in np.flatnonzero(np.r_[False, np.array(sets[1:]) != np.array(sets[:-1])]):
            transitions.append(dict(agent=i, step=int(steps[m]), t=float(t[m]), before=sets[m - 1], after=sets[m]))
        info = dict(agent=i, active_set_counts=dict(Counter(sets)),
                    row_active_intervals={SHORT[j]: _intervals(act[:, j], dt) for j in range(9) if act[:, j].any()},
                    max_simultaneous_active=int(res["n_active"][:, i].max()),
                    qps_with_more_than_two_active=int(np.sum(res["n_active"][:, i] > 2)),
                    licq_failures=int(np.sum(~res["licq"][:, i])),
                    weakly_active_qps=int(np.sum(res["weak"][:, i].any(axis=1))),
                    far_obstacle_ever_active=bool(act[:, 2 - near].any()),
                    min_clf_gradient_norm=float(np.nanmin(res["clf_grad_norm"][:, i])),
                    min_full_active_set_singular_normalized=float(np.nanmin(res["smin_act_norm"][:, i])),
                    min_lambda_clf_normalized=float(res["lam"][act[:, 4], i, 4].min()))
        both = on & act[:, 4]
        if both.any():
            sel_raw, sel_norm = res["sel_sv_raw"][:, i, near], res["sel_sv_norm"][:, i, near]
            info.update(
                obstacle_active_qps=int(on.sum()), obstacle_active_seconds=float(on.sum() * dt),
                clf_and_obstacle_active_qps=int(both.sum()),
                other_rows_active_during_obstacle={SHORT[j]: int(np.sum(on & act[:, j])) for j in range(9)
                                                   if j not in (1 + near, 4) and np.any(on & act[:, j])},
                selected_min_singular_raw=float(sel_raw[both, 1].min()),
                selected_min_singular_raw_t=float(t[both][np.argmin(sel_raw[both, 1])]),
                selected_min_singular_normalized=float(sel_norm[both, 1].min()),
                min_angle_between_gradients_deg=float(np.degrees(np.arcsin(res["sin_theta"][both, i, near].min()))),
                phi_deg_range=[float(np.abs(res["phi"][both, i, near]).min()), float(np.abs(res["phi"][both, i, near]).max())],
                abs_phi_nondecreasing_fraction=float(np.mean(np.diff(np.abs(res["phi"][both, i, near])) >= 0)),
                min_lambda_obstacle_normalized=float(res["lam"][both, i, 1 + near].min()),
                max_lambda_obstacle_normalized=float(res["lam"][both, i, 1 + near].max()),
                min_H_obstacle=float(res["H"][on, i, near].min()))
        per_agent.append(info)
    summary["per_agent"] = per_agent
    summary["active_set_transitions"] = transitions
    # ---------------------------------------------------------------- certificates
    cert = {}
    for i in range(2):
        rule, st, kk = res["sw_rule"][:, i], res["sw_status"][:, i], res["sw_kkt"][:, i]
        passed = st == 0
        optimal = passed & (kk == 0)
        on = res["active"][:, i, 1 + i]
        rule_exact = np.where(res["n_active"][:, i] == 1, 0, np.where(on, 1, 2))
        cert[f"agent{i}"] = dict(
            rule_counts=_counts(RULE, rule), status_counts=_counts(CERT, st), kkt_counts=_counts(KKT, kk),
            rule_intervals={RULE[c]: _intervals(rule == c, dt) for c in range(2) if np.any(rule == c)},
            all_qps_certified=bool(passed.all()), all_certificates_kkt_optimal=bool(optimal.all()),
            uncertified_qps=int(np.sum(~passed)), uncertified_but_lp_feasible=int(np.sum(~passed & feasible_lp[:, i])),
            rule_matches_exact_active_set_qps=int(np.sum(rule == rule_exact)),
            rule_mismatch_qps=[dict(t=float(t[m]), rule=RULE[rule[m]], exact=RULE[rule_exact[m]])
                               for m in np.flatnonzero(rule != rule_exact)[:20]],
            near_obstacle_always_own_side=bool(np.all(res["sw_near"][rule == 1, i] == i)),
            min_selected_sigma_normalized=float(np.nanmin(res["sw_smin_norm"][:, i])),
            min_selected_sigma_raw=float(np.nanmin(res["sw_smin_raw"][:, i])),
            min_lambda_clf=float(np.nanmin(res["sw_lam"][:, i, 0])),
            min_lambda_obstacle=float(np.nanmin(res["sw_lam"][rule == 1, i, 1])) if np.any(rule == 1) else None,
            negative_multiplier_qps=int(np.sum(np.nan_to_num(res["sw_lam"][:, i], nan=1.0) < 0)),
            min_omitted_slack_normalized=float(np.nanmin(res["sw_omitted"][:, i])),
            min_omitted_slack_by_rule={RULE[c]: float(np.nanmin(res["sw_omitted"][rule == c, i])) for c in range(2)
                                       if np.any(rule == c)},
            min_box_slack=float(np.nanmin(res["sw_box"][:, i])),
            max_selected_abs_residual=float(np.nanmax(res["sw_selres"][:, i])),
            max_certificate_minus_exact_optimizer=float(np.nanmax(res["sw_minus_exact"][:, i])),
            max_certificate_minus_osqp_control=float(np.nanmax(res["sw_minus_osqp"][:, i])),
            fixed_selection_status={name: _counts(CERT, res["fixed_cert"][:, i, c])
                                    for c, name in enumerate(["clf", "clf+obs0", "clf+obs1"])},
            clf_only_fails_while_lp_feasible=int(np.sum((res["fixed_cert"][:, i, 0] != 0) & feasible_lp[:, i])),
            clf_only_fails_only_where_obstacle_active=bool(np.array_equal(res["fixed_cert"][:, i, 0] != 0, on)))
    summary["certificates"] = cert
    # ---------------------------------------------------------------- feasibility LP and residuals
    snap_steps = [k for k in snapshots if k < nq]
    lp_diff = 0.0
    model = CertModel(cfg)
    for k in snap_steps:
        rows = model.rows(x[k])
        for i in range(2):
            qp = rows.local_qp(i, snapshots[k])
            lp = local_feasibility(np.asarray(qp.A_raw), np.asarray(qp.b_raw), list(qp.row_labels),
                                   cfg.controller.u_max, Tolerances())
            lp_diff = max(lp_diff, abs(lp["s_star"] - sstar[k, i]))
    am = np.unravel_index(np.nanargmin(lp_margin), lp_margin.shape)
    summary["feasibility"] = dict(
        lp_feasible_qps=int(feasible_lp.sum()), lp_not_strictly_feasible_qps=int(np.sum(~feasible_lp)),
        min_lp_margin=float(lp_margin[am]), min_lp_margin_at=dict(t=float(t[am[0]]), agent=int(am[1]), binding=binding[am]),
        min_lp_margin_by_phase={name: float(np.nanmin(lp_margin[phase == p])) for p, name in
                                enumerate(["before_obstacle", "obstacle_active", "after_obstacle"]) if np.any(phase == p)},
        final_lp_margin=lp_margin[-1].tolist(),
        snapshot_lp_recomputations=2 * len(snap_steps), max_snapshot_lp_difference=float(lp_diff))
    summary["residuals_at_applied_control"] = dict(
        all=_row_stats(G, GN, np.ones((nq, 2), bool), t),
        by_phase={name: _row_stats(G, GN, phase == p, t) for p, name in
                  enumerate(["before_obstacle", "obstacle_active", "after_obstacle"]) if np.any(phase == p)},
        convention="g = A_raw u - b_raw at the applied OSQP control; positive = violation; normalized by ||a||")
    # ---------------------------------------------------------------- auxiliary symmetry
    def last_nonzero(v):
        nz = np.flatnonzero(v)
        return None if not len(nz) else float(nz[-1] * dt)
    summary["auxiliary"] = dict(
        scope=f"every physical step (monitor) incl. final state; snapshots every {saved['every']} steps",
        max_abs_z={f: float(np.max(np.abs(mon[f]))) for f in Z_FIELDS},
        z_first_nonzero_t={f: (float(np.flatnonzero(mon[f])[0] * dt) if np.any(mon[f]) else None) for f in Z_FIELDS},
        z_last_nonzero_t={f: last_nonzero(mon[f]) for f in Z_FIELDS},
        z_final={f: float(mon[f][-1]) for f in Z_FIELDS},
        max_abs_clf_mismatch_sum=float(np.max(np.abs(mon["z_clf_0"] + mon["z_clf_1"]))),
        max_abs_shared_dual_difference={f: float(np.max(np.abs(mon[f]))) for f in DY_FIELDS},
        max_obstacle_and_actuator_dual_reflection_difference=float(np.max(mon["other_dual_reflection_error"])),
        max_w_reflection_error=float(np.max(mon["w_reflection_error"])),
        max_physical_reflection_error=float(np.max(mon["physical_reflection_error"])))
    yobs = np.array([[fs[0].y_obs[0], fs[0].y_obs[1], fs[1].y_obs[0], fs[1].y_obs[1]] for fs in snapshots.values()])
    yu = np.array([list(fs[0].y_u) + list(fs[1].y_u) for fs in snapshots.values()])
    ysh = np.array([[fs[0].y_clf, fs[1].y_clf, fs[0].y_c, fs[1].y_c, fs[0].y_pair[1].self_component,
                     fs[1].y_pair[0].self_component] for fs in snapshots.values()])
    snap_t = np.array(list(snapshots)) * dt
    summary["auxiliary"]["snapshot_dual_magnitudes"] = dict(
        max_y_obs_near=float(max(yobs[:, 0].max(), yobs[:, 3].max())), max_y_obs_far=float(max(yobs[:, 1].max(), yobs[:, 2].max())),
        max_y_actuator=float(np.abs(yu).max()), max_y_clf=float(ysh[:, :2].max()), max_y_conn=float(ysh[:, 2:4].max()),
        max_y_pair=float(ysh[:, 4:].max()), final_y_clf=ysh[-1, :2].tolist(), final_y_obs_near=[yobs[-1, 0], yobs[-1, 3]])
    # ---------------------------------------------------------------- geometry and target
    sep = np.hypot(*(x[:, 0] - x[:, 1]).T)
    clear = np.stack([np.hypot(*(x[:, i] - s).T) - r for i in range(2) for s, r in obs], axis=1)
    dev0 = (x[:, 0, 1] + x[:, 0, 0] / 5) / math.hypot(1, 1 / 5)
    tt = np.arange(completed + 1) * dt
    q0 = float(x[0, 0] @ x[0, 0] - 0.5)
    q_ref = _f_inverse(1 / q0 - math.log(q0) + cfg.controller.clf_rate * tt)
    level = np.einsum("tni,tni->tn", x, x)
    inside = level <= 1.0
    entry = [float(np.argmax(inside[:, i]) * dt) if inside[:, i].any() else None for i in range(2)]
    vel = np.diff(x[:, 0], axis=0)
    heading = np.degrees(np.unwrap(np.arctan2(vel[:, 1], vel[:, 0])))
    summary["geometry"] = dict(
        min_separation=float(sep.min()), min_surface_clearance=dict(zip(["a0-obs0", "a0-obs1", "a1-obs0", "a1-obs1"],
                                                                       clear.min(axis=0).tolist())),
        min_weighted_lambda2=float(lam2.min()), max_applied_input_inf=float(np.nanmax(np.abs(U))),
        max_applied_input_l2=float(np.nanmax(np.hypot(U[..., 0], U[..., 1]))),
        max_outward_deviation_from_unobstructed_ray=float(dev0.max()),
        heading_range_deg_agent0=[float(heading.min()), float(heading.max())],
        final_polar_angle_deg=[float(np.degrees(np.arctan2(abs(x[-1, i, 1]), -x[-1, i, 0]))) for i in range(2)],
        max_abs_q_minus_closed_form=float(np.max(np.abs(level - 0.5 - q_ref[:, None]))),
        final_positions=x[-1].tolist(), final_level=level[-1].tolist())
    summary["target"] = dict(
        first_inside_time=entry, analytic_entry_time=ANALYTIC_ENTRY,
        first_inside_minus_analytic=[None if e is None else e - ANALYTIC_ENTRY for e in entry],
        remain_inside_after_entry=[None if e is None else bool(inside[int(round(e / dt)):, i].all()) for i, e in enumerate(entry)],
        level_at_last_outside_and_first_inside=[None if e is None else [float(level[int(round(e / dt)) - 1, i] - 1),
                                                                         float(level[int(round(e / dt)), i] - 1)]
                                                for i, e in enumerate(entry)])
    if proof is not None:
        pr = json.loads(Path(proof).read_text())
        obs_t = {}
        for i in range(2):
            on = np.flatnonzero(res["active"][:, i, 1 + i])
            obs_t[i] = (float(t[on[0]]), float(t[on[-1] + 1]) if on[-1] + 1 < nq else None) if len(on) else (None, None)
        summary["proof_comparison"] = dict(
            proof_file=str(Path(proof).resolve()), activation_time_enclosure=pr["activation"]["t_interval"],
            exit_time_enclosure=pr["exit"]["t_interval"],
            observed_first_obstacle_active_step_time=[obs_t[i][0] for i in range(2)],
            observed_first_post_obstacle_step_time=[obs_t[i][1] for i in range(2)],
            note="Observed times are Euler/OSQP step times (resolution dt=1e-3 s); the enclosures are for the exact flow.")
    summary["elapsed_s"] = time.perf_counter() - started
    summary["scope"] = ("Finite sampled floating-point evidence at every recorded QP. Rank/LICQ at samples is not a "
                        "continuous-time proof; LP feasibility does not certify the applied input; certificate failure "
                        "is not infeasibility; 'kkt=optimal' identifies the certificate with the exact QP minimizer only "
                        "up to floating-point tolerance.")
    (out / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n")
    np.savez_compressed(out / "per_qp.npz", t=t, steps=steps, u_osqp=U, lp_margin=lp_margin, raw_residual=G,
                        normalized_residual=GN, lambda2=lam2[:nq], positions=x, monitor_z=Zm, snapshot_t=snap_t,
                        y_obs=yobs, y_u=yu, y_shared=ysh, separation=sep, clearance=clear, q_reference=q_ref,
                        phase=phase, **res)
    if plots:
        _plots(out, t, res, lp_margin, mon, tt, snap_t, yobs, clear, GN, q_ref, level, phase)
    return summary


def _plots(out, t, res, lp_margin, mon, tt, snap_t, yobs, clear, GN, q_ref, level, phase):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dt = t[1] - t[0]
    fig, axes = plt.subplots(5, 2, figsize=(13, 17), constrained_layout=True)
    ax = axes.ravel()
    for i, off in ((0, 0.12), (1, -0.12)):
        for j in range(9):
            iv = _intervals(res["active"][:, i, j], dt)
            if iv:
                ax[0].broken_barh([(a, b - a + dt) for a, b, _ in iv], (j + off - 0.1, 0.2), color=f"C{i}",
                                  label=f"agent {i}" if j == 4 else None)
    ax[0].set_yticks(range(9), SHORT); ax[0].set_title("Exact local-QP active rows"); ax[0].legend(loc="upper right")
    for i in range(2):
        on = res["active"][:, i, 1 + i]
        ax[1].semilogy(t[on], res["sel_sv_norm"][on, i, i, 1], ".", ms=1, color=f"C{i}",
                       label=f"agent {i}: [clf; obs{i}] normalized (obstacle active)")
        ax[1].semilogy(t[on], res["sel_sv_raw"][on, i, i, 1], ".", ms=1, color=f"C{i + 2}", label=f"agent {i}: raw")
        ax[1].semilogy(t, res["clf_grad_norm"][:, i], "--", lw=0.8, color=f"C{i + 4}", label=f"agent {i}: ||grad W||")
    ax[1].set_title("Selected-row singular values / CLF gradient norm"); ax[1].legend(fontsize=7)
    for i in range(2):
        ax[2].plot(t, res["lam"][:, i, 4], color=f"C{i}", label=f"exact lambda clf, agent {i}")
        ax[2].plot(t, res["lam"][:, i, 1 + i], "--", color=f"C{i + 2}", label=f"exact lambda obs{i}, agent {i}")
    ax[2].set_title("Exact KKT multipliers (normalized rows)"); ax[2].legend(fontsize=7)
    for i in range(2):
        ax[3].plot(t, res["sw_rule"][:, i] + 0.05 * i, color=f"C{i}", label=f"rule (0 CLF, 1 CLF+obs), agent {i}")
        ok = (res["sw_status"][:, i] == 0) & (res["sw_kkt"][:, i] == 0)
        ax[3].plot(t, np.where(ok, 2.0, 1.6) + 0.05 * i, color=f"C{i + 2}", label=f"pass & KKT optimal (2) / not (1.6), agent {i}")
    ax[3].set_title("Switching certificate"); ax[3].legend(fontsize=7)
    for j, name in enumerate(SHORT):
        v = np.nanmax(GN[:, :, j], axis=1)
        ax[4].plot(t, v, lw=0.8, label=name)
    ax[4].set_yscale("symlog", linthresh=1e-10); ax[4].set_title("Max signed normalized residual at applied control")
    ax[4].legend(fontsize=6, ncol=3)
    ax[5].plot(t, np.min(lp_margin, axis=1), label="min LP margin m=-s*")
    b5 = ax[5].twinx()
    b5.semilogy(t, np.maximum(np.max(res["du"], axis=1), 1e-20), color="C3", lw=0.5, label="|u_OSQP - u_exact|inf")
    ax[5].set_title("Independent LP margin; OSQP vs exact control"); ax[5].legend(loc="upper left", fontsize=7)
    b5.legend(loc="lower right", fontsize=7)
    for c in range(clear.shape[1]):
        ax[6].semilogy(tt, np.maximum(clear[:, c], 1e-16), label=["a0-obs0", "a0-obs1", "a1-obs0", "a1-obs1"][c])
    ax[6].set_title("Obstacle surface clearance"); ax[6].legend(fontsize=7)
    for f in Z_FIELDS + DY_FIELDS + ["other_dual_reflection_error", "w_reflection_error", "physical_reflection_error"]:
        v = np.abs(mon[f])
        if v.any():
            ax[7].semilogy(tt, np.where(v > 0, v, np.nan), lw=0.8, label=f)
    ax[7].set_title("|z|, dual differences, reflection errors (exact zeros not drawn)"); ax[7].legend(fontsize=6)
    ax[8].plot(snap_t, yobs[:, 0], label="y_obs agent0 obs0"); ax[8].plot(snap_t, yobs[:, 3], "--", label="y_obs agent1 obs1")
    ax[8].plot(snap_t, yobs[:, 1], ":", label="y_obs agent0 obs1"); ax[8].set_title("Obstacle duals (snapshots)")
    ax[8].legend(fontsize=7)
    ax[9].plot(tt, level[:, 0] - 1, label="||x_0||^2 - 1 (outer target: <= 0)")
    ax[9].axhline(0, color="k", lw=0.6)
    b9 = ax[9].twinx()
    b9.plot(tt, level[:, 0] - 0.5 - q_ref, color="C3", lw=0.8, label="q - q_closed_form")
    ax[9].set_title("Target level; deviation from obstacle-independent q(t)"); ax[9].legend(loc="upper right", fontsize=7)
    b9.legend(loc="center right", fontsize=7)
    for a in ax:
        a.set_xlabel("t [s]"); a.grid(alpha=0.25)
    fig.savefig(out / "obstacle_active_diagnostics.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--proof", type=Path, help="optional interval-proof JSON to compare transition times")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    summary = analyze(args.run, args.out, workers=args.workers, plots=not args.no_plots, proof=args.proof)
    keep = ("solver_status_counts", "exact_qp_feasible_all", "max_osqp_minus_exact_control_inf", "per_agent",
            "certificates", "feasibility", "auxiliary", "geometry", "target", "proof_comparison")
    print(json.dumps(_json_safe({k: summary[k] for k in keep if k in summary}), indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
