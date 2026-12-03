"""Postprocess trusted local toy runs; never integrate or alter the controller.

Supports sparse snapshots: snapshot j belongs to QP step j * every.
Certificates are evaluated only at those actual recorded allocations. CSVs are
streamed; plots use compact arrays and bounded-size reductions. Snapshots match x_k,
before the fast substeps and physical Euler update. A final failed/unapplied
QP is retained and labelled. Pickles must only come from trusted local runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import itertools
import re
import resource
import sys
import time
from contextlib import ExitStack

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from config import (AgentsConfig, Config, ControllerConfig, FastDynamicsConfig,
                    ObstaclesConfig, SimulationConfig, TargetConfig)
from diagnostics.certificate import CertModel
from diagnostics.feasibility import Tolerances, local_feasibility, row_group
from diagnostics.plot_feasibility import plot_run
from analysis.toy_certificates import switching_certificate
from utils.run_dirs import prepare_explicit_dir
from visualization.plotter import plot_trajectories


def read_config(path: Path) -> Config:
    """Read already validated manual toy inputs without writing init records."""
    d = yaml.safe_load(path.read_text())
    cfg = Config(**{name: cls(**d[name]) for name, cls in (
        ("simulation", SimulationConfig), ("agents", AgentsConfig),
        ("obstacles", ObstaclesConfig), ("target", TargetConfig),
        ("controller", ControllerConfig), ("fast_dynamics", FastDynamicsConfig))})
    if cfg.agents.num_agents != 2 or cfg.agents.init_mode != "manual":
        raise ValueError("This analyzer requires a manual two-agent configuration")
    return cfg


def raw_residuals(qp, u):
    """Signed, unscaled g = A_raw u - b_raw; positive means violation."""
    return np.asarray(qp.A_raw) @ np.asarray(u) - np.asarray(qp.b_raw)


def normalized_residuals(qp, residual):
    norms = np.hypot(*np.asarray(qp.A_raw).T)
    # Keep constant rows in raw units; never divide them by an arbitrary floor.
    return np.divide(residual, norms, out=np.array(residual, copy=True), where=norms > 0)


def proposition_p(qp, q: float, u_max: float, tolerance: float = 1e-9):
    """P with I={CLF}, eta=(-ell_CLF)+, at the ACTUAL recorded allocation.

    Apply the unchanged algebraic proposition to submitted-model rows (delta_c
    absent). Scale before division to avoid squaring a vanishing CLF gradient.
    These are floating-point checks, not rigorous interval certificates.
    """
    k = next(k for k, label in enumerate(qp.row_labels) if label.startswith("clf("))
    a = np.asarray(qp.A_raw[k], float)
    beta = -float(qp.b_raw[k])  # ell = Bz+b, whereas the repository stores A u <= b_raw
    scale = float(np.max(np.abs(a)))
    result = {"gradient_norm": float(np.hypot(*a)), "beta": beta,
              "selected_slack": max(-beta, 0.0), "selection": "clf"}
    if not np.isfinite(scale) or not np.isfinite(beta):
        u = np.full(2, np.nan)
        status = "unresolved_nonfinite"
    elif scale == 0 and q > 0:
        # In these examples q>0 implies a nonzero exact CLF gradient. Do not
        # turn floating underflow into a proof that the exact row is inactive.
        u = np.full(2, np.nan)
        status = "unresolved_clf_underflow"
    else:
        if scale == 0:
            u = np.zeros(2)
            result["selection"] = "empty"
        else:
            direction = a / scale
            with np.errstate(over="ignore", invalid="ignore"):
                u = -direction * ((max(beta, 0.0) / scale) / (direction @ direction))
        g = raw_residuals(qp, u)
        gn = normalized_residuals(qp, g)
        constant = np.hypot(*np.asarray(qp.A_raw).T) == 0
        # Constant rows must be sign tested: a tiny positive constant is not
        # dismissed as a small control-space residual.
        passed = (np.all(np.isfinite(u)) and np.max(np.abs(u)) <= u_max + tolerance
                  and np.all(g[constant] <= 0) and np.all(gn[~constant] <= tolerance))
        status = "pass_with_tolerance" if passed else "fails_selected_certificate"
    result.update(status=status, u=u, residual=raw_residuals(qp, u))
    return result


def auxiliary_values(fs):
    """Canonical z coordinates and all dual reflection differences; no resets."""
    a, b = fs[0], fs[1]
    z = [a.z_pair[1].self_component, b.z_pair[0].self_component,
         a.z_c, b.z_c, a.z_clf, b.z_clf]
    dy = [a.y_pair[1].self_component - b.y_pair[0].self_component,
          a.y_c - b.y_c, a.y_clf - b.y_clf]
    # FastState actuator order is [+x,+y,-x,-y], unlike local QP row order.
    other = [*(np.asarray(a.y_obs) - np.asarray(b.y_obs)[::-1]),
             *(np.asarray(a.y_u) - np.asarray(b.y_u)[[0, 3, 2, 1]])]
    werr = np.asarray(a.w) - np.asarray(b.w) * [1, -1]
    return np.asarray(z), np.asarray(dy), np.asarray(other), werr


class ResidualStats:
    """All observations count, including tiny positives and nonfinite values."""
    def __init__(self, alert=1e-6):
        self.alert = alert
        self.count = self.positive = self.alerts = self.nonfinite = 0
        self.maximum = -np.inf
        self.location = None

    def add(self, value, location=None):
        self.count += 1
        if not np.isfinite(value):
            self.nonfinite += 1
            return
        self.positive += int(value > 0)
        self.alerts += int(self.alert is not None and value > self.alert)
        if value > self.maximum:
            self.maximum, self.location = float(value), location

    def result(self):
        return dict(count=self.count, positive_count=self.positive, alerts=self.alerts if self.alert is not None else None,
                    alert_threshold=self.alert,
                    nonfinite_count=self.nonfinite, maximum=self.maximum, location=self.location)


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return str(value)
    return value


def trajectory_frames(path, chunk_size=65536):
    """Stream the trajectory array of the existing JSON format, one frame at a time.

    Each frame is a complete nested array, so partial numeric tokens cannot be
    accepted by raw_decode. No large control/history dictionaries are decoded.
    """
    with Path(path).open() as f:
        buf = ""
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                raise ValueError("Missing trajectories array")
            buf += chunk
            match = re.search(r'"trajectories"\s*:\s*\[', buf)
            if match:
                buf = buf[match.end():]
                break
            if len(buf) > max(2*chunk_size, 1048576):
                raise ValueError("Unexpected trajectory JSON header")
        decoder = json.JSONDecoder()
        while True:
            buf = buf.lstrip(" \n\r\t,")
            if buf.startswith("]"):
                return
            try:
                value, end = decoder.raw_decode(buf)
                if not isinstance(value, list):
                    raise ValueError("Trajectory frame is not an array")
                buf = buf[end:]
                yield value
            except json.JSONDecodeError:
                chunk = f.read(chunk_size)
                if not chunk:
                    raise ValueError("Truncated trajectory array") from None
                buf += chunk


def snapshot_map(saved, steps_completed):
    every = saved.get("every")
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError("Invalid snapshot interval")
    expected = steps_completed // every + 1
    if len(saved["snaps"]) != expected:
        raise ValueError(f"Misaligned snapshots: expected {expected}, got {len(saved['snaps'])}")
    return {j*every: fs for j, fs in enumerate(saved["snaps"])}


def _csv_writer(stack, path, fields):
    f = stack.enter_context(gzip.open(path, "wt", newline=""))
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    return writer


def _raw_groups(path, stack):
    reader = csv.DictReader(stack.enter_context(gzip.open(path, "rt")))
    for key, records in itertools.groupby(reader, lambda r: (int(r["step"]), int(r["agent"]))):
        yield key, list(records)  # at most the rows of ONE local QP


def _legacy_residuals(rows, qp, i, u, record, snapshot_available, tol):
    """Legacy sparse logs: singleton group slacks encode their signed residuals.

    Missing allocations are never substituted into a certificate. Zero-allocation
    row coefficients are used only for norms and z-independent obstacle/box rows.
    Constant redistributed rows without a logged residual remain unknown (NaN).
    """
    g = raw_residuals(qp, u)
    if not snapshot_available:
        norms = np.linalg.norm(qp.A_raw, axis=1)
        groups = [row_group(label) for label in qp.row_labels]
        for j, group in enumerate(groups):
            if group in {"pairwise", "connectivity", "clf"}:
                if groups.count(group) != 1:
                    raise ValueError("Legacy sparse reconstruction requires singleton shared rows")
                sl = float(record["slack_"+group])
                g[j] = -sl*norms[j] if norms[j] > tol.zero_row_norm else np.nan
    return g, normalized_residuals(qp, g), list(qp.row_labels)


def _switching_record(qp, sw):
    """Adapt analysis.toy_certificates.switching_certificate to the CLF-mode record fields."""
    k = next(k for k, label in enumerate(qp.row_labels) if label.startswith("clf("))
    a = np.asarray(qp.A_raw[k], float)
    sel = sw["selection"]
    lam = dict(zip(sel, np.atleast_1d(sw["lambda_normalized"]).tolist()))
    obstacle = sw.get("near_obstacle_row")
    return dict(residual=sw["residual"], u=sw["u"], selected=sel,
                status=f"{sw['rule']}:{sw['status']}" + (f":{sw['kkt']}" if sw["kkt"] else ""),
                selection=sw["rule"], gradient_norm=float(np.hypot(*a)), beta=-float(qp.b_raw[k]),
                selected_slack=float(sw["eta"][0]) if sel else 0.0, kkt=sw["kkt"],
                lambda_clf=lam.get(k, np.nan), lambda_obstacle=lam.get(obstacle, np.nan) if obstacle is not None else np.nan,
                near_obstacle_row=qp.row_labels[obstacle] if obstacle is not None else "",
                sigma_min_normalized=sw["sigma_min_normalized"], clf_only_status=sw.get("clf_only_status", ""),
                passed=sw["status"] == "pass")


def analyze(run_dir: Path, out_dir: Path | None = None, *, alert=1e-6, max_rss_mib=1024, plots=True,
            certificate="clf"):
    """certificate='clf' (default, unchanged): Proposition P with I={CLF} at snapshots; a failed
    certificate stops the analysis for review. certificate='switching': I={CLF}, else
    I={CLF, violated obstacle} with eta=0 (analysis.toy_certificates), KKT signs reported
    separately; a failed certificate is recorded, never treated as infeasibility or a stop.
    """
    if certificate not in {"clf", "switching"}:
        raise ValueError("certificate must be 'clf' or 'switching'")
    started = time.perf_counter()
    run_dir = run_dir.resolve()
    meta = json.loads((run_dir / "run_meta.json").read_text())
    source = json.loads((run_dir / "summary.json").read_text())
    pilot = json.loads((run_dir / "pilot_runner.json").read_text())
    config_path = Path(pilot["config"]).resolve()
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if config_hash != pilot["config_sha256"]:
        raise ValueError("Configuration changed since the run")
    cfg = read_config(config_path)
    model = CertModel(cfg)
    if model.unsupported or cfg.controller.debug_disable_clf_coupling:
        raise ValueError(f"Unsupported reconstruction: {model.unsupported}")
    dt, completed = cfg.simulation.dt, int(source["steps_completed"])
    with (run_dir / "fast_snapshots.pkl").open("rb") as f:
        saved = pickle.load(f)  # trusted local data; sparse object count is small
    snapshots = snapshot_map(saved, completed)
    snapshot_steps = np.array(list(snapshots), dtype=int)
    with np.load(run_dir / "arrays.npz", allow_pickle=False) as data:
        positions, lam = data["positions"], data["lambda2"]
    x = np.empty((completed+1, 2, 2))
    frame_count = 0
    for k, frame in enumerate(trajectory_frames(run_dir / "trajectories.json")):
        if k >= len(x):
            raise ValueError("Too many physical frames")
        x[k] = frame
        frame_count += 1
    if frame_count != len(x) or len(positions) > len(x):
        raise ValueError("Missing physical frames")
    np.testing.assert_allclose(x[:len(positions)], positions, rtol=0, atol=1e-14)
    del positions
    out, _ = prepare_explicit_dir(out_dir or run_dir / "toy_analysis", overwrite=False)
    tol_values = source.get("tolerances", {})
    tol = Tolerances(**{k: v for k, v in tol_values.items() if k in asdict(Tolerances())})
    n = len(lam)
    # Compact numeric arrays, no per-QP/per-row dictionary collections.
    fields = ["margin", "raw", "normalized", "speed", "speed_inf", "certificate_slack", "certificate_residual"]
    series = {key: np.full((n, 2), np.nan) for key in fields}
    series["status"] = np.full((n, 2), -1, dtype=np.int16)
    series["applied"] = np.zeros((n, 2), dtype=bool)
    group_names = ["pairwise", "obstacle", "connectivity", "clf", "actuator"]
    group_series = {g: np.full((n, 2), np.nan) for g in group_names}
    raw_stats, norm_stats = ResidualStats(None), ResidualStats(alert)
    grouped_raw = {g: ResidualStats(None) for g in group_names}
    grouped_norm = {g: ResidualStats(alert) for g in group_names}
    statuses, classes, cert_counts = Counter(), Counter(), Counter()
    status_ids = {}
    qp_count = cert_count = positive_qps = alert_qps = 0
    minimum_margin, minimum_at = np.inf, None
    max_lp_diff = max_lambda_diff = max_logged_diff = max_update_error = max_control_cert = 0.
    max_p_res = -np.inf
    min_p_slack = np.inf
    stop = None
    full_rows = (run_dir / "raw_rows.csv.gz").exists()
    zero = model.sim.initialize_fast_states()
    current_step, rows = None, None
    last_key = (-1, -1)
    cert_fields = ["step", "t", "agent", "status", "selection", "gradient_norm", "beta", "selected_slack",
                   "ux", "uy", "max_raw_residual", "max_normalized_residual", "min_omitted_slack", "box_slack"]
    if certificate == "switching":
        cert_fields += ["kkt", "lambda_clf", "lambda_obstacle", "near_obstacle_row", "sigma_min_normalized",
                        "clf_only_status", "lp_s_star"]
        kkt_counts, rule_counts = Counter(), Counter()
        uncertified = uncertified_lp_feasible = 0
    row_fields = ["step", "t", "agent", "applied", "row", "group", "raw_residual", "normalized_residual", "certificate_raw_residual"]
    with ExitStack() as stack:
        reader = csv.DictReader(stack.enter_context(gzip.open(run_dir / "qp_log.csv.gz", "rt")))
        metrics = _csv_writer(stack, out / "qp_metrics.csv.gz", [*reader.fieldnames, "feasibility_margin", "certificate_status"])
        row_writer = _csv_writer(stack, out / "row_residuals.csv.gz", row_fields)
        cert_writer = _csv_writer(stack, out / "certificates.csv.gz", cert_fields)
        raw_reader = _raw_groups(run_dir / "raw_rows.csv.gz", stack) if full_rows else None
        for record in reader:
            k, i = int(record["step"]), int(record["agent"])
            if not (0 <= k < n and i in {0, 1}) or (k, i) <= last_key:
                raise ValueError("QP records must be unique and ordered by (step, agent)")
            last_key = k, i
            present = k in snapshots
            if k != current_step:
                rows = model.rows(x[k]) if present or not full_rows else None
                current_step = k
            u = np.array([float(record["u_x"]), float(record["u_y"])])
            applied = int(record["applied"]) == 1
            if applied:
                if k >= completed:
                    raise ValueError("Applied input without a physical update")
                max_update_error = max(max_update_error, float(np.max(abs(x[k, i]+dt*u-x[k+1, i]))))
            qp = rows.local_qp(i, snapshots[k] if present else zero) if rows is not None else None
            if full_rows:
                key, rr = next(raw_reader, (None, None))
                if key != (k, i):
                    raise ValueError("Raw-row log is not aligned with the QP log")
                labels = [r["row"] for r in rr]
                g = np.array([float(r["raw_residual"]) for r in rr])
                gn = np.array([float(r["normalized_residual"]) for r in rr])
            else:
                g, gn, labels = _legacy_residuals(rows, qp, i, u, record, present, tol)
            status, cls = record["solver_status"], record["class"]
            statuses[status] += 1; classes[cls] += 1
            status_ids.setdefault(status, len(status_ids))
            series["status"][k, i] = status_ids[status]
            series["applied"][k, i] = applied
            sstar = float(record["s_star"])
            margin = -sstar
            series["margin"][k, i] = margin
            if margin < minimum_margin:
                minimum_margin, minimum_at = margin, dict(step=k, t=k*dt, agent=i, binding_rows=record["binding_rows"])
            # Recorded overall values preserve even constant rows that older
            # group-slack logs could not reconstruct.
            raw, norm = float(record["viol_raw"]), float(record["viol_norm"])
            if np.isfinite(g).all() and np.isfinite(raw):
                np.testing.assert_allclose(np.max(g), raw, rtol=1e-10, atol=1e-11)
                np.testing.assert_allclose(np.max(gn), norm, rtol=1e-10, atol=1e-11)
            series["raw"][k, i], series["normalized"][k, i] = raw, norm
            positive_qps += int(raw > 0)
            alert_qps += int(norm > alert)
            if applied:
                series["speed"][k, i] = np.linalg.norm(u)
                series["speed_inf"][k, i] = np.max(abs(u))
            certificate_status = "not_evaluated_missing_snapshot"
            cp = np.full(len(g), np.nan)
            if present:
                if list(qp.row_labels) != labels:
                    raise ValueError("Recorded rows differ from reconstructed rows")
                actual_g = raw_residuals(qp, u)
                if np.isfinite(actual_g).all():
                    np.testing.assert_allclose(g, actual_g, atol=1e-11, rtol=1e-11)
                    max_logged_diff = max(max_logged_diff, abs(float(max(actual_g))-raw))
                lp = local_feasibility(np.asarray(qp.A_raw), np.asarray(qp.b_raw), labels, cfg.controller.u_max, tol)
                diff = 0. if lp["s_star"] == sstar else abs(lp["s_star"]-sstar)
                if not np.isfinite(diff) or diff > 1e-9:
                    raise ValueError("Snapshot LP reconstruction disagrees with the recorded LP")
                max_lp_diff = max(max_lp_diff, diff)
                max_lambda_diff = max(max_lambda_diff, abs(rows.lam2-lam[k]))
                if certificate == "switching":
                    p = _switching_record(qp, switching_certificate(qp, rows.q[i], cfg.controller.u_max))
                else:
                    p = proposition_p(qp, rows.q[i], cfg.controller.u_max)
                cp = p["residual"]
                cpn = normalized_residuals(qp, cp)
                if certificate == "switching":
                    omitted = [j for j in range(len(labels)) if j not in p["selected"]]
                else:
                    omitted = [j for j, label in enumerate(labels) if row_group(label) != "clf"]
                omitted_slack = float(np.min(-cpn[omitted]))
                p_res = float(np.max(cpn))
                certificate_status = p["status"]
                cert_counts[certificate_status] += 1; cert_count += 1
                series["certificate_slack"][k, i] = omitted_slack
                series["certificate_residual"][k, i] = p_res
                max_p_res = max(max_p_res, p_res)
                min_p_slack = min(min_p_slack, omitted_slack)
                max_control_cert = max(max_control_cert, float(np.max(abs(u-p["u"]))))
                cert_record = dict(step=k, t=k*dt, agent=i, status=certificate_status,
                    selection=p["selection"], gradient_norm=p["gradient_norm"], beta=p["beta"],
                    selected_slack=p["selected_slack"], ux=p["u"][0], uy=p["u"][1],
                    max_raw_residual=float(max(cp)), max_normalized_residual=p_res,
                    min_omitted_slack=omitted_slack, box_slack=cfg.controller.u_max-float(max(abs(p["u"]))))
                if certificate == "switching":
                    cert_record.update({key: p[key] for key in ("kkt", "lambda_clf", "lambda_obstacle",
                                        "near_obstacle_row", "sigma_min_normalized", "clf_only_status")},
                                       lp_s_star=lp["s_star"])
                    kkt_counts[str(p["kkt"])] += 1
                    rule_counts[p["selection"]] += 1
                    if not p["passed"]:
                        uncertified += 1
                        uncertified_lp_feasible += int(lp["s_star"] < -tol.feas_tol)
                cert_writer.writerow(cert_record)
            metrics.writerow({**record, "feasibility_margin": margin, "certificate_status": certificate_status})
            for j, label in enumerate(labels):
                group = row_group(label)
                loc = dict(step=k, t=k*dt, agent=i, row=label)
                raw_stats.add(g[j], loc); norm_stats.add(gn[j], loc)
                grouped_raw[group].add(g[j], loc); grouped_norm[group].add(gn[j], loc)
                group_series[group][k, i] = np.fmax(group_series[group][k, i], g[j])
                row_writer.writerow(dict(**loc, applied=int(applied), group=group,
                    raw_residual=g[j], normalized_residual=gn[j], certificate_raw_residual=cp[j]))
            qp_count += 1
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024)
            if (cls not in {"solved", "solved_inaccurate"} or not np.isfinite(norm) or norm > alert
                    or rss > max_rss_mib*2**20
                    or (certificate == "clf" and present and certificate_status != "pass_with_tolerance")):
                stop = dict(step=k, agent=i, reason="QP unverified, residual alert, or memory limit", recorder_class=cls,
                            normalized_residual=norm, peak_rss_bytes=rss, certificate_status=certificate_status)
                break
        if stop is None:
            if qp_count != source["qp_solves"] or (raw_reader is not None and next(raw_reader, None) is not None):
                raise ValueError("Incomplete QP or raw-row log")
    z, dy, other, werr = (np.stack(values) for values in zip(*(auxiliary_values(s) for s in snapshots.values())))
    if not all(np.isfinite(a).all() for a in (z, dy, other, werr)):
        stop = stop or dict(reason="nonfinite auxiliary snapshot")
    monitor_stats = dict(max_abs_z=float(np.max(abs(z))), max_abs_shared_dual_difference=float(np.max(abs(dy))),
                         max_abs_other_dual_reflection_difference=float(np.max(abs(other))),
                         max_auxiliary_reflection_error=float(np.max(abs(werr))))
    monitor_source = "recorded_sparse_snapshots_only"
    monitor_file = run_dir / "auxiliary_monitor.csv.gz"
    if monitor_file.exists():
        monitor_source = "every_outer_step_monitor_including_final_state"
        monitor_count = 0
        with gzip.open(monitor_file, "rt") as f:
            for row in csv.DictReader(f):
                k = int(row["step"])
                if k != monitor_count:
                    raise ValueError("Auxiliary monitor has a missing/duplicate step")
                monitor_count += 1
                vals = np.array([float(row[v]) for v in ["z_pair_0", "z_pair_1", "z_c_0", "z_c_1", "z_clf_0", "z_clf_1"]])
                if not all(np.isfinite(float(v)) for v in row.values()):
                    stop = dict(step=k, reason="nonfinite auxiliary monitor")
                    break
                monitor_stats["max_abs_z"] = max(monitor_stats["max_abs_z"], float(max(abs(vals))))
                monitor_stats["max_abs_shared_dual_difference"] = max(monitor_stats["max_abs_shared_dual_difference"],
                    max(abs(float(row[v])) for v in ["dy_pair", "dy_c", "dy_clf"]))
                for key, field in [("max_auxiliary_reflection_error", "w_reflection_error"),
                                   ("max_abs_other_dual_reflection_difference", "other_dual_reflection_error")]:
                    monitor_stats[key] = max(monitor_stats[key], abs(float(row[field])))
                if k in snapshots:
                    np.testing.assert_allclose(vals, auxiliary_values(snapshots[k])[0], rtol=0, atol=0)
        if monitor_count != completed+1 and stop is None:
            raise ValueError("Incomplete auxiliary monitor")
    separation = np.linalg.norm(x[:, 0]-x[:, 1], axis=1)
    clearance = np.stack([np.linalg.norm(x-np.asarray(o["center"]), axis=2)-o["radius"] for o in cfg.obstacles.obstacles], axis=2)
    centered = x-np.asarray(cfg.target.center)
    q_all = np.einsum("tni,ij,tnj->tn", centered, cfg.target.Sigma, centered)-1+cfg.target.epsilon
    reflection = np.max(abs(x[:, 0]-x[:, 1]*[1, -1]), axis=1)
    entries = [float(np.flatnonzero(q_all[:, i] <= cfg.target.epsilon)[0]*dt)
               if np.any(q_all[:, i] <= cfg.target.epsilon) else None for i in range(2)]
    initial_rows = model.rows(x[0])
    pi, yi = initial_rows.to_vec(snapshots[0])
    y_max = max(float(np.max(abs(initial_rows.to_vec(fs)[1]))) for fs in snapshots.values())
    if max(monitor_stats.values()) > 1e-8 or float(max(reflection)) > 1e-8:
        stop = stop or dict(reason="unexpected auxiliary or physical symmetry error")
    if raw_stats.nonfinite or norm_stats.nonfinite:
        stop = stop or dict(reason="some raw residuals are unavailable/nonfinite; coverage incomplete")
    summary = dict(model="submitted; delta_c absent", config_path=str(config_path), config_sha256=config_hash,
        config=asdict(cfg), run_dir=str(run_dir), analysis_status="stopped_for_review" if stop else "complete",
        stop=stop, alert_threshold=alert, steps_completed=completed, simulated_seconds=completed*dt,
        configured_seconds=cfg.simulation.steps*dt, full_config_horizon_completed=completed >= cfg.simulation.steps,
        requested_horizon_seconds=source["steps_configured"]*dt, requested_horizon_completed=source["horizon_completed"],
        termination_reason=source["termination_reason"], qp_records=qp_count, expected_qp_records=source["qp_solves"],
        all_qp_records_processed=qp_count == source["qp_solves"], solver_status_counts=dict(statuses), recorder_class_counts=dict(classes),
        positive_residual_qps=positive_qps, alert_qps=alert_qps, raw_row_statistics=raw_stats.result(),
        normalized_row_statistics=norm_stats.result(), raw_statistics_by_group={k: v.result() for k, v in grouped_raw.items()},
        normalized_statistics_by_group={k: v.result() for k, v in grouped_norm.items()},
        residual_max_by_group={k: v.maximum for k, v in grouped_raw.items()},
        min_feasibility_margin=minimum_margin, min_feasibility_margin_location=minimum_at,
        max_raw_residual=float(np.nanmax(series["raw"])), max_normalized_residual=float(np.nanmax(series["normalized"])),
        min_weighted_lambda2=float(np.min(lam)), min_pair_distance=float(min(separation)),
        min_obstacle_surface_clearance=float(np.min(clearance)),
        max_applied_input_norm=float(np.nanmax(series["speed"])), max_applied_input_infinity_norm=float(np.nanmax(series["speed_inf"])),
        max_physical_reflection_error=float(max(reflection)), **monitor_stats, auxiliary_extrema_scope=monitor_source,
        max_abs_dual_at_snapshots=y_max, initial_auxiliary_maxabs=float(max(abs(np.r_[pi, yi]))),
        snapshot_every=saved["every"], snapshot_count=len(snapshots),
        certificate_qps=cert_count, certificate_not_evaluated_qps=qp_count-cert_count, certificate_status_counts=dict(cert_counts),
        certificate_scope="Only actual snapshot steps with recorded QPs; no interpolated allocations or final-state-only certificates",
        certificate_tolerance=1e-9, max_certificate_normalized_residual=max_p_res, min_certificate_omitted_slack=min_p_slack,
        max_control_certificate_difference_at_snapshots=max_control_cert,
        max_lp_reconstruction_difference=max_lp_diff, max_lambda2_reconstruction_difference=max_lambda_diff,
        max_recorded_raw_violation_difference=max_logged_diff, max_physical_update_alignment_error=max_update_error,
        observed_target_entry_seconds=entries, final_positions=x[-1].tolist(),
        all_recorded_positions_after_entry_inside=[None if t is None else bool(np.all(q_all[int(round(t/dt)):, i] <= cfg.target.epsilon))
                                                 for i, t in enumerate(entries)],
        row_residual_source="streamed_actual_QP_rows" if full_rows else "legacy_snapshot_rows_and_recorded_singleton_slacks",
        lp_scope="Independent LP at every QP from recorder; independently recomputed again at snapshot steps",
        scope="Finite sampled floating-point evidence only; positive LP margin does not certify the applied input.")
    if certificate == "switching":
        summary.update(certificate_mode="switching", certificate_rule_counts=dict(rule_counts),
            certificate_kkt_counts=dict(kkt_counts), certificate_uncertified_qps=uncertified,
            certificate_uncertified_but_lp_feasible_qps=uncertified_lp_feasible,
            certificate_semantics=("I={CLF} (eta=(-ell)+), else I={CLF, most violated obstacle} (eta=0); 'pass' certifies "
                                   "feasibility only; kkt='optimal' additionally verifies lambda_I>=0 and complementarity, "
                                   "so the witness is the unique QP minimizer; a failed selection is not infeasibility"))
    np.savez_compressed(out / "auxiliary_and_geometry.npz", t=np.arange(len(x))*dt, positions=x,
        snapshot_steps=snapshot_steps, auxiliary_t=snapshot_steps*dt, z=z,
        z_labels=["z_pair_0", "z_pair_1", "z_c_0", "z_c_1", "z_clf_0", "z_clf_1"],
        dual_differences=dy, other_dual_reflection_differences=other, w_reflection_error=werr,
        separation=separation, obstacle_surface_clearance=clearance, q=q_all, reflection_error=reflection)
    np.savez_compressed(out / "qp_series.npz", dt=dt, lambda2=lam, **series,
                        **{"raw_"+k: v for k, v in group_series.items()})
    if plots and stop is None:
        _plots(out, cfg, model.env, x, snapshot_steps, z, dy, other, werr, separation, clearance, reflection,
               lam, series, group_series, status_ids)
        plot_run(run_dir, eta=cfg.fast_dynamics.eta)
    summary.update(analysis_wall_s=time.perf_counter()-started,
        analysis_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024),
        processing="One QP/row group at a time; compact numeric arrays; trajectory JSON streamed; plots binned to <=3000 points")
    if summary["analysis_peak_rss_bytes"] > max_rss_mib*2**20:
        summary.update(analysis_status="stopped_for_review", stop=stop or dict(reason="analysis memory limit"))
    (out / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False)+"\n")
    return summary


def _binned(t, values, reduction=np.nanmax, limit=3000):
    stride = max(1, int(np.ceil(len(t)/limit)))
    if stride == 1:
        return t, values
    # All samples contribute to extrema; a narrow violation is not plot-decimated.
    indices = np.arange(0, len(t), stride)
    return t[indices], np.array([reduction(values[k:k+stride], axis=0) for k in indices])


def _plots(out, cfg, env, x, snapshot_steps, z, dy, other, werr, separation, clearance, reflection,
           lam, series, groups, status_ids):
    t = np.arange(len(x))*cfg.simulation.dt
    tq = np.arange(len(lam))*cfg.simulation.dt
    ta = snapshot_steps*cfg.simulation.dt
    stride = max(1, int(np.ceil(len(x)/3000)))
    picked = np.unique(np.r_[np.arange(0, len(x), stride), len(x)-1])
    plot_trajectories(env, x[picked].tolist(), save_path=out / "trajectories.png",
                      status_text=f"Submitted model, recorded {t[-1]:g} s")
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), constrained_layout=True)
    ax = axes.ravel()
    ax[0].plot(ta, z, marker=".", markersize=2); ax[0].legend(["pair 0", "pair 1", "c 0", "c 1", "clf 0", "clf 1"], ncol=3)
    ax[1].plot(ta, dy, marker=".", markersize=2); ax[1].legend(["pair", "connectivity", "CLF"])
    ax[2].plot(ta, other); ax[2].legend(["obs 0↔1", "obs 1↔0", "+x", "+y↔-y", "-x", "-y↔+y"], ncol=2)
    ax[3].plot(*_binned(t, reflection), label="physical"); ax[3].plot(ta, np.max(abs(werr), axis=1), label="w snapshots"); ax[3].legend()
    ax[4].plot(*_binned(t, separation, np.nanmin)); ax[4].axhline(cfg.controller.safety_distance, color="red")
    ax[5].plot(*_binned(t, clearance.reshape(len(t), -1), np.nanmin))
    for a, title in zip(ax, ["Signed z at actual snapshots", "Dual differences at snapshots", "Other dual reflection differences",
                              "Reflection errors", "Minimum inter-agent separation", "Obstacle surface clearance"]):
        a.set(title=title, xlabel="t [s]"); a.grid(alpha=.25)
    fig.savefig(out / "auxiliary_geometry.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), constrained_layout=True)
    ax = axes.ravel()
    ax[0].plot(*_binned(tq, lam, np.nanmin)); ax[0].axhline(cfg.fast_dynamics.eta, color="red")
    ax[1].plot(*_binned(tq, series["speed"])); ax[1].plot(*_binned(tq, series["speed_inf"]), ls="--")
    ax[2].plot(*_binned(tq, series["margin"], np.nanmin))
    mask = np.isfinite(series["certificate_slack"]).any(axis=1)
    ax[3].plot(tq[mask], series["certificate_slack"][mask], ".", label="P omitted slack")
    ax[3].plot(tq[mask], series["certificate_residual"][mask], ".", label="P residual"); ax[3].legend()
    for group, values in groups.items():
        ax[4].plot(*_binned(tq, np.max(values, axis=1)), label=group)
    ax[4].set_yscale("symlog", linthresh=1e-8); ax[4].legend()
    level = np.einsum("tni,ij,tnj->tn", x, cfg.target.Sigma, x)
    ax[5].plot(*_binned(t, level)); ax[5].axhline(1, color="red")
    for a, title in zip(ax, ["Weighted connectivity", "Applied speed: L2 / Linf", "Independent LP margin m=-s*",
                              "P only at recorded allocations", "Maximum signed raw row residual", "Target level x' Sigma x"]):
        a.set(title=title, xlabel="t [s]"); a.grid(alpha=.25)
    fig.savefig(out / "controls_certificates.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), constrained_layout=True)
    for i in range(2):
        # Plot status transitions exactly, including isolated single-step events.
        status = series["status"][:, i]
        idx = np.unique(np.r_[0, np.flatnonzero(np.diff(status))+1, len(status)-1])
        axes[0].step(tq[idx], status[idx], where="post", label=f"agent {i}")
        axes[1].plot(*_binned(tq, series["normalized"][:, i]), label=f"agent {i}")
    axes[0].set_yticks(list(status_ids.values()), list(status_ids))
    axes[0].set(title="Every-step solver status")
    axes[1].axhline(1e-6, color="red", label="alert, not exact feasibility")
    axes[1].set(title="Maximum normalized residual", xlabel="t [s]")
    for a in axes:
        a.grid(alpha=.25); a.legend()
    fig.savefig(out / "solver_status.png", dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--alert", type=float, default=1e-6)
    parser.add_argument("--max-rss-mib", type=float, default=1024)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--certificate", choices=("clf", "switching"), default="clf",
                        help="clf: unchanged CLF-only P (failure stops for review); switching: CLF or CLF+obstacle")
    args = parser.parse_args()
    summary = analyze(args.run, args.out, alert=args.alert, max_rss_mib=args.max_rss_mib, plots=not args.no_plots,
                      certificate=args.certificate)
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))
    return 0 if summary["analysis_status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())


