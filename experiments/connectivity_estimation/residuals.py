"""Offline replay of the original raw connectivity row at recorded controls."""

from __future__ import annotations

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import product
from math import sqrt
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from config import load_config
from controller.local_qp import build_actuator_box_rows, build_connectivity_constraint_row
from experiments.connectivity_estimation.characterize import N, Observation, stats
from experiments.connectivity_estimation.run import _write_csv, _write_json
from models.agent import AgentState

RAW_ROW_TOL = 1e-9  # Diagnostics only. The statistics retain the raw signed values.
MARGIN_SCOPES = {
    "fixed_only": ("phase3c", "C1"),
    "all_phase3c": ("phase3c", "all"),
    "extended_replay": ("extended_replay", "all"),
}


def _archive(protocol: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    source = Path(protocol["source_path"])
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != protocol["source_sha256"]:
        raise ValueError("The controller recording changed since the extended replay.")
    archive = json.loads(raw)
    del raw
    if sha256(Path(protocol["scenario_config"]).read_bytes()).hexdigest() != protocol["config_sha256"]:
        raise ValueError("The controller configuration changed since the extended replay.")
    config = load_config(protocol["scenario_config"])
    dt = archive["dt"]
    start, stop = protocol["source_frame_indices_inclusive"]
    positions = np.array(archive["trajectories"][start:stop + 2], dtype=float)
    controls = np.stack([archive["control_history"][str(i)][start:stop + 1] for i in range(N)], axis=1)
    z_c = np.stack([archive["fast_z_c"][str(i)][start:stop + 1] for i in range(N)], axis=1)
    actuator_box = config.controller.u_max
    assert archive["controller_mode"] == "distributed" and config.controller.enable_connectivity_constraint
    assert dt == config.simulation.dt
    assert positions.shape == (len(controls) + 1, N, 2) and controls.shape == (len(z_c), N, 2)
    mismatch = np.diff(positions, axis=0) - dt * controls
    np.testing.assert_allclose(mismatch, 0, rtol=0, atol=3e-15)
    for row, limit, _ in build_actuator_box_rows(actuator_box):
        if np.max(controls @ np.asarray(row)) > limit + RAW_ROW_TOL:
            raise ValueError("Archived controls violate the configured numerical actuator box.")
    controller = {
        "archive": str(source), "source_dt_s": dt, "first_source_step": start, "last_source_step": stop,
        "source_time_s_inclusive": [start * dt, stop * dt],
        "connectivity_threshold_eta": config.fast_dynamics.eta,
        "alpha_connectivity": config.controller.alpha_connectivity, "n_agents": N,
        "d_c": config.fast_dynamics.d_c, "epsilon_c": config.fast_dynamics.epsilon_c,
        "u_max_component": actuator_box, "justified_euclidean_box_bound": sqrt(2) * actuator_box,
        "observed_max_applied_control_norm": float(np.max(np.linalg.norm(controls, axis=2))),
        "observed_max_applied_control_component": float(np.max(np.abs(controls))),
        "max_applied_input_euler_alignment_error_m": float(np.max(np.abs(mismatch))),
        "archive_state_alignment": "control_history[i][k] is the input used on [k dt, (k+1) dt). "
                                   "fast_z_c[i][k] is the pre-QP snapshot for row k. The archive contains "
                                   "the initial snapshot and one post-update snapshot for each applied step.",
        "connectivity_row": "g_i = -beta_i dot u_i + (eta - lambda_2)/N + alpha_connectivity sum_j h_ij(z_i-z_j); "
                            "raw slack = -g_i, in original unscaled row units",
        "difference": "g_i - g_hat_i = (beta_hat_i - beta_i) dot u_i + (lambda_hat_i - lambda_2)/N",
        "cbf_positive_violation_tolerance": RAW_ROW_TOL,
        "source_revision_note": "Archive has no commit field. Reconstruction uses the documented recording order "
                                "in the historical simulator, verified input-position alignment, and the current "
                                "raw row builder. It reconstructs slack rather than reading a recorded QP slack.",
    }
    return controller, positions[:-1], controls, z_c


def _verify_code_rows(
    positions: np.ndarray, z: np.ndarray, u: np.ndarray, lam: np.ndarray, hat: np.ndarray,
    v: np.ndarray, s: np.ndarray, g: np.ndarray, hat_g: np.ndarray, controller: dict,
) -> float:
    discrepancy = 0.0
    ids = tuple(range(N))
    checked = np.linspace(0, len(positions) - 1, 7, dtype=int)
    with redirect_stdout(StringIO()):
        for k in checked:
            states = {i: AgentState(i, tuple(positions[k, i]), (0.0, 0.0)) for i in ids}
            histories = {i: SimpleNamespace(z_c=float(z[k, i])) for i in ids}
            for i in ids:
                for lambda_value, vector, expected in ((lam[k], v[k], g[k, i]),
                                                       (hat[k, i], s[k] / sqrt(N), hat_g[k, i])):
                    a, b, _ = build_connectivity_constraint_row(
                        i, histories[i], histories, states, eta=controller["connectivity_threshold_eta"],
                        lambda_2=float(lambda_value), alpha_connectivity=controller["alpha_connectivity"],
                        d_c=controller["d_c"], epsilon_c=controller["epsilon_c"],
                        v2=dict(zip(ids, vector)), n_agents=N,
                    )
                    discrepancy = max(discrepancy, abs(float(np.dot(a, u[k, i]) - b) - expected))
    if discrepancy > 5e-14:
        raise ValueError(f"Offline row and production raw row differ by {discrepancy}.")
    return discrepancy


def _reconstruct(run: Observation, controller: dict, positions: np.ndarray, controls: np.ndarray,
                 mismatch: np.ndarray) -> dict:
    d = run.series
    moving = d["moving"]
    time = d["motion_time"][moving]
    dt = controller["source_dt_s"]
    relative_step = np.rint(time / dt).astype(int)
    np.testing.assert_allclose(relative_step * dt, time, rtol=0, atol=4e-15)
    x, u, z = positions[relative_step], controls[relative_step], mismatch[relative_step]
    np.testing.assert_allclose(d["positions"][moving], x, rtol=0, atol=3e-14)
    distance = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=-1)
    gap = controller["d_c"] - distance
    exponents = np.full_like(gap, -np.inf)
    np.divide(-1.0, gap, where=gap > 0, out=exponents)
    coupling = controller["alpha_connectivity"] * np.sum(np.exp(exponents) * (z[:, :, None] - z[:, None, :]), axis=2)
    np.testing.assert_allclose(coupling.sum(axis=1), 0, rtol=0, atol=1e-14)
    lam = d["exact_lambda"][moving]
    estimate = d["estimated_lambda"][moving]
    beta, beta_hat = d["exact_gradient"][moving], d["estimated_gradient"][moving]
    eta = controller["connectivity_threshold_eta"]
    g = -np.sum(beta * u, axis=2) + (eta - lam[:, None]) / N + coupling
    g_hat = -np.sum(beta_hat * u, axis=2) + (eta - estimate) / N + coupling
    gradient_term = np.sum(d["e_beta_components"][moving] * u, axis=2)
    eigenvalue_term = d["signed_e_lambda"][moving] / N
    loss = gradient_term + eigenvalue_term
    np.testing.assert_allclose(g - g_hat, loss, rtol=0, atol=5e-16)
    norm = np.linalg.norm(u, axis=2)
    cauchy = d["gradient_norm_agent"][moving] * norm + d["positive_agent"][moving] / N
    if np.nanmax(loss - cauchy) > 1e-14:
        raise RuntimeError("Pointwise one-sided Cauchy compensation check failed.")
    discrepancies = _verify_code_rows(x, z, u, lam, estimate, d["exact_direction"][moving], d["s"][moving],
                                     g, g_hat, controller)
    return {
        "motion_time_s": time, "source_time_s": time + controller["source_time_s_inclusive"][0],
        "source_step": controller["first_source_step"] + relative_step, "control": u, "control_norm": norm,
        "z_c": z, "scaled_mismatch_coupling": coupling, "lambda_2": lam, "exact_gradient": beta,
        "g_exact": g, "g_hat": g_hat, "raw_exact_slack": -g,
        "measured_residual_loss": loss, "gradient_loss_term": gradient_term, "eigenvalue_loss_term": eigenvalue_term,
        "pointwise_cauchy_diagnostic": cauchy, "verified_row_builder_max_abs_discrepancy": discrepancies,
    }


def _candidate_arrays(data: dict, margins: list[dict], config: str, box: float):
    for profile, (dataset, scope) in MARGIN_SCOPES.items():
        for spatial in ("per_agent", "network"):
            row_by_agent = {row["agent_id"]: row for row in margins if
                            (row["dataset"], row["scope"], row["configuration"]) == (dataset, scope, config)}
            selected = [row_by_agent[i if spatial == "per_agent" else "network"] for i in range(N)]
            delta_lam = np.array([row["delta_lambda_positive"] for row in selected])
            delta_beta = np.array([row["delta_beta_unscaled"] for row in selected])
            for input_mode in ("recorded_norm", "actuator_box"):
                magnitude = data["control_norm"] if input_mode == "recorded_norm" else np.full_like(
                    data["control_norm"], box
                )
                value = delta_beta * magnitude + delta_lam / N
                yield profile, spatial, input_mode, value


def _summaries(replays: list[tuple[Observation, dict]], profile_keys: list[tuple], protocol: dict,
               output: Path) -> None:
    residuals, compensation = [], []
    switch = protocol["last_physical_switch_source_s"]
    for label in ("B", "C"):
        related = [data for run, data in replays if run.configuration == label]
        d = {field: np.concatenate([source[field] for source in related]) for field in related[0]
             if isinstance(related[0][field], np.ndarray)}
        time = d["source_time_s"]
        windows = {"full": np.ones(len(time), dtype=bool),
                   "original_43_to_51": time <= 51,
                   "after_last_physical_switch": time >= switch,
                   "added_after_51": time > 51}
        for span, mask in windows.items():
            for i in ("network", *range(N)):
                selected = slice(None) if i == "network" else i
                exact = d["g_exact"][mask, selected]
                identity = {"configuration": label, "window": span, "agent_id": i}
                for name in ("raw_exact_slack", "g_exact", "g_hat", "measured_residual_loss", "gradient_loss_term",
                             "eigenvalue_loss_term", "pointwise_cauchy_diagnostic", "control_norm"):
                    result = stats(d[name][mask, selected])
                    residuals.append({**identity, "metric": name, **result,
                                      "exact_row_violations_above_tolerance": int((exact > RAW_ROW_TOL).sum())})
                for key in profile_keys:
                    name = "_".join(key)
                    profile, spatial, input_mode = key
                    margin = d[f"margin_{name}"][mask, selected]
                    slack = d["raw_exact_slack"][mask, selected]
                    tightened = d[f"tightened_residual_{name}"][mask, selected]
                    loss = d["measured_residual_loss"][mask, selected]
                    valid = np.isfinite(margin) & np.isfinite(slack) & np.isfinite(tightened) & np.isfinite(loss)
                    count = int(valid.sum())
                    exceeds_slack = int((valid & (margin > slack + RAW_ROW_TOL)).sum())
                    exceeds_candidate = int((valid & (loss > margin + RAW_ROW_TOL)).sum())
                    unchanged_input_violations = int((valid & (tightened > RAW_ROW_TOL)).sum())
                    compensation.append({
                        **identity, "calibration": profile, "spatial_margin": spatial, "input_magnitude": input_mode,
                        **{f"margin_{k}": v for k, v in stats(margin).items()}, "raw_slack_median": stats(slack)["p50"],
                        "paired_valid_rows": count,
                        "margin_exceeds_exact_slack_count": exceeds_slack,
                        "margin_exceeds_exact_slack_fraction": exceeds_slack / count if count else None,
                        "measured_loss_exceeds_candidate_count": exceeds_candidate,
                        "tightened_row_violations_at_original_input": unchanged_input_violations,
                        "tightened_row_violation_fraction": unchanged_input_violations / count if count else None,
                        "max_tightened_row_residual": stats(tightened)["maximum"],
                    })
    _write_csv(output / "cbf_residual_summary.csv", residuals)
    _write_csv(output / "cbf_compensation_summary.csv", compensation)


def evaluate_replay(runs: list[Observation], margins: list[dict], replay_protocol: dict, output: Path) -> tuple:
    controller, positions, u, mismatch = _archive(replay_protocol)
    cbf = output / "cbf_samples"
    cbf.mkdir(exist_ok=True)
    replays = []
    keys = []
    box = controller["justified_euclidean_box_bound"]
    for run in runs:
        data = _reconstruct(run, controller, positions, u, mismatch)
        keys = []
        for profile, spatial, input_mode, margin in _candidate_arrays(data, margins, run.configuration, box):
            key = (profile, spatial, input_mode)
            keys.append(key)
            name = "_".join(key)
            data[f"margin_{name}"] = margin
            data[f"tightened_residual_{name}"] = data["g_hat"] + margin
        np.savez_compressed(cbf / f"{run.row['run_id']}.npz", **data)
        replays.append((run, data))
    _summaries(replays, keys, replay_protocol, output)
    _write_csv(output / "actuator_bound_margin_comparison.csv", [{
        **row, "justified_euclidean_bound": box,
        "candidate_box_compensation": row["delta_beta_unscaled"] * box + row["lambda_term_per_agent"],
    } for row in margins])
    controller["min_lambda_2_at_replay_primary_times"] = min(float(data["lambda_2"].min()) for _, data in replays)
    controller["max_lambda_2_at_replay_primary_times"] = max(float(data["lambda_2"].max()) for _, data in replays)
    controller["max_raw_row_builder_verification_difference"] = max(
        data["verified_row_builder_max_abs_discrepancy"] for _, data in replays
    )
    _write_json(output / "controller_reconstruction.json", controller)
    return controller, replays
