"""Analyze Phase 3E on matched geometry, seed, and physical-time windows."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from statistics import median
import json

import numpy as np

from experiments.connectivity_estimation.characterize import N, Observation, _event_metrics, read_csv, stats
from experiments.connectivity_estimation.residuals import RAW_ROW_TOL, _archive, _reconstruct
from experiments.connectivity_estimation.run import _write_csv, _write_json
from experiments.connectivity_estimation.switching_mechanism import mechanism_tables
from experiments.connectivity_estimation.switching_study import (
    COMMON_HZ, ELEVATED_BETA, ELEVATED_LAMBDA, PEAK_WINDOW_S, REPRESENTATIVE_SEED, SCENARIOS, SETTINGS,
)

GRIDS = ("native", "common_250")
PEAK_FIELDS = ("e_lambda", "overestimation", "underestimation", "e_beta")
CALIBRATIONS = {"matched_C2_C3": SCENARIOS, "replay_only": ("C3_replay",)}


def load_run(path: Path, row: dict, evidence: str) -> Observation:
    with np.load(path / row["series_path"]) as archive:
        data = dict(archive)
    data["positive_agent"] = np.maximum(data["signed_e_lambda"], 0)
    data["negative_agent"] = np.maximum(-data["signed_e_lambda"], 0)
    data["gradient_norm_agent"] = np.linalg.norm(data["e_beta_components"], axis=-1)
    data["gradient_norm_agent"][~data["gradient_valid"]] = np.nan
    return Observation("phase3e", {**row, "run_source": str(path), "evidence": evidence}, data)


def _sample_grid(run: Observation, grid: str) -> np.ndarray:
    stride = int(run.row["f_e_hz"]) // COMMON_HZ if grid == "common_250" else 1
    return run.series["primary_index"] % stride == 0


def _planned(output: Path) -> list[dict]:
    results = read_csv(output / "planned_sampled_switches.csv")
    for event in results:
        event["motion_sample_index"] = int(event["motion_sample_index"])
        for field in ("before_motion_time_s", "event_motion_time_s", "first_exact_motion_time_s", "last_exact_motion_time_s"):
            event[field] = float(event[field]) if event[field] else None
        if event["first_exact_motion_time_s"] is None:
            raise ValueError(f"Missing exact switch for {event['scenario']}.")
    return results


def _for_run(run: Observation, planned: list[dict]) -> list[dict]:
    return [e for e in planned if (e["scenario"], e["configuration"]) == (run.scenario, run.configuration)]


def _switch_tables(runs: list[Observation], planned: list[dict]) -> tuple[list[dict], list[dict]]:
    native, matched = [], []
    for run in runs:
        events = _for_run(run, planned)
        result = _event_metrics(run, events)
        native.extend(result)
        recovery = {(row["graph"], row["motion_sample_index"]): row for row in result}
        time = run.series["motion_time"]
        exact_times = sorted({e["first_exact_motion_time_s"] for e in events})
        for event in events:
            if event["graph"] != "physical":
                continue
            anchor = event["first_exact_motion_time_s"]
            next_exact = next((t for t in exact_times if t > anchor), np.inf)
            exact_stop = min(anchor + PEAK_WINDOW_S, next_exact, float(run.row["motion_duration_s"]))
            for grid in GRIDS:
                rate = COMMON_HZ if grid == "common_250" else int(run.row["f_e_hz"])
                eligible = _sample_grid(run, grid) & (time >= anchor - 1e-12) & (time <= exact_stop + 1e-12)
                eligible &= time < next_exact  # Do not score an overlapping switch.
                values = {field: run.series[field][eligible] for field in PEAK_FIELDS}
                selected_t = time[eligible]
                widths = np.minimum(1 / rate, np.maximum(0, exact_stop - selected_t))
                original = recovery[event["graph"], event["motion_sample_index"]]
                row = {
                    **event, "run_id": run.row["run_id"], "seed": int(run.row["seed"]), "grid": grid, "grid_hz": rate,
                    "exact_window_start_s": anchor, "exact_window_end_s": exact_stop,
                    "recorded_window_samples": int(eligible.sum()),
                    "positive_lambda_above_0p005_s": float(widths[values["overestimation"] > ELEVATED_LAMBDA].sum()),
                    "unscaled_gradient_above_0p02_s": float(widths[values["e_beta"] > ELEVATED_BETA].sum()),
                    "native_recovery_status": original["recovery_status"],
                    "native_recovery_confirmation_s": original["recovery_confirmation_elapsed_s"],
                    "native_min_observed_denominator": original["min_observed_denominator"],
                }
                for field, samples in values.items():
                    possible = np.isfinite(samples)
                    row[f"peak_{field}"] = float(np.max(samples[possible])) if possible.any() else None
                    row[f"time_to_peak_{field}_from_exact_s"] = (
                        float(selected_t[possible][np.argmax(samples[possible])] - anchor) if possible.any() else None
                    )
                matched.append(row)
    return native, matched


def _switch_summary(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    summary, pairs = [], []
    measures = ["peak_overestimation", "peak_underestimation", "peak_e_beta", "time_to_peak_e_lambda_from_exact_s",
                "time_to_peak_e_beta_from_exact_s", "positive_lambda_above_0p005_s", "unscaled_gradient_above_0p02_s",
                "native_recovery_confirmation_s", "native_min_observed_denominator"]
    for scenario, config, grid in product(SCENARIOS, SETTINGS, GRIDS):
        group = [r for r in rows if (r["scenario"], r["configuration"], r["grid"]) == (scenario, config, grid)]
        summary.append({
            "scenario": scenario, "configuration": config, "grid": grid, "event_rows": len(group),
            "native_recoveries": sum(r["native_recovery_status"] == "recovered" for r in group),
            "native_censored": sum(r["native_recovery_status"].startswith("censored_") for r in group),
            **{f"{m}_{s}": value
               for m in measures for s, value in
               stats(np.array([r[m] for r in group], dtype=float)).items() if s in ("minimum", "maximum", "p50")},
        })
    originals = {(r["scenario"], r["configuration"], r["seed"], r["exact_window_start_s"], r["grid"]): r for r in rows
                 if not r["configuration"].endswith("+")}
    for r in rows:
        label = r["configuration"]
        if not label.endswith("+"):
            continue
        old = originals[r["scenario"], label[:-1], r["seed"], r["exact_window_start_s"], r["grid"]]
        pair = {key: r[key] for key in ("scenario", "configuration", "seed", "exact_window_start_s", "grid")}
        for metric in measures:
            pair[f"baseline_{metric}"] = old[metric]
            pair[f"higher_pi_{metric}"] = r[metric]
            pair[f"higher_pi_minus_baseline_{metric}"] = (
                r[metric] - old[metric] if r[metric] is not None and old[metric] is not None else None
            )
        pairs.append(pair)
    return summary, pairs


def _run_summary(runs: list[Observation]) -> tuple[list[dict], list[dict]]:
    performance, costs = [], []
    for scenario, label in product((*SCENARIOS, "matched_all"), SETTINGS):
        group = [r for r in runs if r.configuration == label and (scenario == "matched_all" or scenario == r.scenario)]
        rows = [r.row for r in group]
        performance.append({
            "scenario": scenario, "configuration": label, "runs": len(rows),
            "completed": sum(r["completed"] == "True" for r in rows),
            "numerical_failures": sum(r["completed"] == "False" for r in rows),
            "pre_motion_acquired": sum(r["pre_motion_acquired"] == "True" for r in rows),
            "min_observed_denominator": min(float(r["min_observed_denominator"]) for r in rows if r["min_observed_denominator"]),
            "min_observed_moving_denominator": min(float(r["min_observed_moving_denominator"]) for r in rows
                                                   if r["min_observed_moving_denominator"]),
            **{f"moving_max_{m}": stats(np.concatenate([run.series[m][run.series["moving"]] for run in group]))["maximum"]
               for m in PEAK_FIELDS},
        })
        costs.append({
            "scenario": scenario, "configuration": label, "runs": len(rows), "evidence": rows[0]["evidence"],
            "median_estimator_wall_s": median(float(r["estimator_wall_s"]) for r in rows),
            "median_estimator_cpu_s": median(float(r["estimator_cpu_s"]) for r in rows),
            "median_committed_consensus_iterations": median(int(r["last_committed_consensus_index"] or 0) for r in rows),
            "median_committed_euler_updates": median(int(r["last_committed_eigen_index"] or 0) for r in rows),
            "median_committed_directed_pi_packets": median(int(r["committed_directed_pi_packets"]) for r in rows),
        })
    old_cost = {(r["scenario"], r["configuration"]): r.copy() for r in costs}
    for row in costs:
        old = old_cost[row["scenario"], row["configuration"].rstrip("+")]
        for field in ("median_estimator_cpu_s", "median_committed_consensus_iterations", "median_committed_directed_pi_packets"):
            row[f"{field}_ratio_to_baseline"] = row[field] / old[field]
    return performance, costs


def margins_table(runs: list[Observation]) -> list[dict]:
    rows = []
    for scope, scenario_set in {**CALIBRATIONS, "C2_only": ("C2_2x",)}.items():
        for config, grid in product(SETTINGS, GRIDS):
            loaded = [r for r in runs if r.scenario in scenario_set and r.configuration == config]
            fields = ("positive_agent", "negative_agent", "gradient_norm_agent", "e_beta_components")
            d = {f: np.concatenate([r.series[f][r.series["moving"] & _sample_grid(r, grid)] for r in loaded]) for f in fields}
            for agent in ("network", *range(N)):
                selected = slice(None) if agent == "network" else agent
                components = d["e_beta_components"][:, selected]
                positive = stats(d["positive_agent"][:, selected])["maximum"]
                negative = stats(d["negative_agent"][:, selected])["maximum"]
                norms = stats(d["gradient_norm_agent"][:, selected])
                rows.append({
                    "calibration": scope, "configuration": config, "grid": grid, "agent_id": agent,
                    "samples": int(norms["samples"]), "gradient_unavailable_samples": int(norms["unavailable"]),
                    "delta_lambda_positive": positive, "delta_lambda_negative": negative,
                    "delta_beta_euclidean": norms["maximum"],
                    "delta_beta_x_abs": stats(abs(components[..., 0]))["maximum"],
                    "delta_beta_y_abs": stats(abs(components[..., 1]))["maximum"],
                    "delta_beta_x_positive": stats(np.maximum(components[..., 0], 0))["maximum"],
                    "delta_beta_x_negative": stats(np.maximum(-components[..., 0], 0))["maximum"],
                    "delta_beta_y_positive": stats(np.maximum(components[..., 1], 0))["maximum"],
                    "delta_beta_y_negative": stats(np.maximum(-components[..., 1], 0))["maximum"],
                })
    return rows


def _pick_margins(margins: list[dict], scope: str, label: str, spatial: str) -> tuple[np.ndarray, np.ndarray]:
    selected = {m["agent_id"]: m for m in margins
                if (m["calibration"], m["configuration"], m["grid"]) == (scope, label, "native")}
    rows = [selected[i if spatial == "per_agent" else "network"] for i in range(N)]
    return (np.array([r["delta_lambda_positive"] for r in rows], dtype=float) / N,
            np.array([r["delta_beta_euclidean"] for r in rows], dtype=float))


def _compensate(runs: list[Observation], margins: list[dict], extended: Path, output: Path) -> list[dict]:
    replay_protocol = json.loads((extended / "protocol.json").read_text())
    controller, x, u, z = _archive(replay_protocol)
    box = controller["justified_euclidean_box_bound"]
    cases = {label: [] for label in SETTINGS}
    (output / "cbf_samples").mkdir(exist_ok=True)
    for run in runs:
        if run.scenario != "C3_replay":
            continue
        label = run.configuration
        data = _reconstruct(run, controller, x, u, z)
        data["in_common_250"] = _sample_grid(run, "common_250")[run.series["moving"]]
        data["control_l1"] = np.linalg.norm(data["control"], ord=1, axis=2)
        magnitudes = {"euclidean": data["control_norm"], "l1": data["control_l1"], "actuator_bound": box}
        for calibration, spatial in product(CALIBRATIONS, ("per_agent", "network")):
            lam, grad = _pick_margins(margins, calibration, label, spatial)
            for form, magnitude in magnitudes.items():
                name = f"{calibration}_{spatial}_{form}"
                candidate = np.broadcast_to(grad * magnitude + lam, data["g_hat"].shape)
                data[f"margin_{name}"] = candidate
                data[f"tightened_residual_{name}"] = data["g_hat"] + candidate
                if np.nanmax(data["measured_residual_loss"] - candidate) > 1e-12:
                    raise ValueError("A native in-sample candidate is below the measured signed replay loss.")
        np.savez_compressed(output / "cbf_samples" / f"{run.row['run_id']}.npz", **data)
        cases[label].append(data)

    compensation, realized = [], []
    for label, records in cases.items():
        d = {key: np.concatenate([case[key] for case in records])
             for key in records[0] if isinstance(records[0][key], np.ndarray)}
        for grid in GRIDS:
            current = d["in_common_250"] if grid == "common_250" else np.ones(len(d["motion_time_s"]), dtype=bool)
            for agent in ("network", *range(N)):
                target = slice(None) if agent == "network" else agent
                identity = {"configuration": label, "evaluation_grid": grid, "agent_id": agent, "seeds": len(records)}
                for field in ("measured_residual_loss", "gradient_loss_term", "eigenvalue_loss_term", "raw_exact_slack"):
                    realized.append({**identity, "metric": field, **stats(d[field][current, target])})
                for calibration, spatial, form in product(
                    CALIBRATIONS, ("per_agent", "network"), ("euclidean", "l1", "actuator_bound"),
                ):
                    key = f"{calibration}_{spatial}_{form}"
                    margin = d[f"margin_{key}"][current, target]
                    residual = d[f"tightened_residual_{key}"][current, target]
                    exact_slack = d["raw_exact_slack"][current, target]
                    finite = np.isfinite(residual)
                    violated = finite & (residual > RAW_ROW_TOL)
                    valid = int(finite.sum())
                    compensation.append({
                        **identity, "calibration": calibration, "margin_calibration_grid": "native",
                        "spatial_margin": spatial, "norm": form, "original_controls_held": True,
                        **{f"margin_{key}": val for key, val in stats(margin).items()},
                        "valid_rows": valid, "positive_tightened_rows": int(violated.sum()),
                        "positive_tightened_fraction": float(violated.sum() / valid) if valid else None,
                        "max_tightened_residual": stats(residual)["maximum"],
                        "max_positive_tightened_residual": stats(np.maximum(residual, 0))["maximum"],
                        "min_original_exact_slack": stats(exact_slack)["minimum"],
                        "median_original_exact_slack": stats(exact_slack)["p50"],
                    })
    controller["max_raw_row_builder_verification_difference"] = max(
        row["verified_row_builder_max_abs_discrepancy"] for group in cases.values() for row in group
    )
    _write_csv(output / "compensation_comparison.csv", compensation)
    _write_csv(output / "realized_replay_residual_loss.csv", realized)
    _write_json(output / "controller_reconstruction.json", controller)
    return compensation


def analyze(runs: list[Observation], source: dict, output: Path, extended: Path) -> None:
    if len(runs) != 2 * len(source):
        raise ValueError("The new and reused run counts must match.")
    planned = _planned(output)
    native, matched = _switch_tables(runs, planned)
    switch_summary, pairs = _switch_summary(matched)
    performance, costs = _run_summary(runs)
    margins = margins_table(runs)
    for name, records in (
        ("aggregate.csv", performance), ("computational_cost.csv", costs), ("native_switch_events.csv", native),
        ("matched_switching_transients.csv", matched), ("switching_summary.csv", switch_summary),
        ("paired_switch_changes.csv", pairs), ("empirical_error_margins.csv", margins),
    ):
        _write_csv(output / name, records)
    mechanism_tables(runs, planned, output, REPRESENTATIVE_SEED)
    compensation = _compensate(runs, margins, extended, output)
    from experiments.connectivity_estimation.switching_plots import write_figures

    write_figures(runs, matched, compensation, output, REPRESENTATIVE_SEED)
    print(f"Saved Phase 3E analysis of {len(runs)} matched runs to {output}", flush=True)
