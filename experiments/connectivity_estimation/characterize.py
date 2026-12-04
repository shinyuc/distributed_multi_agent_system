"""Analyze the saved Phase 3C errors and the targeted Phase 3D replay."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from math import ceil, sqrt
from pathlib import Path
import csv
import json

import numpy as np

from experiments.connectivity_estimation.dynamic import RECOVERY_HOLD_S, RECOVERY_MULTIPLIER
from experiments.connectivity_estimation.run import _write_csv, _write_json
from experiments.connectivity_estimation.trajectories import WARMUP_S

ROOT = Path("outputs/connectivity_estimation")
PRE_WINDOW_S = 0.10
POST_WINDOW_S = 0.50
N = 5
CONFIGURATIONS = ("B", "C")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@dataclass(frozen=True)
class Observation:
    dataset: str
    row: dict
    series: dict[str, np.ndarray]

    @property
    def scenario(self) -> str:
        return self.row["scenario"]

    @property
    def configuration(self) -> str:
        return self.row["configuration"]


def _load(directory: Path, dataset: str) -> tuple[list[Observation], list[dict]]:
    runs = []
    for row in read_csv(directory / "per_run.csv"):
        with np.load(directory / row["series_path"]) as data:
            series = dict(data)
        signed = series["signed_e_lambda"]
        grad = np.linalg.norm(series["e_beta_components"], axis=2)
        grad[~series["gradient_valid"]] = np.nan
        series.update({
            "positive_agent": np.maximum(signed, 0), "negative_agent": np.maximum(-signed, 0),
            "gradient_norm_agent": grad,
        })
        # Verify the independently derived network extrema against Phase 3C.
        for derived, saved in (("positive_agent", "overestimation"), ("negative_agent", "underestimation"),
                               ("gradient_norm_agent", "e_beta")):
            np.testing.assert_allclose(np.max(series[derived], axis=1), series[saved], rtol=0, atol=1e-14)
        runs.append(Observation(dataset, row, series))
    events = read_csv(directory / "planned_sampled_switches.csv")
    for event in events:
        event["motion_sample_index"] = int(event["motion_sample_index"])
        for key in ("event_motion_time_s", "before_motion_time_s", "first_exact_motion_time_s", "last_exact_motion_time_s"):
            event[key] = float(event[key]) if event[key] else None
    return runs, events


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    output = {"samples": values.size, "valid": finite.size, "unavailable": values.size - finite.size}
    if len(finite):
        quantiles = np.quantile(finite, (0.05, 0.50, 0.95, 0.99))
        output.update({
            "minimum": float(finite.min()), "maximum": float(finite.max()), "mean": float(finite.mean()),
            "rms": float(np.linalg.norm(finite) / sqrt(len(finite))),
            **{key: float(value) for key, value in zip(("p05", "p50", "p95", "p99"), quantiles)},
        })
    else:
        output.update(dict.fromkeys(("minimum", "maximum", "mean", "rms", "p05", "p50", "p95", "p99")))
    return output


def _groups(runs: list[Observation]):
    dataset = runs[0].dataset
    families = tuple(dict.fromkeys(run.row["experiment"] for run in runs))
    scenarios = tuple(dict.fromkeys(run.scenario for run in runs))
    for scope in ("all", *families, *scenarios):
        for config in CONFIGURATIONS:
            selected = [run for run in runs if run.configuration == config and
                        scope in ("all", run.row["experiment"], run.scenario)]
            if selected:
                yield dataset, scope, config, selected


def _collect(runs: list[Observation], fields: tuple[str, ...], moving: bool) -> dict:
    return {field: np.concatenate([run.series[field][run.series["moving"] == moving] for run in runs])
            for field in fields}


def error_tables(runs: list[Observation]) -> tuple[list, list, list]:
    eigenvalue, gradient, agents = [], [], []
    fields = ("overestimation", "underestimation", "e_lambda", "e_beta", "scaled_e_beta", "gradient_valid",
              "positive_agent", "negative_agent", "signed_e_lambda", "gradient_norm_agent",
              "lower_gap", "upper_gap", "exact_lambda")
    for dataset, scope, config, group in _groups(runs):
        for moving in (False, True):
            d = _collect(group, fields, moving)
            identity = {"dataset": dataset, "scope": scope, "configuration": config,
                        "phase": "moving" if moving else "warmup", "runs": len(group)}
            finite = np.isfinite(d["e_lambda"])
            positive, negative = d["overestimation"][finite], d["underestimation"][finite]
            tail_cut = np.quantile(d["e_lambda"][finite], .99) if finite.any() else np.nan
            top = d["e_lambda"][finite] >= tail_cut
            for field in ("overestimation", "underestimation", "e_lambda"):
                eigenvalue.append({
                    **identity, "metric": field, **stats(d[field]),
                    "positive_dominates_samples": int((positive > negative).sum()),
                    "negative_dominates_samples": int((negative > positive).sum()),
                    "absolute_top_1pct_cutoff": float(tail_cut),
                    "positive_dominates_absolute_top_1pct": int(((positive > negative) & top).sum()),
                    "negative_dominates_absolute_top_1pct": int(((negative > positive) & top).sum()),
                })
            unavailable_reference = int((~d["gradient_valid"]).sum())
            for field in ("e_beta", "scaled_e_beta"):
                gradient.append({
                    **identity, "metric": field, **stats(d[field]), "unavailable_reference_samples": unavailable_reference,
                    "unavailable_reference_fraction": unavailable_reference / len(d[field]) if len(d[field]) else None,
                    "min_lower_gap": stats(d["lower_gap"])["minimum"], "min_upper_gap": stats(d["upper_gap"])["minimum"],
                    "max_upper_gap": stats(d["upper_gap"])["maximum"],
                })
            for i, field in product(range(N), ("positive_agent", "negative_agent", "signed_e_lambda", "gradient_norm_agent")):
                agents.append({**identity, "agent_id": i, "metric": field, **stats(d[field][:, i])})
    return eigenvalue, gradient, agents


def _event_metrics(run: Observation, events: list[dict]) -> list[dict]:
    series = run.series
    time = series["motion_time"]
    f_e = int(run.row["f_e_hz"])
    edges = sorted({event["event_motion_time_s"] for event in events})
    indices = {round(t * f_e): i for i, t in enumerate(time)}
    denom_time = series["denominator_available_time"] - WARMUP_S
    output = []
    for event in events:
        when = event["event_motion_time_s"]
        index = event["motion_sample_index"]
        next_switch = next((t for t in edges if t > when), None)
        previous = next((t for t in reversed(edges) if t < when), None)
        previous_sample, first_sample = indices.get(index - 1), indices.get(index)
        pre = (time >= when - PRE_WINDOW_S - 1e-12) & (time < when)
        if previous is not None and previous >= when - PRE_WINDOW_S:
            pre &= time > previous
        before_next = np.ones(len(time), dtype=bool) if next_switch is None else time < next_switch
        observed = (time >= when) & before_next
        post = observed & (time <= when + POST_WINDOW_S + 1e-12)
        endpoint = float(time[-1]) if len(time) else when
        model_cap = next_switch if next_switch is not None and next_switch <= endpoint else endpoint
        peak_cap = min(when + POST_WINDOW_S, model_cap)
        row = {**event, "dataset": run.dataset, "run_id": run.row["run_id"], "seed": int(run.row["seed"]),
               "previous_switch_motion_s": previous, "next_switch_motion_s": next_switch,
               "pre_window_samples": int(pre.sum()), "post_peak_window_samples": int(post.sum()),
               "post_peak_window_available_s": max(0.0, peak_cap - when),
               "post_peak_window_truncated_by_next_switch": next_switch is not None and next_switch <= min(endpoint, when + POST_WINDOW_S),
               "observation_limit_motion_s": model_cap,
               "observation_limit_reason": ("next_switch" if next_switch is not None and next_switch <= endpoint
                                            else "horizon" if run.row["completed"] == "True" else "run_failure"),
               "observed_event": first_sample is not None and previous_sample is not None}
        for field in ("e_lambda", "overestimation", "underestimation", "e_beta", "scaled_e_beta", "exact_lambda",
                      "lower_gap", "upper_gap", "primary_min_denominator"):
            values = series[field]
            valid = np.flatnonzero(post & np.isfinite(values))
            peak = valid[np.argmax(values[valid])] if len(valid) else None
            row[f"before_{field}"] = float(values[previous_sample]) if previous_sample is not None else None
            row[f"immediate_after_{field}"] = float(values[first_sample]) if first_sample is not None else None
            row[f"post_peak_{field}"] = float(values[peak]) if peak is not None else None
            row[f"time_to_peak_{field}_s"] = float(time[peak] - when) if peak is not None else None
            if field in ("exact_lambda", "lower_gap", "upper_gap"):
                row[f"post_min_{field}"] = stats(values[valid])["minimum"]
        near = (denom_time >= when - PRE_WINDOW_S - 1e-12) & (denom_time <= peak_cap + 1e-12)
        if next_switch is not None:
            near &= denom_time < next_switch
        row["min_observed_denominator"] = stats(series["min_denominator"][near])["minimum"]

        row.update(_recovery(series, pre, observed, row, f_e))
        output.append(row)
    return output


def _recovery(series: dict, pre: np.ndarray, observed: np.ndarray, event: dict, f_e: int) -> dict:
    result = {
        "recovery_status": "unavailable", "recovery_start_elapsed_s": None, "recovery_confirmation_elapsed_s": None,
        "lambda_envelope": None, "gradient_envelope": None, "elevated_sample_duration_s": None,
        "last_elevated_elapsed_s": None, "elevated_after_confirmation": None,
    }
    time = series["motion_time"][observed]
    score = np.stack((series["e_lambda"], series["e_beta"]), axis=1)
    if not pre.any() or not len(time) or not np.isfinite(score[pre]).all():
        return result
    delay = (event["time_to_peak_e_lambda_s"], event["time_to_peak_e_beta_s"])
    if any(t is None for t in delay):
        return result
    envelope = RECOVERY_MULTIPLIER * score[pre].max(axis=0) + 1e-12
    values = score[observed]
    finite = np.isfinite(values).all(axis=1)
    elevated = finite & (values > envelope).any(axis=1)
    end = event["observation_limit_motion_s"]
    dt = np.maximum(0, np.minimum(time + 1 / f_e, end) - time)
    onset = event["event_motion_time_s"]
    result.update({
        "lambda_envelope": float(envelope[0]), "gradient_envelope": float(envelope[1]),
        "elevated_sample_duration_s": float(dt[elevated].sum()),
        "last_elevated_elapsed_s": float(time[elevated][-1] - onset) if elevated.any() else None,
        "recovery_status": "censored_" + event["observation_limit_reason"],
    })
    stable = finite & ~elevated & (time >= onset + max(delay) - 1e-12)
    count = ceil(RECOVERY_HOLD_S * f_e) + 1
    first = np.flatnonzero(np.convolve(stable, np.ones(count, dtype=int), mode="valid") == count) if len(time) >= count else []
    if len(first):
        start = first[0]
        confirm = start + count - 1
        result.update({"recovery_status": "recovered", "recovery_start_elapsed_s": float(time[start] - onset),
                       "recovery_confirmation_elapsed_s": float(time[confirm] - onset),
                       "elevated_after_confirmation": bool(elevated[confirm + 1:].any())})
    return result


def gap_table(runs: list[Observation], events: list[dict]) -> list[dict]:
    output = []
    for dataset, scope, config, group in _groups(runs):
        if scope in ("all", "C1", "C2", "C3"):
            continue  # Terciles are defined within a single geometric trajectory.
        d = _collect(group, ("motion_time", "upper_gap", "lower_gap", "e_beta"), moving=True)
        phys = [e["event_motion_time_s"] for e in events if
                (e["scenario"], e["configuration"], e["graph"]) == (scope, config, "physical")]
        near = np.zeros(len(d["motion_time"]), dtype=bool)
        for onset in phys:
            delta = d["motion_time"] - onset
            near |= (delta >= 0) & (delta <= PRE_WINDOW_S + 1e-12)
        gaps = d["upper_gap"]
        thresholds = np.quantile(gaps[np.isfinite(gaps)], [1/3, 2/3])
        for bin_number, stratum in product(range(3), ("physical_post_0.10s", "outside_physical_post")):
            bin_mask = np.digitize(gaps, thresholds) == bin_number
            selected = bin_mask & (near if stratum == "physical_post_0.10s" else ~near)
            if not selected.any():
                continue
            output.append({
                "dataset": dataset, "scope": scope, "configuration": config, "stratum": stratum,
                "upper_gap_tercile": bin_number + 1,
                "min_upper_gap": stats(gaps[selected])["minimum"], "max_upper_gap": stats(gaps[selected])["maximum"],
                "min_lower_gap": stats(d["lower_gap"][selected])["minimum"],
                **stats(d["e_beta"][selected]),
            })
    return output


def margin_table(runs: list[Observation]) -> list[dict]:
    rows = []
    for dataset, scope, config, group in _groups(runs):
        d = _collect(group, ("positive_agent", "gradient_norm_agent"), moving=True)
        for i in ("network", *range(N)):
            a = slice(None) if i == "network" else i
            lam = stats(d["positive_agent"][:, a])["maximum"]
            beta = stats(d["gradient_norm_agent"][:, a])["maximum"]
            rows.append({"dataset": dataset, "scope": scope, "configuration": config, "agent_id": i,
                         "delta_lambda_positive": lam, "delta_beta_unscaled": beta,
                         "lambda_term_per_agent": lam / N if lam is not None else None})
    return rows


def _switch_summary(events: list[dict]) -> list[dict]:
    fields = ("dataset", "scenario", "configuration", "graph")
    groups = {}
    for event in events:
        key = tuple(event[field] for field in fields)
        groups.setdefault(key, []).append(event)
    summary = []
    for key, rows in groups.items():
        comparisons = {
            metric: stats(np.array([row[metric] for row in rows], dtype=float))
            for metric in ("post_peak_overestimation", "post_peak_underestimation", "post_peak_e_beta",
                           "time_to_peak_e_lambda_s", "time_to_peak_e_beta_s", "elevated_sample_duration_s",
                           "recovery_confirmation_elapsed_s", "min_observed_denominator")
        }
        summary.append({
            **dict(zip(fields, key)), "events": len(rows),
            **{name: sum(row["recovery_status"] == name for row in rows)
               for name in ("recovered", "censored_next_switch", "censored_horizon", "censored_run_failure", "unavailable")},
            **{f"{metric}_{stat}": value[stat] for metric, value in comparisons.items()
               for stat in ("minimum", "maximum", "p50")},
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3c", type=Path, default=ROOT / "phase3c")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "phase3d")
    args = parser.parse_args()
    destination = args.output_dir
    extended = destination / "extended_replay"
    original, original_events = _load(args.phase3c, "phase3c")
    extension, extension_events = _load(extended, "extended_replay")
    eigenvalue, gradient, agents = [], [], []
    event_rows, gaps, margins = [], [], []
    for runs, events in ((original, original_events), (extension, extension_events)):
        e, g, a = error_tables(runs)
        eigenvalue += e
        gradient += g
        agents += a
        for run in runs:
            planned = [row for row in events if (row["scenario"], row["configuration"]) == (run.scenario, run.configuration)]
            event_rows.extend(_event_metrics(run, planned))
        gaps.extend(gap_table(runs, events))
        margins.extend(margin_table(runs))
    replay_protocol = json.loads((extended / "protocol.json").read_text())
    _write_json(destination / "analysis_protocol.json", {
        "phase": "3d", "input_phase3c": str(args.phase3c), "extended_replay": str(extended),
        "datasets_reported_separately": True, "percentile_population": "recorded finite primary samples, within each setting",
        "warmup_motion_split_estimator_s": WARMUP_S,
        "peak_window": "from sampled switch through 0.50 s, excluding the next switch and clipped by observed end",
        "preswitch_envelope": "previous 0.10 s, after any preceding switch; multiplier 1.10 plus 1e-12",
        "recovery_time": "first sustained 0.05 s under both envelopes starting after the later post-window peak, "
                         "censored at the next sampled switch or end of observation",
        "elevated_duration": "sum of forward primary sample cells above either envelope, clipped by observation limit",
        "gradient_bounds_use_unscaled_error": True, "margin_samples": "moving primary samples only; no safety factor",
        "representative_figures": "paired seed 10; C2 first physical addition and C3 final physical loss for close-ups",
        "controller": "current raw QP row algebra and saved controls and mismatch snapshots from original replay",
        "replay": replay_protocol,
    })
    for name, records in (("eigenvalue_error_summary.csv", eigenvalue), ("gradient_error_summary.csv", gradient),
                          ("agent_error_summary.csv", agents), ("switching_transients.csv", event_rows),
                          ("switching_transient_summary.csv", _switch_summary(event_rows)),
                          ("gap_conditioned_gradient.csv", gaps), ("candidate_empirical_margins.csv", margins)):
        _write_csv(destination / name, records)
    from experiments.connectivity_estimation.residuals import evaluate_replay
    from experiments.connectivity_estimation.characterize_plots import write_figures

    controller, cbf_results = evaluate_replay(extension, margins, replay_protocol, destination)
    write_figures(original, extension, event_rows, cbf_results, controller, destination)
    print(f"Saved {len(original)} reused and {len(extension)} extended runs to {destination}", flush=True)


if __name__ == "__main__":
    main()
