"""Run the prescribed and replayed Phase 3C dynamic estimator study."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from connectivity_estimation.distributed import EstimatorParameters
from connectivity_estimation.reference import ReferenceTolerances, connectivity_reference
from connectivity_estimation.scheduler import EstimatorRun, RunSettings, ScheduleParameters, run_estimator
from experiments.connectivity_estimation.run import (
    FREQUENCIES, METRICS, STAGE_A_S, TARGET, WINDOW_S, _observe_denominators, _windows, _write_csv, _write_json,
)
from experiments.connectivity_estimation.trajectories import (
    EDGES, REFERENCE_HZ, REPLAY_SOURCE, WARMUP_S, Motion, declared_switches, edge_mask, make_motions,
)

CONFIGURATIONS = ("B", "C")
SEEDS = (10, 11, 12)
PEAK_HALF_WINDOW_S = 0.10
RECOVERY_HOLD_S = 0.05
RECOVERY_MULTIPLIER = 1.10
TRACKING_METRICS = (*METRICS, "overestimation", "underestimation", "primary_min_denominator")


def _mask(edges: tuple) -> np.ndarray:
    return np.array([edge in edges for edge in EDGES], dtype=bool)


def _reference_grid(motion: Motion) -> tuple[dict, dict]:
    # The 500 Hz grid contains both estimator clocks exactly. This is an offline
    # reference and is passed only to evaluation, after run_estimator returns.
    t = np.arange(round(motion.duration_s * REFERENCE_HZ) + 1) / REFERENCE_HZ
    points = np.array([motion.points(time) for time in t])
    graph = motion.graph
    refs = [connectivity_reference(dict(enumerate(frame)), graph=graph) for frame in points]
    grids = {
        "motion_time": t,
        "positions": points,
        "exact_lambda": np.array([r.lambda_2 for r in refs], dtype=float),
        "lower_gap": np.array([r.lower_spectral_gap for r in refs], dtype=float),
        "upper_gap": np.array([r.spectral_gap for r in refs], dtype=float),
        "spectral_case": np.array([r.spectral_case for r in refs]),
        "upper_gap_case": np.array([r.upper_gap_case or "" for r in refs]),
        "lower_gap_sensitive": np.array([r.lower_gap_sensitive is True for r in refs]),
        "direction_valid": np.array([r.direction_valid for r in refs]),
        "gradient_valid": np.array([r.gradient_valid for r in refs]),
        "eigenvalue_valid": np.array([r.eigenvalue_valid for r in refs]),
        "exact_direction": np.array([r.fiedler if r.direction_valid else np.full(5, np.nan) for r in refs]),
        "exact_gradient": np.array([r.gradient if r.gradient_valid else np.full((5, 2), np.nan) for r in refs]),
        "weighted": np.array([_mask(r.weighted_edges) for r in refs]),
        "physical": edge_mask(points, graph.d_c),
        "sensitive": np.array([r.lower_gap_sensitive is True or r.upper_gap_case == "near_repeated" for r in refs]),
    }
    if not all(r.weighted_connected and r.eigenvalue_valid and r.lambda_2 > 0 for r in refs):
        raise ValueError(f"{motion.scenario}: nonpositive or unavailable weighted connectivity on the reference grid.")
    for kind in ("physical", "weighted"):
        changed = np.any(grids[kind][1:] != grids[kind][:-1])
        if motion.experiment in ("C1", "C2") and changed != (motion.experiment == "C2"):
            raise ValueError(f"{motion.scenario}: incorrect sampled {kind} graph condition.")
    if motion.experiment == "C1" and np.ptp(grids["exact_lambda"]) <= 0:
        raise ValueError(f"{motion.scenario}: the weighted spectrum must vary.")
    return grids, {
        "min_lambda_2": float(grids["exact_lambda"].min()), "max_lambda_2": float(grids["exact_lambda"].max()),
        "min_lower_gap": float(grids["lower_gap"].min()), "min_upper_gap": float(grids["upper_gap"].min()),
        "reference_samples": len(t), "gradient_reference_unavailable_samples": int((~grids["gradient_valid"]).sum()),
        "direction_reference_unavailable_samples": int((~grids["direction_valid"]).sum()),
        "sensitive_reference_samples": int(grids["sensitive"].sum()),
    }


def _planned_events(motion: Motion, reference: dict, label: str) -> list[dict]:
    f_e, _ = FREQUENCIES[label]
    stride = REFERENCE_HZ // f_e
    declared = declared_switches(motion)
    rows = []
    for kind in ("weighted", "physical"):
        sampled = reference[kind][::stride]
        for left in np.flatnonzero(np.any(sampled[1:] != sampled[:-1], axis=1)):
            right = int(left + 1)
            before, after = float(left / f_e), right / f_e
            changed = [(EDGES[j], "added" if sampled[right, j] else "removed")
                       for j in np.flatnonzero(sampled[right] != sampled[left])]
            exact = [event.motion_time_s for event in declared
                     if event.graph == kind and (event.edge, event.action) in changed
                     and before - 1e-12 <= event.motion_time_s <= after + 1e-12]
            rows.append({
                "scenario": motion.scenario, "configuration": label, "graph": kind,
                "before_motion_time_s": before, "event_motion_time_s": after, "motion_sample_index": right,
                "edges_added": " ".join(f"{i}-{j}" for (i, j), action in changed if action == "added"),
                "edges_removed": " ".join(f"{i}-{j}" for (i, j), action in changed if action == "removed"),
                "first_exact_motion_time_s": min(exact, default=None),
                "last_exact_motion_time_s": max(exact, default=None),
            })
    return sorted(rows, key=lambda row: (row["motion_sample_index"], row["graph"]))


def _series(run: EstimatorRun, reference: dict, f_e: int, radius: float) -> tuple[dict, dict]:
    records = [record for record in run.records if record.stamp.output_stage == "primary"]
    indices = np.array([r.stamp.sample.eigen_index for r in records], dtype=int)
    warmup_index = run.schedule.coupled_warmup_intervals
    grid_index = np.maximum(indices - warmup_index, 0) * (REFERENCE_HZ // f_e)
    times = np.array([r.stamp.sample.sample_time for r in records])
    series = {name: values[grid_index] for name, values in reference.items()}
    series["primary_time"] = times
    series["primary_index"] = indices
    series["motion_time"] = (indices - warmup_index) / f_e
    series["moving"] = indices >= warmup_index
    shape = len(records), reference["exact_direction"].shape[1]
    s = np.full(shape, np.nan)
    eigenvalue = np.full(shape, np.nan)
    gradient = np.full((*shape, 2), np.nan)
    averages = np.full((*shape, 3), np.nan)
    signals = np.full((*shape, 3), np.nan)
    for t, record in enumerate(records):
        np.testing.assert_allclose(list(record.positions.values()), series["positions"][t], rtol=0, atol=2e-14)
        np.testing.assert_array_equal(_mask(record.communication_edges), series["physical"][t])
        for local in record.agents:
            i = local.agent_id
            if local.s is not None:
                s[t, i] = local.s
            if local.references is not None:
                signals[t, i] = local.references.a, local.references.b, local.references.c
            if local.averages is not None:
                averages[t, i] = local.averages.a, local.averages.b, local.averages.c
            if local.outputs is not None:
                if local.outputs.lambda_2 is not None:
                    eigenvalue[t, i] = local.outputs.lambda_2
                if local.outputs.gradient is not None:
                    gradient[t, i] = local.outputs.gradient
    signed = eigenvalue - series["exact_lambda"][:, None]
    grad_error = gradient - series["exact_gradient"]
    grad_norm = np.linalg.norm(grad_error, axis=2)
    direction = s / np.sqrt(shape[1])
    exact_v = series["exact_direction"]
    tracking = np.max(np.abs(averages - np.mean(signals, axis=1)[:, None, :]), axis=1)
    series.update({
        "estimated_lambda": eigenvalue, "estimated_gradient": gradient, "s": s,
        "signed_e_lambda": signed, "e_beta_components": grad_error, "e_beta_agent_norm": grad_norm,
        "e_lambda": np.max(np.abs(signed), axis=1), "e_beta": np.max(grad_norm, axis=1),
        "overestimation": np.maximum(np.max(signed, axis=1), 0), "underestimation": np.maximum(-np.min(signed, axis=1), 0),
        "scaled_e_beta": radius * np.max(grad_norm, axis=1),
        "e_v": np.minimum(np.linalg.norm(direction - exact_v, axis=1), np.linalg.norm(direction + exact_v, axis=1)),
        "normalization_error": np.abs(np.mean(s*s, axis=1) - 1.0), "mean_error": np.abs(np.mean(s, axis=1)),
        "consensus_error_a": tracking[:, 0], "consensus_error_b": tracking[:, 1], "consensus_error_c": tracking[:, 2],
        "reference_signals": signals, "consensus_outputs": averages,
        "primary_min_denominator": np.min(averages[:, :, 1], axis=1),
    })
    denominators, low_by_stage = _observe_denominators(run)
    series.update(denominators)
    return series, low_by_stage


def _summary_stats(values: np.ndarray) -> tuple:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return 0, None, None, None, None
    return len(finite), float(finite.min()), float(finite.max()), float(finite.mean()), float(
        np.linalg.norm(finite) / np.sqrt(len(finite))
    )


def _phase_rows(series: dict, run_id: str, warmup_index: int, end_index: int) -> list[dict]:
    rows = []
    for phase, mask, expected, endpoint in (
        ("warmup", ~series["moving"], warmup_index, warmup_index - 1),
        ("moving", series["moving"], end_index - warmup_index + 1, end_index),
    ):
        indices = series["primary_index"][mask]
        for metric in TRACKING_METRICS:
            values = series[metric][mask]
            valid, minimum, maximum, mean, rms = _summary_stats(values)
            rows.append({
                "run_id": run_id, "phase": phase, "metric": metric, "expected_primary_samples": expected,
                "recorded_primary_samples": len(indices), "valid_samples": valid,
                "unavailable_samples": len(indices) - valid, "minimum": minimum, "maximum": maximum,
                "mean": mean, "rms": rms,
                "scheduled_final_value": float(values[-1]) if len(indices) and indices[-1] == endpoint else None,
            })
    return rows


def _event_rows(series: dict, events: list[dict], run_id: str, f_e: int) -> list[dict]:
    motion_time = series["motion_time"]
    events_times = sorted({event["event_motion_time_s"] for event in events})
    times = series["denominator_available_time"] - WARMUP_S
    by_index = dict(zip(np.rint(motion_time * f_e).astype(int), range(len(motion_time))))
    result = []
    for event in events:
        when = event["event_motion_time_s"]
        index = event["motion_sample_index"]
        before, after = by_index.get(index - 1), by_index.get(index)
        window = (motion_time >= when - PEAK_HALF_WINDOW_S - 1e-12) & (motion_time <= when + PEAK_HALF_WINDOW_S + 1e-12)
        pre = window & (motion_time < when)
        row = {**event, "run_id": run_id, "observed_switch": after is not None and before is not None,
               "peak_window_primary_samples": int(window.sum())}
        for metric in ("e_lambda", "e_beta", "scaled_e_beta", "lower_gap", "upper_gap", "exact_lambda",
                       "primary_min_denominator", "overestimation", "underestimation"):
            values = series[metric]
            valid, low, high, _, _ = _summary_stats(values[window])
            row[f"before_{metric}"] = float(values[before]) if before is not None else None
            row[f"after_{metric}"] = float(values[after]) if after is not None else None
            row[f"valid_{metric}_samples"] = valid
            row[f"peak_{metric}"] = high
            if metric in ("lower_gap", "upper_gap", "primary_min_denominator"):
                row[f"min_{metric}"] = low
        denom_window = np.abs(times - when) <= PEAK_HALF_WINDOW_S + 1e-12
        _, row["min_observed_denominator"], _, _, _ = _summary_stats(series["min_denominator"][denom_window])
        next_switch = next((later for later in events_times if later > when), None)
        observed = motion_time >= when
        if next_switch is not None:
            observed &= motion_time < next_switch
        score = np.column_stack((series["e_lambda"], series["scaled_e_beta"]))
        status = "not_evaluated"
        recovery_start = recovery_confirmed = None
        thresholds = np.full(2, np.nan)
        if after is not None and pre.any() and np.isfinite(score[pre]).all():
            thresholds = RECOVERY_MULTIPLIER * np.max(score[pre], axis=0) + 1e-12
            available = np.isfinite(score[observed]).all(axis=1)
            good = available & (score[observed] <= thresholds).all(axis=1)
            count = ceil(RECOVERY_HOLD_S * f_e) + 1
            status = "not_observed"
            if len(good) >= count:
                starts = np.flatnonzero(np.convolve(good, np.ones(count), mode="valid") == count)
                if len(starts):
                    interval = motion_time[observed]
                    recovery_start = float(interval[starts[0]] - when)
                    recovery_confirmed = float(interval[starts[0] + count - 1] - when)
                    status = "recovered"
        row.update({
            "pre_window_primary_samples": int(pre.sum()),
            "recovery_lambda_envelope": float(thresholds[0]), "recovery_scaled_gradient_envelope": float(thresholds[1]),
            "recovery_status": status, "recovery_start_elapsed_s": recovery_start,
            "recovery_confirmation_elapsed_s": recovery_confirmed,
            "recovery_observed_until_motion_s": float(motion_time[observed][-1]) if observed.any() else None,
        })
        result.append(row)
    return result


@dataclass(frozen=True)
class Job:
    motion: Motion
    label: str
    seed: int
    output: Path
    events: list[dict]
    frequencies: tuple[int, int] | None = None


def _run_job(job: Job) -> tuple[dict, list[dict], list[dict], tuple]:
    motion, label, seed = job.motion, job.label, job.seed
    f_e, f_cons = FREQUENCIES[label] if job.frequencies is None else job.frequencies
    schedule = ScheduleParameters(round(motion.duration_s * f_e), f_e, f_cons, STAGE_A_S, WARMUP_S - STAGE_A_S)
    settings = RunSettings(EstimatorParameters(motion.graph, 5), schedule, seed)
    wall_start, cpu_start = perf_counter(), process_time()
    run = run_estimator(positions_at=motion.positions_at, settings=settings)
    wall, cpu = perf_counter() - wall_start, process_time() - cpu_start
    with np.load(job.output / "reference" / f"{motion.scenario}.npz") as data:
        reference = dict(data)
    radius = motion.graph.d_c - motion.graph.epsilon_c
    series, low_by_stage = _series(run, reference, f_e, radius)
    warm_n = run.schedule.coupled_warmup_intervals
    final_index = warm_n + schedule.normal_intervals
    assert run.schedule.motion_start_time == WARMUP_S
    warm = series["primary_index"] <= warm_n  # Include the stationary motion-onset boundary.
    warm_metrics = {field: series[field][warm] for field in ("primary_index", "primary_time", "e_lambda", "scaled_e_beta", "e_v")}
    windows = _windows(warm_metrics, f_e=f_e, final_index=warm_n, deadlines=(),
                       scoreable=bool(reference["eigenvalue_valid"][0] and reference["direction_valid"][0]
                                      and reference["gradient_valid"][0]))
    moving = series["moving"]
    run_id = f"{motion.scenario}__{label}__{seed:02d}"
    phase_rows = _phase_rows(series, run_id, warm_n, final_index)
    switched = _event_rows(series, job.events, run_id, f_e)
    indices = np.arange(final_index)
    per_interval = run.schedule.consensus_per_interval
    k = run.last_committed_consensus_index or 0
    k_a = run.schedule.consensus_warmup_iterations
    steps = np.clip(k - (k_a + indices * per_interval), 0, per_interval)
    comm_counts = reference["physical"].sum(axis=1)
    directed_comm = 2 * (min(k, k_a) * comm_counts[0]
                         + np.dot(steps, comm_counts[np.maximum(indices - warm_n, 0) * (REFERENCE_HZ // f_e)]))
    failure = run.failure
    initial = tuple(row.s for row in run.records[0].agents) if run.records else ()
    _, min_denom, _, _, _ = _summary_stats(series["min_denominator"])
    _, min_moving, _, _, _ = _summary_stats(
        series["min_denominator"][series["denominator_sample_time"] >= WARMUP_S]
    )
    row = {
        "run_id": run_id, "scenario": motion.scenario, "experiment": motion.experiment, "speed_multiplier": motion.speed,
        "configuration": label, "seed": seed, "completed": run.status == "completed", "f_e_hz": f_e, "f_cons_hz": f_cons,
        "motion_onset_s": WARMUP_S, "motion_duration_s": motion.duration_s,
        "pre_motion_acquired": windows["acquired_by_end"],
        "pre_motion_acquisition_start_s": windows["acquisition_time_s"],
        "pre_motion_acquisition_confirmed_s": windows["acquisition_confirmation_s"],
        "pre_motion_final_window_passed": windows["final_window_passed"],
        "min_observed_denominator": min_denom, "min_observed_moving_denominator": min_moving,
        "invalid_denominator": any(low_by_stage.values()) or bool(failure and failure.code == "invalid_denominator"),
        "failure_code": failure.code if failure else None, "failure_operation": failure.operation if failure else None,
        "failure_time_s": failure.nominal_failure_time if failure else None, "failure_agent": failure.agent_id if failure else None,
        "failure_reason": failure.detail if failure else None,
        "moving_primary_samples": int(moving.sum()), "scheduled_moving_primary_samples": schedule.normal_intervals + 1,
        "moving_unavailable_gradient_reference_samples": int((moving & ~series["gradient_valid"]).sum()),
        "moving_unavailable_direction_reference_samples": int((moving & ~series["direction_valid"]).sum()),
        "moving_sensitive_samples": int((moving & series["sensitive"]).sum()),
        "last_committed_consensus_index": run.last_committed_consensus_index,
        "last_committed_eigen_index": run.last_committed_eigen_index,
        "planned_consensus_iterations": k_a + final_index * per_interval, "planned_euler_updates": final_index,
        "committed_directed_pi_packets": int(directed_comm),
        "estimator_wall_s": wall, "estimator_cpu_s": cpu,
        "series_path": f"series/{run_id}.npz", "diagnostic_path": f"runs/{run_id}.json",
    }
    for scope in ("warmup", "moving"):
        row.update({f"{scope}_peak_{item['metric']}": item["maximum"] for item in phase_rows if item["phase"] == scope})
    _write_json(job.output / row["diagnostic_path"], {
        "summary": row, "settings": asdict(settings), "resolved_schedule": asdict(run.schedule),
        "agent_ids": run.agent_ids, "initial_s": initial,
        "last_committed_states": {i: asdict(state) for i, state in run.last_committed_states.items()},
        "failure": asdict(failure) if failure else None, "low_denominator_records_by_stage": low_by_stage,
    })
    np.savez_compressed(job.output / row["series_path"], **series)
    return row, phase_rows, switched, initial


def _aggregate(rows: list[dict]) -> list[dict]:
    groups = []
    for name, label in dict.fromkeys((r["scenario"], r["configuration"]) for r in rows):
        subset = [r for r in rows if (r["scenario"], r["configuration"]) == (name, label)]
        def reduce(field, fn):
            found = [r[field] for r in subset if r[field] is not None]
            return fn(found) if found else None

        completed = sum(r["completed"] for r in subset)
        sample_count = sum(r["moving_primary_samples"] for r in subset)
        missing = sum(r["moving_unavailable_gradient_reference_samples"] for r in subset)
        groups.append({
            "scenario": name, "configuration": label, "runs": len(subset), "completed": completed,
            "numerical_failures": len(subset) - completed, "numerical_failure_rate": 1 - completed / len(subset),
            "pre_motion_acquired": sum(r["pre_motion_acquired"] is True for r in subset),
            "moving_primary_samples": sample_count, "moving_unavailable_gradient_reference_samples": missing,
            "moving_unavailable_gradient_reference_fraction": missing / sample_count if sample_count else None,
            "moving_unavailable_direction_reference_samples": sum(
                r["moving_unavailable_direction_reference_samples"] for r in subset
            ),
            "moving_sensitive_samples": sum(r["moving_sensitive_samples"] for r in subset),
            "min_observed_denominator": reduce("min_observed_denominator", min),
            "min_observed_moving_denominator": reduce("min_observed_moving_denominator", min),
            **{f"{scope}_max_{metric}": reduce(f"{scope}_peak_{metric}", max)
               for scope in ("warmup", "moving") for metric in TRACKING_METRICS if metric != "primary_min_denominator"},
            **{f"median_estimator_{clock}_s": reduce(f"estimator_{clock}_s", median) for clock in ("wall", "cpu")},
            "total_committed_pi_iterations": sum(r["last_committed_consensus_index"] or 0 for r in subset),
            "total_committed_euler_updates": sum(r["last_committed_eigen_index"] or 0 for r in subset),
            "total_committed_directed_pi_packets": sum(r["committed_directed_pi_packets"] for r in subset),
        })
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay-source", type=Path, default=REPLAY_SOURCE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    for subdir in ("reference", "runs", "series"):
        (output / subdir).mkdir()
    motions = make_motions(args.replay_source)
    jobs, geometry_rows, planned, declared = [], [], [], []
    for motion in motions:
        grid, info = _reference_grid(motion)
        np.savez_compressed(output / "reference" / f"{motion.scenario}.npz", **grid)
        by_label = {label: _planned_events(motion, grid, label) for label in CONFIGURATIONS}
        planned.extend(event for events in by_label.values() for event in events)
        for event in declared_switches(motion):
            row = {"scenario": motion.scenario, **asdict(event)}
            for label in CONFIGURATIONS:
                time = event.motion_time_s
                edge_name = f"{event.edge[0]}-{event.edge[1]}"
                row[f"detected_{label}"] = any(
                    e["graph"] == event.graph and edge_name in e[f"edges_{event.action}"].split()
                    and e["before_motion_time_s"] - 1e-12 <= time <= e["event_motion_time_s"] + 1e-12
                    for e in by_label[label]
                )
            declared.append(row)
        geometry_rows.append({
            "scenario": motion.scenario, "experiment": motion.experiment, "speed": motion.speed,
            "duration_s": motion.duration_s, "initial_positions": motion.initial.tolist(),
            "graph": asdict(motion.graph), "R": motion.graph.d_c - motion.graph.epsilon_c,
            **motion.details, **info,
        })
        for label, seed in product(CONFIGURATIONS, SEEDS):
            if not args.smoke or (motion.scenario, label, seed) in {
                ("C1_1x", "B", 10), ("C2_2x", "C", 10), ("C3_replay", "C", 10),
            }:
                jobs.append(Job(motion, label, seed, output, by_label[label]))
        if motion.frames is not None:
            np.savez_compressed(output / "replay_segment.npz", positions=motion.frames, dt=motion.frame_dt,
                                source_start_s=motion.details["source_time_s_inclusive"][0])
    _write_csv(output / "planned_sampled_switches.csv", planned)
    _write_csv(output / "declared_switches.csv", declared)
    _write_json(output / "protocol.json", {
        "phase": "3c", "case_count": len(jobs), "smoke": args.smoke, "workers": args.workers,
        "cases": [(job.motion.scenario, job.label, job.seed) for job in jobs],
        "settings": {label: {"eigenvector_hz": FREQUENCIES[label][0], "consensus_hz": FREQUENCIES[label][1],
                             "estimator": asdict(EstimatorParameters(motions[0].graph, 5))} for label in CONFIGURATIONS},
        "scenarios": geometry_rows, "agent_ids": list(range(5)), "edge_order": EDGES,
        "warmup": {"consensus_only_s": STAGE_A_S, "coupled_s": WARMUP_S - STAGE_A_S, "motion_onset_s": WARMUP_S},
        "static_acquisition": {"thresholds": {"e_lambda": TARGET, "scaled_e_beta": TARGET, "e_v": TARGET},
                               "sustained_window_s": WINDOW_S},
        "reference_tolerances": asdict(ReferenceTolerances()), "reference_grid_hz": REFERENCE_HZ,
        "representative_rule": "lowest completed seed per scenario and setting, otherwise lowest failed seed",
        "events": {"peak_half_window_s": PEAK_HALF_WINDOW_S, "recovery_hold_s": RECOVERY_HOLD_S,
                   "recovery_definition": "both error metrics within 1.10 times their maxima in the preceding 0.10 s "
                   "plus absolute 1e-12 for 0.05 s, before the next sampled switch or end of observation"},
        "denominator_coverage": "reported Stage A, primary and block-end diagnostics plus surfaced terminal ratios; "
                                "intermediate PI substeps are not sampled",
    })
    print(f"Preflight complete. Starting {len(jobs)} cases.", flush=True)
    rows, phases, events, initial = [], [], [], {}
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for count, (row, phase_rows, event_rows, initial_s) in enumerate(executor.map(_run_job, jobs), start=1):
            if initial_s:
                key = row["scenario"], row["seed"]
                if initial.setdefault(key, initial_s) != initial_s:
                    raise RuntimeError(f"Paired initialization mismatch for {key}.")
            rows.append(row)
            phases.extend(phase_rows)
            events.extend(event_rows)
            if count % 5 == 0 or args.smoke or count == len(jobs):
                print(f"{count}/{len(jobs)} cases recorded", flush=True)
    _write_json(output / "execution.json", {"workers": args.workers, "batch_wall_s": perf_counter() - started})
    aggregate = _aggregate(rows)
    for path, records in (("per_run.csv", rows), ("phase_metrics.csv", phases), ("switch_metrics.csv", events),
                          ("aggregate.csv", aggregate)):
        if records:
            _write_csv(output / path, records)
    from experiments.connectivity_estimation.dynamic_plots import write_figures

    write_figures(rows, aggregate, motions, output)
    print(f"Saved Phase 3C results to {output}", flush=True)


if __name__ == "__main__":
    main()
