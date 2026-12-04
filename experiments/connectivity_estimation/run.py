"""Run the Phase 3A pilot or Phase 3B confirmatory static estimator study."""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
import yaml

from config import load_config
from connectivity_estimation.distributed import EstimatorParameters
from connectivity_estimation.geometry import GraphParameters, Vector2, is_communication_neighbor
from connectivity_estimation.reference import ReferenceResult, connectivity_reference, weighted_connectivity_matrices
from connectivity_estimation.scheduler import EstimatorRun, RunSettings, SampleRecord, ScheduleParameters, run_static

GEOMETRIES = {
    "default_5_agents": "configs/default_5_agents.yaml",
    "A09": "experiments/feasibility_study/pilot16/configs/A09.yaml",
    "centralized_10_agents": "configs/centralized_10_agents.yaml",
    "C11": "experiments/feasibility_study/pilot16/configs/C11.yaml",
    "D02": "experiments/feasibility_study/pilot16/configs/D02.yaml",
}
FREQUENCIES = {"Baseline": (250, 750), "A": (250, 1500), "B": (250, 3000), "C": (500, 3000), "D": (1000, 3000)}
SMOKE = (("default_5_agents", "Baseline", 0), ("default_5_agents", "C", 0), ("A09", "Baseline", 2))
PILOT_GEOMETRIES = tuple(name for name in GEOMETRIES if name != "D02")
CONFIRMATORY_CONFIGURATIONS = ("B", "C")
CONFIRMATORY_SEEDS = range(10, 15)
EXTENDED_GEOMETRIES = ("C11", "D02")
CONFIRMATION_DEADLINES = (1.2, 2.0, 3.0, 4.0, 5.0, 6.2, 12.2)
STAGE_A_S = 0.2
STAGE_B_S = 1.0
NORMAL_S = 5.0
WINDOW_S = 0.5
TARGET = 1e-3
METRICS = (
    "e_lambda", "e_beta", "scaled_e_beta", "e_v", "normalization_error", "mean_error",
    "consensus_error_a", "consensus_error_b", "consensus_error_c",
)


@dataclass(frozen=True)
class Geometry:
    name: str
    path: str
    loader: str
    positions: dict[int, Vector2]
    graph: GraphParameters


@dataclass(frozen=True)
class Job:
    geometry: Geometry
    configuration: str
    seed: int
    directory: Path
    normal_s: float
    deadlines: tuple[float, ...]


def load_geometry(name: str) -> Geometry:
    path = GEOMETRIES[name]
    if name == "centralized_10_agents":
        # The simulation loader rejects its 0.20 m spacing under the
        # controller's 0.30 m safety distance. Static estimation uses the stored points.
        with Path(path).open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
        agents = raw["agents"]
        positions, count = agents["initial_positions"], agents["num_agents"]
        graph_values = raw["fast_dynamics"]
        graph = GraphParameters(graph_values["d_c"], graph_values["epsilon_c"])
        loader = "yaml.safe_load (stored geometry only)"
    else:
        config = load_config(path)
        positions, count = config.agents.initial_positions, config.agents.num_agents
        graph = GraphParameters(config.fast_dynamics.d_c, config.fast_dynamics.epsilon_c)
        loader = "config.load_config"
    if len(positions) != count:
        raise ValueError(f"Agent count does not match positions in {path}.")
    return Geometry(name, path, loader, {i: tuple(map(float, p)) for i, p in enumerate(positions)}, graph)


def _clean(value):
    """Write valid JSON while retaining missing and invalid values as null."""
    if isinstance(value, dict):
        return {key: _clean(entry) for key, entry in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(entry) for entry in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(_clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@cache
def _reference(name: str, points: tuple[Vector2, ...], graph: GraphParameters) -> ReferenceResult:
    return connectivity_reference(dict(enumerate(points)), graph=graph)


def _geometry_metadata(geometry: Geometry) -> dict:
    graph, positions = geometry.graph, geometry.positions
    reference = _reference(geometry.name, tuple(positions.values()), graph)
    ids, _, weighted_laplacian = weighted_connectivity_matrices(positions, graph=graph)
    communication_laplacian = np.zeros_like(weighted_laplacian)
    edges = []
    for i, j in combinations(ids, 2):
        displacement = tuple(b - a for a, b in zip(positions[i], positions[j]))
        if is_communication_neighbor(displacement, graph):
            edges.append((i, j))
            communication_laplacian[i, i] += 1
            communication_laplacian[j, j] += 1
            communication_laplacian[i, j] = communication_laplacian[j, i] = -1
    return {
        **asdict(geometry),
        "source_sha256": sha256(Path(geometry.path).read_bytes()).hexdigest(),
        "R": graph.d_c - graph.epsilon_c,
        "weighted_edges": reference.weighted_edges,
        "communication_edges": edges,
        "weighted_eigenvalues": np.linalg.eigvalsh(weighted_laplacian).tolist(),
        "communication_eigenvalues": np.linalg.eigvalsh(communication_laplacian).tolist(),
        "lambda_2": reference.lambda_2,
        "upper_gap": reference.spectral_gap,
        "lower_gap": reference.lower_spectral_gap,
        "case": reference.spectral_case,
        "lower_gap_sensitive": reference.lower_gap_sensitive,
        "weighted_connected": reference.weighted_connected,
        "direction_valid": reference.direction_valid,
        "gradient_valid": reference.gradient_valid,
    }


def _primary_metrics(record: SampleRecord, reference: ReferenceResult, radius: float) -> tuple:
    s = np.full(len(reference.agent_ids), np.nan)
    averaged = np.full((len(s), 3), np.nan)
    signals = averaged.copy()
    estimates = s.copy()
    gradients = np.full((len(s), 2), np.nan)
    for row in record.agents:
        i = row.agent_id  # The geometry IDs are the source YAML row indices.
        if row.s is not None:
            s[i] = row.s
        if row.references is not None:
            signals[i] = row.references.a, row.references.b, row.references.c
        if row.averages is not None:
            averaged[i] = row.averages.a, row.averages.b, row.averages.c
        if row.outputs is not None:
            if row.outputs.lambda_2 is not None:
                estimates[i] = row.outputs.lambda_2
            if row.outputs.gradient is not None:
                gradients[i] = row.outputs.gradient
    eigenvalue_error = np.max(np.abs(estimates - reference.lambda_2)) if reference.eigenvalue_valid else np.nan
    gradient_error = (np.max(np.linalg.norm(gradients - reference.gradient, axis=1))
                      if reference.gradient_valid else np.nan)
    normalized = s / math.sqrt(len(s))
    direction_error = (min(np.linalg.norm(normalized - reference.fiedler), np.linalg.norm(normalized + reference.fiedler))
                       if reference.direction_valid else np.nan)
    tracking = np.max(np.abs(averaged - np.mean(signals, axis=0)), axis=0)
    return (eigenvalue_error, gradient_error, radius * gradient_error, direction_error,
            abs(np.mean(s * s) - 1), abs(np.mean(s)), *tracking)


def _observe_denominators(run: EstimatorRun) -> tuple[dict, dict]:
    denominator_start_times, denominator_available_times, denominator_stages, denominators = [], [], [], []
    low_by_stage = {"consensus_warmup": 0, "primary": 0, "block_end": 0}
    floor = run.settings.estimator.b_min
    for record in run.records:
        stamp = record.stamp
        candidates = [row.averages.b for row in record.agents
                      if row.averages is not None and math.isfinite(row.averages.b)]
        # Keep partial samples and any terminal ratio value exposed by the failure.
        failure = run.failure
        if (failure is not None and failure.code == "invalid_denominator" and failure.value is not None
                and failure.sample == stamp.sample and failure.nominal_failure_time == stamp.nominal_availability_time
                and failure.operation == {"primary": "primary_output", "block_end": "euler_step",
                                          "consensus_warmup": "primary_output"}[stamp.output_stage]):
            candidates.append(failure.value)
        minimum = min(candidates, default=np.nan)
        low_by_stage[stamp.output_stage] += minimum <= floor
        denominator_start_times.append(stamp.sample.sample_time)
        denominator_available_times.append(stamp.nominal_availability_time)
        denominator_stages.append(stamp.output_stage)
        denominators.append(minimum)
    series = {
        "denominator_sample_time": np.array(denominator_start_times),
        "denominator_available_time": np.array(denominator_available_times),
        "denominator_stage": np.array(denominator_stages),
        "min_denominator": np.array(denominators),
    }
    return series, low_by_stage


def _observe(run: EstimatorRun, reference: ReferenceResult, radius: float) -> tuple[dict, dict]:
    series, low_by_stage = _observe_denominators(run)
    primary = [record for record in run.records if record.stamp.output_stage == "primary"]
    series["primary_index"] = np.array([record.stamp.sample.eigen_index for record in primary], dtype=int)
    series["primary_time"] = np.array([record.stamp.sample.sample_time for record in primary])
    errors = [_primary_metrics(record, reference, radius) for record in primary]
    series.update(zip(METRICS, np.asarray(errors).reshape(-1, len(METRICS)).T))
    return series, low_by_stage


def _deadline_field(deadline: float) -> str:
    return f"confirmed_by_{deadline:g}s"


def _windows(series: dict, *, f_e: int, final_index: int, scoreable: bool, deadlines: tuple[float, ...]) -> dict:
    indices = series["primary_index"]
    times = series["primary_time"]
    target_values = np.column_stack([series[k] for k in ("e_lambda", "scaled_e_beta", "e_v")])
    passing = np.all(np.isfinite(target_values) & (target_values <= TARGET), axis=1)
    span = int(WINDOW_S * f_e)
    first = None
    streak = 0
    previous = -1
    for row, (index, good) in enumerate(zip(indices, passing)):
        streak = (streak + 1 if index == previous + 1 else 1) if good else 0
        if streak == span + 1:
            first = row - span, row
            break
        previous = index
    start, confirmation = (None, None) if first is None else (float(times[first[0]]), float(times[first[1]]))
    final = indices >= final_index - span
    by_deadline = {}
    for deadline in deadlines:
        deadline_index = round((deadline - STAGE_A_S) * f_e)
        by_deadline[_deadline_field(deadline)] = (
            bool(first is not None and indices[first[1]] <= deadline_index)
            if scoreable and deadline_index <= final_index else None
        )
    return {
        "acquisition_time_s": start, "acquisition_confirmation_s": confirmation,
        "acquired_by_warmup": bool(first is not None and indices[first[1]] <= int(STAGE_B_S * f_e)) if scoreable else None,
        "acquired_by_end": first is not None if scoreable else None,
        "final_window_passed": bool(np.count_nonzero(final) == span + 1 and passing[final].all()) if scoreable else None,
        "final_window_observed_samples": int(np.count_nonzero(final)),
        "final_window_expected_samples": span + 1,
        "final_window_passing_samples": int(np.count_nonzero(passing & final)),
        **by_deadline,
    }


def _metric_stats(series: dict, warmup_index: int, expected_final: int) -> list[dict]:
    indices = series["primary_index"]
    scopes = {"all_primary": np.ones(len(indices), dtype=bool),
              "warmup_primary": indices < warmup_index, "normal_primary": indices >= warmup_index}
    result = []
    for metric in METRICS:
        for subset, included in scopes.items():
            observed = series[metric][included]
            finite = observed[np.isfinite(observed)]
            result.append({
                "metric": metric, "subset": subset, "valid_count": len(finite),
                "unavailable_count": len(observed) - len(finite),
                "maximum": float(finite.max()) if len(finite) else None,
                "rms": float(np.linalg.norm(finite) / math.sqrt(len(finite))) if len(finite) else None,
                "mean": float(finite.mean()) if len(finite) else None,
                "final_value": float(observed[-1]) if included.any() and (indices[included][-1] == expected_final
                                                                          or subset == "warmup_primary") else None,
            })
    return result


def _run_job(job: Job) -> dict:
    geometry, label, seed, directory = job.geometry, job.configuration, job.seed, job.directory
    f_e, f_cons = FREQUENCIES[label]
    schedule = ScheduleParameters(int(job.normal_s * f_e), f_e, f_cons, STAGE_A_S, STAGE_B_S)
    settings = RunSettings(EstimatorParameters(geometry.graph, len(geometry.positions)), schedule, seed)
    begin, cpu_begin = perf_counter(), process_time()
    run = run_static(geometry.positions, settings=settings)
    elapsed, cpu = perf_counter() - begin, process_time() - cpu_begin
    ref = _reference(geometry.name, tuple(geometry.positions.values()), geometry.graph)
    series, low_by_stage = _observe(run, ref, geometry.graph.d_c - geometry.graph.epsilon_c)
    final_index = run.schedule.coupled_warmup_intervals + schedule.normal_intervals
    windows = _windows(series, f_e=f_e, final_index=final_index,
                       scoreable=ref.eigenvalue_valid and ref.direction_valid and ref.gradient_valid,
                       deadlines=job.deadlines)
    stats = _metric_stats(series, run.schedule.coupled_warmup_intervals, final_index)
    observed_denominators = series["min_denominator"]
    minimum = float(np.nanmin(observed_denominators)) if np.isfinite(observed_denominators).any() else None
    failure = run.failure
    status = "numerical_failure" if failure else (
        "unscoreable_reference" if windows["acquired_by_end"] is None else
        "acquired" if windows["acquired_by_end"] else "nonconverged"
    )
    stem = f"{geometry.name}__{label}__{seed:02d}"
    row = {
        "geometry": geometry.name, "configuration": label, "seed": seed, "run_id": stem,
        "n_agents": settings.estimator.n_agents, "f_e_hz": f_e, "f_cons_hz": f_cons,
        "planned_total_time_s": STAGE_A_S + STAGE_B_S + job.normal_s,
        "pi_iterations_per_euler": run.schedule.consensus_per_interval, "completed": run.status == "completed",
        "outcome": status, "invalid_denominator_observed": any(low_by_stage.values()) or bool(
            failure and failure.code == "invalid_denominator"
        ),
        "invalid_denominator_terminal": bool(failure and failure.code == "invalid_denominator"),
        "stage_a_low_denominator_records": low_by_stage["consensus_warmup"], "min_denominator": minimum,
        "failure_time_s": failure.nominal_failure_time if failure else None, "failure_agent": failure.agent_id if failure else None,
        "failure_operation": failure.operation if failure else None, "failure_code": failure.code if failure else None,
        "failure_reason": failure.detail if failure else None, "reference_case": ref.spectral_case,
        "reference_lower_gap_sensitive": ref.lower_gap_sensitive, "exact_lambda_2": ref.lambda_2,
        "exact_lower_spectral_gap": ref.lower_spectral_gap, "exact_upper_spectral_gap": ref.spectral_gap,
        **windows,
        **{f"final_{s['metric']}": s["final_value"] for s in stats if s["subset"] == "all_primary"},
        "observed_primary_samples": len(series["primary_index"]), "expected_primary_samples": final_index + 1,
        "wall_time_s": elapsed, "cpu_time_s": cpu,
        "consensus_iterations": run.last_committed_consensus_index, "eigenvector_updates": run.last_committed_eigen_index,
        "planned_consensus_iterations": run.schedule.consensus_warmup_iterations + final_index * run.schedule.consensus_per_interval,
        "planned_eigenvector_updates": final_index,
        "diagnostic_path": f"runs/{stem}.json", "series_path": f"series/{stem}.npz",
    }
    _write_json(directory / row["diagnostic_path"], {
        "summary": row, "settings": asdict(settings), "resolved_schedule": asdict(run.schedule),
        "agent_ids": run.agent_ids, "initial_s": [r.s for r in run.records[0].agents] if run.records else [],
        "last_committed_states": {i: asdict(state) for i, state in run.last_committed_states.items()},
        "failure": asdict(failure) if failure else None, "low_denominator_records_by_stage": low_by_stage,
        "metric_statistics": stats,
    })
    np.savez_compressed(directory / row["series_path"], **series)
    return _clean(row)


def _aggregate(rows: list[dict], key: str, label: str) -> dict:
    def values(field):
        return [r[field] for r in rows if r[field] is not None]

    def summarize(field, function):
        observed = values(field)
        return float(function(observed)) if observed else None

    count = len(rows)
    failures = sum(not row["completed"] for row in rows)
    acquired = sum(value is True for value in values("acquired_by_end"))
    planned_pi = set(values("planned_consensus_iterations"))
    planned_euler = set(values("planned_eigenvector_updates"))
    return {
        "geometry": key, "configuration": label, "runs": count, "completed": count - failures,
        "numerical_failures": failures, "numerical_failure_rate": failures / count,
        "invalid_denominator_runs": sum(values("invalid_denominator_observed")),
        "invalid_denominator_failures": sum(values("invalid_denominator_terminal")),
        "nonconverged": sum(row["outcome"] == "nonconverged" for row in rows),
        "acquired_by_warmup": sum(value is True for value in values("acquired_by_warmup")),
        "acquired_by_end": acquired, "acquisition_rate": acquired / count,
        "unscoreable_acquisition": count - len(values("acquired_by_end")),
        "final_window_passes": sum(value is True for value in values("final_window_passed")),
        "min_acquisition_time_s": summarize("acquisition_time_s", min),
        "median_acquisition_time_s": summarize("acquisition_time_s", median),
        "max_acquisition_time_s": summarize("acquisition_time_s", max),
        "worst_min_denominator": summarize("min_denominator", min),
        "median_min_denominator": summarize("min_denominator", median),
        "best_min_denominator": summarize("min_denominator", max),
        **{f"{stat}_final_{metric}": summarize(f"final_{metric}", func)
           for metric in ("e_lambda", "e_beta", "scaled_e_beta", "e_v")
           for stat, func in (("median", median), ("worst", max))},
        "median_wall_time_s": summarize("wall_time_s", median),
        "median_cpu_time_s": summarize("cpu_time_s", median),
        "median_completed_wall_time_s": _completed_median(rows, "wall_time_s"),
        "median_completed_cpu_time_s": _completed_median(rows, "cpu_time_s"),
        "total_consensus_iterations": sum(values("consensus_iterations")),
        "total_eigenvector_updates": sum(values("eigenvector_updates")),
        "planned_consensus_iterations_per_run": min(planned_pi) if len(planned_pi) == 1 else None,
        "planned_eigenvector_updates_per_run": min(planned_euler) if len(planned_euler) == 1 else None,
        "planned_consensus_iterations_min": min(planned_pi),
        "planned_consensus_iterations_max": max(planned_pi),
        "planned_eigenvector_updates_min": min(planned_euler),
        "planned_eigenvector_updates_max": max(planned_euler),
    }


def _completed_median(rows: list[dict], field: str) -> float | None:
    times = [row[field] for row in rows if row["completed"]]
    return float(median(times)) if times else None


def _validate_initialization(rows: list[dict], directory: Path) -> None:
    observed = {}
    for row in rows:
        values = json.loads((directory / row["diagnostic_path"]).read_text(encoding="utf-8"))["initial_s"]
        key = row["geometry"], row["seed"]
        if len(values) != row["n_agents"] or values != observed.setdefault(key, values):
            raise RuntimeError(f"Missing or inconsistent initial estimator state for {row['run_id']}.")


def _acquisition_deadlines(rows: list[dict]) -> list[dict]:
    summary = []
    for name in (*GEOMETRIES, "all"):
        for label in CONFIRMATORY_CONFIGURATIONS:
            group = [row for row in rows if row["configuration"] == label and
                     (name == "all" or row["geometry"] == name)]
            for deadline in CONFIRMATION_DEADLINES:
                eligible = [row for row in group if row["planned_total_time_s"] >= deadline]
                if eligible:
                    outcomes = [row[_deadline_field(deadline)] for row in eligible]
                    confirmed = sum(item is True for item in outcomes)
                    summary.append({
                        "geometry": name, "configuration": label, "deadline_s": deadline,
                        "eligible_runs": len(eligible), "unscoreable": outcomes.count(None),
                        "confirmed": confirmed, "confirmation_rate": confirmed / len(eligible),
                    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--phase", choices=("3a", "3b"), default="3a")
    parser.add_argument("--smoke", action="store_true", help="Run the three predefined end-to-end checks.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.smoke and args.phase != "3a":
        parser.error("--smoke selects the Phase 3A verification cases")
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "runs").mkdir()
    (directory / "series").mkdir()
    confirmatory = args.phase == "3b"
    if confirmatory:
        cases = tuple(product(GEOMETRIES, CONFIRMATORY_CONFIGURATIONS, CONFIRMATORY_SEEDS))
    else:
        cases = SMOKE if args.smoke else tuple(product(PILOT_GEOMETRIES, FREQUENCIES, range(10)))
    geometries = {name: load_geometry(name) for name in dict.fromkeys(case[0] for case in cases)}
    normal_s = {name: 11.0 if confirmatory and name in EXTENDED_GEOMETRIES else NORMAL_S for name in geometries}
    deadlines = CONFIRMATION_DEADLINES if confirmatory else ()
    jobs = [Job(geometries[name], label, seed, directory, normal_s[name], deadlines) for name, label, seed in cases]
    started = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(_run_job, jobs), start=1):
            rows.append(row)
            if args.smoke or index % 10 == 0:
                print(f"{index}/{len(jobs)} cases recorded", flush=True)
    elapsed = perf_counter() - started
    _validate_initialization(rows, directory)
    _write_csv(directory / "per_run.csv", rows)
    groups = []
    for name in (*geometries, "all"):
        for label in FREQUENCIES:
            selected = [row for row in rows if row["configuration"] == label and (name == "all" or row["geometry"] == name)]
            if selected:
                groups.append(_aggregate(selected, name, label))
    _write_csv(directory / "aggregate.csv", groups)
    if confirmatory:
        _write_csv(directory / "acquisition_deadlines.csv", _acquisition_deadlines(rows))
    _write_json(directory / "protocol.json", {
        "phase": args.phase, "case_count": len(jobs), "smoke": args.smoke, "cases": cases,
        "frequencies_hz": {label: FREQUENCIES[label] for label in dict.fromkeys(case[1] for case in cases)},
        "static_s_by_geometry": normal_s, "confirmation_deadlines_s": deadlines,
        **({"static_s": NORMAL_S} if not confirmatory else {}),
        "warmup_s": [STAGE_A_S, STAGE_B_S], "acquisition_window_s": WINDOW_S,
        "accuracy_targets": {"e_lambda": TARGET, "scaled_e_beta": TARGET, "e_v": TARGET},
        "workers": args.workers, "batch_wall_time_s": elapsed,
        "geometries": [_geometry_metadata(geometry) for geometry in geometries.values()],
    })
    from experiments.connectivity_estimation.plots import write_figures

    write_figures(rows, groups, directory)
    print(f"Saved {len(rows)} run summaries and figures to {directory}", flush=True)


if __name__ == "__main__":
    main()
