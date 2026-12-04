"""Phase 3E matched 3000/6000 Hz experiments and offline diagnostics."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from shutil import copyfile
from time import perf_counter
import json

import numpy as np

from connectivity_estimation.geometry import GraphParameters
from experiments.connectivity_estimation.characterize import Observation, read_csv
from experiments.connectivity_estimation.dynamic import SEEDS, Job, _run_job
from experiments.connectivity_estimation.run import _write_csv, _write_json
from experiments.connectivity_estimation.trajectories import Motion, WARMUP_S, prescribed_motions

ROOT = Path("outputs/connectivity_estimation")
SCENARIOS = ("C2_2x", "C3_replay")
SETTINGS = {"B": (250, 3000), "C": (500, 3000), "B+": (250, 6000), "C+": (500, 6000)}
NEW_SETTINGS = ("B+", "C+")
REPRESENTATIVE_SEED = 10
COMMON_HZ = 250
PEAK_WINDOW_S = 0.50
ELEVATED_LAMBDA = 0.005
ELEVATED_BETA = 0.02


def _source_rows(phase3c: Path, extended: Path) -> dict:
    paths = (phase3c, extended)
    source = {}
    for scenario, path in zip(SCENARIOS, paths):
        for row in read_csv(path / "per_run.csv"):
            if row["scenario"] == scenario:
                source[scenario, row["configuration"], int(row["seed"])] = (path, row)
    if set(source) != set(product(SCENARIOS, ("B", "C"), SEEDS)):
        raise ValueError("The matched baseline set must contain B and C and the three original seeds.")
    return source


def _events(path: Path, scenario: str, label: str) -> list[dict]:
    baseline = label.rstrip("+")
    rows = []
    for raw in read_csv(path / "planned_sampled_switches.csv"):
        if (raw["scenario"], raw["configuration"]) != (scenario, baseline):
            continue
        row = {**raw, "configuration": label, "motion_sample_index": int(raw["motion_sample_index"])}
        for field in ("before_motion_time_s", "event_motion_time_s", "first_exact_motion_time_s", "last_exact_motion_time_s"):
            row[field] = float(raw[field]) if raw[field] else None
        rows.append(row)
    return rows


def _motions(extended: Path) -> dict:
    synthetic = next(motion for motion in prescribed_motions() if motion.scenario == SCENARIOS[0])
    protocol = json.loads((extended / "protocol.json").read_text())
    with np.load(extended / "replay_segment.npz") as archive:
        frames = archive["positions"]
        dt = float(archive["dt"])
        start = float(archive["source_start_s"])
    if start != 43.0 or protocol["endpoint_source_s"] != 53 or len(frames) != 10001:
        raise ValueError("Expected the verified 43–53 s replay from Phase 3D.")
    graph = GraphParameters(protocol["graph"]["d_c"], protocol["graph"]["epsilon_c"])
    replay = Motion("C3_replay", "C3", 1, protocol["motion_duration_s"], graph, frames[0], protocol,
                    frames=frames, frame_dt=dt)
    return {motion.scenario: motion for motion in (synthetic, replay)}


def _check_saved_run(output: Path, row: dict, initial: tuple, baseline: tuple) -> dict:
    path, old_row = baseline
    old = json.loads((path / old_row["diagnostic_path"]).read_text())
    new = json.loads((output / row["diagnostic_path"]).read_text())
    assert tuple(old["initial_s"]) == initial
    expected = old["settings"]
    expected["schedule"]["f_cons_hz"] = SETTINGS[row["configuration"]][1]
    assert new["settings"] == expected
    with np.load(output / row["series_path"]) as actual, np.load(path / old_row["series_path"]) as saved:
        for field in ("positions", "primary_time", "motion_time", "exact_lambda", "exact_gradient",
                      "physical", "weighted", "lower_gap", "upper_gap"):
            np.testing.assert_array_equal(actual[field], saved[field][:len(actual[field])], err_msg=field)
    return {**row, "paired_baseline_run": old_row["run_id"], "matched_snapshot_and_settings": True}


def execute(output: Path, phase3c: Path, extended: Path, workers: int) -> None:
    source = _source_rows(phase3c, extended)
    motions = _motions(extended)
    output.mkdir(parents=True, exist_ok=False)
    for path in ("reference", "series", "runs"):
        (output / path).mkdir()
    jobs, references = [], []
    for scenario, motion in motions.items():
        origin = source[scenario, "B", SEEDS[0]][0] / "reference" / f"{scenario}.npz"
        copied = output / "reference" / origin.name
        copyfile(origin, copied)
        references.append({
            "scenario": scenario, "reference_path": str(origin), "sha256": sha256(copied.read_bytes()).hexdigest(),
            "initial_positions": motion.initial.tolist(), "duration_s": motion.duration_s, "graph": asdict(motion.graph),
            "trajectory": motion.details,
        })
        for config, seed in product(NEW_SETTINGS, SEEDS):
            baseline = source[scenario, config.rstrip("+"), seed][0]
            jobs.append(Job(motion, config, seed, output, _events(baseline, scenario, config), SETTINGS[config]))
    _write_json(output / "protocol.json", {
        "phase": "3e", "new_runs": len(jobs), "baseline_runs_reused": len(source), "seeds": SEEDS,
        "frequencies_hz": SETTINGS, "warmup_s": WARMUP_S, "workers": workers,
        "phase3c": str(phase3c), "extended_replay": str(extended), "scenarios": references,
        "native_switch_analysis": "0.10 s before and 0.50 s after the sampled switch, clipped by the next switch",
        "common_clock_hz": COMMON_HZ,
        "exact_peak_window_s": PEAK_WINDOW_S,
        "matched_physical_window": "start at first exact crossing in the sampled event cluster; clip at next "
                                   "exact switch or horizon",
        "duration_diagnostic_thresholds": {"positive_eigenvalue": ELEVATED_LAMBDA, "unscaled_gradient": ELEVATED_BETA},
        "mechanism_seed": REPRESENTATIVE_SEED,
        "margin_calibrations": "matched C2+C3 and C3 only; same three seeds and physical horizons per setting",
    })
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, _, _, initial in pool.map(_run_job, jobs):
            key = row["scenario"], row["configuration"].rstrip("+"), row["seed"]
            rows.append(_check_saved_run(output, row, initial, source[key]))
            print(f"{row['run_id']} · matched to {rows[-1]['paired_baseline_run']}", flush=True)
    _write_csv(output / "new_runs.csv", rows)
    _write_csv(output / "per_run.csv", [
        {**row, "paired_baseline_run": row.get("paired_baseline_run"),
         "matched_snapshot_and_settings": row.get("matched_snapshot_and_settings"),
         "run_source": str(path), "evidence": "reused" if not row["configuration"].endswith("+") else "new"}
        for path, row in [*source.values(), *((output, row) for row in rows)]
    ])
    planned = [_event for scenario, config in product(SCENARIOS, SETTINGS)
               for _event in _events(source[scenario, config.rstrip("+"), SEEDS[0]][0], scenario, config)]
    _write_csv(output / "planned_sampled_switches.csv", planned)
    _write_json(output / "execution.json", {"new_batch_wall_s": perf_counter() - start, "workers": workers})


def analyze(output: Path) -> None:
    protocol = json.loads((output / "protocol.json").read_text())
    phase3c, extended = Path(protocol["phase3c"]), Path(protocol["extended_replay"])
    source = _source_rows(phase3c, extended)
    from experiments.connectivity_estimation.switching_analysis import analyze as analyze_saved, load_run

    baseline = [load_run(path, row, "reused") for path, row in source.values()]
    candidate = [load_run(output, row, "new") for row in read_csv(output / "new_runs.csv")]
    runs: list[Observation] = [*baseline, *candidate]
    analyze_saved(runs, source, output, extended)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "phase3e")
    parser.add_argument("--phase3c", type=Path, default=ROOT / "phase3c")
    parser.add_argument("--extended-replay", type=Path, default=ROOT / "phase3d" / "extended_replay")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=("run", "analyze", "all"), default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage in ("run", "all"):
        execute(args.output_dir, args.phase3c, args.extended_replay, args.workers)
    if args.stage in ("analyze", "all"):
        analyze(args.output_dir)


if __name__ == "__main__":
    main()
