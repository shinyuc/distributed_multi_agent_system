"""Extend the saved C3 replay to observe recovery after its last physical switch."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from math import ceil
from pathlib import Path
from time import perf_counter
import csv
import json

import numpy as np

from experiments.connectivity_estimation.dynamic import (
    CONFIGURATIONS, SEEDS, Job, _aggregate, _planned_events, _reference_grid, _run_job,
)
from experiments.connectivity_estimation.run import _write_csv, _write_json
from experiments.connectivity_estimation.trajectories import (
    REPLAY_SOURCE, REPLAY_START_S, WARMUP_S, _replay, declared_switches,
)

PHASE3C = Path("outputs/connectivity_estimation/phase3c")
MIN_POST_SWITCH_S = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase3c", type=Path, default=PHASE3C)
    parser.add_argument("--source", type=Path, default=REPLAY_SOURCE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with (args.phase3c / "declared_switches.csv").open() as stream:
        last = max(float(r["motion_time_s"]) for r in csv.DictReader(stream)
                   if r["scenario"] == "C3_replay" and r["graph"] == "physical")
    end = ceil(REPLAY_START_S + last + MIN_POST_SWITCH_S)
    motion = _replay(args.source, duration_s=end - REPLAY_START_S)
    phase3c = json.loads((args.phase3c / "protocol.json").read_text())
    previous = next(g for g in phase3c["scenarios"] if g["scenario"] == motion.scenario)
    if motion.details["source_sha256"] != previous["source_sha256"]:
        raise ValueError("The extension must use the same archived controller run as Phase 3C.")
    with np.load(args.phase3c / "replay_segment.npz") as old:
        np.testing.assert_array_equal(motion.frames[:len(old["positions"])], old["positions"])
    exact_switches = declared_switches(motion)
    if any(event.motion_time_s > previous["duration_s"] for event in exact_switches):
        raise ValueError("The extended interval includes another switch; review the recovery horizon.")
    target = args.output_dir
    target.mkdir(parents=True, exist_ok=False)
    for subdir in ("reference", "series", "runs"):
        (target / subdir).mkdir()
    grid, metrics = _reference_grid(motion)
    np.savez_compressed(target / "reference" / f"{motion.scenario}.npz", **grid)
    np.savez_compressed(target / "replay_segment.npz", positions=motion.frames, dt=motion.frame_dt,
                        source_start_s=REPLAY_START_S)
    events = {label: _planned_events(motion, grid, label) for label in CONFIGURATIONS}
    _write_csv(target / "planned_sampled_switches.csv", [event for group in events.values() for event in group])
    _write_json(target / "protocol.json", {
        "phase": "3d_extended_replay", "previous_phase": str(args.phase3c),
        "selection": "first integer-second source endpoint at least two seconds after the final "
                     "original C3 physical crossing, with no additional threshold crossing",
        "warmup_s": WARMUP_S, "configurations": CONFIGURATIONS, "seeds": SEEDS,
        "motion_duration_s": motion.duration_s, "last_physical_switch_source_s": REPLAY_START_S + last,
        "endpoint_source_s": end, "graph": asdict(motion.graph),
        **motion.details, **metrics,
    })
    jobs = [Job(motion, label, seed, target, events[label]) for label, seed in product(CONFIGURATIONS, SEEDS)]
    rows, phases, switches = [], [], []
    begin = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row, phase_rows, switch_rows, initial in pool.map(_run_job, jobs):
            old_run = json.loads((args.phase3c / row["diagnostic_path"]).read_text())
            if old_run["initial_s"] != list(initial):
                raise ValueError(f"Changed initialization for {row['run_id']}.")
            with np.load(args.phase3c / row["series_path"]) as old, np.load(target / row["series_path"]) as new:
                # The extension adds time only. Every old sample must remain the same.
                for key in old.files:
                    np.testing.assert_array_equal(new[key][:len(old[key])], old[key], err_msg=key)
            rows.append(row)
            phases.extend(phase_rows)
            switches.extend(switch_rows)
            print(f"{row['run_id']} complete; original samples verified", flush=True)
    _write_json(target / "execution.json", {"workers": args.workers, "batch_wall_s": perf_counter() - begin})
    for filename, records in (("per_run.csv", rows), ("aggregate.csv", _aggregate(rows)),
                              ("phase_metrics.csv", phases), ("switch_metrics.csv", switches)):
        _write_csv(target / filename, records)


if __name__ == "__main__":
    main()
