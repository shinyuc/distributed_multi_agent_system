"""Publication trajectory figure from saved toy data; never run the simulator."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import yaml

from analysis.analyze_toy_examples import trajectory_frames
from models.agent import AgentState
from models.environment import CircularObstacle, Environment, TargetRegion
from visualization.plotter import plot_trajectories


REPO = Path(__file__).resolve().parents[1]


def resolve_run(data: Path) -> Path:
    """Accept an experiment folder, its run folder, or trajectories.json."""
    path = data.expanduser().resolve()
    if path.is_file():
        if path.name != "trajectories.json":
            raise ValueError("The simulation data file must be trajectories.json")
        path = path.parent
    for candidate in (path, path / "run"):
        if (candidate / "trajectories.json").is_file():
            return candidate
    raise FileNotFoundError(f"No recorded trajectories.json found under {path}")


def load_scenario(run: Path, pilot: dict) -> tuple[dict, Path, str]:
    """Prefer an archived scenario/snapshot; verify the original YAML fallback.

    Analysis snapshots contain the full configuration and its original YAML
    checksum. They remain usable when that external YAML is moved or edited.
    """
    expected = pilot.get("config_sha256")
    for path in (run / "scenario.yaml", run.parent / "scenario.yaml"):
        if path.is_file():
            raw = path.read_bytes()
            if expected and hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Saved scenario checksum differs from run metadata: {path}")
            return yaml.safe_load(raw), path, "saved_scenario_yaml"
    snapshot = run / "toy_analysis" / "summary.json"
    if snapshot.is_file():
        saved = json.loads(snapshot.read_text())
        if "config" in saved:
            if expected and saved.get("config_sha256") != expected:
                raise ValueError("Saved analysis configuration belongs to a different scenario")
            return saved["config"], snapshot, "saved_analysis_configuration"
    path = Path(pilot["config"])
    path = path if path.is_absolute() else REPO / path
    raw = path.read_bytes()
    if not expected or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("No saved configuration available and original YAML checksum cannot be verified")
    return yaml.safe_load(raw), path, "checksum_verified_original_yaml"


def generate(data: Path, output_dir: Path | None = None, *, output_stem: Path | None = None,
             zoom: str = "individual"):
    if zoom not in {"individual", "together"}:
        raise ValueError("zoom must be individual or together")
    run = resolve_run(data)
    meta = json.loads((run / "run_meta.json").read_text())
    pilot = json.loads((run / "pilot_runner.json").read_text())
    cfg, config_path, config_source = load_scenario(run, pilot)
    summary = json.loads((run / "summary.json").read_text())
    num_agents = int(cfg["agents"]["num_agents"])
    if num_agents != 2:
        raise ValueError("This detail-panel layout requires a two-agent toy run")
    if float(cfg["simulation"]["dt"]) != float(meta["dt"]):
        raise ValueError("Saved configuration timestep differs from run metadata")
    completed = int(summary["steps_completed"])
    positions = np.empty((completed + 1, num_agents, 2))
    count = 0
    for step, frame in enumerate(trajectory_frames(run / "trajectories.json")):
        if step > completed:
            raise ValueError("Too many recorded trajectory frames")
        if np.shape(frame) != (num_agents, 2):
            raise ValueError("Each recorded frame must contain every agent's 2D position")
        positions[step] = frame
        count += 1
    if count != completed + 1 or not np.isfinite(positions).all():
        raise ValueError("Missing or nonfinite recorded trajectory positions")
    np.testing.assert_array_equal(positions[0], meta["initial_positions"])
    target = cfg["target"]
    sigma = target.get("Sigma")
    if sigma is None:
        shape, extent = "circle", float(target["radius"])
    else:
        matrix = np.asarray(sigma, dtype=float)
        if matrix.shape != (2, 2) or not np.allclose(matrix, matrix.T):
            raise ValueError("Target Sigma must be symmetric and 2 by 2")
        eigenvalues = np.linalg.eigvalsh(matrix)
        if not np.isfinite(eigenvalues).all() or np.min(eigenvalues) <= 0:
            raise ValueError("Target Sigma must be positive definite")
        shape = "circle" if np.isclose(eigenvalues[0], eigenvalues[1]) else "ellipse"
        extent = float(1 / np.sqrt(min(eigenvalues)))
    # Data containers only: do not initialize or run a controller/simulator.
    env = Environment(
        agents=[AgentState(i, tuple(p), (0., 0.)) for i, p in enumerate(positions[0])],
        obstacles=[CircularObstacle(tuple(o["center"]), o["radius"]) for o in cfg["obstacles"]["obstacles"]],
        target=TargetRegion(tuple(target["center"]), target["radius"], sigma))
    final_time = completed * meta["dt"]
    destination = Path(output_dir) if output_dir is not None else run.parent / "figures"
    stem = output_stem or destination / f"{shape}_trajectories_{final_time:g}s"
    # Append suffixes: with_suffix would truncate a fractional duration such as 0.5s.
    outputs = [Path(f"{stem}{suffix}") for suffix in (".pdf", ".png")]
    bounds = []
    groups = [positions.reshape(-1, 2)] if zoom == "together" else [positions[:, i] for i in range(num_agents)]
    for points in groups:
        lower, upper = points.min(axis=0), points.max(axis=0)
        span = float(max(upper-lower))
        padding = .22 * span if span else .05 * extent
        bounds.append((lower[0]-padding, upper[0]+padding, lower[1]-padding, upper[1]+padding))
    plot_trajectories(env, positions, save_path=outputs, publication=True,
                      final_time=final_time, zoom_bounds=bounds, dpi=600,
                      terminated_early=not summary["horizon_completed"])
    with (run / "trajectories.json").open("rb") as source:
        source_hash = hashlib.file_digest(source, "sha256").hexdigest()
    provenance = dict(source=str(run / "trajectories.json"), source_sha256=source_hash,
                      configuration_source=str(config_path), configuration_source_kind=config_source,
                      original_config_sha256=pilot.get("config_sha256"), scenario_config=cfg,
                      samples_per_agent=count, final_time_seconds=final_time,
                      horizon_completed=summary["horizon_completed"],
                      initial_positions=positions[0].tolist(), final_positions=positions[-1].tolist(),
                      trajectory_source="All recorded physical positions; no resimulation, reconstruction or enforced symmetry",
                      output_files=[str(p.resolve()) for p in outputs], png_dpi=600,
                      outer_target_only=True, communication_links=False, equal_aspect_all_panels=True,
                      zoom_layout=zoom)
    Path(f"{stem}.json").write_text(json.dumps(provenance, indent=2)+"\n")
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", "--run", dest="data", type=Path, required=True,
                        help="experiment directory, run directory, or recorded trajectories.json")
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--output-dir", type=Path, help="figure directory (default: experiment/figures)")
    out.add_argument("--output-stem", type=Path, help="legacy explicit filename stem, without extension")
    parser.add_argument("--zoom", choices=("individual", "together"), default="individual",
                        help="separate agent details, or one shared trajectory detail panel")
    args = parser.parse_args(argv)
    for output in generate(args.data, args.output_dir, output_stem=args.output_stem, zoom=args.zoom):
        print(output.resolve())


if __name__ == "__main__":
    main()
