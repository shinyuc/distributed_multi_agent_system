"""The predeclared, estimator-independent motion inputs for Phase 3C."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import asin, pi, sin, sqrt
from pathlib import Path
import json

import numpy as np

from config import load_config
from connectivity_estimation.geometry import GraphParameters
from experiments.connectivity_estimation.run import load_geometry

REPLAY_SOURCE = Path("outputs/20260319_163352/trajectories.json")
REPLAY_START_S = 43.0
REPLAY_DURATION_S = 8.0
PERIOD_S = 4.0
PRESCRIBED_DURATION_S = 8.0
WARMUP_S = 6.2
REFERENCE_HZ = 500
EDGES = tuple(combinations(range(5), 2))


@dataclass(frozen=True)
class Switch:
    motion_time_s: float
    graph: str
    edge: tuple[int, int]
    action: str


@dataclass(frozen=True)
class Motion:
    scenario: str
    experiment: str
    speed: int
    duration_s: float
    graph: GraphParameters
    initial: np.ndarray
    details: dict
    amplitude: float = 0.0
    frames: np.ndarray | None = None
    frame_dt: float | None = None

    def points(self, time_s: float) -> np.ndarray:
        if not 0 <= time_s <= self.duration_s:
            raise ValueError(f"Motion time {time_s} is outside [0, {self.duration_s}].")
        if self.frames is None:
            scale = 1.0 + self.amplitude * sin(pi * self.speed * time_s / PERIOD_S)**2
            return self.initial * (1.0, scale)
        if time_s == self.duration_s:
            return self.frames[-1]
        frame = time_s / self.frame_dt
        left = min(int(frame), len(self.frames) - 2)
        w = frame - left
        return (1.0 - w) * self.frames[left] + w * self.frames[left + 1]

    def positions_at(self, time_s: float) -> dict[int, tuple[float, float]]:
        return {i: (float(x), float(y)) for i, (x, y) in enumerate(self.points(time_s))}


def edge_mask(points: np.ndarray, cutoff: float) -> np.ndarray:
    endpoints = np.array(EDGES)
    d = points[..., endpoints[:, 1], :] - points[..., endpoints[:, 0], :]
    return np.linalg.norm(d, axis=-1) < cutoff


def _binary_spectrum(mask: np.ndarray) -> np.ndarray:
    ends = np.array(EDGES)
    adjacency = np.zeros((len(mask), 5, 5))
    adjacency[:, ends[:, 0], ends[:, 1]] = adjacency[:, ends[:, 1], ends[:, 0]] = mask
    laplacian = np.eye(5) * adjacency.sum(axis=2)[:, :, None] - adjacency
    return np.linalg.eigvalsh(laplacian)


def _replay(path: Path, *, duration_s: float = REPLAY_DURATION_S) -> Motion:
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    saved = json.loads(raw)
    del raw
    scenario_path = saved["config_path"]
    if scenario_path != "configs/default_5_agents.yaml" or saved["controller_mode"] != "distributed":
        raise ValueError("The replay source must be the original distributed default five-agent run.")
    config = load_config(scenario_path)
    dt = float(saved["dt"])
    if dt != config.simulation.dt:
        raise ValueError("Saved simulation time step differs from the source configuration.")
    start = round(REPLAY_START_S / dt)
    stop = start + round(duration_s / dt)
    frames = np.array(saved["trajectories"][start:stop + 1], dtype=float)
    if frames.shape != (stop - start + 1, 5, 2) or not np.isfinite(frames).all():
        raise ValueError("The complete finite five-agent segment must exist in the saved data.")
    graph = GraphParameters(config.fast_dynamics.d_c, config.fast_dynamics.epsilon_c)
    radius = graph.d_c - graph.epsilon_c
    physical = edge_mask(frames, graph.d_c)
    weighted_support = edge_mask(frames, radius)
    if not np.allclose(_binary_spectrum(physical)[:, 1], saved["lambda2_comm"][start:stop + 1],
                       rtol=0, atol=1e-12):
        raise ValueError("Physical graph does not match the saved simulation's binary graph.")
    if not np.allclose(_binary_spectrum(weighted_support)[:, 1], saved["lambda2_cons"][start:stop + 1],
                       rtol=0, atol=1e-12):
        raise ValueError("Conservative radius does not match the saved simulation's binary graph.")
    clearances = [
        float(np.min(np.linalg.norm(frames - obstacle["center"], axis=-1) - obstacle["radius"]))
        for obstacle in config.obstacles.obstacles
    ]
    return Motion("C3_replay", "C3", 1, duration_s, graph, frames[0], {
        "scenario_config": scenario_path,
        "config_sha256": sha256(Path(scenario_path).read_bytes()).hexdigest(),
        "source_path": str(path),
        "source_sha256": digest,
        "original_dt_s": dt,
        "original_controller_mode": saved["controller_mode"],
        "original_steps": saved["steps"],
        "original_stopped_early": saved["stopped_early"],
        "source_frame_indices_inclusive": [start, stop],
        "source_time_s_inclusive": [REPLAY_START_S, REPLAY_START_S + duration_s],
        "interpolation": "piecewise linear per coordinate between recorded frames, no extrapolation",
        "segment_selection": (
            "first integer-second start of an eight-second segment with both kinds of topology change "
            "and connected weighted support at recorded frames"
            if duration_s == REPLAY_DURATION_S else "extension of the original replay at the same source start"
        ),
        "minimum_obstacle_clearance_at_source_frames": min(clearances),
        "obstacles": config.obstacles.obstacles,
        "max_agent_displacement": float(np.max(np.linalg.norm(frames[-1] - frames[0], axis=1))),
        "binary_spectra_match_saved": True,
    }, frames=frames, frame_dt=dt)


def prescribed_motions() -> tuple[Motion, ...]:
    geometry = load_geometry("default_5_agents")
    initial = np.array(list(geometry.positions.values()))
    return tuple(
        Motion(
            f"{experiment}_{speed}x", experiment, speed, PRESCRIBED_DURATION_S / speed, geometry.graph, initial,
            {
                "initial_config": geometry.path,
                "equation": "x_i(t) = x_i(0); y_i(t) = y_i(0) [1 + A sin^2(pi speed t / T)]",
                "amplitude": amplitude, "nominal_period_s": PERIOD_S,
                "path_phase_duration_at_nominal_speed_s": PRESCRIBED_DURATION_S,
                "graph_guarantee": (
                    "All initial edges at distances <= 0.75 m stay below R; all other pairs stay >= 1.0 m."
                    if experiment == "C1" else
                    "Consecutive agents on the line remain adjacent at distances <= 0.64 m, below R. "
                    "Only the two initially 0.75 m links cross either cutoff."
                ),
            }, amplitude=amplitude,
        )
        for experiment, amplitude in (("C1", 0.06), ("C2", 0.28)) for speed in (1, 2)
    )


def make_motions(path: Path) -> tuple[Motion, ...]:
    return (*prescribed_motions(), _replay(path))


def _replay_crossing(motion: Motion, edge: tuple[int, int], right: int, cutoff: float, added: bool) -> float:
    # Recorded frames bracket the crossing. Interpolate exactly as the replay callback.
    low, high = (right - 1) * motion.frame_dt, right * motion.frame_dt
    i, j = edge
    for _ in range(40):
        mid = (low + high) / 2.0
        points = motion.points(mid)
        present = np.linalg.norm(points[j] - points[i]) < cutoff
        if present == added:
            high = mid
        else:
            low = mid
    return (low + high) / 2.0


def declared_switches(motion: Motion) -> list[Switch]:
    events = []
    cutoffs = (("weighted", motion.graph.d_c - motion.graph.epsilon_c), ("physical", motion.graph.d_c))
    for kind, cutoff in cutoffs:
        if motion.frames is not None:
            masks = edge_mask(motion.frames, cutoff)
            for left, pair in zip(*np.nonzero(masks[1:] != masks[:-1])):
                added = bool(masks[left + 1, pair])
                edge = EDGES[pair]
                t = _replay_crossing(motion, edge, int(left + 1), cutoff, added)
                events.append(Switch(t, kind, edge, "added" if added else "removed"))
        elif motion.experiment == "C2":
            first = PERIOD_S / pi * asin(sqrt((cutoff / 0.75 - 1.0) / motion.amplitude))
            for cycle in (0.0, PERIOD_S):
                for t, action in ((first, "removed"), (PERIOD_S - first, "added")):
                    for edge in ((0, 2), (1, 2)):
                        events.append(Switch((cycle + t) / motion.speed, kind, edge, action))
    return sorted(events, key=lambda event: (event.motion_time_s, event.graph, event.edge))
