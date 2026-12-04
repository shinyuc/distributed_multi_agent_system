"""Render representative Phase 3C trajectories and errors from saved arrays."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from experiments.connectivity_estimation.run import _write_csv
from experiments.connectivity_estimation.trajectories import Motion, WARMUP_S, declared_switches

COLORS = {"B": "#14786b", "C": "#315bb0"}
EVENT_STYLES = {"weighted": ("#9b5222", "--"), "physical": ("#8550a4", ":")}
AGENT_COLORS = plt.get_cmap("tab10").colors[:5]
TRACKING_FIELDS = (
    "motion_time", "estimated_lambda", "e_lambda", "signed_e_lambda", "overestimation", "underestimation",
    "estimated_gradient", "e_beta_agent_norm", "e_beta", "scaled_e_beta",
)


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _marks(axis, events: set[tuple[str, float]], motion: Motion, *, warmup: bool = False, legend: bool = False) -> None:
    axis.axvline(0.0, color="0.3", linewidth=0.9, label="Motion onset" if legend else None)
    for kind, (color, style) in EVENT_STYLES.items():
        for n, time in enumerate(sorted(t for k, t in events if k == kind)):
            axis.axvline(time, color=color, linestyle=style, linewidth=0.9, alpha=0.65,
                         label=f"{kind.capitalize()} switch" if n == 0 and legend else None)
    axis.set_xlim(-WARMUP_S if warmup else -0.2, motion.duration_s)
    axis.grid(alpha=0.22)


def _spatial(reference: dict, motion: Motion, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    positions = reference["positions"]
    for i, color in enumerate(AGENT_COLORS):
        x, y = positions[:, i].T
        axis.plot(x, y, color=color, label=f"Agent {i}")
        axis.scatter(x[0], y[0], s=30, facecolors="white", edgecolors=color, zorder=4)
        axis.scatter(x[-1], y[-1], s=16, color=color, zorder=4)
    for event in declared_switches(motion):
        i, j = event.edge
        center = motion.points(event.motion_time_s)[[i, j]].mean(axis=0)
        axis.scatter(*center, marker="x", s=22, color=EVENT_STYLES[event.graph][0], alpha=0.65)
    for obstacle in motion.details.get("obstacles", ()):
        axis.add_patch(Circle(obstacle["center"], obstacle["radius"], facecolor="0.9", edgecolor="0.5", zorder=0))
    bounds = positions.reshape(-1, 2)
    xlim = (bounds[:, 0].min() - 0.24, bounds[:, 0].max() + 0.24)
    ylim = (bounds[:, 1].min() - 0.10, bounds[:, 1].max() + 0.10)
    axis.set(xlim=xlim, ylim=ylim, xlabel="x (m)", ylabel="y (m)", aspect="equal")
    axis.set_title(f"{motion.scenario} physical paths")
    axis.legend(fontsize=8)
    _save(fig, path)


def _eigenvalues(reference: dict, traces: dict, events: set, motion: Motion, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for axis in axes:
        _marks(axis, events, motion, legend=axis is axes[0])
    axes[0].plot(reference["motion_time"], reference["exact_lambda"], color="k", label="Exact", linewidth=1.8)
    for label, ds in traces.items():
        time = ds["motion_time"]
        color = COLORS[label]
        for i, estimate in enumerate(ds["estimated_lambda"].T):
            axes[0].plot(time, estimate, color=color, alpha=0.52, linewidth=0.8,
                         label=f"{label} · local estimates" if i == 0 else None)
        axes[1].plot(time, ds["e_lambda"], color=color, label=label)
    axes[0].set_ylabel("Algebraic connectivity")
    axes[1].set(ylabel="Network maximum |error|", xlabel="Time since motion onset (s)")
    axes[1].set_yscale("symlog", linthresh=1e-5)
    for axis in axes:
        axis.legend(fontsize=8, ncol=3)
    _save(fig, path)


def _eigenvalue_errors(traces: dict, events: set, motion: Motion, path: Path) -> None:
    fig, axes = plt.subplots(len(traces), 2, figsize=(10, 3.2 * len(traces)), squeeze=False,
                             sharex=True, sharey="col", layout="constrained")
    for row, (label, ds) in zip(axes, traces.items()):
        time = ds["motion_time"]
        for axis in row:
            _marks(axis, events, motion)
            axis.axhline(0, color="0.4", linewidth=0.7)
        for i, values in enumerate(ds["signed_e_lambda"].T):
            row[0].plot(time, values, label=f"Agent {i}", color=AGENT_COLORS[i], linewidth=1)
        row[0].legend(fontsize=7, ncol=3)
        row[0].set_ylabel(f"{label} signed error")
        for field, legend, style in (("e_lambda", "Absolute", "-"), ("overestimation", "Over", "--"),
                                     ("underestimation", "Under", ":")):
            row[1].plot(time, ds[field], linestyle=style, label=legend)
        row[1].legend(fontsize=8, ncol=3)
        row[1].set_ylabel(f"{label} network maximum")
    for axis in axes[-1]:
        axis.set_xlabel("Time since motion onset (s)")
    _save(fig, path)


def _gradient_components(reference: dict, traces: dict, events: set, motion: Motion, path: Path) -> None:
    fig, axes = plt.subplots(5, 2, figsize=(11, 9), sharex=True, layout="constrained")
    for i, row in enumerate(axes):
        for component, axis in enumerate(row):
            _marks(axis, events, motion)
            axis.plot(reference["motion_time"], reference["exact_gradient"][:, i, component],
                      label="Exact", color="k", linewidth=1.6)
            for label, ds in traces.items():
                axis.plot(ds["motion_time"], ds["estimated_gradient"][:, i, component],
                          label=label, color=COLORS[label], linewidth=1)
            axis.set_ylabel(f"Agent {i} {'xy'[component]}")
    axes[0, 0].legend(fontsize=8, ncol=3)
    for axis in axes[-1]:
        axis.set_xlabel("Time since motion onset (s)")
    _save(fig, path)


def _gradient_errors(traces: dict, events: set, motion: Motion, path: Path) -> None:
    fig, axes = plt.subplots(len(traces), 2, figsize=(10, 3.2 * len(traces)), squeeze=False,
                             sharex=True, sharey="col", layout="constrained")
    for row, (label, ds) in zip(axes, traces.items()):
        for axis in row:
            _marks(axis, events, motion)
            axis.set_yscale("symlog", linthresh=1e-5)
        time = ds["motion_time"]
        for i, norms in enumerate(ds["e_beta_agent_norm"].T):
            row[0].plot(time, norms, label=f"Agent {i}", color=AGENT_COLORS[i], linewidth=1)
        row[0].set_ylabel(f"{label} per-agent error norm")
        row[1].plot(time, ds["e_beta"], label=r"$E_\beta$")
        row[1].plot(time, ds["scaled_e_beta"], label=r"$R E_\beta$", linestyle="--")
        row[1].set_ylabel(f"{label} network maximum")
        row[0].legend(fontsize=7, ncol=3)
        row[1].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Time since motion onset (s)")
    _save(fig, path)


def _spectral(reference: dict, events: set, motion: Motion, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
    time = reference["motion_time"]
    for axis in axes:
        _marks(axis, events, motion)
    axes[0].plot(time, reference["lower_gap"], label="Lower gap")
    axes[0].plot(time, reference["upper_gap"], label="Upper gap")
    axes[0].set_ylabel("Spectral gap")
    for level, (field, label) in enumerate((
        ("eigenvalue_valid", "Eigenvalue valid"), ("direction_valid", "Direction valid"),
        ("gradient_valid", "Gradient valid"), ("sensitive", "Sensitive"),
    )):
        axes[1].plot(time, level + 0.65 * reference[field], drawstyle="steps-post", label=label)
    axes[1].set(yticks=[0.325, 1.325, 2.325, 3.325], yticklabels=["Eigenvalue valid", "Direction valid", "Gradient valid", "Sensitive"],
                xlabel="Time since motion onset (s)")
    axes[1].text(0.99, 0.94, "High indicates true", transform=axes[1].transAxes, ha="right", va="top", fontsize=8)
    axes[0].legend(fontsize=8)
    _save(fig, path)


def _denominators(traces: dict, events: set, motion: Motion, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    _marks(axis, events, motion, warmup=True, legend=True)
    for label, ds in traces.items():
        axis.plot(ds["denominator_available_time"] - WARMUP_S, ds["min_denominator"],
                  label=label, color=COLORS[label], linewidth=1)
    axis.axhline(1e-6, color="0.5", linestyle=":", label="Required denominator floor")
    axis.set(xlabel="Availability time relative to motion onset (s)", ylabel="Minimum recorded denominator")
    axis.legend(fontsize=8, ncol=3)
    _save(fig, path)


def _cost(aggregate: list[dict], path: Path) -> None:
    names = tuple(dict.fromkeys(row["scenario"] for row in aggregate))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for axis, field, title in zip(axes, ("median_estimator_wall_s", "median_estimator_cpu_s"),
                                  ("Wall time per run", "Process CPU time per run")):
        for label, offset in (("B", -0.17), ("C", 0.17)):
            lookup = {r["scenario"]: r[field] for r in aggregate if r["configuration"] == label}
            axis.barh(np.arange(len(names)) + offset, [lookup.get(name, np.nan) for name in names],
                      height=0.30, label=label, color=COLORS[label])
        axis.set(yticks=np.arange(len(names)), yticklabels=names, xlabel="Seconds", title=title)
        axis.grid(axis="x", alpha=0.22)
        axis.legend(fontsize=8)
    _save(fig, path)


def write_figures(rows: list[dict], aggregate: list[dict], motions: tuple[Motion, ...], output: Path) -> None:
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    representatives = []
    for motion in motions:
        selected = {}
        for label in COLORS:
            matching = [row for row in rows if row["scenario"] == motion.scenario and row["configuration"] == label]
            if matching:
                representative = min(matching, key=lambda row: (not row["completed"], row["seed"]))
                representatives.append({
                    "scenario": motion.scenario, "configuration": label, "seed": representative["seed"],
                    "run_id": representative["run_id"], "series_path": representative["series_path"],
                })
                with np.load(output / representative["series_path"]) as file:
                    selected[label] = dict(file)
        if not selected:
            continue
        directory = figures / motion.scenario
        directory.mkdir(exist_ok=True)
        events = {(event.graph, event.motion_time_s) for event in declared_switches(motion)}
        with np.load(output / "reference" / f"{motion.scenario}.npz") as file:
            reference = dict(file)
        tracking = {
            label: {field: ds[field][ds["motion_time"] >= -0.2] for field in TRACKING_FIELDS}
            for label, ds in selected.items()
        }
        _spatial(reference, motion, directory / "physical_paths.png")
        _eigenvalues(reference, tracking, events, motion, directory / "algebraic_connectivity.png")
        _eigenvalue_errors(tracking, events, motion, directory / "eigenvalue_errors.png")
        _gradient_components(reference, tracking, events, motion, directory / "gradient_components.png")
        _gradient_errors(tracking, events, motion, directory / "gradient_errors.png")
        _spectral(reference, events, motion, directory / "spectral_validity.png")
        _denominators(selected, events, motion, directory / "denominators.png")
    _cost(aggregate, figures / "computational_cost.png")
    _write_csv(output / "representatives.csv", representatives)
