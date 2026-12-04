"""Plot Phase 3A summaries and deterministic representative traces."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

LABELS = ("Baseline", "A", "B", "C", "D")
COLORS = dict(zip(LABELS, plt.get_cmap("tab10").colors))


def _panels(rows: list[dict], ylabel: str):
    geometries = tuple(dict.fromkeys(row["geometry"] for row in rows))
    figure, axes = plt.subplots((len(geometries) + 1) // 2, 2, figsize=(11, 3.8 * ((len(geometries) + 1) // 2)),
                               squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.set_visible(False)
    panels = dict(zip(geometries, axes.flat))
    for geometry, axis in panels.items():
        axis.set_visible(True)
        axis.set_title(geometry.replace("_", " "))
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    return figure, panels


def _save(figure, path: Path) -> None:
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _rates(groups: list[dict], directory: Path, field: str, ylabel: str) -> None:
    figure, panels = _panels(groups, ylabel)
    for geometry, axis in panels.items():
        runs = [row for row in groups if row["geometry"] == geometry]
        labels = [row["configuration"] for row in runs]
        heights = [100 * row[field] for row in runs]
        bars = axis.bar(labels, heights, color=[COLORS[label] for label in labels])
        axis.bar_label(bars, [f"{value:.0f}%" for value in heights], padding=2)
        axis.set_ylim(0, 112)
    _save(figure, directory / f"{field}.png")


def _distribution(rows: list[dict], directory: Path, field: str, ylabel: str) -> None:
    figure, panels = _panels(rows, ylabel)
    labels = [label for label in LABELS if any(row["configuration"] == label for row in rows)]
    for geometry, axis in panels.items():
        for index, label in enumerate(labels):
            values = [row[field] for row in rows
                      if row["geometry"] == geometry and row["configuration"] == label and row[field] is not None]
            if values:
                offsets = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else np.zeros(1)
                axis.scatter(index + offsets, sorted(values), color=COLORS[label], alpha=0.65, s=20)
                axis.hlines(np.median(values), index - 0.25, index + 0.25, colors=COLORS[label], linewidth=2)
        axis.set_xticks(range(len(labels)), labels)
        if field == "min_denominator":
            axis.set_yscale("symlog", linthresh=1e-4)
            axis.axhline(1e-6, color="0.4", linestyle=":")
        else:
            axis.axhline(1.2, color="0.4", linestyle=":")
    _save(figure, directory / f"{field}.png")


def _choose(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    accuracy = []
    denominator = []
    for geometry in dict.fromkeys(row["geometry"] for row in rows):
        for label in LABELS:
            matching = sorted((row for row in rows if (row["geometry"], row["configuration"]) == (geometry, label)),
                              key=lambda row: row["seed"])
            if not matching:
                continue
            completed = [row for row in matching if row["completed"]]
            failed = [row for row in matching if not row["completed"]]
            acquired = [row for row in completed if row["acquired_by_end"]]
            accuracy.append((acquired or completed or failed)[0])
            denominator.extend(group[0] for group in (completed, failed) if group)
    return accuracy, denominator


def _traces(rows: list[dict], output: Path, *, field: str, ylabel: str) -> None:
    figure, panels = _panels(rows, ylabel)
    denominator = field == "min_denominator"
    for row in rows:
        axis = panels[row["geometry"]]
        style = "-" if row["completed"] else "--"
        label = f'{row["configuration"]} · seed {row["seed"]}'
        with np.load(output / row["series_path"]) as series:
            time = series["denominator_available_time" if denominator else "primary_time"]
            error = series[field]
            axis.plot(time, error, style, color=COLORS[row["configuration"]], label=label, linewidth=1.1)
            if denominator and not row["completed"] and len(time) and np.isfinite(error[-1]):
                axis.scatter(time[-1], error[-1], color=COLORS[row["configuration"]], marker="x", zorder=3)
    for geometry, axis in panels.items():
        axis.set_yscale("symlog", linthresh=1e-4 if denominator else 1e-8)
        axis.axhline(1e-6 if denominator else 1e-3, color="0.4", linestyle=":")
        axis.axvline(1.2, color="0.5", linestyle=":")
        axis.set_xlim(0, max(row["planned_total_time_s"] for row in rows if row["geometry"] == geometry))
        axis.set_xlabel("Estimator time (s)")
        axis.legend(fontsize=7, ncol=2)
    _save(figure, output / "figures" / f"{field}_trajectories.png")


def _costs(groups: list[dict], directory: Path) -> None:
    figure, panels = _panels(groups, "Median estimator time (s)")
    for geometry, axis in panels.items():
        matching = [row for row in groups if row["geometry"] == geometry]
        x = np.arange(len(matching))
        wall = np.array([row["median_completed_wall_time_s"] for row in matching], dtype=float)
        cpu = np.array([row["median_completed_cpu_time_s"] for row in matching], dtype=float)
        axis.bar(x - 0.18, wall, width=0.35, color="#3668a0", label="Wall")
        axis.bar(x + 0.18, cpu, width=0.35, color="#c87832", label="Process CPU")
        axis.set_xticks(x, [row["configuration"] for row in matching])
        axis.legend(fontsize=8)
    _save(figure, directory / "computational_cost.png")


def write_figures(rows: list[dict], aggregates: list[dict], output: Path) -> None:
    from experiments.connectivity_estimation.run import _write_csv

    directory = output / "figures"
    directory.mkdir()
    groups = [row for row in aggregates if row["geometry"] != "all"]
    _rates(groups, directory, "numerical_failure_rate", "Numerical failure rate (%)")
    _rates(groups, directory, "acquisition_rate", "Acquisition success rate (%)")
    _distribution(rows, directory, "acquisition_time_s", "Acquisition window start (s)")
    _distribution(rows, directory, "min_denominator", "Minimum recorded denominator")
    if set(row["configuration"] for row in groups) == {"B", "C"}:
        _costs(groups, directory)
    accuracy, denominator = _choose(rows)
    _traces(accuracy, output, field="e_lambda", ylabel="Maximum eigenvalue error")
    _traces(accuracy, output, field="scaled_e_beta", ylabel="Maximum scaled gradient error")
    _traces(denominator, output, field="min_denominator", ylabel="Minimum recorded denominator")
    _write_csv(output / "representatives.csv", [
        {"plot": kind, "geometry": row["geometry"], "configuration": row["configuration"],
         "seed": row["seed"], "outcome": row["outcome"], "series_path": row["series_path"]}
        for kind, records in (("eigenvalue_and_gradient", accuracy), ("denominator", denominator))
        for row in records
    ])
