"""Figures for the Phase 3E matched physical-switch and compensation comparisons."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from experiments.connectivity_estimation.characterize import Observation

COLORS = {"B": "#167467", "C": "#424eaa"}


def _style(configuration: str) -> dict:
    return {"label": configuration, "color": COLORS[configuration[0]],
            "linestyle": "-" if configuration.endswith("+") else "--", "linewidth": 1.25}


def write_figures(runs: list[Observation], switches: list[dict], compensation: list[dict],
                  output: Path, seed: int) -> None:
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, sharex="row", figsize=(10.8, 6.1), layout="constrained")
    for pair, scenario, name in zip(axes, ("C2_2x", "C3_replay"),
                                    ("Synthetic physical link addition", "Replay physical link loss")):
        for run in runs:
            if run.scenario != scenario or int(run.row["seed"]) != seed:
                continue
            options = [row for row in switches if row["run_id"] == run.row["run_id"] and row["grid"] == "native"]
            event = next(row for row in options if row["edges_added"]) if scenario == "C2_2x" else options[-1]
            time = 1000 * (run.series["motion_time"] - event["exact_window_start_s"])
            visible = (time >= -15) & (time <= 150)
            for axis, field in zip(pair, ("overestimation", "e_beta")):
                axis.plot(time[visible], run.series[field][visible], **_style(run.configuration))
        for axis, ylabel in zip(pair, ("Positive eigenvalue error", "Unscaled gradient error")):
            axis.axvline(0, color="0.35", linewidth=0.7)
            axis.set(title=name, ylabel=ylabel, xlim=(-15, 150))
            axis.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8, ncol=2)
    for axis in axes[-1]:
        axis.set_xlabel("Time since exact physical switch (ms)")
    fig.savefig(directory / "matched_physical_switches.png", dpi=145)
    plt.close(fig)

    chosen = {(row["configuration"], row["norm"]): row for row in compensation
              if (row["agent_id"], row["evaluation_grid"], row["calibration"], row["spatial_margin"]) ==
              ("network", "native", "matched_C2_C3", "network")}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 3.9), layout="constrained")
    order = ("B", "B+", "C", "C+")
    x = np.arange(len(order))
    for offset, norm, label, color in ((-0.25, "euclidean", "Recorded L2", "#167467"),
                                       (0, "l1", "Recorded L1", "#444fab"),
                                       (0.25, "actuator_bound", "Actuator bound", "#b67434")):
        rows = [chosen[key, norm] for key in order]
        left.bar(x + offset, [float(r["margin_maximum"]) for r in rows], 0.23, label=label, color=color)
        right.bar(x + offset, [100 * float(r["positive_tightened_fraction"]) for r in rows], 0.23, color=color)
    minimum = min(row["min_original_exact_slack"] for row in chosen.values())
    left.axhline(minimum, color="0.2", linestyle=":", label="Minimum exact slack")
    left.set(ylabel="Maximum empirical compensation", yscale="log")
    right.set(ylabel="Positive tightened rows at recorded inputs (%)", ylim=(0, 106))
    for axis in (left, right):
        axis.set_xticks(x, order)
        axis.grid(axis="y", alpha=0.22)
    left.legend(fontsize=8)
    fig.savefig(directory / "replay_compensation_matched_calibration.png", dpi=145)
    plt.close(fig)
