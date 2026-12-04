"""Figures for one-sided errors, switching recovery, and CBF headroom."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"B": "#14786b", "C": "#315bb0"}
FAMILIES = (("C1_2x", "Fixed topology, double speed"),
            ("C2_2x", "Switching topology, double speed"), ("C3_replay", "Extended controller replay"))
FIGURE_SEED = 10


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _motion_slice(run, field: str, start: float = 0, end: float = np.inf):
    time = run.series["motion_time"]
    mask = (time >= start) & (time <= end)
    return time[mask], run.series[field][mask]


def _mark_switches(axis, events: list[dict], dataset: str, scenario: str) -> None:
    switches = {(e["graph"], e["event_motion_time_s"]) for e in events
                if (e["dataset"], e["scenario"], e["configuration"], e["seed"]) ==
                (dataset, scenario, "C", FIGURE_SEED)}
    for kind, when in switches:
        axis.axvline(when, color="#8550a4" if kind == "physical" else "#9b5222",
                     linestyle=":" if kind == "physical" else "--", alpha=0.55, linewidth=0.9)
    axis.grid(alpha=0.23)


def _series_figures(selected: dict, events: list[dict], directory: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharey="row", layout="constrained")
    for ax_pair, (scenario, title) in zip(axes, FAMILIES):
        for axis, label in zip(ax_pair, COLORS):
            run = selected[scenario, label]
            t, values = _motion_slice(run, "signed_e_lambda")
            axis.plot(t, values, linewidth=0.85, alpha=0.85)
            axis.axhline(0, color="0.45", linewidth=0.65)
            _mark_switches(axis, events, run.dataset, scenario)
            axis.set_title(f"{title} · {label}", fontsize=10)
            axis.set_xlim(0, t[-1])
        ax_pair[0].set_ylabel("Signed local error")
    axes[0, 0].legend([f"Agent {i}" for i in range(5)], ncol=3, fontsize=7)
    for axis in axes[-1]:
        axis.set_xlabel("Time since motion onset (s)")
    _save(fig, directory / "signed_eigenvalue_errors.png")

    for field, label, file in (("overestimation", r"$E_\lambda^+$", "network_eigenvalue_overestimation.png"),
                                ("e_beta", r"$E_\beta$ (unscaled)", "network_gradient_error.png")):
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), layout="constrained")
        for axis, (scenario, title) in zip(axes, FAMILIES):
            for config, color in COLORS.items():
                run = selected[scenario, config]
                t, values = _motion_slice(run, field)
                axis.plot(t, values, label=config, color=color, linewidth=1)
            _mark_switches(axis, events, run.dataset, scenario)
            axis.set(xlim=(0, t[-1]), ylabel=label, title=title)
        axes[0].legend(fontsize=8)
        axes[-1].set_xlabel("Time since motion onset (s)")
        _save(fig, directory / file)


def _physical_detail(selected: dict, events: list[dict], directory: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex="row", layout="constrained")
    for axes_row, scenario, title in zip(axes, ("C2_2x", "C3_replay"), ("C2 first physical addition", "Replay last physical loss")):
        for label, color in COLORS.items():
            run = selected[scenario, label]
            choices = [e for e in events if
                       (e["dataset"], e["scenario"], e["configuration"], e["seed"], e["graph"]) ==
                       (run.dataset, scenario, label, FIGURE_SEED, "physical")]
            event = next(e for e in choices if e["edges_added"]) if scenario == "C2_2x" else choices[-1]
            onset = event["event_motion_time_s"]
            for field, style in (("overestimation", "-"), ("underestimation", "--")):
                t, y = _motion_slice(run, field, onset - 0.02, onset + 0.20)
                axes_row[0].plot(1e3 * (t - onset), y, color=color, linestyle=style,
                                 label=f"{label} {'over' if field == 'overestimation' else 'under'}")
            t, y = _motion_slice(run, "e_beta", onset - 0.02, onset + 0.2)
            axes_row[1].plot(1e3 * (t - onset), y, color=color, label=label)
        for axis, ylabel in zip(axes_row, ("One-sided eigenvalue error", "Unscaled gradient error")):
            axis.axvline(0, color="0.4", linewidth=0.8)
            axis.set_title(title)
            axis.set_ylabel(ylabel)
            axis.legend(fontsize=8)
            axis.grid(alpha=0.23)
    for axis in axes[-1]:
        axis.set_xlabel("Time from sampled physical switch (ms)")
    _save(fig, directory / "physical_switch_transients.png")


def _recovery(selected: dict, events: list[dict], directory: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, layout="constrained")
    for label, color in COLORS.items():
        run = selected["C3_replay", label]
        event = next(e for e in events if e["run_id"] == run.row["run_id"] and e["dataset"] == run.dataset
                     and e["graph"] == "physical")
        onset = event["event_motion_time_s"]
        for axis, metric, envelope, ylabel in zip(
            axes, ("e_lambda", "e_beta"), ("lambda_envelope", "gradient_envelope"),
            ("Maximum absolute eigenvalue error", "Maximum unscaled gradient error"),
        ):
            t, y = _motion_slice(run, metric, onset - 0.03)
            axis.plot(t - onset, y, color=color, label=label)
            if event[envelope] is not None:
                axis.axhline(event[envelope], color=color, linestyle="--", alpha=0.6, label=f"{label} pre-switch envelope")
            if event["recovery_confirmation_elapsed_s"] is not None:
                axis.axvline(event["recovery_confirmation_elapsed_s"], color=color, linestyle=":", alpha=0.75,
                             label=f"{label} recovery confirmed")
            axis.set_ylabel(ylabel, fontsize=9)
    for axis in axes:
        axis.axvline(8.0 - onset, color="0.42", linewidth=0.85, label="Original replay endpoint")
        axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7, ncol=3)
    axes[-1].set_xlabel("Time after sampled physical switch (s)")
    _save(fig, directory / "extended_replay_recovery.png")


def _slack(replays: list, events: list[dict], controller: dict, directory: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True, layout="constrained")
    for row, label in zip(axes, COLORS):
        run, d = next((run, d) for run, d in replays if run.configuration == label and int(run.row["seed"]) == FIGURE_SEED)
        # Illustrate one actual raw row, using the agent of largest measured loss.
        _, i = np.unravel_index(np.nanargmax(d["measured_residual_loss"]), d["measured_residual_loss"].shape)
        t = d["source_time_s"]
        event = next(event for event in events if
                     (event["dataset"], event["run_id"], event["graph"]) == (run.dataset, run.row["run_id"], "physical"))
        crossing = t[0] + event["event_motion_time_s"]
        for axis in row:
            axis.plot(t, d["raw_exact_slack"][:, i], color="k", label="Exact raw slack", linewidth=1.15)
            axis.axvline(crossing, color="#8550a4", linestyle=":", linewidth=0.95)
            axis.axvline(51.0, color="0.6", linestyle="--", linewidth=0.7)
            axis.grid(alpha=0.24)
        row[0].plot(t, d["measured_residual_loss"][:, i], color="0.45", label="Measured signed loss", linewidth=1)
        box = controller["justified_euclidean_box_bound"]
        for axis, input_mode, title in zip(row, ("recorded_norm", "actuator_box"), ("Recorded input norm", f"Box norm bound {box:.2f}")):
            axis.plot(t, d[f"margin_extended_replay_per_agent_{input_mode}"][:, i],
                      label="Replay empirical margin", color="#14786b", linewidth=1.15)
            axis.plot(t, d[f"margin_all_phase3c_network_{input_mode}"][:, i],
                      label="All Phase 3C, common margin", color="#b9752d", linewidth=1.0)
            axis.set(title=f"{label}, agent {i} · {title}", ylabel="Raw CBF row units")
            axis.legend(fontsize=7, loc="best")
        row[1].set_yscale("symlog", linthresh=1e-4)
    for axis in axes[-1]:
        axis.set_xlabel("Original controller time (s)")
    _save(fig, directory / "empirical_compensation_vs_slack.png")


def write_figures(original: list, extension: list, events: list[dict], replays: list, controller: dict,
                  output: Path) -> None:
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    selected = {(run.scenario, run.configuration): run for run in (*original, *extension)
                if int(run.row["seed"]) == FIGURE_SEED}
    _series_figures(selected, events, directory)
    _physical_detail(selected, events, directory)
    _recovery(selected, events, directory)
    _slack(replays, events, controller, directory)
