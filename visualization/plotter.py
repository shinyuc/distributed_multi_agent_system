"""Static trajectory plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from models.environment import Environment
from utils.init_generator import InitRegion


def _add_region_ellipse(
    ax: plt.Axes,
    region: InitRegion,
) -> None:
    """Draw an ellipsoidal region defined by (x-c)^T Sigma (x-c) <= radius^2."""

    sigma_np = np.asarray(region.Sigma, dtype=float)
    if sigma_np.shape != (2, 2):
        return

    evals, evecs = np.linalg.eigh(sigma_np)
    if not np.all(evals > 0):
        return

    axes = float(region.radius) / np.sqrt(evals)
    angle_deg = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
    ax.add_patch(
        Ellipse(
            xy=tuple(region.center),
            width=2.0 * float(axes[0]),
            height=2.0 * float(axes[1]),
            angle=angle_deg,
            facecolor="tab:blue",
            edgecolor="tab:blue",
            alpha=0.12,
            linestyle="--",
            linewidth=1.5,
        )
    )


def plot_trajectories(
    env: Environment,
    trajectories: list[list[tuple[float, float]]],
    init_region: InitRegion | None = None,
    save_path: str | Path | list[str | Path] | None = None,
    show: bool = False,
    status_text: str | None = None,
    terminated_early: bool = False,
    *,
    publication: bool = False,
    final_time: float | None = None,
    zoom_bounds: list[tuple[float, float, float, float]] | None = None,
    dpi: int = 200,
) -> None:
    """Plot multi-agent trajectories in a 2D environment.

    Args:
        env: Environment containing agents, obstacles, and target region.
        trajectories: trajectories[t][i] = (x, y) position of agent i at time t.
        status_text: completion/termination line shown under the title.
        terminated_early: if True, the final markers are labelled as the last
            simulated state (not the end of the configured horizon).
        publication: Use a compact serif style with explicit endpoint/region
            legend entries and optional equal-aspect trajectory detail panels.
        final_time: Actual final recorded time, used only in the legend.
        zoom_bounds: Detail panels as (xmin, xmax, ymin, ymax). No links,
            inner target, or analytical trajectories are drawn.
        save_path: One output path, or several formats of the same figure.
    """

    xy = np.asarray(trajectories, dtype=float)
    if xy.size == 0:
        raise ValueError("trajectories must not be empty.")

    num_agents = env.num_agents()
    if xy.ndim != 3 or xy.shape[1:] != (num_agents, 2):
        raise ValueError("Each trajectory time step must contain one position per agent.")
    if not np.isfinite(xy).all():
        raise ValueError("Trajectory positions must be finite.")

    if publication:
        _plot_publication(env, xy, save_path, show, final_time, zoom_bounds, dpi,
                          terminated_early=terminated_early)
        return

    fig, ax = plt.subplots(figsize=(7, 7))

    for i in range(num_agents):
        xs = [trajectories[t][i][0] for t in range(len(trajectories))]
        ys = [trajectories[t][i][1] for t in range(len(trajectories))]
        ax.plot(xs, ys, linewidth=2, label=f"Agent {i}")
        ax.scatter(xs[0], ys[0], marker="o", s=35, color=ax.lines[-1].get_color())
        ax.scatter(xs[-1], ys[-1], marker="x", s=55, color=ax.lines[-1].get_color())

    for obs in env.obstacles:
        ax.add_patch(
            Circle(
                obs.center,
                obs.radius,
                facecolor="tab:red",
                edgecolor="tab:red",
                alpha=0.25,
            )
        )

    if init_region is not None:
        _add_region_ellipse(ax, init_region)

    _add_target(ax, env, facecolor="tab:green", edgecolor="tab:green", alpha=0.25)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Agent Trajectories" + ("" if status_text is None else f"\n{status_text}"),
                 color="black", fontsize=10 if status_text else None)
    if terminated_early:
        ax.text(0.01, 0.01, "x = last simulated state (run terminated early)", transform=ax.transAxes,
                fontsize=8, color="tab:red", va="bottom")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    _save_trajectory_figure(fig, save_path, dpi)
    if show:
        plt.show()
    plt.close(fig)


def _add_target(ax, env, **style):
    """Shared outer target geometry for overview and detail axes."""
    sigma = getattr(env.target, "Sigma", None)
    if sigma is not None:
        sigma_np = np.asarray(sigma, dtype=float)
        if sigma_np.shape == (2, 2):
            evals, evecs = np.linalg.eigh(sigma_np)
            if np.all(evals > 0):
                # (x-c)^T Sigma (x-c) <= 1 => ellipse axes = 1/sqrt(lambda_i).
                axes = 1.0 / np.sqrt(evals)
                angle_deg = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
                ax.add_patch(
                    Ellipse(
                        xy=env.target.center,
                        width=2.0 * float(axes[0]),
                        height=2.0 * float(axes[1]),
                        angle=angle_deg,
                        **style,
                    )
                )
            else:
                ax.add_patch(
                    Circle(
                        env.target.center,
                        env.target.radius,
                        **style,
                    )
                )
        else:
            ax.add_patch(
                Circle(
                    env.target.center,
                    env.target.radius,
                    **style,
                )
            )
    else:
        ax.add_patch(
            Circle(
                env.target.center,
                env.target.radius,
                **style,
            )
        )


def _save_trajectory_figure(fig, save_path, dpi, *, pad_inches=.1):
    if save_path is None:
        return
    paths = [save_path] if isinstance(save_path, (str, Path)) else save_path
    for path in paths:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)


def _plot_publication(env, xy, save_path, show, final_time, zoom_bounds, dpi, *, terminated_early):
    """Render recorded positions; all axes use an equal data-unit aspect."""
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    target_style = dict(facecolor="#E5EFE6", edgecolor="#54785A", linewidth=1.1, zorder=0)
    obstacle_style = dict(facecolor="#E0E3E7", edgecolor="#59636D", linewidth=1.0, zorder=1)
    with plt.rc_context({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 11,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": .7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"}):
        bounds = zoom_bounds or []
        together = len(bounds) == 1
        fig = plt.figure(figsize=(7.2, 4.9) if together else (6.6, 4.9))
        ax = fig.add_axes([.08, .19, .38, .77])

        def scene(axis):
            _add_target(axis, env, **target_style)
            for obs in env.obstacles:
                axis.add_patch(Circle(obs.center, obs.radius, **obstacle_style))
            for i in range(xy.shape[1]):
                color = colors[i % len(colors)]
                axis.plot(xy[:, i, 0], xy[:, i, 1], color=color, linewidth=1.6, zorder=3)
                axis.plot(*xy[0, i], marker="o", markersize=6, markerfacecolor="white",
                          markeredgecolor=color, markeredgewidth=1.35, linestyle="none", zorder=5)
                axis.plot(*xy[-1, i], marker="s", markersize=5.5, markerfacecolor=color,
                          markeredgecolor="white", markeredgewidth=.55, linestyle="none", zorder=6)
            axis.set(xlabel="$x$", ylabel="$y$")
            axis.set_aspect("equal", adjustable="box")
            axis.tick_params(direction="out", length=3, width=.65)
            for spine in axis.spines.values():
                spine.set_color("#505050")

        scene(ax)
        ax.relim(); ax.autoscale_view(); ax.margins(x=.18, y=.065)
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(8, steps=[1, 2, 5, 10]))
        if together:
            ax.set_title("Full scenario", fontsize=10, pad=5)
        if len(bounds) > 2:
            raise ValueError("Publication layout supports at most two detail panels")
        for j, (xmin, xmax, ymin, ymax) in enumerate(bounds):
            detail = fig.add_axes([.56, .25, .40, .61] if together else [.56, .62-.37*j, .39, .27])
            scene(detail)
            detail.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
            detail.set_title("Zoomed trajectories" if together else f"Agent {j+1}: trajectory detail",
                             fontsize=10, pad=5)
            detail.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            detail.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            detail.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
            detail.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
            if j < len(bounds)-1:
                detail.set_xlabel("")
            detail.xaxis.labelpad = 2
            detail.yaxis.labelpad = 3

        endpoint = "Last recorded" if terminated_early else "Final"
        end_label = endpoint if final_time is None else rf"{endpoint} ($t={final_time:g}$ s)"
        handles = [Line2D([], [], color=colors[i % len(colors)], lw=1.6, label=f"Agent {i+1}")
                   for i in range(xy.shape[1])]
        handles += [Line2D([], [], color="#444444", marker="o", mfc="white", mew=1.1,
                           ls="none", ms=6, label=r"Initial ($t=0$)"),
                    Line2D([], [], color="#444444", marker="s", ls="none", ms=5.5, label=end_label),
                    Circle((0, 0), 1, **target_style, label=r"Target $\Omega_i$"),
                    Circle((0, 0), 1, **obstacle_style, label="Obstacles")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .015), ncol=3,
                   frameon=False, fontsize=10, handlelength=1.6, columnspacing=2.0, labelspacing=.6)
        _save_trajectory_figure(fig, save_path, dpi, pad_inches=.04)
        if show:
            plt.show()
        plt.close(fig)
