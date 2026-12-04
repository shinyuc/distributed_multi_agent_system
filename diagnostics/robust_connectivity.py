"""Finite-grid offline measurements for in-memory or streamed robust runs."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from math import ceil, hypot, isfinite
from pathlib import Path
from typing import Any

from connectivity_estimation.geometry import GraphParameters, is_communication_neighbor
from connectivity_estimation.reference import ReferenceResult, connectivity_reference
from diagnostics.robust_stream import iter_robust_frames


def _difference(left, right) -> dict[str, Any]:
    if left is None or right is None:
        return {"components": None, "euclidean": None, "infinity": None}
    components = tuple(float(x - y) for x, y in zip(left, right, strict=True))
    return {"components": components, "euclidean": hypot(*components),
            "infinity": max(abs(x) for x in components)}


def _scores(reference: ReferenceResult, packets: dict, source: ReferenceResult | None) -> dict:
    scores = {}
    for row, i in enumerate(reference.agent_ids):
        packet = packets.get(i)
        if packet is None or packet["issues"] or packet["lambda_2"] is None or packet["gradient"] is None:
            continue
        lam = reference.lambda_2 if reference.eigenvalue_valid else None
        beta = reference.gradient[row] if reference.gradient_valid else None
        source_lambda = source.lambda_2 if source is not None and source.eigenvalue_valid else None
        source_beta = source.gradient[row] if source is not None and source.gradient_valid else None
        error = packet["lambda_2"] - lam if lam is not None else None
        gradient = _difference(packet["gradient"], beta)
        drift = _difference(beta, source_beta)
        e_lambda, e_beta = packet["margins"]
        scores[i] = {
            "packet_epoch": packet["epoch"], "lambda_error": error,
            "lambda_overestimation": max(0.0, error) if error is not None else None,
            "lambda_underestimation": max(0.0, -error) if error is not None else None,
            "gradient_error_components": gradient["components"],
            "gradient_error_norm": gradient["euclidean"],
            "gradient_error_infinity": gradient["infinity"],
            "lambda_geometric_drift": lam - source_lambda if lam is not None and source_lambda is not None else None,
            "gradient_geometric_drift": drift,
            "eigenvalue_overestimate_exceeds_margin": error > e_lambda if error is not None else None,
            "gradient_error_exceeds_margin": gradient["euclidean"] > e_beta if gradient["euclidean"] is not None else None,
        }
    return scores


def _edges(positions: dict, graph: GraphParameters) -> set[tuple[int, int]]:
    ids = sorted(positions)
    return {
        (i, j) for k, i in enumerate(ids) for j in ids[k + 1:]
        if is_communication_neighbor(
            (positions[i][0] - positions[j][0], positions[i][1] - positions[j][1]), graph
        )
    }


def _interpolate(positions: dict, controls: dict, dt: float) -> dict:
    return {i: (x[0] + dt * controls[i][0], x[1] + dt * controls[i][1]) for i, x in positions.items()}


def _topology_point(positions: dict, held: set, graph: GraphParameters) -> dict:
    physical = _edges(positions, graph)
    return {
        "physical_edge_count": len(physical), "held_edge_count": len(held),
        "delayed_activations": sorted(physical - held), "delayed_removals": sorted(held - physical),
    }


def _tick_activity(tick: dict, packets: dict) -> dict:
    agents = {}
    for key, qp in tick["qp"].items():
        i = int(key)
        rows = (qp["acceptance"] or {}) if "acceptance" in qp else {}
        sign_rows = [r for r in rows.get("residuals", ()) if r["intended_residual"] is not None]
        agents[i] = {
            "solver_status": qp["solver_status"], "accepted": qp["solve_ok"],
            "intended_robust_residuals": [r["intended_residual"] for r in sign_rows],
            "reserved_robust_residuals": [r["reserved_residual"] for r in sign_rows],
        }
    return {
        "tick": tick["tick"], "time": tick["time_start"], "committed": tick["committed"],
        "agents": agents, "packet_ages": {i: (p["age_start"], p["age_end"]) for i, p in packets.items()},
        "connectivity_before": tick.get("connectivity_before", {}),
        "connectivity_after": tick.get("connectivity_after", {}),
        "allocation": tick.get("allocation"), "failure": tick.get("failure"),
    }


def iter_robust_measurements(
    metadata: dict, ticks: Iterable[dict], *, interpolation: tuple[float, ...] = (0.0, 0.5, 1.0),
) -> Iterator[tuple[str, dict]]:
    """Evaluate executed exchanges and committed holds with bounded lookback."""
    if any(not isfinite(alpha) or not 0 <= alpha <= 1 for alpha in interpolation):
        raise ValueError("Interpolation fractions must be finite and between zero and one.")
    graph = GraphParameters(**metadata["graph"])
    plant_period = Fraction(str(metadata["dt"]))
    schedule = metadata.get("schedule")
    pi_period = Fraction(1, 250 * schedule["consensus_per_interval"]) if schedule is not None else None
    pi_zero = metadata.get("motion_start_consensus_index")
    pending: deque[tuple[int, dict]] = deque()
    source: ReferenceResult | None = None
    source_time = None
    for tick in ticks:
        progress = tick.get("estimator_progress", {}).get("last_consensus_index")
        if progress is not None and pi_zero is not None:
            # Iteration r committed iff r + 1 <= progress. Its nominal send time
            # is at the start of that iteration, possibly in an earlier hold.
            while pending and pending[0][0] < progress - pi_zero:
                _, exchange = pending.popleft()
                yield "pi_exchange", exchange
        packets = {int(i): row for i, row in tick.get("packets", {}).items()}
        time = tick["time_start"]
        positions = {int(i): x for i, x in tick["positions"].items()}
        due = {i: packet for i, packet in packets.items() if packet["source_time"] == time}
        if due:
            source = connectivity_reference(positions, graph=graph)
            source_time = time
            yield "sample_time", {
                "tick": tick["tick"], "time": time, "lambda_2": source.lambda_2,
                "agents": _scores(source, due, source),
            }
        yield "activity", _tick_activity(tick, packets)
        if not tick["committed"]:
            continue
        controls = {int(i): u for i, u in tick["applied_controls"].items()}
        held_edges = tick.get("held_estimator_edges")
        held = set(map(tuple, held_edges)) if held_edges is not None else None
        for alpha in interpolation:
            offset = float(plant_period) * alpha
            advanced = _interpolate(positions, controls, offset)
            reference = (source if alpha == 0 and source_time == time else
                         connectivity_reference(advanced, graph=graph))
            cbf = None
            if reference.eigenvalue_valid and reference.gradient_valid and metadata.get("eta") is not None:
                cbf = float(reference.lambda_2 - metadata["eta"]) + sum(
                    float(beta[0] * controls[i][0] + beta[1] * controls[i][1])
                    for i, beta in zip(reference.agent_ids, reference.gradient, strict=True)
                )
            matching = {i: packet for i, packet in packets.items() if packet["source_time"] == source_time}
            other = packets.keys() - matching.keys()
            scores = _scores(reference, matching, source)
            scores.update(_scores(reference, {i: packets[i] for i in other}, None))
            yield "held", {
                "tick": tick["tick"], "time": time + offset, "fraction": alpha,
                "lambda_2": reference.lambda_2, "aggregate_cbf_residual": cbf, "agents": scores,
                "topology": _topology_point(advanced, held, graph) if held is not None else None,
            }
        if held is not None and pi_period is not None and pi_zero is not None:
            start = tick["tick"] * plant_period
            for iteration in range(ceil(start / pi_period), ceil((start + plant_period) / pi_period)):
                nominal_send = iteration * pi_period
                advanced = _interpolate(positions, controls, float(nominal_send - start))
                pending.append((iteration, {"iteration": iteration, "time": float(nominal_send),
                                            **_topology_point(advanced, held, graph)}))


class _Summary:
    def __init__(self, kind: str) -> None:
        self.stats: dict[str, Any] = {"points": 0}
        if kind in ("sample_time", "held"):
            self.stats.update(
                eigenvalue_comparisons=0, gradient_comparisons=0, eigenvalue_margin_violations=0,
                gradient_margin_violations=0, max_eigenvalue_overestimation=None, max_gradient_error_norm=None,
                max_eigenvalue_underestimation=None, max_gradient_error_infinity=None,
                max_abs_lambda_drift=None, max_gradient_drift=None, minimum_weighted_lambda_2=None,
                minimum_aggregate_cbf_residual=None, aggregate_cbf_comparisons=0,
            )
        if kind in ("held", "pi_exchange"):
            self.stats.update(delayed_activation_observations=0, delayed_removal_observations=0)
        if kind == "pi_exchange":
            self.stats.update(unavailable_link_iterations=0, unavailable_directed_packet_bundles=0)
        self.spans: dict[tuple, tuple[float, float]] = {}

    def _extreme(self, key: str, value: float | None, *, minimize: bool = False) -> None:
        if value is not None:
            old = self.stats.get(key)
            self.stats[key] = value if old is None else (min(old, value) if minimize else max(old, value))

    def _topology(self, point: dict, time: float) -> None:
        for name, edges in (("activation", point["delayed_activations"]), ("removal", point["delayed_removals"])):
            self.stats[f"delayed_{name}_observations"] += len(edges)
            current = {(name, *edge) for edge in edges}
            for key in tuple(self.spans):
                if key[0] == name and key not in current:
                    del self.spans[key]
            for key in current:
                start, _ = self.spans.get(key, (time, time))
                self.spans[key] = start, time
                self._extreme(f"max_observed_delayed_{name}_span_s", time - start)

    def consume(self, kind: str, point: dict) -> None:
        self.stats["points"] += 1
        if kind in ("sample_time", "held"):
            self._extreme("minimum_weighted_lambda_2", point["lambda_2"], minimize=True)
            cbf = point.get("aggregate_cbf_residual")
            self._extreme("minimum_aggregate_cbf_residual", cbf, minimize=True)
            self.stats["aggregate_cbf_comparisons"] += cbf is not None
            for row in point["agents"].values():
                self.stats["eigenvalue_comparisons"] += row["lambda_error"] is not None
                self.stats["gradient_comparisons"] += row["gradient_error_norm"] is not None
                self.stats["eigenvalue_margin_violations"] += row["eigenvalue_overestimate_exceeds_margin"] is True
                self.stats["gradient_margin_violations"] += row["gradient_error_exceeds_margin"] is True
                self._extreme("max_eigenvalue_overestimation", row["lambda_overestimation"])
                self._extreme("max_eigenvalue_underestimation", row["lambda_underestimation"])
                self._extreme("max_gradient_error_norm", row["gradient_error_norm"])
                self._extreme("max_gradient_error_infinity", row["gradient_error_infinity"])
                drift = row["lambda_geometric_drift"]
                self._extreme("max_abs_lambda_drift", abs(drift) if drift is not None else None)
                self._extreme("max_gradient_drift", row["gradient_geometric_drift"]["euclidean"])
            if point.get("topology") is not None:
                self._topology(point["topology"], point["time"])
        elif kind == "pi_exchange":
            self._topology(point, point["time"])
            unavailable = len(point["delayed_removals"])
            self.stats["unavailable_link_iterations"] += unavailable
            self.stats["unavailable_directed_packet_bundles"] += 2 * unavailable
        elif point["committed"]:
            for _, age in point["packet_ages"].values():
                self._extreme("max_packet_age_end", age)
            for state in point["connectivity_after"].values():
                self._extreme("max_aggregate_multiplier", state["aggregate"])
                self._extreme("max_abs_connectivity_mismatch", abs(state["z_c"]))
            for row in point["agents"].values():
                for value in row["intended_robust_residuals"]:
                    self._extreme("max_intended_robust_residual", value)
                for value in row["reserved_robust_residuals"]:
                    self._extreme("max_reserved_robust_residual", value)
            if point["allocation"] is not None:
                self._extreme("max_abs_allocation_sum", abs(point["allocation"]["net"]))


def _measure(metadata: dict, ticks: Iterable[dict], *, retain: bool,
             interpolation: tuple[float, ...], point_sink: Callable[[str, dict], None] | None = None) -> dict:
    kinds = ("sample_time", "held", "activity", "pi_exchange")
    summaries = {kind: _Summary(kind) for kind in kinds}
    points = {kind: [] for kind in kinds} if retain else None
    for kind, point in iter_robust_measurements(metadata, ticks, interpolation=interpolation):
        summaries[kind].consume(kind, point)
        if points is not None:
            points[kind].append(point)
        if point_sink is not None:
            point_sink(kind, point)
    return {
        kind: {"summary": summaries[kind].stats, **({"points": points[kind]} if points is not None else {})}
        for kind in kinds
    }


def evaluate_robust_trace(trace: dict[str, Any], *, interpolation: tuple[float, ...] = (0.0, 0.5, 1.0)) -> dict:
    """Retain measurements for short in-memory traces, including Phase 5A.2 traces."""
    return _measure(trace, trace["ticks"], retain=True, interpolation=interpolation)


def evaluate_recording(
    path: Path | str, *, interpolation: tuple[float, ...] = (0.0, 0.5, 1.0),
    point_sink: Callable[[str, dict], None] | None = None,
) -> dict:
    """Summarize JSONL in one pass; optionally emit each measurement to a caller."""
    frames = iter_robust_frames(path)
    header = next(frames, None)
    if header is None:
        raise ValueError("The recording has no complete header.")
    footer = None

    def ticks() -> Iterator[dict]:
        nonlocal footer
        for frame in frames:
            if frame["kind"] == "tick":
                yield frame["record"]
            elif frame["kind"] == "footer":
                footer = frame

    report = _measure(header, ticks(), retain=False, interpolation=interpolation, point_sink=point_sink)
    report["recording"] = {"footer": footer, "status": footer["status"] if footer else "incomplete"}
    return report
