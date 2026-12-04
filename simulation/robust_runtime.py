"""Causal estimator packets and neighbor snapshots for robust simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from math import ceil, fsum, hypot, isfinite
from sys import float_info
from typing import Any

import numpy as np

from config import RobustConnectivityConfig
from connectivity_estimation.distributed import EstimatorParameters
from connectivity_estimation.geometry import GraphParameters, PositionMap
from connectivity_estimation.scheduler import (
    EstimatorRun,
    IncrementalEstimator,
    RunSettings,
    SampleRecord,
    ScheduleParameters,
    discover_neighborhoods,
)
from controller.fast_dynamics import h_ij
from controller.robust_connectivity import (
    ConnectivityAllocation, ConnectivityEstimate, ConnectivityMessage, aggregate_connectivity_multiplier,
)
from diagnostics.robust_stream import RobustTraceWriter
from models.agent import AgentState
from models.fast_state import EdgeDualState, EdgeMismatchState, FastState

MAX_HOLD_AGE = Fraction(4, 1000)
ESTIMATOR_PERIOD = Fraction(1, 250)


class RoutingError(ValueError):
    def __init__(self, code: str, message: str, agent_id: int | None = None) -> None:
        self.code = code
        self.agent_id = agent_id
        super().__init__(message)


@dataclass(frozen=True)
class EstimatorPacket:
    agent_id: int
    epoch: int
    source_time: Fraction
    available_time: Fraction
    logical_time: float
    consensus_index: int
    lambda_2: float | None
    gradient: tuple[float, float] | None
    issues: tuple[str, ...]
    margins: tuple[float, float]

    def record(self, start: Fraction, end: Fraction) -> dict[str, Any]:
        row = asdict(self)
        row.update(source_time=float(self.source_time), available_time=float(self.available_time),
                   age_start=float(start - self.source_time), age_end=float(end - self.source_time))
        return row


class RobustRuntime:
    """Own the estimator's independent commits and the simulation's routing diagnostics."""

    def __init__(
        self, settings: RobustConnectivityConfig, *, connectivity: bool, dt: float,
        steps: int, n_agents: int, graph: GraphParameters, seed: int, eta: float = 0.1,
    ) -> None:
        if not isfinite(dt) or dt <= 0:
            raise ValueError("The robust plant timestep must be finite and positive.")
        self.plant_period = Fraction(str(dt))
        self.graph = graph
        self.settings = settings
        self.eta = eta
        self.simulation_seed = seed
        self.seed = seed if settings.estimator_seed is None else settings.estimator_seed
        self.ticks: list[dict[str, Any]] = []
        self.writer: RobustTraceWriter | None = None
        self._denominators: dict[str, float] = {}
        self._estimator_records = 0
        self.estimator: IncrementalEstimator | None = None
        self.consensus_period = Fraction(1, 6000 if settings.estimator_profile == "B+" else 3000)
        if connectivity:
            if self.plant_period > MAX_HOLD_AGE:
                raise ValueError("The plant hold exceeds the approved 4 ms end-of-hold packet age.")
            if (ESTIMATOR_PERIOD / self.plant_period).denominator != 1:
                raise ValueError("The 4 ms estimator period must be an integer multiple of the plant timestep.")
            self.estimator = IncrementalEstimator(RunSettings(
                EstimatorParameters(graph=graph, n_agents=n_agents),
                ScheduleParameters(
                    normal_intervals=ceil(steps * self.plant_period / ESTIMATOR_PERIOD),
                    f_e_hz=250,
                    f_cons_hz=int(1 / self.consensus_period),
                    consensus_warmup_s=settings.consensus_warmup_s,
                    coupled_warmup_s=settings.coupled_warmup_s,
                ),
                self.seed,
            ))

    def metadata(self) -> dict[str, Any]:
        estimator = self.estimator
        return {
            "graph": {"d_c": self.graph.d_c, "epsilon_c": self.graph.epsilon_c},
            "dt": float(self.plant_period), "eta": self.eta, "settings": asdict(self.settings),
            "schedule": asdict(estimator.schedule) if estimator is not None else None,
            "simulation_seed": self.simulation_seed, "seed": self.seed if estimator is not None else None,
            "estimator_seed": self.seed if estimator is not None else None,
            "estimator_parameters": asdict(estimator.settings.estimator) if estimator is not None else None,
            "motion_start_consensus_index": estimator.motion_start_tick if estimator is not None else None,
        }

    def attach_writer(self, writer: RobustTraceWriter, provenance: dict[str, Any]) -> None:
        writer.start({**self.metadata(), "provenance": provenance})
        self.writer = writer
        if self.estimator is not None:
            self.estimator.set_record_sink(self._record_estimator)

    def _record_estimator(self, record: SampleRecord) -> None:
        _observe_denominators(self._denominators, record)
        self._estimator_records += 1
        assert self.writer is not None
        self.writer.estimator(record)

    def record_tick(self, tick: dict[str, Any]) -> None:
        tick["estimator_progress"] = self.progress()
        if self.writer is None:
            self.ticks.append(tick)
        else:
            self.writer.tick(_tick_diagnostics(tick))

    def progress(self) -> dict[str, int | None]:
        k, n = self.estimator.committed_indices if self.estimator is not None else (None, None)
        return {"last_consensus_index": k, "last_eigen_index": n}

    def initialize(self, positions: PositionMap) -> None:
        if self.estimator is not None:
            self.estimator.initialize(positions)

    def _publish(self, primary: SampleRecord) -> dict[int, EstimatorPacket]:
        assert self.estimator is not None
        stamp = primary.stamp
        if (stamp.output_stage != "primary" or stamp.sample.stage != "normal"
                or stamp.sample.eigen_index is None
                or stamp.consensus_index < self.estimator.motion_start_tick):
            raise RoutingError("invalid_stage", "Only normal primary estimator outputs can drive control.")
        epoch = (stamp.consensus_index - self.estimator.motion_start_tick) / (ESTIMATOR_PERIOD / self.consensus_period)
        logical_time = stamp.consensus_index * self.consensus_period
        if (epoch.denominator != 1
                or stamp.sample.eigen_index != epoch + self.estimator.coupled_warmup_intervals
                or stamp.sample.sample_time != float(logical_time)
                or stamp.nominal_availability_time != float(logical_time)):
            raise RoutingError("invalid_stamp", "Primary sample and release indices do not agree.")
        source = epoch * ESTIMATOR_PERIOD
        release = source
        if stamp.measured_availability_time is not None:
            if not isfinite(stamp.measured_availability_time):
                raise RoutingError("invalid_stamp", "Measured packet availability must be finite.")
            release = Fraction(str(stamp.measured_availability_time)) - (
                self.estimator.motion_start_tick * self.consensus_period
            )
        packets = {}
        for row in primary.agents:
            if row.agent_id in packets:
                raise RoutingError("duplicate_packet", "Duplicate estimate for an agent.", row.agent_id)
            output = row.outputs
            packets[row.agent_id] = EstimatorPacket(
                row.agent_id, int(epoch), source, release, stamp.sample.sample_time, stamp.consensus_index,
                output.lambda_2 if output is not None else None,
                output.gradient if output is not None else None,
                tuple(issue.code for issue in output.issues) if output is not None else ("missing_output",),
                (self.settings.lambda_error_margin, self.settings.gradient_error_margin),
            )
        return packets

    def estimates_for_tick(self, tick: int, positions: PositionMap, record: dict) -> dict[int, ConnectivityEstimate]:
        if self.estimator is None:
            return {}
        start, end = tick * self.plant_period, (tick + 1) * self.plant_period
        primary = self.estimator.advance_at(start, positions)
        record["held_estimator_edges"] = primary.communication_edges
        packets = self._publish(primary)
        record["packets"] = {i: packet.record(start, end) for i, packet in packets.items()}
        estimates = {}
        if packets.keys() - positions.keys():
            raise RoutingError("unexpected_packet", "Unexpected agent in the primary batch.")
        for i in positions:
            packet = packets.get(i)
            if packet is None:
                raise RoutingError("missing_packet", "Missing primary estimator packet.", i)
            if (packet.agent_id != i or packet.epoch < 0 or packet.source_time != packet.epoch * ESTIMATOR_PERIOD
                    or packet.margins != (self.settings.lambda_error_margin, self.settings.gradient_error_margin)):
                raise RoutingError("packet_identity", "Estimator packet ID, epoch or margins do not match.", i)
            if not 0 <= packet.source_time <= packet.available_time <= start:
                raise RoutingError("noncausal_packet", "Estimator packet is not yet available or has an invalid timestamp.", i)
            if start - packet.source_time > MAX_HOLD_AGE or end - packet.source_time > MAX_HOLD_AGE:
                raise RoutingError("stale_packet", "Estimator packet age exceeds 4 ms over the control hold.", i)
            if packet.epoch != start // ESTIMATOR_PERIOD:
                raise RoutingError("packet_epoch", "Expected the current normal primary estimator epoch.", i)
            if packet.issues or packet.lambda_2 is None or packet.gradient is None:
                raise RoutingError("invalid_packet", f"Invalid primary estimator output: {packet.issues}", i)
            try:
                estimates[i] = ConnectivityEstimate(
                    i, packet.lambda_2, packet.gradient,
                    sample_time=float(packet.source_time), available_time=float(packet.available_time),
                    estimator_epoch=packet.epoch, issues=packet.issues, margins=packet.margins,
                )
            except (TypeError, ValueError) as exc:
                raise RoutingError("invalid_packet", str(exc), i) from exc
        return estimates

    def result(self) -> RobustRunDiagnostics:
        return RobustRunDiagnostics(
            self.graph, float(self.plant_period), self.settings, self.ticks,
            self.estimator.result() if self.estimator is not None else None,
            metadata=self.metadata(), streamed_denominators=self._denominators,
            streamed_estimator_records=self._estimator_records,
            trace_path=str(self.writer.path) if self.writer is not None else None,
        )


@dataclass
class RobustRunDiagnostics:
    graph: GraphParameters
    dt: float
    settings: RobustConnectivityConfig
    ticks: list[dict[str, Any]]
    estimator: EstimatorRun | None
    failure: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    streamed_denominators: dict[str, float] = field(default_factory=dict)
    streamed_estimator_records: int = 0
    trace_path: str | None = None

    def estimator_summary(self) -> dict[str, Any]:
        estimator = self.estimator
        denominators = dict(self.streamed_denominators)
        if estimator is not None:
            for sample in estimator.records:
                _observe_denominators(denominators, sample)
        return {
            "last_consensus_index": estimator.last_committed_consensus_index if estimator is not None else None,
            "last_eigen_index": estimator.last_committed_eigen_index if estimator is not None else None,
            "minimum_recorded_denominator": denominators,
            "estimator_record_count": self.streamed_estimator_records + (len(estimator.records) if estimator else 0),
        }

    def records(self) -> dict[str, Any]:
        return {
            **self.metadata, **self.estimator_summary(),
            "ticks": [_tick_diagnostics(tick) for tick in self.ticks],
            "failure": self.failure,
            "trace_path": self.trace_path,
        }


def _observe_denominators(minima: dict[str, float], sample: SampleRecord) -> None:
    stage = sample.stamp.sample.stage
    for agent in sample.agents:
        if agent.averages is not None and isfinite(agent.averages.b):
            minima[stage] = min(minima.get(stage, float("inf")), agent.averages.b)


def _tick_diagnostics(tick: dict[str, Any]) -> dict[str, Any]:
    return {**tick, "qp": {i: _with_active_rank(qp) for i, qp in tick["qp"].items()}}


def _with_active_rank(qp: dict[str, Any]) -> dict[str, Any]:
    # Optional offline diagnostic over the reserved QP. It never gates acceptance.
    disabled = set(qp.get("disabled_rows", ()))
    counts = {"disabled_row_count": len(disabled),
              "genuine_row_count": len(qp["A_raw"]) - len(disabled)}
    if not qp["solve_ok"]:
        return {**qp, **counts, "active_row_rank": None, "active_row_count": None,
                "active_zero_normal_count": None, "dependent_active_nonzero_count": None}
    ux, uy = qp["u_solver"]
    obstacle_rows = {row["label"]: row for row in (qp.get("acceptance") or {}).get("obstacle_residuals", ())}
    active = []
    for index, ((a, b), rhs) in enumerate(zip(qp["A_raw"], qp["b_raw"], strict=True)):
        if index in disabled:
            continue
        obstacle = obstacle_rows.get(qp["row_labels"][index]) if obstacle_rows else None
        if obstacle is None:
            scale = max(hypot(a, b), abs(rhs), 1e-8)
            near_active = abs(a * ux + b * uy - rhs) <= 1e-5 * scale
        else:
            scale = obstacle["scale"]
            near_active = abs(a / scale * ux + b / scale * uy - obstacle["solver_scaled_rhs"]) <= 1e-5
        if near_active:
            active.append((a / scale, b / scale))
    rank = int(np.linalg.matrix_rank(active)) if active else 0
    zero = sum(normal == (0.0, 0.0) for normal in active)
    return {**qp, **counts, "active_row_rank": rank, "active_row_count": len(active),
            "active_zero_normal_count": zero, "dependent_active_nonzero_count": len(active) - zero - rank,
            "active_row_scaled_tolerance": 1e-5}


def neighborhood_weights(positions: PositionMap, graph: GraphParameters) -> dict[int, dict[int, float]]:
    neighborhoods = discover_neighborhoods(positions, graph=graph)
    weights: dict[int, dict[int, float]] = {i: {} for i in neighborhoods}
    for i, neighborhood in neighborhoods.items():
        for peer in neighborhood.neighbors:
            j = peer.agent_id
            if i < j:
                weight = h_ij(positions[i], positions[j], graph.d_c)
                weights[i][j] = weights[j][i] = weight
    return weights


def allocation_batch(
    states: dict[int, FastState], weights: dict[int, dict[int, float]], epoch: tuple[int, int],
) -> dict[int, ConnectivityAllocation]:
    messages = {i: ConnectivityMessage.from_state(i, epoch, state) for i, state in states.items()}
    return {
        i: ConnectivityAllocation(i, epoch, tuple(peers.items()), tuple(messages[j] for j in peers))
        for i, peers in weights.items()
    }


def validate_allocations(
    batch: dict[int, ConnectivityAllocation], states: dict[int, FastState],
    weights: dict[int, dict[int, float]], epoch: tuple[int, int],
) -> tuple[dict[int, float], float, float]:
    if batch.keys() != states.keys():
        raise RoutingError("allocation_epoch", "Incomplete common allocation batch.")
    aggregates = {i: aggregate_connectivity_multiplier(state.y_c_signs) for i, state in states.items()}
    mismatch = {}
    contributions = []
    for i, allocation in batch.items():
        if allocation.agent_id != i or allocation.epoch != epoch or dict(allocation.weights) != weights[i]:
            raise RoutingError("allocation_epoch", "Mismatch allocation identity, epoch or weights disagree.", i)
        for message in allocation.messages:
            j = message.agent_id
            expected_z = states[j].z_c
            if (message.z_c != expected_z or weights[j].get(i) != weights[i][j]
                    or message.aggregate_y_c != aggregates[j]):
                raise RoutingError("allocation_snapshot", "Endpoint mismatch or asymmetric edge weight.", i)
            contributions.append(abs(weights[i][j] * (states[i].z_c - expected_z)))
        mismatch[i] = allocation.mismatch(states[i].z_c)
    net = fsum(mismatch.values())
    # Edge terms are generated from the same floats in opposite directions. Only
    # per-node summation and the final reduction can introduce a net mismatch.
    roundoff = 8 * float_info.epsilon * fsum(contributions)
    if not isfinite(net) or abs(net) > roundoff:
        raise RoutingError("allocation_balance", "Connectivity mismatch exceeds the roundoff budget.")
    return mismatch, net, roundoff


def local_views(
    i: int, agents: dict[int, AgentState], states: dict[int, FastState], peers: dict[int, float],
) -> tuple[dict[int, AgentState], dict[int, FastState]]:
    """Route only neighbor positions, edge endpoint scalars and CLF mismatch."""
    local_agents = {j: replace(agents[j]) for j in (i, *peers)}
    local_states = {i: states[i]}
    for j in peers:
        peer = states[j]
        local_states[j] = FastState(
            w=(0.0, 0.0), z_pair={i: EdgeMismatchState(peer.z_pair[i].self_component, 0.0)},
            z_c=0.0, z_clf=peer.z_clf, y_pair={i: EdgeDualState(peer.y_pair[i].self_component, 0.0)},
            y_c=0.0, y_clf=peer.y_clf, y_obs=[], y_u=[],
        )
    return local_agents, local_states
