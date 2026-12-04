"""Synchronous standalone execution of the neighbor-local estimator."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from math import ceil, isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import Literal, TypeVar

import numpy as np

from connectivity_estimation.distributed import (
    AgentEstimatorState,
    AgentNeighborhood,
    ConsensusMessage,
    EigenvectorMessage,
    EstimatorParameters,
    InitializationParameters,
    LocalAverages,
    LocalOutputs,
    LocalSample,
    NeighborGeometry,
    PIIteration,
    ReferenceSignals,
    SampleKey,
    consensus_candidate,
    eigenvector_rhs,
    euler_candidate,
    evaluate_local_outputs,
    initialize_agent,
    local_averages,
    local_references,
    make_consensus_message,
)
from connectivity_estimation.errors import EstimatorStepError, StepErrorCode
from connectivity_estimation.geometry import AgentId, GraphParameters, PositionMap, Vector2, is_communication_neighbor

PositionsAt = Callable[[float], PositionMap]
OutputStage = Literal["consensus_warmup", "primary", "block_end"]
RunStatus = Literal["completed", "failed"]
FailureOperation = Literal["initialization", "trajectory_sample", "primary_output", "pi_iteration", "euler_step"]
FailureCode = StepErrorCode | Literal["trajectory_error", "population_changed"]
_Edge = tuple[AgentId, AgentId]
_Message = TypeVar("_Message", EigenvectorMessage, ConsensusMessage)


@dataclass(frozen=True)
class ScheduleParameters:
    normal_intervals: int
    f_e_hz: float = 250.0
    f_cons_hz: float = 750.0
    consensus_warmup_s: float = 0.2
    coupled_warmup_s: float = 1.0
    record_block_end: bool = True


@dataclass(frozen=True)
class ResolvedSchedule:
    delta_e: float
    delta_cons: float
    consensus_per_interval: int
    consensus_warmup_iterations: int
    coupled_warmup_intervals: int
    motion_start_time: float


@dataclass(frozen=True)
class RunSettings:
    estimator: EstimatorParameters
    schedule: ScheduleParameters
    seed: int
    initialization: InitializationParameters = InitializationParameters()


@dataclass(frozen=True)
class OutputStamp:
    sample: SampleKey
    consensus_index: int
    nominal_availability_time: float
    output_stage: OutputStage
    measured_availability_time: float | None = None


@dataclass(frozen=True)
class AgentSampleRecord:
    agent_id: AgentId
    s: float | None
    references: ReferenceSignals | None
    averages: LocalAverages | None
    outputs: LocalOutputs | None


@dataclass(frozen=True)
class SampleRecord:
    stamp: OutputStamp
    positions: PositionMap | None
    communication_edges: tuple[_Edge, ...] | None
    agents: tuple[AgentSampleRecord, ...]
    neighborhoods: Mapping[AgentId, AgentNeighborhood] | None = None
    failure: RunFailure | None = None


@dataclass(frozen=True)
class RunFailure:
    code: FailureCode
    operation: FailureOperation
    sample: SampleKey
    consensus_index: int
    nominal_failure_time: float
    agent_id: AgentId | None
    quantity: str
    detail: str
    value: float | None


@dataclass(frozen=True)
class EstimatorRun:
    status: RunStatus
    settings: RunSettings
    schedule: ResolvedSchedule
    agent_ids: tuple[AgentId, ...]
    records: tuple[SampleRecord, ...]
    last_committed_states: Mapping[AgentId, AgentEstimatorState]
    last_committed_consensus_index: int | None
    last_committed_eigen_index: int | None
    failure: RunFailure | None


def _integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _clock_value(value: float, name: str, *, positive: bool) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    if positive and value == 0:
        raise ValueError(f"{name} must be positive.")
    return Fraction(str(value))


def _seconds(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("The configured clock exceeds the finite range of timestamps.") from exc


@dataclass(frozen=True)
class _Clock:
    period: Fraction
    schedule: ResolvedSchedule

    @classmethod
    def from_parameters(cls, params: ScheduleParameters) -> _Clock:
        if not _integer(params.normal_intervals) or params.normal_intervals < 0:
            raise ValueError("normal_intervals must be a nonnegative integer.")
        if not isinstance(params.record_block_end, bool):
            raise ValueError("record_block_end must be a bool.")
        f_e = _clock_value(params.f_e_hz, "f_e_hz", positive=True)
        f_cons = _clock_value(params.f_cons_hz, "f_cons_hz", positive=True)
        ratio = f_cons / f_e
        if ratio.denominator != 1:
            raise ValueError("f_cons_hz / f_e_hz must be a positive integer.")
        m = ratio.numerator
        k_a = ceil(_clock_value(params.consensus_warmup_s, "consensus_warmup_s", positive=False) * f_cons)
        k_b = ceil(_clock_value(params.coupled_warmup_s, "coupled_warmup_s", positive=False) * f_e)
        period = 1 / f_cons
        start = (k_a + k_b * m) * period
        _seconds(start + int(params.normal_intervals) * m * period)  # Validate the last boundary up front.
        return cls(period, ResolvedSchedule(_seconds(m * period), _seconds(period), m, k_a, k_b, _seconds(start)))

    def time(self, tick: int) -> float:
        return _seconds(tick * self.period)

    def sample(self, n: int) -> tuple[SampleKey, int]:
        tick = self.schedule.consensus_warmup_iterations + n * self.schedule.consensus_per_interval
        stage = "coupled_warmup" if n < self.schedule.coupled_warmup_intervals else "normal"
        return SampleKey(stage, n, self.time(tick)), tick


def resolve_schedule(params: ScheduleParameters) -> ResolvedSchedule:
    """Resolve the integer iteration counts and clock intervals."""
    return _Clock.from_parameters(params).schedule


def _position_snapshot(positions: PositionMap) -> PositionMap:
    if not isinstance(positions, Mapping):
        raise EstimatorStepError("invalid_geometry", "positions", "Positions must be an ID-keyed mapping.")
    snapshot: dict[AgentId, Vector2] = {}
    for agent_id, position in positions.items():
        if not _integer(agent_id):
            raise EstimatorStepError("invalid_geometry", "agent_id", "Agent IDs must be integers.")
        try:
            x, y = position
            if not all(isinstance(v, Real) and isfinite(v) for v in (x, y)):
                raise ValueError("Expected finite real coordinates.")
        except (TypeError, ValueError, OverflowError) as exc:
            raise EstimatorStepError("invalid_geometry", "position", f"Invalid 2D position for agent {agent_id}.") from exc
        snapshot[int(agent_id)] = (float(x), float(y))
    return MappingProxyType(dict(sorted(snapshot.items())))


def _mirror_links(
    ids: tuple[AgentId, ...], links: Mapping[_Edge, Vector2],
) -> dict[AgentId, AgentNeighborhood]:
    peers: dict[AgentId, list[NeighborGeometry]] = {i: [] for i in ids}
    for (i, j), (dx, dy) in links.items():
        peers[i].append(NeighborGeometry(j, (dx, dy)))
        peers[j].append(NeighborGeometry(i, (-dx, -dy)))
    return {i: AgentNeighborhood(i, tuple(peers[i])) for i in ids}


def _validate_neighborhoods(
    neighborhoods: Mapping[AgentId, AgentNeighborhood], *, ids: tuple[AgentId, ...], links: Mapping[_Edge, Vector2],
) -> None:
    # Validate directed records against the one unordered cutoff decision per pair.
    if neighborhoods.keys() != set(ids):
        raise EstimatorStepError("invalid_geometry", "neighborhood", "Neighborhoods must match the sampled agent IDs.")
    for i, neighborhood in neighborhoods.items():
        if neighborhood.agent_id != i:
            raise EstimatorStepError("invalid_geometry", "agent_id", f"Neighborhood identity mismatch for agent {i}.")
        seen: set[AgentId] = set()
        for peer in neighborhood.neighbors:
            j = peer.agent_id
            edge = (i, j) if i < j else (j, i)
            if j in seen or edge not in links:
                raise EstimatorStepError("invalid_geometry", "neighbor_id", f"Duplicate or invalid physical link {i} -> {j}.")
            dx, dy = links[edge]
            if peer.displacement != ((dx, dy) if i < j else (-dx, -dy)):
                raise EstimatorStepError("invalid_geometry", "displacement", f"Incorrect displacement for link {i} -> {j}.")
            seen.add(j)
    if sum(len(geometry.neighbors) for geometry in neighborhoods.values()) != 2 * len(links):
        raise EstimatorStepError("invalid_geometry", "neighborhood", "Physical links must all be mirrored.")


def discover_neighborhoods(positions: PositionMap, *, graph: GraphParameters) -> dict[AgentId, AgentNeighborhood]:
    """Evaluate each unordered pair once and mirror links strictly inside d_c."""
    points = _position_snapshot(positions)
    ids = tuple(points)
    links: dict[_Edge, Vector2] = {}
    for row, i in enumerate(ids):
        x_i, y_i = points[i]
        for j in ids[row + 1:]:
            x_j, y_j = points[j]
            displacement = (x_j - x_i, y_j - y_i)
            if is_communication_neighbor(displacement, graph):
                links[i, j] = displacement
    neighborhoods = _mirror_links(ids, links)
    _validate_neighborhoods(neighborhoods, ids=ids, links=links)
    return neighborhoods


def _route(geometry: AgentNeighborhood, packets: Mapping[AgentId, _Message]) -> tuple[_Message, ...]:
    routed = []
    for neighbor in geometry.neighbors:
        peer = neighbor.agent_id
        if peer not in packets:
            raise EstimatorStepError("missing_message", "sender_id", f"Missing message from agent {peer}.")
        message = packets[peer]
        if message.sender_id != peer:
            raise EstimatorStepError("unexpected_neighbor", "sender_id", f"Sender does not match routing ID {peer}.")
        routed.append(message)
    return tuple(routed)


class _TrajectoryFailure(RuntimeError):
    def __init__(self, code: Literal["trajectory_error", "population_changed"], detail: str) -> None:
        self.code = code
        super().__init__(detail)


class _Execution:
    """Own the committed snapshots and the context of the current attempt."""

    def __init__(self, settings: RunSettings, clock: _Clock) -> None:
        self.settings = settings
        self.clock = clock
        self.states: dict[AgentId, AgentEstimatorState] = {}
        self.records: list[SampleRecord] = []
        self.record_sink: Callable[[SampleRecord], None] | None = None
        self.positions: PositionMap | None = None
        self.edges: tuple[_Edge, ...] | None = None
        self.k: int | None = None
        self.n: int | None = None
        self.agent_id: AgentId | None = None

    def _attempt(self, operation: FailureOperation, sample: SampleKey, tick: int) -> None:
        self.operation = operation
        self.sample = sample
        self.tick = tick
        self.agent_id = None

    def _describe_failure(self, error: EstimatorStepError | _TrajectoryFailure) -> RunFailure:
        return RunFailure(
            error.code, self.operation, self.sample, self.tick, self.clock.time(self.tick), self.agent_id,
            error.quantity if isinstance(error, EstimatorStepError) else "positions_at",
            str(error), error.value if isinstance(error, EstimatorStepError) else None,
        )

    def _read_positions(self, positions_at: PositionsAt, motion_tick: int) -> PositionMap:
        try:
            positions = positions_at(self.clock.time(motion_tick))
        except OSError as exc:
            raise _TrajectoryFailure("trajectory_error", str(exc)) from exc
        return self._validate_positions(positions)

    def _validate_positions(self, positions: PositionMap) -> PositionMap:
        snapshot = _position_snapshot(positions)
        if len(snapshot) != self.settings.estimator.n_agents or (self.states and snapshot.keys() != self.states.keys()):
            raise _TrajectoryFailure("population_changed", "The trajectory must provide the configured, fixed agent IDs.")
        return snapshot

    def _initialize(self, positions: PositionMap) -> None:
        seeds = np.random.SeedSequence(int(self.settings.seed)).spawn(len(positions))
        candidates = {}
        for i, seed in zip(positions, seeds):
            self.agent_id = i
            candidates[i] = initialize_agent(np.random.default_rng(seed), params=self.settings.initialization)
        self.states = candidates
        self.k = 0

    def _prepare_sample(
        self, positions: PositionMap, key: SampleKey, tick: int,
    ) -> tuple[dict[AgentId, LocalSample], dict[AgentId, ReferenceSignals]]:
        self._attempt("trajectory_sample", key, tick)
        self.positions = positions
        self.edges = None
        graph = self.settings.estimator.graph
        neighborhoods = discover_neighborhoods(positions, graph=graph)
        self.edges = tuple((i, peer.agent_id) for i, local in neighborhoods.items()
                           for peer in local.neighbors if i < peer.agent_id)
        self._attempt("primary_output", key, tick)
        packets = {i: EigenvectorMessage(i, key, state.s) for i, state in self.states.items()}
        samples = {}
        refs = {}
        try:
            for i, state in self.states.items():
                self.agent_id = i
                neighborhood = neighborhoods[i]
                sample = LocalSample(key, neighborhood, _route(neighborhood, packets))
                reference = local_references(state.s, sample=sample, graph=graph)
                if reference.c != state.s:
                    raise ValueError(f"Agent {i}: held reference r_c does not match the committed eigenvector state.")
                samples[i], refs[i] = sample, reference
        except EstimatorStepError as error:
            stage = "consensus_warmup" if key.stage == "consensus_warmup" else "primary"
            stamp = OutputStamp(key, tick, self.clock.time(tick), stage)
            rows = tuple(AgentSampleRecord(i, state.s, refs.get(i), None, None) for i, state in self.states.items())
            self._emit(SampleRecord(
                stamp, positions, self.edges, rows, MappingProxyType(neighborhoods), self._describe_failure(error),
            ))
            raise
        return samples, refs

    def _emit(self, record: SampleRecord) -> SampleRecord:
        if self.record_sink is None:
            self.records.append(record)
        else:
            self.record_sink(record)
        return record

    def _record(self, key: SampleKey, tick: int, stage: OutputStage, rows: list[AgentSampleRecord]) -> SampleRecord:
        stamp = OutputStamp(key, tick, self.clock.time(tick), stage)
        return self._emit(SampleRecord(stamp, self.positions, self.edges, tuple(rows)))

    def _outputs(
        self, key: SampleKey, tick: int,
        samples: Mapping[AgentId, LocalSample], refs: Mapping[AgentId, ReferenceSignals],
    ) -> SampleRecord:
        self._attempt("primary_output", key, tick)
        stage_a = key.stage == "consensus_warmup"
        rows: list[AgentSampleRecord] = []
        try:
            for i, state in self.states.items():
                self.agent_id = i
                rows.append(AgentSampleRecord(i, state.s, refs[i], None, None))
                averages = local_averages(refs[i], state.consensus)
                rows[-1] = replace(rows[-1], averages=averages)
                outputs = evaluate_local_outputs(state.s, sample=samples[i], averages=averages,
                                                 params=self.settings.estimator)
                rows[-1] = replace(rows[-1], outputs=outputs)
                for issue in outputs.issues:
                    if stage_a and issue.quantity == "lambda_2" and issue.code == "invalid_denominator":
                        continue
                    if issue.code == "invalid_denominator":
                        raise EstimatorStepError(issue.code, "b_hat", issue.detail, value=averages.b)
                    raise EstimatorStepError(issue.code, issue.quantity, issue.detail)
        finally:
            record = self._record(key, tick, "consensus_warmup" if stage_a else "primary", rows)
        return record

    def _pi_step(
        self, key: SampleKey, tick: int,
        samples: Mapping[AgentId, LocalSample], refs: Mapping[AgentId, ReferenceSignals],
    ) -> None:
        self._attempt("pi_iteration", key, tick)
        iteration = PIIteration(key, tick)
        messages = {}
        for i, state in self.states.items():
            self.agent_id = i
            messages[i] = make_consensus_message(i, references=refs[i], consensus=state.consensus, iteration=iteration)

        candidates = {}
        for i, state in self.states.items():
            self.agent_id = i
            geometry = samples[i].geometry
            consensus = consensus_candidate(
                state.consensus, references=refs[i], geometry=geometry, messages=_route(geometry, messages),
                expected=iteration, params=self.settings.estimator.pi,
            )
            candidates[i] = replace(state, consensus=consensus)
        self.states = candidates
        self.k = tick + 1

    def _euler_step(self, key: SampleKey, tick: int, n: int, refs: Mapping[AgentId, ReferenceSignals]) -> None:
        self._attempt("euler_step", key, tick)
        rows: list[AgentSampleRecord] = []
        candidates = {}
        try:
            for i, state in self.states.items():
                self.agent_id = i
                rows.append(AgentSampleRecord(i, state.s, refs[i], None, None))
                end = local_averages(refs[i], state.consensus)
                rows[-1] = replace(rows[-1], averages=end)
            for row in rows:
                i = row.agent_id
                self.agent_id = i
                state = self.states[i]
                assert row.averages is not None  # Every block-end output was evaluated above.
                derivative = eigenvector_rhs(state.s, references=refs[i], block_end=row.averages,
                                             params=self.settings.estimator)
                candidates[i] = replace(state, s=euler_candidate(state.s, derivative, delta_e=self.clock.schedule.delta_e))
        except EstimatorStepError:
            self._record(key, tick, "block_end", rows)
            raise
        if self.settings.schedule.record_block_end:
            self._record(key, tick, "block_end", rows)
        self.states = candidates
        self.n = n + 1

    def _warm_up(self, initial_positions: PositionMap) -> None:
        self.operation = "initialization"
        self._initialize(initial_positions)
        schedule = self.clock.schedule
        k_a = schedule.consensus_warmup_iterations
        stage_a = SampleKey("consensus_warmup", None, 0.0)
        if k_a:
            samples, refs = self._prepare_sample(initial_positions, stage_a, 0)
            for tick in range(k_a):
                # Geometry and eigenvector packets retain the initial snapshot.
                # Each PI exchange and output record gets its own tick stamp.
                key = SampleKey("consensus_warmup", None, self.clock.time(tick))
                self._outputs(key, tick, samples, refs)
                self._pi_step(key, tick, samples, refs)

        self.n = 0
        for n in range(schedule.coupled_warmup_intervals):
            key, tick = self.clock.sample(n)
            samples, refs = self._prepare_sample(initial_positions, key, tick)
            self._outputs(key, tick, samples, refs)
            self._finish_interval(key, tick, n, samples, refs)

    def _finish_interval(self, key, tick, n, samples, refs) -> None:
        m = self.clock.schedule.consensus_per_interval
        for offset in range(m):
            self._pi_step(key, tick + offset, samples, refs)
        self._euler_step(key, tick + m, n, refs)

    def _initial_attempt(self) -> None:
        stage_a = SampleKey("consensus_warmup", None, 0.0)
        self._attempt("trajectory_sample", stage_a if self.clock.schedule.consensus_warmup_iterations
                      else self.clock.sample(0)[0], 0)

    def advance(self, positions_at: PositionsAt) -> None:
        self._initial_attempt()
        initial_positions = self._read_positions(positions_at, 0)
        self._warm_up(initial_positions)
        k_b = self.clock.schedule.coupled_warmup_intervals
        m = self.clock.schedule.consensus_per_interval
        last = k_b + int(self.settings.schedule.normal_intervals)
        for n in range(k_b, last + 1):
            key, tick = self.clock.sample(n)
            self._attempt("trajectory_sample", key, tick)
            # The initial sample is also the prescribed trajectory at motion time zero.
            positions = initial_positions if n == k_b else self._read_positions(positions_at, (n - k_b) * m)
            samples, refs = self._prepare_sample(positions, key, tick)
            self._outputs(key, tick, samples, refs)
            if n == last:
                break
            self._finish_interval(key, tick, n, samples, refs)

    def result(self, failure: RunFailure | None = None) -> EstimatorRun:
        return EstimatorRun(
            "completed" if failure is None else "failed", self.settings, self.clock.schedule,
            tuple(self.states), tuple(self.records), MappingProxyType(self.states.copy()), self.k, self.n, failure,
        )


class EstimatorRuntimeError(RuntimeError):
    def __init__(self, failure: RunFailure) -> None:
        self.failure = failure
        super().__init__(failure.detail)


class IncrementalEstimator:
    """Advance only due events, using positions supplied at the current plant tick."""

    def __init__(self, settings: RunSettings) -> None:
        if not _integer(settings.seed) or settings.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        self._clock = _Clock.from_parameters(settings.schedule)
        self._execution = _Execution(settings, self._clock)
        m = self._clock.schedule.consensus_per_interval
        self.eigen_period = m * self._clock.period
        self.motion_start_tick = (
            self._clock.schedule.consensus_warmup_iterations
            + self._clock.schedule.coupled_warmup_intervals * m
        )
        self.failure: RunFailure | None = None
        self._initialization_attempted = False
        self._last_time: Fraction | None = None
        self._primary: SampleRecord | None = None
        self._held: tuple[dict[AgentId, LocalSample], dict[AgentId, ReferenceSignals]] | None = None

    @property
    def coupled_warmup_intervals(self) -> int:
        return self._clock.schedule.coupled_warmup_intervals

    @property
    def schedule(self) -> ResolvedSchedule:
        return self._clock.schedule

    @property
    def settings(self) -> RunSettings:
        return self._execution.settings

    @property
    def committed_indices(self) -> tuple[int | None, int | None]:
        return self._execution.k, self._execution.n

    def set_record_sink(self, sink: Callable[[SampleRecord], None]) -> None:
        """Select streaming before initialization instead of retaining records."""
        if self._initialization_attempted:
            raise ValueError("Set the estimator record sink before initialization.")
        self._execution.record_sink = sink

    def _fail(self, error: EstimatorStepError | _TrajectoryFailure) -> EstimatorRuntimeError:
        self.failure = self._execution._describe_failure(error)
        return EstimatorRuntimeError(self.failure)

    def initialize(self, positions: PositionMap) -> None:
        execution = self._execution
        if self._initialization_attempted:
            raise ValueError("Incremental estimator can be initialized only once.")
        self._initialization_attempted = True
        execution._initial_attempt()
        try:
            execution._warm_up(execution._validate_positions(positions))
        except (EstimatorStepError, _TrajectoryFailure) as error:
            raise self._fail(error) from error

    def advance_at(self, motion_time: Fraction, positions: PositionMap) -> SampleRecord:
        """Commit PI/Euler events due at this time before releasing a fresh primary."""
        execution = self._execution
        n, k = execution.n, execution.k
        if n is None or k is None or self.failure is not None:
            raise ValueError("Incremental execution requires a successful initialization.")
        if self._last_time is not None and motion_time <= self._last_time:
            raise ValueError("Motion ticks must be strictly increasing.")
        key, tick = self._clock.sample(n)
        m = self._clock.schedule.consensus_per_interval
        sample_time = (tick - self.motion_start_tick) * self._clock.period
        if ((self._held is None and motion_time != sample_time)
                or motion_time > sample_time + self.eigen_period):
            raise ValueError("An estimator geometry sampling boundary was missed.")
        try:
            if self._held is not None:
                samples, refs = self._held
                due = self.motion_start_tick + motion_time // self._clock.period
                for iteration in range(k, due):
                    execution._pi_step(key, iteration, samples, refs)
                if due == tick + m:
                    execution._euler_step(key, due, n, refs)
                    self._held = None
                    key, tick = self._clock.sample(n + 1)
            if self._held is None:
                execution._attempt("trajectory_sample", key, tick)
                current = execution._validate_positions(positions)
                self._held = execution._prepare_sample(current, key, tick)
                self._primary = execution._outputs(key, tick, *self._held)
        except (EstimatorStepError, _TrajectoryFailure) as error:
            raise self._fail(error) from error
        self._last_time = motion_time
        assert self._primary is not None
        return self._primary

    def result(self) -> EstimatorRun:
        return self._execution.result(self.failure)


def run_estimator(*, positions_at: PositionsAt, settings: RunSettings) -> EstimatorRun:
    """Run the estimator on positions sampled at motion-relative times."""
    if not callable(positions_at):
        raise ValueError("positions_at must be callable.")
    if not _integer(settings.seed) or settings.seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    execution = _Execution(settings, _Clock.from_parameters(settings.schedule))
    try:
        execution.advance(positions_at)
    except (EstimatorStepError, _TrajectoryFailure) as error:
        return execution.result(execution._describe_failure(error))
    return execution.result()


def run_static(positions: PositionMap, *, settings: RunSettings) -> EstimatorRun:
    """Run with one detached position snapshot reused throughout the horizon."""
    @cache
    def fixed() -> PositionMap:
        return _position_snapshot(positions)

    return run_estimator(positions_at=lambda _: fixed(), settings=settings)
