"""Exercise the production scheduler; all dense oracles stay in this test module."""

from dataclasses import FrozenInstanceError, replace
from functools import wraps
from math import log, sqrt

import numpy as np
import pytest

import connectivity_estimation.scheduler as scheduler
from connectivity_estimation.distributed import (
    AgentEstimatorState, ConsensusMessage, ConsensusStates, EstimatorParameters, NeighborGeometry, SampleKey,
)
from connectivity_estimation.errors import EstimatorStepError
from connectivity_estimation.geometry import GraphParameters
from connectivity_estimation.pi_consensus import PIState
from connectivity_estimation.scheduler import RunSettings, ScheduleParameters, resolve_schedule, run_estimator, run_static

POSITIONS = {80: (2.3, -0.15), 4: (1.05, 0.2), -9: (0.0, 0.0)}
IDS = (-9, 4, 80)
GRAPH = GraphParameters(3.0, 1.0)  # R=2: physical triangle, weighted path.
ATOL = 2e-13  # Order-one quantities, with independent summation and dynamics gains up to 100.


def _settings(*, graph=GRAPH, n_agents=3, normal_intervals=1, **schedule):
    return RunSettings(EstimatorParameters(graph, n_agents),
                       replace(ScheduleParameters(normal_intervals, consensus_warmup_s=0.0, coupled_warmup_s=0.0),
                               **schedule), seed=8)


def _preset(monkeypatch, values, histories=None):
    histories = np.zeros((len(values), 3, 4)) if histories is None else histories
    states = [AgentEstimatorState(float(s), ConsensusStates(*(PIState(*map(float, h)) for h in rows)))
              for s, rows in zip(values, histories)]
    pending = iter(states)
    monkeypatch.setattr(scheduler, "initialize_agent", lambda *args, **kwargs: next(pending))
    return states


def _spy(monkeypatch, name, observer):
    original = getattr(scheduler, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        observer(*args, **kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(scheduler, name, wrapped)


def test_exact_update_order_warmups_and_integer_counts(monkeypatch):
    events = []
    for name in ("local_references", "evaluate_local_outputs", "consensus_candidate", "eigenvector_rhs", "euler_candidate"):
        _spy(monkeypatch, name, lambda *args, label=name, **kwargs: events.append((label, kwargs)))
    _preset(monkeypatch, [0.7, -1.1, 0.9])
    calls = []

    def trajectory(t):
        calls.append(t)
        return POSITIONS

    # A=ceil(0.04*30)=2; B=ceil(0.11*10)=2. Small gains keep this clock fixture stable.
    settings = _settings(f_e_hz=10.0, f_cons_hz=30.0, consensus_warmup_s=0.04, coupled_warmup_s=0.11,
                         normal_intervals=2)
    settings = replace(settings, estimator=replace(settings.estimator, k_e=2.0, gamma_e=1.0))
    run = run_estimator(positions_at=trajectory, settings=settings)
    assert run.status == "completed", run.failure
    assert calls == [0.0, 0.1, 0.2]
    assert run.schedule == scheduler.ResolvedSchedule(0.1, 1 / 30, 3, 2, 2, 8 / 30)
    assert run.last_committed_consensus_index == 14
    assert run.last_committed_eigen_index == 4
    refs = ["local_references"] * 3
    outputs = ["evaluate_local_outputs"] * 3
    pi = ["consensus_candidate"] * 3
    euler = ["eigenvector_rhs", "euler_candidate"] * 3
    assert [name for name, _ in events] == refs + (outputs + pi) * 2 + (refs + outputs + pi * 3 + euler) * 4 + refs + outputs
    for idx, record in enumerate(run.records[:2]):
        assert record.stamp == scheduler.OutputStamp(SampleKey("consensus_warmup", None, idx / 30),
                                                    idx, idx / 30, "consensus_warmup")
    stage_a = SampleKey("consensus_warmup", None, 0.0)
    for _, arguments in events[:3]:
        sample = arguments["sample"]
        assert sample.key == stage_a
        assert all(packet.sample == stage_a for packet in sample.eigenvector_messages)
    steps = [args["expected"] for name, args in events if name == "consensus_candidate"][::3]
    assert [step.consensus_index for step in steps] == list(range(14))
    assert [(step.sample.eigen_index, step.sample.sample_time) for step in steps] == [
        (None, 0.0), (None, 1 / 30),
    ] + [(n, (2 + n * 3) / 30) for n in range(4) for _ in range(3)]
    for record in run.records[2:]:
        stamp = record.stamp
        n = stamp.sample.eigen_index
        assert stamp.sample.stage == ("coupled_warmup" if n < 2 else "normal")
        sample_tick = 2 + n * 3
        assert stamp.sample.sample_time == sample_tick / 30
        availability_tick = sample_tick + (3 if stamp.output_stage == "block_end" else 0)
        assert stamp.consensus_index == availability_tick
        assert stamp.nominal_availability_time == availability_tick / 30


def test_clock_defaults_and_decimal_ceiling():
    assert resolve_schedule(ScheduleParameters(10)) == scheduler.ResolvedSchedule(0.004, 1 / 750, 3, 150, 250, 1.2)
    assert resolve_schedule(ScheduleParameters(0, f_e_hz=2.5, f_cons_hz=7.5, coupled_warmup_s=0.4,
                                              consensus_warmup_s=0.4)).consensus_warmup_iterations == 3


@pytest.mark.parametrize("overrides", [
    {"f_cons_hz": 751.0}, {"f_cons_hz": 125.0}, {"f_e_hz": 0.0}, {"f_cons_hz": np.inf},
    {"consensus_warmup_s": -0.1}, {"coupled_warmup_s": np.nan}, {"normal_intervals": True},
])
def test_bad_clock_configuration(overrides):
    with pytest.raises(ValueError):
        resolve_schedule(replace(ScheduleParameters(0), **overrides))


def test_zero_intervals_sorted_independent_rng_and_read_only_snapshots(monkeypatch):
    original = scheduler.initialize_agent
    draws = []

    def initialize(rng, *, params):
        state = original(rng, params=params)
        draws.append(state)
        return state

    monkeypatch.setattr(scheduler, "initialize_agent", initialize)
    settings = _settings(normal_intervals=0)
    points = {i: list(point) for i, point in POSITIONS.items()}
    left = run_static(points, settings=settings)
    right = run_static(dict(reversed(tuple(points.items()))), settings=settings)
    assert left == right
    assert left.agent_ids == tuple(left.last_committed_states) == IDS
    expected = [original(np.random.default_rng(seed), params=settings.initialization)
                for seed in np.random.SeedSequence(settings.seed).spawn(3)]
    assert draws == expected * 2
    assert tuple(left.last_committed_states.values()) == tuple(expected)
    assert left.last_committed_consensus_index == left.last_committed_eigen_index == 0
    record, = left.records
    assert record.stamp == scheduler.OutputStamp(SampleKey("normal", 0, 0.0), 0, 0.0, "primary")
    points[-9][0] = 10
    assert record.positions[-9] == (0.0, 0.0)
    with pytest.raises(TypeError):
        record.positions[-9] = (3.0, 4.0)
    with pytest.raises(TypeError):
        left.last_committed_states[-9] = expected[0]
    with pytest.raises(FrozenInstanceError):
        record.agents[0].s = 9


def test_discovery_uses_one_strict_cutoff_per_pair(monkeypatch):
    checks = []
    _spy(monkeypatch, "is_communication_neighbor", lambda displacement, graph: checks.append(displacement))
    geometry = scheduler.discover_neighborhoods({5: (3.0, 0.0), -7: (0.0, 0.0), 20: (2.999, 0.0)}, graph=GRAPH)
    assert len(checks) == 3
    assert tuple(peer.agent_id for peer in geometry[-7].neighbors) == (20,)
    assert geometry[-7].neighbors[0].displacement == (2.999, 0.0)
    assert geometry[20].neighbors[0].displacement == (-2.999, -0.0)


@pytest.mark.parametrize(("kind", "quantity"), [
    ("asymmetric", "neighborhood"), ("out_of_range", "neighbor_id"),
    ("wrong_displacement", "displacement"), ("wrong_receiver", "agent_id"),
])
def test_validation_rejects_corrupted_directed_links(monkeypatch, kind, quantity):
    mirror = scheduler._mirror_links

    def corrupt(ids, links):
        geometry = mirror(ids, links)
        if kind == "asymmetric":
            geometry[-9] = replace(geometry[-9], neighbors=())
        elif kind == "out_of_range":
            for i, j, dx in ((-9, 80, 3.0), (80, -9, -3.0)):
                geometry[i] = replace(geometry[i], neighbors=geometry[i].neighbors + (NeighborGeometry(j, (dx, 0.0)),))
        elif kind == "wrong_displacement":
            geometry[-9] = replace(geometry[-9], neighbors=(NeighborGeometry(4, (1.5, 0.0)),))
        else:
            geometry[-9] = replace(geometry[-9], agent_id=4)
        return geometry

    monkeypatch.setattr(scheduler, "_mirror_links", corrupt)
    run = run_static({-9: (0.0, 0.0), 4: (1.05, 0.0), 80: (3.0, 0.0)}, settings=_settings())
    assert run.status == "failed"
    assert (run.failure.code, run.failure.operation, run.failure.quantity) == ("invalid_geometry", "trajectory_sample", quantity)
    assert run.last_committed_consensus_index == run.last_committed_eigen_index == 0


@pytest.mark.parametrize(("kind", "code"), [
    ("missing", "missing_message"), ("duplicate", "duplicate_message"), ("stale", "invalid_stamp"),
    ("wrong_sender", "unexpected_neighbor"),
])
def test_scheduler_rejects_missing_duplicated_stale_and_misidentified_messages(monkeypatch, kind, code):
    route = scheduler._route

    def corrupt(geometry, packets):
        if kind == "wrong_sender" and isinstance(packets[4], ConsensusMessage):
            packets = {**packets, 4: replace(packets[4], sender_id=80)}
        messages = route(geometry, packets)
        if not isinstance(messages[0], ConsensusMessage) or geometry.agent_id != -9:
            return messages
        if kind == "missing":
            return messages[1:]
        if kind == "duplicate":
            return messages + messages[:1]
        return (replace(messages[0], iteration=replace(messages[0].iteration, consensus_index=1)), *messages[1:])

    monkeypatch.setattr(scheduler, "_route", corrupt)
    run = run_static(POSITIONS, settings=_settings())
    assert run.status == "failed"
    assert (run.failure.code, run.failure.operation, run.failure.agent_id) == (code, "pi_iteration", -9)
    assert run.last_committed_consensus_index == run.last_committed_eigen_index == 0


def test_trajectory_and_programming_failures_keep_distinct_semantics(monkeypatch):
    def io_failure(t):
        raise OSError("position source offline")

    run = run_estimator(positions_at=io_failure, settings=_settings())
    assert run.failure.code == "trajectory_error"
    assert run.failure.nominal_failure_time == 0.0
    assert run.last_committed_consensus_index is None
    run = run_estimator(positions_at=lambda t: POSITIONS if not t else {**POSITIONS, 99: (0, 0)}, settings=_settings())
    assert run.failure.code == "population_changed"
    assert run.failure.sample == SampleKey("normal", 1, 0.004)
    assert run.last_committed_eigen_index == 1
    run = run_estimator(positions_at=lambda t: {**POSITIONS, 4: (np.nan, 0)}, settings=_settings())
    assert run.failure.code == "invalid_geometry"

    def programming_failure(t):
        raise ValueError("callback bug")

    with pytest.raises(ValueError, match="callback bug"):
        run_estimator(positions_at=programming_failure, settings=_settings())
    with pytest.raises(ValueError, match="seed"):
        run_static(POSITIONS, settings=replace(_settings(), seed=-1))

    local_references = scheduler.local_references
    monkeypatch.setattr(scheduler, "local_references",
                        lambda *args, **kwargs: replace(local_references(*args, **kwargs), c=0.0))
    with pytest.raises(ValueError, match="Agent -9: held reference"):
        run_static(POSITIONS, settings=_settings())


def test_failed_reference_retains_partial_sample_at_changed_geometry(monkeypatch):
    moved = {80: (3.15, -0.15), 4: (1.5, 0.0), -9: (0.0, 0.0)}

    def trajectory(t):
        return moved if t else POSITIONS

    settings = _settings()
    control = run_estimator(positions_at=trajectory, settings=settings)
    assert control.status == "completed", control.failure
    references = scheduler.local_references

    def fail_second(s, *, sample, graph):
        if sample.key.eigen_index == 1 and sample.geometry.agent_id == 4:
            raise EstimatorStepError("nonfinite", "r_a", "Injected reference failure.")
        return references(s, sample=sample, graph=graph)

    monkeypatch.setattr(scheduler, "local_references", fail_second)
    run = run_estimator(positions_at=trajectory, settings=settings)
    assert run.status == "failed"
    assert run.last_committed_states == control.last_committed_states
    assert run.last_committed_consensus_index == 3 and run.last_committed_eigen_index == 1
    assert run.records[:-1] == control.records[:-1]
    failed = run.records[-1]
    assert failed.stamp == scheduler.OutputStamp(SampleKey("normal", 1, 0.004), 3, 0.004, "primary")
    assert failed.positions == moved and failed.positions is not moved
    assert failed.communication_edges == ((-9, 4), (4, 80))
    assert tuple(failed.neighborhoods) == IDS
    assert failed.neighborhoods[-9].neighbors == (NeighborGeometry(4, (1.5, 0.0)),)
    assert tuple(peer.agent_id for peer in failed.neighborhoods[4].neighbors) == (-9, 80)
    assert tuple(peer.agent_id for peer in failed.neighborhoods[80].neighbors) == (4,)
    with pytest.raises(TypeError):
        failed.neighborhoods[4] = failed.neighborhoods[-9]
    assert failed.failure == run.failure
    assert (failed.failure.operation, failed.failure.agent_id, failed.failure.quantity) == ("primary_output", 4, "r_a")
    assert failed.failure.code == "nonfinite"
    assert failed.failure.sample == failed.stamp.sample and failed.failure.nominal_failure_time == 0.004
    assert tuple(row.agent_id for row in failed.agents) == IDS
    assert [row.s for row in failed.agents] == [state.s for state in run.last_committed_states.values()]
    assert [row.references for row in failed.agents] == [control.records[-1].agents[0].references, None, None]
    assert all(row.averages is None and row.outputs is None for row in failed.agents)


def test_stage_a_may_omit_finite_bad_ratio_but_required_primary_stops(monkeypatch):
    histories = np.zeros((3, 3, 4))
    histories[0, 1, 2] = 2.0
    _preset(monkeypatch, [0.7, -1.1, 0.9], histories)
    run = run_static(POSITIONS, settings=_settings(consensus_warmup_s=0.001))
    stage_a, primary = run.records
    output = stage_a.agents[0].outputs
    assert output.lambda_2 is None and output.gradient is not None
    assert output.issues[0].code == "invalid_denominator"
    assert primary.stamp.output_stage == "primary"
    assert run.failure.code == "invalid_denominator"
    assert run.failure.operation == "primary_output"
    assert run.last_committed_consensus_index == 1
    assert run.last_committed_eigen_index == 0


def test_nonfinite_stage_a_quantity_is_terminal(monkeypatch):
    histories = np.zeros((3, 3, 4))
    histories[0, 1, 2] = np.inf
    _preset(monkeypatch, [0.7, -1.1, 0.9], histories)
    run = run_static(POSITIONS, settings=_settings(consensus_warmup_s=0.001))
    assert run.failure.code == "nonfinite"
    assert run.failure.operation == "primary_output"
    assert run.last_committed_consensus_index == 0
    assert run.last_committed_eigen_index is None
    record, = run.records
    assert record.stamp.output_stage == "consensus_warmup"
    assert [row.agent_id for row in record.agents] == [-9]


def test_pi_failure_keeps_only_preceding_committed_histories(monkeypatch):
    initial = _preset(monkeypatch, [0.7, -1.1, 0.9])
    advance = scheduler.consensus_candidate
    first_tick = {}
    staged_second_tick = []

    def candidate(state, **kwargs):
        i = kwargs["geometry"].agent_id
        tick = kwargs["expected"].consensus_index
        if tick == 1 and i == IDS[-1]:
            raise EstimatorStepError("nonfinite", "test PI update", "Injected failure.")
        result = advance(state, **kwargs)
        if tick == 0:
            first_tick[i] = result
        else:
            staged_second_tick.append((i, state, result))
        return result

    monkeypatch.setattr(scheduler, "consensus_candidate", candidate)
    run = run_static(POSITIONS, settings=_settings())
    assert run.failure.operation == "pi_iteration" and run.failure.agent_id == 80
    assert run.failure.consensus_index == run.last_committed_consensus_index == 1
    assert run.last_committed_eigen_index == 0
    assert tuple(run.last_committed_states.values()) == tuple(
        replace(s, consensus=first_tick[i]) for i, s in zip(IDS, initial)
    )
    assert all(old == first_tick[i] and old != new for i, old, new in staged_second_tick)


def test_euler_failure_keeps_all_pi_commits_and_no_partial_eigen_commit(monkeypatch):
    initial = _preset(monkeypatch, [0.7, -1.1, 0.9])
    advance_pi = scheduler.consensus_candidate
    last_pi = {}

    def candidate(state, **kwargs):
        result = advance_pi(state, **kwargs)
        if kwargs["expected"].consensus_index == 2:
            last_pi[kwargs["geometry"].agent_id] = result
        return result

    monkeypatch.setattr(scheduler, "consensus_candidate", candidate)
    euler = scheduler.euler_candidate

    def fail(s, derivative, **kwargs):
        if s == initial[1].s:
            raise EstimatorStepError("nonfinite", "test Euler update", "Injected failure.")
        new = euler(s, derivative, **kwargs)
        assert new != s
        return new

    monkeypatch.setattr(scheduler, "euler_candidate", fail)
    run = run_static(POSITIONS, settings=_settings(record_block_end=False))
    assert run.failure.operation == "euler_step" and run.failure.agent_id == 4
    assert run.failure.nominal_failure_time == 0.004
    assert run.last_committed_consensus_index == 3 and run.last_committed_eigen_index == 0
    assert tuple(run.last_committed_states.values()) == tuple(
        replace(s, consensus=last_pi[i]) for i, s in zip(IDS, initial)
    )
    assert run.records[-1].stamp == scheduler.OutputStamp(SampleKey("normal", 0, 0.0), 3, 0.004, "block_end")
    assert all(row.averages is not None for row in run.records[-1].agents)


def _history_values(state):
    return [(h.p, h.p_prev, h.q, h.q_prev) for h in (state.a, state.b, state.c)]


def _histories(run):
    return np.array([_history_values(s.consensus) for s in run.last_committed_states.values()])


def _oracle_geometry(positions, *, ids=IDS, communication_cutoff=3.0, support=2.0):
    points = np.asarray([positions[i] for i in ids])
    displacements = points[None, :, :] - points[:, None, :]
    distance_squared = np.sum(displacements**2, axis=2)
    physical = (distance_squared < communication_cutoff**2).astype(float)
    shape = np.maximum(1.0 - distance_squared / support**2, 0.0)
    weights = np.expm1(log(2.0) * shape**2)
    np.fill_diagonal(physical, 0.0)
    np.fill_diagonal(weights, 0.0)
    derivative = (4.0 * log(2.0) / support**2 * shape * (weights + 1.0))[:, :, None] * displacements
    return np.diag(physical.sum(axis=1)) - physical, np.diag(weights.sum(axis=1)) - weights, derivative


def _oracle_pi(physical, reference, histories):
    p, p_prev, q, q_prev = np.moveaxis(histories, 2, 0)
    output = reference - q
    p_next = 1.81 * p - 0.81 * p_prev + 0.008 * (physical @ output)
    q_next = 1.8 * q - 0.81 * q_prev + 0.05 * (physical @ (output + p))
    return np.stack((p_next, p, q_next, q), axis=2)


def _oracle_euler(s, ell, averages):
    a, b, c = averages.T
    # Apply the projection to M s in unexpanded form.
    kappa = 1 / 6
    ms = s - kappa * ell - c
    projected = ms - (1.0 - (kappa * a + c**2) / b) * s
    return s + 0.004 * (100.0 * projected + 40.0 * (1.0 - b) * s)


def _assert_primary(record, position, s, histories):
    _, weighted, derivative = _oracle_geometry(position)
    ell = weighted @ s
    references = np.column_stack((s * ell, s**2, s))
    averages = references - histories[:, :, 2]
    np.testing.assert_allclose([row.s for row in record.agents], s, rtol=0, atol=ATOL)
    np.testing.assert_allclose([(r.references.laplacian_action, r.references.a, r.references.b, r.references.c)
                                for r in record.agents], np.column_stack((ell, references)), rtol=0, atol=ATOL)
    np.testing.assert_allclose([(r.averages.a, r.averages.b, r.averages.c) for r in record.agents], averages,
                               rtol=0, atol=ATOL)
    np.testing.assert_allclose([r.outputs.lambda_2 for r in record.agents], averages[:, 0] / averages[:, 1],
                               rtol=0, atol=ATOL)
    np.testing.assert_allclose([r.outputs.v2_component for r in record.agents], s / sqrt(3), rtol=0, atol=ATOL)
    np.testing.assert_allclose([r.outputs.gradient for r in record.agents],
                               np.sum((s[:, None] - s[None, :])[:, :, None] ** 2 * derivative, axis=1) / 3,
                               rtol=0, atol=ATOL)


def test_production_multirate_interval_against_independent_dense_oracle(monkeypatch):
    points_after_move = {80: (3.15, -0.15), 4: (1.65, 0.3), -9: (0.0, 0.0)}
    s = np.array([0.7, -1.1, 0.9])
    histories = np.random.default_rng(209).uniform(-0.03, 0.03, (3, 3, 4))
    _preset(monkeypatch, s, histories)
    observed_samples = []
    _spy(monkeypatch, "local_references", lambda s, *, sample, graph: observed_samples.append((s, sample)))
    route = scheduler._route
    monkeypatch.setattr(scheduler, "_route", lambda geometry, packets: route(geometry, packets)[::-1])
    run = run_estimator(positions_at=lambda t: POSITIONS if not t else points_after_move, settings=_settings())
    assert run.status == "completed", run.failure
    first, end, final = run.records
    assert first.communication_edges == ((-9, 4), (-9, 80), (4, 80))
    assert end.communication_edges == first.communication_edges
    assert end.positions == first.positions == POSITIONS
    assert final.communication_edges == ((-9, 4), (4, 80))
    assert final.positions == points_after_move
    assert end.stamp.sample == first.stamp.sample
    assert end.stamp.nominal_availability_time == final.stamp.sample.sample_time
    assert all(row.outputs is None for row in end.agents)
    _assert_primary(first, POSITIONS, s, histories)

    physical, weighted, _ = _oracle_geometry(POSITIONS)
    assert physical[0, 2] == -1.0 and weighted[0, 2] == 0.0
    ell = weighted @ s
    reference = np.column_stack((s * ell, s**2, s))
    rolled = histories.copy()
    for _ in range(3):
        rolled = _oracle_pi(physical, reference, rolled)
    np.testing.assert_allclose(_histories(run), rolled, rtol=0, atol=ATOL)
    expected_end = reference - rolled[:, :, 2]
    np.testing.assert_allclose([(r.averages.a, r.averages.b, r.averages.c) for r in end.agents], expected_end,
                               rtol=0, atol=ATOL)
    assert [row.s for row in end.agents] == list(s)
    next_s = _oracle_euler(s, ell, expected_end)
    _assert_primary(final, points_after_move, next_s, rolled)
    np.testing.assert_allclose([state.s for state in run.last_committed_states.values()], next_s, rtol=0, atol=ATOL)
    for own_s, sample in observed_samples:
        n = sample.key.eigen_index
        current = s if n == 0 else next_s
        by_id = dict(zip(IDS, current))
        neighbors = tuple(peer.agent_id for peer in sample.geometry.neighbors)
        assert own_s == pytest.approx(by_id[sample.geometry.agent_id], abs=ATOL)
        assert [packet.sender_id for packet in sample.eigenvector_messages] == list(reversed(neighbors))
        for packet in sample.eigenvector_messages:
            assert packet.sample == sample.key
            assert packet.s == pytest.approx(by_id[packet.sender_id], abs=ATOL)


def test_multistage_scheduler_matches_dense_oracle_across_moving_topology(monkeypatch):
    # The outer edge first gains weight at t=0.004 and then leaves communication at t=0.008.
    def trajectory(t):
        progress = min(t / 0.008, 1.0)
        return {80: (2.3 + 0.825 * progress - 0.8125 * np.sin(np.pi * progress), -0.15),
                4: (1.05 + 0.6 * progress, 0.2), -9: (0.0, 0.0)}

    s = np.array([-1.1, 0.25, 0.9])
    histories = np.random.default_rng(840).uniform(-0.03, 0.03, (3, 3, 4))
    _preset(monkeypatch, s, histories)
    actual_inputs = {}

    def log_pi_state(state, *, geometry, expected, **kwargs):
        actual_inputs[expected.consensus_index, geometry.agent_id] = _history_values(state)

    _spy(monkeypatch, "consensus_candidate", log_pi_state)
    # Two Stage A iterations, two Stage B intervals and three normal intervals.
    run = run_estimator(positions_at=trajectory, settings=_settings(
        normal_intervals=3, consensus_warmup_s=0.002, coupled_warmup_s=0.008,
    ))
    assert run.status == "completed", run.failure
    assert run.last_committed_consensus_index == 17 and run.last_committed_eigen_index == 5
    assert len(actual_inputs) == 17 * len(IDS)

    def check_and_advance_pi(tick, physical, references, old):
        np.testing.assert_allclose([actual_inputs[tick, i] for i in IDS], old, rtol=0, atol=ATOL)
        return _oracle_pi(physical, references, old)

    expected_edges = ((-9, 4), (-9, 80), (4, 80))
    stationary = trajectory(0.0)
    records = iter(run.records)
    physical, weighted, _ = _oracle_geometry(stationary)
    reference = np.column_stack((s * (weighted @ s), s**2, s))
    for k in range(2):
        record = next(records)
        key = SampleKey("consensus_warmup", None, k / 750)
        assert record.stamp == scheduler.OutputStamp(key, k, k / 750, "consensus_warmup")
        assert record.positions == stationary and record.communication_edges == expected_edges
        _assert_primary(record, stationary, s, histories)
        histories = check_and_advance_pi(k, physical, reference, histories)

    outer_links = []
    for n in range(6):
        tick = 2 + n * 3
        positions = trajectory(max(0, n - 2) * 0.004)
        physical, weighted, _ = _oracle_geometry(positions)
        outer_links.append((physical[0, 2] < 0.0, weighted[0, 2] < 0.0))
        primary = next(records)
        key = SampleKey("coupled_warmup" if n < 2 else "normal", n, tick / 750)
        assert primary.stamp == scheduler.OutputStamp(key, tick, tick / 750, "primary")
        assert primary.positions == positions
        assert primary.communication_edges == (expected_edges if n < 4 else ((-9, 4), (4, 80)))
        _assert_primary(primary, positions, s, histories)
        if n == 5:
            break
        ell = weighted @ s
        reference = np.column_stack((s * ell, s**2, s))
        for k in range(tick, tick + 3):
            histories = check_and_advance_pi(k, physical, reference, histories)
        end = next(records)
        assert end.stamp == scheduler.OutputStamp(key, tick + 3, (tick + 3) / 750, "block_end")
        assert end.positions == primary.positions and end.communication_edges == primary.communication_edges
        assert [row.references for row in end.agents] == [row.references for row in primary.agents]
        np.testing.assert_allclose([row.s for row in end.agents], s, rtol=0, atol=ATOL)
        assert all(row.outputs is None for row in end.agents)
        expected_averages = reference - histories[:, :, 2]
        np.testing.assert_allclose([(r.averages.a, r.averages.b, r.averages.c) for r in end.agents],
                                   expected_averages, rtol=0, atol=ATOL)
        s = _oracle_euler(s, ell, expected_averages)

    assert outer_links == [(True, False)] * 3 + [(True, True)] + [(False, False)] * 2
    assert next(records, None) is None
    np.testing.assert_allclose(_histories(run), histories, rtol=0, atol=ATOL)
    np.testing.assert_allclose([state.s for state in run.last_committed_states.values()], s, rtol=0, atol=ATOL)


def test_full_interval_invariant_under_sign_reversal_including_c_history(monkeypatch):
    s = np.array([0.7, -1.1, 0.9])
    histories = np.random.default_rng(298).uniform(-0.05, 0.05, (3, 3, 4))
    sign = np.array([1, 1, -1])
    _preset(monkeypatch, s, histories)
    direct = run_static(POSITIONS, settings=_settings())
    _preset(monkeypatch, -s, histories * sign[None, :, None])
    reversed_run = run_static(POSITIONS, settings=_settings())
    assert direct.status == reversed_run.status == "completed"
    np.testing.assert_allclose(_histories(reversed_run), _histories(direct) * sign[None, :, None], rtol=0, atol=ATOL)
    for before, after in zip(direct.last_committed_states.values(), reversed_run.last_committed_states.values()):
        assert after.s == pytest.approx(-before.s, rel=0, abs=ATOL)
    for before, after in zip(direct.records, reversed_run.records):
        assert before.stamp == after.stamp
        for left, right in zip(before.agents, after.agents):
            assert right.s == pytest.approx(-left.s, rel=0, abs=ATOL)
            assert right.references.c == pytest.approx(-left.references.c, rel=0, abs=ATOL)
            np.testing.assert_allclose([right.averages.a, right.averages.b, right.averages.c],
                                       sign * [left.averages.a, left.averages.b, left.averages.c], rtol=0, atol=ATOL)
            if left.outputs is not None:
                assert right.outputs.lambda_2 == pytest.approx(left.outputs.lambda_2, rel=0, abs=ATOL)
                assert right.outputs.v2_component == pytest.approx(-left.outputs.v2_component, rel=0, abs=ATOL)
                assert right.outputs.gradient == pytest.approx(left.outputs.gradient, rel=0, abs=ATOL)


def test_constant_initialization_is_a_negative_acquisition_case(monkeypatch):
    _preset(monkeypatch, np.ones(3))
    run = run_static(POSITIONS, settings=_settings(normal_intervals=12))
    _, weighted, _ = _oracle_geometry(POSITIONS)
    assert np.linalg.eigvalsh(weighted)[1] > 0.1
    assert run.status == "completed"
    assert all(state.s == 1 for state in run.last_committed_states.values())
    assert [row.outputs.lambda_2 for row in run.records[-1].agents] == [0.0] * 3


def test_small_initial_fiedler_projection_acquires_slowly(monkeypatch):
    # An equal-weight path has exact nonconstant modes [1,0,-1] and [1,-2,1].
    positions = {-9: (0.0, 0.0), 4: (0.6, 0.0), 80: (1.2, 0.0)}
    target = np.array([1.0, 0.0, -1.0]) / sqrt(2)
    upper = np.array([1.0, -2.0, 1.0]) / sqrt(6)
    _preset(monkeypatch, sqrt(3) * (upper + 1e-5 * target))
    run = run_static(positions, settings=_settings(graph=GraphParameters(1.25, 0.25), normal_intervals=10,
                                                  consensus_warmup_s=0.2))
    assert run.status == "completed", run.failure
    s = np.array([state.s for state in run.last_committed_states.values()])
    assert 1e-5 < abs(target @ s) / np.linalg.norm(s) < 1e-2
    exact_lower = np.expm1(log(2.0) * (1.0 - 0.6**2)**2)
    assert min(row.outputs.lambda_2 for row in run.records[-1].agents) > 2.0 * exact_lower


def test_short_static_smoke_converges_to_analytic_two_agent_eigenpair():
    graph = GraphParameters(1.25, 0.25)
    run = run_static({9: (0.3, 0.4), -3: (0.0, 0.0)},
                     settings=RunSettings(EstimatorParameters(graph, 2), ScheduleParameters(0), seed=0))
    assert run.status == "completed", run.failure
    assert run.records[-1].stamp.nominal_availability_time == 1.2
    first, second = [row.outputs for row in run.records[-1].agents]
    exponential = 2.0 ** ((1.0 - 0.5**2)**2)
    eigenvalue = 2.0 * (exponential - 1.0)
    row = 8.0 * 0.5 * (1.0 - 0.5**2) * log(2.0) * exponential * np.array([0.6, 0.8])
    # A convergence smoke threshold leaves an integration margin and is separate
    # from the roundoff tolerance of the one-interval mathematical oracle.
    tolerance = 1e-3
    assert [first.lambda_2, second.lambda_2] == pytest.approx([eigenvalue] * 2, rel=0, abs=tolerance)
    observed = np.array([first.v2_component, second.v2_component])
    exact = np.array([1.0, -1.0]) / sqrt(2)
    assert min(np.linalg.norm(observed - exact), np.linalg.norm(observed + exact)) < tolerance
    np.testing.assert_allclose([first.gradient, second.gradient], [row, -row], rtol=0, atol=tolerance)


@pytest.fixture
def five_agent_case():
    positions = {i: (0.3 * row, 0.0) for row, i in enumerate((-9, 4, 22, 80, 105))}
    return positions, EstimatorParameters(GraphParameters(1.25, 0.25), 5)


def test_five_agent_default_schedule_acquires_well_separated_eigenpair(five_agent_case):
    positions, params = five_agent_case
    ids = tuple(positions)
    _, laplacian, derivative = _oracle_geometry(positions, ids=ids, communication_cutoff=1.25, support=1.0)
    eigenvalues, vectors = np.linalg.eigh(laplacian)
    exact = vectors[:, 1]
    exact_gradient = np.einsum("ij,ijk->ik", (exact[:, None] - exact[None, :])**2, derivative)
    assert eigenvalues[1] > 0.7 and eigenvalues[2] - eigenvalues[1] > 1.0

    run = run_static(positions, settings=RunSettings(params, ScheduleParameters(0), seed=1))
    assert run.status == "completed", run.failure
    assert run.last_committed_consensus_index == 900 and run.last_committed_eigen_index == 250
    samples = run.records[-1].agents
    assert tuple(row.agent_id for row in samples) == ids
    observed = np.array([row.outputs.v2_component for row in samples])
    # This is a fixture-level convergence check at the default motion-start
    # boundary. Its tolerance allows for residual finite-time tracking error.
    tolerance = 1e-5
    assert min(np.linalg.norm(observed - exact), np.linalg.norm(observed + exact)) < tolerance
    np.testing.assert_allclose([row.outputs.lambda_2 for row in samples], eigenvalues[1], rtol=0, atol=tolerance)
    np.testing.assert_allclose([row.outputs.gradient for row in samples], exact_gradient, rtol=0, atol=tolerance)


def test_five_agent_default_schedule_reports_invalid_denominator_and_preserves_state(monkeypatch, five_agent_case):
    positions, params = five_agent_case
    settings = RunSettings(params, ScheduleParameters(0), seed=0)
    pi_candidates = {}
    euler_candidates = []
    consensus_candidate = scheduler.consensus_candidate
    euler_candidate = scheduler.euler_candidate

    def observe_pi(state, **kwargs):
        result = consensus_candidate(state, **kwargs)
        step = kwargs["expected"].consensus_index
        pi_candidates[step, kwargs["geometry"].agent_id] = result
        return result

    def observe_euler(*args, **kwargs):
        candidate = euler_candidate(*args, **kwargs)
        euler_candidates.append(candidate)
        return candidate

    monkeypatch.setattr(scheduler, "consensus_candidate", observe_pi)
    monkeypatch.setattr(scheduler, "euler_candidate", observe_euler)
    run = run_static(positions, settings=settings)
    assert run.status == "failed"
    failure = run.failure
    assert (failure.code, failure.operation, failure.quantity) == ("invalid_denominator", "primary_output", "b_hat")
    assert failure.sample == SampleKey("coupled_warmup", 8, 0.232)
    assert failure.agent_id == 105 and failure.nominal_failure_time == 0.232
    assert failure.consensus_index == run.last_committed_consensus_index == 174
    assert run.last_committed_eigen_index == 8
    assert len(pi_candidates) == 174 * len(positions)
    assert len(euler_candidates) == 8 * len(positions)
    expected_states = {
        i: AgentEstimatorState(s, pi_candidates[173, i])
        for i, s in zip(positions, euler_candidates[-len(positions):])
    }
    assert run.last_committed_states == expected_states
    failed_primary = run.records[-1]
    assert failed_primary.stamp == scheduler.OutputStamp(failure.sample, 174, 0.232, "primary")
    failed_agent = failed_primary.agents[-1]
    assert failed_agent.agent_id == failure.agent_id
    assert failure.value == failed_agent.averages.b < params.b_min
    assert failed_agent.outputs.lambda_2 is None
    assert failed_agent.outputs.issues[0].code == "invalid_denominator"
