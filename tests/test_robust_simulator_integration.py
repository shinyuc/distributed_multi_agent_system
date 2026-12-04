from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

import connectivity_estimation.scheduler as scheduler
import simulation.simulator as simulator_module
from config import ControllerConfig, RobustConnectivityConfig, load_config
from connectivity_estimation.distributed import EstimatorParameters
from connectivity_estimation.errors import EstimatorStepError
from connectivity_estimation.geometry import GraphParameters
from connectivity_estimation.scheduler import EstimatorRuntimeError, IncrementalEstimator, RunSettings, ScheduleParameters
from controller.distributed_controller import DistributedController
from controller.local_qp import LocalQPSolveResult
from diagnostics.robust_connectivity import evaluate_robust_trace
from diagnostics.run_feasibility import build
from models.agent import AgentState
from models.environment import Environment, TargetRegion
from simulation.robust_runtime import RobustRuntime
from simulation.simulator import Simulator

GRAPH = GraphParameters(0.9, 0.1)
DT = Fraction(1, 1000)
WARM = dict(consensus_warmup_s=0.02, coupled_warmup_s=0.024)
GEOMETRY = ((0.0, 0.0), (0.44, 0.0), (0.90 + 1e-4, 0.0))


def pose(t):
    return {7: GEOMETRY[0], 10: GEOMETRY[1], 41: (GEOMETRY[2][0] - 0.02 * float(t), 0.0)}


def settings(f_pi=6000, **kwargs):
    return RunSettings(
        EstimatorParameters(GRAPH, 3, **kwargs),
        ScheduleParameters(4, f_e_hz=250, f_cons_hz=f_pi, **WARM), 10,
    )


def make_sim(*, steps=6, fast_substeps=2, robust=True, connectivity=True, dt=0.001):
    agents = [AgentState(i, x, (0.0, 0.0)) for i, x in enumerate(GEOMETRY)]
    env = Environment(agents, [], TargetRegion((0.45, 0.0), 1.0))
    controller = DistributedController(ControllerConfig(
        20, 0.2, 0.025, 2, 1, enable_connectivity_constraint=connectivity,
        robust_connectivity=RobustConnectivityConfig(enabled=robust, **WARM),
    ))
    return Simulator(env, controller, dt=dt, steps=steps, fast_substeps=fast_substeps, fast_tau=0.02,
                     fast_xi=0.5, fast_d_c=0.9, fast_epsilon_c=0.1, estimator_seed=10)


@pytest.mark.parametrize("f_pi", [3000, 6000])
@pytest.mark.parametrize("moving", [False, True])
def test_incremental_and_standalone_are_bitwise_equal(f_pi, moving):
    params = settings(f_pi)
    positions = pose if moving else lambda _: pose(0)
    baseline = scheduler.run_estimator(positions_at=positions, settings=params)
    assert baseline.status == "completed"
    estimator = IncrementalEstimator(params)
    estimator.initialize(positions(0))
    warm = estimator.result()
    m = f_pi // 250
    k_a = int(0.020 * f_pi)
    assert warm.last_committed_consensus_index == k_a + 6 * m
    assert warm.last_committed_eigen_index == 6
    old = None
    for tick in range(17):
        current = estimator.advance_at(tick * DT, positions(tick * DT))
        if tick % 4:
            assert current is old
        else:
            assert current.stamp.output_stage == "primary"
            assert current.stamp.nominal_availability_time == current.stamp.sample.sample_time
            assert current.positions == positions(tick * DT)
        old = current
    run = estimator.result()
    # Exact equality is intentional. Operations, order and floating-point clocks agree.
    assert run == baseline
    assert run.last_committed_consensus_index == k_a + 10 * m
    assert run.last_committed_eigen_index == 10
    block = [r for r in run.records if r.stamp.output_stage == "block_end"]
    assert all(r.stamp.nominal_availability_time - r.stamp.sample.sample_time
               == pytest.approx(0.004, abs=2e-17, rel=0) for r in block)
    normal = [r for r in run.records if r.stamp.sample.stage == "normal" and r.stamp.output_stage == "primary"]
    assert ((7, 41) in normal[-1].communication_edges) == moving


def test_no_first_sample_on_an_off_boundary_and_no_skipped_geometry():
    estimator = IncrementalEstimator(settings())
    estimator.initialize(pose(0))
    with pytest.raises(ValueError, match="only once"):
        estimator.initialize(pose(0))
    with pytest.raises(ValueError, match="sampling boundary"):
        estimator.advance_at(DT, pose(DT))
    first = estimator.advance_at(Fraction(0), pose(0))
    assert first.positions == pose(0)
    with pytest.raises(ValueError, match="sampling boundary"):
        estimator.advance_at(5 * DT, pose(5 * DT))
    assert estimator.result().records[-1] == first


@pytest.mark.parametrize("operation", ["primary_output", "euler_step"])
def test_incremental_failure_commits_equal_standalone(monkeypatch, operation):
    params = settings()
    if operation == "primary_output":
        params = replace(params, estimator=replace(params.estimator, b_min=10.0),
                         schedule=replace(params.schedule, coupled_warmup_s=0))
    else:
        params = replace(params, schedule=replace(params.schedule, coupled_warmup_s=0))

        def fail(*args, **kwargs):
            raise EstimatorStepError("invalid_denominator", "b_hat", "injected block-end failure")

        monkeypatch.setattr(scheduler, "eigenvector_rhs", fail)
    baseline = scheduler.run_estimator(positions_at=pose, settings=params)
    estimator = IncrementalEstimator(params)
    estimator.initialize(pose(0))
    with pytest.raises(EstimatorRuntimeError) as err:
        for k in range(5):
            estimator.advance_at(k * DT, pose(k * DT))
    assert err.value.failure.operation == operation
    assert estimator.result() == baseline
    if operation == "euler_step":
        assert baseline.last_committed_consensus_index == 144
        assert baseline.last_committed_eigen_index == 0


@pytest.mark.parametrize("dt,match", [(0.005, "4 ms"), (0.003, "integer multiple"),
                                       (0.0015, "integer multiple")])
def test_incompatible_plant_clocks_are_rejected(dt, match):
    with pytest.raises(ValueError, match=match):
        make_sim(dt=dt)


def forbidden(*args, **kwargs):
    pytest.fail("Production control accessed a centralized connectivity quantity.")


def test_network_route_persists_estimator_and_shares_epoch_and_packet(monkeypatch):
    sim = make_sim(steps=9)
    monkeypatch.setattr(sim, "_compute_connectivity_runtime_spectrum", forbidden)
    monkeypatch.setattr(scheduler, "run_estimator", forbidden)
    monkeypatch.setattr("diagnostics.robust_connectivity.connectivity_reference", forbidden)
    qp_calls, fast_calls = {}, {}
    compute = sim.controller.compute_control
    update = simulator_module.update_fast_state
    sim.controller.store_qp_debug_records = False

    def audit(i, kw):
        assert "lambda_2" not in kw and "v2" not in kw
        alloc = kw["connectivity_allocation"]
        definition = dict(alloc.weights)
        assert set(kw["all_fast_states"]) == {i, *definition}
        assert set(kw["all_agent_states"]) == {i, *definition}
        for j in definition:
            view = kw["all_fast_states"][j]
            assert list(view.z_pair) == list(view.y_pair) == [i]
            assert view.y_c_signs == (0.0,) * 4
        assert {m.agent_id for m in alloc.messages} == set(definition)
        assert all(set(vars(m)) == {"agent_id", "epoch", "z_c", "aggregate_y_c"} for m in alloc.messages)

    def qp(agent, env, **kw):
        audit(agent.agent_id, kw)
        assert set(a.agent_id for a in env.agents) == set(kw["all_agent_states"])
        qp_calls[kw["step_idx"], agent.agent_id] = kw
        assert kw["connectivity_allocation"].epoch == (kw["step_idx"], 0)
        return compute(agent, env, **kw)

    def step(**kw):
        i, tick = kw["i"], kw["step_idx"]
        audit(i, kw)
        captured = qp_calls[tick, i]
        assert captured["connectivity_estimate"] is kw["connectivity_estimate"]
        epoch = kw["connectivity_allocation"].epoch
        fast_calls[epoch, i] = kw
        if epoch[1] == 0:
            assert captured["connectivity_allocation"] is kw["connectivity_allocation"]
        return update(**kw)

    monkeypatch.setattr(sim.controller, "compute_control", qp)
    monkeypatch.setattr(simulator_module, "update_fast_state", step)
    result = sim.run()
    assert result.horizon_completed, result.robust_diagnostics.failure
    diag = result.robust_diagnostics
    assert len(fast_calls) == 54
    assert diag.estimator.last_committed_consensus_index == 120 + 8 * 24
    assert diag.estimator.last_committed_eigen_index == 8
    for k, record in enumerate(diag.ticks):
        assert record["committed"] and set(record["qp"]) == {0, 1, 2}
        assert [record["packets"][0]["age_end"]] == [float((k % 4 + 1) * DT)]
        assert record["packets"][0]["source_time"] == float((k // 4) * 4 * DT)
        allocation = record["allocation"]
        assert allocation["epoch"] == (k, 0)
        assert abs(allocation["net"]) <= allocation["roundoff"]
        assert record["qp"][0]["connectivity"]["mismatch"] == allocation["mismatch"][0]
        packet = record["packets"][0]
        estimate = qp_calls[k, 0]["connectivity_estimate"]
        assert (estimate.sample_time, estimate.available_time, estimate.estimator_epoch, estimate.margins) == (
            packet["source_time"], packet["available_time"], packet["epoch"], packet["margins"]
        )
        qp0 = record["qp"][0]
        unused = qp0["row_labels"].index("pairwise(i=0,j=2)")
        assert qp0["A_raw"][unused] == [0.0, 0.0] and qp0["b_raw"][unused] == 0.0
        assert all(r["intended_residual"] <= 0
                   for d in record["qp"].values() for r in d["acceptance"]["residuals"]
                   if r["intended_residual"] is not None)
    assert 2 not in qp_calls[0, 0]["all_fast_states"]
    primary = [r for r in diag.estimator.records if r.stamp.sample.stage == "normal"
               and r.stamp.output_stage == "primary"]
    for tick, sample in zip((0, 4, 8), primary, strict=True):
        assert list(sample.positions.values()) == result.trajectories[tick]


@pytest.mark.parametrize("kind", ["missing_packet", "noncausal_packet", "invalid_packet", "packet_identity", "stale_packet"])
def test_bad_packets_fail_before_qps_and_never_advance(monkeypatch, kind):
    sim = make_sim()
    reference = make_sim(steps=4).run()
    publish = sim._robust_runtime._publish
    saved = None

    def packets(record):
        nonlocal saved
        batch = publish(record)
        if batch[0].epoch == 0:
            saved = batch
            return batch
        if kind == "stale_packet":
            return saved  # Age at start is 4 ms, but age at hold end is 5 ms.
        if kind == "missing_packet":
            del batch[0]
        elif kind == "invalid_packet":
            batch[0] = replace(batch[0], gradient=None)
        elif kind == "noncausal_packet":
            batch[0] = replace(batch[0], available_time=5 * DT)
        else:
            batch[0] = replace(batch[0], agent_id=2)
        return batch

    monkeypatch.setattr(sim._robust_runtime, "_publish", packets)
    result = sim.run()
    diag = result.robust_diagnostics
    assert result.steps_completed == 4
    assert result.trajectories == reference.trajectories
    assert result.fast_z_c == reference.fast_z_c
    assert diag.failure["code"] == kind and diag.failure["agent_id"] == 0
    assert not diag.ticks[-1]["committed"] and not diag.ticks[-1]["qp"]
    assert diag.estimator.last_committed_eigen_index == 7
    if kind == "stale_packet":
        assert diag.ticks[-1]["packets"][0]["age_end"] == 0.005


def test_invalid_estimator_denominator_terminates_before_first_control(monkeypatch):
    sim = make_sim()
    previous = deepcopy(sim.fast_states)
    active = scheduler.evaluate_local_outputs

    def output(s, *, sample, averages, params):
        if sample.key.stage == "normal":
            params = replace(params, b_min=100)
        return active(s, sample=sample, averages=averages, params=params)

    monkeypatch.setattr(scheduler, "evaluate_local_outputs", output)
    result = sim.run()
    diag = result.robust_diagnostics
    assert result.steps_completed == 0 and sim.fast_states == previous
    assert diag.failure["estimator"]["code"] == "invalid_denominator"
    assert diag.estimator.last_committed_eigen_index == 6
    assert len(diag.estimator.records[-1].agents) == 1


def test_incorrect_allocation_epoch_fails_atomically(monkeypatch):
    sim = make_sim()
    prior = deepcopy(sim.fast_states)
    allocate = simulator_module.allocation_batch

    def bad(states, weights, epoch):
        batch = allocate(states, weights, epoch)
        wrong = (epoch[0] + 1, epoch[1])
        batch[1] = replace(batch[1], epoch=wrong,
                           messages=tuple(replace(m, epoch=wrong) for m in batch[1].messages))
        return batch

    monkeypatch.setattr(simulator_module, "allocation_batch", bad)
    result = sim.run()
    assert result.steps_completed == 0 and sim.fast_states == prior
    assert result.robust_diagnostics.failure["code"] == "allocation_epoch"


@pytest.mark.parametrize("kind", ["infeasible", "rejected_residual", "fast", "plant"])
def test_failed_candidate_rolls_back_full_tick(monkeypatch, kind):
    sim = make_sim()
    states = deepcopy(sim.fast_states)
    positions = sim.env.agent_positions()
    if kind in ("infeasible", "rejected_residual"):
        import controller.local_qp as local
        solve = local._solve_local_qp_osqp

        def fail(data, **options):
            if data.connectivity.estimate.agent_id != 1:
                return solve(data, **options)
            if kind == "infeasible":
                return LocalQPSolveResult((0, 0), False, "solver status=infeasible", "infeasible")
            row = next(iter(data.robust_rows.values()))
            u = tuple(20 if a >= 0 else -20 for a in row.coefficients)
            return LocalQPSolveResult(u, True, "optimal", "optimal")

        monkeypatch.setattr(local, "_solve_local_qp_osqp", fail)
    elif kind == "fast":
        update = simulator_module.update_fast_state

        def fail(**kw):
            if kw["i"] == 1 and kw["connectivity_allocation"].epoch == (0, 1):
                raise RuntimeError("injected fast substep failure")
            return update(**kw)

        monkeypatch.setattr(simulator_module, "update_fast_state", fail)
    else:
        euler = AgentState.euler_step

        def fail(self, **kw):
            euler(self, **kw)
            if self.agent_id == 1:
                raise RuntimeError("injected plant candidate failure")

        monkeypatch.setattr(AgentState, "euler_step", fail)
    result = sim.run()
    assert result.steps_completed == 0 and sim.fast_states == states and sim.env.agent_positions() == positions
    assert all(not history for history in result.control_history.values())
    diag = result.robust_diagnostics
    assert diag.estimator.last_committed_eigen_index == 6 and not diag.ticks[0]["committed"]
    assert len(diag.ticks[0]["qp"]) == 3
    if kind == "infeasible":
        assert result.local_qp_failure_kind == "solver_reported_infeasible"
    elif kind == "rejected_residual":
        failed_qp = result.qp_failure_diagnostics[1]
        assert result.local_qp_failure_kind == "numerical_retry_failure"
        assert diag.failure["failure_kind"] == "numerical_retry_failure"
        assert failed_qp["numerical_retry"]["retry_failure_kind"] == "solver_numerical_rejection"
        assert "Positive unscaled" in str(failed_qp["acceptance"]["failures"])
    elif kind == "fast":
        assert diag.failure["stage"] == "fast_update" and diag.failure["substep"] == 1
    else:
        assert diag.failure["stage"] == "plant_candidate"


def test_disabled_and_legacy_modes_use_distinct_paths(monkeypatch):
    disabled = make_sim(connectivity=False, steps=2)
    monkeypatch.setattr(disabled, "_compute_connectivity_runtime_spectrum", forbidden)
    result = disabled.run()
    assert result.horizon_completed and result.robust_diagnostics.estimator is None
    assert all("packets" not in record and "allocation" not in record for record in result.robust_diagnostics.ticks)
    assert all(state.y_c_signs == (0.0,) * 4 and state.z_c == 0 for state in disabled.fast_states.values())
    legacy = make_sim(robust=False, steps=2)
    legacy_result = legacy.run()
    assert legacy_result.horizon_completed and legacy_result.robust_diagnostics is None


def test_offline_sample_and_held_comparisons_use_only_recorded_prefix():
    sim = make_sim(steps=5)
    r = sim.run()
    assert r.horizon_completed
    trace = deepcopy(r.robust_diagnostics.records())
    trace["ticks"][-1]["committed"] = False
    trace["ticks"][0]["packets"][0]["lambda_2"] = 5.0
    report = evaluate_robust_trace(trace)
    assert report["sample_time"]["summary"]["points"] == 2
    assert report["sample_time"]["summary"]["eigenvalue_margin_violations"] >= 1
    assert report["held"]["summary"]["points"] == 12
    assert {row["fraction"] for row in report["held"]["points"]} == {0.0, 0.5, 1.0}
    assert report["held"]["points"][-1]["time"] == pytest.approx(0.004, abs=1e-17)


def test_b_profile_uses_approved_clocks_margins_and_warmup():
    cfg = RobustConnectivityConfig(enabled=True, estimator_profile="B")
    assert (cfg.lambda_error_margin, cfg.gradient_error_margin, cfg.numerical_reserve) == (0.029, 0.089, 1e-4)
    runtime = RobustRuntime(cfg, connectivity=True, dt=0.001, steps=12, n_agents=3, graph=GRAPH, seed=10)
    schedule = runtime.estimator.result().schedule
    assert schedule.consensus_per_interval == 12 and schedule.consensus_warmup_iterations == 600
    assert schedule.coupled_warmup_intervals == 1500 and schedule.motion_start_time == 6.2


def test_default_configuration_uses_simulation_seed_and_real_warmup():
    cfg = load_config(str(Path(__file__).parents[1] / "configs/default_5_agents.yaml"))
    cfg.simulation.steps = 8
    cfg.controller.robust_connectivity = RobustConnectivityConfig(enabled=True)
    _, _, sim = build(cfg)
    result = sim.run()
    diagnostics = result.robust_diagnostics.records()
    assert diagnostics["seed"] == 42
    assert diagnostics["schedule"]["motion_start_time"] == 6.2
    assert diagnostics["last_eigen_index"] == 1501
    assert result.horizon_completed, diagnostics["failure"]
