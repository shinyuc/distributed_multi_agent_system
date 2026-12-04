from dataclasses import replace
from math import log1p, sqrt
from pathlib import Path
import subprocess
import tracemalloc

import pytest

import connectivity_estimation.scheduler as scheduler
import simulation.simulator as simulator_module
from config import ControllerConfig, RobustConnectivityConfig, load_config
from controller.centralized_qp import build_centralized_qp_data
from controller.distributed_controller import DistributedController
from controller.local_qp import LocalQPSolveResult, _solve_local_qp_osqp, solve_local_qp_detailed
from controller.robust_connectivity import ConnectivityEstimate
from diagnostics.robust_connectivity import evaluate_recording, evaluate_robust_trace
from diagnostics.robust_provenance import git_provenance, run_provenance
from diagnostics.robust_stream import RobustTraceWriter, iter_robust_frames, json_value
from diagnostics.run_feasibility import build
from models.agent import AgentState
from models.environment import Environment, TargetRegion
from simulation.robust_runtime import _with_active_rank
from simulation.simulator import Simulator
from test_robust_connectivity_optimization import ROBUST, assembly_args, local_data, network
from test_robust_simulator_integration import make_sim


@pytest.mark.parametrize("sign", [1, -1])
def test_real_osqp_box_active_with_reserve(network, sign):
    agents, _ = network
    for i, agent in agents.items():
        agent.position = (3.0 * i, 0.0)
    estimate = ConnectivityEstimate(0, 0.1 + 0.011 - 3, (float(sign), 0.2))
    tight = local_data(network, estimate=estimate)
    legacy_size = local_data(network, estimate=estimate, robust_connectivity=replace(ROBUST, actuator_box_reserve=0))
    raw = _solve_local_qp_osqp(legacy_size)
    reserved = solve_local_qp_detailed(tight)
    assert raw.status == reserved.status == "optimal"
    assert abs(raw.u[0]) == pytest.approx(1.0, abs=3e-5)
    assert reserved.success, reserved.reason
    assert abs(reserved.u[0]) == pytest.approx(0.999, abs=3e-5)
    assert abs(reserved.u[0]) <= 1 and abs(reserved.u[1]) < 1
    assert tight.b_raw[-4:] == [0.999] * 4
    assert tight.connectivity.intended.authority > tight.connectivity.reserved.authority


def test_augmented_and_fast_residual_share_box(network, monkeypatch):
    agents, _ = network
    args = assembly_args(network)
    central = build_centralized_qp_data(
        **args, xi=0.5, robust_connectivity=ROBUST,
        connectivity_estimates={i: ConnectivityEstimate(i, 0.4, (0.8, 0)) for i in agents},
    )
    for a, b, block in zip(central.A, central.b, central.row_blocks, strict=True):
        if block == "bounds":
            assert max(map(abs, a)) == 1 and b == 0.999
    sim = make_sim(steps=1)
    w = (20, -20)
    original = simulator_module.update_fast_state

    def force_auxiliary_velocity(**kw):
        kw["state"] = replace(kw["state"], w=w)
        # Mirror the local own-state override for the other fast components.
        kw["all_fast_states"][kw["i"]] = kw["state"]
        result = original(**kw)
        expected = 0.000025 * (kw["connectivity_allocation"].epoch[1] + 1)
        assert result.y_u == pytest.approx((expected, 0, 0, expected), abs=1e-13)
        return result

    monkeypatch.setattr(simulator_module, "update_fast_state", force_auxiliary_velocity)
    sim.fast_substeps = 2
    assert sim.run().horizon_completed


def test_robust_requires_optimal_and_box_cannot_be_inverted(monkeypatch, network):
    import controller.local_qp as local

    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda _: LocalQPSolveResult(
        (0.0, 0.0), True, "optimal_inaccurate", "optimal_inaccurate"))
    data = local_data(network)
    result = solve_local_qp_detailed(data)
    assert not result.success and result.status == "optimal_inaccurate"
    assert "requires optimal" in result.reason
    assert solve_local_qp_detailed(replace(data, robust_u_max=None)).success
    with pytest.raises(ValueError, match="actuator_box_reserve"):
        replace(ROBUST, actuator_box_reserve=1.001).optimization_box(1)


def test_rank_distinguishes_placeholders_zero_normals_and_dependence():
    result = _with_active_rank({
        "solve_ok": True, "u_solver": (0, 0),
        "A_raw": [[0, 0], [0, 0], [1, 0], [-1, 0], [0, 1], [0, 1]],
        "b_raw": [0, 0, 0, 0, 0, 2],
        "disabled_rows": (0,),
    })
    assert result["disabled_row_count"] == 1
    assert result["genuine_row_count"] == 5
    assert result["active_row_count"] == 4
    assert result["active_zero_normal_count"] == 1
    assert result["active_row_rank"] == 2
    assert result["dependent_active_nonzero_count"] == 1


def _file_run(sim, path):
    with RobustTraceWriter(path) as writer:
        return sim.run(robust_trace=writer, provenance={"fixture": "readiness"})


def test_stream_matches_memory_on_identical_simulation(tmp_path):
    sim_memory = make_sim(steps=9)
    sim_stream = make_sim(steps=9)
    memory = sim_memory.run()
    path = tmp_path / "equivalence.jsonl"
    streamed = _file_run(sim_stream, path)
    assert streamed.horizon_completed and memory.horizon_completed
    assert streamed.trajectories == memory.trajectories
    left = memory.robust_diagnostics
    right = streamed.robust_diagnostics
    assert not right.ticks and not right.estimator.records
    assert not sim_stream.controller.qp_debug_records
    assert left.estimator.last_committed_states == right.estimator.last_committed_states
    frames = list(iter_robust_frames(path))
    assert [f["record"] for f in frames if f["kind"] == "tick"] == json_value(left.records()["ticks"])
    assert [f["record"] for f in frames if f["kind"] == "estimator"] == json_value(left.estimator.records)
    assert frames[-1]["minimum_recorded_denominator"] == left.estimator_summary()["minimum_recorded_denominator"]
    assert frames[-1]["status"] == "completed" and frames[-1]["steps_completed"] == 9
    in_memory = evaluate_robust_trace(left.records())
    offline = evaluate_recording(path)
    assert all(value["summary"] == offline[kind]["summary"] for kind, value in in_memory.items())
    assert offline["held"]["summary"]["aggregate_cbf_comparisons"] == 27
    assert offline["pi_exchange"]["summary"]["points"] == 48


@pytest.mark.parametrize("warmup", [False, True])
def test_stream_preserves_early_failure_and_completed_prefix(tmp_path, monkeypatch, warmup):
    sim = make_sim(steps=10)
    initial = sim.env.agent_positions()
    if warmup:
        original = scheduler.evaluate_local_outputs

        def fail(s, *, sample, averages, params):
            if sample.key.stage == "coupled_warmup":
                params = replace(params, b_min=1e6)
            return original(s, sample=sample, averages=averages, params=params)

        monkeypatch.setattr(scheduler, "evaluate_local_outputs", fail)
        committed = 0
    else:
        original = sim._robust_runtime._publish

        def fail(sample):
            packets = original(sample)
            if packets[0].epoch == 2:
                packets.pop(1)
            return packets

        monkeypatch.setattr(sim._robust_runtime, "_publish", fail)
        committed = 8
    path = tmp_path / "early.jsonl"
    result = _file_run(sim, path)
    frames = list(iter_robust_frames(path))
    footer = frames[-1]
    rows = [f["record"] for f in frames if f["kind"] == "tick"]
    assert result.steps_completed == footer["steps_completed"] == committed
    assert sum(t["committed"] for t in rows) == committed
    assert footer["status"] == "failed"
    assert footer["failure"]["stage"] == ("estimator_warmup" if warmup else "estimator_packet")
    assert result.robust_diagnostics.failure["code"] == ("invalid_denominator" if warmup else "missing_packet")
    assert len(result.trajectories) == committed + 1 and result.trajectories[0] == initial
    if warmup:
        assert not rows and footer["estimator_record_count"] > 1
    else:
        assert rows[-1]["tick"] == 8 and not rows[-1]["committed"] and rows[-1]["qp"] == {}


def test_writer_stays_bounded_over_5000_ticks(tmp_path):
    path = tmp_path / "stress.jsonl"
    tick = {"tick": 0, "qp": {0: {"row_labels": ["x"], "A_raw": [[1, 0]], "b_raw": [1],
                                "acceptance": {"failures": [], "residuals": []}}}}
    tracemalloc.start()
    try:
        with RobustTraceWriter(path) as writer:
            writer.start({})
            for i in range(100):
                writer.tick({**tick, "tick": i})
            first, _ = tracemalloc.get_traced_memory()
            for i in range(100, 5000):
                writer.tick({**tick, "tick": i})
            last, peak = tracemalloc.get_traced_memory()
            writer.finish({"status": "completed"})
    finally:
        tracemalloc.stop()
    assert last - first < 256 * 1024
    assert peak < 1024 * 1024
    assert sum(f["kind"] == "tick" for f in iter_robust_frames(path)) == 5000


def test_provenance_hashes_dirty_tracked_and_untracked_sources(tmp_path):
    subprocess.run(("git", "init", "-q"), cwd=tmp_path, check=True)
    (tmp_path / "config.py").write_text("value = 1\n")
    subprocess.run(("git", "add", "config.py"), cwd=tmp_path, check=True)
    model = tmp_path / "controller"
    model.mkdir()
    source = model / "new.py"
    source.write_text("print(1)\n")
    first = git_provenance(tmp_path)
    assert first["dirty"] is True and "controller/new.py" in first["untracked_source_files"]
    (tmp_path / "config.py").write_text("value = 2\n")
    second = git_provenance(tmp_path)
    assert second["change_digest_sha256"] != first["change_digest_sha256"]
    source.write_text("print(2)\n")
    third = git_provenance(tmp_path)
    assert third["change_digest_sha256"] != second["change_digest_sha256"]
    assert git_provenance(tmp_path) == third


def test_seed_changes_estimator_but_not_physical_initialization():
    root = Path(__file__).resolve().parents[1]
    path = root / "configs/default_5_agents.yaml"
    config = load_config(str(path))
    config.simulation.steps = 1
    base = RobustConnectivityConfig(enabled=True, consensus_warmup_s=0.02, coupled_warmup_s=0.024)
    results = []
    hashes = []
    for seed in (123, 124):
        config.controller.robust_connectivity = replace(base, estimator_seed=seed)
        env, _, sim = build(config)
        physical = (env.agent_positions(), env.target, env.obstacles, config.simulation.seed)
        hashes.append(run_provenance(config, path, root=root)["effective_configuration_sha256"])
        results.append((physical, sim.run().robust_diagnostics))
    assert results[0][0] == results[1][0] and hashes[0] != hashes[1]
    for seed, (_, diag) in zip((123, 124), results, strict=True):
        assert diag.metadata["simulation_seed"] == 42 and diag.metadata["estimator_seed"] == seed
    assert results[0][1].estimator.records[0].agents != results[1][1].estimator.records[0].agents


@pytest.mark.parametrize("removal", [False, True])
def test_link_switch_counts_only_committed_pi_sends(removal):
    ticks = []
    for k in range(5):
        ticks.append({
            "tick": k, "time_start": k / 1000,
            "positions": {0: (0, 0), 1: (0.88975 + 0.005 * k if removal else 0.91025 - 0.005 * k, 0)},
            "qp": {}, "committed": k < 4, "applied_controls": {0: (0, 0), 1: (5 if removal else -5, 0)},
            "held_estimator_edges": [(0, 1)] if (k < 4) == removal else [],
            "estimator_progress": {"last_consensus_index": 120 + k * 6},
        })
    trace = {"graph": {"d_c": 0.9, "epsilon_c": 0.1}, "dt": 0.001, "ticks": ticks,
             "motion_start_consensus_index": 120, "schedule": {"consensus_per_interval": 24}}
    analysis = evaluate_robust_trace(trace)
    exchanges = analysis["pi_exchange"]
    assert exchanges["summary"]["points"] == 24
    assert exchanges["summary"]["unavailable_link_iterations"] == (11 if removal else 0)
    assert exchanges["summary"]["unavailable_directed_packet_bundles"] == (22 if removal else 0)
    delayed = "delayed_removals" if removal else "delayed_activations"
    assert [p["iteration"] for p in exchanges["points"] if p[delayed]] == list(range(13, 24))


def test_active_robust_rows_produce_multipliers_and_asymmetric_mismatch():
    radius = 0.8
    sigma = radius**4 / log1p(1)
    edge = sqrt(radius**2 - sqrt(sigma * log1p(0.1 / 2)))
    agents = [AgentState(0, (0, 0), (0, 0)), AgentState(1, (edge, 0), (0, 0))]
    env = Environment(agents, [], TargetRegion((1.35, 0), 1.0))
    settings = RobustConnectivityConfig(True, estimator_seed=42)
    controller = DistributedController(ControllerConfig(20, 0.2, 0.025, 2, 1, robust_connectivity=settings))
    sim = Simulator(env, controller, 0.001, 32, fast_tau=0.02, fast_xi=0.5, fast_d_c=0.9, fast_epsilon_c=0.1)
    result = sim.run()
    assert result.horizon_completed, result.robust_diagnostics.failure
    assert any(any(state["multipliers"]) for tick in result.robust_diagnostics.ticks
               for state in tick["connectivity_after"].values())
    final = [state.z_c for state in sim.fast_states.values()]
    assert max(map(abs, final)) > 1e-9 and sum(final) == pytest.approx(0, abs=1e-15)
