"""Independent equations, numerical policy, and integration for Centralized-Exact."""

from dataclasses import replace
from math import exp, isclose, log, sqrt

import numpy as np
import osqp
import pytest
from scipy.optimize import LinearConstraint, minimize

from analysis.hold_safety import score_hold_clearance, summarize_centralized_exact_holds
from config import ControllerConfig, RobustConnectivityConfig
from connectivity_estimation.geometry import GraphParameters
from connectivity_estimation.reference import connectivity_reference
from controller import centralized_exact_controller as exact
from controller import centralized_exact_qp as joint
from controller.centralized_controller import CentralizedController
from controller.controller_factory import build_controller
from controller.distributed_controller import DistributedController
from diagnostics.centralized_exact_stream import CentralizedExactTraceWriter, iter_centralized_exact_frames
from models.agent import AgentState
from models.environment import CircularObstacle, Environment, TargetRegion
from simulation.simulator import Simulator


GRAPH = GraphParameters(0.9, 0.1)
SIGMA = [[1.0, 0.0], [0.0, 1.0]]
POSITIONS = {19: (0.2, 0.0), -4: (-0.2, 0.0)}
CONFIG = ControllerConfig(20.0, 0.2, 0.025, 2.0, 1.0, mode="centralized_exact")
# Several float64 operations per analytic coefficient. Finite differences
# additionally incur cancellation at O(eps/step) and central truncation O(step²).
COEFFICIENT_ATOL = 3e-14
FD_ATOL = 3e-8


def build_qp(positions=POSITIONS, *, graph=GRAPH, obstacles=(), config=CONFIG, eta=0.1,
             center=(0.0, 0.0), sigma=SIGMA, epsilon=0.5):
    reference = connectivity_reference(positions, graph=graph)
    return joint.build_centralized_exact_qp(positions, obstacles, reference, config=config, graph=graph, eta=eta,
                                             target_center=center, sigma=sigma, epsilon=epsilon)


def make_sim(positions=POSITIONS, obstacles=(), *, graph=GRAPH, config=CONFIG, eta=0.1,
             center=(0.0, 0.0), sigma=SIGMA, epsilon=0.5, steps=1):
    agents = [AgentState(i, position, (0.0, 0.0)) for i, position in positions.items()]
    env = Environment(agents, list(obstacles), TargetRegion(center, 1.0, sigma))
    return Simulator(env, build_controller(config), 0.001, steps, fast_d_c=graph.d_c, fast_epsilon_c=graph.epsilon_c,
                     fast_gamma_1=config.cbf_rate, fast_d_0=config.safety_distance, fast_eta=eta, fast_epsilon=epsilon)


def test_objective_and_every_physical_row_with_nonconsecutive_ids():
    obstacle = CircularObstacle((1.3, 0.1), 0.12)
    qp = build_qp(obstacles=[obstacle], center=(0.65, 0.1), sigma=[[1.0, 0.25], [0.25, 1.0]])
    assert qp.agent_ids == (-4, 19)
    np.testing.assert_array_equal(qp.P, np.eye(4))
    np.testing.assert_array_equal(qp.q, np.zeros(4))
    assert qp.row_blocks == ("pairwise", "obstacle", "obstacle", "connectivity", "clf", *("actuator",) * 8)

    # At d=0.4 and R=0.8, the two-agent eigenvalue is 2w. Its
    # distance derivative has opposite signs at the two endpoints.
    R, d = 0.8, 0.4
    weight = 2 ** ((1 - (d / R) ** 2) ** 2) - 1
    positive_beta = 8 * d * log(2) * (R * R - d * d) * (weight + 1) / R ** 4
    # Closed-form gradient for a nonzero XY cross term. Only the left
    # agent lies outside the inner ellipse.
    v = 0.85 ** 2 + 0.5 * 0.85 * 0.1 + 0.1 ** 2 - 0.5
    gate = exp(-1 / v)
    grad = 2 * gate * (1 + 1 / v) * np.array([-0.875, -0.3125])
    expected_normals = np.vstack((
        [0.8, 0, -0.8, 0], [3.0, 0.2, 0, 0], [0, 0, 2.2, 0.2],
        [-positive_beta, 0, positive_beta, 0], [*grad, 0, 0],
        np.repeat(np.eye(4), 2, axis=0) * np.tile([1, -1], 4)[:, None],
    ))
    expected_rhs = [2 * (0.4 ** 2 - 0.2 ** 2), 2 * (1.5 ** 2 + 0.1 ** 2 - 0.12 ** 2),
                    2 * (1.1 ** 2 + 0.1 ** 2 - 0.12 ** 2), 2 * weight - 0.1, -0.025 * gate * v, *[20] * 8]
    np.testing.assert_allclose(qp.A_raw, expected_normals, atol=COEFFICIENT_ATOL, rtol=0)
    np.testing.assert_allclose(qp.b_raw, expected_rhs, atol=COEFFICIENT_ATOL, rtol=0)


@pytest.mark.parametrize(("distance", "active", "underflow"), [(0.8995, True, True), (0.9, False, False), (0.901, False, False)])
def test_pair_activity_uses_geometry_even_when_distributed_gate_underflows(distance, active, underflow):
    # The middle agent connects the two endpoints in the weighted graph.
    qp = build_qp({2: (0, 0), 8: (distance, 0), 11: (0.43, 0.07)})
    assert ("pairwise(i=2,j=8)" in qp.row_labels) == active
    assert ((2, 8) in qp.underflow_pairs) == underflow


def test_global_clf_trades_descent_across_separate_gated_components():
    qp = build_qp({1: (-0.6, 0), 2: (0, 0), 3: (0.6, 0)}, epsilon=0.8)
    index = qp.row_blocks.index("clf")
    left, right = qp.A_raw[index, [0, 4]]
    assert left < 0 < right and qp.A_raw[index, 2] == 0
    # The right agent makes no progress and is disconnected from the left
    # in the gated CLF graph. The left block can satisfy the global sum.
    candidate = np.array([1, 0, 0, 0, 0, 0])
    assert qp.A_raw[index] @ candidate < qp.b_raw[index] < 0
    assert right * candidate[4] == 0

    inactive = build_qp()
    index = inactive.row_blocks.index("clf")
    np.testing.assert_array_equal(inactive.A_raw[index], np.zeros(4))
    assert inactive.b_raw[index] == 0


def test_connectivity_row_matches_independent_multi_agent_finite_difference():
    positions = {14: (0.41, 0.16), -8: (-0.36, 0.15), 2: (0.03, -0.21), 30: (0.56, -0.12)}
    qp = build_qp(positions)
    points = np.asarray([positions[i] for i in qp.agent_ids])

    def lambda_2(x):
        distances_sq = ((x[:, None] - x[None, :]) ** 2).sum(axis=2)
        weights = 2 ** np.maximum(1 - distances_sq / 0.8 ** 2, 0) ** 2 - 1
        np.fill_diagonal(weights, 0)
        return np.linalg.eigvalsh(np.diag(weights.sum(axis=1)) - weights)[1]

    perturbations = (1e-5 * np.eye(8)).reshape(8, 4, 2)
    beta = np.array([(lambda_2(points + p) - lambda_2(points - p)) / 2e-5 for p in perturbations])
    index = qp.row_blocks.index("connectivity")
    np.testing.assert_allclose(qp.A_raw[index], -beta, atol=FD_ATOL, rtol=0)
    assert qp.b_raw[index] == pytest.approx(lambda_2(points) - 0.1, abs=COEFFICIENT_ATOL)
    np.testing.assert_array_equal(qp.A_raw, build_qp(dict(reversed(list(positions.items())))).A_raw)
    ref = connectivity_reference(positions, graph=GRAPH)
    flipped = joint.build_centralized_exact_qp(
        positions, (), replace(ref, fiedler=-ref.fiedler), config=CONFIG, graph=GRAPH, eta=0.1,
        target_center=(0, 0), sigma=SIGMA, epsilon=0.5,
    )
    np.testing.assert_array_equal(qp.A_raw, flipped.A_raw)
    with pytest.raises(ValueError, match="aligned"):
        joint.build_centralized_exact_qp(
            positions, (), replace(ref, agent_ids=tuple(reversed(ref.agent_ids))), config=CONFIG, graph=GRAPH,
            eta=0.1, target_center=(0, 0), sigma=SIGMA, epsilon=0.5,
        )


def test_numerical_reserves_only_affect_approved_rows_and_units():
    qp = build_qp(obstacles=[CircularObstacle((9.0, 0), 0.2)])
    for k, block in enumerate(qp.row_blocks):
        original = qp.b_raw[k]
        if block == "obstacle":
            assert qp.scales[k] == original  # Far obstacle, RHS dominates the normal.
            assert qp.b[k] == 1 - 3e-6
        elif block == "connectivity":
            assert qp.b[k] == (original - 2e-4) / qp.scales[k]
        elif block == "actuator":
            assert qp.scales[k] == original - 1e-3 and qp.b[k] == 1
        else:
            assert qp.b[k] == original / qp.scales[k]
        np.testing.assert_array_equal(qp.A[k], qp.A_raw[k] / qp.scales[k])


def test_pure_clf_frozen_qp_has_analytical_minimum_norm_solution():
    qp = build_qp(center=(2, 0))
    k = qp.row_blocks.index("clf")
    a, b = qp.A_raw[k], qp.b_raw[k]
    analytic = (b / (a @ a)) * a
    assert np.all(qp.A @ analytic <= qp.b + 1e-14)
    solution = joint.solve_centralized_exact_qp(qp)
    assert solution.accepted
    # This active halfspace has unit-scale coefficients after normalization.
    # The initial OSQP tolerance bounds the observed control error well below 2e-5.
    assert solution.attempts[-1].candidate == pytest.approx(analytic, abs=2e-5)


RETRY_OBSTACLES = [
    CircularObstacle((-0.7352466978173438, -0.2014132956879769), 0.5611000972030087),
    CircularObstacle((-0.20901603418454462, 0.29307145169243465), 0.34111148809554614),
    CircularObstacle((-0.03858150160780757, 0.5369703389027416), 0.49413166176246204),
]


def test_real_retry_preserves_frozen_qp_and_agrees_with_independent_slsqp(monkeypatch):
    qp = build_qp({4: (-0.2, 0), 9: (0.2, 0.05)}, obstacles=RETRY_OBSTACLES,
                  config=replace(CONFIG, u_max=3, clf_rate=0.3), center=(0.3630877013538969, -3.04163091141848),
                  sigma=[[1, 0], [0, 0.8]], epsilon=0.25)
    inputs = []
    osqp_setup = osqp.OSQP.setup

    def capture_setup(self, P, q, A, l, u, **settings):
        inputs.append((self, [P.toarray(), q.copy(), A.toarray(), l.copy(), u.copy()], settings))
        return osqp_setup(self, P, q, A, l, u, **settings)

    monkeypatch.setattr(osqp.OSQP, "setup", capture_setup)
    result = joint.solve_centralized_exact_qp(qp)
    assert result.accepted
    initial, retry = result.attempts
    assert initial.status == retry.status == "optimal"
    assert not initial.accepted and retry.accepted
    assert [row.label for row in initial.rows if not row.accepted] == ["obstacle(i=4,k=0)"]
    assert next(row.original_residual for row in initial.rows if not row.accepted) > 5e-6
    assert inputs[0][0] is not inputs[1][0]
    for a, b in zip(inputs[0][1], inputs[1][1], strict=True):
        np.testing.assert_array_equal(a, b)
    assert inputs[1][2] == {**inputs[0][2], "eps_abs": 1e-7, "eps_rel": 1e-7}
    assert [row.scaled_tolerance is None for row in initial.rows] == [row.scaled_tolerance is None for row in retry.rows]
    independent = minimize(lambda x: 0.5 * (x @ x), np.zeros(4), jac=lambda x: x, method="SLSQP",
                           constraints=LinearConstraint(qp.A, -np.inf, qp.b), options={"ftol": 1e-13})
    assert independent.success
    np.testing.assert_allclose(retry.candidate, independent.x, rtol=0, atol=5e-7)


@pytest.mark.parametrize("block", ["obstacle", "connectivity"])
def test_represented_original_checks_find_sub_ulp_positive_residuals(block):
    # At binary64 precision 1 + 2**-54 rounds to 1. The exact raw check
    # must still reject the joint candidate for any strict row type.
    qp = joint.CentralizedExactQP((1, 2), np.eye(4), np.zeros(4), np.array([[1, 2 ** -54, 0, 0]]),
                                 np.ones(1), np.array([[1, 2 ** -54, 0, 0]]), np.ones(1), np.ones(1),
                                 ("frozen",), (block,), 1.0, ())
    row, = joint.verify_centralized_exact_candidate(qp, (1, 1, 0, 0))
    assert row.original_residual == 2 ** -54 > row.scaled_residual == 0
    assert row.scaled_tolerance is None and not row.accepted


def test_original_actuator_faces_reject_the_next_float_outside_the_box():
    qp = build_qp()
    rows = joint.verify_centralized_exact_candidate(qp, (np.nextafter(20.0, np.inf), 0, 0, 0))
    row = next(row for row in rows if row.label == "agent[-4].actuator(ux<=umax)")
    assert row.original_residual == np.spacing(20.0) and not row.accepted


def test_generic_rows_keep_scaled_acceptance_and_original_residuals():
    qp = build_qp()
    k = qp.row_blocks.index("pairwise")
    boundary = qp.b_raw[k] / qp.A_raw[k, 0]
    row = joint.verify_centralized_exact_candidate(qp, (boundary + 1e-6, 0, 0, 0))[k]
    assert row.original_residual > 0 and row.accepted
    assert 1e-5 < row.scaled_tolerance < 2e-5
    assert not joint.verify_centralized_exact_candidate(qp, (boundary + 1e-4, 0, 0, 0))[k].accepted


def test_independent_check_distinguishes_original_and_tightened_infeasibility():
    original = build_qp(obstacles=[CircularObstacle(POSITIONS[-4], 0.1)])
    result = joint.solve_centralized_exact_qp(original)
    assert result.failure_kind == "original_qp_infeasible"
    assert result.feasibility["original"]["certificate"]["type"] == "zero_row"
    assert len(result.attempts) == 1

    distance = 0.79
    positions = {-4: (-distance / 2, 0.0), 19: (distance / 2, 0.0)}
    reference = connectivity_reference(positions, graph=GRAPH)
    # On the line the connectivity lower bound on relative closing velocity
    # increases from 0 to 2e-4/beta, while the pair upper bound is 1e-4/beta.
    beta = reference.gradient[0, 0]
    d0 = sqrt(distance ** 2 - distance * 1e-4 / beta)
    reserved = build_qp(positions, config=replace(CONFIG, safety_distance=d0), eta=reference.lambda_2)
    result = joint.solve_centralized_exact_qp(reserved)
    assert result.failure_kind == "reserve_induced_qp_infeasibility"
    assert result.feasibility["original"]["verdict"] == "F"
    assert result.feasibility["tightened"]["certificate"]["type"] == "farkas"
    assert len(result.attempts) == 1


def test_solver_infeasibility_claim_is_checked_against_a_feasible_frozen_system(monkeypatch):
    monkeypatch.setattr(joint, "_osqp_attempt", lambda qp, tol: joint.CentralizedQPAttempt("primal infeasible", tol))
    solve = joint.solve_centralized_exact_qp(build_qp())
    assert solve.failure_kind == "qp_solver_failure"
    assert solve.feasibility["original"]["verdict"] == solve.feasibility["tightened"]["verdict"] == "F"
    assert len(solve.attempts) == 1


@pytest.mark.parametrize(("status", "kind", "expected_calls"), [
    ("solved inaccurate", "qp_solver_failure", 1), ("exception", "qp_solver_failure", 1),
    ("malformed", "numerical_solution_rejection", 1), ("optimal", "numerical_solution_rejection", 2),
])
def test_rejected_tick_leaves_every_agent_unadvanced(monkeypatch, tmp_path, status, kind, expected_calls):
    sim = make_sim(center=(2, 0), steps=2)
    original_attempt = joint._osqp_attempt
    calls = []

    def fail_after_commit(qp, tolerance):
        calls.append(tolerance)
        if len(calls) == 1:
            return original_attempt(qp, tolerance)
        if status == "optimal":
            candidate = (21, 0, 0, 0)
            return joint.CentralizedQPAttempt(status, tolerance, candidate,
                                               rows=joint.verify_centralized_exact_candidate(qp, candidate))
        if status == "malformed":
            return joint.CentralizedQPAttempt("optimal", tolerance, candidate=(float("nan"),), error="invalid")
        return joint.CentralizedQPAttempt(status, tolerance)

    monkeypatch.setattr(joint, "_osqp_attempt", fail_after_commit)
    path = tmp_path / "rejected.jsonl"
    with CentralizedExactTraceWriter(path) as trace:
        result = sim.run(centralized_exact_trace=trace)
    assert result.steps_completed == result.termination_step == 1
    assert result.termination_reason == kind and result.infeasible_step is None
    assert len(calls) == 1 + expected_calls
    assert sim.env.agent_positions() == result.trajectories[-1]
    assert result.trajectories[0] != result.trajectories[-1]
    assert all(len(history) == 1 for history in result.control_history.values())
    failed_tick = list(iter_centralized_exact_frames(path))[-2]["record"]
    assert not failed_tick["committed"] and "controls" not in failed_tick
    assert len(failed_tick["solve"]["attempts"]) == expected_calls
    assert summarize_centralized_exact_holds(path)["holds_scored"] == 1


@pytest.mark.parametrize(("positions", "spectral_case", "near"), [
    ({4: (-0.25, 0), 1: (0.25, 0), 10: (0, sqrt(3) / 4)}, "repeated", False),
    ({4: (-0.25, 0), 1: (0.25, 0), 10: (0, sqrt(3) / 4 + 1e-4)}, "near_repeated", True),
    ({4: (-1, 0), 1: (1, 0)}, "disconnected", False),
])
def test_spectral_classification_controls_commit_and_calls_reference_once(monkeypatch, tmp_path, positions, spectral_case, near):
    sim = make_sim(positions)
    calls = []
    reference = exact.connectivity_reference

    def observed(positions, **kwargs):
        calls.append(positions)
        return reference(positions, **kwargs)

    monkeypatch.setattr(exact, "connectivity_reference", observed)
    path = tmp_path / "spectral.jsonl"
    with CentralizedExactTraceWriter(path) as trace:
        result = sim.run(centralized_exact_trace=trace)
    header, tick, footer = iter_centralized_exact_frames(path)
    assert calls == [positions]
    assert header["agent_ids"] == sorted(positions)
    record = tick["record"]
    assert record["spectrum"]["spectral_case"] == spectral_case
    assert record["spectrum"]["sensitive"] is near
    assert record["committed"] is near and (record["qp"] is not None) is near
    assert footer["termination_reason"] == ("completed" if near else "spectral_reference_failure")
    assert result.steps_completed == int(near) and result.infeasible_step is None
    assert sim.fast_states == {}


def test_hold_safety_finds_an_interior_only_violation_and_tangency():
    scores = score_hold_clearance([[-1.0, 0], [-1.0, 0.1]], [[2.0, 0], [2.0, 0]],
                                  [[0.0, 0], [0.0, 0]], [[0.0, 0], [0.0, 0]], [0.1, 0.1], 1.0)
    np.testing.assert_allclose(scores["offset_s"], [0.5, 0.5])
    assert isclose(scores["clearance"][0], -0.1, abs_tol=1e-14)
    assert scores["start_s"][0] == pytest.approx(0.45)
    assert scores["end_s"][0] == pytest.approx(0.55)
    assert scores["clearance"][1] == 0 and np.isnan(scores["start_s"][1])
    assert scores["rechecked_signs"] == 1
    tangent = score_hold_clearance([-1.0, 0.1], [2.0, 0], [0.0, 0], [0.0, 0], 0.1, 1.0)
    assert tangent["clearance"] == 0 and tangent["rechecked_signs"] == 1


def test_factory_keeps_the_existing_modes_and_default():
    config = ControllerConfig(20.0, 0.2, 0.025, 2.0, 1.0)
    assert config.mode == "distributed"
    assert isinstance(build_controller(config), DistributedController)
    assert isinstance(build_controller(replace(config, mode="centralized")), CentralizedController)
    robust = RobustConnectivityConfig(enabled=True)
    assert isinstance(build_controller(replace(config, robust_connectivity=robust)), DistributedController)
    with pytest.raises(ValueError, match="robust mode disabled"):
        build_controller(replace(CONFIG, robust_connectivity=robust))
