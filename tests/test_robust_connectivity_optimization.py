"""Phase 5A.1 fixtures exercise optimization without an estimator or simulator."""

from copy import deepcopy
from dataclasses import replace
from itertools import product
from math import dist, exp, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog
import yaml

import controller.fast_dynamics as fast
import controller.local_qp as local
from config import ControllerConfig, RobustConnectivityConfig, load_config
from controller.centralized_controller import CentralizedController
from controller.centralized_qp import build_centralized_qp_data
from controller.distributed_controller import DistributedController, LocalQPInfeasibleError
from controller.robust_connectivity import (
    ConnectivityAllocation,
    ConnectivityEstimate,
    ConnectivityMessage,
    aggregate_connectivity_multiplier,
    build_robust_connectivity_rows,
    connectivity_block_feasibility,
    step_robust_connectivity,
)
from models.agent import AgentState
from models.environment import CircularObstacle, Environment, TargetRegion
from models.fast_state import init_fast_state_complete_graph

SIGNS = tuple(product((-1, 1), repeat=2))
ROBUST = RobustConnectivityConfig(enabled=True)
ETA = 0.1
EPOCH = (11, 0)
DC = 0.9
IDENTITY = [[1.0, 0.0], [0.0, 1.0]]
ALGEBRA_TOL = 2e-14
FINITE_DIFFERENCE_TOL = 2e-9


@pytest.fixture
def network():
    positions = ((0.0, 0.0), (0.5, 0.0), (1.1, 0.2))
    agents = {i: AgentState(i, x, (0.0, 0.0)) for i, x in enumerate(positions)}
    states = {i: init_fast_state_complete_graph(i, len(positions)) for i in agents}
    return agents, states


def edge_weight(left, right):
    gap = DC - dist(left, right)
    return exp(-1 / gap) if gap > 0 else 0.0


def allocation_for(network, i=0, epoch=EPOCH):
    agents, states = network
    neighbors = [j for j in agents if j != i and dist(agents[i].position, agents[j].position) < DC]
    return ConnectivityAllocation(
        i, epoch,
        tuple((j, edge_weight(agents[i].position, agents[j].position)) for j in reversed(neighbors)),
        tuple(ConnectivityMessage.from_state(j, epoch, states[j]) for j in neighbors),
    )


def assembly_args(network):
    agents, states = network
    return dict(
        all_agent_states=agents, all_fast_states=states, u_max=1.0, obstacles=[],
        gamma_1=2.0, gamma_2=3.0, gamma_3=1.7, d_0=0.15, d_c=DC, epsilon_c=0.1,
        eta=ETA, target_center=(0.5, 0.0), sigma=IDENTITY, epsilon=0.01,
        enable_connectivity_constraint=True, alpha_connectivity=1.0, alpha_clf=1.0,
    )


def local_data(network, *, estimate=None, i=0, **overrides):
    _, states = network
    args = dict(
        **assembly_args(network), state=states[i], i=i, step_idx=EPOCH[0],
        robust_connectivity=ROBUST, connectivity_allocation=allocation_for(network, i),
        connectivity_estimate=estimate if estimate is not None else ConnectivityEstimate(i, 0.4, (0.8, -0.25)),
    )
    args.update(overrides)
    return local.build_local_qp_data(**args)


def rows_for(estimate, settings=ROBUST):
    return build_robust_connectivity_rows(
        estimate, agent_id=estimate.agent_id, settings=settings, n_agents=3,
        eta=ETA, alpha_connectivity=1.0,
    )


def fast_args(network, i=0):
    agents, _ = network
    args = assembly_args(network)
    args.update(i=i, step_idx=EPOCH[0], dt=0.005, tau=0.02, xi=0.5, x_i=agents[i].position,
                u_i=(-0.2, 0.15), n_agents=len(agents), robust_connectivity=ROBUST,
                connectivity_allocation=allocation_for(network, i))
    return args


@pytest.mark.parametrize("u", [(-0.22, 0.16), (0.0, -0.3), (0.2, 0.0), (0.0, 0.0)])
def test_four_rows_and_independent_robust_to_exact_implication(u):
    estimate = ConnectivityEstimate(0, 0.23, (0.2, -0.1))
    rows = rows_for(estimate)
    beta = np.array(estimate.gradient)
    b0 = (0.23 - ETA - 0.011) / 3
    # Set this fixture exactly inside the robust boundary, independently of the row builder.
    mismatch = b0 + beta @ u - 0.045 * np.linalg.norm(u, 1) - 0.004
    normals = np.array(rows.normals)
    np.testing.assert_allclose(normals, -beta + 0.045 * np.array(SIGNS), atol=ALGEBRA_TOL, rtol=0)
    intended, reserved = rows.right_hand_sides(mismatch)
    np.testing.assert_allclose(max(normals @ u - intended), -0.004, atol=ALGEBRA_TOL, rtol=0)
    np.testing.assert_allclose(rows.reserved_residuals(u, mismatch), normals @ u - reserved,
                               atol=ALGEBRA_TOL, rtol=0)
    assert intended - reserved == pytest.approx(1e-4, abs=ALGEBRA_TOL)
    for eigen_error in (-0.023, 0.0, 0.011):
        for direction in ((1, 0), (-1, 0), (0, 1), (0.6, -0.8)):
            true_beta = beta - 0.045 * np.array(direction)
            true_eigenvalue = estimate.lambda_2 - eigen_error
            exact = -(true_beta @ u) - (true_eigenvalue - ETA) / 3 + mismatch
            assert exact <= -0.004 + ALGEBRA_TOL


def test_unreserved_zero_error_rows_and_other_rows_match_legacy(network):
    agents, states = network
    v = {0: 1 / sqrt(2), 1: 0.0, 2: -1 / sqrt(2)}
    lam = 0.4
    states[0].z_c, states[1].z_c = 0.15, -0.3
    obstacle = CircularObstacle((2.0, 2.0), 0.3)
    exact = local_data(network, robust_connectivity=None, lambda_2=lam, v2=v, obstacles=[obstacle])
    index = next(i for i, label in enumerate(exact.row_labels) if label.startswith("connectivity("))
    beta = fast.compute_beta_i(0, states[0], states, agents, DC, 0.1, v)
    robust = local_data(
        network, estimate=ConnectivityEstimate(0, lam, beta), obstacles=[obstacle],
        robust_connectivity=replace(ROBUST, lambda_error_margin=0.0, gradient_error_margin=0.0,
                                    actuator_box_reserve=0.0, obstacle_scaled_reserve=0.0),
    )
    assert robust.P == exact.P and robust.q == exact.q == [0.0, 0.0]
    assert list(robust.robust_rows) == list(range(index, index + 4))
    for row in robust.robust_rows.values():
        assert row.coefficients == tuple(exact.A_raw[index])
        assert row.intended_rhs == pytest.approx(exact.b_raw[index], abs=ALGEBRA_TOL)
    for attr in ("A", "b", "A_raw", "b_raw", "row_labels"):
        a, b = getattr(exact, attr), getattr(robust, attr)
        assert a[:index] + a[index+1:] == b[:index] + b[index+4:]


def test_local_central_and_fast_use_same_reserved_mathematics(network):
    agents, states = network
    estimates = {i: ConnectivityEstimate(i, 0.4 + i / 10, (0.4 - i / 8, -0.6)) for i in agents}
    for i in agents:
        states[i].z_c = 0.03 * (1 - i)
        states[i].w = (0.2 * i, 0.1 * (i - 1))
    central = build_centralized_qp_data(
        **assembly_args(network), xi=0.5, robust_connectivity=ROBUST, connectivity_estimates=estimates,
    )
    assert central.block_counts["connectivity"] == 4 * len(agents)
    assert sum(label.startswith("z_c[") for label in central.decision_labels) == len(agents)
    decision = np.zeros(len(central.q))
    for i in agents:
        decision[2*i:2*i+2] = states[i].w
        decision[central.decision_labels.index(f"z_c[{i}]")] = states[i].z_c
    augmented = iter(central.robust_rows.items())
    for i in agents:
        qp = local_data(network, estimate=estimates[i], i=i)
        mismatch = allocation_for(network, i).mismatch(states[i].z_c)
        residuals = rows_for(estimates[i]).reserved_residuals(states[i].w, mismatch)
        for (index, row), residual in zip(qp.robust_rows.items(), residuals, strict=True):
            augmented_index, joint = next(augmented)
            assert qp.row_labels[index] == central.row_labels[augmented_index]
            assert row.scale == max(np.linalg.norm(row.coefficients), abs(row.reserved_rhs), 1e-8)
            np.testing.assert_allclose(np.array(qp.A[index]) * row.scale, row.coefficients, atol=ALGEBRA_TOL, rtol=0)
            assert qp.b[index] * row.scale == pytest.approx(row.reserved_rhs, abs=ALGEBRA_TOL)
            assert np.dot(row.coefficients, states[i].w) - row.reserved_rhs == pytest.approx(residual, abs=ALGEBRA_TOL)
            assert np.dot(joint.coefficients, decision) - joint.reserved_rhs == pytest.approx(residual, abs=ALGEBRA_TOL)
            assert np.dot(central.A[augmented_index], decision) - central.b[augmented_index] == pytest.approx(
                residual / joint.scale, abs=ALGEBRA_TOL
            )


def test_lagrangian_gradients_against_independent_finite_differences(network):
    agents, states = network
    estimates = {i: ConnectivityEstimate(i, 0.36 + i / 17, (0.21 - i / 9, 0.3 + i / 20)) for i in agents}
    w = np.array(((0.31, -0.22), (0.2, 0.18), (-0.44, 0.12)))
    z = np.array((0.1, -0.2, 0.4))
    mu = np.array(((0.01, 0.3, 0.2, 0.07), (0.17, 0.61, 0.03, 0.21), (0.2, 0.3, 0.11, 0.32)))
    xi, step = 0.5, 0.25
    for i in agents:
        states[i] = replace(states[i], w=tuple(w[i]), z_c=z[i], y_c_signs=tuple(mu[i]))

    def lagrangian(control, allocation):
        value = (np.sum(control**2) + xi * np.sum(allocation**2)) / 2
        for i, agent in agents.items():
            for s, multiplier in zip(SIGNS, mu[i], strict=True):
                value += multiplier * (
                    np.dot(-np.array(estimates[i].gradient) + 0.045 * np.array(s), control[i])
                    - (estimates[i].lambda_2 - 0.1 - 0.011) / 3
                    + 1e-4 + sum(edge_weight(agent.position, peer.position) * (allocation[i] - allocation[j])
                                 for j, peer in agents.items() if i != j)
                )
        return value

    for i in agents:
        result = step_robust_connectivity(rows_for(estimates[i]), allocation_for(network, i), states[i],
                                          dt=0.005, tau=0.02, xi=xi)
        for axis in range(2):
            delta_w = np.zeros_like(w)
            delta_w[i, axis] = 1e-6
            fd = (lagrangian(w + delta_w, z) - lagrangian(w - delta_w, z)) / 2e-6
            assert w[i, axis] - result.primal_term[axis] == pytest.approx(fd, abs=FINITE_DIFFERENCE_TOL)
        delta_z = np.zeros_like(z)
        delta_z[i] = 1e-6
        fd = (lagrangian(w, z + delta_z) - lagrangian(w, z - delta_z)) / 2e-6
        assert (z[i] - result.z_c) / step == pytest.approx(fd, abs=FINITE_DIFFERENCE_TOL)
        assert aggregate_connectivity_multiplier(states[i].y_c_signs) == pytest.approx(sum(mu[i]), abs=ALGEBRA_TOL)
    assert sum(allocation_for(network, i).mismatch(z[i]) for i in agents) == pytest.approx(0, abs=ALGEBRA_TOL)


def test_fast_projection_neighbor_only_and_off_gating(network, monkeypatch):
    agents, states = network
    states[0] = replace(states[0], w=(0.6, -0.4), z_c=0.12, y_c_signs=(0.0, 0.003, 0.2, 0.05))
    states[1] = replace(states[1], z_c=0.02, y_c_signs=(0.04, 0.01, 0.0, 0.07))
    estimate = ConnectivityEstimate(0, 0.111, (0.2, 0.3))
    kwargs = fast_args(network)
    kwargs.update(step_idx=0, connectivity_allocation=allocation_for(network, epoch=(0, 0)))
    snapshot = kwargs["connectivity_allocation"]
    assert [msg.agent_id for msg in snapshot.messages] == [1]
    message = snapshot.messages[0]
    assert set(vars(message)) == {"agent_id", "epoch", "z_c", "aggregate_y_c"}
    assert message.epoch == (0, 0) and message.z_c == 0.02
    assert message.aggregate_y_c == pytest.approx(0.12, abs=ALGEBRA_TOL)
    before = deepcopy(states)
    no_connectivity = fast.update_fast_state(states[0], **{**kwargs, "enable_connectivity_constraint": False})

    def exact_spectrum_forbidden(*args, **kwargs):
        pytest.fail("Robust fast dynamics used the legacy spectrum.")

    monkeypatch.setattr(fast, "compute_beta_i", exact_spectrum_forbidden)
    monkeypatch.setattr(fast, "connectivity_constraint_value", exact_spectrum_forbidden)
    result = fast.update_fast_state(states[0], connectivity_estimate=estimate, **kwargs)
    dot = np.dot(estimate.gradient, states[0].w)
    mismatch = edge_weight(agents[0].position, agents[1].position) * (0.12 - 0.02)
    residuals = [-dot + 0.045 * np.dot(s, states[0].w) + mismatch + 1e-4 for s in SIGNS]
    expected_y = [max(0.0, y + 0.25 * g) for y, g in zip(states[0].y_c_signs, residuals, strict=True)]
    assert result.y_c_signs == pytest.approx(expected_y, abs=ALGEBRA_TOL)
    assert result.y_c_signs[:2] == (0.0, 0.0)
    assert result.y_c_signs[2] > states[0].y_c_signs[2]
    term = sum(y * (np.array(estimate.gradient) - 0.045 * np.array(s))
               for s, y in zip(SIGNS, states[0].y_c_signs, strict=True))
    np.testing.assert_allclose(np.array(result.w) - no_connectivity.w, 0.25 * term, atol=ALGEBRA_TOL, rtol=0)
    assert result.y_pair == no_connectivity.y_pair and result.y_u == no_connectivity.y_u
    assert result.z_pair == no_connectivity.z_pair and result.z_clf == no_connectivity.z_clf
    assert no_connectivity.z_c == no_connectivity.y_c == result.y_c == 0.0
    assert no_connectivity.y_c_signs == (0.0,) * 4
    assert states == before


@pytest.mark.parametrize("bad", ["missing", "nonneighbor", "mixed_epoch", "duplicate"])
def test_neighbor_message_batches_are_validated(network, bad):
    _, states = network
    snapshot = allocation_for(network)
    msg = snapshot.messages[0]
    cases = {
        "missing": (),
        "nonneighbor": (ConnectivityMessage.from_state(2, EPOCH, states[2]),),
        "mixed_epoch": (replace(msg, epoch=(11, 1)),),
        "duplicate": (msg, msg),
    }
    with pytest.raises(ValueError):
        replace(snapshot, messages=cases[bad])


@pytest.mark.parametrize("beta,radii,bounds,q", [
    ((2.0, -1.0), (0.5, 0.25), (0.5, 0.5), 1.125),
    ((2.0, -1.0), (0.5, 0.25), (0.5, 0.5), 1.126),
    ((0.5, -0.25), (0.5, 0.25), (1.0, 1.0), 0.0),
    ((0.5, -0.25), (0.5, 0.25), (1.0, 1.0), 0.01),
    ((0.5, -0.25), (0.5, 0.25), (1.0, 1.0), -0.01),
    ((2.0, 0.25), (0.5, 0.25), (0.0, 1.0), 0.0),
])
def test_isolated_feasibility_against_independent_lp(beta, radii, bounds, q):
    diagnostic = connectivity_block_feasibility(beta, radii, bounds, q)
    result = linprog(
        (0.0, 0.0), A_ub=[tuple(s * d - b for s, d, b in zip(sign, radii, beta, strict=True))
                           for sign in SIGNS],
        b_ub=[-q] * 4, bounds=[(-limit, limit) for limit in bounds], method="highs",
    )
    assert result.success == diagnostic.isolated_feasible
    assert diagnostic.has_positive_authority == (diagnostic.authority > 0.0)
    if abs(beta[0]) <= radii[0] and abs(beta[1]) <= radii[1]:
        assert diagnostic.authority == 0.0


def test_current_allocation_and_packet_can_change_local_feasibility(network):
    _, states = network
    weak = ConnectivityEstimate(0, 0.4, (0.03, 0.0))
    good = local_data(network, estimate=weak)
    assert good.connectivity.reserved.isolated_feasible
    assert local.solve_local_qp_detailed(good).success
    states[0].z_c = 2.0
    bad = local_data(network, estimate=weak)
    assert not bad.connectivity.intended.isolated_feasible
    assert not bad.connectivity.intended.has_positive_authority
    assert local.solve_local_qp_detailed(bad).status == "infeasible"
    stronger = replace(weak, lambda_2=0.9)
    assert local.solve_local_qp_detailed(local_data(network, estimate=stronger)).success


def test_isolated_feasibility_does_not_report_the_full_qp_feasible(network):
    agents, _ = network
    obstacle = CircularObstacle(agents[0].position, 0.2)
    qp = local_data(network, obstacles=[obstacle])
    assert qp.connectivity.reserved.isolated_feasible
    result = local.solve_local_qp_detailed(qp)
    assert not result.success and result.status == "infeasible"


def test_multiple_active_rows_are_accepted_without_licq(network, monkeypatch):
    settings = replace(ROBUST, lambda_error_margin=0.0)
    qp = local_data(network, estimate=ConnectivityEstimate(0, ETA, (0.5, 0.0)),
                    robust_connectivity=settings)
    assert np.linalg.matrix_rank([row.coefficients for row in qp.robust_rows.values()]) == 2
    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp: local.LocalQPSolveResult(
        (0.0, 0.0), True, "optimal", "optimal"))
    solved = local.solve_local_qp_detailed(qp)
    assert solved.success
    sign_checks = [check for check in solved.robust_acceptance.residuals if check.intended_residual is not None]
    assert len(sign_checks) == 4
    assert [check.intended_residual for check in sign_checks] == [0.0] * 4
    assert all(check.reserved_residual > 0 for check in sign_checks)


def test_solver_accepts_feasible_qp_with_duplicate_active_rows(network):
    settings = replace(ROBUST, lambda_error_margin=0.0, gradient_error_margin=0.0)
    qp = local_data(network, estimate=ConnectivityEstimate(0, 0.07, (0.5, 0.0)),
                    robust_connectivity=settings)
    # The minimum-norm reserved optimum sets every duplicate row to equality.
    normals = [row.coefficients for row in qp.robust_rows.values()]
    assert len(normals) == 4 and np.linalg.matrix_rank(normals) == 1
    expected = (ETA - 0.07) / (3 * 0.5) + 1e-4 / 0.5
    result = local.solve_local_qp_detailed(qp)
    assert result.success
    assert result.u == pytest.approx((expected, 0.0), abs=2e-5)
    assert not result.robust_acceptance.failures


@pytest.mark.parametrize("status", ["infeasible", "user_limit", "solver_error"])
def test_robust_policy_rejects_ineligible_status(network, monkeypatch, status):
    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp: local.LocalQPSolveResult(
        (0.0, 0.0), True, status, status))
    result = local.solve_local_qp_detailed(local_data(network))
    assert not result.success and result.status == status
    assert result.robust_acceptance.failures


def test_scaled_residual_cannot_hide_positive_intended_residual(network, monkeypatch):
    qp = local_data(network, estimate=ConnectivityEstimate(0, 0.05, (1e9, 0.0)))
    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp, **_: local.LocalQPSolveResult(
        (0.0, 0.0), True, "optimal", "optimal"))
    result = local.solve_local_qp_detailed(qp)
    assert not result.success
    checks = [check for check in result.robust_acceptance.residuals if check.intended_residual is not None]
    assert all(0 < check.scaled_residual < 1e-5 for check in checks)
    assert all(check.intended_residual > 0 for check in checks)
    assert "unscaled" in result.reason
    with pytest.raises(ValueError, match="unscaled"):
        local.solve_local_qp(qp)


@pytest.mark.parametrize("candidate,reason", [
    ((1.000000001, 0.0), "Actuator box"),
    ((0.9, 0.0), "Hard row residual"),
    ((float("nan"), 0.0), "nonfinite decision"),
])
def test_candidate_checks_box_and_other_hard_rows(network, monkeypatch, candidate, reason):
    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp, **_: local.LocalQPSolveResult(
        candidate, True, "optimal", "optimal"))
    result = local.solve_local_qp_detailed(local_data(network, enable_connectivity_constraint=False))
    assert not result.success and reason in result.reason


def test_controller_fixture_success_rejection_and_state_preservation(network, monkeypatch):
    agents, states = network
    env = Environment(list(agents.values()), [], TargetRegion((0.5, 0.0), 1))
    config = ControllerConfig(1.0, 0.15, 1.7, 2.0, 1.0, robust_connectivity=ROBUST)
    controller = DistributedController(config)
    estimate = ConnectivityEstimate(0, 0.105, (0.8, -0.25))
    kwargs = dict(
        fast_state=states[0], all_fast_states=states, all_agent_states=agents, step_idx=EPOCH[0],
        d_c=DC, epsilon_c=0.1, eta=ETA, connectivity_estimate=estimate,
        connectivity_allocation=allocation_for(network),
    )
    before = deepcopy(network)
    control = controller.compute_control(agents[0], env, **kwargs)
    assert control[0] > 0
    assert controller.qp_debug_records[EPOCH[0], 0]["solve_ok"]
    joint = CentralizedController(replace(config, mode="centralized"))
    estimates = {i: ConnectivityEstimate(i, 0.4, (0.8, -0.25)) for i in agents}
    assert joint.compute_controls(env, **kwargs, connectivity_estimates=estimates).keys() == agents.keys()

    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp, **_: local.LocalQPSolveResult(
        (0.0, 0.0), True, "optimal", "optimal"))
    with pytest.raises(LocalQPInfeasibleError) as rejected:
        controller.compute_control(agents[0], env, **kwargs)
    assert rejected.value.diagnostics["u_returned"] is None
    assert rejected.value.diagnostics["acceptance"]["failures"]
    assert network == before
    with pytest.raises(ValueError, match="mismatched"):
        fast.update_fast_state(states[0], connectivity_estimate=estimate,
                               **{**fast_args(network), "connectivity_allocation": allocation_for(network, 1)})
    assert network == before


def test_robust_master_switch_omits_all_connectivity_rows(network):
    qp = local_data(network, enable_connectivity_constraint=False,
                    connectivity_estimate=None, connectivity_allocation=None)
    assert not qp.robust_rows and qp.connectivity is None
    assert not any("connectivity" in label for label in qp.row_labels)
    args = assembly_args(network)
    args["enable_connectivity_constraint"] = False
    central = build_centralized_qp_data(**args, xi=0.5, robust_connectivity=ROBUST)
    assert not central.robust_rows and "connectivity" not in central.block_counts


def test_default_yaml_and_opt_in_empirical_b_budgets(tmp_path):
    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/default_5_agents.yaml").read_text())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert not load_config(str(path)).controller.robust_connectivity.enabled
    raw["controller"]["robust_connectivity"] = {
        "enabled": True, "lambda_error_margin": 0.029, "gradient_error_margin": 0.089,
    }
    path.write_text(yaml.safe_dump(raw))
    settings = load_config(str(path)).controller.robust_connectivity
    assert settings == RobustConnectivityConfig(True, 0.029, 0.089, 1e-4)
    raw["controller"]["alpha_connectivity"] = 0.9
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="alpha_connectivity"):
        load_config(str(path))


@pytest.mark.parametrize("overrides", [
    {"lambda_error_margin": -0.01}, {"gradient_error_margin": float("nan")},
    {"numerical_reserve": 0.0}, {"numerical_reserve": float("inf")},
])
def test_robust_invalid_margins_and_reserve(overrides):
    with pytest.raises(ValueError, match="robust_connectivity"):
        replace(ROBUST, **overrides)


@pytest.mark.parametrize("field,value", [("alpha_connectivity", 0.7), ("alpha_clf", 1.2),
                                        ("debug_disable_clf_coupling", True)])
def test_robust_rejects_inconsistent_couplings_in_configuration_and_builders(network, field, value):
    base = ControllerConfig(1.0, 0.15, 1.7, 2.0, 1.0)
    replace(base, **{field: value})  # The restrictions apply only in robust mode.
    with pytest.raises(ValueError, match=field):
        replace(base, robust_connectivity=ROBUST, **{field: value})
    with pytest.raises(ValueError, match=field):
        local_data(network, **{field: value})
    with pytest.raises(ValueError, match=field):
        fast.update_fast_state(network[1][0], **{**fast_args(network), field: value})
