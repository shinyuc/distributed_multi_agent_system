"""Numerical-only obstacle reserve and original-row acceptance in robust local QPs."""

from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
import json

import numpy as np
import pytest
from scipy.optimize import linprog

from config import RobustConnectivityConfig
from controller import distributed_controller as distributed
from controller import fast_dynamics as fast
from controller import local_qp as local
from controller.centralized_qp import build_centralized_qp_data
from controller.constraints import obstacle_constraint_value
from controller.robust_connectivity import ConnectivityEstimate
from controller.robust_qp_acceptance import UnscaledConnectivityRow
from diagnostics.robust_stream import RobustTraceWriter, iter_robust_frames
from models.environment import CircularObstacle
from test_robust_connectivity_optimization import (
    ROBUST, assembly_args, fast_args, local_data, network,
)
from test_robust_simulator_integration import make_sim


FROZEN = json.loads((Path(__file__).parent / "fixtures/phase5b1s_obstacle_crossings.json").read_text())
RESERVE = 3e-6


def frozen_data(case):
    fields = deepcopy(case["qp"])
    fields["robust_rows"] = {int(i): UnscaledConnectivityRow(**row) for i, row in fields["robust_rows"].items()}
    fields["disabled_rows"] = tuple(fields["disabled_rows"])
    return local.LocalQPData(**fields)


def raw_residual(qp, i, u):
    return sum(Fraction(a)*Fraction(x) for a, x in zip(qp.A_raw[i], u, strict=True)) - Fraction(qp.b_raw[i])


def minimum_barrier(case, u):
    # The exact closest-point time can be evaluated from rational binary inputs.
    r = [Fraction(x)-Fraction(c) for x,c in zip(case["position"], case["obstacle"]["center"], strict=True)]
    v = [Fraction(x) for x in u]
    speed_squared = sum(x*x for x in v)
    dt = Fraction(str(FROZEN["plant_dt_s"]))
    t = max(Fraction(0), min(dt, -sum(x*y for x,y in zip(r,v,strict=True))/speed_squared)) if speed_squared else 0
    return sum((x+t*y)**2 for x,y in zip(r,v,strict=True)) - Fraction(case["obstacle"]["radius"])**2


def small_qp():
    return local.LocalQPData(
        P=[[1., 0.], [0., 1.]], q=[0., 0.],
        A=[[1., 0.], [0., 1.], [0., 1.], [0., 0.]], b=[0.] * 4,
        row_labels=["obstacle(i=0,k=0)", "pairwise(i=0,j=1)", "clf(i=0,active)", "obstacle(i=0,k=1)"],
        A_raw=[[1., 0.], [0., 1.], [0., 1.], [0., 0.]], b_raw=[0.] * 4,
        robust_u_max=1., disabled_rows=(3,),
    )


@pytest.mark.parametrize("value", [-1e-6, float("nan"), float("inf"), True, "3e-6"])
def test_obstacle_reserve_configuration_validation(value):
    with pytest.raises(ValueError, match="obstacle_scaled_reserve"):
        RobustConnectivityConfig(obstacle_scaled_reserve=value)


def test_local_solver_facing_reserve_uses_original_scale_and_only_obstacle_rows(network):
    obstacle = CircularObstacle((10., 0.), 0.2)
    nominal = local_data(network, obstacles=[obstacle], robust_connectivity=replace(ROBUST, obstacle_scaled_reserve=0.))
    qp = local_data(network, obstacles=[obstacle])
    i = qp.row_labels.index("obstacle(i=0,k=0)")
    # The original RHS dominates the norm, so recomputing the scale from
    # the tightened RHS would normalize the solver RHS back to 1.
    expected_rhs = 3*(100-0.2**2)
    assert qp.A_raw[i] == [20., -0.] and qp.b_raw[i] == expected_rhs
    assert qp.obstacle_rows[i].scale == expected_rhs
    assert qp.obstacle_rows[i].original_rhs == expected_rhs
    assert qp.A == nominal.A and qp.A[i] == [20/expected_rhs, -0.]
    assert qp.b[i] == 1.-RESERVE and nominal.b[i] == 1.
    assert qp.b[:i] + qp.b[i+1:] == nominal.b[:i] + nominal.b[i+1:]
    assert qp.b_raw == nominal.b_raw and qp.A_raw == nominal.A_raw
    assert qp.P == nominal.P and qp.q == nominal.q and qp.disabled_rows == nominal.disabled_rows
    assert qp.robust_rows == nominal.robust_rows


def test_original_obstacle_acceptance_and_zero_reserve():
    original = small_qp()
    no_reserve = local._reserve_obstacle_rows(original, 0.)
    reserved = local._reserve_obstacle_rows(original, RESERVE)
    assert no_reserve.A == original.A and no_reserve.b == original.b
    assert set(reserved.obstacle_rows) == {0}
    assert reserved.b == [-RESERVE, 0., 0., 0.]
    assert reserved.b_raw == original.b_raw

    def check(data, u):
        return local._verify_robust_local_qp(data, local.LocalQPSolveResult(u, True, "optimal", "optimal"))

    positive = check(no_reserve, (1e-10, 0.))
    assert not positive.success and positive.reason.startswith("Positive unscaled obstacle residual")
    endpoint = check(reserved, (0., 1e-6))
    # Exact original equality is accepted even though the buffered solver row
    # has positive residual. Pairwise and CLF allowances remain in effect.
    assert endpoint.success
    assert endpoint.robust_acceptance.residuals[0].scaled_residual == RESERVE
    details = endpoint.robust_acceptance.obstacle_residuals
    assert [(r.label, r.original_residual) for r in details] == [(reserved.row_labels[0], 0.)]
    assert endpoint.robust_acceptance.residuals[1].scaled_tolerance == 1e-5 + 1e-5*1e-6
    assert endpoint.robust_acceptance.residuals[2].scaled_tolerance == 1e-5 + 1e-5*1e-6


def test_original_obstacle_sign_is_checked_even_when_scaled_evaluation_rounds_to_zero():
    qp = local.LocalQPData(
        P=[[1., 0.], [0., 1.]], q=[0., 0.], A=[[1., 2.**-54]], b=[1.],
        A_raw=[[1., 2.**-54]], b_raw=[1.], row_labels=["obstacle(i=0,k=0)"], robust_u_max=1.,
    )
    outcome = local._verify_robust_local_qp(
        local._reserve_obstacle_rows(qp, 0.), local.LocalQPSolveResult((1., 1.), True, "optimal", "optimal"),
    )
    assert not outcome.success
    assert outcome.robust_acceptance.residuals[0].scaled_residual == 0.
    assert outcome.robust_acceptance.obstacle_residuals[0].original_residual == 2.**-54


def test_strict_obstacle_and_connectivity_checks_remain_independent(tmp_path):
    data = small_qp()
    data.row_labels.append("robust_connectivity(i=0,sign=+1,+1)")
    data.A.append([0., 1.])
    data.A_raw.append([0., 1.])
    data.b.append(-1e-4)
    data.b_raw.append(-1e-4)
    data.robust_rows[4] = UnscaledConnectivityRow((0., 1.), 0., -1e-4, 1.)
    qp = local._reserve_obstacle_rows(data, RESERVE)
    candidate = local.LocalQPSolveResult((0., 1e-7), True, "optimal", "optimal")
    result = local._verify_robust_local_qp(qp, candidate)
    assert not result.success
    assert result.robust_acceptance.failures == (
        "Positive unscaled robust connectivity residual: robust_connectivity(i=0,sign=+1,+1)",
    )
    path = tmp_path / "trace.jsonl"
    diagnostic = {"row_labels": qp.row_labels, "acceptance": asdict(result.robust_acceptance)}
    with RobustTraceWriter(path) as writer:
        writer.start({})
        writer.tick({"qp": {0: diagnostic}})
    _, tick = iter_robust_frames(path)
    checks = tick["record"]["qp"]["0"]["acceptance"]
    assert checks["obstacle_residuals"] == [{
        "label": qp.row_labels[0], "original_residual": 0., "solver_scaled_rhs": -RESERVE, "scale": 1.,
    }]
    assert len([r for r in checks["residuals"] if r["intended_residual"] is not None]) == 1


def test_retry_uses_identical_solver_facing_rows_after_obstacle_rejection(monkeypatch):
    data = local._reserve_obstacle_rows(small_qp(), RESERVE)
    attempts = []

    def solve(qp, **kwargs):
        attempts.append((qp, qp.A.copy(), qp.b.copy(), kwargs))
        u = (1e-7, 0.) if len(attempts) == 1 else (-4e-6, 0.)
        return local.LocalQPSolveResult(u, True, "optimal", "optimal")

    monkeypatch.setattr(local, "_solve_local_qp_osqp", solve)
    final = local.solve_local_qp_detailed(data)
    assert final.success and final.numerical_retry is not None
    assert final.numerical_retry.initial.reason.startswith("Positive unscaled obstacle residual")
    first, retry = attempts
    assert first[0] is data and retry[0] is data
    assert first[1:3] == retry[1:3]
    assert first[3] == {}
    assert retry[3]["settings"]["eps_abs"] == retry[3]["settings"]["eps_rel"] == 1e-7


def test_numerical_obstacle_reserve_leaves_augmented_qp_and_fast_state_unchanged(network):
    _, states = network
    obstacle = CircularObstacle((0.1, 0.), 0.2)
    for state in states.values():
        state.w = (0.2, -0.15)
        state.y_obs = [0.3]
    state = states[0]
    estimate = ConnectivityEstimate(0, 0.4, (0.8, -0.25))
    configs = [replace(ROBUST, obstacle_scaled_reserve=value) for value in (0., RESERVE, 0.01)]
    baseline_states = deepcopy(states)
    fast_results = [
        fast.update_fast_state(
            state, **{**fast_args(network), "obstacles": [obstacle], "robust_connectivity": settings},
            connectivity_estimate=estimate,
        )
        for settings in configs
    ]
    assert fast_results[0] == fast_results[1] == fast_results[2]
    expected = 0.3 + 0.005 / 0.02 * obstacle_constraint_value((0., 0.), state.w, obstacle.center, 0.2, 3.)
    assert fast_results[0].y_obs == pytest.approx([expected])
    assert fast_results[0].w != state.w and states == baseline_states
    estimates = {i: ConnectivityEstimate(i, 0.4, (0.8, -0.25)) for i in states}
    augmented = [
        build_centralized_qp_data(
            **{**assembly_args(network), "obstacles": [obstacle]}, xi=0.5,
            robust_connectivity=settings, connectivity_estimates=estimates,
        )
        for settings in configs
    ]
    assert augmented[0] == augmented[1] == augmented[2]


@pytest.mark.parametrize("case", FROZEN["cases"], ids=lambda case: f"tick-{case['tick']}-agent-{case['agent_id']}")
def test_archived_first_crossing_is_reproduced_then_prevented(case):
    archived = frozen_data(case)
    baseline = local.solve_local_qp_detailed(archived)
    assert baseline.success and baseline.status == "optimal" and baseline.numerical_retry is None
    assert baseline.u == tuple(case["applied_control"])
    assert minimum_barrier(case, baseline.u) < 0

    reserved = local._reserve_obstacle_rows(archived, RESERVE)
    for qp in (archived, reserved):
        witness = linprog([0.,0.], A_ub=qp.A, b_ub=qp.b, bounds=[(None,None)]*2, method="highs",
                          options={"primal_feasibility_tolerance": 1e-9})
        assert witness.success and (np.asarray(qp.A)@witness.x-qp.b).max() <= 1e-9
    result = local.solve_local_qp_detailed(reserved)
    assert result.success and result.status == "optimal"
    assert minimum_barrier(case, result.u) >= 0
    assert all(raw_residual(reserved, i, result.u) <= 0 for i in case["obstacle_indices"])
    assert all(r.intended_residual <= 0 for r in result.robust_acceptance.residuals if r.intended_residual is not None)
    assert len(result.robust_acceptance.obstacle_residuals) == len(case["obstacle_indices"])


def test_failed_obstacle_retry_rolls_back_the_full_network_tick(monkeypatch):
    sim = make_sim(steps=1)
    before = sim.env.agent_positions()
    states = deepcopy(sim.fast_states)
    original = local._solve_local_qp_osqp
    build_data = distributed.build_local_qp_data
    attempts = []

    def assemble(**kwargs):
        if kwargs["i"] == 1:
            return local._reserve_obstacle_rows(small_qp(), RESERVE)
        return build_data(**kwargs)

    def solve(qp, **kwargs):
        if qp.obstacle_rows:
            attempts.append(qp)
            return local.LocalQPSolveResult((1e-7, 0.), True, "optimal", "optimal")
        return original(qp, **kwargs)

    monkeypatch.setattr(distributed, "build_local_qp_data", assemble)
    monkeypatch.setattr(local, "_solve_local_qp_osqp", solve)
    result = sim.run()
    assert result.steps_completed == 0 and result.local_qp_failure_kind == "numerical_retry_failure"
    assert len(attempts) == 2 and attempts[0] is attempts[1]
    assert "Positive unscaled obstacle residual" in result.qp_failure_diagnostics[1]["solve_reason"]
    assert sim.env.agent_positions() == before and sim.fast_states == states
    assert all(not history for history in result.control_history.values())


def test_exact_information_solver_is_unaffected_by_obstacle_reserve(network):
    configs = [RobustConnectivityConfig(obstacle_scaled_reserve=value) for value in (0., 0.01)]
    inputs = [
        local_data(network, enable_connectivity_constraint=False, robust_connectivity=settings,
                   obstacles=[CircularObstacle((0.8, 0.), 0.2)])
        for settings in configs
    ]
    assert inputs[0] == inputs[1] and not inputs[0].obstacle_rows
    for qp in inputs:
        assert qp.robust_u_max is None
        outcome = local.solve_local_qp_detailed(qp)
        assert outcome.success and outcome.robust_acceptance is None and outcome.numerical_retry is None
