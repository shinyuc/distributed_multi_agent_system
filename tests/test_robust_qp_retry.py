"""Local numerical retries and their closed-loop acceptance and diagnostics."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import osqp
import pytest

import controller.local_qp as local
from controller.robust_qp_acceptance import UnscaledConnectivityRow
from diagnostics.robust_stream import RobustTraceWriter, iter_robust_frames
from test_robust_simulator_integration import make_sim


@pytest.fixture
def frozen_qp():
    path = Path(__file__).parent / "fixtures/phase5b1_frozen_local_qp.json"
    fixture = json.loads(path.read_text())
    qp_fields = fixture["qp"]
    qp_fields["robust_rows"] = {
        int(key): UnscaledConnectivityRow(**row) for key, row in qp_fields["robust_rows"].items()
    }
    qp_fields["disabled_rows"] = tuple(qp_fields["disabled_rows"])
    return local.LocalQPData(**qp_fields), fixture


def clf_check(result):
    return next(row for row in result.robust_acceptance.residuals if row.label.startswith("clf("))


def test_frozen_qp_retry_runs_identical_osqp_problem(frozen_qp, monkeypatch):
    qp, fixture = frozen_qp
    snapshot = deepcopy(qp)
    setup = osqp.OSQP.setup
    calls = []

    def capture(self, P, q, A, l, u, **settings):
        calls.append(((P.toarray(), q.copy(), A.toarray(), l.copy(), u.copy()), settings))
        return setup(self, P, q, A, l, u, **settings)

    monkeypatch.setattr(osqp.OSQP, "setup", capture)
    result = local.solve_local_qp_detailed(qp)
    assert result.success and result.status == "optimal"
    assert len(calls) == 2 and qp == snapshot
    first, second = calls
    for left, right in zip(first[0], second[0], strict=True):
        np.testing.assert_array_equal(left, right)
    # The two OSQP calls differ only in the two stopping tolerances.
    assert second[1] == {**first[1], "eps_abs": 1e-7, "eps_rel": 1e-7}
    retry = result.numerical_retry
    assert retry.settings == second[1]
    assert retry.wall_time >= result.wall_time > 0
    initial = retry.initial
    assert not initial.success and initial.status == "optimal"
    assert initial.num_iters == fixture["initial"]["iterations"]
    assert initial.u == pytest.approx(fixture["initial"]["candidate"], abs=1e-13)
    assert clf_check(initial).scaled_residual > clf_check(initial).scaled_tolerance
    assert clf_check(initial).scaled_tolerance == fixture["clf_tolerance"]
    assert clf_check(result).scaled_tolerance == fixture["clf_tolerance"]
    assert clf_check(result).scaled_residual < 1e-7
    assert result.u == pytest.approx(fixture["exact_optimum"], abs=2e-7)


def test_retry_verifies_against_original_hard_row_tolerances(frozen_qp, monkeypatch):
    qp, fixture = frozen_qp
    first = tuple(fixture["initial"]["candidate"])
    midway = tuple((a+b)/2 for a, b in zip(first, fixture["exact_optimum"], strict=True))
    candidates = iter([first, midway])
    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp, **_: local.LocalQPSolveResult(
        next(candidates), True, "optimal", "optimal"
    ))
    result = local.solve_local_qp_detailed(qp)
    assert result.success and result.u == midway
    assert 1e-6 < clf_check(result).scaled_residual < fixture["clf_tolerance"]


@pytest.mark.parametrize(("bad_retry", "reason"), [
    ("same_candidate", "Hard row residual"),
    ("original_box", "Actuator box"),
    ("nonfinite", "nonfinite decision"),
    ("inaccurate", "requires optimal"),
])
def test_retry_still_rejects_bad_candidates(frozen_qp, monkeypatch, bad_retry, reason):
    qp, fixture = frozen_qp
    initial = tuple(fixture["initial"]["candidate"])
    bad = {
        "same_candidate": initial,
        "original_box": (qp.robust_u_max + 1e-12, 0.0),
        "nonfinite": (float("nan"), 0.0),
        "inaccurate": tuple(fixture["exact_optimum"]),
    }[bad_retry]
    status = "optimal_inaccurate" if bad_retry == "inaccurate" else "optimal"
    # Exhaustion of this iterator would expose an extra retry.
    attempts = iter([local.LocalQPSolveResult(initial, True, "optimal", "optimal"),
                     local.LocalQPSolveResult(bad, True, status, status)])
    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp, **_: next(attempts))

    result = local.solve_local_qp_detailed(qp)
    assert not result.success and result.numerical_retry is not None
    assert reason in result.reason
    assert next(attempts, None) is None


@pytest.mark.parametrize(("status", "solver_success", "candidate", "kind"), [
    ("infeasible", False, (0.0, 0.0), "solver_reported_infeasible"),
    ("infeasible_inaccurate", False, (0.0, 0.0), "solver_inaccurate"),
    ("optimal_inaccurate", True, (0.0, 0.0), "solver_inaccurate"),
    ("exception", False, (0.0, 0.0), "solver_execution_failure"),
    ("user_limit", False, (0.0, 0.0), "solver_status_rejected"),
    ("optimal", True, (float("nan"), 0.0), "solver_numerical_rejection"),
])
def test_robust_termination_distinguishes_nonretryable_failures(
    monkeypatch, status, solver_success, candidate, kind,
):
    sim = make_sim(steps=1)
    original = local._solve_local_qp_osqp
    calls = []

    def solve(qp, **settings):
        if qp.connectivity.estimate.agent_id == 1:
            calls.append(settings)
            return local.LocalQPSolveResult(candidate, solver_success, str(status), status)
        return original(qp, **settings)

    monkeypatch.setattr(local, "_solve_local_qp_osqp", solve)
    result = sim.run()
    failed = result.robust_diagnostics.failure
    assert result.steps_completed == 0 and result.local_qp_failure_kind == kind
    assert failed["failure_kind"] == kind and kind in failed["message"]
    assert "Local QP failed" in failed["message"]
    assert calls == [{}]
    assert result.qp_failure_diagnostics[1]["numerical_retry"] is None


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_retry_snapshots_and_streamed_outcomes(monkeypatch, tmp_path, retry_succeeds):
    sim = make_sim(steps=1)
    positions, states = sim.env.agent_positions(), deepcopy(sim.fast_states)
    original = local._solve_local_qp_osqp
    attempts = []

    def solve(qp, **settings):
        if qp.connectivity.estimate.agent_id != 1:
            return original(qp, **settings)
        attempts.append((qp, deepcopy(qp)))
        if settings and retry_succeeds:
            return original(qp, **settings)
        return local.LocalQPSolveResult((qp.robust_u_max + 1e-12, 0.0), True,
                                        "optimal", "optimal", pri_res=1e-6, dua_res=1e-7)

    monkeypatch.setattr(local, "_solve_local_qp_osqp", solve)
    path = tmp_path / "retry.jsonl"
    with RobustTraceWriter(path) as writer:
        result = sim.run(robust_trace=writer)
    frames = list(iter_robust_frames(path))
    tick = next(frame["record"] for frame in frames if frame["kind"] == "tick")
    qp_record = tick["qp"]["1"]
    retry = qp_record["numerical_retry"]
    assert len(attempts) == 2 and attempts[0][0] is attempts[1][0]
    assert attempts[0][1] == attempts[1][1]
    assert retry["initial"]["status"] == "optimal"
    assert retry["initial"]["pri_res"] == 1e-6 and retry["initial"]["dua_res"] == 1e-7
    assert retry["initial"]["robust_acceptance"]["failures"]
    assert retry["settings"]["eps_abs"] == 1e-7 and retry["wall_time"] > 0
    assert not sim.controller.qp_debug_records and not result.robust_diagnostics.ticks
    if retry_succeeds:
        assert result.horizon_completed and tick["committed"]
        assert qp_record["u_returned"] == tick["applied_controls"]["1"]
        assert retry["retry_solver_time"] > 0 and retry["retry_failure_kind"] is None
        assert frames[-1]["status"] == "completed"
    else:
        assert result.steps_completed == 0 and not tick["committed"]
        assert result.local_qp_failure_kind == "numerical_retry_failure"
        assert retry["retry_failure_kind"] == "solver_numerical_rejection"
        assert qp_record["u_returned"] is None and qp_record["acceptance"]["failures"]
        assert frames[-1]["failure"]["failure_kind"] == "numerical_retry_failure"
        assert sim.env.agent_positions() == positions and sim.fast_states == states
        assert all(not history for history in result.control_history.values())


def test_exact_information_path_keeps_first_solver_result(frozen_qp, monkeypatch):
    qp, fixture = frozen_qp
    first = local.LocalQPSolveResult(tuple(fixture["initial"]["candidate"]), True,
                                     "optimal_inaccurate", "optimal_inaccurate")
    results = iter([first])
    monkeypatch.setattr(local, "_solve_local_qp_osqp", lambda qp: next(results))
    legacy = replace(qp, robust_u_max=None)
    assert local.solve_local_qp_detailed(legacy) is first
    assert first.numerical_retry is None
