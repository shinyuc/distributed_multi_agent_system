"""Local QP data construction for one agent.

This module builds the per-agent quadratic objective and affine inequality
constraints in the form:

    minimize    1/2 u_i^T P u_i + q^T u_i
    subject to  A u_i <= b
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from config import RobustConnectivityConfig
from controller.constraints import obstacle_constraint_coefficients
from controller.fast_dynamics import (
    clf_coupling_gates,
    compute_V_i,
    compute_beta_i,
    h_ij,
)
from controller.robust_connectivity import (
    AllocationEpoch,
    ConnectivityAllocation,
    ConnectivityBlockFeasibility,
    ConnectivityEstimate,
    build_robust_connectivity_rows,
    connectivity_block_feasibility,
)
from controller.robust_qp_acceptance import (
    ELIGIBLE_STATUSES,
    RobustQPAcceptance,
    UnscaledConnectivityRow,
    UnscaledObstacleRow,
    verify_robust_qp_candidate,
)
from models.agent import AgentState, Vector2
from models.environment import CircularObstacle
from models.fast_state import FastState


@dataclass
class LocalConnectivityDiagnostics:
    estimate: ConnectivityEstimate
    epoch: AllocationEpoch
    mismatch: float
    intended: ConnectivityBlockFeasibility
    reserved: ConnectivityBlockFeasibility


@dataclass
class LocalQPData:
    """Container for one-agent QP objective and inequality constraints."""

    P: list[list[float]]
    q: list[float]
    A: list[list[float]]
    b: list[float]
    row_labels: list[str]
    # Unscaled rows before numerical row scaling. Obstacle rows retain their
    # mathematical RHS; the solver uses A/b above.
    A_raw: list[list[float]] = field(default_factory=list)
    b_raw: list[float] = field(default_factory=list)
    robust_u_max: float | None = None
    robust_rows: dict[int, UnscaledConnectivityRow] = field(default_factory=dict)
    connectivity: LocalConnectivityDiagnostics | None = None
    disabled_rows: tuple[int, ...] = ()
    optimization_u_max: float | None = None
    obstacle_rows: dict[int, UnscaledObstacleRow] = field(default_factory=dict)


@dataclass
class LocalQPSolveResult:
    """Final local QP outcome, with the initial attempt retained on retry."""

    u: tuple[float, float]
    success: bool
    reason: str
    status: str | None
    num_iters: int | None = None
    solve_time: float | None = None
    wall_time: float | None = None
    pri_res: float | None = None
    dua_res: float | None = None
    robust_acceptance: RobustQPAcceptance | None = None
    numerical_retry: LocalQPNumericalRetry | None = None


@dataclass(frozen=True)
class LocalQPNumericalRetry:
    initial: LocalQPSolveResult
    settings: dict[str, Any]
    wall_time: float


def solve_local_qp(qp_data: LocalQPData) -> tuple[float, float]:
    """Solve local QP with OSQP and return (u_x, u_y)."""
    result = solve_local_qp_detailed(qp_data)
    if qp_data.robust_u_max is not None and not result.success:
        raise ValueError(result.reason)
    return result.u


def solve_local_qp_with_status(
    qp_data: LocalQPData,
) -> tuple[tuple[float, float], bool, str]:
    """Solve local QP and return (u, success, reason)."""
    result = solve_local_qp_detailed(qp_data)
    return result.u, result.success, result.reason


# The local QP used to be solved through cvxpy (solver=OSQP); it is now passed to OSQP
# directly, reproducing what that call did so that results and reported statuses are
# unchanged:
#   - same OSQP data: P, q, A (csc), l = -inf, u = b;
#   - the settings that were in effect: cvxpy's defaults eps_abs = eps_rel = 1e-5 and
#     max_iter = 10000, verbose off, and polishing off (cvxpy forwarded polish=False,
#     which OSQP >= 1 maps onto "polishing"); OSQP's warm_starting default is left as is
#     and has no effect on a freshly set-up solver;
#   - cvxpy's status names (cvxpy OSQP.STATUS_MAP for OSQP >= 1, keyed by status_val);
#   - cvxpy's reporting: iteration count only when a solution is present, solve time =
#     OSQP run_time, and the same exception messages for solver errors and NaN data.
_OSQP_SETTINGS = dict(eps_abs=1e-5, eps_rel=1e-5, max_iter=10000, verbose=False, polishing=False)
_ROBUST_RETRY_OSQP_SETTINGS = {**_OSQP_SETTINGS, "eps_abs": 1e-7, "eps_rel": 1e-7}
_ROBUST_HARD_ROW_TOLERANCES = dict(eps_abs=1e-5, eps_rel=1e-5)
# OSQP otherwise picks the first importable backend among cuda, mkl, builtin (or the one named
# by the OSQP_ALGEBRA_BACKEND environment variable), so installing osqp-cuda / osqp-mkl would
# silently change the linear solver. The builtin CPU backend is the one all results so far used.
_OSQP_ALGEBRA = "builtin"
_OSQP_STATUS = {
    1: "optimal",
    2: "optimal_inaccurate",
    3: "infeasible",
    4: "infeasible_inaccurate",
    5: "unbounded",
    6: "unbounded_inaccurate",
    7: "user_limit",
    8: "user_limit",
    10: "solver_error",
    11: "solver_error",
}
_OSQP_SOLUTION_PRESENT = {"optimal", "optimal_inaccurate", "user_limit"}
_OSQP_FAILED_MESSAGE = (
    "Solver 'OSQP' failed. Try another solver, or solve with verbose=True for more information."
)


def local_qp_solver_metadata() -> dict[str, Any]:
    """Describe the local QP solve (solver, version, backend, effective settings) for run metadata.

    Backend, linear solver and precision are read from an OSQP instance set up exactly as in
    solve_local_qp_detailed, so they report what is actually used.
    """
    meta: dict[str, Any] = {
        "solver": "OSQP, called directly by controller.local_qp.solve_local_qp_detailed (no cvxpy)",
        "osqp_version": None,
        "setup": "fresh OSQP instance per QP; no warm start from previous solves",
        "settings": dict(_OSQP_SETTINGS),
        "robust_numerical_retry": {
            "max_retries": 1,
            "settings": dict(_ROBUST_RETRY_OSQP_SETTINGS),
            "hard_row_acceptance": dict(_ROBUST_HARD_ROW_TOLERANCES),
        },
        "requested_algebra": _OSQP_ALGEBRA,
        "algebra": None,
        "linear_solver": None,
        "float_precision": None,
    }
    try:
        import osqp
        import scipy.sparse as sp

        meta["osqp_version"] = osqp.__version__
        probe = osqp.OSQP(algebra=_OSQP_ALGEBRA)
        probe.setup(sp.csc_matrix(np.eye(2)), np.zeros(2), sp.csc_matrix(np.eye(2)), np.full(2, -np.inf),
                    np.ones(2), **_OSQP_SETTINGS)
        meta["algebra"] = probe.algebra
        meta["linear_solver"] = f"{probe.solver_type} ({probe.settings.linsys_solver.name})"
        meta["float_precision"] = "float32" if probe.ext.OSQP_USE_FLOAT == 1 else "float64"
    except Exception as exc:  # metadata must never break a run
        meta["probe_error"] = f"{type(exc).__name__}: {exc}"
    return meta


def _osqp_residuals(results: Any) -> tuple[float | None, float | None]:
    info = getattr(results, "info", None)
    if info is None:
        return None, None
    pri = getattr(info, "pri_res", getattr(info, "prim_res", None))
    dua = getattr(info, "dua_res", getattr(info, "dual_res", None))
    return (float(pri) if pri is not None else None, float(dua) if dua is not None else None)


def solve_local_qp_detailed(qp_data: LocalQPData) -> LocalQPSolveResult:
    """Solve the local QP, retrying one fully checked residual rejection in robust mode."""
    result = _solve_local_qp_osqp(qp_data)
    if qp_data.robust_u_max is None:
        return result
    initial = _verify_robust_local_qp(qp_data, result)
    acceptance = initial.robust_acceptance
    assert acceptance is not None
    # Ineligible statuses, malformed candidates and row evaluation failures do
    # not authorize a retry. A complete residual check isolates candidate accuracy.
    if (initial.success or not acceptance.residuals
            or len(acceptance.residuals) != len(qp_data.row_labels)):
        return initial

    started = time.perf_counter()
    retry = _solve_local_qp_osqp(qp_data, settings=_ROBUST_RETRY_OSQP_SETTINGS)
    final = _verify_robust_local_qp(qp_data, retry)
    return replace(final, numerical_retry=LocalQPNumericalRetry(
        initial, dict(_ROBUST_RETRY_OSQP_SETTINGS), time.perf_counter() - started,
    ))


def _verify_robust_local_qp(qp_data: LocalQPData, result: LocalQPSolveResult) -> LocalQPSolveResult:
    if not result.success or result.status != "optimal":
        reason = (
            f"Robust mode requires optimal status, received {result.status}."
            if result.success else result.reason
        )
        return replace(
            result, success=False, reason=reason,
            robust_acceptance=RobustQPAcceptance((f"Rejected solver result: {reason}",)),
        )
    try:
        acceptance = verify_robust_qp_candidate(
            result.u, decision_dim=2, control_dim=2, u_max=qp_data.robust_u_max,
            A=qp_data.A, b=qp_data.b, labels=qp_data.row_labels,
            connectivity_rows=qp_data.robust_rows,
            obstacle_rows=qp_data.obstacle_rows,
            **_ROBUST_HARD_ROW_TOLERANCES,
        )
    except (ArithmeticError, ValueError) as exc:
        acceptance = RobustQPAcceptance((f"Residual verification failed: {exc}",))
    if acceptance.failures:
        return replace(result, success=False, reason=acceptance.failures[0], robust_acceptance=acceptance)
    return replace(result, robust_acceptance=acceptance)


def _solve_local_qp_osqp(
    qp_data: LocalQPData, *, settings: dict[str, Any] | None = None,
) -> LocalQPSolveResult:
    # Fallback policy: if assembly/solve fails or problem is not solved reliably,
    # return (0.0, 0.0) so control remains well-defined and simulation can continue.
    try:
        import osqp
        import scipy.sparse as sp
    except ImportError:
        # WARNING: Fallback path if OSQP is unavailable.
        return LocalQPSolveResult((0.0, 0.0), False, "osqp import failed", None)

    try:
        P = np.asarray(qp_data.P, dtype=float)
        q = np.asarray(qp_data.q, dtype=float)
        A = np.asarray(qp_data.A, dtype=float)
        b = np.asarray(qp_data.b, dtype=float)

        if P.shape != (2, 2) or q.shape != (2,):
            # WARNING: Fallback path if QP dimensions are invalid.
            return LocalQPSolveResult(
                (0.0, 0.0), False, f"invalid objective dimensions P={P.shape}, q={q.shape}", None
            )
        if A.size == 0:
            A = np.zeros((0, 2), dtype=float)
            b = np.zeros((0,), dtype=float)
        if A.ndim != 2 or A.shape[1] != 2 or b.ndim != 1 or A.shape[0] != b.shape[0]:
            # WARNING: Fallback path if inequality dimensions are invalid.
            return LocalQPSolveResult(
                (0.0, 0.0),
                False,
                f"invalid inequality dimensions A={A.shape}, b={b.shape}",
                None,
            )

        # Same data checks (and messages) cvxpy applied before calling OSQP.
        if not np.allclose(P, P.T):
            raise ValueError("Quadratic form matrices must be symmetric/Hermitian.")
        if not (np.isfinite(P).all() and np.isfinite(q).all() and np.isfinite(A).all()):
            raise ValueError("Problem data contains NaN or Inf. Check your parameter values and constants.")
        if np.isnan(b).any():
            raise ValueError("Problem data contains NaN. Check your parameter values and constants.")

        t0 = time.perf_counter()
        solver = osqp.OSQP(algebra=_OSQP_ALGEBRA)
        if settings is None:
            # Resolve the default at call time so temporary solver overrides apply.
            settings = _OSQP_SETTINGS
        solver.setup(sp.csc_matrix(P), q, sp.csc_matrix(A), np.full(b.shape, -np.inf), b, **settings)
        results = solver.solve(raise_error=False)
        wall = time.perf_counter() - t0
        status = _OSQP_STATUS.get(results.info.status_val, "solver_error")
        if status == "solver_error":
            raise RuntimeError(_OSQP_FAILED_MESSAGE)
        num_iters = results.info.iter if status in _OSQP_SOLUTION_PRESENT else None
        solve_time = results.info.run_time
        pri_res, dua_res = _osqp_residuals(results)
        details = dict(
            status=status,
            num_iters=int(num_iters) if num_iters is not None else None,
            solve_time=float(solve_time) if solve_time is not None else None,
            wall_time=wall,
            pri_res=pri_res,
            dua_res=dua_res,
        )

        if status not in ELIGIBLE_STATUSES or results.x is None:
            # WARNING: Fallback path if QP is infeasible or solver failed.
            return LocalQPSolveResult((0.0, 0.0), False, f"solver status={status}", **details)

        return LocalQPSolveResult((float(results.x[0]), float(results.x[1])), True, status, **details)
    except Exception as exc:
        # WARNING: Fallback path for any runtime solver/assembly error.
        return LocalQPSolveResult((0.0, 0.0), False, f"exception: {exc}", "exception")


def _row_scale(a_x: float, a_y: float, b: float) -> float:
    return max(math.sqrt(a_x * a_x + a_y * a_y), abs(b), 1e-8)


def _append_row(
    A: list[list[float]],
    b: list[float],
    row_labels: list[str],
    a_row: Vector2,
    b_val: float,
    label: str,
    A_raw: list[list[float]] | None = None,
    b_raw: list[float] | None = None,
) -> float:
    # Numerically equivalent positive row scaling: (a^T u <= b) -> ((a/s)^T u <= b/s)
    # with s = max(||a||_2, |b|, 1e-8).
    a0 = float(a_row[0])
    a1 = float(a_row[1])
    b_scalar = float(b_val)
    s = _row_scale(a0, a1, b_scalar)

    A.append([a0 / s, a1 / s])
    b.append(b_scalar / s)
    row_labels.append(label)
    if A_raw is not None and b_raw is not None:
        A_raw.append([a0, a1])
        b_raw.append(b_scalar)
    return s


def _reserve_obstacle_rows(data: LocalQPData, scaled_reserve: float) -> LocalQPData:
    """Prepare robust local obstacle rows from the original raw inequalities."""
    disabled = set(data.disabled_rows)
    solver_b = data.b.copy()
    obstacle_rows = {}
    for index, label in enumerate(data.row_labels):
        if index in disabled or not label.startswith("obstacle("):
            continue
        a_x, a_y = data.A_raw[index]
        original_rhs = data.b_raw[index]
        scale = _row_scale(a_x, a_y, original_rhs)
        solver_b[index] = original_rhs / scale - scaled_reserve
        obstacle_rows[index] = UnscaledObstacleRow((a_x, a_y), original_rhs, scale)
    return replace(data, b=solver_b, obstacle_rows=obstacle_rows)


def build_pairwise_constraint_row(
    i: int,
    j: int,
    x_i: Vector2,
    x_j: Vector2,
    z_i_ij: float,
    z_j_ij: float,
    gamma_1: float,
    d_0: float,
    d_c: float,
    y_i_ij: float | None = None,
    y_j_ij: float | None = None,
    step_idx: int | None = None,
    w_i: Vector2 | None = None,
) -> tuple[Vector2, float, str]:
    """Build affine row for pairwise safety constraint g_i^{i,j}(u_i) <= 0."""
    if gamma_1 <= 0.0:
        raise ValueError(f"gamma_1 must be > 0, got {gamma_1}.")
    if d_0 <= 0.0:
        raise ValueError(f"d_0 must be > 0, got {d_0}.")
    if d_c <= 0.0:
        raise ValueError(f"d_c must be > 0, got {d_c}.")

    dx = x_i[0] - x_j[0]
    dy = x_i[1] - x_j[1]
    h = h_ij(x_i=x_i, x_j=x_j, d_c=d_c)
    dist_sq = dx * dx + dy * dy
    a: Vector2 = (-2.0 * h * dx, -2.0 * h * dy)
    b_val = h * (0.5 * gamma_1 * (dist_sq - d_0 * d_0) - z_i_ij + z_j_ij)
    if step_idx == 3 and i == 2 and w_i is not None:
        g_ij = h * (
            -2.0 * (dx * w_i[0] + dy * w_i[1])
            - 0.5 * gamma_1 * (dist_sq - d_0 * d_0)
            + z_i_ij
            - z_j_ij
        )
        print(
            f"[DEBUG STEP3 QP] pair (2,{j}): "
            f"w_2=({w_i[0]:.12f}, {w_i[1]:.12f}), "
            f"z_i={z_i_ij:.12f}, z_j={z_j_ij:.12f}, "
            f"z_diff={z_i_ij - z_j_ij:.12f}, "
            f"y_i={float(y_i_ij or 0.0):.12f}, "
            f"y_j={float(y_j_ij or 0.0):.12f}, "
            f"g_i={g_ij:.12f}, "
            f"a=({a[0]:.12f}, {a[1]:.12f}), b={b_val:.12f}"
        )
    return a, b_val, f"pairwise(i={i},j={j})"


def build_obstacle_constraint_row(
    i: int,
    k: int,
    x_i: Vector2,
    obstacle: CircularObstacle,
    gamma_2: float,
) -> tuple[Vector2, float, str]:
    """Build affine row for obstacle constraint g_obs^{i,k}(u_i) <= 0."""
    a, b_val = obstacle_constraint_coefficients(
        agent_position=x_i,
        obstacle_center=obstacle.center,
        obstacle_radius=obstacle.radius,
        gamma_2=gamma_2,
    )
    return a, b_val, f"obstacle(i={i},k={k})"


def build_connectivity_constraint_row(
    i: int,
    state: FastState,
    all_fast_states: dict[int, FastState],
    all_agent_states: dict[int, AgentState],
    eta: float,
    lambda_2: float,
    alpha_connectivity: float,
    d_c: float,
    epsilon_c: float,
    v2: dict[int, float] | None,
    n_agents: int,
) -> tuple[Vector2, float, str]:
    """Build affine row for connectivity constraint g_i^c(u_i) <= 0."""
    if d_c <= 0.0:
        raise ValueError(f"d_c must be > 0, got {d_c}.")
    if n_agents <= 0:
        raise ValueError(f"n_agents must be > 0, got {n_agents}.")
    if i not in all_agent_states:
        raise KeyError(f"Missing agent state for i={i}.")

    x_i = all_agent_states[i].position
    beta_i = compute_beta_i(
        i=i,
        state=state,
        all_fast_states=all_fast_states,
        all_agent_states=all_agent_states,
        d_c=d_c,
        epsilon_c=epsilon_c,
        v2=v2,
    )

    coupling_sum = 0.0
    for j, fast_j in all_fast_states.items():
        if j == i:
            continue
        if j not in all_agent_states:
            raise KeyError(f"Missing agent state for j={j}.")
        x_j = all_agent_states[j].position
        h = h_ij(x_i=x_i, x_j=x_j, d_c=d_c)
        coupling_sum += h * (state.z_c - fast_j.z_c)

    # beta_i is a row vector: g_i^c(u_i) = -beta_i u_i + const <= 0.
    # Equivalent affine form: (-beta_i) u_i <= -const.
    coupling_sum_effective = alpha_connectivity * coupling_sum
    const_term = -lambda_2 / n_agents + eta / n_agents + coupling_sum_effective
    a: Vector2 = (-beta_i[0], -beta_i[1])
    b_val = -const_term
    print(
        f"[DEBUG connectivity row] agent={i}, label=connectivity(i={i}), "
        f"raw_connectivity_coupling_sum={coupling_sum:.6e}, "
        f"alpha_connectivity={alpha_connectivity:.6e}, "
        f"scaled_connectivity_coupling_sum={coupling_sum_effective:.6e}, "
        f"a_row=({a[0]:.6e}, {a[1]:.6e}), b_val={b_val:.6e}"
    )
    return a, b_val, f"connectivity(i={i})"


def build_clf_constraint_row(
    i: int,
    state: FastState,
    all_fast_states: dict[int, FastState],
    all_agent_states: dict[int, AgentState],
    gamma_3: float,
    d_c: float,
    target_center: Vector2,
    sigma: list[list[float]],
    epsilon: float,
    alpha_clf: float = 1.0,
    step_idx: int | None = None,
    debug_disable_coupling: bool = False,
    clf_coupling: str = "gated",
) -> tuple[Vector2, float, str]:
    """Build affine row for CLF constraint g_i^{clf}(u_i) <= 0.

    The mismatch weights follow ``clf_coupling`` (see controller.fast_dynamics.clf_coupling_gates).
    In the communication mode an agent inside its inner target region keeps its mismatch
    coupling: its row is 0^T u_i <= -alpha_clf * sum_j h_ij (z_i^clf - z_j^clf).
    """
    if gamma_3 <= 0.0:
        raise ValueError(f"gamma_3 must be > 0, got {gamma_3}.")
    if d_c <= 0.0:
        raise ValueError(f"d_c must be > 0, got {d_c}.")
    if (
        len(sigma) != 2
        or any(len(row) != 2 for row in sigma)
    ):
        raise ValueError("sigma must be a 2x2 matrix.")
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}.")
    if i not in all_agent_states:
        raise KeyError(f"Missing agent state for i={i}.")

    clf_coupling_gates(0.0, 0.0, clf_coupling)  # validate the mode
    debug_on = (step_idx is not None) and (step_idx >= 100) and (i in {0, 1, 3})
    x_i = all_agent_states[i].position
    v_i = compute_V_i(x_i=x_i, target_center=target_center, sigma=sigma, epsilon=epsilon)
    h_i = math.exp(-1.0 / v_i) if v_i > 0.0 else 0.0
    if h_i == 0.0 and clf_coupling == "gated":
        a: Vector2 = (0.0, 0.0)
        b_val = 0.0
        if debug_on:
            # print(
            #     f"[DEBUG clf decomposition] step={step_idx}, agent={i}, "
            #     f"a=({a[0]:.6f}, {a[1]:.6f}), b_local={0.0:.6f}, "
            #     f"coupling={0.0:.6f}, b_val={b_val:.6f}"
            # )
            # print(
            #     f"[DEBUG clf terms] step={step_idx}, agent={i}, "
            #     f"V={v_i:.6f}, W={0.0:.6f}, gammaW={0.0:.6f}, "
            #     f"coupling={0.0:.6f}, b_val={b_val:.6f}"
            # )
            print(
                f"[DEBUG clf decomposition] step={step_idx}, agent={i}, "
                f"gamma3W={0.0:.6e}, alpha_clf={alpha_clf:.6e}, "
                f"raw_clf_coupling_sum={0.0:.6e}, scaled_clf_coupling_sum={0.0:.6e}, "
                f"final_A=({a[0]:.6e}, {a[1]:.6e}), final_b={b_val:.6e}"
            )
            print(
                f"[DEBUG clf terms] step={step_idx}, agent={i}, "
                f"V={v_i:.6e}, W={0.0:.6e}, gammaW={0.0:.6e}, "
                f"coupling={0.0:.6e}, b_val={b_val:.6e}"
            )
        return a, b_val, f"clf(i={i},inactive)"

    z_i_clf = state.z_clf
    if debug_on:
        print(f"[DEBUG clf coupling] step={step_idx}, agent={i}, z_i_clf={z_i_clf:.6f}")

    coupling_sum = 0.0
    for j, fast_j in all_fast_states.items():
        if j == i:
            continue
        if j not in all_agent_states:
            raise KeyError(f"Missing agent state for j={j}.")
        x_j = all_agent_states[j].position
        h = h_ij(x_i=x_i, x_j=x_j, d_c=d_c)
        v_j = compute_V_i(x_i=x_j, target_center=target_center, sigma=sigma, epsilon=epsilon)
        h_j = math.exp(-1.0 / v_j) if v_j > 0.0 else 0.0
        g_i, g_j = clf_coupling_gates(h_i, h_j, clf_coupling)
        contribution = h * g_i * g_j * (z_i_clf - fast_j.z_clf)
        coupling_sum += contribution
        if debug_on:
            dxj0 = x_j[0] - target_center[0]
            dxj1 = x_j[1] - target_center[1]
            sigma_dxj0 = sigma[0][0] * dxj0 + sigma[0][1] * dxj1
            sigma_dxj1 = sigma[1][0] * dxj0 + sigma[1][1] * dxj1
            phi_j = dxj0 * sigma_dxj0 + dxj1 * sigma_dxj1 - 1.0
            inside = phi_j <= 0.0
            print(
                f"[DEBUG clf coupling term] step={step_idx}, agent={i}, neighbor={j}, "
                f"z_j_clf={fast_j.z_clf:.6f}, h_ij={h:.6f}, contribution={contribution:.6f}, "
                f"neighbor_inside_target={inside}"
            )
    if debug_on:
        print(f"[DEBUG clf coupling total] step={step_idx}, agent={i}, total={coupling_sum:.6f}")
    if h_i == 0.0:
        # Communication mode, agent inside its inner target region: W_i = 0 and grad W_i = 0,
        # so the row keeps only its mismatch coupling (it is not dropped even if it is violated).
        return (0.0, 0.0), -(alpha_clf * coupling_sum), f"clf(i={i},inactive)"

    exp_factor = math.exp(-1.0 / v_i)
    alpha = 2.0 * exp_factor * (1.0 + 1.0 / v_i)
    w_i = exp_factor * v_i

    # (x_i-c)^T Sigma u_i = ((x_i-c)^T Sigma) u_i
    dx0 = x_i[0] - target_center[0]
    dx1 = x_i[1] - target_center[1]
    a_u0 = dx0 * sigma[0][0] + dx1 * sigma[1][0]
    a_u1 = dx0 * sigma[0][1] + dx1 * sigma[1][1]
    a = (alpha * a_u0, alpha * a_u1)

    b_local = gamma_3 * w_i
    coupling_sum_effective = alpha_clf * coupling_sum
    const_term = b_local + coupling_sum_effective
    b_val = -const_term
    if debug_on:
        # print(
        #     f"[DEBUG clf decomposition] step={step_idx}, agent={i}, "
        #     f"a=({a[0]:.6f}, {a[1]:.6f}), b_local={b_local:.6f}, "
        #     f"coupling={coupling_sum:.6f}, b_val={b_val:.6f}"
        # )
        # print(
        #     f"[DEBUG clf terms] step={step_idx}, agent={i}, "
        #     f"V={v_i:.6f}, W={w_i:.6f}, gammaW={b_local:.6f}, "
        #     f"coupling={coupling_sum:.6f}, b_val={b_val:.6f}"
        # )
        print(
            f"[DEBUG clf decomposition] step={step_idx}, agent={i}, "
            f"gamma3W={b_local:.6e}, "
            f"raw_clf_coupling_sum={coupling_sum:.6e}, "
            f"alpha_clf={alpha_clf:.6e}, "
            f"scaled_clf_coupling_sum={coupling_sum_effective:.6e}, "
            f"final_A=({a[0]:.6e}, {a[1]:.6e}), "
            f"final_b={b_val:.6e}"
        )
        print(
            f"[DEBUG clf terms] step={step_idx}, agent={i}, "
            f"V={v_i:.6e}, W={w_i:.6e}, gammaW={b_local:.6e}, "
            f"coupling={coupling_sum:.6e}, coupling_effective={coupling_sum_effective:.6e}, b_val={b_val:.6e}"
        )
    return a, b_val, f"clf(i={i},active)"


def build_actuator_box_rows(u_max: float) -> list[tuple[Vector2, float, str]]:
    """Build rows for box constraint |u_x| <= u_max, |u_y| <= u_max."""
    if u_max < 0.0:
        raise ValueError(f"u_max must be >= 0, got {u_max}.")
    return [
        ((1.0, 0.0), u_max, "actuator(ux<=umax)"),
        ((-1.0, 0.0), u_max, "actuator(-ux<=umax)"),
        ((0.0, 1.0), u_max, "actuator(uy<=umax)"),
        ((0.0, -1.0), u_max, "actuator(-uy<=umax)"),
    ]


def build_local_qp_data(
    i: int,
    state: FastState,
    all_fast_states: dict[int, FastState],
    all_agent_states: dict[int, AgentState],
    obstacles: list[CircularObstacle],
    u_max: float,
    gamma_1: float,
    d_0: float,
    gamma_2: float,
    eta: float,
    d_c: float,
    epsilon_c: float,
    gamma_3: float,
    target_center: Vector2,
    sigma: list[list[float]],
    epsilon: float,
    step_idx: int | None = None,
    enable_connectivity_constraint: bool = True,
    alpha_clf: float = 1.0,
    alpha_connectivity: float = 1.0,
    debug_disable_clf_coupling: bool = False,
    lambda_2: float | None = None,
    v2: dict[int, float] | None = None,
    n_agents: int | None = None,
    clf_coupling: str = "gated",
    robust_connectivity: RobustConnectivityConfig | None = None,
    connectivity_estimate: ConnectivityEstimate | None = None,
    connectivity_allocation: ConnectivityAllocation | None = None,
) -> LocalQPData:
    """Build local QP data for one agent i using current fast mismatch states."""
    # ###### check 
    # print("[DEBUG build_local_qp_data] enable_connectivity_constraint =", 
    #   enable_connectivity_constraint)
    # ######
    if i not in all_agent_states:
        raise KeyError(f"Missing agent state for i={i}.")
    if i not in all_fast_states:
        raise KeyError(f"Missing fast state for i={i}.")
    if n_agents is None:
        n_agents = len(all_fast_states)
    if n_agents <= 0:
        raise ValueError(f"n_agents must be > 0, got {n_agents}.")
    robust_mode = robust_connectivity is not None and robust_connectivity.enabled
    box = u_max
    if robust_mode:
        robust_connectivity.validate_coupling(alpha_connectivity, alpha_clf, debug_disable_clf_coupling)
        box = robust_connectivity.optimization_box(u_max)
    debug_step = None if robust_mode and not robust_connectivity.debug_output else step_idx
    if not robust_mode and enable_connectivity_constraint and lambda_2 is None:
        raise ValueError("Runtime lambda_2 is required when connectivity constraint is enabled.")
    if not robust_mode and enable_connectivity_constraint and v2 is None:
        raise ValueError("Runtime v2 is required when connectivity constraint is enabled.")

    x_i = all_agent_states[i].position
    P = [[1.0, 0.0], [0.0, 1.0]]
    q = [0.0, 0.0]
    A: list[list[float]] = []
    b: list[float] = []
    row_labels: list[str] = []
    A_raw: list[list[float]] = []
    b_raw: list[float] = []
    robust_rows: dict[int, UnscaledConnectivityRow] = {}
    disabled_rows = []
    connectivity = None

    for j, z_edge in state.z_pair.items():
        if robust_mode and j not in all_agent_states:
            # Outside the physical neighborhood the existing h_ij-gated row is identically zero.
            disabled_rows.append(len(A))
            _append_row(A, b, row_labels, (0.0, 0.0), 0.0, f"pairwise(i={i},j={j})", A_raw, b_raw)
            continue
        if j not in all_agent_states:
            raise KeyError(f"Missing agent state for j={j}.")
        if j not in all_fast_states:
            raise KeyError(f"Missing fast state for j={j}.")
        if i not in all_fast_states[j].z_pair:
            raise KeyError(f"Missing mirrored z-pair entry for edge (j={j}, i={i}).")
        x_j = all_agent_states[j].position
        if robust_mode and h_ij(x_i, x_j, d_c) == 0:
            disabled_rows.append(len(A))
        z_j_ij_live = all_fast_states[j].z_pair[i].self_component
        # if step_idx == 4:
        #     print("check")
        a_row, b_val, label = build_pairwise_constraint_row(
            i=i,
            j=j,
            x_i=x_i,
            x_j=x_j,
            z_i_ij=z_edge.self_component,
            z_j_ij=z_j_ij_live,
            gamma_1=gamma_1,
            d_0=d_0,
            d_c=d_c,
            y_i_ij=state.y_pair[j].self_component,
            y_j_ij=all_fast_states[j].y_pair[i].self_component,
            step_idx=debug_step,
            w_i=state.w,
        )
        _append_row(A, b, row_labels, a_row, b_val, label, A_raw, b_raw)

    for k, obstacle in enumerate(obstacles):
        a_row, b_val, label = build_obstacle_constraint_row(
            i=i,
            k=k,
            x_i=x_i,
            obstacle=obstacle,
            gamma_2=gamma_2,
        )
        _append_row(A, b, row_labels, a_row, b_val, label, A_raw, b_raw)

    if enable_connectivity_constraint and robust_mode:
        rows = build_robust_connectivity_rows(
            connectivity_estimate, agent_id=i, settings=robust_connectivity,
            n_agents=n_agents, eta=eta, alpha_connectivity=alpha_connectivity,
        )
        if not isinstance(connectivity_allocation, ConnectivityAllocation):
            raise ValueError("Robust QP requires a committed connectivity allocation.")
        connectivity_allocation.validate_for(i, step_idx)
        if connectivity_allocation.epoch[1] != 0:
            raise ValueError("Robust QP requires the pre-substep allocation (substep 0).")
        mismatch = connectivity_allocation.mismatch(state.z_c)
        intended_rhs, reserved_rhs = rows.right_hand_sides(mismatch)
        limits = (u_max, u_max)
        connectivity = LocalConnectivityDiagnostics(
            rows.estimate, connectivity_allocation.epoch, mismatch,
            connectivity_block_feasibility(rows.estimate.gradient, rows.error_radii, limits, -intended_rhs),
            connectivity_block_feasibility(rows.estimate.gradient, rows.error_radii, (box, box), -reserved_rhs),
        )
        for index, normal in enumerate(rows.normals):
            row_index = len(A)
            scale = _append_row(A, b, row_labels, normal, reserved_rhs, rows.label(index), A_raw, b_raw)
            robust_rows[row_index] = UnscaledConnectivityRow(normal, intended_rhs, reserved_rhs, scale)
    elif enable_connectivity_constraint:
        a_row, b_val, label = build_connectivity_constraint_row(
            i=i,
            state=state,
            all_fast_states=all_fast_states,
            all_agent_states=all_agent_states,
            eta=eta,
            lambda_2=lambda_2,
            alpha_connectivity=alpha_connectivity,
            d_c=d_c,
            epsilon_c=epsilon_c,
            v2=v2,
            n_agents=n_agents,
        )
        _append_row(A, b, row_labels, a_row, b_val, label, A_raw, b_raw)

    a_row, b_val, label = build_clf_constraint_row(
        i=i,
        state=state,
        all_fast_states=all_fast_states,
        all_agent_states=all_agent_states,
        gamma_3=gamma_3,
        d_c=d_c,
        target_center=target_center,
        sigma=sigma,
        epsilon=epsilon,
        alpha_clf=alpha_clf,
        step_idx=debug_step,
        debug_disable_coupling=debug_disable_clf_coupling,
        clf_coupling=clf_coupling,
    )
    if robust_mode and clf_coupling == "gated" and label.endswith(",inactive)"):
        disabled_rows.append(len(A))
    _append_row(A, b, row_labels, a_row, b_val, label, A_raw, b_raw)

    for a_row, b_val, label in build_actuator_box_rows(u_max=box):
        _append_row(A, b, row_labels, a_row, b_val, label, A_raw, b_raw)

    data = LocalQPData(
        P=P, q=q, A=A, b=b, row_labels=row_labels, A_raw=A_raw, b_raw=b_raw,
        robust_u_max=u_max if robust_mode else None, robust_rows=robust_rows, connectivity=connectivity,
        disabled_rows=tuple(disabled_rows), optimization_u_max=box if robust_mode else None,
    )
    if robust_mode:
        return _reserve_obstacle_rows(data, robust_connectivity.obstacle_scaled_reserve)
    return data
