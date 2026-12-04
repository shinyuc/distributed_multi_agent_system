"""Physical network QP and numerical acceptance for Centralized-Exact."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import exp, fsum, isfinite
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from config import ControllerConfig
from connectivity_estimation.geometry import GraphParameters, PositionMap, is_communication_neighbor
from connectivity_estimation.reference import ReferenceResult
from controller.constraints import obstacle_constraint_coefficients
from controller.fast_dynamics import compute_V_i, h_ij
from controller.local_qp import _row_scale, build_actuator_box_rows
from controller.robust_connectivity import CONNECTIVITY_CBF_RATE
from controller.robust_qp_acceptance import _exact_dot
from models.agent import Vector2
from models.environment import CircularObstacle


ACTUATOR_RESERVE = 1e-3
OBSTACLE_SCALED_RESERVE = 3e-6
CONNECTIVITY_RESERVE_PER_AGENT = 1e-4
INITIAL_TOLERANCE = 1e-5
RETRY_TOLERANCE = 1e-7
ACCEPTANCE_TOLERANCE = 1e-5
OSQP_ALGEBRA = "builtin"
OSQP_SETTINGS = {"max_iter": 10000, "polishing": False, "verbose": False}

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CentralizedExactQP:
    agent_ids: tuple[int, ...]
    P: FloatArray
    q: FloatArray
    A_raw: FloatArray
    b_raw: FloatArray
    A: FloatArray
    b: FloatArray
    scales: FloatArray
    row_labels: tuple[str, ...]
    row_blocks: tuple[str, ...]
    u_max: float
    underflow_pairs: tuple[tuple[int, int], ...]

    def record(self) -> dict:
        return {
            "agent_ids": self.agent_ids, "P": self.P.tolist(), "q": self.q.tolist(),
            "A_raw": self.A_raw.tolist(), "b_raw": self.b_raw.tolist(),
            "A": self.A.tolist(), "b": self.b.tolist(), "scales": self.scales.tolist(),
            "row_labels": self.row_labels, "row_blocks": self.row_blocks,
            "underflow_pairs": self.underflow_pairs,
        }


def build_centralized_exact_qp(
    positions: PositionMap,
    obstacles: Sequence[CircularObstacle],
    reference: ReferenceResult,
    *,
    config: ControllerConfig,
    graph: GraphParameters,
    eta: float,
    target_center: Vector2,
    sigma: list[list[float]],
    epsilon: float,
) -> CentralizedExactQP:
    """Use the exact spectral result for the same position snapshot as the physical rows."""
    ids = tuple(sorted(positions))
    n = len(ids)
    size = 2 * n
    if (reference.agent_ids != ids or not reference.eigenvalue_valid or not reference.gradient_valid
            or reference.lambda_2 is None or reference.gradient is None or reference.gradient.shape != (n, 2)):
        raise ValueError("A valid connectivity eigenvalue and gradient aligned with the position IDs are required.")
    if not isfinite(config.u_max) or config.u_max < ACTUATOR_RESERVE:
        raise ValueError("The original actuator limit must accommodate the centralized numerical reserve.")

    blocks = {agent_id: slice(2 * i, 2 * i + 2) for i, agent_id in enumerate(ids)}
    raw_normals, raw_rhs, solver_rhs, scales, labels, row_blocks = [], [], [], [], [], []
    underflow_pairs = []

    def add(normal, rhs, label, block, *, raw_reserve=0.0, scaled_reserve=0.0, original_scale=None):
        tightened_rhs = rhs - raw_reserve
        scale = (max(float(np.linalg.norm(normal)), abs(tightened_rhs), 1e-8)
                 if original_scale is None else original_scale)
        raw_normals.append(normal)
        raw_rhs.append(rhs)
        solver_rhs.append(tightened_rhs / scale - scaled_reserve)
        scales.append(scale)
        labels.append(label)
        row_blocks.append(block)

    for i, j in combinations(ids, 2):
        xi, xj = positions[i], positions[j]
        dx, dy = xi[0] - xj[0], xi[1] - xj[1]
        if is_communication_neighbor((dx, dy), graph):
            normal = np.zeros(size)
            normal[blocks[i]] = (-2.0 * dx, -2.0 * dy)
            normal[blocks[j]] = (2.0 * dx, 2.0 * dy)
            rhs = config.cbf_rate * (dx * dx + dy * dy - config.safety_distance ** 2)
            add(normal, rhs, f"pairwise(i={i},j={j})", "pairwise")
            if h_ij(xi, xj, graph.d_c) == 0.0:
                underflow_pairs.append((i, j))

    for i in ids:
        for k, obstacle in enumerate(obstacles):
            coefficients, rhs = obstacle_constraint_coefficients(
                positions[i], obstacle.center, obstacle.radius, config.cbf_rate,
            )
            normal = np.zeros(size)
            normal[blocks[i]] = coefficients
            add(normal, rhs, f"obstacle(i={i},k={k})", "obstacle",
                scaled_reserve=OBSTACLE_SCALED_RESERVE, original_scale=_row_scale(*coefficients, rhs))

    add(-reference.gradient.reshape(size), CONNECTIVITY_CBF_RATE * (reference.lambda_2 - eta),
        "connectivity(global)", "connectivity", raw_reserve=n * CONNECTIVITY_RESERVE_PER_AGENT)

    clf_normal = np.zeros(size)
    certificates = []
    for i in ids:
        position = positions[i]
        value = compute_V_i(position, target_center, sigma, epsilon)
        gate = exp(-1.0 / value) if value > 0.0 else 0.0
        if gate > 0.0:
            dx, dy = position[0] - target_center[0], position[1] - target_center[1]
            factor = 2.0 * gate * (1.0 + 1.0 / value)
            clf_normal[blocks[i]] = (
                factor * (dx * sigma[0][0] + dy * sigma[1][0]),
                factor * (dx * sigma[0][1] + dy * sigma[1][1]),
            )
            certificates.append(gate * value)
    add(clf_normal, -config.clf_rate * fsum(certificates), "clf(global)", "clf")

    for i in ids:
        for coefficients, rhs, face in build_actuator_box_rows(config.u_max):
            normal = np.zeros(size)
            normal[blocks[i]] = coefficients
            add(normal, rhs, f"agent[{i}].{face}", "actuator", raw_reserve=ACTUATOR_RESERVE)

    A_raw, b_raw, b, scale_array = map(np.asarray, (raw_normals, raw_rhs, solver_rhs, scales))
    if not all(np.isfinite(array).all() for array in (A_raw, b_raw, b, scale_array)):
        raise ValueError("The physical QP contains nonfinite coefficients or row scales.")
    return CentralizedExactQP(
        ids, np.eye(size), np.zeros(size), A_raw, b_raw, A_raw / scale_array[:, None], b,
        scale_array, tuple(labels), tuple(row_blocks), config.u_max, tuple(underflow_pairs),
    )


@dataclass(frozen=True)
class RowVerification:
    label: str
    original_residual: float
    scaled_residual: float
    scaled_tolerance: float | None
    original_active: bool
    tightened_active: bool
    accepted: bool


@dataclass(frozen=True)
class CentralizedQPAttempt:
    status: str
    tolerance: float
    candidate: tuple[float, ...] | None = None
    multipliers: tuple[float, ...] | None = None
    iterations: int | None = None
    primal_residual: float | None = None
    dual_residual: float | None = None
    setup_wall_s: float | None = None
    solve_wall_s: float | None = None
    verification_wall_s: float | None = None
    rows: tuple[RowVerification, ...] = ()
    accepted: bool = False
    error: str | None = None


@dataclass(frozen=True)
class CentralizedQPSolve:
    attempts: tuple[CentralizedQPAttempt, ...]
    failure_kind: str | None = None
    feasibility: dict | None = None
    feasibility_wall_s: float | None = None

    @property
    def accepted(self) -> bool:
        return self.attempts[-1].accepted


def verify_centralized_exact_candidate(qp: CentralizedExactQP, candidate: Sequence[float]) -> tuple[RowVerification, ...]:
    """Verify original hard rows and generic scaled rows independently of OSQP."""
    if len(candidate) != qp.q.size or not all(isfinite(value) for value in candidate):
        raise ValueError("OSQP did not return a finite control vector of dimension 2N.")
    checks = []
    for index, (label, block) in enumerate(zip(qp.row_labels, qp.row_blocks, strict=True)):
        scaled_lhs = fsum(a * u for a, u in zip(qp.A[index], candidate, strict=True))
        scaled_rhs = qp.b[index]
        scaled_residual = scaled_lhs - scaled_rhs
        tolerance = None
        if block in {"pairwise", "clf"}:
            original = fsum(a * u for a, u in zip(qp.A_raw[index], candidate, strict=True)) - qp.b_raw[index]
            tolerance = ACCEPTANCE_TOLERANCE * (1.0 + max(abs(scaled_lhs), abs(scaled_rhs)))
            accepted = scaled_residual <= tolerance
        else:
            original = _exact_dot(qp.A_raw[index], candidate) - Fraction(float(qp.b_raw[index]))
            accepted = original <= 0
        original = float(original)
        if not isfinite(original) or not isfinite(scaled_residual):
            raise ValueError(f"Nonfinite residual for {label}.")
        has_control = bool(np.any(qp.A_raw[index]))
        checks.append(RowVerification(
            label, original, float(scaled_residual), None if tolerance is None else float(tolerance),
            bool(has_control and abs(original) / qp.scales[index] <= ACCEPTANCE_TOLERANCE),
            bool(has_control and abs(scaled_residual) <= ACCEPTANCE_TOLERANCE), bool(accepted),
        ))
    return tuple(checks)


def _osqp_attempt(qp: CentralizedExactQP, tolerance: float) -> CentralizedQPAttempt:
    started = perf_counter()
    setup_time = solve_time = None
    try:
        import osqp
        from scipy.sparse import csc_matrix

        solver = osqp.OSQP(algebra=OSQP_ALGEBRA)
        solver.setup(csc_matrix(qp.P), qp.q, csc_matrix(qp.A), np.full(qp.b.shape, -np.inf), qp.b,
                     eps_abs=tolerance, eps_rel=tolerance, **OSQP_SETTINGS)
        setup_time = perf_counter() - started
        started = perf_counter()
        result = solver.solve(raise_error=False)
        solve_time = perf_counter() - started
    except Exception as exc:
        return CentralizedQPAttempt("exception", tolerance, setup_wall_s=setup_time, solve_wall_s=solve_time,
                                    error=f"{type(exc).__name__}: {exc}")

    info = result.info
    status = "optimal" if info.status_val == 1 else info.status.lower()
    details = dict(iterations=int(info.iter), setup_wall_s=setup_time, solve_wall_s=solve_time,
                   primal_residual=float(info.prim_res), dual_residual=float(info.dual_res))
    if status != "optimal":
        return CentralizedQPAttempt(status, tolerance, **details)

    started = perf_counter()
    candidate = tuple(map(float, result.x)) if result.x is not None else ()
    multipliers = tuple(map(float, result.y)) if result.y is not None else None
    try:
        checks = verify_centralized_exact_candidate(qp, candidate)
    except (ArithmeticError, ValueError) as exc:
        return CentralizedQPAttempt(status, tolerance, candidate, multipliers, **details,
                                    verification_wall_s=perf_counter() - started, error=str(exc))
    return CentralizedQPAttempt(status, tolerance, candidate, multipliers, **details,
                                verification_wall_s=perf_counter() - started,
                                rows=checks, accepted=all(row.accepted for row in checks))


def diagnose_centralized_exact_feasibility(qp: CentralizedExactQP) -> dict:
    """Independently check both frozen polytopes, preserving unresolved LP verdicts."""
    from diagnostics.static_feasibility import StaticTolerances, classify_polytope

    # Retain the actual represented box rows in the systems. Supply a looser
    # enclosing box so the checker can certify a bounded Farkas margin.
    bound = np.full(qp.q.size, qp.u_max + max(1.0, qp.u_max) * 1e-8)
    labels = list(qp.row_labels)
    return {
        key: classify_polytope(A, b, -bound, bound, labels, StaticTolerances()).as_dict()
        for key, A, b in (("original", qp.A_raw, qp.b_raw), ("tightened", qp.A, qp.b))
    }


def solve_centralized_exact_qp(qp: CentralizedExactQP) -> CentralizedQPSolve:
    """Retry only a complete residual rejection and never use a diagnostic LP control."""
    initial = _osqp_attempt(qp, INITIAL_TOLERANCE)
    attempts = (initial,)
    if initial.status == "optimal" and not initial.accepted and len(initial.rows) == len(qp.row_labels):
        attempts += (_osqp_attempt(qp, RETRY_TOLERANCE),)
    final = attempts[-1]
    if final.accepted:
        return CentralizedQPSolve(attempts)

    if final.status == "optimal":
        return CentralizedQPSolve(attempts, "numerical_solution_rejection")
    if final.status not in {"primal infeasible", "primal infeasible inaccurate"}:
        return CentralizedQPSolve(attempts, "qp_solver_failure")

    started = perf_counter()
    try:
        evidence = diagnose_centralized_exact_feasibility(qp)
    except (ArithmeticError, ImportError, RuntimeError, ValueError) as exc:
        return CentralizedQPSolve(attempts, "qp_infeasibility_unresolved",
                                  {"error": f"{type(exc).__name__}: {exc}"}, perf_counter() - started)
    kind = "qp_infeasibility_unresolved"
    if evidence["original"]["verdict"] == "I":
        kind = "original_qp_infeasible"
    elif evidence["tightened"]["verdict"] == "F":
        kind = "qp_solver_failure"
    elif evidence["original"]["verdict"] == "F" and evidence["tightened"]["verdict"] == "I":
        kind = "reserve_induced_qp_infeasibility"
    return CentralizedQPSolve(attempts, kind, evidence, perf_counter() - started)
