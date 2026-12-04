"""Independent acceptance of solver candidates in robust controller mode."""

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from typing import Mapping, Sequence

ELIGIBLE_STATUSES = frozenset({"optimal", "optimal_inaccurate"})


@dataclass(frozen=True)
class UnscaledConnectivityRow:
    coefficients: tuple[float, ...]
    intended_rhs: float
    reserved_rhs: float
    scale: float


@dataclass(frozen=True)
class UnscaledObstacleRow:
    coefficients: tuple[float, ...]
    original_rhs: float
    scale: float


@dataclass(frozen=True)
class ResidualCheck:
    label: str
    scaled_residual: float
    scaled_tolerance: float | None
    intended_residual: float | None = None
    reserved_residual: float | None = None
    scale: float | None = None


@dataclass(frozen=True)
class ObstacleResidualCheck:
    label: str
    original_residual: float
    solver_scaled_rhs: float
    scale: float


@dataclass(frozen=True)
class RobustQPAcceptance:
    failures: tuple[str, ...]
    residuals: tuple[ResidualCheck, ...] = ()
    obstacle_residuals: tuple[ObstacleResidualCheck, ...] = ()


def _exact_dot(normal: Sequence[float], candidate: Sequence[float]) -> Fraction:
    # Compare the represented raw row exactly, including cancellation at zero.
    return sum((Fraction(float(a)) * Fraction(float(x))
                for a, x in zip(normal, candidate, strict=True) if a), Fraction(0))


def verify_robust_qp_candidate(
    candidate: Sequence[float],
    *,
    decision_dim: int,
    control_dim: int,
    u_max: float,
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    labels: Sequence[str],
    connectivity_rows: Mapping[int, UnscaledConnectivityRow],
    eps_abs: float,
    eps_rel: float,
    obstacle_rows: Mapping[int, UnscaledObstacleRow] | None = None,
) -> RobustQPAcceptance:
    if len(candidate) != decision_dim or not all(isfinite(x) for x in candidate):
        return RobustQPAcceptance(("Invalid or nonfinite decision vector.",))

    failures = [
        f"Actuator box violated at control coordinate {i}."
        for i, value in enumerate(candidate[:control_dim])
        if abs(value) > u_max
    ]
    checks = []
    obstacle_checks = []
    for index, (normal, rhs, label) in enumerate(zip(A, b, labels, strict=True)):
        if not isfinite(rhs) or not all(isfinite(x) for x in normal):
            failures.append(f"Nonfinite row: {label}")
            continue
        lhs = fsum(a * x for a, x in zip(normal, candidate, strict=True))
        scaled_residual = lhs - rhs
        if not isfinite(scaled_residual):
            failures.append(f"Nonfinite residual: {label}")
            continue
        obstacle = obstacle_rows.get(index) if obstacle_rows is not None else None
        if obstacle is not None:
            original = _exact_dot(obstacle.coefficients, candidate) - Fraction(float(obstacle.original_rhs))
            checks.append(ResidualCheck(label, scaled_residual, None))
            obstacle_checks.append(ObstacleResidualCheck(label, float(original), rhs, obstacle.scale))
            if original > 0:
                failures.append(f"Positive unscaled obstacle residual: {label}")
            continue
        row = connectivity_rows.get(index)
        if row is None:
            tolerance = eps_abs + eps_rel * max(abs(lhs), abs(rhs))
            checks.append(ResidualCheck(label, scaled_residual, tolerance))
            if scaled_residual > tolerance:
                failures.append(f"Hard row residual exceeds scaled tolerance: {label}")
            continue
        raw_lhs = _exact_dot(row.coefficients, candidate)
        intended = raw_lhs - Fraction(float(row.intended_rhs))
        reserved = raw_lhs - Fraction(float(row.reserved_rhs))
        checks.append(ResidualCheck(
            label, scaled_residual, None, float(intended), float(reserved), row.scale
        ))
        if intended > 0:
            failures.append(f"Positive unscaled robust connectivity residual: {label}")
    return RobustQPAcceptance(tuple(failures), tuple(checks), tuple(obstacle_checks))
