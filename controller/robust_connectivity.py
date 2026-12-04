"""Shared rows and neighbor-only dynamics for the robust connectivity block."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite

from config import RobustConnectivityConfig
from models.agent import Vector2
from models.fast_state import ConnectivityMultipliers, FastState

SIGN_ROWS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
# Both existing connectivity QPs use (lambda_2 - eta)/N. Collision rates are separate.
CONNECTIVITY_CBF_RATE = 1.0
AllocationEpoch = tuple[int, int]  # Controller tick, fast substep.


@dataclass(frozen=True)
class ConnectivityEstimate:
    agent_id: int
    lambda_2: float
    gradient: Vector2
    # Populated by the causal router. Standalone QP fixtures may supply the values alone.
    sample_time: float | None = None
    available_time: float | None = None
    estimator_epoch: int | None = None
    issues: tuple[str, ...] = ()
    margins: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if len(self.gradient) != 2 or not all(isfinite(x) for x in (*self.gradient, self.lambda_2)):
            raise ValueError("Expected a finite connectivity eigenvalue and two finite gradient components.")
        object.__setattr__(self, "gradient", tuple(self.gradient))


def aggregate_connectivity_multiplier(multipliers: ConnectivityMultipliers) -> float:
    if len(multipliers) != 4 or any(not isfinite(y) or y < 0 for y in multipliers):
        raise ValueError("Expected four finite nonnegative connectivity multipliers.")
    return fsum(multipliers)


@dataclass(frozen=True)
class ConnectivityMessage:
    agent_id: int
    epoch: AllocationEpoch
    z_c: float
    aggregate_y_c: float

    @classmethod
    def from_state(cls, agent_id: int, epoch: AllocationEpoch, state: FastState) -> ConnectivityMessage:
        return cls(agent_id, epoch, state.z_c, aggregate_connectivity_multiplier(state.y_c_signs))

    def __post_init__(self) -> None:
        if not isfinite(self.z_c) or not isfinite(self.aggregate_y_c) or self.aggregate_y_c < 0:
            raise ValueError("Connectivity messages require a finite mismatch and nonnegative finite aggregate.")


@dataclass(frozen=True)
class ConnectivityAllocation:
    """One receiver's edge weights and the complete batch of messages for its epoch."""

    agent_id: int
    epoch: AllocationEpoch
    weights: tuple[tuple[int, float], ...]
    messages: tuple[ConnectivityMessage, ...]

    def __post_init__(self) -> None:
        weights = dict(self.weights)
        messages = {message.agent_id: message for message in self.messages}
        if len(weights) != len(self.weights) or len(messages) != len(self.messages):
            raise ValueError("Duplicate connectivity neighbor.")
        if weights.keys() != messages.keys() or self.agent_id in weights:
            raise ValueError("Connectivity messages must match the receiver's physical neighbors.")
        if any(not isfinite(weight) or weight < 0 for weight in weights.values()):
            raise ValueError("Connectivity weights must be finite and nonnegative.")
        if any(message.epoch != self.epoch for message in messages.values()):
            raise ValueError("Connectivity message has a mismatched allocation epoch.")
        object.__setattr__(self, "weights", tuple(sorted(weights.items())))
        object.__setattr__(self, "messages", tuple(messages[j] for j in sorted(messages)))

    def validate_for(self, agent_id: int, step_idx: int | None) -> None:
        if self.agent_id != agent_id or (step_idx is not None and self.epoch[0] != step_idx):
            raise ValueError("Connectivity allocation has a mismatched receiver or controller tick.")

    def mismatch(self, z_c: float) -> float:
        return fsum(weight * (z_c - message.z_c)
                    for (_, weight), message in zip(self.weights, self.messages, strict=True))

    def dual_mismatch(self, aggregate: float) -> float:
        return fsum(weight * (aggregate - message.aggregate_y_c)
                    for (_, weight), message in zip(self.weights, self.messages, strict=True))


@dataclass(frozen=True)
class RobustConnectivityRows:
    estimate: ConnectivityEstimate
    normals: tuple[Vector2, ...]
    error_radii: Vector2
    alpha_connectivity: float
    b0: float
    numerical_reserve: float

    def right_hand_sides(self, mismatch: float) -> tuple[float, float]:
        intended = self.b0 - self.alpha_connectivity * mismatch
        reserved = intended - self.numerical_reserve
        if not isfinite(intended) or not isfinite(reserved):
            raise ValueError("Robust connectivity RHS is nonfinite.")
        return intended, reserved

    def reserved_residuals(self, vector: Vector2, mismatch: float) -> tuple[float, ...]:
        _, rhs = self.right_hand_sides(mismatch)
        return tuple(fsum((a_x * vector[0], a_y * vector[1], -rhs)) for a_x, a_y in self.normals)

    def label(self, index: int) -> str:
        sx, sy = SIGN_ROWS[index]
        return f"robust_connectivity(i={self.estimate.agent_id},sign={sx:+d},{sy:+d})"


def build_robust_connectivity_rows(
    estimate: ConnectivityEstimate,
    *,
    agent_id: int,
    settings: RobustConnectivityConfig,
    n_agents: int,
    eta: float,
    alpha_connectivity: float,
) -> RobustConnectivityRows:
    if not isinstance(estimate, ConnectivityEstimate) or estimate.agent_id != agent_id:
        raise ValueError(f"Robust connectivity requires a local estimate for agent {agent_id}.")
    if estimate.issues or (
        estimate.margins is not None
        and estimate.margins != (settings.lambda_error_margin, settings.gradient_error_margin)
    ):
        raise ValueError(f"Robust estimate validity or margins disagree for agent {agent_id}.")
    if n_agents < 2 or not isfinite(eta) or eta <= 0:
        raise ValueError("Robust connectivity requires at least two agents and finite eta > 0.")
    radius = settings.gradient_error_margin
    beta_x, beta_y = estimate.gradient
    normals = tuple((-beta_x + radius * sx, -beta_y + radius * sy) for sx, sy in SIGN_ROWS)
    b0 = CONNECTIVITY_CBF_RATE * (estimate.lambda_2 - eta - settings.lambda_error_margin) / n_agents
    if not isfinite(b0) or any(not isfinite(x) or not isfinite(y) for x, y in normals):
        raise ValueError("Robust connectivity row is nonfinite.")
    return RobustConnectivityRows(
        estimate, normals, (radius, radius), alpha_connectivity, b0, settings.numerical_reserve
    )


@dataclass(frozen=True)
class ConnectivityBlockFeasibility:
    authority: float
    required_progress: float
    isolated_feasible: bool
    has_positive_authority: bool


def connectivity_block_feasibility(
    gradient: Vector2, error_radii: Vector2, actuator_limits: Vector2, required_progress: float
) -> ConnectivityBlockFeasibility:
    """Exact box support test for the connectivity block alone."""
    if not isfinite(required_progress) or not all(isfinite(g) for g in gradient):
        raise ValueError("Connectivity feasibility requires finite row coefficients.")
    if any(not isfinite(x) or x < 0 for x in (*error_radii, *actuator_limits)):
        raise ValueError("Connectivity error radii and actuator limits must be finite and nonnegative.")
    authority = fsum(
        limit * max(abs(beta) - radius, 0.0)
        for beta, radius, limit in zip(gradient, error_radii, actuator_limits, strict=True)
    )
    return ConnectivityBlockFeasibility(
        authority, required_progress, required_progress <= authority, authority > 0.0
    )


@dataclass(frozen=True)
class RobustConnectivityStep:
    primal_term: Vector2
    z_c: float
    multipliers: ConnectivityMultipliers


def step_robust_connectivity(
    rows: RobustConnectivityRows, allocation: ConnectivityAllocation, state: FastState,
    *, dt: float, tau: float, xi: float,
) -> RobustConnectivityStep:
    """Compute one candidate from the old state and its neighbor messages."""
    if not all(isfinite(value) for value in (dt, tau, xi)) or dt <= 0 or tau <= 0 or xi < 0:
        raise ValueError("Robust fast dynamics require finite dt > 0, tau > 0 and xi >= 0.")
    if not all(isfinite(value) for value in (*state.w, state.z_c)):
        raise ValueError("Robust connectivity primal and mismatch states must be finite.")
    allocation.validate_for(rows.estimate.agent_id, None)
    step = dt / tau
    y = state.y_c_signs
    aggregate = aggregate_connectivity_multiplier(y)
    moment_x = fsum(sx * mu for (sx, _), mu in zip(SIGN_ROWS, y, strict=True))
    moment_y = fsum(sy * mu for (_, sy), mu in zip(SIGN_ROWS, y, strict=True))
    beta_x, beta_y = rows.estimate.gradient
    radius_x, radius_y = rows.error_radii
    primal_term = (beta_x * aggregate - radius_x * moment_x, beta_y * aggregate - radius_y * moment_y)
    z_next = state.z_c + step * (-xi * state.z_c - rows.alpha_connectivity * allocation.dual_mismatch(aggregate))
    residuals = rows.reserved_residuals(state.w, allocation.mismatch(state.z_c))
    unconstrained = tuple(mu + step * residual for mu, residual in zip(y, residuals, strict=True))
    if not all(isfinite(value) for value in (*primal_term, z_next, *unconstrained)):
        raise ValueError("Nonfinite robust connectivity fast candidate.")
    y_mm, y_mp, y_pm, y_pp = (max(0.0, value) for value in unconstrained)
    return RobustConnectivityStep(primal_term, z_next, (y_mm, y_mp, y_pm, y_pp))
