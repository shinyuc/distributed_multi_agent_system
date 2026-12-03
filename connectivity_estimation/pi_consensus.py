"""Scalar accelerated PI dynamic average consensus (Kia et al., Eq. 31)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite

from connectivity_estimation.errors import EstimatorStepError


@dataclass(frozen=True)
class PIParameters:
    k_p: float = 0.05
    k_i: float = 0.008
    rho: float = 0.9

    def __post_init__(self) -> None:
        if not (isfinite(self.k_p) and self.k_p > 0.0 and isfinite(self.k_i) and self.k_i > 0.0):
            raise ValueError("PI proportional and integral gains must be finite and positive.")
        if not (isfinite(self.rho) and 0.0 < self.rho < 1.0):
            raise ValueError("PI rho must satisfy 0 < rho < 1.")


@dataclass(frozen=True)
class PIState:
    p: float
    p_prev: float
    q: float
    q_prev: float


@dataclass(frozen=True)
class PIMessage:
    output: float
    p: float


@dataclass(frozen=True)
class WeightedPIMessage:
    weight: float
    message: PIMessage


def zero_pi_state() -> PIState:
    """Initialize both history slots for the proportional and integral states."""
    return PIState(p=0.0, p_prev=0.0, q=0.0, q_prev=0.0)


def _finite(value: float, quantity: str) -> float:
    if not isfinite(value):
        raise EstimatorStepError("nonfinite", quantity, f"PI {quantity} must be finite.", value=value)
    return float(value)


def _coupling_sum(terms: list[float], quantity: str) -> float:
    try:
        total = fsum(terms)
    except OverflowError as exc:
        raise EstimatorStepError("nonfinite", quantity, f"PI {quantity} overflowed.") from exc
    return _finite(total, quantity)


def pi_output(reference: float, state: PIState) -> float:
    """Compute the current local output r_i - q_i from Eq. (31c)."""
    reference = _finite(reference, "reference")
    q = _finite(state.q, "q")
    return _finite(reference - q, "output")


def pi_candidate(
    state: PIState,
    *,
    reference: float,
    neighbors: Sequence[WeightedPIMessage],
    params: PIParameters,
) -> PIState:
    """Stage Eqs. (31a)–(31b) from current messages and the committed history."""
    output = pi_output(reference, state)
    p = _finite(state.p, "p")
    p_prev = _finite(state.p_prev, "p_prev")
    q = float(state.q)  # Validated by pi_output.
    q_prev = _finite(state.q_prev, "q_prev")

    proportional_terms: list[float] = []
    integral_terms: list[float] = []
    for neighbor in neighbors:
        weight = _finite(neighbor.weight, "neighbor.weight")
        if weight <= 0.0:
            raise ValueError("An included PI neighbor must have a positive weight.")
        neighbor_output = _finite(neighbor.message.output, "neighbor.output")
        neighbor_p = _finite(neighbor.message.p, "neighbor.p")
        output_difference = output - neighbor_output
        integral_terms.append(_finite(weight * output_difference, "integral neighbor term"))
        proportional_terms.append(
            _finite(weight * (output_difference + (p - neighbor_p)), "proportional neighbor term")
        )

    proportional = _coupling_sum(proportional_terms, "proportional coupling sum")
    integral = _coupling_sum(integral_terms, "integral coupling sum")
    rho = float(params.rho)
    rho_squared = rho * rho
    q_next = _finite(2.0 * rho * q - rho_squared * q_prev + float(params.k_p) * proportional, "q_next")
    p_next = _finite((1.0 + rho_squared) * p - rho_squared * p_prev + float(params.k_i) * integral, "p_next")

    return PIState(p=p_next, p_prev=p, q=q_next, q_prev=q)
