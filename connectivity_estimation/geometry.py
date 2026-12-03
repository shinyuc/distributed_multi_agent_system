"""Pairwise geometry shared by the standalone connectivity estimators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import hypot, isfinite

from controller.fast_dynamics import (
    alpha_ij_connectivity,
    connectivity_sigma,
    partial_alpha_ij_wrt_x_i,
)
from models.agent import Vector2

AgentId = int
PositionMap = Mapping[AgentId, Vector2]

_ORIGIN: Vector2 = (0.0, 0.0)


@dataclass(frozen=True)
class GraphParameters:
    d_c: float
    epsilon_c: float
    sigma_c: float = field(init=False)

    def __post_init__(self) -> None:
        if not (isfinite(self.d_c) and isfinite(self.epsilon_c) and 0.0 < self.epsilon_c < self.d_c):
            raise ValueError("Graph distances must be finite and satisfy 0 < epsilon_c < d_c.")
        try:
            sigma_c = connectivity_sigma(float(self.d_c), float(self.epsilon_c))
        except OverflowError as exc:
            raise ValueError("The connectivity weight scale must be finite and positive.") from exc
        if not isfinite(sigma_c) or sigma_c <= 0.0:
            raise ValueError("The connectivity weight scale must be finite and positive.")
        object.__setattr__(self, "sigma_c", sigma_c)


def is_communication_neighbor(displacement: Vector2, graph: GraphParameters) -> bool:
    """Test the strict physical communication cutoff for a distinct pair."""
    return hypot(*displacement) < graph.d_c


def connectivity_weight(displacement: Vector2, graph: GraphParameters) -> float:
    """Evaluate the shared edge weight for displacement x_j - x_i."""
    return alpha_ij_connectivity(_ORIGIN, displacement, graph.d_c, graph.epsilon_c, graph.sigma_c)


def connectivity_weight_derivative(displacement: Vector2, graph: GraphParameters) -> Vector2:
    """Differentiate the shared edge weight with respect to x_i."""
    return partial_alpha_ij_wrt_x_i(_ORIGIN, displacement, graph.d_c, graph.epsilon_c, graph.sigma_c)
