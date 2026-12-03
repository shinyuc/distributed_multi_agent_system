"""Centralized weighted connectivity reference for offline validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from connectivity_estimation.geometry import (
    AgentId,
    GraphParameters,
    PositionMap,
    Vector2,
    connectivity_weight,
    connectivity_weight_derivative,
)

FloatArray = NDArray[np.float64]
SpectralCase = Literal["simple", "near_repeated", "repeated", "disconnected", "reference_failed"]


@dataclass(frozen=True)
class ReferenceTolerances:
    abs_multiplicity: float = 1e-12
    rel_multiplicity: float = 1e-10
    rel_near: float = 1e-2

    def __post_init__(self) -> None:
        values = (self.abs_multiplicity, self.rel_multiplicity, self.rel_near)
        if any(not isfinite(value) or value < 0.0 for value in values):
            raise ValueError("Spectral tolerance parameters must be finite and nonnegative.")
        if self.abs_multiplicity == self.rel_multiplicity == 0.0:
            raise ValueError("The multiplicity tolerance must be positive.")
        if self.rel_near <= self.rel_multiplicity:
            raise ValueError("The relative near tolerance must exceed the relative multiplicity tolerance.")


@dataclass(frozen=True)
class ReferenceResult:
    agent_ids: tuple[AgentId, ...]
    spectral_case: SpectralCase
    weighted_connected: bool | None
    eigenvalue_valid: bool
    direction_valid: bool
    gradient_valid: bool
    lambda_2: float | None
    fiedler: FloatArray | None
    gradient: FloatArray | None
    fiedler_basis: FloatArray | None
    spectral_gap: float | None
    lambda_max: float | None
    multiplicity_tol: float | None
    near_tol: float | None
    weighted_edges: tuple[tuple[AgentId, AgentId], ...]
    failure_detail: str | None = None


def _ordered_positions(positions: PositionMap) -> tuple[tuple[AgentId, ...], tuple[Vector2, ...]]:
    if not isinstance(positions, Mapping) or len(positions) < 2:
        raise ValueError("Provide a mapping of at least two agent IDs to positions.")
    if any(isinstance(agent_id, bool) or not isinstance(agent_id, Integral) for agent_id in positions):
        raise ValueError("Agent IDs must be integers.")

    agent_ids = tuple(sorted(int(agent_id) for agent_id in positions))
    ordered: list[Vector2] = []
    for agent_id in agent_ids:
        try:
            x, y = positions[agent_id]
            if not isinstance(x, Real) or not isinstance(y, Real):
                raise ValueError("Coordinates must be real numbers.")
            point = (float(x), float(y))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Agent {agent_id} must have two finite real coordinates.") from exc
        if not all(isfinite(coordinate) for coordinate in point):
            raise ValueError(f"Agent {agent_id} must have two finite real coordinates.")
        ordered.append(point)
    return agent_ids, tuple(ordered)


def _displacement(origin: Vector2, endpoint: Vector2) -> Vector2:
    dx = endpoint[0] - origin[0]
    dy = endpoint[1] - origin[1]
    if not (isfinite(dx) and isfinite(dy)):
        raise FloatingPointError("A relative displacement is nonfinite.")
    return dx, dy


def _weighted_matrices(positions: tuple[Vector2, ...], graph: GraphParameters) -> tuple[FloatArray, FloatArray]:
    n_agents = len(positions)
    adjacency = np.zeros((n_agents, n_agents), dtype=np.float64)
    for i, x_i in enumerate(positions):
        for j in range(i + 1, n_agents):
            weight = connectivity_weight(_displacement(x_i, positions[j]), graph)
            if not isfinite(weight):
                raise FloatingPointError("A connectivity weight is nonfinite.")
            adjacency[i, j] = adjacency[j, i] = weight
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    return adjacency, laplacian


def weighted_connectivity_matrices(
    positions: PositionMap, *, graph: GraphParameters,
) -> tuple[tuple[AgentId, ...], FloatArray, FloatArray]:
    """Return sorted agent IDs, weighted adjacency, and weighted Laplacian."""
    agent_ids, ordered = _ordered_positions(positions)
    adjacency, laplacian = _weighted_matrices(ordered, graph)
    adjacency.setflags(write=False)
    laplacian.setflags(write=False)
    return agent_ids, adjacency, laplacian


def _is_connected(adjacency: FloatArray) -> bool:
    visited = {0}
    pending = [0]
    while pending:
        for neighbor in np.flatnonzero(adjacency[pending.pop()] > 0.0):
            index = int(neighbor)
            if index not in visited:
                visited.add(index)
                pending.append(index)
    return len(visited) == len(adjacency)


def _connectivity_gradient(
    positions: tuple[Vector2, ...], fiedler: FloatArray, graph: GraphParameters,
) -> FloatArray:
    gradient = np.zeros((len(positions), 2), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for i, x_i in enumerate(positions):
            for j in range(i + 1, len(positions)):
                # The derivative helper applies geometric support, including edges
                # whose computed weight rounded to zero inside the cutoff.
                derivative = connectivity_weight_derivative(_displacement(x_i, positions[j]), graph)
                contribution = np.asarray(derivative) * (fiedler[i] - fiedler[j]) ** 2
                gradient[i] += contribution
                gradient[j] -= contribution
    if not np.isfinite(gradient).all():
        raise FloatingPointError("The connectivity gradient is nonfinite.")
    return gradient


def _failed_reference(
    agent_ids: tuple[AgentId, ...],
    detail: str,
    *,
    weighted_connected: bool | None = None,
    weighted_edges: tuple[tuple[AgentId, AgentId], ...] = (),
) -> ReferenceResult:
    return ReferenceResult(
        agent_ids=agent_ids,
        spectral_case="reference_failed",
        weighted_connected=weighted_connected,
        eigenvalue_valid=False,
        direction_valid=False,
        gradient_valid=False,
        lambda_2=None,
        fiedler=None,
        gradient=None,
        fiedler_basis=None,
        spectral_gap=None,
        lambda_max=None,
        multiplicity_tol=None,
        near_tol=None,
        weighted_edges=weighted_edges,
        failure_detail=detail,
    )


def connectivity_reference(
    positions: PositionMap,
    *,
    graph: GraphParameters,
    tolerances: ReferenceTolerances = ReferenceTolerances(),
) -> ReferenceResult:
    """Compute the weighted eigenpair and any valid gradient in sorted ID order."""
    agent_ids, ordered = _ordered_positions(positions)
    try:
        adjacency, laplacian = _weighted_matrices(ordered, graph)
    except (FloatingPointError, OverflowError) as exc:
        return _failed_reference(agent_ids, str(exc))

    weighted_connected = _is_connected(adjacency)
    rows, cols = np.nonzero(np.triu(adjacency, k=1) > 0.0)
    weighted_edges = tuple((agent_ids[i], agent_ids[j]) for i, j in zip(rows, cols))
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        if not (np.isfinite(eigenvalues).all() and np.isfinite(eigenvectors).all()):
            raise FloatingPointError("The eigensolve returned nonfinite values.")
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        return _failed_reference(
            agent_ids, str(exc), weighted_connected=weighted_connected, weighted_edges=weighted_edges,
        )

    lambda_2 = float(eigenvalues[1])
    lambda_max = float(eigenvalues[-1])
    spectral_gap = float(eigenvalues[2]) - lambda_2 if len(agent_ids) >= 3 else None
    spectral_case: SpectralCase = "disconnected"
    multiplicity_tol = near_tol = None
    fiedler = gradient = basis = None
    failure_detail = None

    if weighted_connected:
        spectral_case = "simple"
        if spectral_gap is not None:
            scale = max(1.0, lambda_max)
            multiplicity_tol = tolerances.abs_multiplicity + tolerances.rel_multiplicity * scale
            near_tol = tolerances.rel_near * scale
            if not (0.0 < multiplicity_tol < near_tol and isfinite(near_tol)):
                raise ValueError("Effective spectral tolerances must satisfy 0 < multiplicity_tol < near_tol < inf.")
            if spectral_gap <= multiplicity_tol:
                spectral_case = "repeated"
            elif spectral_gap <= near_tol:
                spectral_case = "near_repeated"

        if spectral_case == "repeated":
            assert multiplicity_tol is not None
            cluster = eigenvalues[1:] - lambda_2 <= multiplicity_tol
            basis = eigenvectors[:, 1:][:, cluster]
            basis.setflags(write=False)
        else:
            fiedler = eigenvectors[:, 1].copy()
            first_significant = next((value for value in fiedler if abs(value) > 1e-12), 1.0)
            if first_significant < 0.0:
                fiedler *= -1.0
            fiedler.setflags(write=False)
            try:
                gradient = _connectivity_gradient(ordered, fiedler, graph)
                gradient.setflags(write=False)
            except (FloatingPointError, OverflowError) as exc:
                failure_detail = f"Gradient unavailable: {exc}"

    return ReferenceResult(
        agent_ids=agent_ids,
        spectral_case=spectral_case,
        weighted_connected=weighted_connected,
        eigenvalue_valid=True,
        direction_valid=fiedler is not None,
        gradient_valid=gradient is not None,
        lambda_2=lambda_2,
        fiedler=fiedler,
        gradient=gradient,
        fiedler_basis=basis,
        spectral_gap=spectral_gap,
        lambda_max=lambda_max,
        multiplicity_tol=multiplicity_tol,
        near_tol=near_tol,
        weighted_edges=weighted_edges,
        failure_detail=failure_detail,
    )
