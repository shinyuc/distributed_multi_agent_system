"""Independent mathematical checks for the standalone centralized reference."""

from math import log, nextafter, sqrt

import numpy as np
import pytest

from connectivity_estimation.geometry import (
    GraphParameters,
    connectivity_weight,
    connectivity_weight_derivative,
    is_communication_neighbor,
)
from connectivity_estimation.reference import (
    ReferenceTolerances,
    _connectivity_gradient,
    connectivity_reference,
    weighted_connectivity_matrices,
)

GRAPH = GraphParameters(d_c=1.25, epsilon_c=0.25)  # R = 1 exactly.
# These matrices have order-one entries and at most five rows. Allow a small
# multiple of double-precision roundoff for eigensolve identities.
ATOL = 2e-14


@pytest.mark.parametrize("support", [1.0, 2.0])
def test_two_agent_closed_form(support):
    graph = GraphParameters(support + 0.25, 0.25)
    positions = {27: (0.3 * support, 0.4 * support), -6: (0.0, 0.0)}
    result = connectivity_reference(positions, graph=graph)
    ids, adjacency, laplacian = weighted_connectivity_matrices(positions, graph=graph)

    # The nonzero eigenvalue is 2w. Differentiate it in the radial coordinate
    # of this two-node graph and apply the radial direction to get each row.
    radius = 0.5
    exponential = 2.0 ** ((1.0 - radius**2) ** 2)
    weight = exponential - 1.0
    radial_derivative = -8.0 * radius * (1.0 - radius**2) * log(2.0) * exponential
    row = radial_derivative * np.array([-0.6, -0.8]) / support

    assert ids == result.agent_ids == (-6, 27)
    assert result.spectral_case == "simple"
    assert result.weighted_connected and result.eigenvalue_valid and result.direction_valid and result.gradient_valid
    assert result.weighted_edges == ((-6, 27),)
    assert result.spectral_gap is None
    assert result.lower_spectral_gap == pytest.approx(2.0 * weight, rel=0, abs=ATOL)
    assert result.upper_gap_case is None and result.lower_gap_sensitive is False
    assert result.lambda_max == result.lambda_2 == pytest.approx(2.0 * weight, rel=0, abs=ATOL)
    np.testing.assert_allclose(adjacency, [[0.0, weight], [weight, 0.0]], rtol=0, atol=ATOL)
    np.testing.assert_allclose(laplacian, [[weight, -weight], [-weight, weight]], rtol=0, atol=ATOL)
    np.testing.assert_allclose(result.fiedler, [1.0 / sqrt(2.0), -1.0 / sqrt(2.0)], rtol=0, atol=ATOL)
    np.testing.assert_allclose(result.gradient, [row, -row], rtol=0, atol=ATOL)
    assert all(not array.flags.writeable for array in (adjacency, laplacian, result.fiedler, result.gradient))


@pytest.fixture(params=[
    {91: (0.0, 0.0), -5: (0.32, 0.14), 11: (0.71, -0.12), 64: (1.21, 0.32)},
    {-2: (0.0, 0.0), 24: (0.23, 0.22), 6: (0.54, 0.05), 405: (0.78, 0.39), 90: (1.21, 0.55)},
])
def planar_positions(request):
    return request.param


def test_laplacian_and_eigenpair_identities(planar_positions):
    ids, adjacency, laplacian = weighted_connectivity_matrices(planar_positions, graph=GRAPH)
    result = connectivity_reference(planar_positions, graph=GRAPH)
    assert result.agent_ids == ids
    assert result.spectral_case == "simple"
    assert result.lambda_2 > 0.0
    assert result.spectral_gap > 0.01
    np.testing.assert_array_equal(adjacency, adjacency.T)
    np.testing.assert_array_equal(np.diag(adjacency), 0.0)
    np.testing.assert_array_equal(laplacian, laplacian.T)
    np.testing.assert_allclose(laplacian.sum(axis=1), 0.0, rtol=0, atol=ATOL)
    np.testing.assert_allclose(laplacian @ result.fiedler, result.lambda_2 * result.fiedler, rtol=0, atol=ATOL)
    assert np.linalg.norm(result.fiedler) == pytest.approx(1.0, rel=0, abs=ATOL)
    assert result.fiedler.sum() == pytest.approx(0.0, rel=0, abs=ATOL)
    np.testing.assert_allclose(result.gradient.sum(axis=0), 0.0, rtol=0, atol=ATOL)


@pytest.mark.parametrize(("step", "atol"), [(1e-4, 2e-6), (1e-5, 2e-8)])
def test_gradient_matches_finite_differences(planar_positions, step, atol):
    # Centered differences have O(step^2) truncation error on these smooth,
    # well-separated cases. The tighter step still leaves room for eigensolve
    # roundoff divided by the step and verifies all 2N coordinates independently.
    result = connectivity_reference(planar_positions, graph=GRAPH)
    assert result.spectral_case == "simple"
    numerical = np.empty((len(result.agent_ids), 2))
    for row, agent_id in enumerate(result.agent_ids):
        x_i = np.asarray(planar_positions[agent_id])
        for axis in range(2):
            perturbation = np.zeros(2)
            perturbation[axis] = step
            plus = {**planar_positions, agent_id: tuple(x_i + perturbation)}
            minus = {**planar_positions, agent_id: tuple(x_i - perturbation)}
            upper = connectivity_reference(plus, graph=GRAPH).lambda_2
            lower = connectivity_reference(minus, graph=GRAPH).lambda_2
            numerical[row, axis] = (upper - lower) / (2.0 * step)
    np.testing.assert_allclose(result.gradient, numerical, rtol=0, atol=atol)


def test_physical_and_weighted_cutoffs_are_distinct():
    inside = (1.0 - 1e-3, 0.0)
    assert connectivity_weight(inside, GRAPH) > 0.0
    assert connectivity_weight_derivative(inside, GRAPH)[0] > 0.0
    for radius in (1.0, nextafter(1.0, 2.0), nextafter(GRAPH.d_c, 0.0), GRAPH.d_c):
        assert connectivity_weight((radius, 0.0), GRAPH) == 0.0
        assert connectivity_weight_derivative((radius, 0.0), GRAPH) == (0.0, 0.0)
    assert is_communication_neighbor((1.0, 0.0), GRAPH)
    assert is_communication_neighbor((nextafter(GRAPH.d_c, 0.0), 0.0), GRAPH)
    assert not is_communication_neighbor((GRAPH.d_c, 0.0), GRAPH)
    assert not is_communication_neighbor((nextafter(GRAPH.d_c, 2.0), 0.0), GRAPH)


def test_rounded_zero_weight_still_contributes_geometric_derivative():
    radius = 1.0 - 1e-9
    positions = {0: (0.0, 0.0), 1: (radius, 0.0), 2: (0.35, 0.4)}
    _, adjacency, _ = weighted_connectivity_matrices(positions, graph=GRAPH)
    result = connectivity_reference(positions, graph=GRAPH)
    assert result.spectral_case == "simple"
    assert adjacency[0, 1] == 0.0
    assert result.weighted_edges == ((0, 2), (1, 2))

    # Move agent 0 perpendicular to edge 0--2, leaving that edge's length
    # unchanged to first order. The projection isolates edge 0--1.
    tangent = np.array([0.4, -0.35])
    delta = (1.0 - radius) * (1.0 + radius)
    edge_derivative_x = 4.0 * radius * log(2.0) * delta * 2.0 ** (delta**2)
    expected = tangent[0] * edge_derivative_x * (result.fiedler[0] - result.fiedler[1]) ** 2
    assert expected > 1e-10
    assert result.gradient[0] @ tangent == pytest.approx(expected, rel=0, abs=2e-16)


def _triangle(height_offset):
    return {3: (-0.25, 0.0), 9: (0.25, 0.0), 17: (0.0, sqrt(3.0) / 4.0 + height_offset)}


def test_repeated_fiedler_returns_full_eigenspace():
    result = connectivity_reference(_triangle(0.0), graph=GRAPH)
    # An equally weighted complete graph has L = w(3I - 11^T), so the
    # entire mean-zero space is the Fiedler eigenspace.
    weight = 2.0 ** ((1.0 - 0.25) ** 2) - 1.0
    assert result.spectral_case == "repeated"
    assert result.weighted_connected and result.eigenvalue_valid
    assert result.lambda_2 == pytest.approx(3.0 * weight, rel=0, abs=ATOL)
    assert result.spectral_gap == pytest.approx(0.0, rel=0, abs=ATOL)
    assert not result.direction_valid and not result.gradient_valid
    assert result.fiedler is None and result.gradient is None
    basis = result.fiedler_basis
    assert basis.shape == (3, 2)
    assert not basis.flags.writeable
    np.testing.assert_allclose(basis.T @ basis, np.eye(2), rtol=0, atol=ATOL)
    np.testing.assert_allclose(basis @ basis.T, np.eye(3) - np.ones((3, 3)) / 3.0, rtol=0, atol=ATOL)


def test_near_repeated_classification_and_configurable_tolerances():
    positions = _triangle(1e-4)
    result = connectivity_reference(positions, graph=GRAPH)
    # With base weight a and equal side weights b, the two nonzero eigenvalues
    # are 3b and 2a + b. Increasing the height makes b < a.
    base = 2.0 ** ((1.0 - 0.25) ** 2) - 1.0
    side_squared = 0.25**2 + positions[17][1] ** 2
    side = 2.0 ** ((1.0 - side_squared) ** 2) - 1.0
    assert result.lambda_2 == pytest.approx(3.0 * side, rel=0, abs=ATOL)
    assert result.spectral_gap == pytest.approx(2.0 * (base - side), rel=0, abs=ATOL)
    assert result.multiplicity_tol < result.spectral_gap < result.near_tol
    assert result.spectral_case == "near_repeated"
    assert result.upper_gap_case == "near_repeated" and result.lower_gap_sensitive is False
    assert result.direction_valid and result.gradient_valid
    assert result.fiedler_basis is None
    assert result.gradient.shape == (3, 2)
    simple = connectivity_reference(positions, graph=GRAPH, tolerances=ReferenceTolerances(rel_near=1e-5))
    assert simple.spectral_case == "simple"
    repeated = connectivity_reference(positions, graph=GRAPH, tolerances=ReferenceTolerances(abs_multiplicity=1e-3))
    assert repeated.spectral_case == "repeated"
    assert not repeated.gradient_valid


def test_disconnected_weighted_graph_with_connected_physical_graph():
    positions = {10: (0.0, 0.0), 11: (0.25, 0.0), 40: (1.3, 0.0), 41: (1.55, 0.0)}
    assert is_communication_neighbor((1.05, 0.0), GRAPH)
    result = connectivity_reference(positions, graph=GRAPH)
    weight = 2.0 ** ((1.0 - 0.25**2) ** 2) - 1.0
    assert result.spectral_case == "disconnected"
    assert result.weighted_connected is False
    assert result.weighted_edges == ((10, 11), (40, 41))
    assert result.eigenvalue_valid and result.lambda_2 == pytest.approx(0.0, rel=0, abs=ATOL)
    assert result.spectral_gap == pytest.approx(2.0 * weight, rel=0, abs=ATOL)
    assert not result.direction_valid and not result.gradient_valid
    assert result.fiedler is None and result.gradient is None and result.fiedler_basis is None


def _weak_bridge(bridge):
    positions = {10: (0.0, 0.0), 11: (0.25, 0.0), 40: (0.25 + bridge, 0.0), 41: (0.5 + bridge, 0.0)}
    strong = np.expm1(log(2.0) * (1.0 - 0.25**2) ** 2)
    weak = np.expm1(log(2.0) * (1.0 - bridge**2) ** 2)
    # The antisymmetric block has trace 2(strong + weak) and determinant 2 strong weak.
    exact = 2.0 * strong * weak / (strong + weak + sqrt(strong**2 + weak**2))
    return positions, exact


def test_connected_weak_bridge_retains_sensitive_direction_and_gradient():
    positions, exact = _weak_bridge(0.973)
    result = connectivity_reference(positions, graph=GRAPH)
    assert result.weighted_connected and result.eigenvalue_valid
    assert result.lambda_2 == pytest.approx(exact, rel=0, abs=ATOL)
    assert result.lambda_2 == pytest.approx(2e-3, rel=0.025)
    assert result.multiplicity_tol < result.lower_spectral_gap < result.near_tol < result.spectral_gap
    assert result.spectral_case == result.upper_gap_case == "simple"
    assert result.lower_gap_sensitive is True
    assert result.direction_valid and result.gradient_valid

    # The step stays far inside each edge's support. The tolerance allows
    # second-order differencing error and eigensolve roundoff divided by h.
    h = 1e-5
    finite_difference = np.empty((4, 2))
    for row, i in enumerate(result.agent_ids):
        for axis in range(2):
            delta = h * np.eye(2)[axis]
            plus = connectivity_reference({**positions, i: tuple(positions[i] + delta)}, graph=GRAPH)
            minus = connectivity_reference({**positions, i: tuple(positions[i] - delta)}, graph=GRAPH)
            finite_difference[row, axis] = (plus.lambda_2 - minus.lambda_2) / (2 * h)
    np.testing.assert_allclose(result.gradient, finite_difference, rtol=0, atol=1e-9)


def test_connected_extreme_weak_bridge_invalidates_direction_and_gradient():
    positions, exact = _weak_bridge(1.0 - 1e-6)
    result = connectivity_reference(positions, graph=GRAPH)
    assert result.weighted_edges == ((10, 11), (11, 40), (40, 41))
    assert result.weighted_connected and result.eigenvalue_valid
    assert result.spectral_case == "near_disconnected"
    assert result.lambda_2 == pytest.approx(exact, rel=0, abs=ATOL)
    assert 0 < result.lower_spectral_gap < result.multiplicity_tol < result.near_tol < result.spectral_gap
    assert result.upper_gap_case == "simple" and result.lower_gap_sensitive is False
    assert not result.direction_valid and not result.gradient_valid
    assert result.fiedler is None and result.gradient is None and result.fiedler_basis is None


@pytest.mark.parametrize(("edge", "sensitive", "case"), [(0.973, True, "repeated"), (1.0 - 1e-6, False, "near_disconnected")])
def test_upper_multiplicity_is_classified_independently_of_lower_gap(edge, sensitive, case):
    positions = {-3: (0.0, 0.0), 4: (edge, 0.0), 28: (edge / 2, sqrt(3) * edge / 2)}
    result = connectivity_reference(positions, graph=GRAPH)
    assert result.weighted_connected and result.eigenvalue_valid
    assert result.spectral_case == case
    assert result.upper_gap_case == "repeated"
    assert result.lower_gap_sensitive is sensitive
    assert not result.direction_valid and not result.gradient_valid
    assert result.fiedler is None and result.gradient is None
    if sensitive:
        assert result.fiedler_basis.shape == (3, 2)
    else:
        assert result.fiedler_basis is None


def test_insertion_order_and_relabeling_preserve_gradient_alignment():
    positions = {91: (0.0, 0.0), -5: (0.32, 0.14), 11: (0.71, -0.12), 64: (1.21, 0.32)}
    result = connectivity_reference(positions, graph=GRAPH)
    reversed_result = connectivity_reference(dict(reversed(tuple(positions.items()))), graph=GRAPH)
    assert result.agent_ids == reversed_result.agent_ids == (-5, 11, 64, 91)
    np.testing.assert_array_equal(result.fiedler, reversed_result.fiedler)
    np.testing.assert_array_equal(result.gradient, reversed_result.gradient)

    new_ids = {-5: 20, 11: -100, 64: 12, 91: 3}
    relabeled = connectivity_reference({new_ids[i]: point for i, point in positions.items()}, graph=GRAPH)
    row = {agent_id: n for n, agent_id in enumerate(relabeled.agent_ids)}
    order = [row[new_ids[i]] for i in result.agent_ids]
    vector = relabeled.fiedler[order]
    sign = np.sign(np.dot(vector, result.fiedler))
    np.testing.assert_allclose(vector * sign, result.fiedler, rtol=0, atol=ATOL)
    np.testing.assert_allclose(relabeled.gradient[order], result.gradient, rtol=0, atol=ATOL)


def test_gradient_invariant_to_global_flip_before_sign_fix():
    positions = {4: (0.0, 0.0), 8: (0.32, 0.14), 19: (0.71, -0.12)}
    result = connectivity_reference(positions, graph=GRAPH)
    ordered = tuple(positions[i] for i in result.agent_ids)
    # Passing the negated vector directly exercises the square in the gradient,
    # without the reference estimator's deterministic sign convention.
    flipped = _connectivity_gradient(ordered, -result.fiedler, GRAPH)
    assert np.linalg.norm(result.gradient) > 0.0
    np.testing.assert_array_equal(flipped, result.gradient)


@pytest.mark.parametrize("positions", [
    {1: (0.0, 0.0)},
    {1: (0.0, 0.0), "2": (0.2, 0.0)},
    {True: (0.0, 0.0), 2: (0.2, 0.0)},
    {1: (0.0, 0.0), 2: (0.2, 0.0, 0.0)},
    {1: (0.0, 0.0), 2: (float("nan"), 0.0)},
])
def test_invalid_positions_are_argument_errors(positions):
    with pytest.raises(ValueError):
        connectivity_reference(positions, graph=GRAPH)


@pytest.mark.parametrize(("d_c", "epsilon_c"), [(1.0, 1.0), (float("inf"), 0.1), (2e-100, 1e-100)])
def test_invalid_graph_distance_or_scale(d_c, epsilon_c):
    with pytest.raises(ValueError):
        GraphParameters(d_c=d_c, epsilon_c=epsilon_c)


@pytest.mark.parametrize("options", [
    {"abs_multiplicity": 1.0, "rel_near": 0.01},
    {"abs_multiplicity": 0.125, "rel_multiplicity": 0.125, "rel_near": 0.25},
    {"abs_multiplicity": 0.0, "rel_multiplicity": 0.0},
    {"abs_multiplicity": -1.0}, {"rel_multiplicity": float("nan")}, {"rel_near": float("inf")},
])
def test_invalid_reference_tolerances_are_construction_errors(options):
    with pytest.raises(ValueError):
        ReferenceTolerances(**options)


@pytest.mark.parametrize("nonfinite", [False, True])
def test_failed_eigensolve_preserves_graph_diagnostics(monkeypatch, nonfinite):
    def fail(matrix):
        if nonfinite:
            return np.full(len(matrix), np.nan), np.eye(len(matrix))
        raise np.linalg.LinAlgError("forced eigensolve failure")

    monkeypatch.setattr(np.linalg, "eigh", fail)
    result = connectivity_reference({7: (0.0, 0.0), 9: (0.4, 0.0)}, graph=GRAPH)
    assert result.spectral_case == "reference_failed"
    assert result.weighted_connected and result.weighted_edges == ((7, 9),)
    assert not result.eigenvalue_valid and not result.direction_valid and not result.gradient_valid
    assert result.lambda_2 is None and result.fiedler is None and result.gradient is None
    assert result.failure_detail
