"""Deterministic checks of Eq. (31) and its local information boundary."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from connectivity_estimation.errors import EstimatorStepError
from connectivity_estimation.pi_consensus import (
    PIMessage,
    PIParameters,
    PIState,
    WeightedPIMessage,
    pi_candidate,
    pi_output,
    zero_pi_state,
)

PARAMS = PIParameters()
# One-step comparisons involve a few order-one terms and independently ordered
# floating-point operations. Allow roundoff, with no relative tolerance.
STEP_ATOL = 3e-14
# The six-node path has a worst disagreement pole of about 0.993. The fixed
# budget leaves ample decay for this mode, while the tolerance allows the
# limiting floating-point error of thousands of history updates.
STATIC_STEPS = 4000
STATIC_ATOL = 2e-8
TRACKING_STEPS = 600
TRACKING_TRANSIENT = 150


def _path(n):
    return np.eye(n, k=1) + np.eye(n, k=-1)


def _cycle(n):
    adjacency = _path(n)
    adjacency[0, -1] = adjacency[-1, 0] = 1.0
    return adjacency


def _complete(n):
    return np.ones((n, n)) - np.eye(n)


def _random_connected(n):
    rng = np.random.default_rng(312)
    extra_edges = np.triu(rng.random((n, n)) < 0.28, k=1)
    return np.maximum(_path(n), extra_edges | extra_edges.T)


STATIC_GRAPHS = (
    ("two", _path(2)),
    ("path", _path(6)),
    ("cycle", _cycle(5)),
    ("complete", _complete(5)),
    ("random_connected", _random_connected(7)),
)


def _laplacian(adjacency):
    return np.diag(adjacency.sum(axis=1)) - adjacency


def _modal_radius(adjacency, params):
    """Offline test of the characteristic polynomial in Math §7.6."""
    eigenvalues = np.linalg.eigvalsh(_laplacian(adjacency))
    assert eigenvalues[1] > 1e-12
    radii = []
    for mu in eigenvalues[1:]:
        proportional = [params.rho**2, -2 * params.rho + params.k_p * mu, 1.0]
        integral = [params.rho**2, -(1 + params.rho**2), 1.0]
        polynomial = np.polynomial.polynomial.polymul(proportional, integral)
        polynomial[2] += params.k_p * params.k_i * mu**2
        radii.append(max(abs(np.polynomial.polynomial.polyroots(polynomial))))
    return max(radii)


def _histories(states):
    return np.asarray([(state.p, state.p_prev, state.q, state.q_prev) for state in states])


def _outputs(references, states):
    return np.asarray([pi_output(reference, state) for reference, state in zip(references, states)])


def _step(adjacency, references, states, params=PARAMS, *, order=None):
    """Test-only synchronous exchange of immutable packets from one snapshot."""
    messages = tuple(PIMessage(value, state.p) for value, state in zip(_outputs(references, states), states))
    candidates = {}
    for i in range(len(states)) if order is None else order:
        neighbors = tuple(
            WeightedPIMessage(adjacency[i, j], messages[j]) for j in np.flatnonzero(adjacency[i])
        )
        candidates[i] = pi_candidate(states[i], reference=references[i], neighbors=neighbors, params=params)
    return tuple(candidates[i] for i in range(len(states)))


def _static_error(adjacency):
    references = np.array([-3.0, 1.25, 4.0, -2.0, 0.75, 3.0, -1.5])[:len(adjacency)]
    states = tuple(zero_pi_state() for _ in references)
    for _ in range(STATIC_STEPS):
        states = _step(adjacency, references, states)
    return np.max(np.abs(_outputs(references, states) - references.mean()))


def _tracking_trace(frequency):
    adjacency = _cycle(4)
    states = tuple(zero_pi_state() for _ in range(4))
    offsets = np.array([-1.0, 0.3, 2.1, 0.6])
    amplitudes = np.array([1.1, -0.7, 0.8, 1.2])
    phases = np.array([0.0, 0.6, 1.2, 2.0])
    errors = []
    mean_errors = []
    for k in range(TRACKING_STEPS):
        references = offsets + 0.5 * np.sin(0.5 * frequency * k) + amplitudes * np.sin(frequency * k + phases)
        outputs = _outputs(references, states)
        errors.append(outputs - references.mean())
        mean_errors.append(abs(outputs.mean() - references.mean()))
        states = _step(adjacency, references, states)
    return np.asarray(errors), max(mean_errors)


def test_initialization_and_local_output():
    assert zero_pi_state() == PIState(0.0, 0.0, 0.0, 0.0)
    assert pi_output(-4.75, zero_pi_state()) == -4.75
    # Neither p nor either history slot contributes to Eq. (31c). A negative
    # local estimate from a positive reference is a valid generic PI output.
    state = PIState(3.25, -7.0, 1.5, 8.0)
    assert pi_output(0.25, state) == -1.25
    assert pi_output(10.0, state) == 8.5
    with pytest.raises(FrozenInstanceError):
        state.q = 1.0


def test_hand_calculated_equation_31_fixture():
    states = (PIState(0.3, 0.2, 0.4, 0.1), PIState(-0.1, 0.5, -0.2, 0.2))
    references = np.array([3.0, 1.0])
    np.testing.assert_allclose(_outputs(references, states), [2.6, 1.2], atol=STEP_ATOL, rtol=0)
    candidates = _step(_path(2), references, states)
    expected = [[0.3922, 0.3, 0.729, 0.4], [-0.5972, -0.1, -0.612, -0.2]]
    np.testing.assert_allclose(_histories(candidates), expected, atol=STEP_ATOL, rtol=0)
    assert [(state.p_prev, state.q_prev) for state in candidates] == [(0.3, 0.4), (-0.1, -0.2)]


def test_weighted_local_update_matches_matrix_form():
    adjacency = np.array([[0, 0.25, 1.75, 0], [0.25, 0, 0.6, 0], [1.75, 0.6, 0, 0], [0, 0, 0, 0]])
    states = (PIState(-0.7, 0.4, 0.3, -0.2), PIState(1.4, -1.2, -0.1, 0.8),
              PIState(0.6, 1.1, 0.9, -0.3), PIState(2.1, -0.7, 0.6, -1.0))
    references = np.array([1.1, -3.0, 4.2, -0.4])
    params = PIParameters(k_p=0.12, k_i=0.03, rho=0.57)
    p, p_prev, q, q_prev = _histories(states).T
    output = references - q
    laplacian = _laplacian(adjacency)
    expected_q = 2 * params.rho * q - params.rho**2 * q_prev + params.k_p * (laplacian @ (output + p))
    expected_p = (1 + params.rho**2) * p - params.rho**2 * p_prev + params.k_i * (laplacian @ output)
    expected = np.column_stack((expected_p, p, expected_q, q))
    np.testing.assert_allclose(_histories(_step(adjacency, references, states, params)), expected,
                               atol=STEP_ATOL, rtol=0)


@pytest.mark.parametrize("adjacency", [graph for _, graph in STATIC_GRAPHS], ids=[name for name, _ in STATIC_GRAPHS])
def test_static_consensus_on_connected_graphs(adjacency):
    assert _modal_radius(adjacency, PARAMS) < 1.0
    assert _static_error(adjacency) < STATIC_ATOL


def _nonzero_initialization_result():
    states = (PIState(0.6, -0.3, 0.9, 0.7), PIState(-0.1, 0.45, -0.8, 0.2),
              PIState(1.2, 0.2, 0.5, -0.4), PIState(-0.8, 0.1, 0.8, 0.1),
              PIState(1.4, -0.7, 0.2, -1.2))
    references = np.array([-3.0, 1.0, 2.5, 4.0, -0.25])
    adjacency = _cycle(len(states))
    assert _modal_radius(adjacency, PARAMS) < 1.0
    initial_means = _histories(states).mean(axis=0)
    neutral_p = (initial_means[0] - PARAMS.rho**2 * initial_means[1]) / (1 - PARAMS.rho**2)
    for _ in range(1000):
        states = _step(adjacency, references, states)
    return np.max(np.abs(_outputs(references, states) - references.mean())), _histories(states).mean(axis=0), neutral_p


def test_nonzero_initialization_preserves_neutral_integral_mode():
    error, means, neutral_p = _nonzero_initialization_result()
    assert error < STATIC_ATOL
    assert means[2] == pytest.approx(0.0, abs=5e-12)
    assert means[0] == pytest.approx(neutral_p, rel=0, abs=5e-12)
    assert abs(means[0]) > 1.0


@pytest.mark.parametrize(("frequency", "error_bound"), [(0.008, 0.03), (0.035, 0.12)])
def test_time_varying_references_track_without_exact_agreement(frequency, error_bound):
    assert _modal_radius(_cycle(4), PARAMS) < 1.0
    errors, mean_error = _tracking_trace(frequency)
    # Bounds allow disagreement at the imposed frequencies and compare against
    # the exact instantaneous network mean after a declared transient.
    peak = np.max(np.abs(errors[TRACKING_TRANSIENT:]))
    assert 1e-4 < peak < error_bound
    assert mean_error < 5e-12


@pytest.mark.parametrize("split_rejoin", [False, True], ids=["connected_switching", "split_rejoin"])
def test_zero_mean_and_history_persistence_across_switches(split_rejoin):
    path, cycle = _path(5), _cycle(5)
    split = path.copy()
    split[1, 2] = split[2, 1] = 0.0
    states = tuple(zero_pi_state() for _ in range(5))
    flags = [path, split if split_rejoin else cycle, path, cycle]
    max_disagreement = 0.0
    for k in range(120):
        adjacency = flags[(k // 10) % len(flags)]
        references = np.arange(5) + np.asarray([0.1, -0.3, 0.5, -0.2, 0.0]) * np.sin(0.03 * k)
        old = _histories(states)
        outputs = _outputs(references, states)
        assert outputs.mean() == pytest.approx(references.mean(), rel=0, abs=5e-12)
        max_disagreement = max(max_disagreement, np.max(np.abs(outputs - outputs.mean())))
        states = _step(adjacency, references, states)
        new = _histories(states)
        np.testing.assert_allclose(new.mean(axis=0), 0.0, rtol=0, atol=5e-12)
        np.testing.assert_array_equal(new[:, [1, 3]], old[:, [0, 2]])
        if k and k % 10 == 0:
            assert np.any(old[:, [0, 2]] != 0.0)
    assert max_disagreement > 0.1  # The invariant does not imply per-agent agreement.


def test_non_neighbor_perturbation_cannot_change_local_update():
    references = np.array([3.0, -1.0, 8.0])
    states = (PIState(0.1, 0.2, 0.3, 0.4), PIState(0.3, 0.4, 0.5, 0.6), PIState(3.0, 1.0, -1.0, 2.0))
    initial = _step(_path(3), references, states)
    changed = _step(_path(3), [3.0, -1.0, -55.0], (*states[:2], PIState(-9.0, -3.0, 2.0, 0.0)))
    assert initial[0] == changed[0]  # Same message from agent 1, no edge to agent 2.
    assert initial[1] != changed[1]


def test_id_permutation_and_synchronous_staging():
    adjacency = _cycle(4)
    references = np.array([2.0, -3.0, 0.7, 9.0])
    states = (PIState(0.2, 0.1, -0.4, -0.2), PIState(0.1, -0.3, 0.6, 0.8),
              PIState(-1.0, 0.8, 0.7, -0.3), PIState(0.5, -0.4, 1.3, 0.4))
    original = _histories(states)
    forward = _step(adjacency, references, states)
    assert forward == _step(adjacency, references, states, order=reversed(range(4)))
    np.testing.assert_array_equal(_histories(states), original)

    permutation = np.array([2, 0, 3, 1])
    relabeled = _step(adjacency[np.ix_(permutation, permutation)], references[permutation],
                      tuple(states[i] for i in permutation))
    np.testing.assert_allclose(_histories(relabeled)[np.argsort(permutation)], _histories(forward),
                               rtol=0, atol=STEP_ATOL)

    # A premature state commit would supply a different packet from agent 1.
    premature = pi_candidate(states[0], reference=references[0], params=PARAMS, neighbors=(
        WeightedPIMessage(1.0, PIMessage(pi_output(references[1], forward[1]), forward[1].p)),
        WeightedPIMessage(1.0, PIMessage(pi_output(references[3], states[3]), states[3].p)),
    ))
    assert premature != forward[0]


@pytest.mark.parametrize("settings", [
    {"k_p": 0.0}, {"k_p": float("nan")}, {"k_i": -1.0}, {"k_i": float("inf")},
    {"rho": 0.0}, {"rho": 1.0}, {"rho": float("nan")},
])
def test_invalid_parameters_are_argument_errors(settings):
    with pytest.raises(ValueError):
        PIParameters(**settings)


@pytest.mark.parametrize("weight", [0.0, -0.5])
def test_included_neighbors_require_positive_weights(weight):
    with pytest.raises(ValueError, match="positive weight"):
        pi_candidate(zero_pi_state(), reference=0.0, params=PARAMS,
                     neighbors=(WeightedPIMessage(weight, PIMessage(0.0, 0.0)),))


@pytest.mark.parametrize(("state", "reference", "neighbors", "quantity"), [
    (zero_pi_state(), float("nan"), (), "reference"),
    (PIState(0.0, 0.0, float("nan"), 0.0), 0.0, (), "q"),
    (PIState(0.0, float("inf"), 0.0, 0.0), 0.0, (), "p_prev"),
    (PIState(0.0, 0.0, 0.0, float("nan")), 0.0, (), "q_prev"),
    (zero_pi_state(), 0.0, (WeightedPIMessage(float("nan"), PIMessage(0.0, 0.0)),), "neighbor.weight"),
    (zero_pi_state(), 0.0, (WeightedPIMessage(1.0, PIMessage(float("inf"), 0.0)),), "neighbor.output"),
    (zero_pi_state(), 0.0, (WeightedPIMessage(1.0, PIMessage(0.0, float("nan"))),), "neighbor.p"),
    (zero_pi_state(), 1.0, (WeightedPIMessage(1e308, PIMessage(-3.0, 0.0)),), "integral neighbor term"),
    (zero_pi_state(), 1.0, (WeightedPIMessage(1e308, PIMessage(0.0, 0.0)),) * 2, "proportional coupling sum"),
    (PIState(1.5e308, 0.0, 0.0, 0.0), 0.0, (), "p_next"),
    (PIState(0.0, 0.0, 1.5e308, 0.0), 1.5e308, (), "q_next"),
])
def test_nonfinite_step_raises_structured_error(state, reference, neighbors, quantity):
    with pytest.raises(EstimatorStepError) as error:
        pi_candidate(state, reference=reference, neighbors=neighbors, params=PARAMS)
    assert error.value.code == "nonfinite"
    assert error.value.quantity == quantity


def test_finite_output_inputs_can_overflow():
    with pytest.raises(EstimatorStepError) as error:
        pi_output(1e308, PIState(0.0, 0.0, -1e308, 0.0))
    assert error.value.code == "nonfinite"
    assert error.value.quantity == "output"
