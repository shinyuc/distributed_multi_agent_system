"""Neighbor-local mathematical fixtures for the distributed estimator."""

from dataclasses import replace
from inspect import signature
from math import dist, log, sqrt

import numpy as np
import pytest

from connectivity_estimation.distributed import (
    AgentEstimatorState,
    AgentNeighborhood,
    ConsensusStates,
    EigenvectorMessage,
    EstimatorParameters,
    InitializationParameters,
    LocalAverages,
    LocalSample,
    NeighborGeometry,
    PIIteration,
    ReferenceSignals,
    SampleKey,
    consensus_candidate,
    eigenvector_rhs,
    estimate_eigenvalue,
    estimate_gradient,
    euler_candidate,
    evaluate_local_outputs,
    initialize_agent,
    local_averages,
    local_references,
    make_consensus_message,
    normalize_eigenvector_component,
)
from connectivity_estimation.errors import EstimatorStepError
from connectivity_estimation.geometry import GraphParameters
from connectivity_estimation.pi_consensus import PIState, zero_pi_state
from connectivity_estimation.reference import connectivity_reference

GRAPH = GraphParameters(1.25, 0.25)  # R = 1 exactly.
KEY = SampleKey("normal", 4, 0.016)
POSITIONS = {91: (0.0, 0.0), -5: (0.32, 0.14), 11: (0.71, -0.12), 64: (1.21, 0.32)}
# Order-one geometric fixtures need only roundoff tolerance. The projected
# dynamics and radial/directional identities multiply these values by gains
# of order 100 and use independently ordered matrix and scalar arithmetic.
GEOMETRY_ATOL = 2e-14
DYNAMICS_ATOL = 2e-12


def _sample(agent_id, positions, eigenvector, *, key=KEY):
    """Build only this agent's snapshot for an isolated test fixture."""
    x_i = positions[agent_id]
    neighbors = tuple(
        NeighborGeometry(j, (x_j[0] - x_i[0], x_j[1] - x_i[1]))
        for j, x_j in positions.items() if j != agent_id and dist(x_i, x_j) < GRAPH.d_c
    )
    messages = tuple(EigenvectorMessage(peer.agent_id, key, eigenvector[peer.agent_id]) for peer in neighbors)
    return LocalSample(key, AgentNeighborhood(agent_id, neighbors), messages)


def _laplacian(ids, positions):
    """Independent dense oracle for R=1, with no production graph helpers."""
    points = np.asarray([positions[agent_id] for agent_id in ids])
    distances_squared = np.sum((points[:, None] - points[None, :]) ** 2, axis=2)
    adjacency = np.expm1(log(2.0) * np.maximum(1.0 - distances_squared, 0.0) ** 2)
    np.fill_diagonal(adjacency, 0.0)
    return np.diag(adjacency.sum(axis=1)) - adjacency


def test_initialization_reproducible_local_draws_and_independent_histories():
    params = InitializationParameters(0.5, 1.1)
    first = np.random.default_rng(2026)
    second = np.random.default_rng(2026)
    states = [initialize_agent(first, params=params) for _ in range(12)]
    assert states == [initialize_agent(second, params=params) for _ in states]
    assert all(0.5 <= abs(state.s) < 1.1 for state in states)
    assert min(state.s for state in states) < 0.0 < max(state.s for state in states)
    assert len({state.s for state in states}) == len(states)
    for state in states:
        histories = (state.consensus.a, state.consensus.b, state.consensus.c)
        assert histories == (zero_pi_state(),) * 3
        assert len({id(history) for history in histories}) == 3


@pytest.mark.parametrize("settings", [
    {"n_agents": 1}, {"n_agents": 2.5}, {"n_agents": True},
    {"kappa": 0.0}, {"kappa": float("nan")}, {"kappa": float("inf")},
    {"kappa": 0.125}, {"kappa": 0.126},
    {"k_e": -1}, {"gamma_e": float("inf")}, {"b_min": 0.0},
])
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):
        EstimatorParameters(graph=GRAPH, **{"n_agents": 5, **settings})


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (1.0, 1.0), (0.5, float("inf"))])
def test_invalid_initialization_amplitudes(bounds):
    with pytest.raises(ValueError):
        InitializationParameters(*bounds)


def test_hand_calculated_local_references_include_only_weighted_edges():
    positions = {-5: (0.0, 0.0), 8: (0.5, 0.0), 10: (1.125, 0.0), 30: (1.25, 0.0)}
    s = {-5: 1.5, 8: -0.5, 10: 9.0, 30: 40.0}
    sample = _sample(-5, positions, s)
    assert [peer.agent_id for peer in sample.geometry.neighbors] == [8, 10]
    w = 2.0 ** (9.0 / 16.0) - 1.0  # R=1, distance=1/2.
    references = local_references(s[-5], sample=sample, graph=GRAPH)
    assert references.laplacian_action == pytest.approx(2.0 * w, abs=GEOMETRY_ATOL)
    assert references.a == pytest.approx(3.0 * w, abs=GEOMETRY_ATOL)
    assert (references.b, references.c) == (2.25, 1.5)


def _projected_dynamics_fixture():
    ids = tuple(sorted(POSITIONS))
    s = np.array([-0.7, 1.2, 0.9, -0.35])
    by_id = dict(zip(ids, s))
    params = EstimatorParameters(GRAPH, len(ids), kappa=0.14, k_e=71.0, gamma_e=23.0)
    local = [local_references(s[i], sample=_sample(agent_id, POSITIONS, by_id), graph=GRAPH)
             for i, agent_id in enumerate(ids)]
    L = _laplacian(ids, POSITIONS)
    exact = LocalAverages(float(s @ L @ s / len(ids)), float(s @ s / len(ids)), float(s.mean()))
    F = np.array([eigenvector_rhs(value, references=references, block_end=exact, params=params)
                  for value, references in zip(s, local)])
    return s, L, params, local, exact, F


def test_reference_aggregation_and_exact_average_projected_dynamics():
    s, L, params, local, exact, F = _projected_dynamics_fixture()
    n = len(s)
    np.testing.assert_allclose([item.laplacian_action for item in local], L @ s, rtol=0, atol=GEOMETRY_ATOL)
    aggregate = np.mean([(item.a, item.b, item.c) for item in local], axis=0)
    np.testing.assert_allclose(aggregate, [exact.a, exact.b, exact.c], rtol=0, atol=GEOMETRY_ATOL)

    M = np.eye(n) - params.kappa * L - np.ones((n, n)) / n
    orthogonal_projector = np.eye(n) - np.outer(s, s) / (s @ s)
    expected = params.k_e * (orthogonal_projector @ M @ s) + params.gamma_e * (1.0 - (s @ s) / n) * s
    np.testing.assert_allclose(F, expected, rtol=0, atol=DYNAMICS_ATOL)

    # Eq. (1) determines the radial derivative and the rate of every
    # eigenbasis coordinate ratio independently of the discrete PI steps.
    radial_rate = 2 * s @ F / n
    assert radial_rate == pytest.approx(2 * params.gamma_e * exact.b * (1 - exact.b), rel=0, abs=DYNAMICS_ATOL)
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    y = eigenvectors.T @ s
    y_dot = eigenvectors.T @ F
    assert abs(y[-1]) > 0.1
    ratio_rates = (y_dot[:-1] * y[-1] - y[:-1] * y_dot[-1]) / y[-1] ** 2
    expected_rates = -params.k_e * (eigenvalues[-1] - eigenvalues[:-1]) * y[:-1] / y[-1]
    np.testing.assert_allclose(ratio_rates, expected_rates, rtol=0, atol=DYNAMICS_ATOL)


def test_hand_calculated_rhs_and_euler_candidate_with_default_kappa():
    params = EstimatorParameters(GRAPH, n_agents=5)
    # Only ell is read from the held references. All other terms use the
    # distinct block-end outputs, giving -3 + 4.8 + 20 + 3.84 - 12.
    refs = ReferenceSignals(0.3, 90.0, 22.0, 1.2)
    derivative = eigenvector_rhs(1.2, references=refs, block_end=LocalAverages(0.5, 1.25, -0.2), params=params)
    assert derivative == pytest.approx(13.64, rel=0, abs=DYNAMICS_ATOL)
    assert euler_candidate(1.2, derivative, delta_e=0.004) == pytest.approx(1.25456, rel=0, abs=GEOMETRY_ATOL)


def test_eigenvector_rhs_rejects_inconsistent_held_reference():
    with pytest.raises(ValueError, match="held reference"):
        eigenvector_rhs(1.2, references=ReferenceSignals(0.3, 90.0, 22.0, 1.20001),
                        block_end=LocalAverages(0.5, 1.25, -0.2), params=EstimatorParameters(GRAPH, 5))


def test_two_agent_eigenpair_outputs_and_gradient_scale():
    positions = {-9: (0.0, 0.0), 27: (0.3, 0.4)}
    states = {-9: 1.0, 27: -1.0}  # Exact sqrt(N) scaling for two agents.
    params = EstimatorParameters(GRAPH, n_agents=2)
    r = 0.5
    exponential = 2.0 ** ((1.0 - r**2) ** 2)
    eigenvalue = 2.0 * (exponential - 1.0)
    radial_derivative = -8.0 * r * (1.0 - r**2) * log(2.0) * exponential
    row = radial_derivative * np.array([-0.6, -0.8])
    for agent_id, sign in ((-9, 1.0), (27, -1.0)):
        outputs = evaluate_local_outputs(states[agent_id], sample=_sample(agent_id, positions, states),
                                         averages=LocalAverages(eigenvalue, 1.0, 0.0), params=params)
        assert outputs.issues == ()
        assert outputs.lambda_2 == pytest.approx(eigenvalue, rel=0, abs=GEOMETRY_ATOL)
        assert outputs.v2_component == pytest.approx(sign / sqrt(2.0), rel=0, abs=GEOMETRY_ATOL)
        np.testing.assert_allclose(outputs.gradient, sign * row, rtol=0, atol=GEOMETRY_ATOL)


def _exact_eigenpair_outputs():
    reference = connectivity_reference(POSITIONS, graph=GRAPH)
    assert reference.spectral_case == "simple"
    params = EstimatorParameters(GRAPH, len(POSITIONS))
    states = {i: sqrt(len(POSITIONS)) * float(v) for i, v in zip(reference.agent_ids, reference.fiedler)}
    averages = LocalAverages(reference.lambda_2, 1.0, 0.0)
    outputs = [evaluate_local_outputs(states[i], sample=_sample(i, POSITIONS, states), averages=averages, params=params)
               for i in reference.agent_ids]
    return reference, params, states, averages, outputs


def test_exact_eigenvector_fixture_matches_reference_and_global_sign_flip():
    reference, params, states, averages, outputs = _exact_eigenpair_outputs()
    assert all(output.issues == () and output.lambda_2 == reference.lambda_2 for output in outputs)
    np.testing.assert_allclose([output.v2_component for output in outputs], reference.fiedler,
                               rtol=0, atol=GEOMETRY_ATOL)
    np.testing.assert_allclose([output.gradient for output in outputs], reference.gradient, rtol=0, atol=GEOMETRY_ATOL)

    flipped_states = {i: -value for i, value in states.items()}
    for i, output in zip(reference.agent_ids, outputs):
        flipped = evaluate_local_outputs(
            flipped_states[i], sample=_sample(i, POSITIONS, flipped_states), averages=averages, params=params,
        )
        assert flipped.lambda_2 == output.lambda_2
        assert flipped.v2_component == -output.v2_component
        assert flipped.gradient == output.gradient


def test_geometric_derivative_includes_edge_with_weight_rounded_to_zero():
    r = 1.0 - 1e-9
    positions = {0: (0.0, 0.0), 1: (r, 0.0), 2: (1.0, 0.0), 3: (1.125, 0.0), 4: (2.0, 0.0)}
    states = {0: 1.5, 1: -0.5, 2: 10.0, 3: 20.0, 4: 30.0}
    sample = _sample(0, positions, states)
    params = EstimatorParameters(GRAPH, n_agents=len(positions))
    assert local_references(states[0], sample=sample, graph=GRAPH).laplacian_action == 0.0
    delta = (1.0 - r) * (1.0 + r)
    expected = (4.0 / len(positions)) * (4.0 * r * log(2.0) * delta * 2.0 ** (delta**2))
    assert expected > 1e-10
    assert estimate_gradient(states[0], sample=sample, params=params) == pytest.approx((expected, 0.0), rel=0, abs=2e-16)


def test_local_information_and_agent_order_invariance():
    assert tuple(signature(local_references).parameters) == ("s", "sample", "graph")
    assert tuple(signature(estimate_gradient).parameters) == ("s", "sample", "params")
    states = {91: 0.8, -5: -0.7, 11: 1.2, 64: 0.4}
    params = EstimatorParameters(GRAPH, n_agents=4)
    original = _sample(91, POSITIONS, states)
    assert {peer.agent_id for peer in original.geometry.neighbors} == {-5, 11}
    changed = _sample(91, {**POSITIONS, 64: (2.3, 0.9)}, {**states, 64: -45.0})
    assert changed == original
    expected_refs = local_references(states[91], sample=original, graph=GRAPH)
    expected_gradient = estimate_gradient(states[91], sample=original, params=params)
    assert local_references(states[91], sample=changed, graph=GRAPH) == expected_refs
    assert estimate_gradient(states[91], sample=changed, params=params) == expected_gradient

    relabel = {91: -7, -5: 200, 11: 2, 64: 33}
    reordered = _sample(
        -7, {relabel[i]: x for i, x in reversed(tuple(POSITIONS.items()))},
        {relabel[i]: value for i, value in states.items()},
    )
    assert local_references(states[91], sample=reordered, graph=GRAPH) == expected_refs
    assert estimate_gradient(states[91], sample=reordered, params=params) == expected_gradient


@pytest.mark.parametrize("boundary", ["missing", "duplicate", "unexpected", "stale", "nonfinite"])
def test_invalid_eigenvector_messages_propagate_from_required_sample(boundary):
    sample = _sample(-5, {-5: (0.0, 0.0), 8: (0.5, 0.0)}, {-5: 1.0, 8: -1.0})
    message = sample.eigenvector_messages[0]
    cases = {
        "missing": ((), "missing_message"),
        "duplicate": ((message, message), "duplicate_message"),
        "unexpected": ((replace(message, sender_id=30),), "unexpected_neighbor"),
        "stale": ((replace(message, sample=SampleKey("normal", 3, 0.012)),), "invalid_stamp"),
        "nonfinite": ((replace(message, s=float("inf")),), "nonfinite"),
    }
    messages, code = cases[boundary]
    with pytest.raises(EstimatorStepError) as error:
        evaluate_local_outputs(
            1.0, sample=replace(sample, eigenvector_messages=messages),
            averages=LocalAverages(0.5, 1.0, 0.0), params=EstimatorParameters(GRAPH, 2),
        )
    assert error.value.code == code


@pytest.mark.parametrize("displacement", [(1.25, 0.0), (float("nan"), 0.0), (0.5,)])
def test_invalid_neighbor_geometry_is_rejected(displacement):
    sample = LocalSample(KEY, AgentNeighborhood(0, (NeighborGeometry(1, displacement),)),
                         (EigenvectorMessage(1, KEY, -1.0),))
    with pytest.raises(EstimatorStepError) as error:
        local_references(1.0, sample=sample, graph=GRAPH)
    assert error.value.code == "invalid_geometry"


@pytest.mark.parametrize(("stage", "eigen_index", "time"), [
    ("normal", None, 0.0), ("normal", True, 0.0), ("consensus_warmup", 0, 0.0),
    ("normal", 1, float("nan")), ("normal", 1, -1.0), ("unknown", 1, 0.0), ("normal", 1, None),
])
def test_invalid_sample_stamps_are_rejected(stage, eigen_index, time):
    with pytest.raises(ValueError):
        SampleKey(stage, eigen_index, time)


def test_consensus_warmup_stamp_has_pi_index_only():
    sample = SampleKey("consensus_warmup", None, 0.0)
    assert PIIteration(sample, 0).consensus_index == 0
    with pytest.raises(ValueError, match="PI index"):
        PIIteration(sample, -1)
    with pytest.raises(ValueError, match="SampleKey"):
        PIIteration(None, 0)


def test_failed_consensus_candidate_retains_all_three_old_histories():
    step = PIIteration(KEY, 15)
    geometry = AgentNeighborhood(-5, (NeighborGeometry(8, (0.5, 0.0)),))
    committed = ConsensusStates(PIState(0.1, 0.2, 0.3, 0.4), zero_pi_state(), zero_pi_state())
    references = ReferenceSignals(0.0, 0.0, 1.0, 1.0)
    message = make_consensus_message(8, references=references, consensus=committed, iteration=step)
    stale = replace(message, iteration=PIIteration(KEY, 14))
    invalid = replace(message, c=replace(message.c, output=float("inf")))
    before = (committed.a, committed.b, committed.c)
    for packet, code in ((stale, "invalid_stamp"), (invalid, "nonfinite")):
        with pytest.raises(EstimatorStepError) as error:
            consensus_candidate(committed, references=references, geometry=geometry, messages=(packet,),
                                expected=step, params=EstimatorParameters(GRAPH, 2).pi)
        assert error.value.code == code
        assert (committed.a, committed.b, committed.c) == before


@pytest.mark.parametrize("denominator", [0.0, -1.0, 1e-6])
def test_denominator_must_strictly_exceed_floor(denominator):
    averages = LocalAverages(1.0, denominator, 0.0)
    params = EstimatorParameters(GRAPH, 2)
    with pytest.raises(EstimatorStepError) as error:
        estimate_eigenvalue(averages, b_min=params.b_min)
    assert error.value.code == "invalid_denominator"
    assert error.value.value == denominator
    with pytest.raises(EstimatorStepError) as error:
        eigenvector_rhs(1.0, references=ReferenceSignals(0.0, 0.0, 1.0, 1.0), block_end=averages, params=params)
    assert error.value.code == "invalid_denominator"


@pytest.mark.parametrize(("averages", "quantity"), [
    (LocalAverages(1.0, float("nan"), 0.0), "b_hat"),
    (LocalAverages(float("inf"), 1.0, 0.0), "a_hat"),
    (LocalAverages(1e308, 2e-6, 0.0), "lambda_2"),
    (LocalAverages(1.0, 1.0, float("inf")), "c_hat"),
    (LocalAverages(1.0, 1.0, 1e308), "c_hat squared"),
    (LocalAverages(1.0, 2e-6, 1e154), "mean projection ratio"),
])
def test_nonfinite_inputs_and_ratios_are_detected(averages, quantity):
    with pytest.raises(EstimatorStepError) as error:
        eigenvector_rhs(1.0, references=ReferenceSignals(0.0, 0.0, 1.0, 1.0), block_end=averages,
                        params=EstimatorParameters(GRAPH, 2))
    assert error.value.code == "nonfinite"
    assert error.value.quantity == quantity


def test_local_outputs_keep_independently_valid_fields_and_do_not_clip():
    sample = _sample(0, {0: (0.0, 0.0), 1: (0.5, 0.0)}, {0: 1.0, 1: -1.0})
    params = EstimatorParameters(GRAPH, 2)
    outputs = evaluate_local_outputs(1.0, sample=sample, averages=LocalAverages(1.0, 0.0, 0.0), params=params)
    assert outputs.lambda_2 is None
    assert outputs.v2_component == normalize_eigenvector_component(1.0, n_agents=2)
    assert outputs.gradient == estimate_gradient(1.0, sample=sample, params=params)
    assert [(issue.quantity, issue.code) for issue in outputs.issues] == [("lambda_2", "invalid_denominator")]

    overflow = evaluate_local_outputs(1e200, sample=sample, averages=LocalAverages(-0.4, 2.0, 0.0), params=params)
    assert overflow.lambda_2 == -0.2
    assert overflow.v2_component == 1e200 / sqrt(2.0)
    assert overflow.gradient is None
    assert [(issue.quantity, issue.code) for issue in overflow.issues] == [("gradient", "nonfinite")]


def test_nonfinite_references_derivative_and_euler_candidate():
    sample = LocalSample(KEY, AgentNeighborhood(0, ()), ())
    with pytest.raises(EstimatorStepError) as error:
        local_references(1e308, sample=sample, graph=GRAPH)
    assert error.value.quantity == "r_b"
    with pytest.raises(EstimatorStepError) as error:
        eigenvector_rhs(1.0, references=ReferenceSignals(0.0, 0.0, 1.0, 1.0),
                        block_end=LocalAverages(0.0, 1.0, 2.0), params=EstimatorParameters(GRAPH, 2, k_e=1e308))
    assert error.value.quantity == "eigenvector derivative"

    zero = zero_pi_state()
    committed = AgentEstimatorState(1e308, ConsensusStates(zero, zero, zero))
    with pytest.raises(EstimatorStepError) as error:
        euler_candidate(committed.s, 1e308, delta_e=1.0)
    assert error.value.quantity == "eigenvector candidate"
    assert committed == AgentEstimatorState(1e308, ConsensusStates(zero, zero, zero))
    with pytest.raises(ValueError, match="delta_e"):
        euler_candidate(1.0, 0.0, delta_e=0.0)


def test_one_multirate_interval_against_independent_matrix_oracle():
    ids = (-4, 9)
    positions = {-4: (0.0, 0.0), 9: (0.5, 0.0)}
    s = np.array([0.7, -1.1])
    by_id = dict(zip(ids, s))
    samples = [_sample(i, positions, by_id) for i in ids]
    params = EstimatorParameters(GRAPH, 2)
    refs = [local_references(value, sample=sample, graph=GRAPH) for value, sample in zip(s, samples)]
    rng = np.random.default_rng(905)
    initial = rng.uniform(-0.05, 0.05, (2, 3, 4))  # Agent, channel, p/p_prev/q/q_prev.
    states = [ConsensusStates(*(PIState(*history) for history in channels)) for channels in initial]

    ell = _laplacian(ids, positions) @ s
    reference_matrix = np.column_stack((s * ell, s * s, s))
    primary = [local_averages(ref, state) for ref, state in zip(refs, states)]
    np.testing.assert_allclose([(value.a, value.b, value.c) for value in primary],
                               reference_matrix - initial[:, :, 2], rtol=0, atol=GEOMETRY_ATOL)
    for i, value in enumerate(primary):
        outputs = evaluate_local_outputs(s[i], sample=samples[i], averages=value, params=params)
        assert outputs.lambda_2 == pytest.approx(value.a / value.b, rel=0, abs=GEOMETRY_ATOL)

    expected = initial.copy()
    L_comm = np.array([[1.0, -1.0], [-1.0, 1.0]])
    for k in (12, 13, 14):
        step = PIIteration(KEY, k)
        packets = [make_consensus_message(i, references=ref, consensus=state, iteration=step)
                   for i, ref, state in zip(ids, refs, states)]
        states = [consensus_candidate(state, references=ref, geometry=sample.geometry,
                                      messages=(packets[1 - i],), expected=step, params=params.pi)
                  for i, (state, ref, sample) in enumerate(zip(states, refs, samples))]

        p, p_prev, q, q_prev = np.moveaxis(expected, 2, 0)
        consensus_output = reference_matrix - q
        expected_p = 1.81 * p - 0.81 * p_prev + 0.008 * (L_comm @ consensus_output)
        expected_q = 1.8 * q - 0.81 * q_prev + 0.05 * (L_comm @ (consensus_output + p))
        expected = np.stack((expected_p, p, expected_q, q), axis=2)
        observed = [[(h.p, h.p_prev, h.q, h.q_prev) for h in (state.a, state.b, state.c)] for state in states]
        np.testing.assert_allclose(observed, expected, rtol=0, atol=GEOMETRY_ATOL)

    block_end = [local_averages(ref, state) for ref, state in zip(refs, states)]
    assert block_end != primary
    expected_end = reference_matrix - expected[:, :, 2]
    np.testing.assert_allclose([(value.a, value.b, value.c) for value in block_end], expected_end,
                               rtol=0, atol=GEOMETRY_ATOL)
    a, b, c = expected_end.T
    # Compute the estimate of the projected M action in its unexpanded form.
    ms = s - 0.25 * ell - c
    projected_ms = ms - (1.0 - (0.25 * a + c * c) / b) * s
    expected_euler = s + 0.004 * (100.0 * projected_ms + 40.0 * (1.0 - b) * s)
    candidates = [euler_candidate(value, eigenvector_rhs(value, references=ref, block_end=end, params=params),
                                  delta_e=0.004)
                  for value, ref, end in zip(s, refs, block_end)]
    np.testing.assert_allclose(candidates, expected_euler, rtol=0, atol=GEOMETRY_ATOL)
