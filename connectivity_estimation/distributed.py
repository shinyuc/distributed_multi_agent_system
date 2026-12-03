"""Neighbor-local eigenpair and gradient estimation for one agent."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from numbers import Integral, Real
from typing import Literal, TypeVar

from numpy.random import Generator

from connectivity_estimation.errors import EstimatorStepError, StepErrorCode
from connectivity_estimation.geometry import (
    AgentId,
    GraphParameters,
    Vector2,
    connectivity_weight,
    connectivity_weight_derivative,
    is_communication_neighbor,
)
from connectivity_estimation.pi_consensus import (
    PIMessage,
    PIParameters,
    PIState,
    WeightedPIMessage,
    pi_candidate,
    pi_output,
    zero_pi_state,
)

Stage = Literal["consensus_warmup", "coupled_warmup", "normal"]
OutputQuantity = Literal["lambda_2", "v2_component", "gradient"]


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _agent_count(n_agents: int) -> int:
    if not _is_integer(n_agents) or n_agents < 2:
        raise ValueError("n_agents must be an integer greater than or equal to two.")
    return int(n_agents)


@dataclass(frozen=True)
class EstimatorParameters:
    graph: GraphParameters
    n_agents: int
    pi: PIParameters = PIParameters()
    kappa: float | None = None
    k_e: float = 100.0
    gamma_e: float = 40.0
    b_min: float = 1e-6

    def __post_init__(self) -> None:
        count = _agent_count(self.n_agents)
        if self.kappa is not None and not 0.0 < self.kappa < 1.0 / (2 * (count - 1)):
            raise ValueError("Custom kappa must satisfy 0 < kappa < 1/(2(N-1)).")
        if not all(isfinite(value) and value > 0.0 for value in (self.k_e, self.gamma_e, self.b_min)):
            raise ValueError("k_e, gamma_e, and b_min must be finite and positive.")


@dataclass(frozen=True)
class InitializationParameters:
    amplitude_min: float = 0.75
    amplitude_max: float = 1.25

    def __post_init__(self) -> None:
        if not (0.0 < self.amplitude_min < self.amplitude_max and isfinite(self.amplitude_max)):
            raise ValueError("Initialization amplitudes must be finite and satisfy 0 < min < max.")


@dataclass(frozen=True)
class ConsensusStates:
    a: PIState
    b: PIState
    c: PIState


@dataclass(frozen=True)
class AgentEstimatorState:
    s: float
    consensus: ConsensusStates


@dataclass(frozen=True)
class NeighborGeometry:
    agent_id: AgentId
    displacement: Vector2


@dataclass(frozen=True)
class AgentNeighborhood:
    agent_id: AgentId
    neighbors: tuple[NeighborGeometry, ...]


@dataclass(frozen=True)
class SampleKey:
    stage: Stage
    eigen_index: int | None
    sample_time: float

    def __post_init__(self) -> None:
        if self.stage not in ("consensus_warmup", "coupled_warmup", "normal"):
            raise ValueError("Unknown estimator stage.")
        if (isinstance(self.sample_time, bool) or not isinstance(self.sample_time, Real)
                or not isfinite(self.sample_time) or self.sample_time < 0.0):
            raise ValueError("Sample time must be finite and nonnegative.")
        if self.stage == "consensus_warmup":
            if self.eigen_index is not None:
                raise ValueError("Consensus warm-up has no eigen index.")
        elif self.eigen_index is None or not _is_integer(self.eigen_index) or self.eigen_index < 0:
            raise ValueError("Eigen index must be a nonnegative integer.")


@dataclass(frozen=True)
class PIIteration:
    sample: SampleKey
    consensus_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.sample, SampleKey):
            raise ValueError("PI iteration must refer to a SampleKey.")
        if not _is_integer(self.consensus_index) or self.consensus_index < 0:
            raise ValueError("PI index must be a nonnegative integer.")


@dataclass(frozen=True)
class EigenvectorMessage:
    sender_id: AgentId
    sample: SampleKey
    s: float


@dataclass(frozen=True)
class ConsensusMessage:
    sender_id: AgentId
    iteration: PIIteration
    a: PIMessage
    b: PIMessage
    c: PIMessage


@dataclass(frozen=True)
class LocalSample:
    key: SampleKey
    geometry: AgentNeighborhood
    eigenvector_messages: tuple[EigenvectorMessage, ...]


@dataclass(frozen=True)
class ReferenceSignals:
    laplacian_action: float
    a: float
    b: float
    c: float


@dataclass(frozen=True)
class LocalAverages:
    a: float
    b: float
    c: float


@dataclass(frozen=True)
class OutputIssue:
    quantity: OutputQuantity
    code: StepErrorCode
    detail: str


@dataclass(frozen=True)
class LocalOutputs:
    lambda_2: float | None
    v2_component: float | None
    gradient: Vector2 | None
    issues: tuple[OutputIssue, ...] = ()


_Message = TypeVar("_Message", EigenvectorMessage, ConsensusMessage)


def _match_messages(
    geometry: AgentNeighborhood,
    messages: Sequence[_Message],
    expected: SampleKey | PIIteration,
    stamp: Callable[[_Message], SampleKey | PIIteration],
) -> tuple[tuple[NeighborGeometry, _Message], ...]:
    if not _is_integer(geometry.agent_id):
        raise EstimatorStepError("invalid_geometry", "agent_id", "The receiving agent ID must be an integer.")

    neighbors: dict[AgentId, NeighborGeometry] = {}
    for neighbor in geometry.neighbors:
        peer = neighbor.agent_id
        if not _is_integer(peer) or peer == geometry.agent_id or peer in neighbors:
            raise EstimatorStepError("invalid_geometry", "neighbor_id", f"Invalid or duplicate neighbor ID {peer!r}.")
        try:
            dx, dy = neighbor.displacement
        except (TypeError, ValueError) as exc:
            raise EstimatorStepError("invalid_geometry", "displacement", f"Neighbor {peer} needs two coordinates.") from exc
        if not all(isinstance(value, Real) and isfinite(value) for value in (dx, dy)):
            raise EstimatorStepError("invalid_geometry", "displacement", f"Neighbor {peer} has invalid coordinates.")
        neighbors[peer] = neighbor

    received: dict[AgentId, _Message] = {}
    for message in messages:
        sender = message.sender_id
        if not _is_integer(sender) or sender not in neighbors:
            raise EstimatorStepError("unexpected_neighbor", "sender_id", f"Unexpected sender {sender!r}.")
        if sender in received:
            raise EstimatorStepError("duplicate_message", "sender_id", f"Duplicate message from neighbor {sender}.")
        if stamp(message) != expected:
            raise EstimatorStepError("invalid_stamp", "message_stamp", f"Stamp mismatch from neighbor {sender}.")
        received[sender] = message

    missing = neighbors.keys() - received.keys()
    if missing:
        raise EstimatorStepError("missing_message", "sender_id", f"Missing messages from neighbors {sorted(missing)}.")
    return tuple((neighbors[peer], received[peer]) for peer in sorted(neighbors))


def _finite(value: float, quantity: str) -> float:
    if not isfinite(value):
        raise EstimatorStepError("nonfinite", quantity, f"{quantity} must be finite.", value=value)
    return float(value)


def _finite_sum(terms: list[float], quantity: str) -> float:
    try:
        total = fsum(terms)
    except OverflowError as exc:
        raise EstimatorStepError("nonfinite", quantity, f"{quantity} overflowed.") from exc
    return _finite(total, quantity)


def _eigenvector_neighbors(sample: LocalSample, graph: GraphParameters) -> tuple[tuple[NeighborGeometry, float], ...]:
    pairs = _match_messages(sample.geometry, sample.eigenvector_messages, sample.key, lambda message: message.sample)
    neighbors = []
    for geometry, message in pairs:
        if not is_communication_neighbor(geometry.displacement, graph):
            raise EstimatorStepError(
                "invalid_geometry", "displacement", f"Neighbor {geometry.agent_id} is outside the communication cutoff.",
            )
        neighbors.append((geometry, _finite(message.s, f"neighbor {geometry.agent_id} s")))
    return tuple(neighbors)


def initialize_agent(rng: Generator, *, params: InitializationParameters) -> AgentEstimatorState:
    """Draw a signed uniform local state and start three zero PI histories."""
    sign = 1.0 if rng.integers(2) else -1.0
    magnitude = rng.uniform(params.amplitude_min, params.amplitude_max)
    s = _finite(sign * magnitude, "initial s")
    return AgentEstimatorState(s, ConsensusStates(zero_pi_state(), zero_pi_state(), zero_pi_state()))


def local_references(s: float, *, sample: LocalSample, graph: GraphParameters) -> ReferenceSignals:
    """Evaluate the weighted Laplacian action and the three held references."""
    s = _finite(s, "s")
    terms = []
    for geometry, neighbor_s in _eigenvector_neighbors(sample, graph):
        weight = _finite(connectivity_weight(geometry.displacement, graph), "connectivity weight")
        if weight > 0.0:
            terms.append(_finite(weight * (s - neighbor_s), "weighted Laplacian term"))
    action = _finite_sum(terms, "weighted Laplacian action")
    return ReferenceSignals(action, _finite(s * action, "r_a"), _finite(s * s, "r_b"), s)


def local_averages(references: ReferenceSignals, consensus: ConsensusStates) -> LocalAverages:
    """Read the three PI outputs at the supplied iteration."""
    return LocalAverages(
        pi_output(references.a, consensus.a),
        pi_output(references.b, consensus.b),
        pi_output(references.c, consensus.c),
    )


def make_consensus_message(
    sender_id: AgentId,
    *,
    references: ReferenceSignals,
    consensus: ConsensusStates,
    iteration: PIIteration,
) -> ConsensusMessage:
    """Package local PI outputs and p states for one stamped exchange."""
    if not _is_integer(sender_id):
        raise EstimatorStepError("invalid_geometry", "sender_id", "The sending agent ID must be an integer.")
    averages = local_averages(references, consensus)
    return ConsensusMessage(
        sender_id, iteration,
        PIMessage(averages.a, _finite(consensus.a.p, "p_a")),
        PIMessage(averages.b, _finite(consensus.b.p, "p_b")),
        PIMessage(averages.c, _finite(consensus.c.p, "p_c")),
    )


def consensus_candidate(
    consensus: ConsensusStates,
    *,
    references: ReferenceSignals,
    geometry: AgentNeighborhood,
    messages: Sequence[ConsensusMessage],
    expected: PIIteration,
    params: PIParameters,
) -> ConsensusStates:
    """Stage three PI updates on links already validated by the scheduler."""
    pairs = _match_messages(geometry, messages, expected, lambda message: message.iteration)
    return ConsensusStates(
        a=pi_candidate(consensus.a, reference=references.a, params=params,
                       neighbors=tuple(WeightedPIMessage(1.0, message.a) for _, message in pairs)),
        b=pi_candidate(consensus.b, reference=references.b, params=params,
                       neighbors=tuple(WeightedPIMessage(1.0, message.b) for _, message in pairs)),
        c=pi_candidate(consensus.c, reference=references.c, params=params,
                       neighbors=tuple(WeightedPIMessage(1.0, message.c) for _, message in pairs)),
    )


def estimate_eigenvalue(averages: LocalAverages, *, b_min: float) -> float:
    """Return the local Rayleigh quotient when its denominator is valid."""
    if not isfinite(b_min) or b_min <= 0.0:
        raise ValueError("b_min must be finite and positive.")
    denominator = _finite(averages.b, "b_hat")
    if denominator <= b_min:
        raise EstimatorStepError(
            "invalid_denominator", "b_hat", "The local b estimate must exceed b_min.", value=denominator,
        )
    numerator = _finite(averages.a, "a_hat")
    return _finite(numerator / denominator, "lambda_2")


def normalize_eigenvector_component(s: float, *, n_agents: int) -> float:
    """Apply the fixed normalization using only the known population size."""
    return _finite(s, "s") / sqrt(_agent_count(n_agents))


def _gradient(
    s: float, neighbors: tuple[tuple[NeighborGeometry, float], ...], params: EstimatorParameters,
) -> Vector2:
    s = _finite(s, "s")
    x_terms: list[float] = []
    y_terms: list[float] = []
    for geometry, neighbor_s in neighbors:
        # The derivative helper applies geometric support even when alpha
        # rounds to zero just inside the conservative cutoff.
        dx, dy = connectivity_weight_derivative(geometry.displacement, params.graph)
        if dx == dy == 0.0:
            continue
        difference = s - neighbor_s
        squared = _finite(difference * difference, "squared eigenvector difference")
        x_terms.append(_finite(squared * dx, "gradient x term"))
        y_terms.append(_finite(squared * dy, "gradient y term"))
    count = int(params.n_agents)
    return _finite_sum(x_terms, "gradient x") / count, _finite_sum(y_terms, "gradient y") / count


def estimate_gradient(s: float, *, sample: LocalSample, params: EstimatorParameters) -> Vector2:
    """Estimate the gradient row from same-sample edge derivatives and s differences."""
    return _gradient(s, _eigenvector_neighbors(sample, params.graph), params)


def evaluate_local_outputs(
    s: float,
    *,
    sample: LocalSample,
    averages: LocalAverages,
    params: EstimatorParameters,
) -> LocalOutputs:
    """Evaluate one sample, retaining quantities that are individually valid."""
    neighbors = _eigenvector_neighbors(sample, params.graph)
    issues: list[OutputIssue] = []

    try:
        lambda_2 = estimate_eigenvalue(averages, b_min=params.b_min)
    except EstimatorStepError as exc:
        lambda_2 = None
        issues.append(OutputIssue("lambda_2", exc.code, str(exc)))

    try:
        v2_component = normalize_eigenvector_component(s, n_agents=params.n_agents)
    except EstimatorStepError as exc:
        v2_component = None
        issues.append(OutputIssue("v2_component", exc.code, str(exc)))

    try:
        gradient = _gradient(s, neighbors, params)
    except EstimatorStepError as exc:
        gradient = None
        issues.append(OutputIssue("gradient", exc.code, str(exc)))

    return LocalOutputs(lambda_2, v2_component, gradient, tuple(issues))


def eigenvector_rhs(
    s: float,
    *,
    references: ReferenceSignals,
    block_end: LocalAverages,
    params: EstimatorParameters,
) -> float:
    """Evaluate the Malli Eq. (5) expansion using the block-end PI outputs."""
    s = _finite(s, "s")
    if _finite(references.c, "r_c") != s:
        raise ValueError("The held reference r_c must equal the committed eigenvector state.")
    action = _finite(references.laplacian_action, "weighted Laplacian action")
    rayleigh = estimate_eigenvalue(block_end, b_min=params.b_min)
    b = float(block_end.b)  # Validated before either ratio by estimate_eigenvalue.
    c = _finite(block_end.c, "c_hat")
    c_squared = _finite(c * c, "c_hat squared")
    mean_projection = _finite(c_squared / b, "mean projection ratio")
    kappa = 1.0 / (2 * int(params.n_agents)) if params.kappa is None else float(params.kappa)
    k_e = float(params.k_e)
    gamma_e = float(params.gamma_e)
    spectral_gain = kappa * k_e
    derivative = (
        -spectral_gain * action
        + spectral_gain * rayleigh * s
        - k_e * c
        + k_e * mean_projection * s
        + gamma_e * (1.0 - b) * s
    )
    return _finite(derivative, "eigenvector derivative")


def euler_candidate(s: float, derivative: float, *, delta_e: float) -> float:
    """Return a finite forward Euler candidate from the committed scalar."""
    if not isfinite(delta_e) or delta_e <= 0.0:
        raise ValueError("delta_e must be finite and positive.")
    s = _finite(s, "s")
    derivative = _finite(derivative, "eigenvector derivative")
    return _finite(s + float(delta_e) * derivative, "eigenvector candidate")
