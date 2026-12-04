"""Simple simulation loop for multi-agent dynamics."""

from __future__ import annotations

import copy
import traceback
from dataclasses import asdict, dataclass, field, replace
from math import isfinite, sqrt
from time import perf_counter
from typing import Any

from controller.base_controller import Controller
from controller.centralized_controller import CentralizedQPInfeasibleError
from controller.centralized_exact_controller import CentralizedExactController
from controller.centralized_exact_qp import (
    ACCEPTANCE_TOLERANCE, ACTUATOR_RESERVE, CONNECTIVITY_RESERVE_PER_AGENT, INITIAL_TOLERANCE,
    OBSTACLE_SCALED_RESERVE, RETRY_TOLERANCE,
)
from controller.distributed_controller import DistributedController, LocalQPInfeasibleError, robust_qp_failure_kind
from controller.fast_dynamics import alpha_ij_connectivity, connectivity_sigma, update_fast_state
from controller.robust_connectivity import aggregate_connectivity_multiplier
from connectivity_estimation.geometry import GraphParameters
from connectivity_estimation.scheduler import EstimatorRuntimeError
from diagnostics.centralized_exact_stream import FORMAT, VERSION, CentralizedExactTraceWriter
from diagnostics.robust_stream import RobustTraceWriter
from models.agent import AgentState, Vector2
from models.environment import Environment
from models.fast_state import FastState, init_fast_state_complete_graph
from simulation.robust_runtime import (
    RobustRunDiagnostics, RobustRuntime, allocation_batch, local_views,
    neighborhood_weights, validate_allocations,
)
import numpy as np


TERMINATION_REASONS = (
    "completed",               # every configured step was applied
    "local_qp_failure",        # >= 1 local QP solve failed (see local_qp_failure_kind)
    "centralized_qp_failure",  # the joint QP failed (centralized mode)
    "numerical_guard",         # fast-state explosion guard tripped
    "exception",               # any other unexpected exception
    "spectral_reference_failure",
    "original_qp_infeasible",
    "reserve_induced_qp_infeasibility",
    "qp_infeasibility_unresolved",
    "qp_solver_failure",
    "numerical_solution_rejection",
)
SOLVER_INFEASIBLE_STATUSES = {"infeasible", "infeasible_inaccurate"}


class NumericalGuardError(RuntimeError):
    """Raised by the fast-state explosion guard (a RuntimeError, as before)."""


def _solver_status_from_reason(reason: object) -> str:
    """Recover the raw solver status from the controller's failure reason string."""
    text = str(reason)
    if text.startswith("solver status="):
        return text[len("solver status="):]
    if text.startswith("exception"):
        return "exception"
    return "other"


@dataclass
class SimulationResult:
    """Container for trajectories and safety-related metric time-series."""

    trajectories: list[list[Vector2]]
    min_obstacle_clearance: list[float | None]
    min_inter_agent_distance: list[float | None]
    first_target_entry_step: dict[int, int | None]
    control_history: dict[int, list[Vector2]]
    fast_w_norm: dict[int, list[float]]
    fast_z_c: dict[int, list[float]]
    fast_z_clf: dict[int, list[float]]
    fast_y_c: dict[int, list[float]]
    fast_y_clf: dict[int, list[float]]
    fast_max_abs_z_pair_self: dict[int, list[float]]
    fast_max_abs_y_pair_self: dict[int, list[float]]
    lambda2_comm: list[float]
    lambda2_cons: list[float]
    stopped_early: bool
    infeasible_step: int | None
    infeasible_agent_id: int | None
    infeasible_diagnostics: dict[str, object] | None
    # All agents whose local QP failed at infeasible_step (all agents are solved
    # before the simulation stops).
    infeasible_agent_ids: list[int] = field(default_factory=list)
    # Termination bookkeeping. control_history holds applied inputs only; inputs
    # computed at the terminating step but never applied are in unapplied_controls.
    termination_reason: str = "completed"
    termination_step: int | None = None
    steps_configured: int = 0
    steps_completed: int = 0
    local_qp_failure_kind: str | None = None
    qp_failures: list[dict[str, Any]] = field(default_factory=list)
    qp_failure_diagnostics: dict[int, dict[str, object]] = field(default_factory=dict)
    unapplied_controls: dict[int, Vector2] = field(default_factory=dict)
    termination_exception: dict[str, str] | None = None
    robust_diagnostics: RobustRunDiagnostics | None = None

    @property
    def horizon_completed(self) -> bool:
        return self.termination_reason == "completed" and self.steps_completed == self.steps_configured


class Simulator:
    """Discrete-time simulator for a fixed environment and controller."""

    def __init__(
        self,
        env: Environment,
        controller: Controller,
        dt: float,
        steps: int,
        fast_tau: float = 0.1,
        fast_substeps: int = 1,
        fast_xi: float = 1.0,
        fast_d_c: float = 2.0,
        fast_target_center: Vector2 | None = None,
        fast_sigma: list[list[float]] | None = None,
        fast_epsilon: float = 0.01,
        fast_gamma_1: float = 1.0,
        fast_d_0: float = 0.35,
        fast_eta: float = 0.1,
        fast_epsilon_c: float = 0.5,
        fast_lambda_2: float = 0.0,
        fast_v2: list[float] | None = None,
        estimator_seed: int = 0,
    ):
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}.")
        if steps <= 0:
            raise ValueError(f"steps must be > 0, got {steps}.")
        if fast_tau <= 0:
            raise ValueError(f"fast_tau must be > 0, got {fast_tau}.")
        if isinstance(fast_substeps, bool) or not isinstance(fast_substeps, int) or fast_substeps < 1:
            raise ValueError(f"fast_substeps must be an integer >= 1, got {fast_substeps!r}.")
        if fast_xi < 0:
            raise ValueError(f"fast_xi must be >= 0, got {fast_xi}.")
        if fast_d_c <= 0:
            raise ValueError(f"fast_d_c must be > 0, got {fast_d_c}.")
        if fast_target_center is None:
            fast_target_center = env.target.center
        if fast_sigma is None:
            exact_target = env.target.Sigma if isinstance(controller, CentralizedExactController) else None
            fast_sigma = exact_target if exact_target is not None else [[1.0, 0.0], [0.0, 1.0]]
        if (
            len(fast_sigma) != 2
            or any(len(row) != 2 for row in fast_sigma)
        ):
            raise ValueError("fast_sigma must be a 2x2 matrix.")
        if fast_epsilon <= 0:
            raise ValueError(f"fast_epsilon must be > 0, got {fast_epsilon}.")
        if fast_gamma_1 <= 0:
            raise ValueError(f"fast_gamma_1 must be > 0, got {fast_gamma_1}.")
        if fast_d_0 <= 0:
            raise ValueError(f"fast_d_0 must be > 0, got {fast_d_0}.")
        if fast_eta < 0:
            raise ValueError(f"fast_eta must be >= 0, got {fast_eta}.")
        if fast_epsilon_c <= 0:
            raise ValueError(f"fast_epsilon_c must be > 0, got {fast_epsilon_c}.")
        if fast_epsilon_c >= fast_d_c:
            raise ValueError("fast_epsilon_c must satisfy fast_epsilon_c < fast_d_c.")
        if fast_v2 is not None and len(fast_v2) != len(env.agents):
            raise ValueError(
                "fast_v2 must have one scalar per agent: "
                f"len(fast_v2)={len(fast_v2)} != num_agents={len(env.agents)}"
            )

        self.env = env
        self.agents: list[AgentState] = env.agents
        self.fast_states: dict[int, FastState] = (
            {} if isinstance(controller, CentralizedExactController) else self.initialize_fast_states()
        )
        self.controller = controller
        self.dt = dt
        self.steps = steps
        self.fast_tau = fast_tau
        self.fast_substeps = fast_substeps
        self.fast_xi = fast_xi
        self.fast_d_c = fast_d_c
        self.fast_target_center = fast_target_center
        self.fast_sigma = fast_sigma
        self.fast_epsilon = fast_epsilon
        self.fast_gamma_1 = fast_gamma_1
        self.fast_d_0 = fast_d_0
        self.fast_eta = fast_eta
        self.fast_epsilon_c = fast_epsilon_c
        self.fast_lambda_2 = fast_lambda_2
        self.fast_v2 = fast_v2
        self.fast_v2_map: dict[int, float] | None = None
        if fast_v2 is not None and not isinstance(controller, CentralizedExactController):
            self.fast_v2_map = {agent.agent_id: float(fast_v2[agent.agent_id]) for agent in env.agents}
        self._robust_runtime: RobustRuntime | None = None
        self._robust_has_run = False
        config = getattr(controller, "config", None)
        settings = getattr(config, "robust_connectivity", None)
        if settings is not None and settings.enabled:
            if not isinstance(controller, DistributedController):
                raise ValueError("Robust simulation requires the distributed controller.")
            if any(
                self.fast_states[a.agent_id] != init_fast_state_complete_graph(
                    a.agent_id, len(self.agents), len(env.obstacles)
                )
                for a in self.agents
            ):
                raise ValueError("Robust simulation starts from zero fast states. Legacy warm starts are unsupported.")
            self._robust_runtime = RobustRuntime(
                settings, connectivity=config.enable_connectivity_constraint, dt=dt, steps=steps,
                n_agents=len(self.agents), graph=GraphParameters(fast_d_c, fast_epsilon_c),
                seed=estimator_seed, eta=fast_eta,
            )

    def initialize_fast_states(self) -> dict[int, FastState]:
        """Initialize one FastState per agent using a complete graph."""
        n_agents = len(self.agents)
        n_obstacles = len(self.env.obstacles)
        return {
            agent.agent_id: init_fast_state_complete_graph(
                agent.agent_id,
                n_agents,
                n_obstacles,
            )
            for agent in self.agents
        }

    def get_fast_state(self, agent_id: int) -> FastState:
        """Return fast state for the requested agent_id."""
        try:
            return self.fast_states[agent_id]
        except KeyError as exc:
            raise KeyError(f"No fast state found for agent_id={agent_id}.") from exc

    def _agent_state_map(self) -> dict[int, AgentState]:
        return {agent.agent_id: agent for agent in self.agents}

    def _compute_connectivity_runtime_spectrum(
        self,
        all_agent_states: dict[int, AgentState],
    ) -> tuple[np.ndarray, np.ndarray, float, dict[int, float]]:
        """Compute connectivity adjacency/Laplacian and runtime lambda_2, v2."""
        agent_ids = [agent.agent_id for agent in self.agents]
        n_agents = len(agent_ids)
        adjacency = np.zeros((n_agents, n_agents), dtype=float)
        sigma_conn = connectivity_sigma(d_c=self.fast_d_c, epsilon_c=self.fast_epsilon_c)
        for a in range(n_agents):
            i = agent_ids[a]
            x_i = all_agent_states[i].position
            for b in range(a + 1, n_agents):
                j = agent_ids[b]
                x_j = all_agent_states[j].position
                weight = alpha_ij_connectivity(
                    x_i=x_i,
                    x_j=x_j,
                    d_c=self.fast_d_c,
                    epsilon_c=self.fast_epsilon_c,
                    sigma=sigma_conn,
                )
                adjacency[a, b] = weight
                adjacency[b, a] = weight

        laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        eigvals, eigvecs = np.linalg.eigh(laplacian)
        if n_agents >= 2:
            lambda_2 = float(eigvals[1])
            v2_vec = eigvecs[:, 1].copy()
        else:
            lambda_2 = 0.0
            v2_vec = np.ones((1,), dtype=float)

        for idx in range(v2_vec.shape[0]):
            if abs(float(v2_vec[idx])) > 1e-12:
                if v2_vec[idx] < 0.0:
                    v2_vec = -v2_vec
                break

        v2_map = {agent_ids[idx]: float(v2_vec[idx]) for idx in range(n_agents)}
        return adjacency, laplacian, lambda_2, v2_map

    def _check_fast_state_explosion(
        self,
        step_idx: int,
        agent_id: int,
        state: FastState,
        threshold: float = 1e6,
    ) -> None:
        def _raise(var_name: str, value: float) -> None:
            print(f"[NUMERICAL_GUARD] step={step_idx} agent={agent_id} variable={var_name} value={value}")
            raise NumericalGuardError(
                f"Numerical explosion detected at step={step_idx}, agent={agent_id}, "
                f"variable={var_name}, value={value}, threshold={threshold}"
            )

        wx, wy = state.w
        w_norm = sqrt(wx * wx + wy * wy)
        if abs(w_norm) > threshold:
            _raise("w_norm", w_norm)
        if abs(state.z_c) > threshold:
            _raise("z_c", state.z_c)
        if abs(state.z_clf) > threshold:
            _raise("z_clf", state.z_clf)
        if abs(state.y_c) > threshold:
            _raise("y_c", state.y_c)
        if abs(state.y_clf) > threshold:
            _raise("y_clf", state.y_clf)

        for j, edge in state.z_pair.items():
            if abs(edge.self_component) > threshold:
                _raise(f"z_pair[{j}].self_component", edge.self_component)
            if abs(edge.neighbor_component) > threshold:
                _raise(f"z_pair[{j}].neighbor_component", edge.neighbor_component)
        for j, edge in state.y_pair.items():
            if abs(edge.self_component) > threshold:
                _raise(f"y_pair[{j}].self_component", edge.self_component)
            if abs(edge.neighbor_component) > threshold:
                _raise(f"y_pair[{j}].neighbor_component", edge.neighbor_component)

    def _is_in_target_region(self, position: Vector2) -> bool:
        dx = position[0] - self.fast_target_center[0]
        dy = position[1] - self.fast_target_center[1]
        sigma = self.fast_sigma
        sigma_dx0 = sigma[0][0] * dx + sigma[0][1] * dy
        sigma_dx1 = sigma[1][0] * dx + sigma[1][1] * dy
        value = dx * sigma_dx0 + dy * sigma_dx1
        return value <= 1.0

    def _update_first_target_entry(
        self,
        first_entry: dict[int, int | None],
        step_idx: int,
    ) -> None:
        for agent in self.agents:
            i = agent.agent_id
            if first_entry[i] is None and self._is_in_target_region(agent.position):
                first_entry[i] = step_idx

    def _compute_target_phi(self, position: Vector2) -> float:
        dx = position[0] - self.fast_target_center[0]
        dy = position[1] - self.fast_target_center[1]
        sigma = self.fast_sigma
        sigma_dx0 = sigma[0][0] * dx + sigma[0][1] * dy
        sigma_dx1 = sigma[1][0] * dx + sigma[1][1] * dy
        return dx * sigma_dx0 + dy * sigma_dx1 - 1.0

    def _debug_print_target_phi(self, step_idx: int) -> None:
        phi_values: list[float] = []
        for agent in self.agents:
            phi_i = self._compute_target_phi(agent.position)
            phi_values.append(phi_i)
            print(f"[DEBUG target metric] step={step_idx}, agent={agent.agent_id}, phi={phi_i:.6f}")
        summary = ", ".join(f"{v:.6f}" for v in phi_values)
        print(f"[DEBUG target summary] step={step_idx}, phi=[{summary}]")

    def _init_control_history(self) -> dict[int, list[Vector2]]:
        return {agent.agent_id: [] for agent in self.agents}

    def _init_fast_history(self) -> dict[str, dict[int, list[float]]]:
        agent_ids = [agent.agent_id for agent in self.agents]
        keys = [
            "w_norm",
            "z_c",
            "z_clf",
            "y_c",
            "y_clf",
            "max_abs_z_pair_self",
            "max_abs_y_pair_self",
        ]
        return {k: {i: [] for i in agent_ids} for k in keys}

    def _record_fast_history_snapshot(self, history: dict[str, dict[int, list[float]]]) -> None:
        for agent in self.agents:
            i = agent.agent_id
            state = self.fast_states[i]
            wx, wy = state.w
            history["w_norm"][i].append(sqrt(wx * wx + wy * wy))
            history["z_c"][i].append(state.z_c)
            history["z_clf"][i].append(state.z_clf)
            history["y_c"][i].append(state.y_c)
            history["y_clf"][i].append(state.y_clf)
            max_abs_z = max((abs(edge.self_component) for edge in state.z_pair.values()), default=0.0)
            max_abs_y = max((abs(edge.self_component) for edge in state.y_pair.values()), default=0.0)
            history["max_abs_z_pair_self"][i].append(max_abs_z)
            history["max_abs_y_pair_self"][i].append(max_abs_y)

    def _min_obstacle_clearance(self, positions: list[Vector2]) -> float | None:
        if not self.env.obstacles:
            return None
        min_clearance = float("inf")
        for x, y in positions:
            for obs in self.env.obstacles:
                cx, cy = obs.center
                clearance = sqrt((x - cx) ** 2 + (y - cy) ** 2) - obs.radius
                if clearance < min_clearance:
                    min_clearance = clearance
        return min_clearance

    def _min_inter_agent_distance(self, positions: list[Vector2]) -> float | None:
        if len(positions) < 2:
            return None
        min_dist = float("inf")
        for i in range(len(positions)):
            xi, yi = positions[i]
            for j in range(i + 1, len(positions)):
                xj, yj = positions[j]
                d = sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
                if d < min_dist:
                    min_dist = d
        return min_dist

    def _evaluate_binary_connectivity(
        self,
        positions: list[Vector2],
    ) -> tuple[float, float]:
        """Evaluate lambda_2 for two binary graphs (communication and conservative)."""
        n_agents = len(positions)
        if n_agents < 2:
            return 0.0, 0.0

        adj_comm = np.zeros((n_agents, n_agents), dtype=float)
        adj_cons = np.zeros((n_agents, n_agents), dtype=float)
        d_cons = self.fast_d_c - self.fast_epsilon_c
        for i in range(n_agents):
            xi, yi = positions[i]
            for j in range(i + 1, n_agents):
                xj, yj = positions[j]
                dist = sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
                if dist < self.fast_d_c:
                    adj_comm[i, j] = 1.0
                    adj_comm[j, i] = 1.0
                if dist <= d_cons:
                    adj_cons[i, j] = 1.0
                    adj_cons[j, i] = 1.0

        def _lambda2_from_adj(adj: np.ndarray) -> float:
            lap = np.diag(adj.sum(axis=1)) - adj
            eigvals = np.linalg.eigvalsh(lap)
            return float(eigvals[1]) if eigvals.shape[0] >= 2 else 0.0

        return _lambda2_from_adj(adj_comm), _lambda2_from_adj(adj_cons)

    def _print_qp_failure_diagnostics(self, diagnostics: dict[str, object]) -> None:
        step = diagnostics.get("step_idx")
        agent_id = diagnostics.get("agent_id")
        print(f"[QP FAILURE] failed step={step}, agent={agent_id}")
        print(f"[QP FAILURE] solver_status={diagnostics.get('solver_status')}")
        positions = diagnostics.get("positions")
        if isinstance(positions, dict):
            print(f"[QP FAILURE] positions={positions}")
        pairwise_distances = diagnostics.get("pairwise_distances")
        if isinstance(pairwise_distances, list):
            print(f"[QP FAILURE] pairwise_distances={pairwise_distances}")
        print(f"[QP FAILURE] lambda2={diagnostics.get('lambda_2')}")
        print(f"[QP FAILURE] v2={diagnostics.get('v2')}")
        print(f"[QP FAILURE] decision_dim={diagnostics.get('decision_dim')}")
        constraint_counts = diagnostics.get("constraint_counts")
        if isinstance(constraint_counts, dict):
            print(f"[QP FAILURE] constraint_counts={constraint_counts}")
        print(f"[QP FAILURE] beta_i={diagnostics.get('beta_i')}")
        fast_states = diagnostics.get("fast_states")
        if isinstance(fast_states, dict):
            print(f"[QP FAILURE] fast_states={fast_states}")
        block_feasibility = diagnostics.get("block_feasibility")
        if isinstance(block_feasibility, dict):
            print(f"[QP FAILURE] block_feasibility={block_feasibility}")
        row_labels = diagnostics.get("row_labels")
        A = diagnostics.get("A")
        b = diagnostics.get("b")
        if isinstance(row_labels, list) and isinstance(A, list) and isinstance(b, list):
            for label, a_row, b_val in zip(row_labels, A, b):
                print(
                    f"[QP FAILURE ROW] label={label}, "
                    f"A={a_row}, b={b_val}"
                )
        row_decomposition = diagnostics.get("row_decomposition")
        if isinstance(row_decomposition, dict):
            pairwise = row_decomposition.get("pairwise")
            if isinstance(pairwise, list):
                for row in pairwise:
                    if not isinstance(row, dict):
                        continue
                    print(
                        "[QP FAILURE PAIRWISE] "
                        f"label={row.get('label')}, h_ij={row.get('h_ij')}, "
                        f"raw_mismatch={row.get('raw_mismatch')}, "
                        f"weighted_mismatch={row.get('weighted_mismatch')}, "
                        f"geometric_term={row.get('geometric_term')}, "
                        f"weighted_geometric={row.get('weighted_geometric_term')}, "
                        f"final_A={row.get('final_A')}, final_b={row.get('final_b')}, "
                        f"dominant={row.get('dominant_term')}"
                    )
            clf = row_decomposition.get("clf")
            if isinstance(clf, dict):
                print(
                    "[QP FAILURE CLF] "
                    f"label={clf.get('label')}, V_i={clf.get('V_i')}, h_i={clf.get('h_i')}, "
                    f"W_i={clf.get('W_i')}, gradient_term={clf.get('gradient_term_for_A')}, "
                    f"gamma3W={clf.get('gamma3W')}, coupling_sum={clf.get('coupling_sum')}, "
                    f"final_A={clf.get('final_A')}, final_b={clf.get('final_b')}, "
                    f"dominant={clf.get('dominant_term')}"
                )
                coupling_terms = clf.get("coupling_terms")
                if isinstance(coupling_terms, list):
                    for term in coupling_terms:
                        if not isinstance(term, dict):
                            continue
                        print(
                            "[QP FAILURE CLF TERM] "
                            f"neighbor={term.get('neighbor')}, h_ij={term.get('h_ij')}, "
                            f"h_i={term.get('h_i')}, h_j={term.get('h_j')}, "
                            f"raw_mismatch={term.get('raw_mismatch')}, "
                            f"weighted_term={term.get('weighted_term')}"
                        )
            connectivity = row_decomposition.get("connectivity")
            if isinstance(connectivity, dict):
                print(
                    "[QP FAILURE CONNECTIVITY] "
                    f"label={connectivity.get('label')}, beta_i={connectivity.get('beta_i')}, "
                    f"lambda2_over_N={connectivity.get('lambda2_over_N')}, "
                    f"eta_over_N={connectivity.get('eta_over_N')}, "
                    f"raw_connectivity_coupling_sum={connectivity.get('raw_connectivity_coupling_sum')}, "
                    f"alpha_connectivity={connectivity.get('alpha_connectivity')}, "
                    f"scaled_connectivity_coupling_sum={connectivity.get('scaled_connectivity_coupling_sum')}, "
                    f"final_A={connectivity.get('final_A')}, final_b={connectivity.get('final_b')}, "
                    f"dominant={connectivity.get('dominant_term')}"
                )
                conn_terms = connectivity.get("coupling_terms")
                if isinstance(conn_terms, list):
                    for term in conn_terms:
                        if not isinstance(term, dict):
                            continue
                        print(
                            "[QP FAILURE CONNECTIVITY TERM] "
                            f"neighbor={term.get('neighbor')}, h_ij={term.get('h_ij')}, "
                            f"raw_mismatch={term.get('raw_mismatch')}, "
                            f"weighted_term={term.get('weighted_term')}"
                        )

    def _run_robust(self, runtime: RobustRuntime) -> SimulationResult:
        """Stage complete network ticks, leaving estimator commits independent."""
        assert isinstance(self.controller, DistributedController)
        config = self.controller.config
        trajectories = [self.env.agent_positions()]
        control_history = self._init_control_history()
        fast_history = self._init_fast_history()
        self._record_fast_history_snapshot(fast_history)
        first_entry = {a.agent_id: None for a in self.agents}
        self._update_first_target_entry(first_entry, step_idx=0)
        stage = "estimator_warmup"
        tick = 0
        substep = None
        agent_id = None
        failure = None
        termination_exception = None
        controls: dict[int, Vector2] = {}
        qp_failures: dict[int, dict[str, object]] = {}
        record = None
        committed = False
        reason = "completed"
        common = dict(
            d_c=self.fast_d_c, gamma_1=self.fast_gamma_1, d_0=self.fast_d_0,
            target_center=self.fast_target_center, sigma=self.fast_sigma, epsilon=self.fast_epsilon,
            eta=self.fast_eta, epsilon_c=self.fast_epsilon_c, n_agents=len(self.agents),
        )
        try:
            runtime.initialize({a.agent_id: a.position for a in self.agents})
            for tick in range(self.steps):
                agent_id = substep = None
                controls = {}
                record = {
                    "tick": tick, "time_start": float(tick * runtime.plant_period),
                    "time_end": float((tick + 1) * runtime.plant_period), "committed": False,
                    "positions": {a.agent_id: a.position for a in self.agents}, "qp": {},
                }
                committed = False
                stage = "estimator_packet"
                estimates = runtime.estimates_for_tick(tick, record["positions"], record)
                stage = "allocation"
                weights = neighborhood_weights(record["positions"], runtime.graph)
                agents = self._agent_state_map()
                staged = copy.deepcopy(self.fast_states)
                record["connectivity_before"] = {
                    i: {"z_c": state.z_c, "multipliers": state.y_c_signs,
                        "aggregate": aggregate_connectivity_multiplier(state.y_c_signs)}
                    for i, state in staged.items()
                }
                allocations = {}
                if config.enable_connectivity_constraint:
                    epoch = (tick, 0)
                    allocations = allocation_batch(staged, weights, epoch)
                    mismatch, net, roundoff = validate_allocations(allocations, staged, weights, epoch)
                    record["allocation"] = {
                        "epoch": epoch, "weights": weights, "mismatch": mismatch,
                        "net": net, "roundoff": roundoff,
                    }
                stage = "local_qp"
                errors: list[LocalQPInfeasibleError] = []
                for agent_id in agents:
                    local_agents, local_states = local_views(agent_id, agents, staged, weights[agent_id])
                    local_env = Environment(list(local_agents.values()), self.env.obstacles, self.env.target)
                    diagnostic: dict[int, dict[str, Any]] = {}
                    try:
                        controls[agent_id] = self.controller.compute_control(
                            local_agents[agent_id], local_env, **common, step_idx=tick,
                            fast_state=local_states[agent_id], all_fast_states=local_states,
                            all_agent_states=local_agents, connectivity_estimate=estimates.get(agent_id),
                            connectivity_allocation=allocations.get(agent_id), robust_step_diagnostics=diagnostic,
                            retain_robust_debug_records=runtime.writer is None,
                        )
                    except LocalQPInfeasibleError as error:
                        errors.append(error)
                        qp_failures[agent_id] = error.diagnostics
                    finally:
                        if agent_id in diagnostic:
                            record["qp"][agent_id] = diagnostic[agent_id]
                if errors:
                    agent_id = errors[0].agent_id
                    raise errors[0]

                fast_dt = self.dt / self.fast_substeps
                for substep in range(self.fast_substeps):
                    stage = "fast_allocation"
                    agent_id = None
                    if config.enable_connectivity_constraint and substep:
                        epoch = (tick, substep)
                        allocations = allocation_batch(staged, weights, epoch)
                        validate_allocations(allocations, staged, weights, epoch)
                    stage = "fast_update"
                    candidates = {}
                    for agent_id in agents:
                        local_agents, local_states = local_views(agent_id, agents, staged, weights[agent_id])
                        candidate = update_fast_state(
                            state=local_states[agent_id], i=agent_id, step_idx=tick,
                            all_fast_states=local_states, all_agent_states=local_agents,
                            dt=fast_dt, tau=self.fast_tau, xi=self.fast_xi,
                            gamma_2=self.fast_gamma_1, gamma_3=config.clf_rate,
                            alpha_clf=config.alpha_clf, clf_coupling=config.clf_coupling,
                            x_i=local_agents[agent_id].position, u_i=controls[agent_id],
                            obstacles=self.env.obstacles, u_max=config.u_max, **common,
                            robust_connectivity=config.robust_connectivity,
                            enable_connectivity_constraint=config.enable_connectivity_constraint,
                            alpha_connectivity=config.alpha_connectivity,
                            connectivity_estimate=estimates.get(agent_id),
                            connectivity_allocation=allocations.get(agent_id),
                        )
                        self._validate_robust_fast_state(tick, agent_id, candidate)
                        candidates[agent_id] = candidate
                    staged = candidates

                stage = "plant_candidate"
                substep = None
                plant = {}
                for agent_id, agent in agents.items():
                    candidate = replace(agent)
                    candidate.euler_step(u_k=controls[agent_id], dt=self.dt)
                    if not all(isfinite(v) for v in (*candidate.position, *candidate.velocity)):
                        raise NumericalGuardError("Nonfinite plant candidate.")
                    plant[agent_id] = candidate

                record["connectivity_after"] = {
                    i: {"z_c": state.z_c, "multipliers": state.y_c_signs,
                        "aggregate": aggregate_connectivity_multiplier(state.y_c_signs)}
                    for i, state in staged.items()
                }
                # All computations that can reject this network tick have completed.
                for i, candidate in plant.items():
                    agents[i].position, agents[i].velocity = candidate.position, candidate.velocity
                    control_history[i].append(controls[i])
                self.fast_states = staged
                record["committed"] = True
                committed = True
                record["applied_controls"] = dict(controls)
                trajectories.append(self.env.agent_positions())
                stage = "post_commit_diagnostics"
                self._record_fast_history_snapshot(fast_history)
                self._update_first_target_entry(first_entry, step_idx=tick + 1)
                pending, record = record, None
                runtime.record_tick(pending)
        except Exception as exc:  # Preserve the accepted prefix and the failed attempt.
            reason = (
                "local_qp_failure" if isinstance(exc, LocalQPInfeasibleError) else
                "numerical_guard" if isinstance(exc, NumericalGuardError) else "exception"
            )
            failure = {
                "tick": tick, "stage": stage, "substep": substep,
                "agent_id": getattr(exc, "agent_id", agent_id),
                "code": getattr(exc, "code", reason), "message": str(exc),
            }
            if isinstance(exc, EstimatorRuntimeError):
                failure["estimator"] = asdict(exc.failure)
                failure["agent_id"] = exc.failure.agent_id
                failure["code"] = exc.failure.code
            if isinstance(exc, LocalQPInfeasibleError):
                failure["failure_kind"] = exc.diagnostics.get("failure_kind")
            if record is not None:
                record["failure"] = failure
                runtime.record_tick(record)
            if reason != "local_qp_failure":
                termination_exception = {
                    "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
                    "agents_state_advanced_at_step": str(len(self.agents) if committed else 0),
                }

        diagnostics = runtime.result()
        diagnostics.failure = failure
        if runtime.writer is not None:
            runtime.writer.finish({
                "status": "completed" if failure is None else "failed", "termination_reason": reason,
                "steps_completed": len(trajectories) - 1, "steps_configured": self.steps,
                "failure": failure, "qp_failure_diagnostics": qp_failures,
                "termination_exception": termination_exception, **diagnostics.estimator_summary(),
            })
        # Binary connectivity is a post-run diagnostic of the accepted plant prefix.
        binary = [self._evaluate_binary_connectivity(positions) for positions in trajectories]
        failures = []
        for i, info in qp_failures.items():
            status = info.get("solver_status")
            if isinstance(status, str) and status.startswith("solver status="):
                status = _solver_status_from_reason(status)
            failures.append({
                "agent_id": i, "step": tick, "solver_status": str(status),
                "solver_reason": str(info.get("solve_reason", status)),
                "failure_kind": info.get("failure_kind") or robust_qp_failure_kind(status),
            })
        kinds = {entry["failure_kind"] for entry in failures}
        return SimulationResult(
            trajectories=trajectories,
            min_obstacle_clearance=[self._min_obstacle_clearance(x) for x in trajectories],
            min_inter_agent_distance=[self._min_inter_agent_distance(x) for x in trajectories],
            first_target_entry_step=first_entry, control_history=control_history,
            **{f"fast_{key}": value for key, value in fast_history.items()},
            lambda2_comm=[pair[0] for pair in binary], lambda2_cons=[pair[1] for pair in binary],
            stopped_early=failure is not None, infeasible_step=tick if failures else None,
            infeasible_agent_id=failures[0]["agent_id"] if failures else None,
            infeasible_agent_ids=list(qp_failures),
            infeasible_diagnostics=next(iter(qp_failures.values()), None),
            termination_reason=reason, termination_step=tick if failure is not None else None,
            steps_configured=self.steps, steps_completed=len(trajectories) - 1,
            local_qp_failure_kind=next(iter(kinds)) if len(kinds) == 1 else "mixed" if kinds else None,
            qp_failures=failures, qp_failure_diagnostics=qp_failures,
            unapplied_controls=controls if failure is not None and not committed else {},
            termination_exception=termination_exception, robust_diagnostics=diagnostics,
        )

    def _validate_robust_fast_state(self, tick: int, agent_id: int, state: FastState) -> None:
        values = (
            *state.w, state.z_c, state.z_clf, state.y_c, state.y_clf,
            *state.y_c_signs, *state.y_u, *state.y_obs,
            *(value for pairs in (state.z_pair, state.y_pair) for edge in pairs.values()
              for value in (edge.self_component, edge.neighbor_component)),
        )
        if not all(isfinite(value) for value in values) or aggregate_connectivity_multiplier(state.y_c_signs) > 1e6:
            raise NumericalGuardError(f"Invalid robust fast state for agent {agent_id} at tick {tick}.")
        self._check_fast_state_explosion(tick, agent_id, state)

    def _run_centralized_exact(
        self, trace: CentralizedExactTraceWriter | None, provenance: dict[str, Any],
    ) -> SimulationResult:
        controller = self.controller
        assert isinstance(controller, CentralizedExactController)
        started = perf_counter()
        graph = GraphParameters(self.fast_d_c, self.fast_epsilon_c)
        agents = self._agent_state_map()
        if len(agents) != len(self.agents):
            raise ValueError("A centralized physical solve requires unique agent IDs.")
        controls_history = self._init_control_history()
        trajectories = [self.env.agent_positions()]
        min_distances = [self._min_inter_agent_distance(trajectories[0])]
        min_clearances = [self._min_obstacle_clearance(trajectories[0])]
        entries = {i: None for i in agents}
        self._update_first_target_entry(entries, 0)
        if trace is not None:
            trace.write("header", {
                "format": FORMAT, "version": VERSION, "method": "centralized_exact",
                "agent_ids": sorted(agents), "dt": self.dt, "steps_configured": self.steps,
                "fast_substeps": 0, "estimator_warmup_s": 0.0,
                "initial_positions": {i: agent.position for i, agent in agents.items()},
                "safety_distance": controller.config.safety_distance, "obstacles": self.env.obstacles,
                "target": {"center": self.fast_target_center, "sigma": self.fast_sigma, "epsilon": self.fast_epsilon},
                "graph": graph, "eta": self.fast_eta, "provenance": provenance,
                "numerics": {
                    "eps_initial": INITIAL_TOLERANCE, "eps_retry": RETRY_TOLERANCE,
                    "eps_acceptance": ACCEPTANCE_TOLERANCE, "actuator_reserve": ACTUATOR_RESERVE,
                    "scaled_obstacle_reserve": OBSTACLE_SCALED_RESERVE,
                    "raw_connectivity_reserve": len(agents) * CONNECTIVITY_RESERVE_PER_AGENT,
                },
                "initialization_wall_s": perf_counter() - started,
            })

        trace_wall_s = 0.0
        failed_step = terminal_exception = None
        qp_failures = []
        unapplied_controls = {}
        termination = "completed"
        for tick in range(self.steps):
            started = perf_counter()
            positions = {i: agent.position for i, agent in agents.items()}
            timings = {"position_snapshot_wall_s": perf_counter() - started}
            record: dict[str, Any] = {
                "tick": tick, "time_start": tick * self.dt, "time_end": (tick + 1) * self.dt,
                "positions": positions, "committed": False,
            }
            controls = {}
            try:
                decision = controller.solve_tick(positions, self.env, graph=graph, eta=self.fast_eta,
                                                 target_center=self.fast_target_center, sigma=self.fast_sigma,
                                                 epsilon=self.fast_epsilon)
                timings.update(decision.timings)
                if trace is not None:
                    record.update(decision.record())
                if decision.failure_kind is not None:
                    failed_step, termination = tick, decision.failure_kind
                    if decision.solve is not None:
                        qp_failures.append({
                            "step": tick, "agent_id": None, "solver_status": decision.solve.attempts[-1].status,
                            "failure_kind": termination, "reason": decision.failure_detail,
                        })
                else:
                    started = perf_counter()
                    controls = decision.controls
                    if controls.keys() != agents.keys():
                        raise ValueError("A verified joint control is required for every agent.")
                    candidates = {i: replace(agent) for i, agent in agents.items()}
                    for i, candidate in candidates.items():
                        candidate.euler_step(controls[i], self.dt)
                        if not all(isfinite(v) for v in (*candidate.position, *candidate.velocity)):
                            raise NumericalGuardError(f"Nonfinite plant candidate for agent {i}.")
                    timings["plant_staging_wall_s"] = perf_counter() - started

                    started = perf_counter()
                    for i, candidate in candidates.items():
                        agents[i].position, agents[i].velocity = candidate.position, candidate.velocity
                        controls_history[i].append(controls[i])
                    record.update(committed=True, controls=controls,
                                  positions_after={i: candidate.position for i, candidate in candidates.items()})
                    timings["control_commit_wall_s"] = perf_counter() - started
            except Exception as exc:
                failed_step = tick
                termination = "numerical_guard" if isinstance(exc, NumericalGuardError) else "exception"
                terminal_exception = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
                record.update(failure_kind=termination, failure_detail=terminal_exception)
                unapplied_controls = controls

            if record["committed"]:
                sample = self.env.agent_positions()
                trajectories.append(sample)
                min_distances.append(self._min_inter_agent_distance(sample))
                min_clearances.append(self._min_obstacle_clearance(sample))
                self._update_first_target_entry(entries, tick + 1)
            if trace is not None:
                started = perf_counter()
                trace.write("tick", {"record": {**record, "timings": timings}})
                trace_wall_s += perf_counter() - started
            if failed_step is not None:
                break

        steps_completed = len(trajectories) - 1
        if trace is not None:
            trace.write("footer", {
                "termination_reason": termination, "termination_step": failed_step,
                "steps_completed": steps_completed, "trace_write_wall_s": trace_wall_s,
            })
        infeasible_step = failed_step if termination in {"original_qp_infeasible", "reserve_induced_qp_infeasibility"} else None
        return SimulationResult(
            trajectories=trajectories, min_obstacle_clearance=min_clearances, min_inter_agent_distance=min_distances,
            first_target_entry_step=entries, control_history=controls_history, fast_w_norm={}, fast_z_c={}, fast_z_clf={},
            fast_y_c={}, fast_y_clf={}, fast_max_abs_z_pair_self={}, fast_max_abs_y_pair_self={},
            lambda2_comm=[], lambda2_cons=[], stopped_early=failed_step is not None,
            infeasible_step=infeasible_step, infeasible_agent_id=None, infeasible_diagnostics=None,
            termination_reason=termination, termination_step=failed_step, steps_configured=self.steps,
            steps_completed=steps_completed, qp_failures=qp_failures, unapplied_controls=unapplied_controls,
            termination_exception=terminal_exception,
        )

    def run(
        self, *, robust_trace: RobustTraceWriter | None = None,
        centralized_exact_trace: CentralizedExactTraceWriter | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> SimulationResult:
        """Run the simulation and return trajectories plus metric time-series."""

        if isinstance(self.controller, CentralizedExactController):
            if robust_trace is not None:
                raise ValueError("Robust trace recording requires robust simulator mode.")
            return self._run_centralized_exact(centralized_exact_trace, provenance or {})
        if centralized_exact_trace is not None:
            raise ValueError("Centralized-exact trace recording requires centralized_exact mode.")
        if self._robust_runtime is not None:
            if self._robust_has_run:
                raise ValueError("A robust simulator instance runs one experiment.")
            if (self.controller.config.robust_connectivity != self._robust_runtime.settings
                    or self.controller.config.enable_connectivity_constraint != (self._robust_runtime.estimator is not None)):
                raise ValueError("Robust estimator settings and connectivity mode must stay fixed after setup.")
            self._robust_has_run = True
            if robust_trace is not None:
                self._robust_runtime.attach_writer(robust_trace, provenance or {})
            return self._run_robust(self._robust_runtime)
        if robust_trace is not None:
            raise ValueError("Robust trace recording requires robust simulator mode.")

        trajectories: list[list[Vector2]] = []
        min_obstacle_clearance: list[float | None] = []
        min_inter_agent_distance: list[float | None] = []
        first_target_entry_step: dict[int, int | None] = {
            agent.agent_id: None for agent in self.agents
        }
        control_history = self._init_control_history()
        fast_history = self._init_fast_history()
        lambda2_comm_history: list[float] = []
        lambda2_cons_history: list[float] = []
        stopped_early = False
        infeasible_step: int | None = None
        infeasible_agent_id: int | None = None
        infeasible_diagnostics: dict[str, object] | None = None
        infeasible_agent_ids: list[int] = []
        termination_reason = "completed"
        termination_step: int | None = None
        local_qp_failure_kind: str | None = None
        qp_failures: list[dict[str, Any]] = []
        qp_failure_diagnostics: dict[int, dict[str, object]] = {}
        unapplied_controls: dict[int, Vector2] = {}
        termination_exception: dict[str, str] | None = None
        controls: dict[int, Vector2] = {}
        agents_updated = 0
        fast_states_step_4_snapshot: dict[int, FastState] | None = None

        positions = self.env.agent_positions()
        trajectories.append(positions)
        lambda2_comm_0, lambda2_cons_0 = self._evaluate_binary_connectivity(positions)
        lambda2_comm_history.append(lambda2_comm_0)
        lambda2_cons_history.append(lambda2_cons_0)
        min_obstacle_clearance.append(self._min_obstacle_clearance(positions))
        min_inter_agent_distance.append(self._min_inter_agent_distance(positions))
        self._update_first_target_entry(first_target_entry_step, step_idx=0)
        self._debug_print_target_phi(step_idx=0)
        self._record_fast_history_snapshot(fast_history)

        step_idx = -1
        try:
            for step_idx in range(self.steps):
                # a) Compute all control inputs for the current slow state.
                controls = {}
                agents_updated = 0
                all_agent_states = self._agent_state_map()
                prev_fast_states = self.fast_states
                _, _, lambda_2_runtime, v2_runtime = self._compute_connectivity_runtime_spectrum(
                    all_agent_states
                )
                print(
                    f"[DEBUG spectrum] step={step_idx}, lambda2={lambda_2_runtime:.6f}, "
                    f"v2={[(i, v2_runtime[i]) for i in sorted(v2_runtime)]}"
                    )
                compute_controls = getattr(self.controller, "compute_controls", None)
                if callable(compute_controls):
                    try:
                        controls = compute_controls(
                            self.env,
                            step_idx=step_idx,
                            all_fast_states=prev_fast_states,
                            all_agent_states=all_agent_states,
                            d_c=self.fast_d_c,
                            gamma_1=self.fast_gamma_1,
                            d_0=self.fast_d_0,
                            target_center=self.fast_target_center,
                            sigma=self.fast_sigma,
                            epsilon=self.fast_epsilon,
                            n_agents=len(self.agents),
                            eta=self.fast_eta,
                            epsilon_c=self.fast_epsilon_c,
                            lambda_2=lambda_2_runtime,
                            v2=v2_runtime,
                            xi=self.fast_xi,
                        )
                    except CentralizedQPInfeasibleError as exc:
                        stopped_early = True
                        infeasible_step = step_idx if exc.step_idx is None else int(exc.step_idx)
                        infeasible_agent_id = None
                        infeasible_diagnostics = exc.diagnostics
                        termination_reason = "centralized_qp_failure"
                        termination_step = step_idx
                        qp_failures = [{
                            "agent_id": None,
                            "step": step_idx,
                            "solver_status": _solver_status_from_reason(exc.diagnostics.get("solver_status")),
                            "solver_reason": str(exc.diagnostics.get("solver_status")),
                        }]
                        self._print_qp_failure_diagnostics(exc.diagnostics)
                        break
                    for agent in self.agents:
                        ux, uy = controls[agent.agent_id]
                        u_norm = sqrt(ux * ux + uy * uy)
                        print(
                            f"[DEBUG control] step={step_idx}, agent={agent.agent_id}, "
                            f"u=({ux:.6f}, {uy:.6f}), norm={u_norm:.6f}"
                        )
                else:
                    # Solve every agent's local QP at this step, then stop if any failed.
                    # No fallback input is applied and the state is not advanced.
                    step_failures: list[LocalQPInfeasibleError] = []
                    for agent in self.agents:
                        try:
                            controls[agent.agent_id] = self.controller.compute_control(
                                agent,
                                self.env,
                                step_idx=step_idx,
                                fast_state=prev_fast_states[agent.agent_id],
                                all_fast_states=prev_fast_states,
                                all_agent_states=all_agent_states,
                                d_c=self.fast_d_c,
                                gamma_1=self.fast_gamma_1,
                                d_0=self.fast_d_0,
                                target_center=self.fast_target_center,
                                sigma=self.fast_sigma,
                                epsilon=self.fast_epsilon,
                                n_agents=len(self.agents),
                                eta=self.fast_eta,
                                epsilon_c=self.fast_epsilon_c,
                                lambda_2=lambda_2_runtime,
                                v2=v2_runtime,
                            )
                        except LocalQPInfeasibleError as exc:
                            step_failures.append(exc)
                            self._print_qp_failure_diagnostics(exc.diagnostics)
                            continue
                        ux, uy = controls[agent.agent_id]
                        u_norm = sqrt(ux * ux + uy * uy)
                        print(
                            f"[DEBUG control] step={step_idx}, agent={agent.agent_id}, "
                            f"u=({ux:.6f}, {uy:.6f}), norm={u_norm:.6f}"
                        )
                    if step_failures:
                        first = step_failures[0]
                        stopped_early = True
                        infeasible_step = step_idx if first.step_idx is None else int(first.step_idx)
                        infeasible_agent_id = int(first.agent_id)
                        infeasible_agent_ids = [int(exc.agent_id) for exc in step_failures]
                        infeasible_diagnostics = first.diagnostics
                        termination_reason = "local_qp_failure"
                        termination_step = step_idx
                        for exc in step_failures:
                            status = _solver_status_from_reason(exc.diagnostics.get("solver_status"))
                            qp_failures.append({
                                "agent_id": int(exc.agent_id),
                                "step": step_idx,
                                "solver_status": status,
                                "solver_reason": str(exc.diagnostics.get("solver_status")),
                                "failure_kind": (
                                    "solver_reported_infeasible"
                                    if status in SOLVER_INFEASIBLE_STATUSES
                                    else "solver_numerical_failure"
                                ),
                            })
                            qp_failure_diagnostics[int(exc.agent_id)] = exc.diagnostics
                        kinds = {f["failure_kind"] for f in qp_failures}
                        local_qp_failure_kind = kinds.pop() if len(kinds) == 1 else "mixed"
                if stopped_early:
                    break

                # b) Update all fast states (synchronously) with M Euler substeps of
                #    dt / M. x_k, u_k, lambda_2 and v2 stay fixed across the substeps;
                #    self.fast_states is only replaced once all substeps pass the guard.
                if getattr(self.controller, "uses_fast_dynamics", True):
                    fast_dt = self.dt / self.fast_substeps
                    updated_fast_states: dict[int, FastState] = prev_fast_states
                    for _ in range(self.fast_substeps):
                        substep_fast_states = updated_fast_states
                        updated_fast_states = {}
                        for agent in self.agents:
                            updated_fast_states[agent.agent_id] = update_fast_state(
                                i=agent.agent_id,
                                state=substep_fast_states[agent.agent_id],
                                step_idx=step_idx,
                                all_fast_states=substep_fast_states,
                                all_agent_states=all_agent_states,
                                dt=fast_dt,
                                tau=self.fast_tau,
                                xi=self.fast_xi,
                                d_c=self.fast_d_c,
                                target_center=self.fast_target_center,
                                sigma=self.fast_sigma,
                                epsilon=self.fast_epsilon,
                                gamma_1=self.fast_gamma_1,
                                gamma_2=self.fast_gamma_1,
                                gamma_3=getattr(self.controller, "config").clf_rate,
                                d_0=self.fast_d_0,
                                alpha_clf=getattr(self.controller, "config").alpha_clf,
                                clf_coupling=getattr(self.controller, "config").clf_coupling,
                                x_i=all_agent_states[agent.agent_id].position,
                                u_i=controls[agent.agent_id],
                                obstacles=self.env.obstacles,
                                u_max=getattr(self.controller, "config").u_max,
                                eta=self.fast_eta,
                                epsilon_c=self.fast_epsilon_c,
                                lambda_2=lambda_2_runtime,
                                v2=v2_runtime,
                                n_agents=len(self.agents),
                            )
                        for agent in self.agents:
                            self._check_fast_state_explosion(
                                step_idx=step_idx,
                                agent_id=agent.agent_id,
                                state=updated_fast_states[agent.agent_id],
                            )
                    self.fast_states = updated_fast_states
                    if step_idx == 4:
                        fast_states_step_4_snapshot = copy.deepcopy(self.fast_states)
                        sample_agent_id = self.agents[0].agent_id if self.agents else None
                        print("[DEBUG fast compare] stored deepcopy snapshot at step=4")
                        print(
                            f"[DEBUG fast compare] step=4 snapshot_id={id(fast_states_step_4_snapshot)}, "
                            f"current_id={id(self.fast_states)}"
                        )
                        if sample_agent_id is not None:
                            snapshot_agent = fast_states_step_4_snapshot[sample_agent_id]
                            current_agent = self.fast_states[sample_agent_id]
                            print(
                                f"[DEBUG fast compare] step=4 sample_agent={sample_agent_id}, "
                                f"snapshot_agent_id={id(snapshot_agent)}, current_agent_id={id(current_agent)}"
                            )
                            if snapshot_agent.z_pair:
                                sample_neighbor_id = next(iter(snapshot_agent.z_pair))
                                print(
                                    f"[DEBUG fast compare] step=4 sample_agent={sample_agent_id}, "
                                    f"sample_neighbor={sample_neighbor_id}, "
                                    f"snapshot_z_pair_id={id(snapshot_agent.z_pair[sample_neighbor_id])}, "
                                    f"current_z_pair_id={id(current_agent.z_pair[sample_neighbor_id])}, "
                                    f"snapshot_y_pair_id={id(snapshot_agent.y_pair[sample_neighbor_id])}, "
                                    f"current_y_pair_id={id(current_agent.y_pair[sample_neighbor_id])}"
                                )
                    elif step_idx == 5 and fast_states_step_4_snapshot is not None:
                        print("[DEBUG fast compare] comparing step=4 snapshot against current step=5 fast states")
                        print(
                            f"[DEBUG fast compare] step=5 snapshot_id={id(fast_states_step_4_snapshot)}, "
                            f"current_id={id(self.fast_states)}"
                        )
                        sample_agent_id = self.agents[0].agent_id if self.agents else None
                        if sample_agent_id is not None:
                            snapshot_agent = fast_states_step_4_snapshot[sample_agent_id]
                            current_agent = self.fast_states[sample_agent_id]
                            print(
                                f"[DEBUG fast compare] step=5 sample_agent={sample_agent_id}, "
                                f"snapshot_agent_id={id(snapshot_agent)}, current_agent_id={id(current_agent)}"
                            )
                            if snapshot_agent.z_pair:
                                sample_neighbor_id = next(iter(snapshot_agent.z_pair))
                                print(
                                    f"[DEBUG fast compare] step=5 sample_agent={sample_agent_id}, "
                                    f"sample_neighbor={sample_neighbor_id}, "
                                    f"snapshot_z_pair_id={id(snapshot_agent.z_pair[sample_neighbor_id])}, "
                                    f"current_z_pair_id={id(current_agent.z_pair[sample_neighbor_id])}, "
                                    f"snapshot_y_pair_id={id(snapshot_agent.y_pair[sample_neighbor_id])}, "
                                    f"current_y_pair_id={id(current_agent.y_pair[sample_neighbor_id])}"
                                )

                        for agent in self.agents:
                            agent_id = agent.agent_id
                            prev_state = fast_states_step_4_snapshot[agent_id]
                            curr_state = self.fast_states[agent_id]
                            w_delta = (
                                curr_state.w[0] - prev_state.w[0],
                                curr_state.w[1] - prev_state.w[1],
                            )
                            print(f"[DEBUG fast compare] agent={agent_id}")
                            print(
                                f"  w: step4={prev_state.w}, step5={curr_state.w}, delta={w_delta}"
                            )
                            print(
                                f"  z_c: step4={prev_state.z_c:.12f}, "
                                f"step5={curr_state.z_c:.12f}, "
                                f"delta={curr_state.z_c - prev_state.z_c:.12f}"
                            )
                            print(
                                f"  z_clf: step4={prev_state.z_clf:.12f}, "
                                f"step5={curr_state.z_clf:.12f}, "
                                f"delta={curr_state.z_clf - prev_state.z_clf:.12f}"
                            )
                            print(
                                f"  y_c: step4={prev_state.y_c:.12f}, "
                                f"step5={curr_state.y_c:.12f}, "
                                f"delta={curr_state.y_c - prev_state.y_c:.12f}"
                            )
                            print(
                                f"  y_clf: step4={prev_state.y_clf:.12f}, "
                                f"step5={curr_state.y_clf:.12f}, "
                                f"delta={curr_state.y_clf - prev_state.y_clf:.12f}"
                            )

                            for neighbor_id in sorted(prev_state.z_pair):
                                prev_z_edge = prev_state.z_pair[neighbor_id]
                                curr_z_edge = curr_state.z_pair[neighbor_id]
                                prev_y_edge = prev_state.y_pair[neighbor_id]
                                curr_y_edge = curr_state.y_pair[neighbor_id]
                                print(f"  neighbor={neighbor_id}")
                                print(
                                    f"    z_pair[{neighbor_id}].self_component: "
                                    f"step4={prev_z_edge.self_component:.12f}, "
                                    f"step5={curr_z_edge.self_component:.12f}, "
                                    f"delta={curr_z_edge.self_component - prev_z_edge.self_component:.12f}"
                                )
                                print(
                                    f"    z_pair[{neighbor_id}].neighbor_component: "
                                    f"step4={prev_z_edge.neighbor_component:.12f}, "
                                    f"step5={curr_z_edge.neighbor_component:.12f}, "
                                    f"delta={curr_z_edge.neighbor_component - prev_z_edge.neighbor_component:.12f}"
                                )
                                print(
                                    f"    y_pair[{neighbor_id}].self_component: "
                                    f"step4={prev_y_edge.self_component:.12f}, "
                                    f"step5={curr_y_edge.self_component:.12f}, "
                                    f"delta={curr_y_edge.self_component - prev_y_edge.self_component:.12f}"
                                )
                                print(
                                    f"    y_pair[{neighbor_id}].neighbor_component: "
                                    f"step4={prev_y_edge.neighbor_component:.12f}, "
                                    f"step5={curr_y_edge.neighbor_component:.12f}, "
                                    f"delta={curr_y_edge.neighbor_component - prev_y_edge.neighbor_component:.12f}"
                                )
                self._record_fast_history_snapshot(fast_history)

                # c) Update all agent states.
                for agent in self.agents:
                    agent.euler_step(u_k=controls[agent.agent_id], dt=self.dt)
                    control_history[agent.agent_id].append(controls[agent.agent_id])
                    agents_updated += 1

                positions = self.env.agent_positions()
                trajectories.append(positions)
                lambda2_comm_k, lambda2_cons_k = self._evaluate_binary_connectivity(positions)
                lambda2_comm_history.append(lambda2_comm_k)
                lambda2_cons_history.append(lambda2_cons_k)
                min_obstacle_clearance.append(self._min_obstacle_clearance(positions))
                min_inter_agent_distance.append(self._min_inter_agent_distance(positions))
                self._update_first_target_entry(first_target_entry_step, step_idx=step_idx + 1)
                self._debug_print_target_phi(step_idx=step_idx + 1)

        except Exception as exc:  # noqa: BLE001 - recorded, partial results returned
            # The state was not advanced at step_idx; everything recorded so far is real.
            stopped_early = True
            termination_reason = "numerical_guard" if isinstance(exc, NumericalGuardError) else "exception"
            termination_step = step_idx
            termination_exception = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
                # Agents whose state was already advanced at termination_step when the
                # exception occurred (0 unless it was raised during/after the Euler update).
                "agents_state_advanced_at_step": str(agents_updated),
            }
            print(f"[SIMULATION ABORTED] step={step_idx}, reason={termination_reason}: {type(exc).__name__}: {exc}")

        steps_completed = len(trajectories) - 1
        if termination_reason != "completed":
            applied_now = {a.agent_id for a in self.agents[:agents_updated]}
            unapplied_controls = {i: controls[i] for i in sorted(controls) if i not in applied_now}

        return SimulationResult(
            trajectories=trajectories,
            min_obstacle_clearance=min_obstacle_clearance,
            min_inter_agent_distance=min_inter_agent_distance,
            first_target_entry_step=first_target_entry_step,
            control_history=control_history,
            fast_w_norm=fast_history["w_norm"],
            fast_z_c=fast_history["z_c"],
            fast_z_clf=fast_history["z_clf"],
            fast_y_c=fast_history["y_c"],
            fast_y_clf=fast_history["y_clf"],
            fast_max_abs_z_pair_self=fast_history["max_abs_z_pair_self"],
            fast_max_abs_y_pair_self=fast_history["max_abs_y_pair_self"],
            lambda2_comm=lambda2_comm_history,
            lambda2_cons=lambda2_cons_history,
            stopped_early=stopped_early,
            infeasible_step=infeasible_step,
            infeasible_agent_id=infeasible_agent_id,
            infeasible_diagnostics=infeasible_diagnostics,
            infeasible_agent_ids=infeasible_agent_ids,
            termination_reason=termination_reason,
            termination_step=termination_step,
            steps_configured=self.steps,
            steps_completed=steps_completed,
            local_qp_failure_kind=local_qp_failure_kind,
            qp_failures=qp_failures,
            qp_failure_diagnostics=qp_failure_diagnostics,
            unapplied_controls=unapplied_controls,
            termination_exception=termination_exception,
        )
