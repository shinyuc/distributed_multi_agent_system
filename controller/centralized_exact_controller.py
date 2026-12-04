"""One exact spectral evaluation and one controls-only network QP per tick."""

from dataclasses import dataclass, fields
from time import perf_counter

import numpy as np

from config import ControllerConfig
from connectivity_estimation.geometry import GraphParameters, PositionMap
from connectivity_estimation.reference import ReferenceResult, connectivity_reference
from controller.base_controller import Controller
from controller.centralized_exact_qp import (
    ACTUATOR_RESERVE,
    CentralizedExactQP,
    CentralizedQPSolve,
    build_centralized_exact_qp,
    solve_centralized_exact_qp,
)
from models.agent import AgentState, Vector2
from models.environment import Environment


@dataclass(frozen=True)
class CentralizedExactStep:
    reference: ReferenceResult | None
    timings: dict[str, float]
    qp: CentralizedExactQP | None = None
    solve: CentralizedQPSolve | None = None
    failure_kind: str | None = None
    failure_detail: str | None = None

    @property
    def controls(self) -> dict[int, Vector2]:
        if self.qp is None or self.solve is None or not self.solve.accepted:
            return {}
        candidate = self.solve.attempts[-1].candidate
        assert candidate is not None
        return {i: (candidate[2 * k], candidate[2 * k + 1]) for k, i in enumerate(self.qp.agent_ids)}

    def record(self) -> dict:
        spectrum = None
        if self.reference is not None:
            spectrum = {}
            for field in fields(self.reference):
                value = getattr(self.reference, field.name)
                spectrum[field.name] = value.tolist() if isinstance(value, np.ndarray) else value
            spectrum["sensitive"] = bool(self.reference.lower_gap_sensitive
                                         or self.reference.upper_gap_case == "near_repeated")
        return {
            "spectrum": spectrum, "qp": None if self.qp is None else self.qp.record(), "solve": self.solve,
            "failure_kind": self.failure_kind, "failure_detail": self.failure_detail,
        }


class CentralizedExactController(Controller):
    """Build and verify a simultaneous physical control without allocation state."""

    uses_fast_dynamics = False

    def __init__(self, config: ControllerConfig) -> None:
        if config.robust_connectivity.enabled or not config.enable_connectivity_constraint:
            raise ValueError("centralized_exact requires the exact connectivity constraint and robust mode disabled.")
        if not np.isfinite(config.u_max) or config.u_max < ACTUATOR_RESERVE:
            raise ValueError("centralized_exact requires a finite actuator limit at least as large as its reserve.")
        if not all(np.isfinite(value) and value > 0.0
                   for value in (config.safety_distance, config.cbf_rate, config.clf_rate)):
            raise ValueError("centralized_exact requires positive finite separation, CBF rate, and CLF rate.")
        self.config = config

    def compute_control(self, agent: AgentState, env: Environment, **kwargs: object) -> Vector2:
        raise NotImplementedError("CentralizedExactController solves all controls together with solve_tick.")

    def solve_tick(
        self, positions: PositionMap, env: Environment, *, graph: GraphParameters, eta: float,
        target_center: Vector2, sigma: list[list[float]], epsilon: float,
    ) -> CentralizedExactStep:
        started = perf_counter()
        try:
            reference = connectivity_reference(positions, graph=graph)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            return CentralizedExactStep(None, {"spectrum_wall_s": perf_counter() - started},
                                        failure_kind="spectral_reference_failure", failure_detail=str(exc))
        timings = {"spectrum_wall_s": perf_counter() - started}
        if not (reference.eigenvalue_valid and reference.gradient_valid):
            return CentralizedExactStep(reference, timings, failure_kind="spectral_reference_failure",
                                        failure_detail=reference.failure_detail or reference.spectral_case)

        started = perf_counter()
        qp = build_centralized_exact_qp(positions, env.obstacles, reference, config=self.config, graph=graph,
                                        eta=eta, target_center=target_center, sigma=sigma, epsilon=epsilon)
        timings["row_assembly_wall_s"] = perf_counter() - started
        solve = solve_centralized_exact_qp(qp)
        final = solve.attempts[-1]
        failure_detail = None
        if not solve.accepted:
            failed = [row.label for row in final.rows if not row.accepted]
            failure_detail = final.error or (", ".join(failed) if failed else final.status)
        return CentralizedExactStep(reference, timings, qp, solve, solve.failure_kind, failure_detail)
