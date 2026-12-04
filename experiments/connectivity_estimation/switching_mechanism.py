"""Reconstruct PI histories and evaluate offline communication-switch counterfactuals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from connectivity_estimation.geometry import GraphParameters
from connectivity_estimation.pi_consensus import PIMessage, PIParameters, PIState, WeightedPIMessage, pi_candidate
from connectivity_estimation.reference import weighted_connectivity_matrices
from experiments.connectivity_estimation.characterize import N, Observation
from experiments.connectivity_estimation.run import _write_csv
from experiments.connectivity_estimation.trajectories import EDGES

CHANNELS = ("a", "b", "c")
RECONSTRUCTION_ATOL = 5e-10
IDENTITY_ATOL = 2e-14


@dataclass(frozen=True)
class History:
    p: np.ndarray
    p_prev: np.ndarray
    q: np.ndarray
    q_prev: np.ndarray


def laplacians(edge_masks: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((len(edge_masks), N, N))
    i, j = np.array(EDGES).T
    adjacency[:, i, j] = adjacency[:, j, i] = edge_masks
    return np.eye(N) * adjacency.sum(axis=-1)[:, :, None] - adjacency


def _matrix_candidate(state: History, laplacian: np.ndarray, reference: np.ndarray, params: PIParameters) -> History:
    average = reference - state.q
    rho_squared = params.rho**2
    p = (1.0 + rho_squared) * state.p - rho_squared * state.p_prev + params.k_i * (laplacian @ average)
    q = 2.0 * params.rho * state.q - rho_squared * state.q_prev + params.k_p * (laplacian @ (average + state.p))
    return History(p, state.p, q, state.q)


def _production_candidate(state: History, laplacian: np.ndarray, reference: np.ndarray, params: PIParameters) -> History:
    average = reference - state.q
    next_p, next_q = np.empty_like(state.p), np.empty_like(state.q)
    for i in range(N):
        neighbors = np.flatnonzero(laplacian[i] < 0)
        for k in range(len(CHANNELS)):
            local = PIState(state.p[i, k], state.p_prev[i, k], state.q[i, k], state.q_prev[i, k])
            messages = tuple(WeightedPIMessage(-laplacian[i, j], PIMessage(average[j, k], state.p[j, k]))
                             for j in neighbors)
            candidate = pi_candidate(local, reference=reference[i, k], neighbors=messages, params=params)
            next_p[i, k], next_q[i, k] = candidate.p, candidate.q
    return History(next_p, state.p, next_q, state.q)


def _reconstruct(run: Observation, archive: dict, event_indices: set[int], params: PIParameters,
                 laplacian: np.ndarray) -> tuple[dict[int, History], float, float | None]:
    series = run.series
    refs = series["reference_signals"]
    if not len(refs):
        return {}, 0.0, None
    expected = series["consensus_outputs"]
    resolved = archive["resolved_schedule"]
    storage = {}
    state = History(*(np.zeros((N, len(CHANNELS))) for _ in range(4)))
    for _ in range(resolved["consensus_warmup_iterations"]):
        # Stage A holds the very same geometry and unadvanced s as primary sample 0.
        state = _matrix_candidate(state, laplacian[0], refs[0], params)
    maximum = 0.0
    for n, index in enumerate(series["primary_index"]):
        observed = np.isfinite(expected[n])
        difference = abs((refs[n] - state.q)[observed] - expected[n][observed])
        maximum = max(maximum, float(difference.max(initial=0.0)))
        if index in event_indices:
            storage[int(index)] = state
        if n < len(refs) - 1:
            for _ in range(resolved["consensus_per_interval"]):
                state = _matrix_candidate(state, laplacian[n], refs[n], params)
    final = None
    if run.row["completed"] == "True":
        saved = archive["last_committed_states"]
        final = max(float(np.max(np.abs(
            actual - [[saved[str(i)]["consensus"][channel][name] for channel in CHANNELS] for i in range(N)]
        ))) for name, actual in vars(state).items())
    if max(maximum, final or 0.0) > RECONSTRUCTION_ATOL:
        raise ValueError(f"{run.row['run_id']}: reconstructed PI history diverged from saved values.")
    return storage, maximum, final


def _same_state(
    state: History, old_lap: np.ndarray, new_lap: np.ndarray, old_reference: np.ndarray,
    new_reference: np.ndarray, state_only_reference: np.ndarray, params: PIParameters,
) -> tuple[dict[str, np.ndarray], float]:
    old = _production_candidate(state, old_lap, new_reference, params)
    new = _production_candidate(state, new_lap, new_reference, params)
    old_with_old_reference = _production_candidate(state, old_lap, old_reference, params)
    old_with_changed_s = _production_candidate(state, old_lap, state_only_reference, params)
    output = new_reference - state.q
    delta_lap = new_lap - old_lap
    q_from_output = params.k_p * (delta_lap @ output)
    q_from_p = params.k_p * (delta_lap @ state.p)
    p_from_output = params.k_i * (delta_lap @ output)
    topology_q = new.q - old.q
    topology_p = new.p - old.p
    np.testing.assert_allclose(topology_q, q_from_output + q_from_p, rtol=0, atol=IDENTITY_ATOL)
    np.testing.assert_allclose(topology_p, p_from_output, rtol=0, atol=IDENTITY_ATOL)
    reference_q = old.q - old_with_old_reference.q
    reference_p = old.p - old_with_old_reference.p
    np.testing.assert_allclose(reference_q, params.k_p * (old_lap @ (new_reference - old_reference)),
                               rtol=0, atol=IDENTITY_ATOL)
    np.testing.assert_allclose(reference_p, params.k_i * (old_lap @ (new_reference - old_reference)),
                               rtol=0, atol=IDENTITY_ATOL)
    reference_state_q = old_with_changed_s.q - old_with_old_reference.q
    reference_state_p = old_with_changed_s.p - old_with_old_reference.p
    reference_geometry_q = old.q - old_with_changed_s.q
    reference_geometry_p = old.p - old_with_changed_s.p
    expected_error = max(float(np.max(abs(topology_q - q_from_output - q_from_p))),
                         float(np.max(abs(topology_p - p_from_output))))
    return {
        "committed_p": state.p, "committed_p_prev": state.p_prev, "committed_q": state.q, "committed_q_prev": state.q_prev,
        "r_hat_same_state_new_ref": output, "old_reference": old_reference, "new_reference": new_reference,
        "topology_delta_q_next": topology_q, "topology_delta_p_next": topology_p,
        "q_topology_from_r_hat": q_from_output, "q_topology_from_p": q_from_p, "p_topology_from_r_hat": p_from_output,
        "reference_delta_q_next": reference_q, "reference_delta_p_next": reference_p,
        "reference_s_only_delta_q_next": reference_state_q, "reference_s_only_delta_p_next": reference_state_p,
        "reference_geometry_only_delta_q_next": reference_geometry_q,
        "reference_geometry_only_delta_p_next": reference_geometry_p,
    }, expected_error


def _old_geometry_reference(positions: np.ndarray, s: np.ndarray, graph: GraphParameters) -> np.ndarray:
    _, _, weighted = weighted_connectivity_matrices(dict(enumerate(positions)), graph=graph)
    return np.column_stack((s * (weighted @ s), s*s, s))


def _end_of_block(state: History, laplacian: np.ndarray, reference: np.ndarray, params: PIParameters,
                  count: int) -> np.ndarray:
    for _ in range(count):
        state = _matrix_candidate(state, laplacian, reference, params)
    return reference - state.q


def mechanism_tables(runs: list[Observation], planned: list[dict], output: Path, representative: int) -> None:
    audits, agents, channels, end_of_block = [], [], [], []
    for run in runs:
        if int(run.row["seed"]) != representative:
            continue
        row = run.row
        events = [event for event in planned
                  if (event["scenario"], event["configuration"], event["graph"]) ==
                  (run.scenario, run.configuration, "physical")]
        archive = json.loads((Path(row["run_source"]) / row["diagnostic_path"]).read_text())
        settings = archive["settings"]["estimator"]
        graph = GraphParameters(settings["graph"]["d_c"], settings["graph"]["epsilon_c"])
        params = PIParameters(**settings["pi"])
        resolved = archive["resolved_schedule"]
        count = resolved["consensus_per_interval"]
        event_indices = {event["motion_sample_index"] + resolved["coupled_warmup_intervals"] for event in events}
        laplacian = laplacians(run.series["physical"])
        snapshots, maximum, final = _reconstruct(run, archive, event_indices, params, laplacian)
        per_event_errors = []
        for event in events:
            index = event["motion_sample_index"] + resolved["coupled_warmup_intervals"]
            if index not in snapshots:
                continue
            before, after = laplacian[index - 1:index + 1]
            state = snapshots[index]
            refs = run.series["reference_signals"]
            s_only = _old_geometry_reference(run.series["positions"][index - 1], run.series["s"][index], graph)
            terms, miss = _same_state(state, before, after, refs[index - 1], refs[index], s_only, params)
            per_event_errors.append(miss)
            identity = {"run_id": row["run_id"], "scenario": run.scenario, "configuration": run.configuration,
                        "seed": representative, "sampled_switch_motion_s": event["event_motion_time_s"],
                        "edges_added": event["edges_added"], "edges_removed": event["edges_removed"],
                        "scheduled_primary_index": index, "pi_iterations_in_block": count}
            for c, channel in enumerate(CHANNELS):
                channels.append({**identity, "channel": channel, "identity_max_discrepancy": miss,
                                 **{f"max_abs_{name}": float(np.max(abs(values[:, c]))) for name, values in terms.items()}})
                for i in range(N):
                    agents.append({**identity, "channel": channel, "agent_id": i,
                                   **{name: float(values[i, c]) for name, values in terms.items()}})
            old, new = [_end_of_block(state, lap, refs[index], params, count) for lap in (before, after)]
            for i in range(N):
                old_a, old_b, old_c = old[i]
                a, b, c = new[i]
                valid = min(old_b, b) > settings["b_min"]
                numerator = (a - old_a) / old_b if valid else None
                denominator = a * (1 / b - 1 / old_b) if valid else None
                if valid:
                    np.testing.assert_allclose(numerator + denominator, a / b - old_a / old_b, rtol=0, atol=2e-14)
                end_of_block.append({
                    **identity, "agent_id": i,
                    "old_graph_a": float(old_a), "new_graph_a": float(a), "old_graph_b": float(old_b), "new_graph_b": float(b),
                    "old_graph_c": float(old_c), "new_graph_c": float(c),
                    "new_minus_old_b": float(b - old_b), "new_minus_old_lambda": float(a / b - old_a / old_b) if valid else None,
                    "lambda_delta_from_a": float(numerator) if valid else None,
                    "lambda_delta_from_b": float(denominator) if valid else None,
                })
        audits.append({
            "run_id": row["run_id"], "source": row["run_source"], "recorded_primary_samples": len(run.series["primary_index"]),
            "physical_switches_expected": len(events), "physical_switches_audited": len(per_event_errors),
            "max_primary_pi_output_reconstruction_error": maximum, "max_final_pi_state_reconstruction_error": final,
            "max_code_identity_error": max(per_event_errors, default=None),
        })
    for name, records in (("pi_reconstruction_checks.csv", audits), ("pi_switch_counterfactuals.csv", agents),
                          ("pi_switch_channel_summary.csv", channels), ("pi_switch_block_end.csv", end_of_block)):
        if records:
            _write_csv(output / name, records)
