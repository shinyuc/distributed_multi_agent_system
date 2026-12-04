"""Analytic clearance scoring for recorded single-integrator holds.

The segment calculation and exact near-zero recheck come from the archived
Phase 5B.1 final analytic safety analysis.
"""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from diagnostics.centralized_exact_stream import iter_centralized_exact_frames


def _exact_segment(position, velocity, center, center_speed, radius, dt):
    r = [Fraction(float(x)) - Fraction(float(y)) for x, y in zip(position, center, strict=True)]
    w = [Fraction(float(x)) - Fraction(float(y)) for x, y in zip(velocity, center_speed, strict=True)]
    dt = Fraction(str(dt))
    h = sum(x * x for x in r) - Fraction(float(radius)) ** 2
    q = sum(x * x for x in w)
    b = sum(x * y for x, y in zip(r, w, strict=True))
    at = min(dt, max(Fraction(0), -b / q)) if q else Fraction(0)
    minimum = h + 2 * b * at + q * at * at
    if minimum >= 0:
        return float(at), float(minimum), np.nan, np.nan
    if not q:
        return float(at), float(minimum), 0.0, float(dt)
    with localcontext() as context:
        context.prec = 60

        def decimal(x):
            return Decimal(x.numerator) / Decimal(x.denominator)

        delta = decimal(b * b - q * h).sqrt()
        start = max(Decimal(0), (-decimal(b) - delta) / decimal(q))
        stop = min(decimal(dt), (-decimal(b) + delta) / decimal(q))
    return float(at), float(minimum), float(start), float(stop)


def score_hold_clearance(position, velocity, center, center_speed, radius, dt):
    """Minimize squared distance and find the within-radius interval for each segment."""
    position, velocity, center, center_speed = np.broadcast_arrays(position, velocity, center, center_speed)
    radius = np.broadcast_to(radius, position.shape[:-1])
    r, w = position - center, velocity - center_speed
    q = np.sum(w * w, axis=-1)
    b = np.sum(r * w, axis=-1)
    h0 = np.sum(r * r, axis=-1) - radius ** 2
    t = np.asarray(np.clip(np.divide(-b, q, out=np.zeros_like(b), where=q > 0), 0, float(dt)))
    closest = r + t[..., None] * w
    distance_sq = np.sum(closest ** 2, axis=-1)
    barrier = np.asarray(distance_sq - radius ** 2)
    left, right = np.full_like(barrier, np.nan), np.full_like(barrier, np.nan)
    stationary = (barrier < 0) & (q == 0)
    left[stationary], right[stationary] = 0.0, float(dt)
    dynamic = (barrier < 0) & (q > 0)
    qq, bb, cc = q[dynamic], b[dynamic], h0[dynamic]
    discriminant = bb * bb - qq * cc
    large = -bb - np.copysign(np.sqrt(np.maximum(discriminant, 0)), bb)
    r1 = large / qq
    r2 = np.divide(cc, large, out=r1.copy(), where=large != 0)
    left[dynamic] = np.clip(np.minimum(r1, r2), 0, float(dt))
    right[dynamic] = np.clip(np.maximum(r1, r2), 0, float(dt))

    # Recheck marginal signs and lost discriminants on the represented inputs.
    near = np.abs(barrier) <= 128 * np.finfo(float).eps * np.maximum(1, np.maximum(distance_sq, radius ** 2))
    suspect = np.zeros_like(near)
    suspect[dynamic] = discriminant <= 0
    for ix in np.ndindex(barrier.shape):
        if near[ix] or suspect[ix]:
            t[ix], barrier[ix], left[ix], right[ix] = _exact_segment(
                position[ix], velocity[ix], center[ix], center_speed[ix], radius[ix], dt,
            )

    distance = np.sqrt(np.maximum(0.0, barrier + radius ** 2))
    clearance = barrier / (distance + radius)
    return {"offset_s": t, "barrier": barrier, "distance": distance, "clearance": clearance,
            "start_s": left, "end_s": right, "rechecked_signs": int((near | suspect).sum())}


def _update_summary(summary, scores, labels, tick, dt):
    at = np.unravel_index(np.argmin(scores["clearance"]), scores["clearance"].shape)
    minimum = float(scores["clearance"][at])
    if summary["minimum"] is None or minimum < summary["minimum"]["clearance"]:
        summary["minimum"] = {"clearance": minimum, "distance": float(scores["distance"][at]),
                              "entity": labels[at], "tick": tick, "t": tick * dt + float(scores["offset_s"][at])}
    summary["rechecked_signs"] += scores["rechecked_signs"]
    negative = scores["barrier"] < 0
    summary["entity_holds_in_violation"] += int(negative.sum())
    last = 0.0
    for start, end in sorted(zip(scores["start_s"][negative], scores["end_s"][negative], strict=True)):
        summary["physical_seconds_in_violation"] += float(max(0.0, end - max(last, start)))
        last = max(last, end)


def summarize_centralized_exact_holds(path: Path | str) -> dict:
    """Score only committed holds, without retaining the trace in memory."""
    frames = iter_centralized_exact_frames(path)
    header = next(frames)
    ids, dt = header["agent_ids"], header["dt"]
    pair_indices = list(combinations(range(len(ids)), 2))
    pair_labels = {(k,): (ids[i], ids[j]) for k, (i, j) in enumerate(pair_indices)}
    left, right = np.asarray(pair_indices, dtype=int).reshape(-1, 2).T
    obstacles = header["obstacles"]
    centers = np.asarray([obstacle["center"] for obstacle in obstacles])
    radii = np.asarray([obstacle["radius"] for obstacle in obstacles])
    obstacle_labels = {(i, k): (agent_id, k) for i, agent_id in enumerate(ids) for k in range(len(obstacles))}
    base = dict(minimum=None, physical_seconds_in_violation=0.0, entity_holds_in_violation=0, rechecked_signs=0)
    summary = {"pair": base.copy(), "obstacle": base.copy(), "holds_scored": 0}
    for frame in frames:
        if frame["kind"] != "tick" or not frame["record"]["committed"]:
            continue
        record = frame["record"]
        p = np.asarray([record["positions"][str(i)] for i in ids])
        u = np.asarray([record["controls"][str(i)] for i in ids])
        if pair_indices:
            scores = score_hold_clearance(p[left], u[left], p[right], u[right], header["safety_distance"], dt)
            _update_summary(summary["pair"], scores, pair_labels, record["tick"], dt)
        if obstacles:
            scores = score_hold_clearance(p[:, None, :], u[:, None, :], centers, np.zeros_like(centers), radii, dt)
            _update_summary(summary["obstacle"], scores, obstacle_labels, record["tick"], dt)
        summary["holds_scored"] += 1
    return summary
