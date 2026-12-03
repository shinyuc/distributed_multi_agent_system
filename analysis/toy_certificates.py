"""Selected-row Proposition P certificates with separate KKT sign checks; exact 2-D min-norm QP.

Rows use the repository convention A_raw u <= b_raw, i.e. g = A u + ell <= 0 with ell = -b_raw.
For a selection I with full row rank and prescribed slack eta >= 0, Proposition P constructs

    lambda_I = (A_I A_I^T)^{-1} (ell_I + eta),    u_cert = -A_I^T lambda_I,

so that g_I(u_cert) = -eta. P passes when the box holds and every omitted row satisfies
g_J(u_cert) <= 0; this certifies FEASIBILITY only. Stationarity u + A^T lambda = 0 holds by
construction with lambda_J = 0, so u_cert is additionally the unique minimizer of the local QP
iff lambda_I >= 0 and complementarity holds (lambda_j = 0 wherever eta_j > 0). That sign check
is reported separately ("kkt") and never inferred from feasibility.

Switching rule (solver independent, uses no OSQP output): try I={CLF} with eta=(-ell_CLF)_+.
If its witness violates an obstacle row, that row is necessarily active at the true minimizer;
then try I={CLF, most violated obstacle} with eta=0. Failure of a selection is NOT local-QP
infeasibility; use an LP for feasibility.

Floating-point checks only; they are not interval proofs.
"""
from __future__ import annotations

import itertools

import numpy as np

PASS = "pass"


def _norms(A):
    return np.hypot(A[:, 0], A[:, 1])


def normalized(A, g):
    nrm = _norms(A)
    return np.divide(g, nrm, out=np.array(g, dtype=float, copy=True), where=nrm > 0)


def exact_min_norm_qp(A, b, feas_tol=1e-11):
    """Exact minimizer of 1/2|u|^2 s.t. A u <= b in R^2, or None if no candidate is feasible.

    The minimizer is the origin, the projection onto one constraint line, or a vertex, so the
    minimum-norm feasible candidate is the unique minimizer.
    """
    A, b = np.asarray(A, float), np.asarray(b, float)
    nrm = _norms(A)

    def feasible(u):
        g = A @ u - b
        scale = np.maximum(nrm * max(1.0, float(np.hypot(*u))), np.abs(b))
        return bool(np.all(g <= feas_tol * np.maximum(scale, 1e-300)))

    candidates = [np.zeros(2)]
    for j in range(len(b)):
        if nrm[j] > 0 and b[j] < 0:
            candidates.append(A[j] * (b[j] / nrm[j] ** 2))
    for j, k in itertools.combinations(range(len(b)), 2):
        M = A[[j, k]]
        det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
        if nrm[j] > 0 and nrm[k] > 0 and abs(det) > 1e-14 * nrm[j] * nrm[k]:
            candidates.append(np.linalg.solve(M, b[[j, k]]))
    best = None
    for u in candidates:
        if feasible(u) and (best is None or u @ u < best @ best):
            best = u
    return best


def selected_certificate(A, b, sel, u_max, eta=None, tol=1e-9, kkt_tol=0.0):
    """Proposition P for row indices `sel` with slack `eta` (default 0), plus KKT signs.

    Rows are scaled to unit norm before solving (u_cert is invariant; avoids squaring tiny
    gradients). Multipliers are returned for normalized rows ("lambda_normalized") and for the
    raw repository rows ("lambda_raw" = lambda_normalized / ||a_j||); their signs agree.
    """
    A, b = np.asarray(A, float), np.asarray(b, float)
    sel = np.asarray(sel, int)
    m = len(b)
    eta = np.zeros(len(sel)) if eta is None else np.asarray(eta, float)
    nrm = _norms(A)
    out = dict(selection=sel.tolist(), eta=eta.tolist(), status=None, kkt=None, u=np.full(2, np.nan),
               residual=np.full(m, np.nan), normalized_residual=np.full(m, np.nan),
               sigma_min_normalized=np.nan, sigma_min_raw=np.nan, lambda_normalized=np.full(len(sel), np.nan),
               lambda_raw=np.full(len(sel), np.nan), box_slack=np.nan, min_omitted_slack=np.nan,
               max_selected_abs_residual=np.nan, violated_rows=[])
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b)) and np.all(np.isfinite(eta))) or np.any(eta < 0):
        out["status"] = "unresolved_nonfinite"
        return out
    if len(sel) == 0:
        u = np.zeros(2)
    else:
        if np.any(nrm[sel] == 0):
            out["status"] = "rank_deficient_selection"
            out["sigma_min_normalized"] = 0.0
            return out
        An = A[sel] / nrm[sel, None]
        rhs = (-b[sel] + eta) / nrm[sel]  # (ell_I + eta) / ||a_I||, with eta in raw row units
        sv = np.linalg.svd(An, compute_uv=False)
        out["sigma_min_normalized"] = float(sv[-1])
        out["sigma_min_raw"] = float(np.linalg.svd(A[sel], compute_uv=False)[-1])
        if len(sel) > 2 or sv[-1] <= 1e-12 * sv[0]:
            out["status"] = "rank_deficient_selection"
            return out
        lam_n = np.linalg.solve(An @ An.T, rhs)
        u = -An.T @ lam_n
        out["lambda_normalized"] = lam_n
        out["lambda_raw"] = lam_n / nrm[sel]
    g = A @ u - b
    gn = normalized(A, g)
    omitted = np.setdiff1d(np.arange(m), sel)
    constant = nrm == 0
    box_ok = bool(np.all(np.isfinite(u))) and float(np.max(np.abs(u))) <= u_max + tol
    bad = [int(j) for j in omitted if (constant[j] and g[j] > 0) or (not constant[j] and gn[j] > tol)]
    out.update(u=u, residual=g, normalized_residual=gn, box_slack=float(u_max - np.max(np.abs(u))),
               min_omitted_slack=float(np.min(-gn[omitted])) if len(omitted) else np.inf,
               max_selected_abs_residual=float(np.max(np.abs(g[sel] + eta) / nrm[sel])) if len(sel) else 0.0,
               violated_rows=bad)
    if not box_ok:
        out["status"] = "fails_box"
    elif bad:
        out["status"] = "fails_omitted_row"
    else:
        out["status"] = PASS
    if out["status"] == PASS:
        lam = out["lambda_normalized"] if len(sel) else np.zeros(0)
        nonneg = bool(np.all(lam >= -kkt_tol))
        complementary = bool(np.all((eta == 0) | (np.abs(lam) <= kkt_tol)))
        out["kkt"] = "optimal" if (nonneg and complementary) else "feasible_not_optimal"
    return out


def switching_certificate(qp, q, u_max, tol=1e-9):
    """CLF-only certificate, else CLF + most-violated obstacle (eta=0). See module docstring.

    The CLF-only branch reproduces analysis.analyze_toy_examples.proposition_p semantics:
    eta=(-ell_CLF)_+, empty selection only for an exactly inactive CLF (q<=0, zero gradient),
    and 'unresolved' for an underflowed gradient with q>0.
    """
    A = np.asarray(qp.A_raw, float)
    b = np.asarray(qp.b_raw, float)
    labels = list(qp.row_labels)
    k_clf = next(k for k, label in enumerate(labels) if label.startswith("clf("))
    obstacles = [k for k, label in enumerate(labels) if label.startswith("obstacle(")]
    ell = -b[k_clf]
    if _norms(A[[k_clf]])[0] == 0:
        if q > 0:
            res = selected_certificate(A, b, [], u_max, tol=tol)
            res.update(status="unresolved_clf_underflow", kkt=None, rule="clf_only")
            return res
        first = selected_certificate(A, b, [], u_max, tol=tol)
        first["rule"] = "empty_inactive_clf"
    else:
        first = selected_certificate(A, b, [k_clf], u_max, eta=[max(-ell, 0.0)], tol=tol)
        first["rule"] = "clf_only"
    first["clf_only_status"] = first["status"]
    if first["status"] == PASS:
        return first
    violated_obstacles = [k for k in obstacles if k in first["violated_rows"]]
    if not violated_obstacles or first["status"] not in ("fails_omitted_row", "fails_box"):
        first["rule"] += "_no_obstacle_alternative"
        return first
    near = max(violated_obstacles, key=lambda k: first["normalized_residual"][k])
    second = selected_certificate(A, b, [k_clf, near], u_max, eta=[0.0, 0.0], tol=tol)
    second.update(rule="clf_plus_obstacle", near_obstacle_row=int(near), clf_only_status=first["status"],
                  clf_only_violated_rows=first["violated_rows"])
    return second
