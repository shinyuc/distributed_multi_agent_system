"""Computer-assisted interval verification for the obstacle-active symmetric example (exact flow).

AUDITED VERSION (2026-11-16, r25). Self-contained, no new dependency: outward-rounded interval
arithmetic on Python's ``decimal`` module (libmpdec).

* + - * / are evaluated in ROUND_FLOOR (lower endpoint) and ROUND_CEILING (upper endpoint)
  contexts, so each endpoint is a directed rounding of the exact real result.
* exp, ln, sqrt: the decimal specification and the Python documentation state that these are
  correctly rounded (ROUND_HALF_EVEN, error <= 1/2 ulp). Each result is widened by one unit in
  the last place (next_minus / next_plus), and the functions are monotone, so endpoint
  evaluation encloses the range. This correct-rounding property is part of the trust base.
* A check "f < 0 on [a, b]" passes only if every leaf of an adaptive bisection cover of [a, b]
  gives an enclosure of f with upper endpoint < 0 (analogously for > 0). Cover endpoints are
  exact decimals shared by adjacent leaves; the last endpoint equals b exactly.
* Reported bounds are rounded OUTWARD to 8 significant digits (upper bounds up, lower bounds
  down). Angles in degrees are floating-point displays of certified cos/sin enclosures and are
  labelled "display" (not certified).

The analytical reductions that make the verification finite (phase structure, explicit sliding
arc, derivative identities, symmetry, regularity) are proved in the r25 LaTeX note and in
experiments/toy_examples/obstacle_active_analysis.md. Notation (agent 1 = code agent 0, upper;
agent 2 is its reflection; allocation z = 0): V = q = |x|^2 - 1/2, X = V + 1/2,
omega(V) = gamma3 V^2/(2(V+1)), F(V) = 1/V - ln V, H = |x-s|^2 - r^2, P = |x-s|^2,
m = x.(x-s), B = omega*m - H*X (the obstacle-row residual of the CLF-only control is 2B/X),
Delta = X*P - m^2 = (x cross (x-s))^2.
"""
from __future__ import annotations

import argparse
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, getcontext
import inspect
import json
import math
from pathlib import Path
import time

PREC = 50
_DN = Context(prec=PREC, rounding=ROUND_FLOOR, Emin=-999999, Emax=999999)
_UP = Context(prec=PREC, rounding=ROUND_CEILING, Emin=-999999, Emax=999999)
_NE = Context(prec=PREC, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999)
getcontext().prec = PREC + 10  # used only to place cover/bisection points (exact decimals)


class Iv:
    """Closed interval [lo, hi] with Decimal endpoints and outward rounding."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo = lo if isinstance(lo, Decimal) else Decimal(str(lo))
        hi = lo if hi is None else (hi if isinstance(hi, Decimal) else Decimal(str(hi)))
        if not lo <= hi:
            raise ValueError(f"empty interval [{lo}, {hi}]")
        self.lo, self.hi = lo, hi

    @staticmethod
    def of(v):
        return v if isinstance(v, Iv) else Iv(v)

    def __add__(self, o):
        o = Iv.of(o); return Iv(_DN.add(self.lo, o.lo), _UP.add(self.hi, o.hi))
    __radd__ = __add__

    def __sub__(self, o):
        o = Iv.of(o); return Iv(_DN.subtract(self.lo, o.hi), _UP.subtract(self.hi, o.lo))

    def __rsub__(self, o):
        return Iv.of(o) - self

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __mul__(self, o):
        o = Iv.of(o)
        pairs = [(a, b) for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        return Iv(min(_DN.multiply(a, b) for a, b in pairs), max(_UP.multiply(a, b) for a, b in pairs))
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Iv.of(o)
        if o.lo <= 0 <= o.hi:
            raise ZeroDivisionError("divisor interval contains zero")
        pairs = [(a, b) for a in (self.lo, self.hi) for b in (o.lo, o.hi)]
        return Iv(min(_DN.divide(a, b) for a, b in pairs), max(_UP.divide(a, b) for a, b in pairs))

    def __rtruediv__(self, o):
        return Iv.of(o) / self

    def sq(self):
        if self.lo >= 0:
            return Iv(_DN.multiply(self.lo, self.lo), _UP.multiply(self.hi, self.hi))
        if self.hi <= 0:
            return Iv(_DN.multiply(self.hi, self.hi), _UP.multiply(self.lo, self.lo))
        return Iv(Decimal(0), max(_UP.multiply(self.lo, self.lo), _UP.multiply(self.hi, self.hi)))

    def abs(self):
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return Iv(Decimal(0), max(-self.lo, self.hi))

    def hull(self, o):
        return Iv(min(self.lo, o.lo), max(self.hi, o.hi))

    def width(self):
        return _UP.subtract(self.hi, self.lo)

    def mid(self):
        """Midpoint (for tests/display only; never used to certify a bound)."""
        return _NE.divide(_NE.add(self.lo, self.hi), 2)

    def __repr__(self):
        return f"[{self.lo}, {self.hi}]"


def exp(x):
    return Iv(_NE.exp(x.lo).next_minus(_NE), _NE.exp(x.hi).next_plus(_NE))


def ln(x):
    if x.lo <= 0:
        raise ValueError("ln of nonpositive interval")
    return Iv(_NE.ln(x.lo).next_minus(_NE), _NE.ln(x.hi).next_plus(_NE))


def sqrt(x):
    if x.lo < 0:
        raise ValueError("sqrt of negative interval")
    return Iv(max(_NE.sqrt(x.lo).next_minus(_NE), Decimal(0)), _NE.sqrt(x.hi).next_plus(_NE))


def lo_str(v, sig=8):
    """Outward (downward) rounding of a certified lower bound for reporting."""
    return str(Context(prec=sig, rounding=ROUND_FLOOR).plus(v))


def hi_str(v, sig=8):
    """Outward (upward) rounding of a certified upper bound for reporting."""
    return str(Context(prec=sig, rounding=ROUND_CEILING).plus(v))


def enclosure(iv, sig=22):
    """Outward-rounded short enclosure [lo, hi] as strings, plus its exact width."""
    return dict(lo=lo_str(iv.lo, sig), hi=hi_str(iv.hi, sig), width=hi_str(iv.width(), 3))


D = lambda s: Iv(Decimal(s))
# ------------------------------------------------------------------ exact parameters (decimal)
GAMMA, G1, G2, D0, C_BOX = D("0.04"), D("2"), D("2"), D("0.2"), D("1")
DC, EPSC, CHI = D("2.1"), D("0.1"), D("0.1")
X0 = (D("-2"), D("0.4"))
S = (D("-1.6"), D("0.26"))           # near obstacle of agent 1 (code obstacle 0)
SF = (D("-1.6"), D("-0.26"))         # far obstacle of agent 1 (code obstacle 1)
R_OBS = D("0.22")
DTH = DC - EPSC                       # D = d_c - eps_c = 2
CW = ln(D("2")) / DTH.sq().sq()       # 1/sigma = ln 2 / D^4
S2 = S[0].sq() + S[1].sq()            # |s|^2 = 2.6276 exactly
NS = sqrt(S2)
SH = (S[0] / NS, S[1] / NS)           # s/|s|
NU = (SH[1], -SH[0])                  # unit normal to s/|s| pointing away from the symmetry axis


def F(q):
    return 1 / q - ln(q)


def alpha(q):
    """omega(V) = gamma3 V^2 / (2(V+1)): CLF row tight <=> x.u = -omega(V)."""
    return GAMMA * q.sq() / (2 * (q + 1))


def alpha_prime(q):
    return GAMMA * q * (q + 2) / (2 * (q + 1).sq())


Q0 = X0[0].sq() + X0[1].sq() - D("0.5")   # V(0) = 3.66
F0 = F(Q0)


def time_of(q):
    """Exact-flow time at which V(t)=q: F(V(t)) = F(V0) + gamma3 t in every phase (CLF row tight)."""
    return (F(q) - F0) / GAMMA


def rows_at(x, u):
    """Agent-1 residuals (g<=0) of the rows not selected by the certificate, at z=0, normalized
    by the row-gradient norm, plus the safe-set quantities used by Lemma L1."""
    xi, y = x
    ux, uy = u
    d = 2 * y                                                    # |x1 - x2| for x2 = S x1
    h = exp(-1 / (DC - d))                                       # communication weight h_{1,2}
    pair_bracket = -4 * y * uy - 4 * y.sq() + D0.sq()            # g_pair / h_{1,2}
    pair_norm = 4 * h * y                                        # |-2 h (x1 - x2)|
    E = exp(CW * (4 - d.sq()).sq())
    lam2 = 2 * (E - 1)
    conn_coef = 16 * CW * E * (4 - d.sq()) * y                   # |d lambda2 / d x1|
    conn = conn_coef * uy - (lam2 - CHI) / 2
    ef = (xi - SF[0], y - SF[1])
    Hf = ef[0].sq() + ef[1].sq() - R_OBS.sq()
    far = -2 * (ef[0] * ux + ef[1] * uy) - G2 * Hf
    far_norm = 2 * sqrt(ef[0].sq() + ef[1].sq())
    return dict(pair_norm_res=pair_bracket * h / pair_norm, conn_norm_res=conn / conn_coef,
                far_norm_res=far / far_norm, ux=ux, uy=uy, y=y, d=d, d_minus_2=d - 2,
                d_minus_d0=d - D0, lam2=lam2, lam2_minus_chi=lam2 - CHI, Hf=Hf)


def box_res(u):
    ax, ay = u[0].abs(), u[1].abs()
    return Iv(max(ax.lo, ay.lo), max(ax.hi, ay.hi)) - C_BOX


# ------------------------------------------------------------------ radial phases (I and III)
def radial(R, e, p):
    """CLF-only radial motion x = R e (|e|=1), p = s.e, u = -(omega/X) x."""
    q = R.sq() - D("0.5")
    X = R.sq()
    a = alpha(q)
    m = X - R * p
    H = X - 2 * R * p + S2 - R_OBS.sq()
    B = a * m - H * X
    kappa = a / X
    x = (R * e[0], R * e[1])
    u = (-kappa * x[0], -kappa * x[1])
    out = rows_at(x, u)
    out.update(q=q, B=B, H=H, obs_norm_res=(2 * B / X) / (2 * sqrt(H + R_OBS.sq())), box_res=box_res(u),
               mu_clf=kappa)
    return out


def b_prime_R(R, p):
    """d/dR of b(R) = omega(R^2-1/2)(R^2-Rp) - (R^2-2Rp+|s|^2-r^2) R^2 along a ray."""
    q = R.sq() - D("0.5")
    m = R.sq() - R * p
    H = R.sq() - 2 * R * p + S2 - R_OBS.sq()
    return 2 * R * alpha_prime(q) * m + alpha(q) * (2 * R - p) - (2 * R - 2 * p) * R.sq() - 2 * R * H


def B_ray(R, p):
    q = R.sq() - D("0.5")
    return alpha(q) * (R.sq() - R * p) - (R.sq() - 2 * R * p + S2 - R_OBS.sq()) * R.sq()


# ------------------------------------------------------------------ sliding phase (II)
class Activation:
    def __init__(self, Ra):
        self.R = Ra
        self.q = Ra.sq() - D("0.5")
        self.H = Ra.sq() - 2 * Ra * P_RAY0 + S2 - R_OBS.sq()
        self.F = F(self.q)


def sliding(q, act, need_u=True):
    """Explicit sliding arc at V = q (Lemma L3): X = q + 1/2, P = r^2 + H_a exp(-50 (F(q) - F(q_a)))."""
    X = q + D("0.5")
    a = alpha(q)
    Phi = exp(-(2 / GAMMA) * (F(q) - act.F))      # = e^{-2(t - t_a)}
    H = act.H * Phi
    P = R_OBS.sq() + H                             # |x - s|^2
    m = (X - S2 + P) / 2                           # x.(x - s)
    B = a * m - H * X
    Delta = X * P - m.sq()
    Bdot = -a.sq() - 2 * a * alpha_prime(q) * m + H * (a + 2 * X)   # dB/dt along the arc
    mu_c_num = a * P - m * H
    out = dict(q=q, X=X, P=P, H=H, m=m, B=B, Delta=Delta, Bdot=Bdot, mu_c_num=mu_c_num)
    if not need_u:
        return out
    rho = sqrt(P)
    cph = (X - S2 - P) / (2 * rho * NS)
    sph = sqrt(1 - cph.sq())
    e = (rho * (cph * SH[0] + sph * NU[0]), rho * (cph * SH[1] + sph * NU[1]))
    x = (S[0] + e[0], S[1] + e[1])
    det = x[0] * e[1] - x[1] * e[0]                # x cross (x - s)
    u = ((-a * e[1] + x[1] * H) / det, (a * e[0] - x[0] * H) / det)
    sig = exp(-1 / q)                              # h_1(x_1) = e^{-1/V}
    c1 = 2 * sig * (1 + 1 / q)                     # grad W = c1 x
    smin_raw_lb = 2 * c1 * sqrt(Delta) / sqrt(c1.sq() * X + 4 * P)   # |det A_I| / ||A_I||_F
    out.update(rows_at(x, u))
    out.update(x=x, u=u, cos_phi=cph, sin_phi=sph, det=det, box_res=box_res(u), smin_raw_lb=smin_raw_lb,
               sin_grad=sqrt(Delta / (X * P)), cos_grad=m / sqrt(X * P), mu_o=B / Delta, mu_c=mu_c_num / Delta,
               clf_identity=x[0] * u[0] + x[1] * u[1] + a, obs_identity=e[0] * u[0] + e[1] * u[1] + H,
               c1=c1)
    return out


# ------------------------------------------------------------------ adaptive cover and roots
def cover(lo, hi, fn, checks, n0=64, max_depth=40):
    """Verify every (key, sign) in `checks` on [lo, hi] by adaptive bisection.

    Returns (ok, stats, worst): worst[key] is the extremal certified endpoint over the cover
    (upper endpoint for '<0', lower endpoint for '>0'), as a Decimal.
    """
    lo, hi = Decimal(lo), Decimal(hi)
    cuts = [lo + (hi - lo) * k / n0 for k in range(n0)] + [hi]
    stack = [(cuts[k], cuts[k + 1], 0) for k in range(n0)]
    worst = {key: None for key, _ in checks}
    leaves = maxdepth = 0
    while stack:
        a, b, depth = stack.pop()
        try:
            r = fn(Iv(a, b))
            ok = all((r[key].hi < 0) if sign == "<0" else (r[key].lo > 0) for key, sign in checks)
        except (ZeroDivisionError, ValueError):
            ok = False
        if not ok:
            if depth >= max_depth:
                return False, dict(failed_at=[str(a), str(b)], leaves=leaves), worst
            mid = (a + b) / 2
            stack += [(a, mid, depth + 1), (mid, b, depth + 1)]
            continue
        leaves += 1
        maxdepth = max(maxdepth, depth)
        for key, sign in checks:
            v = r[key].hi if sign == "<0" else r[key].lo
            if worst[key] is None or (v > worst[key] if sign == "<0" else v < worst[key]):
                worst[key] = v
    return True, dict(leaves=leaves, max_depth=maxdepth), worst


def bisect_root(fn, lo, hi, positive_at_lo, iters=400, target=Decimal("1e-38")):
    """Shrink [lo, hi] keeping certified, opposite signs of fn at both ends (fn on point intervals)."""
    lo, hi = Decimal(lo), Decimal(hi)

    def sgn(v):
        r = fn(Iv(v))
        return 1 if r.lo > 0 else (-1 if r.hi < 0 else 0)
    want = (1, -1) if positive_at_lo else (-1, 1)
    if (sgn(lo), sgn(hi)) != want:
        raise AssertionError("initial bracket signs not certified")
    for _ in range(iters):
        if hi - lo < target:
            break
        mid = _NE.divide(_NE.add(lo, hi), 2)
        s = sgn(mid)
        if s == 0:
            break
        if s == want[0]:
            lo = mid
        else:
            hi = mid
    if (sgn(lo), sgn(hi)) != want:
        raise AssertionError("final bracket signs not certified")
    return lo, hi


R0 = sqrt(Q0 + D("0.5"))
DHAT = (X0[0] / R0, X0[1] / R0)
P_RAY0 = S[0] * DHAT[0] + S[1] * DHAT[1]
INNER = sqrt(D("0.5"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    rep = dict(version="audited r25 (2026-11-16)",
               method=f"outward-rounded decimal interval arithmetic, prec={PREC}, adaptive bisection covers",
               trust_base=["Python decimal / libmpdec: directed rounding of + - * / in FLOOR/CEILING contexts",
                           "correct rounding (<=1/2 ulp, HALF_EVEN) of Decimal.exp, ln, sqrt; widened by 1 ulp",
                           "transcription of the local-QP rows (tested against controller.local_qp in "
                           "tests/test_toy_certificates.py)",
                           "the analytic lemmas L1-L6 and the derivative identities stated in the note"],
               parameters=dict(gamma3="0.04", gamma1="2", gamma2="2", d0="0.2", c="1", dc="2.1", eps_c="0.1",
                               chi="0.1", epsilon="0.5", x0=["-2", "0.4"], s1=["-1.6", "0.26"], s2=["-1.6", "-0.26"],
                               r="0.22"),
               checks={})
    failed = []

    def record(cid, ok, domain, stats=None, bounds=None, kind="certified", note=""):
        line = inspect.currentframe().f_back.f_lineno
        rep["checks"][cid] = dict(verified=bool(ok), kind=kind, domain=domain, code=f"{Path(__file__).name}:{line}",
                                  stats=stats or {}, bounds=bounds or {}, note=note)
        if not ok:
            failed.append(cid)

    def rec_cover(cid, domain, lo, hi, fn, checks, note="", **kw):
        line = inspect.currentframe().f_back.f_lineno
        ok, stats, worst = cover(lo, hi, fn, checks, **kw)
        bounds = {k: (None if worst[k] is None else ("<= " + hi_str(worst[k]) if s == "<0" else ">= " + lo_str(worst[k])))
                  for k, s in checks}
        rep["checks"][cid] = dict(verified=ok, kind="certified", domain=domain, code=f"{Path(__file__).name}:{line}",
                                  stats=stats, bounds=bounds, note=note)
        if not ok:
            failed.append(cid)

    # ================= activation: first zero of b along the initial ray
    Rlo, Rhi = bisect_root(lambda R: B_ray(R, P_RAY0), "1.84", "1.85", positive_at_lo=True)
    Ra = Iv(Rlo, Rhi)
    bp = b_prime_R(Ra, P_RAY0)
    record("A1_activation_root_isolated", bp.hi < 0, "R in [R_a^-, R_a^+]",
           bounds={"b(R_a^-) > 0 > b(R_a^+)": "certified signs", "b'": "<= " + hi_str(bp.hi)},
           note="certified sign change and b' < 0 on the enclosure: unique zero R_a")
    act = Activation(Ra)
    ta = time_of(act.q)
    xa = (DHAT[0] * Ra, DHAT[1] * Ra)
    ea = (xa[0] - S[0], xa[1] - S[1])
    side = ea[0] * NU[0] + ea[1] * NU[1]
    record("A2_activation_on_outer_side", side.lo > 0, "point x_a",
           bounds={"(x_a - s).nu": ">= " + lo_str(side.lo)},
           note="selects the branch sin(phi) > 0 of Lemma L3; with |x|, |x-s| fixed this identifies x_II(t_a) = x_a")
    ma = xa[0] * ea[0] + xa[1] * ea[1]
    record("A3_activation_inner_product_positive", ma.lo > 0 and act.H.lo > 0, "point x_a",
           bounds={"m_a = x_a.(x_a-s)": ">= " + lo_str(ma.lo), "H_a": ">= " + lo_str(act.H.lo)})
    # ================= phase I (radial along d_hat), R in [R_a, R_0]
    Rmid = Ra.hi + Decimal("0.001")
    rec_cover("I1a_bprime_negative_right_of_activation", "R in [R_a^-, R_a^+ + 1e-3]", str(Ra.lo), str(Rmid),
              lambda R: dict(bp=b_prime_R(R, P_RAY0)), [("bp", "<0")], n0=16,
              note="with b(R_a)=0 gives b<0 on (R_a, R_a^+ + 1e-3] (near obstacle row strictly slack)")
    rec_cover("I1b_near_obstacle_row_strict", "R in [R_a^+ + 1e-3, R_0]", str(Rmid), str(R0.hi),
              lambda R: radial(R, DHAT, P_RAY0), [("B", "<0"), ("obs_norm_res", "<0")], n0=64)
    rec_cover("I2_other_rows_strict_and_safe_set", "R in [R_a^-, R_0]", str(Ra.lo), str(R0.hi),
              lambda R: radial(R, DHAT, P_RAY0),
              [("pair_norm_res", "<0"), ("conn_norm_res", "<0"), ("far_norm_res", "<0"), ("box_res", "<0"),
               ("mu_clf", ">0"), ("H", ">0"), ("Hf", ">0"), ("d_minus_d0", ">0"), ("lam2_minus_chi", ">0"),
               ("y", ">0"), ("d_minus_2", "<0")], n0=64)
    # ================= exit: first zero of B along the sliding arc after activation
    q_tan = S2 - R_OBS.sq() - D("0.5")    # 2.0792 exactly: tangent level ||x||^2 = |s|^2 - r^2
    qe_lo, qe_hi = bisect_root(lambda q: sliding(q, act, need_u=False)["B"], q_tan.lo - Decimal("1e-6"),
                               q_tan.lo + Decimal("1e-3"), positive_at_lo=False)
    qe = Iv(qe_lo, qe_hi)
    te = time_of(qe)
    qx = q_tan.lo + Decimal("0.01")
    rec_cover("II1_Bdot_negative_near_exit", "V in [V_e^-, V_tan + 0.01]", str(qe.lo), str(qx),
              lambda q: sliding(q, act, need_u=False), [("Bdot", "<0")], n0=16,
              note="B strictly decreasing in t there: the certified sign change isolates the unique zero V_e")
    bqx = sliding(Iv(qx), act, need_u=False)["B"]
    record("II2_B_positive_at_V_tan_plus_0.01", bqx.lo > 0, "point", bounds={"B": ">= " + lo_str(bqx.lo)})
    delta = Decimal("0.01")
    rec_cover("II3_Bdot_positive_near_activation", "V in [V_a^- - 0.01, V_a^+]", str(act.q.lo - delta),
              str(act.q.hi), lambda q: sliding(q, act, need_u=False), [("Bdot", ">0")], n0=32,
              note="with B(V_a)=0 gives B>0 on [V_a - 0.01, V_a): obstacle multiplier positive after activation")
    rec_cover("II4_B_positive_interior", "V in [V_tan + 0.01, V_a^- - 0.01]", str(qx), str(act.q.lo - delta),
              lambda q: sliding(q, act, need_u=False), [("B", ">0")], n0=256)
    rec_cover("II5_closed_arc_rank_kkt_rows_safe_set", "V in [V_e^-, V_a^+] (closed arc incl. both switching instants)",
              str(qe.lo), str(act.q.hi), lambda q: sliding(q, act),
              [("Delta", ">0"), ("sin_phi", ">0"), ("det", "<0"), ("mu_c_num", ">0"), ("smin_raw_lb", ">0"),
               ("sin_grad", ">0"), ("pair_norm_res", "<0"), ("conn_norm_res", "<0"), ("far_norm_res", "<0"),
               ("box_res", "<0"), ("H", ">0"), ("Hf", ">0"), ("d_minus_d0", ">0"), ("lam2_minus_chi", ">0"),
               ("y", ">0"), ("d_minus_2", "<0")], n0=512)
    # consistency (not used by the proof): the arc formula at V_a reproduces x_a
    xa2 = sliding(act.q, act)["x"]
    gap = max((xa2[k] - xa[k]).abs().hi for k in range(2))
    record("II6_consistency_arc_start_equals_x_a", gap < Decimal("1e-30"), "point V_a", kind="consistency",
           bounds={"|x_II(V_a) - x_a|_inf (enclosure upper end)": hi_str(gap)},
           note="identity follows analytically from A2 (two circles meet in two mirror points); this is a sanity check")
    # switching-instant values (point enclosures)
    pts = {}
    for name, qq in (("activation", act.q), ("exit", qe)):
        r = sliding(qq, act)
        pts[name] = dict(V=enclosure(qq), Delta=enclosure(r["Delta"], 10), sin_grad=enclosure(r["sin_grad"], 10),
                         cos_x_xms=enclosure(r["cos_grad"], 10), m=enclosure(r["m"], 10), H=enclosure(r["H"], 10),
                         sigma_min_raw_lower=lo_str(r["smin_raw_lb"].lo), mu_obstacle=enclosure(r["mu_o"], 5),
                         mu_clf=enclosure(r["mu_c"], 10), u=[enclosure(r["u"][0], 12), enclosure(r["u"][1], 12)])
    rep["switching_instants"] = pts
    ex = sliding(qe, act)
    record("II7_exit_not_orthogonal_m_e_positive", ex["m"].lo > 0 and ex["cos_grad"].lo > 0, "point V_e",
           bounds={"m_e = x_e.(x_e - s)": f"in [{lo_str(ex['m'].lo)}, {hi_str(ex['m'].hi)}]",
                   "cos angle(x_e, x_e - s)": f"in [{lo_str(ex['cos_grad'].lo)}, {hi_str(ex['cos_grad'].hi)}]",
                   "1 - sin angle": f"in [{lo_str((1 - ex['sin_grad']).lo, 4)}, {hi_str((1 - ex['sin_grad']).hi, 4)}]"},
           note="B(V_e)=0 and H_e>0 give m_e = H_e X_e/omega_e > 0: grad W . grad h_obs > 0, not orthogonal")
    record("II8_exit_before_tangent_level", (qe - q_tan).lo > 0, "point V_e",
           bounds={"V_e - V_tan": f"in [{lo_str((qe - q_tan).lo)}, {hi_str((qe - q_tan).hi)}]"})
    # ================= phase III (radial along e_hat = x_e/|x_e|), R in [1/sqrt2, R_e]
    xe = ex["x"]
    Re = sqrt(qe + D("0.5"))
    ehat = (xe[0] / Re, xe[1] / Re)
    pe = S[0] * ehat[0] + S[1] * ehat[1]
    Hmin_direct = S2 - pe.sq() - R_OBS.sq()
    Hmin_formula = ex["H"] - ex["m"].sq() / ex["X"]
    record("III1_exit_ray_clears_obstacle", Hmin_direct.lo > 0 and Hmin_formula.lo > 0, "exit ray",
           bounds={"H_min (direct)": f"in [{lo_str(Hmin_direct.lo)}, {hi_str(Hmin_direct.hi)}]",
                   "H_min = H_e - m_e^2/X_e": f"in [{lo_str(Hmin_formula.lo)}, {hi_str(Hmin_formula.hi)}]"})
    bp3 = b_prime_R(pe.hull(Re), pe)
    record("III2a_bprime_positive_on_[p_e,R_e]", bp3.lo > 0 and (Re - pe).lo > 0, "R in [p_e, R_e]",
           bounds={"b'": ">= " + lo_str(bp3.lo), "R_e - p_e": ">= " + lo_str((Re - pe).lo)},
           note="with b(R_e)=0 gives b<0 on [p_e, R_e)")
    rec_cover("III2b_near_obstacle_row_strict_inside_p_e", "R in [1/sqrt2, p_e]", str(INNER.lo), str(pe.lo),
              lambda R: radial(R, ehat, pe), [("B", "<0")], n0=64, max_depth=70,
              note="also analytic (Lemma L6): omega>=0, R^2-Rp<=0, H>=H_min>0")
    rec_cover("III3_other_rows_strict_and_safe_set", "R in [1/sqrt2, R_e] (all t >= t_e incl. t -> inf)",
              str(INNER.lo), str(Re.hi), lambda R: radial(R, ehat, pe),
              [("pair_norm_res", "<0"), ("conn_norm_res", "<0"), ("far_norm_res", "<0"), ("box_res", "<0"),
               ("Hf", ">0"), ("d_minus_d0", ">0"), ("lam2_minus_chi", ">0"), ("y", ">0"), ("d_minus_2", "<0")], n0=64)
    record("III4_exit_before_target_entry", qe.lo > Decimal("0.5"), "point")
    clearance = Hmin_formula / (sqrt(R_OBS.sq() + Hmin_formula) + R_OBS)
    record("S1_exact_flow_min_surface_clearance", clearance.lo > 0, "all t (inf of H attained on the exit ray)",
           bounds={"sqrt(r^2+H_min) - r": f"in [{lo_str(clearance.lo)}, {hi_str(clearance.hi)}]"},
           note="H decreases in phase I toward H_a, equals H_a e^{-2(t-t_a)} in phase II, and is >= H_min on the exit ray")
    T_entry = time_of(D("0.5"))
    cos_phi_a = (ea[0] * SH[0] + ea[1] * SH[1]) / sqrt(act.H + R_OBS.sq())
    rep["enclosures"] = dict(
        R_a=enclosure(Ra), V_a=enclosure(act.q), t_a=enclosure(ta), H_a=enclosure(act.H),
        V_e=enclosure(qe), t_e=enclosure(te), duration=enclosure(te - ta), H_e=enclosure(ex["H"]),
        x_e=[enclosure(xe[0]), enclosure(xe[1])], exit_ray_sin_psi=enclosure(ehat[1]),
        T_entry=enclosure(T_entry), cos_phi_a=enclosure(cos_phi_a), cos_phi_e=enclosure(ex["cos_phi"]))
    rep["display_not_certified"] = dict(
        phi_a_deg=math.degrees(math.acos(float(cos_phi_a.lo))), phi_e_deg=math.degrees(math.acos(float(ex["cos_phi"].lo))),
        exit_ray_polar_angle_deg=math.degrees(math.asin(float(ehat[1].lo))),
        tangent_angle_deg=math.degrees(math.acos(-0.22 / math.sqrt(2.6276))),
        note="floating-point acos/asin of certified enclosures; ~1e-13 deg accuracy; not part of the proof")
    rep["all_verified"] = not failed
    rep["failed_checks"] = failed
    rep["elapsed_s"] = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(dict(all_verified=rep["all_verified"], failed=failed, elapsed_s=round(rep["elapsed_s"], 2),
                          enclosures={k: v for k, v in rep["enclosures"].items() if k in ("t_a", "t_e", "T_entry")}),
                     indent=1))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
