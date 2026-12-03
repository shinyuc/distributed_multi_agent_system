"""Switching Proposition P certificates (CLF / CLF + obstacle) with separate KKT sign checks."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from analysis.analyze_toy_examples import analyze, proposition_p, raw_residuals, read_config
from analysis.toy_certificates import exact_min_norm_qp, selected_certificate, switching_certificate
from diagnostics.certificate import CertModel
from diagnostics.feasibility import Tolerances, local_feasibility

REPO = Path(__file__).resolve().parents[1]
TOYS = REPO / "experiments/toy_examples"
OBSTACLE_CFG = TOYS / "configs/same_side_circle_obstacle_active.yaml"
S, R_OBS = np.array([-1.6, 0.26]), 0.22


def _qp(A, b, labels):
    return SimpleNamespace(A_raw=np.asarray(A, float).tolist(), b_raw=list(map(float, b)), row_labels=labels)


def _sliding_state(phi_deg, H=1e-4):
    """Agent 0 on the outer side of obstacle 0 at angle phi from s/|s|; agent 1 mirrored."""
    sh = S / np.linalg.norm(S)
    nu = np.array([sh[1], -sh[0]])
    rho = np.sqrt(R_OBS ** 2 + H)
    phi = np.radians(phi_deg)
    x = S + rho * (np.cos(phi) * sh + np.sin(phi) * nu)
    return np.array([x, x * [1, -1]])


@pytest.fixture(scope="module")
def model():
    return CertModel(read_config(OBSTACLE_CFG))


def test_obstacle_config_differs_only_in_obstacles():
    a = yaml.safe_load(OBSTACLE_CFG.read_text())
    b = yaml.safe_load((TOYS / "configs/same_side_circle_long_approach.yaml").read_text())
    assert a.pop("obstacles") == {"obstacles": [{"center": [-1.6, 0.26], "radius": 0.22},
                                                 {"center": [-1.6, -0.26], "radius": 0.22}]}
    b.pop("obstacles")
    assert a == b


def test_clf_branch_reproduces_proposition_p(model):
    rng = np.random.default_rng(3)
    zero = model.sim.initialize_fast_states()
    checked = 0
    for _ in range(60):
        X = np.array([[-2, .4], [-2, -.4]]) + rng.normal(scale=.3, size=(2, 2))
        rows = model.rows(X)
        for i in range(2):
            qp = rows.local_qp(i, zero)
            p = proposition_p(qp, rows.q[i], 1.0)
            sw = switching_certificate(qp, rows.q[i], 1.0)
            if p["status"] == "pass_with_tolerance":
                assert sw["rule"] == "clf_only" and sw["status"] == "pass" and sw["kkt"] == "optimal"
                np.testing.assert_allclose(sw["u"], p["u"], rtol=1e-12, atol=1e-15)
                checked += 1
            else:
                assert sw["clf_only_status"] != "pass"
    assert checked > 50


@pytest.mark.parametrize("phi", [20, 45, 70, 95])
def test_obstacle_branch_equals_exact_minimizer(model, phi):
    rows = model.rows(_sliding_state(phi))
    qp = rows.local_qp(0, model.sim.initialize_fast_states())
    p = proposition_p(qp, rows.q[0], 1.0)
    assert p["status"] == "fails_selected_certificate"            # CLF-only witness violates obstacle 0 ...
    lp = local_feasibility(np.asarray(qp.A_raw), np.asarray(qp.b_raw), qp.row_labels, 1.0, Tolerances())
    assert lp["s_star"] < -1e-3                                   # ... although the QP is strictly feasible
    sw = switching_certificate(qp, rows.q[0], 1.0)
    assert sw["rule"] == "clf_plus_obstacle" and qp.row_labels[sw["near_obstacle_row"]] == "obstacle(i=0,k=0)"
    assert sw["status"] == "pass" and sw["kkt"] == "optimal"
    assert np.all(sw["lambda_normalized"] > 0) and sw["sigma_min_normalized"] > 0.1
    np.testing.assert_allclose(raw_residuals(qp, sw["u"]), sw["residual"])
    ue = exact_min_norm_qp(np.asarray(qp.A_raw), np.asarray(qp.b_raw))
    np.testing.assert_allclose(sw["u"], ue, atol=1e-14)


def test_feasible_but_not_optimal_and_rank_deficient():
    # CLF-like row u_x <= -0.1 and an obstacle-like row u_x + 0.1 u_y <= -1, box 10:
    # the true minimizer has only the second row active, so I={both} is feasible with lambda_CLF < 0.
    qp = _qp([[1, 0], [1, .1], [1, 0], [-1, 0], [0, 1], [0, -1]], [-.1, -1, 10, 10, 10, 10],
             ["clf(i=0,active)", "obstacle(i=0,k=0)", "actuator(ux<=umax)", "actuator(-ux<=umax)",
              "actuator(uy<=umax)", "actuator(-uy<=umax)"])
    sw = switching_certificate(qp, 1.0, 10.0)
    assert sw["rule"] == "clf_plus_obstacle" and sw["status"] == "pass"
    assert sw["kkt"] == "feasible_not_optimal" and sw["lambda_normalized"][0] < 0
    ue = exact_min_norm_qp(np.asarray(qp.A_raw), np.asarray(qp.b_raw))
    assert np.max(np.abs(ue - sw["u"])) > 1                       # feasible certificate is not the minimizer
    parallel = selected_certificate(np.array([[1., 0], [2., 0]]), np.array([-1., -1.]), [0, 1], 1.0)
    assert parallel["status"] == "rank_deficient_selection" and parallel["kkt"] is None


def test_switching_mode_end_to_end_while_obstacle_active(tmp_path, monkeypatch):
    import controller.distributed_controller as dcm
    import diagnostics.recorder as rec
    import simulation.simulator as sm
    from diagnostics.study48 import run_pilot
    for obj, attr in [(sm.Simulator, "_record_fast_history_snapshot"),
                      (rec.FeasibilityRecorder, "__call__"), (dcm, "build_local_qp_data")]:
        monkeypatch.setattr(obj, attr, getattr(obj, attr))
    monkeypatch.setattr("sys.argv", ["pytest"])
    monkeypatch.chdir(tmp_path)
    cfg = yaml.safe_load(OBSTACLE_CFG.read_text())
    cfg["agents"]["initial_positions"] = np.round(_sliding_state(45), 12).tolist()
    path = tmp_path / "sliding.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    assert run_pilot.main(["--config", str(path), "--out", str(out), "--snapshot-every", "1", "--max-steps", "3"]) == 0
    old = analyze(out, tmp_path / "clf_mode")                      # unchanged default: stop for review
    assert old["analysis_status"] == "stopped_for_review"
    assert old["stop"]["certificate_status"] == "fails_selected_certificate"
    assert old["stop"]["recorder_class"] == "solved"
    new = analyze(out, tmp_path / "switching_mode", certificate="switching")
    assert new["analysis_status"] == "complete" and new["qp_records"] == 6
    assert new["certificate_rule_counts"] == {"clf_plus_obstacle": 6}
    assert new["certificate_kkt_counts"] == {"optimal": 6} and new["certificate_uncertified_qps"] == 0
    assert set(new["certificate_status_counts"]) == {"clf_plus_obstacle:pass:optimal"}
    assert new["min_feasibility_margin"] > 0
    saved = json.loads((tmp_path / "switching_mode/summary.json").read_text())
    assert saved["certificate_mode"] == "switching"


def _proof_states():
    """Phase I, II and III states/controls from the interval transcription (point enclosures)."""
    import analysis.obstacle_active_interval_proof as P
    from decimal import Decimal
    Rlo, Rhi = P.bisect_root(lambda R: P.B_ray(R, P.P_RAY0), "1.84", "1.85", positive_at_lo=True)
    act = P.Activation(P.Iv(Rlo, Rhi))
    mid = lambda v: float(v.mid())
    cases = []
    for qv in ("2.85", "2.5", "2.2", "2.08"):                     # sliding arc (phase II)
        r = P.sliding(P.Iv(Decimal(qv)), act)
        cases.append(("II", (mid(r["x"][0]), mid(r["x"][1])), (mid(r["u"][0]), mid(r["u"][1])), r))
    ex = P.sliding(P.Iv(Decimal("2.0792000000630177342")), act)  # (approximate) exit point
    Re = P.sqrt(ex["q"] + P.D("0.5"))
    ehat = (ex["x"][0] / Re, ex["x"][1] / Re)
    pe = P.S[0] * ehat[0] + P.S[1] * ehat[1]
    for name, e, p, Rs in (("I", P.DHAT, P.P_RAY0, ("2.0", "1.9")), ("III", ehat, pe, ("1.5", "1.0", "0.75"))):
        for Rv in Rs:
            r = P.radial(P.Iv(Decimal(Rv)), e, p)
            x = (mid(e[0]) * float(Rv), mid(e[1]) * float(Rv))
            k = mid(r["mu_clf"])
            cases.append((name, x, (-k * x[0], -k * x[1]), r))
    return cases


def test_interval_proof_formulas_match_repository_rows(model):
    """The interval transcription (phases I, II, III) reproduces the repository local-QP rows."""
    zero = model.sim.initialize_fast_states()
    mid = lambda v: float(v.mid())
    phases = set()
    for phase, x, u, r in _proof_states():
        phases.add(phase)
        X = np.array([x, (x[0], -x[1])])
        qp = model.rows(X).local_qp(0, zero)
        A, b = np.asarray(qp.A_raw), np.asarray(qp.b_raw)
        gn = (A @ np.asarray(u) - b) / np.hypot(*A.T)
        lab = [l.split("(")[0] for l in qp.row_labels]
        assert gn[lab.index("pairwise")] == pytest.approx(mid(r["pair_norm_res"]), abs=1e-12)
        assert gn[lab.index("connectivity")] == pytest.approx(mid(r["conn_norm_res"]), abs=1e-12)
        assert gn[lab.index("obstacle") + 1] == pytest.approx(mid(r["far_norm_res"]), abs=1e-12)
        assert max(gn[[k for k, l in enumerate(lab) if l == "actuator"]]) == pytest.approx(mid(r["box_res"]), abs=1e-12)
        assert abs(gn[lab.index("clf")]) < 1e-12                     # CLF row tight in every phase
        if phase == "II":                                            # obstacle row tight on the arc
            assert abs(gn[lab.index("obstacle")]) < 1e-12
        else:
            assert gn[lab.index("obstacle")] == pytest.approx(mid(r["obs_norm_res"]), abs=1e-12)
    assert phases == {"I", "II", "III"}


def test_multiplier_formulas_match_exact_qp(model):
    """Lemma L2: mu_c=(omega P - m H)/Delta, mu_o=B/Delta equal the exact-QP KKT multipliers."""
    from scipy.optimize import nnls
    zero = model.sim.initialize_fast_states()
    mid = lambda v: float(v.mid())
    for phase, x, u, r in _proof_states():
        X = np.array([x, (x[0], -x[1])])
        qp = model.rows(X).local_qp(0, zero)
        A, b = np.asarray(qp.A_raw), np.asarray(qp.b_raw)
        ue = exact_min_norm_qp(A, b)
        np.testing.assert_allclose(ue, u, atol=1e-13)                # certificate = exact minimizer
        lab = [l.split("(")[0] for l in qp.row_labels]
        kc, ko = lab.index("clf"), lab.index("obstacle")
        nrm = np.hypot(*A.T)
        S = [kc, ko] if phase == "II" else [kc]
        lam, res = nnls((A[S] / nrm[S, None]).T, -ue)
        assert res < 1e-13
        xv = np.asarray(x)
        if phase == "II":   # normalized multipliers = mu * |gradient of the scaled row|
            assert lam[0] == pytest.approx(mid(r["mu_c"]) * np.linalg.norm(xv), rel=1e-9)
            assert lam[1] == pytest.approx(mid(r["mu_o"]) * np.linalg.norm(xv - [-1.6, .26]), rel=1e-9)
            assert lam[1] > 0
        else:
            assert lam[0] == pytest.approx(mid(r["mu_clf"]) * np.linalg.norm(xv), rel=1e-9)


def _reflect(fs):
    """Agent exchange + S=diag(1,-1), obstacle exchange, actuator permutation [+x,+y,-x,-y] -> [0,3,2,1]."""
    import copy
    result = {}
    for i in range(2):
        s = copy.deepcopy(fs[1 - i])
        s.w = (s.w[0], -s.w[1])
        s.z_pair = {1 - i: s.z_pair[i]}
        s.y_pair = {1 - i: s.y_pair[i]}
        s.y_obs = s.y_obs[::-1]
        s.y_u = [s.y_u[j] for j in [0, 3, 2, 1]]
        result[i] = s
    return result


@pytest.mark.parametrize("phi", [30, 80])
def test_projected_dynamics_equivariant_at_obstacle_active_state(model, phi):
    """(18b)-(18f) as implemented commute with the reflection T at an obstacle-active state,
    with nonzero obstacle and actuator duals (exercising every dual force)."""
    from analysis.analyze_toy_examples import auxiliary_values
    from controller.fast_dynamics import update_fast_state
    from diagnostics.certificate import _quiet
    rows = model.rows(_sliding_state(phi))
    dp, dg = rows.check_fast_dynamics(seed=11)                       # code == model vector field
    assert max(dp, dg) < 1e-9 and rows.check_local_qp(seed=11) < 1e-12
    rng = np.random.default_rng(23)
    fs = rows.from_vec(rng.normal(0, .05, rows.n), rng.uniform(0.05, .4, len(rows.b)))
    assert min(fs[0].y_obs) > 0 and min(fs[0].y_u) > 0

    def step(f):
        return {i: _quiet(update_fast_state, **rows._fast_kwargs(i, f, 1e-6)) for i in range(2)}
    for left, right in zip(rows.to_vec(step(_reflect(fs))), rows.to_vec(_reflect(step(fs)))):
        np.testing.assert_allclose(left, right, rtol=0, atol=2e-15)
    # a T-invariant state with zero mismatch and NONZERO duals stays T-invariant with zero mismatch
    fs[0].z_c = fs[0].z_clf = fs[0].z_pair[1].self_component = 0
    fs[1] = _reflect(fs)[1]
    z, dy, other, werr = auxiliary_values(step(fs))
    np.testing.assert_allclose(np.r_[z, dy, other, werr], 0, atol=2e-15)


def test_derivative_identities_by_finite_differences():
    """Lemma 5 (r25): B-dot along the explicit arc and b'(R) along rays, versus central differences."""
    import math
    import analysis.obstacle_active_interval_proof as P
    from decimal import Decimal
    Rlo, Rhi = P.bisect_root(lambda R: P.B_ray(R, P.P_RAY0), "1.84", "1.85", positive_at_lo=True)
    act = P.Activation(P.Iv(Rlo, Rhi))
    f = lambda v: float(v.mid())
    gamma3 = 0.04
    for qv in (2.8, 2.5, 2.2, 2.09):
        r = P.sliding(P.Iv(Decimal(repr(qv))), act, need_u=False)
        h = 1e-6                                   # dt; V(t+dt) from F(V) = F0 + gamma3 t
        F = lambda q: 1 / q - math.log(q)
        def V_after(dt):
            target, lo, hi = F(qv) + gamma3 * dt, 1e-9, 10.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if F(mid) > target else (lo, mid)
            return 0.5 * (lo + hi)
        Bp = f(P.sliding(P.Iv(Decimal(repr(V_after(h)))), act, need_u=False)["B"])
        Bm = f(P.sliding(P.Iv(Decimal(repr(V_after(-h)))), act, need_u=False)["B"])
        assert (Bp - Bm) / (2 * h) == pytest.approx(f(r["Bdot"]), rel=1e-5, abs=1e-12)
    for R in (2.0, 1.9, 1.5, 1.0):
        h = 1e-6
        bp = f(P.B_ray(P.Iv(Decimal(repr(R + h))), P.P_RAY0)) - f(P.B_ray(P.Iv(Decimal(repr(R - h))), P.P_RAY0))
        assert bp / (2 * h) == pytest.approx(f(P.b_prime_R(P.Iv(Decimal(repr(R))), P.P_RAY0)), rel=1e-6, abs=1e-12)
