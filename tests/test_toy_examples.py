"""Model and reporting checks for the unchanged-controller toy examples."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.analyze_toy_examples import (analyze, auxiliary_values, proposition_p,
                                         raw_residuals, read_config)
from config import load_config
from controller.fast_dynamics import update_fast_state
from controller.local_qp import solve_local_qp_detailed
from diagnostics.certificate import CertModel, _quiet
from diagnostics.feasibility import Tolerances, local_feasibility
from diagnostics.run_batch import load_spec

REPO = Path(__file__).resolve().parents[1]
TOYS = REPO / "experiments/toy_examples"


@pytest.fixture(params=["ellipse", "circle"])
def cfg(request, tmp_path, monkeypatch):
    # Exercise the real validator, with initialization records isolated in tmp.
    monkeypatch.chdir(tmp_path)
    return load_config(str(TOYS / "configs" / f"same_side_{request.param}.yaml"))


def _flatten(value):
    if isinstance(value, dict):
        return [x for v in value.values() for x in _flatten(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _flatten(v)]
    return [value]


def test_config_and_actual_zero_initialization(cfg):
    sigma = np.asarray(cfg.target.Sigma)
    assert any(np.array_equal(sigma, s) for s in (np.diag([2, .25]), np.eye(2)))
    assert cfg.agents.initial_positions == [[-1, .4], [-1, -.4]]
    assert cfg.controller.alpha_clf == cfg.controller.alpha_connectivity == 1
    assert cfg.controller.clf_coupling == "gated"
    assert not cfg.controller.debug_disable_clf_coupling
    model = CertModel(cfg)
    fs = model.sim.initialize_fast_states()
    assert len(fs) == 2
    for state in fs.values():
        assert len(state.y_obs) == 2 and len(state.y_u) == 4
        assert all(v == 0 for v in _flatten(asdict(state)))


def test_configs_differ_only_in_sigma_and_batch_is_smoke():
    ellipse = asdict(read_config(TOYS / "configs/same_side_ellipse.yaml"))
    circle = asdict(read_config(TOYS / "configs/same_side_circle.yaml"))
    assert ellipse["target"].pop("Sigma") == [[2, 0], [0, .25]]
    assert circle["target"].pop("Sigma") == [[1, 0], [0, 1]]
    assert ellipse == circle
    # Validate paths/runner arguments through the existing batch schema.
    spec = load_spec(TOYS / "batch.yaml")
    assert {s["id"] for s in spec["scenarios"]} == {"ellipse", "circle"}
    for s in spec["scenarios"]:
        assert s["runner"] == "diagnostics.study48.run_pilot"
        args = s["runner_args"]
        assert args[args.index("--max-steps")+1] == "1000"
        assert args[args.index("--snapshot-every")+1] == "1"
        assert "--warm" not in args


def test_raw_rows_against_submitted_formulas(cfg):
    model = CertModel(cfg)
    rows = model.rows(cfg.agents.initial_positions)
    p = np.linspace(-.08, .09, rows.n)
    fs = rows.from_vec(p, np.zeros(len(rows.b)))
    x = np.array(cfg.agents.initial_positions)
    d = np.linalg.norm(x[0]-x[1]); h = np.exp(-1/(2.1-d))
    D = 2.0; sig_a = D**4/np.log(2)
    weight = np.exp((D*D-d*d)**2/sig_a)-1
    np.testing.assert_allclose(rows.lam2, 2*weight, atol=1e-14)
    for i in range(2):
        j = 1-i
        qp = rows.local_qp(i, fs)
        A, b = np.asarray(qp.A_raw), np.asarray(qp.b_raw)
        groups = [label.split("(")[0] for label in qp.row_labels]
        k = groups.index("pairwise")
        np.testing.assert_allclose(A[k], -2*h*(x[i]-x[j]))
        assert b[k] == pytest.approx(h*((d*d-.2**2)-(fs[i].z_pair[j].self_component-fs[j].z_pair[i].self_component)))
        for o, k in zip(cfg.obstacles.obstacles, [k for k, g in enumerate(groups) if g == "obstacle"]):
            v = x[i]-o["center"]
            np.testing.assert_allclose(A[k], -2*v)
            assert b[k] == pytest.approx(2*(v@v-o["radius"]**2))
        k = groups.index("connectivity")
        grad = -8*(D*D-d*d)*(weight+1)/sig_a*(x[i]-x[j])
        np.testing.assert_allclose(A[k], -grad, atol=1e-14)
        assert b[k] == pytest.approx((2*weight-.1)/2-h*(fs[i].z_c-fs[j].z_c))
        q = x[i]@np.asarray(cfg.target.Sigma)@x[i]-.5; sigma = np.exp(-1/q)
        k = groups.index("clf")
        np.testing.assert_allclose(A[k], 2*sigma*(1+1/q)*np.asarray(cfg.target.Sigma)@x[i])
        assert b[k] == pytest.approx(-.01*q*sigma-h*sigma**2*(fs[i].z_clf-fs[j].z_clf))
        box = [k for k, g in enumerate(groups) if g == "actuator"]
        assert len(box) == 4
        assert set(map(tuple, A[box])) == {(1, 0), (-1, 0), (0, 1), (0, -1)}
        np.testing.assert_array_equal(b[box], np.ones(4))
    # Nonzero duals exercise ALL auxiliary forces including obstacle/box terms.
    dp, dg = rows.check_fast_dynamics(seed=7)
    assert max(dp, dg) < 1e-9
    assert rows.check_local_qp(seed=7) < 1e-12


def _reflect(fs):
    result = {}
    for i in range(2):
        s = copy.deepcopy(fs[1-i])
        s.w = (s.w[0], -s.w[1])
        s.z_pair = {1-i: s.z_pair[i]}
        s.y_pair = {1-i: s.y_pair[i]}
        s.y_obs = s.y_obs[::-1]
        s.y_u = [s.y_u[j] for j in [0, 3, 2, 1]]
        result[i] = s
    return result


def test_full_projected_reflection_and_equal_nonzero_duals(cfg):
    model = CertModel(cfg); rows = model.rows(cfg.agents.initial_positions)
    rng = np.random.default_rng(19)
    fs = rows.from_vec(rng.normal(0, .05, rows.n), rng.uniform(0, .4, len(rows.b)))
    fs[0].y_obs[0] = 0  # exercise projection at the boundary as well
    def step(f):
        return {i: _quiet(update_fast_state, **rows._fast_kwargs(i, f, 1e-6)) for i in range(2)}
    for left, right in zip(rows.to_vec(step(_reflect(fs))), rows.to_vec(_reflect(step(fs)))):
        np.testing.assert_allclose(left, right, rtol=0, atol=2e-15)
    # Symmetric state with nonzero duals: cancellation is not a zero-dual assumption.
    fs[0].z_c = fs[0].z_clf = fs[0].z_pair[1].self_component = 0
    fs[1] = _reflect(fs)[1]
    evolved = step(fs)
    z, dy, other, werr = auxiliary_values(evolved)
    np.testing.assert_allclose(np.r_[z, dy, other, werr], 0, atol=2e-15)
    assert evolved[0].y_clf > 0
    # Physical controls from the actual full QP also reflect.
    zero = model.sim.initialize_fast_states()
    u = [solve_local_qp_detailed(rows.local_qp(i, zero)) for i in range(2)]
    assert all(v.success for v in u)
    np.testing.assert_allclose(u[0].u, np.array(u[1].u)*[1, -1], atol=1e-10)


def test_actual_allocation_certificate_and_residual_reporting(cfg):
    model = CertModel(cfg); rows = model.rows(cfg.agents.initial_positions)
    fs = model.sim.initialize_fast_states()
    qp = rows.local_qp(0, fs)
    result = proposition_p(qp, rows.q[0], cfg.controller.u_max)
    assert result["status"] == "pass_with_tolerance"
    np.testing.assert_allclose(result["residual"], raw_residuals(qp, result["u"]))
    # A real allocation change must affect the certificate, not be reset to zero.
    fs[0].z_clf = 100
    qp_bad = rows.local_qp(0, fs)
    bad = proposition_p(qp_bad, rows.q[0], cfg.controller.u_max)
    assert bad["beta"] > result["beta"]
    assert bad["status"] == "fails_selected_certificate"
    assert local_feasibility(np.asarray(qp_bad.A_raw), np.asarray(qp_bad.b_raw),
                             qp_bad.row_labels, 1, Tolerances())["s_star"] > 0


def test_lp_sign_and_small_gradient_certificate():
    # m=-s*: a strictly feasible interval and an impossible interval.
    A = np.array([[1., 0], [-1., 0]])
    for b, expected in [([.5, .5], -.5), ([-.5, -.5], .5)]:
        assert local_feasibility(A, np.array(b), ["clf(0)", "pairwise(0,1)"],
                                 1, Tolerances())["s_star"] == pytest.approx(expected)
    def qp(a, b):
        return SimpleNamespace(A_raw=[a, [1, 0], [-1, 0]], b_raw=[b, 1, 1],
                               row_labels=["clf(0)", "actuator(+x)", "actuator(-x)"])
    tiny = proposition_p(qp([1e-250, 0], -2e-251), .01, 1)
    assert tiny["status"] == "pass_with_tolerance"
    np.testing.assert_allclose(tiny["u"], [-.2, 0])
    assert proposition_p(qp([0, 0], 0), .001, 1)["status"] == "unresolved_clf_underflow"
    assert proposition_p(qp([0, 0], 0), 0, 1)["status"] == "pass_with_tolerance"
    assert proposition_p(qp([0, 0], -1e-20), 0, 1)["status"] == "fails_selected_certificate"


@pytest.mark.parametrize("name", ["ellipse", "circle"])
def test_pipeline_reporting_end_to_end(name, tmp_path, monkeypatch):
    import controller.distributed_controller as dcm
    import diagnostics.recorder as rec
    import simulation.simulator as sm
    from diagnostics.study48 import run_pilot
    for obj, attr in [(sm.Simulator, "_record_fast_history_snapshot"),
                      (rec.FeasibilityRecorder, "__call__"), (dcm, "build_local_qp_data")]:
        monkeypatch.setattr(obj, attr, getattr(obj, attr))
    monkeypatch.setattr("sys.argv", ["pytest"])
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "run"
    assert run_pilot.main(["--config", str(TOYS / f"configs/same_side_{name}.yaml"),
                           "--out", str(out), "--snapshot-every", "1", "--max-steps", "3"]) == 0
    summary = analyze(out)
    assert summary["qp_records"] == 6 and summary["steps_completed"] == 3
    assert summary["initial_auxiliary_maxabs"] == 0
    assert not summary["full_config_horizon_completed"]
    assert summary["certificate_status_counts"] == {"pass_with_tolerance": 6}
    assert summary["solver_status_counts"] == {"optimal": 6}
    assert summary["min_feasibility_margin"] > 0
    for key in ["max_lp_reconstruction_difference", "max_physical_update_alignment_error",
                "max_lambda2_reconstruction_difference", "max_recorded_raw_violation_difference"]:
        assert summary[key] < 1e-12
    saved = json.loads((out / "toy_analysis/summary.json").read_text())
    assert saved["qp_records"] == 6
    assert (out / "toy_analysis/solver_status.png").exists()


def test_streaming_json_and_statistics(tmp_path):
    from analysis.analyze_toy_examples import trajectory_frames, ResidualStats, _binned, snapshot_map
    p = tmp_path / "trajectory.json"
    frames = [[[-1.123456789, .4], [-1, -.4]], [[-.9, .3], [-.9, -.3]]]
    p.write_text(json.dumps({"dt": .001, "trajectories": frames, "unneeded": list(range(1000))}))
    assert list(trajectory_frames(p, chunk_size=7)) == frames
    p.write_text('{"trajectories": [[[1, 2], [3, 4]]]')
    assert list(trajectory_frames(p, chunk_size=7)) == [[[1, 2], [3, 4]]]
    p.write_text('{"trajectories": [[[1, 2], [3, ')
    with pytest.raises(ValueError, match="Truncated"):
        list(trajectory_frames(p, chunk_size=7))
    s = ResidualStats()
    for v in [-1., 1e-12, 2e-6, float("nan")]:
        s.add(v)
    assert (s.count, s.positive, s.alerts, s.nonfinite) == (4, 2, 1, 1)
    _, binned = _binned(np.arange(10000), np.r_[np.zeros(4321), 2e-6, np.zeros(5678)])
    assert max(binned) == 2e-6
    assert list(snapshot_map({"every": 100, "snaps": [{}, {}, {}]}, 201)) == [0, 100, 200]
    with pytest.raises(ValueError, match="Misaligned"):
        snapshot_map({"every": 100, "snaps": [{}, {}]}, 201)


def test_sparse_dense_streaming_agree_and_keep_tiny_violations(tmp_path, monkeypatch):
    import csv
    import gzip
    import pickle
    import shutil
    from diagnostics.run_toy_example import main
    monkeypatch.setattr("sys.argv", ["pytest"])
    monkeypatch.chdir(tmp_path)
    dense = tmp_path / "dense"
    assert main(["--config", str(TOYS / "configs/same_side_circle.yaml"), "--out", str(dense),
                 "--snapshot-every", "1", "--max-steps", "200"]) == 0
    sparse = tmp_path / "sparse"
    shutil.copytree(dense, sparse)
    with (sparse / "fast_snapshots.pkl").open("rb") as f:
        snaps = pickle.load(f)["snaps"]
    with (sparse / "fast_snapshots.pkl").open("wb") as f:
        pickle.dump({"every": 100, "snaps": snaps[::100]}, f)
    a, b = analyze(dense, plots=False), analyze(sparse, plots=False)
    for key in ["qp_records", "positive_residual_qps", "alert_qps", "residual_max_by_group", "min_feasibility_margin",
                "max_raw_residual", "max_normalized_residual", "max_abs_z", "max_physical_reflection_error"]:
        assert a[key] == b[key]
    assert a["certificate_qps"] == 400
    assert b["snapshot_count"] == 3  # final step 200 has a state, but no recorded QP
    assert b["certificate_qps"] == 4 and b["certificate_not_evaluated_qps"] == 396
    def read(path):
        with gzip.open(path, "rt") as f:
            return list(csv.DictReader(f))
    da = read(dense / "toy_analysis/certificates.csv.gz")
    sb = read(sparse / "toy_analysis/certificates.csv.gz")
    assert [r for r in da if int(r["step"]) % 100 == 0] == sb
    assert read(dense / "toy_analysis/row_residuals.csv.gz")[18]["certificate_raw_residual"] != "nan"
    assert read(sparse / "toy_analysis/row_residuals.csv.gz")[18]["certificate_raw_residual"] == "nan"
    # A sub-alert positive CBF residual between snapshots must not disappear.
    data = read(sparse / "raw_rows.csv.gz")
    row = next(r for r in data if r["step"] == "1" and r["agent"] == "0" and r["row"].startswith("obstacle"))
    row["raw_residual"], row["normalized_residual"] = "5e-10", "1e-10"
    with gzip.open(sparse / "raw_rows.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    c = analyze(sparse, tmp_path / "tiny_violation", plots=False)
    assert c["raw_statistics_by_group"]["obstacle"]["positive_count"] == 1
    assert c["normalized_statistics_by_group"]["obstacle"]["alerts"] == 0
    assert c["residual_max_by_group"]["obstacle"] == 5e-10
    # A corrupted recorded allocation is detected, never replaced with z=0.
    with (sparse / "fast_snapshots.pkl").open("rb") as f:
        altered = pickle.load(f)
    altered["snaps"][1][0].z_clf = .01
    with (sparse / "fast_snapshots.pkl").open("wb") as f:
        pickle.dump(altered, f)
    with pytest.raises(AssertionError):
        analyze(sparse, tmp_path / "wrong_allocation", plots=False)


def test_guard_stops_before_applying_large_residual(tmp_path, monkeypatch):
    from diagnostics.run_toy_example import main, guard_reason
    import controller.distributed_controller as dcm
    from controller.local_qp import LocalQPSolveResult
    monkeypatch.setattr("sys.argv", ["pytest"])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dcm, "solve_local_qp_detailed", lambda qp: LocalQPSolveResult((0., 0.), True, "optimal", "optimal"))
    out = tmp_path / "stopped"
    assert main(["--config", str(TOYS / "configs/same_side_circle.yaml"), "--out", str(out), "--max-steps", "3"]) == 2
    tr = json.loads((out / "trajectories.json").read_text())
    assert tr["steps_completed"] == 0
    assert all(not u for u in tr["control_history_applied"].values())
    assert json.loads((out / "toy_monitor.json").read_text())["stop"]["step"] == 0
    assert guard_reason("solved", 1e-7, 0, 0, 100) is None
    assert "not verified" in guard_reason("infeasible", 0, 0, 0, 100)
    assert "mismatch" in guard_reason("solved", 0, 1e-5, 0, 100)
    assert "reflection" in guard_reason("solved", 0, 0, 1e-5, 100)
    assert "RSS" in guard_reason("solved", 0, 0, 0, 2**31)


def test_saved_stop_qp_reconstruction_and_solver_accuracy():
    from analysis.audit_toy_osqp import reconstruct, compare
    from controller import local_qp
    from diagnostics.run_toy_example import toy_osqp_settings
    record = json.loads((REPO / "tests/fixtures/toy_circle_step39187.json").read_text())
    qp, q = reconstruct(record, read_config(TOYS / "configs/same_side_circle.yaml"))
    np.testing.assert_array_equal(solve_local_qp_detailed(qp).u, record["u_returned"])
    certificate = proposition_p(qp, q, 1)
    assert certificate["status"] == "pass_with_tolerance"
    assert max(certificate["residual"]) <= 1e-18
    assert compare(qp, 1e-5, False, 1)["max_normalized_residual"] > 1e-6
    assert 0 < compare(qp, 1e-7, False, 1)["max_normalized_residual"] < 1e-7
    assert abs(compare(qp, 1e-8, False, 1)["max_normalized_residual"]) < 1e-9
    polished = compare(qp, 1e-5, True, 1)
    assert polished["status_polish"] == 1
    assert abs(polished["max_normalized_residual"]) < 1e-15
    original = local_qp._OSQP_SETTINGS
    with pytest.raises(RuntimeError, match="deliberate"):
        with toy_osqp_settings(1e-8, "off"):
            assert local_qp.local_qp_solver_metadata()["settings"]["eps_abs"] == 1e-8
            solved = solve_local_qp_detailed(qp)
            assert solved.success and max(raw_residuals(qp, solved.u)) < 1e-9
            raise RuntimeError("deliberate run failure")
    assert local_qp._OSQP_SETTINGS is original
    assert original["eps_abs"] == original["eps_rel"] == 1e-5
    corrupted = copy.deepcopy(record)
    corrupted["fast_states"]["0"]["z_clf"] = .01
    with pytest.raises(AssertionError):
        reconstruct(corrupted, read_config(TOYS / "configs/same_side_circle.yaml"))


def test_toy_solver_override_metadata_and_no_default_leak(tmp_path, monkeypatch):
    from controller import local_qp
    from diagnostics.run_toy_example import main, toy_osqp_settings
    monkeypatch.setattr("sys.argv", ["pytest"])
    monkeypatch.chdir(tmp_path)
    original = local_qp._OSQP_SETTINGS
    for eps in (float("nan"), float("inf"), 0, -1):
        with pytest.raises(ValueError):
            with toy_osqp_settings(eps):
                pytest.fail("invalid epsilon accepted")
    for name, extra, expected in [("tight", ["--osqp-eps", "1e-8", "--osqp-polishing", "off"], 1e-8),
                                  ("default", [], 1e-5)]:
        out = tmp_path / name
        assert main(["--config", str(TOYS / "configs/same_side_circle.yaml"), "--out", str(out),
                     "--snapshot-every", "1", "--max-steps", "3", *extra]) == 0
        settings = json.loads((out / "run_meta.json").read_text())["qp_solver_call"]["settings"]
        monitor = json.loads((out / "toy_monitor.json").read_text())
        assert settings["eps_abs"] == settings["eps_rel"] == expected
        assert settings == monitor["effective_solver_settings"]
        assert monitor["default_solver_settings"] == original
        assert monitor["alert"] == 1e-6
        assert local_qp._OSQP_SETTINGS is original
        result = analyze(out, plots=False)
        assert result["qp_records"] == 6 and result["alert_qps"] == 0
        if name == "tight":
            assert result["max_normalized_residual"] < 1e-9
