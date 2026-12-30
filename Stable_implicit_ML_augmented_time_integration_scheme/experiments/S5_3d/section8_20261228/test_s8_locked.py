"""pure-python tests of s8_locked_pf / s8_locked (no jax): partial fractions, predictors, grid sizes, switches-off import.
python -B -m pytest -q test_s8_locked.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def test_pf_all():
    import s8_locked_pf as PF
    res = PF.check_all()
    assert res["ok"], [r["why"] for r in res["members"]] + [res["predictor"]["why"]]
    assert res["worst_rel"] <= 1e-13
    assert res["predictor"]["herm31_equals_locked"]
    assert res["predictor"]["herm62_exact"]["ok"]


def test_pf_without_mpmath_and_bitwise_equal():
    """lockfix 29 Dec: check_all runs with mpmath blocked (the ORCD venv has none); the data file's sha is pinned; every
    runtime table float equals the old mpmath path bit for bit (laptop: needs mpmath, else skipped)"""
    import subprocess
    code = ("import sys; sys.modules['mpmath'] = None; sys.path.insert(0, %r); import s8_locked_pf as PF; "
            "r = PF.check_all(); assert r['ok'], r['predictor']['why']; "
            "assert all(m['stored_vs_rational_residues'] <= 1e-35 for m in r['members']); print('OK', r['worst_rel'])" % HERE)
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.startswith("OK"), out.stderr[-2000:]
    import s8_locked_pf as PF
    try:
        import mpmath  # noqa: F401  # preflight: laptop-only
    except ImportError:
        import pytest
        pytest.skip("no mpmath here (the laptop comparison needs it)")
    c = PF.compare_mp()
    assert c["n_differ"] == 0 and c["n_floats_compared"] > 900, c


def test_pass_atoms_sum_to_step_equation():
    """sum over the pass atoms at u = f = J = 1 (all levels) equals (P + sum EW (1 - X) + sum EWd (1 - X)) / E exactly"""
    from fractions import Fraction as F
    import s8_locked_pf as PF
    for name in PF.MEMBERS:
        m = PF.member(name)
        X = F(-3, 7)
        h = F(1)
        tot = sum(PF.CF.pval(num, X) for num in PF.context_atoms(name, "pass").values())
        want = PF.CF.pval(m["P"], X) + sum(PF.CF.pval(q, X) * (1 - X) for q in m["EW"].values()) + \
            sum(PF.CF.pval(q, X) * (1 - X) for q in m["EWd"].values())
        assert tot == want, name
        del h


def test_grid_sizes():
    import s8_locked as SL
    G = SL.grid()
    n = {}
    for x in G:
        n[x["block"]] = n.get(x["block"], 0) + 1
    assert n == {"G4": 60, "G5": 57, "G6": 5}
    assert not any(x["block"] == "G5" and x["scheme"] == "HERM31" and x["rules"] == "RL" and x["case"] != "K4" for x in G)
    assert sum(1 for x in G if x["scheme"] == "HERM62") == 24


def test_g7_grid_list_limits():
    """SPEC_8 1: G7 = 4 members x RL/R1/R2 x K1-K3 on Llock_l0 (36), every ladder after both G7 gates; the ladder
    summary picks the largest ok rung with no fallback step; the switch refuses the ladder when off; scalar limits"""
    import tempfile
    import s8_locked as SL
    G = SL.grid_g7()
    assert len(G) == 36 and {x["scheme"] for x in G} == set(SL.NEW) and {x["case"] for x in G} == {"K1", "K2", "K3"}
    assert all(x["lin"] == "Llock_l0" and x["nn"] == 65 and x["est"] > 0 for x in G)
    assert len(SL.grid()) == 122                                    # G4 - G6 unchanged
    L = SL.g7_list("grid")
    lad = [x for x in L if x and not x.startswith("#") and "grid-ladder" in x]
    assert len(lad) == 36 and all("AFTER=gridG7:test_g7_pf;gridG7:test_g7_a4" in x for x in lad)
    assert sum(1 for x in L if x.startswith("test_g7_")) == 2 and "#@ ROOT grid" in L
    assert any("--points K2:0.028,K2:0.6 " in x for x in L) and \
        any("--points K2:0.028,K2:0.6:3:1:opt,K1:0.3165:6:1:opt " in x for x in L)

    class P:
        points, case, courant = "K2:0.028,K2:0.6:3:1:opt", "K2", 0.028
    assert SL.g7_points(P()) == [("K2", 0.028, 0, 10, False), ("K2", 0.6, 3, 1, True)]
    for n in SL.NEW:                                                 # pinned coefficient sha = s8_cheap_coef's
        rec = SL.member_record(n, "R1")
        assert rec["coef_sha"] == SL.COEF_SHA[n] == rec["coef_sha_s8_cheap_coef"], n
        assert n != "HERM62" or rec["coef_sha_spec4_typed"] == SL.COEF_SHA[n]
    assert SL.G7_LIMIT == {"HERM33": 2.02, "HERM44": 2.21, "HERM62": 2.04, "HERM71": 1.62, "HERM31": 1.40}
    rows = [dict(courant=0.028, status="ok", fell_back=0, dt_rho_Lmu_t0=0.88),
            dict(courant=0.04, status="skipped_est", fell_back=None),
            dict(courant=0.056, status="ok", fell_back=0, dt_rho_Lmu_t0=1.76),
            dict(courant=0.079, status="failed", fell_back=40, dt_rho_Lmu_t0=2.49)]
    r = SL.g7_limits("HERM44", rows)
    assert r["courant_max_no_fallback"] == 0.056 and r["dt_rho_Lmu_t0_at_max_no_fallback"] == 1.76
    assert r["courant_min_with_fallback"] == 0.079 and r["scalar_limit_dt_rho_Lmu"] == 2.21
    assert SL.est_run_s("HERM44", "RL", 100, 4, "lambda0") == 89.0 + 4 * 8.0 + 250.0
    assert SL.est_run_s("HERM44", "RL", 100, 4) == 89.0 + 4 * 8 * 0.64 + 160.0          # the L_lock model unchanged
    os.environ.pop("S8_LOCKED", None)
    import importlib
    importlib.reload(SL)
    with tempfile.TemporaryDirectory() as d:
        try:
            SL.main(["grid-ladder", "--name", "x", "--case", "K2", "--scheme", "HERM44", "--lin", "Llock_l0", "--out", d])
            raise AssertionError("ladder ran with the switch off")
        except SystemExit as ex:
            assert "S8_LOCKED=on" in str(ex)


def test_switch_off_import_side_effect_free():
    os.environ.pop("S8_LOCKED", None)
    import importlib
    import s8_stage3 as S3
    before = {k: id(v) for k, v in vars(S3).items()}
    import s8_locked as SL
    importlib.reload(SL)
    assert not SL.ENABLE
    after = {k: id(v) for k, v in vars(S3).items()}
    assert before == after


def test_herm62_equals_cheaper_branch():
    """SPEC_4 HERM(6,2) as typed in s8_locked_pf == s8_cheap_coef of the cheaper branch (herm-partI-cheaper-20261229 at
    ef01e586), read from git; once merged, s8_locked_pf.member('HERM62') reads s8_cheap_coef itself"""
    import importlib.util
    import subprocess
    import tempfile
    import s8_locked_pf as PF
    rel = "Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/section8_20261228/s8_cheap_coef.py"
    src = subprocess.run(["git", "show", "ef01e586:" + rel], cwd=HERE, capture_output=True, text=True)
    if src.returncode != 0:
        import pytest
        pytest.skip("ef01e586 not in this clone")
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "cf_ef01e586.py")
        with open(f, "w") as fh:
            fh.write(src.stdout.replace("HERE = os.path.dirname(os.path.abspath(__file__))", "HERE = %r" % HERE))
        spec = importlib.util.spec_from_file_location("cf_ef01e586", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    a, b = m.MEMBERS["HERM62"](), PF.herm62_spec4()
    for k in ("P", "E", "EW", "EWd", "chi", "eta_N", "eta_D", "r", "p"):
        assert a[k] == b[k], k
