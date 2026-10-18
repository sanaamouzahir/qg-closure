"""The RHS adapters' 'statement for statement' claims, checked against the source text (lesson L014: comments are
claims).  Laptop, no jax: the adapters only run on the GPU (tests/gpu/identity_3d.py), so here the source of every
copied function is compared with the original's, the declared edits applied to the original first.

    python -B -I integrators/tests/test_rhs_verbatim.py

  test_jaxfluids_heat_verbatim   Prob3D, L3D, _gmres_right, _summ_solves, _unit_costs, _cost_measured ==
                                 x4_re31_v3.py's (identical to x4_re31_v2.py's), with exactly the 3 declared edits
  test_conduction_verbatim       rhs.jaxfluids_split.conduction's solve / stage == e19_gpu.make_cond_nl's (TAU, PIC_MAX,
                                 PIC_TOL -> tau, pic_max, pic_tol); the cond body differs only by the SDIRK2 call
  test_sbdf2_formula_verbatim    baseline.sbdf2.sbdf2_rhs's two statements == e8_scheme.pred_sbdf2_exact's rhs and b lines
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _refs  # noqa: E402

_refs.path_setup()


def _src(p):
    return open(p, encoding="utf-8").read()


def _defs(src, names):
    tree = ast.parse(src)
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names and n.name not in out:
            out[n.name] = ast.get_source_segment(src, n)
    return out


NAMES = ("Prob3D", "L3D", "_gmres_right", "_summ_solves", "_unit_costs", "_cost_measured")
EDITS = [("    def __init__(self, R31, cx, w):\n", "    def __init__(self, cx, w):\n"),
         ('        x3d = os.path.abspath(os.path.join(HERE, "..", "..", "..", "X3_numerics_lane", "code", '
          '"item1_heatpc"))\n',
          '        x3d = os.path.join(experiments_dir(), "X3_numerics_lane", "code", "item1_heatpc")\n'),
         ('    for nm, g in (("real", R.G1), ("complex", R.G2)):\n',
          '    for nm, g in (("real", SCH.G1), ("complex", SCH.G2)):\n')]


def test_jaxfluids_heat_verbatim(report=None):
    v3 = _src(os.path.join(_refs.X4C, "x4_re31_v3.py"))
    v2 = _src(os.path.join(_refs.X4C, "x4_re31_v2.py"))
    pk = _src(os.path.join(_refs.PKG, "rhs", "jaxfluids_heat.py"))
    d3, d2, dp = _defs(v3, NAMES), _defs(v2, NAMES), _defs(pk, NAMES)
    assert d3 == d2, "x4_re31_v2 and v3 differ in the adapter classes"
    used = 0
    for n in NAMES:
        ref = d3[n] + "\n"
        for a, b in EDITS:
            if a in ref:
                ref = ref.replace(a, b)
                used += 1
        assert ref == dp[n] + "\n", n
    assert used == len(EDITS), ("declared edits applied", used)
    if report is not None:
        report.append({"functions": list(NAMES), "declared_edits": used, "equal": True})


def test_conduction_verbatim(report=None):
    e19 = _src(os.path.join(_refs.EXP, "E19_split_order", "code", "e19_gpu.py"))
    pk = _src(os.path.join(_refs.PKG, "rhs", "jaxfluids_split.py"))
    r = _defs(e19, ("make_cond_nl",))["make_cond_nl"]
    m = _defs(pk, ("conduction",))["conduction"]
    rs, ms = _defs(r, ("solve", "stage")), _defs(m, ("solve", "stage"))
    for n in ("solve", "stage"):
        ref = rs[n].replace("jnp.asarray(TAU)", "jnp.asarray(tau)").replace("range(PIC_MAX)", "range(pic_max)")
        ref = ref.replace("rel <= PIC_TOL", "rel <= pic_tol")
        assert ref == ms[n], n
    rc, mc = _defs(r, ("cond",))["cond"], _defs(m, ("cond",))["cond"]
    for stmt in ('erp = C.EnergyRow(ops, u, "picard")', "ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]",
                 "en = u[4] - ke", "kf1 = sc.kappa_faces(", "kev[0] += 1", "y1 = stage(kp, erp.kf, erp.D, hc, ",
                 "y2 = stage(kp, kf1, erp.D, hc, "):
        assert stmt in rc and stmt in mc, stmt
    assert "en + ((1.0 - gs) / gs) * (e1 - en)" in rc and "e1 = erp.D * y1" in rc
    assert "return u.at[4].set(erp.D * y2 + ke)" in rc and "return u.at[4].set(e2 + ke)" in mc
    st = _src(os.path.join(_refs.PKG, "baseline", "strang.py"))
    assert "stage_solve(en + ((1.0 - gamma) / gamma) * (e1 - en), 2)" in st
    if report is not None:
        report.append({"solve_stage": "equal", "cond": "same statements, SDIRK2 through baseline.strang"})


def test_sbdf2_formula_verbatim(report=None):
    e8 = _src(os.path.join(_refs.EXP, "E8_implicit_slope_first_march", "code", "e8_scheme.py"))
    sb = _src(os.path.join(_refs.PKG, "baseline", "sbdf2.py"))
    for stmt in ("rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * (fn - Lx(un)) - (fn1 - Lx(un1)))",):
        assert stmt in e8 and stmt in sb, stmt
    assert "b = (2.0 / 3.0) * rhs" in e8 and "return (2.0 / 3.0) * rhs" in sb
    assert 'fs.solve(b, (1.0, -2.0 / 3.0), "gmres10", tau)' in e8
    js = _src(os.path.join(_refs.PKG, "rhs", "jaxfluids_split.py"))
    assert 'fs.solve(b, coeffs, "gmres10", tau)' in js and "COEFFS = (1.0, -2.0 / 3.0)" in sb
    if report is not None:
        report.append({"sbdf2": "equal statements"})


if __name__ == "__main__":
    import json
    rep = {}
    for n_, fn in sorted(globals().items()):
        if n_.startswith("test_") and callable(fn):
            r_ = []
            fn(r_)
            rep[n_] = r_
            print("PASS", n_)
    print(json.dumps(rep, indent=1))
