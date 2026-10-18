"""Bit-identity of the baseline integrators against the code that currently runs them, laptop CPU, no jax.

    python -B -I integrators/tests/test_baseline_1d.py

  test_rk3_vs_e27        baseline.rk3.ssp_rk3_step on the 1-D Euler + conduction RHS (E13 PART_E f_full, linear
                         upwind-5) vs experiments/E27_order4_recovery/code/e27_step1d.py rk3_lin (the 1-D RK3 of the
                         E27 ladders), 20 steps at h_RK3 of case 'ewave' (a2_ladder.build_case): bit-equal states
  test_enright2_vs_x4    baseline.enright2.march vs x4_rbench1d.enright2_independent (heater and hot spot, N = 8):
                         bit-equal
  test_strang_sdirk2     algebra only: the originals of sdirk2 / strang_substep / split_interval (e19 / e12 / e26) and
                         of sbdf2 (e8) are jax-only, so their bit-identity is checked on the GPU
                         (tests/gpu/identity_3d.py).  Here: SDIRK2 on y' = a y gives R(z) = (1 + (1 - 2g) z) / (1 - g z)^2
                         (L-stable), the Strang order is conduction-flow-conduction, the subdivision count is ceil.
3-D RK3 / split / SBDF2 identity: GPU, see HANDOFF.md.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _refs  # noqa: E402

_refs.path_setup()
from integrators.baseline import enright2 as EN2  # noqa: E402
from integrators.baseline import rk3 as RK  # noqa: E402
from integrators.baseline import strang as ST  # noqa: E402

if _refs.E27C not in sys.path:
    sys.path.append(_refs.E27C)


def bitequal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_rk3_vs_e27(report=None):
    import a2_ladder as A                            # read-only; imports e27_step1d as S27
    S27 = A.S27
    assert os.path.dirname(os.path.abspath(S27.__file__)) == _refs.E27C
    P = A.build_case("ewave")
    dx, k0, h = P["dx"], P["kap0"], P["h_rk3"]
    f = lambda V: S27.EH.f_full(V, dx, k0, S27.EH.linear5_left)          # noqa: E731  (rk3_lin's default recon)
    u_ref = u_pkg = P["U0"]
    step = RK.make_rk3(f)
    for k in range(20):
        u_ref = S27.rk3_lin(u_ref, h, dx, k0)
        u_pkg = step(u_pkg, h)
        assert bitequal(u_ref, u_pkg), ("RK3 differs at step", k + 1)
    assert not bitequal(u_pkg, P["U0"])
    if report is not None:
        report.append({"case": "ewave 1-D N=128", "steps": 20, "dt": h, "bit_equal": True})


def test_enright2_vs_x4(report=None):
    R2, R3, A2, A3, B1, BV = _refs.refs()
    for kind, T in (("heater", 0.3), ("hotspot", 0.1)):
        p = B1.Cond1D(M=16, kind=kind)
        N = 8
        h = T / N
        u0 = p.u0()
        u1 = u0 + h * p.f(u0, 0.0)                     # any history: the identity does not depend on it
        ur = B1.enright2_independent(p, T, N, u1)
        up = EN2.march(p, u0, u1, T / N, N)
        assert bitequal(ur, up), kind
        if report is not None:
            report.append({"case": kind, "N": N, "bit_equal": True})


def test_strang_sdirk2(report=None):
    g = ST.GAMMA
    assert g == 1.0 - 1.0 / math.sqrt(2.0)
    for z in (-0.5, -3.0, -40.0, -1e6):
        h = 1.0
        a = z / h

        def stage(rhs, k):
            return rhs / (1.0 - g * h * a)
        R = ST.sdirk2(stage, 1.0, g)
        Rz = (1.0 + (1.0 - 2.0 * g) * z) / (1.0 - g * z) ** 2
        assert abs(R - Rz) <= 1e-14 * max(1.0, abs(Rz)), (z, R, Rz)
    assert abs(ST.sdirk2(lambda r, k: r / (1.0 + g * 1e12), 1.0, g)) < 1e-11       # L-stable
    calls = []
    u = ST.strang_substep(lambda v, hc: calls.append(("c", hc)) or v + hc, lambda v, dt: calls.append(("f", dt)) or 2 * v,
                          1.0, 0.5)
    assert calls == [("c", 0.25), ("f", 0.5), ("c", 0.25)] and u == 2 * 1.25 + 0.25
    u, info = ST.split_interval(lambda v, s: v + s, lambda v: 0.3, 0.0, 1.0)
    assert info["n_substeps"] == 4 and abs(u - 1.0) < 1e-15
    if report is not None:
        report.append({"sdirk2_stability_function": "matches", "strang_order": "c-f-c", "subdivision": info})


def test_split_interval_is_e26_loop(report=None):
    """The subdivision loop of baseline.strang.split_interval is e26_gpu.run_split's (read-only source text), after
    the name map dt_ac -> dt_max, F.split_substep(rk3f, cond, u, sub) -> substep(u, sub), F.finite -> finite (the
    loop itself runs on the GPU only in E26; its arithmetic is plain python floats and is executed here)."""
    import inspect
    src = open(os.path.join(_refs.EXP, "E26_linear_weights_fair", "code", "e26_gpu.py"), encoding="utf-8").read()
    a = src.index("        dmax0 = dt_ac(u)\n", src.index("def run_split("))
    b = src.index("                break\n", a) + len("                break\n")
    ref = src[a:b].replace("dt_ac(", "dt_max(").replace("F.split_substep(rk3f, cond, u, sub)", "substep(u, sub)")
    ref = ref.replace("not F.finite(u)", "finite is not None and not finite(u)")
    ref = [ln[4:] for ln in ref.split("\n") if ln.strip()]           # e26 indents one level deeper (inside a for)
    mine = inspect.getsource(ST.split_interval)
    i = mine.index("    dmax0 = dt_max(u)")
    j = mine.index("            break\n", i) + len("            break\n")
    mine = [ln for ln in mine[i:j].split("\n") if ln.strip()]
    assert ref == mine, "\n".join("%r | %r" % x for x in zip(ref, mine) if x[0] != x[1])
    if report is not None:
        report.append({"lines": len(mine), "equal_to_e26_run_split": True})


if __name__ == "__main__":
    import json
    rep = {}
    for n, fn in sorted(globals().items()):
        if n.startswith("test_") and callable(fn):
            r = []
            fn(r)
            rep[n] = r
            print("PASS", n)
    print(json.dumps(rep, indent=1, default=str))
