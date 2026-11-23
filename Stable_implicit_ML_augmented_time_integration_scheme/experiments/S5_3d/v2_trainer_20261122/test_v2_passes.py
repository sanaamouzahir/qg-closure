"""test_v2_passes.py -- HERMES v2 run-time loop on the REAL hermlocked lock6 scheme (march3, JAX toy):
 (a) zero net (c = 0 on every call): accepted states and pass sequence identical to HERM lock6 (net calls charged only)
 (b) net calls only on gate-open passes (k >= 2, 0.4 < q_gate <= 2.5); the exit rule still wraps the loop
 (c) TRAINER == RUN TIME: from a captured net pass's iterate (v2_rec), v2_unroll.forward reproduces the run-time D_k of
     that pass and of the next passes (same correction, same decisions) to round-off
 (d) head gate: cn_over_cp = +inf -> no net call (every gate-open pass declined by the head)
 (e) SHARED SOLVER STATE (equal-error lane, 22 Nov): the toy L writes prob.ops.un at construction and reads it at solve
     time (as L3D / EnergyRow.coupling).  The trainer's Ops called in the MIDDLE of a live HERM march (right after the
     scheme forms L, before its solves: phi_forward + phi_vjp at another state, 3 times) leaves the march bit-identical under v2_guard; with the guard
     disabled the march moves (the test can see the failure)          python -B test_v2_passes.py"""
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_unroll as U  # noqa: E402
import v2_toy as VT  # noqa: E402
import v2_rec as R  # noqa: E402
import v2_passes as VP  # noqa: E402
import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import importlib  # noqa: E402
from integrators.scheme import rhem3 as R3, hermlocked as HL  # noqa: E402
NF = [0]
DT, T_END = 0.2, 1.2


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def net_of(scale):
    sys.path.insert(0, HERE)
    import test_v2_unroll as TU
    n = TU.make_net()
    n.params = [(W * scale, b * scale) for W, b in n.params]
    return n


def march(T, net=None, cn=-1e30, rec=False):
    M3 = importlib.import_module("integrators.scheme.march3")
    o = dict(R3.RULES_G7)
    o.update(preset="g10p")
    sch = R3.RHEM3(T["Prob"](), fields=types.SimpleNamespace(kappa=T["kappa"], g=1.4, dx=T["dx"]),
                   **HL.scheme_options(HL.FLAGS_LOCK6, **o))
    if net is not None:
        VP.install_v2(sch, net, "A", cn, True)
    HL.install(sch, HL.FLAGS_LOCK6)
    BOX = None
    if rec:
        class Rr(object):
            step_i = 0
        cur = None
        rr = Rr()
        K = types.SimpleNamespace(install=lambda s, r: s)
        BOX = R.install(K, lambda st: True, keep_all=True, keep_device=True)
        n = [0]

        def ph(ev):
            if ev.get("ev") == "begin" and ev.get("kind") == "full":
                n[0] += 1
            rr.step_i = n[0]
        sch.pass_hook = ph
        K.install(sch, rr)
    M3.march(sch, T["state"](0.0), 0.0, DT, T_END, start="ramp1d")
    return sch, BOX


def part_e(T, C):
    import v2_guard as GD

    def intrusive(on):
        GD.ENABLED[0] = on
        M3 = importlib.import_module("integrators.scheme.march3")
        o = dict(R3.RULES_G7)
        o.update(preset="g10p")
        sch = HL.make(T["Prob"](), HL.FLAGS_LOCK6, **o)
        opsx = VT.ops_of(T, prob=sch.prob_raw)
        hits = [0]
        setL0 = sch.setL

        def setL(u):                                 # the hazard: an L built BETWEEN the scheme's setup and its solves
            setL0(u)
            if hits[0] < 3:
                ux = u * 1.01
                _, dx_, tp = U.phi_forward(opsx, C, T["history"](0.2), 0.2, ux)
                U.phi_vjp(opsx, C, T["history"](0.2), 0.2, ux, tp, dx_)
                hits[0] += 1
        sch.setL = setL
        M3.march(sch, T["state"](0.0), 0.0, DT, T_E, start="ramp1d")
        GD.ENABLED[0] = True
        return np.asarray(sch._last_iter), hits[0], sch.cnt.d.get("n_pass")
    T_E = 0.8
    base = intrusive_base(T, T_E)
    ub = np.asarray(base._last_iter)
    ug, hg, npg = intrusive(True)
    un_, hn, npn = intrusive(False)
    check("(e) guarded: march bit-identical with %d intrusive calls (passes %s vs %s)" % (hg, npg, base.cnt.d.get("n_pass")),
          hg > 0 and np.array_equal(ug, ub) and npg == base.cnt.d.get("n_pass"))
    check("(e) negative control: unguarded calls move the march (max diff %.2e)" % float(np.max(np.abs(un_ - ub))),
          hn > 0 and not np.array_equal(un_, ub))
    print("%d failed" % NF[0])
    return NF[0]


def intrusive_base(T, t_end):
    M3 = importlib.import_module("integrators.scheme.march3")
    o = dict(R3.RULES_G7)
    o.update(preset="g10p")
    sch = HL.make(T["Prob"](), HL.FLAGS_LOCK6, **o)
    M3.march(sch, T["state"](0.0), 0.0, DT, t_end, start="ramp1d")
    return sch


def main():
    T = VT.make(adv=20.0)
    C = U.scheme_constants()
    if os.environ.get("V2_TEST_ONLY") == "e":          # (e) alone (a quick rerun); the full test runs (a)-(e)
        return part_e(T, C)
    s0, B0 = march(T, rec=True)
    s1, B1 = march(T, net_of(0.0), rec=True)
    same = all(len(B0["caps"][k]["passes"]) == len(B1["caps"][k]["passes"]) for k in B0["caps"]) and \
        np.array_equal(np.asarray(s0._last_iter), np.asarray(s1._last_iter))
    check("(a) zero net == HERM lock6 (passes per step, final state); net calls %d" % s1.v2_cnt["net_calls"],
          same and s1.v2_cnt["net_calls"] > 0)
    s2, B2 = march(T, net_of(1.0), rec=True)
    ks = [(p["k"], p["q_gate"]) for c in B2["caps"].values() for p in c["passes"] if p["net_on"]]
    check("(b) net passes gate-open only: %d calls" % len(ks), ks and all(k >= 2 and 0.4 < q <= 2.5 for k, q in ks))
    check("(b) the exit rule wraps the v2 loop", bool(getattr(s2, "r4_exit_installed", False)))
    ok_c, n_c = True, 0
    ops = VT.ops_of(T)
    C = U.scheme_constants()
    net = net_of(1.0)
    for st, cap in B2["caps"].items():
        P = cap["passes"]
        j = next((i for i, p in enumerate(P) if p["net_on"]), None)
        if j is None:
            continue
        kp = cap["keep"][j]
        smp = U.Sample(cap["S"], cap["h"], cap["dt"], None, e_ref=cap["e_ref"], nu=cap["nu"], k0=j, u0=kp["u"],
                       d_prev=kp["d_prev"], D_prev=kp["D_prev"], prev_net=bool(P[j - 1]["net_on"]), cls="S", budget=19)
        tape, summ = U.forward(net, smp, ops, {}, K=len(P) - j, C=C, head_gate=True, cn_over_cp=-1e30)
        for e, p in zip(tape, P[j:]):
            n_c += 1
            ok_c &= (e["net_on"] == p["net_on"]) and abs(e["nD"] - p["nD"]) <= 1e-9 * max(p["nD"], 1e-300)
        ok_c &= summ["n"] == len(P) - j
    check("(c) trainer forward == run-time passes (%d passes compared)" % n_c, ok_c and n_c > 0)
    s3, _ = march(T, net_of(1.0), cn=1e30)
    check("(d) head gate closed at c_n/c_p = inf: calls %d, declined %d" % (s3.v2_cnt["net_calls"],
                                                                         s3.v2_cnt["head_declined"]),
          s3.v2_cnt["net_calls"] == 0 and s3.v2_cnt["head_declined"] > 0)
    part_e(T, C)
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
