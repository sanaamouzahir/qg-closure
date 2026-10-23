"""16^3 Taylor-Green wiring test of the NK option on the REAL 3-D stack (JAX-Fluids residual, exact tangent, exact heat
Jacobian, MG-GMRES shifted solves), laptop JAX venv, no GPU needed:

    set INTEGRATORS_EXPERIMENTS=<a read-only copy of the ORCD experiments/ code tree>   (lesson 22 Oct: stubs passed,
    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/nk_pilot/code/test_nk_pilot16.py    jobs failed -> real modules)

  1. off = bit-identical: rhem3.RHEM3 and rhem3_nk.RHEM3NK (inner='picard', the default) under the 1-D rules with the
     ramp start: the same end state (np.array_equal), the same counters, the same ledger.
  2. NK converges and contracts much faster than Picard: inner='nk' (the pilot's options), every three-step step
     accepted by the NK stop, no sub-step fallback; median NK residual contraction per pass <= 0.2 x the median Picard
     rate of the shadow Picard loop at the same steps (recorded in memory, the pilot's recorder hooks).
  3. recording inert: the NK march with the recorder == without it (end state, counters).
"""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import nk_pilot as NP  # noqa: E402  (imports s5_run -> e31ctx before jax)


class Mem:
    def __init__(self):
        self.sh, self.it = [], []

    def shadow(self, k, u, dup, nd):
        self.sh.append((k, nd))

    def nk_iterate(self, k, u, d, g, dup):
        self.it.append(k)


def main(M=4, cend=20):
    from integrators.scheme import rhem3 as R3, rhem3_nk as NK, march3 as M3
    case = NP.S5R.Case("TGV16", refs=False)
    case.spec = dict(case.spec, cend=cend)
    nint, dt, _ = NP.S5R.rung(case, M, 3)
    t_end = case.t0 + nint * dt

    def run(cls, rec=None, **kw):
        o = dict(R3.RULES_1D)
        o.update(kw)
        sch = cls(case.prob, nk_recorder=rec, **o) if cls is NK.RHEM3NK else cls(case.prob, **o)
        res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", on_step=lambda S, r, u: case.prob.take(),
                       on_start=lambda S, r: case.prob.take())
        return np.asarray(res["u"]), sch, res
    ua, sa, ra = run(R3.RHEM3)
    ub, sb, rb = run(NK.RHEM3NK)
    assert ra["status"] == rb["status"] == "ok", (ra["status"], rb["status"])
    assert np.array_equal(ua, ub), "inner='picard' is not bit-identical to rhem3.RHEM3"
    assert sa.cnt.d == sb.cnt.d and sa.led.counts == sb.led.counts, "counters / ledger differ with inner='picard'"
    print("1. off = bit-identical on TGV16 M=%s (%d steps): end state, counters, ledger" % (M, nint))
    mem = Mem()
    un, sn, rn = run(NK.RHEM3NK, rec=mem, **NP.NK_OPTS)
    assert rn["status"] == "ok" and sn.cnt.d["n_subfb"] == 0, (rn["status"], sn.cnt.d["n_subfb"])
    assert sn.nk_steps and all(L["status"] == "ok" for L in sn.nk_steps), [L["clause"] for L in sn.nk_steps]
    ctr = [c for L in sn.nk_steps for c in L["contraction"] if c is not None]
    nds = {}
    rates = []
    for k, nd in mem.sh:
        if k == 0:
            prev = nd
            continue
        rates.append(nd / prev)
        prev = nd
    mN, mP = float(np.median(ctr)), float(np.median(rates))
    print("2. NK on TGV16 M=%s: passes/step %s, vectors/pass %s, clauses %s; median NK contraction %.3g vs median "
          "Picard rate %.3g" % (M, [L["npass"] for L in sn.nk_steps], [L["vectors_per_pass"] for L in sn.nk_steps],
                                sorted(set(L["clause"] for L in sn.nk_steps)), mN, mP))
    assert mN <= 0.2 * mP, (mN, mP)
    uc, sc, rc = run(NK.RHEM3NK, **NP.NK_OPTS)
    assert np.array_equal(uc, un) and sc.cnt.d == sn.cnt.d, "recording changed the march"
    print("3. recording inert (end state, counters)")
    print("ALL PASS")


if __name__ == "__main__":
    main()
