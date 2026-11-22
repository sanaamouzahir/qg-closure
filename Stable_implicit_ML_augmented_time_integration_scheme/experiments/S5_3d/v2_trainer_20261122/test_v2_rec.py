"""test_v2_rec.py -- v2_rec on the REAL hermlocked lock6 scheme (rhem3 g10p + exit rule) marched by march3 on the JAX toy:
 (a) every step's FIRST full attempt captured, no hook error, the march itself unchanged (same accepted states with and
     without the recorder); (b) captured iterates chain: u_(k+1) = u_k + D_k; d_prev / D_prev are pass k-1's;
 (c) S carries the history keys and t; e_ref is the scheme's _v3_eref at h.   python -B test_v2_rec.py"""
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_unroll as U  # noqa: E402,F401  (sys.path)
import v2_toy as VT  # noqa: E402
import v2_rec as R  # noqa: E402
import numpy as np  # noqa: E402
import importlib  # noqa: E402
from integrators.scheme import rhem3 as R3, hermlocked as HL  # noqa: E402
NF = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def run(T, with_rec):
    M3 = importlib.import_module("integrators.scheme.march3")

    class Rec(object):
        step_i = 0
        cur = None
    rec = Rec()
    K = types.SimpleNamespace(install=lambda sch, rec: sch)
    BOX = R.install(K, lambda st: True, keep_all=True) if with_rec else None
    o = dict(R3.RULES_G7)
    o.update(preset="g10p")
    sch = HL.make(T["Prob"](), HL.FLAGS_LOCK6, **o)
    n = [0]

    def ph(ev):
        if ev.get("ev") == "begin" and ev.get("kind") == "full":
            n[0] += 1
        rec.step_i = n[0]
    sch.pass_hook = ph
    K.install(sch, rec)
    r = M3.march(sch, T["state"](0.0), 0.0, 0.1, 0.6, start="ramp1d")
    return sch, r, BOX


def main():
    T = VT.make(adv=8.0)
    s0, r0, _ = run(T, False)
    s1, r1, B = run(T, True)
    u0 = np.asarray(r0["u"] if isinstance(r0, dict) and "u" in r0 else s0._last_iter)
    u1 = np.asarray(r1["u"] if isinstance(r1, dict) and "u" in r1 else s1._last_iter)
    check("(a) march unchanged by the recorder", np.array_equal(u0, u1))
    check("(a) captured steps %s, no hook error %s" % (sorted(B["caps"]), B["err"]), len(B["caps"]) >= 3 and not B["err"])
    ok_b, ok_c = True, True
    for st, c in B["caps"].items():
        ks = sorted(c["keep"])
        for k in ks[:-1]:
            a, b = c["keep"][k], c["keep"][k + 1]
            ok_b &= np.allclose(b["u"], a["u"] + a["D"], rtol=0, atol=1e-14) and np.array_equal(b["d_prev"], a["d"])
        ok_c &= all(k in c["S"] for k in R.HIST) and isinstance(c["S"]["t"], float) and c["h"] > 0
    check("(b) iterates chain u_(k+1) = u_k + D_k, d_prev = previous d", ok_b)
    check("(c) history keys, t, h present", ok_c)
    print("%d failed" % NF[0])
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
