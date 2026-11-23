"""test_v2_ustar.py -- v2_stageb.ustar on the JAX toy with the REAL rhem3 scheme (job 30129661: a diverging Picard on an E
step raised inside GMRES and crashed the generation task):
 (a) M class: Picard first, labelled (by Picard or, on the toy's FD floor, Newton);  (b) E class: Newton first (a reject class);
 (c) a Picard whose solve RAISES (LinAlgError injected) is a failed method: Newton is used, the task does not crash;
 (d) both methods raising -> (None, info) with both reasons, no exception.      python -B test_v2_ustar.py"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_unroll as U  # noqa: E402
import v2_toy as VT  # noqa: E402
import v2_stageb as B  # noqa: E402
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
NF = [0]
H = 0.2


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def main():
    T = VT.make(adv=8.0)
    C = U.scheme_constants()
    o = dict(R3.RULES_G7)
    o.update(preset="g10p")
    sch = R3.RHEM3(T["Prob"](), **o)
    ops = VT.ops_of(T, prob=sch.prob_raw)
    S = T["history"](H)
    u0 = S["u"] + (S["u"] - S["um"])
    nu = 1.0 + float(U.wnorm(u0))
    u, i = B.ustar(ops, C, sch, S, H, u0, "M", nu)
    check("(a) M: Picard tried first (%s), labelled by %s, res %.2e, label ok %s" % (list(i["log"]), i["method"],
                                                                                  i["res_over_nu"] or -1, B.label_ok(i)),
          u is not None and list(i["log"])[0] == "picard" and B.label_ok(i))
    u, i = B.ustar(ops, C, sch, S, H, u0, "E", nu)
    check("(b) E: Newton first (%s), label ok %s" % (i["method"], B.label_ok(i)), i["method"] == "newton" and B.label_ok(i))
    # (e) job 30135386: Newton runs with the EXACT J.f (n2d3 newton_exact's switch) and restores the scheme after
    seen = {}
    f0 = sch.fixed_point_full_nk
    keep = (sch._fcache, sch.o.get("jf"))

    def spy(S_, h_, u_, tol=None, **kw):
        seen.update(fcache=sch._fcache, jf=sch.o.get("jf"), tol=tol)
        return f0(S_, h_, u_, tol=tol, **kw)
    sch.fixed_point_full_nk = spy
    u, i = B.ustar(ops, C, sch, S, H, u0, "L", nu)
    sch.fixed_point_full_nk = f0
    check("(e) Newton with exact J.f (fcache %s, jf %s, tol %s), restored (%s), rule %s" % (
        seen.get("fcache"), seen.get("jf"), seen.get("tol"), (sch._fcache is keep[0], sch.o.get("jf") == keep[1]),
        i.get("rule")), seen.get("fcache") is None and seen.get("jf") == "exact" and seen.get("tol") == 1e-11
        and sch._fcache is keep[0] and sch.o.get("jf") == keep[1] and i.get("label_ok"))
    s0 = ops.solve

    def boom(*a):
        raise np.linalg.LinAlgError("SVD did not converge in Linear Least Squares")
    ops.solve = boom
    u, i = B.ustar(ops, C, sch, S, H, u0, "M", nu)
    check("(c) Picard raising -> %s (log %s)" % (i["method"], {k: v.get("why") for k, v in i["log"].items()
                                                             if isinstance(v, dict)}),
          i["method"] is None or i["method"] == "newton")
    sch.fixed_point_full_nk = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("newton blew up"))
    u, i = B.ustar(ops, C, sch, S, H, u0, "L", nu)
    check("(d) both raising -> None, reasons %s" % sorted(i["log"]), u is None and len(i["log"]) == 2)
    ops.solve = s0
    print("%d failed" % NF[0])
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
