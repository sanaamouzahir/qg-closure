"""test_s8_lref_A12.py -- spec SPEC_partI_Lref_acoustics_20261228 A1, A2 on the REAL modules (d = 2, 64^2 slab, the
Stage 3 calibration of level D), arms R2 ('r2'), R3a ('a'), R3b ('b').
    python -B test_s8_lref_A12.py D OUT_JSON
A1: L_ref applied by the FFT symbol vs the code's own jvp at u_ref (two independent paths), 5 random vectors (4 real, 1
    complex); relative error |a - b|_2 / |b|_2 and max-abs relative; bar 1e-11.
A2: (I - g dt L_ref) w = b solved by the dense per-wavenumber inverse, residual by the DIRECT jvp, both HERM(3,1) shifts
    (rhem3 G1 real, G2 complex), 5 right-hand sides, dt = the Courant 0.6, 2.4, 9.6 steps; relative residual
    |b - (w - g dt J w)|_2 / |b|_2; bar 1e-11."""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_s8_lref  # noqa: E402,F401  (sets the paths)


def main(argv):
    import numpy as np
    import jax.numpy as jnp
    import pa_ctx_s8 as X8
    import s8_lref as LR
    from integrators.scheme import rhem3 as R3
    D, outp = float(argv[0]), argv[1]
    co = json.load(open(os.environ["S8_COEF"]))["coefficients"]
    mu = float(co["2:%g" % D]["mu"])
    cx = X8.make_ctx(2, 7.08, mu)
    s0, dxm = X8.smax0(cx), X8.dx_min(cx)
    rng = np.random.default_rng(29122026)
    sh = cx.S.u.shape
    out = dict(D=D, mu=mu, grid=list(sh), arms={})
    fails = []
    nrm = lambda x: float(jnp.sqrt(jnp.sum(jnp.abs(x) ** 2)))          # noqa: E731
    for var in ("r2", "a", "b"):
        prob = LR.make_prob(cx, var)
        L = prob.Lmake(cx.S.u)
        R_ = out["arms"][var] = dict(ref=L.rec, form=L.form)
        a1 = []
        for s in range(5):
            v = rng.standard_normal(sh) if s < 4 else rng.standard_normal(sh) + 1j * rng.standard_normal(sh)
            v = jnp.asarray(v)
            x, y = L.apply(v), L.jvp_ref(v)
            a1.append(dict(complex=bool(s == 4), rel_l2=nrm(x - y) / nrm(y),
                           rel_maxabs=float(jnp.max(jnp.abs(x - y)) / jnp.max(jnp.abs(y)))))
        R_["A1"] = a1
        ok1 = max(r["rel_l2"] for r in a1) < 1e-11
        a2 = []
        for C in (0.6, 2.4, 9.6):
            dt = C * dxm / s0
            for gname, g in (("G1", R3.G1), ("G2", R3.G2)):
                for s in range(5):
                    b = jnp.asarray(rng.standard_normal(sh))
                    w, _ = L.solve(g, b, dt)
                    res = b - (w - g * dt * L.jvp_ref(w))
                    a2.append(dict(courant=C, dt=dt, shift=gname, rel_res=nrm(res) / nrm(b)))
        R_["A2"] = a2
        ok2 = max(r["rel_res"] for r in a2) < 1e-11
        R_["A1_max"], R_["A2_max"] = max(r["rel_l2"] for r in a1), max(r["rel_res"] for r in a2)
        R_["A1_ok"], R_["A2_ok"] = ok1, ok2
        print("%-3s A1 max rel %.2e %s | A2 max rel res %.2e %s" % (var, R_["A1_max"], "OK" if ok1 else "FAIL",
                                                                   R_["A2_max"], "OK" if ok2 else "FAIL"), flush=True)
        if not (ok1 and ok2):
            fails.append(var)
        prob.solves = []
    out["fails"] = fails
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
