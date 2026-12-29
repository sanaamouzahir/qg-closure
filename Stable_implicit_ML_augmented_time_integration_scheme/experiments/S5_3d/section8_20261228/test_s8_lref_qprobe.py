"""test_s8_lref_qprobe.py -- laptop smoke (v) of s8_lref.py: HERM(3,1) NEW (Stage 3 builder herm_scheme_st3, tol_p 1e-7, full 3e-10, exit ON, B = 19) with L_ref ON
(variant from argv) or the locked L_lambda0 / L_lambda0 + L_mu, d = 2 slab at 16^2, D level from argv, dt = Courant C x
dx / smax(u0); a few full steps after the HERM(1,2) ramp; q per pass of every full step (pass_hook, record only).
    S5_CODE_ROOT=<tree> S8_COEF=<Stage 2 coefficients.json> S8_TEST_NSCALE=0.25 \
    python -B test_s8_lref_qprobe.py VARIANT(a|b|lambda0|lambda0+mu) D COURANT NFULL OUT_JSON
Same builder as the Stage 3 HERM child (s8_stage3.herm_scheme_st3) and the same march (march3.march, start ramp1d); the
Courant number is free (the Stage 3 ladder stops at 0.6) so the large-step regime |z_L| >> 1 of spec section 1 is reached.
Record only; laptop CPU."""
import json
import math
import os
import sys
import time

SIW = os.environ["S5_CODE_ROOT"]
S8 = os.path.join(SIW, "experiments", "S5_3d", "section8_20261228")
sys.path.insert(0, S8)
import s8_stage3 as S3  # noqa: E402  (sets the Stage 3 sys.path)


def main(argv):
    var, D, C, nfull, outp = argv[0], float(argv[1]), float(argv[2]), int(argv[3]), argv[4]
    import numpy as np
    import pa_ctx_s8 as X8
    import s8_lref as LR
    import s8_decisions_20261228 as D8
    from integrators.scheme import march3
    co = json.load(open(os.environ["S8_COEF"]))["coefficients"]
    mu = co["2:%g" % D]["mu"]
    cx = X8.make_ctx(2, D8.LAMBDA0_FIXED[2], mu, n_scale=float(os.environ.get("S8_TEST_NSCALE", "0.25")))
    part = "lambda0"
    if var in LR.VARIANTS:
        LR.install(var)
    else:
        part = var
    sch, prob = S3.herm_scheme_st3(cx, part, piece_exit=True)
    g = float(cx.gas[0])
    s0, dx = X8.smax0(cx), X8.dx_min(cx)
    dt = C * dx / s0
    rows = []

    def hook(ev):
        if ev.get("kind") == "full" and ev.get("ev") == "pass":
            rows.append(dict(k=ev.get("k"), nd=ev.get("nd"), q=ev.get("q"), t1=None))
        elif ev.get("kind") == "full" and ev.get("ev") in ("begin", "end"):
            rows.append(dict(ev=ev.get("ev"), ok=ev.get("ok"), reason=ev.get("reason"), h=ev.get("h"), t1=ev.get("t1")))
    sch.pass_hook = hook
    w0 = time.time()
    st, err, res = None, None, None
    try:
        res = march3.march(sch, cx.S.u, 0.0, dt, (3 + nfull) * dt, start="ramp1d")
        st = res["status"]
    except Exception as ex:  # noqa: BLE001
        err = "%s: %s" % (type(ex).__name__, str(ex)[:400])
    L = getattr(prob, "_Lref", None)
    ms = LR.mach_stats(np, cx.S.u, g)
    ref = L.rec if L is not None else None
    out = dict(variant=var, D=D, mu=mu, courant=C, dt=dt, nfull=nfull, status=st, err=err, wall_s=time.time() - w0,
               mach=ms, pred_2M_M2=dict(max=2 * ms["mach_max"] + ms["mach_max"] ** 2,
                                        mean=2 * ms["mach_mean"] + ms["mach_mean"] ** 2),
               z_acoustic_max=(dt * float(np.abs(np.linalg.eigvals(np.asarray(L.S).reshape(-1, 5, 5)).imag).max())
                               if L is not None else None),
               lref=ref, lref_setup=(L.setup_cost() if L is not None else None), passes=rows,
               s8_piece=dict(sch.s8_piece), scheme_check=LR.check_scheme(sch), halvings=(res or {}).get("halvings")
               if st else None, counters=dict(sch.cnt.d))
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    qs = [r["q"] for r in rows if r.get("q") is not None]
    print("v %s D %g C %g dt %.4g: status %s err %s, %d full passes, q %s, pred 2M+M^2 %s" % (
        var, D, C, dt, st, err, len(qs), ["%.3g" % q for q in qs[:40]], out["pred_2M_M2"]))


if __name__ == "__main__":
    main(sys.argv[1:])
