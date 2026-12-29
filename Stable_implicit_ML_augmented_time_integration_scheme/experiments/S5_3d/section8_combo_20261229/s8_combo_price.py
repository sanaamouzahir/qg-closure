"""s8_combo_price.py -- the RE-PRICING block of the combo job (section8_combo_20261229): every price key of the Stage 3 (d = 2)
and Stage 4 (d = 3) production tables, for BOTH linear parts, measured by the f-paired method of PRICE_SPREAD_DIAGNOSIS.md
section 5 (s8_price_pair, switch S8_PRICE_FPAIR), so that Stage 3 / Stage 4 C can be recomputed from the runs' counts.
ADDITIVE (new file).  Nothing of Stage 3 / Stage 4 is changed; the context, the problem and the key set are theirs:
  context   s8_stage3.make_ctx(plan, D) on the plan built IN MEMORY by s8_stage3.build_plan (Stage 4: s8_stage4 imported
            first, which switches s8_stage3 to d = 3 and its four D levels) from the Stage 2 coefficients.json (env
            S8_COEF_SRC, sha256 checked against S8_COEF_SHA256 when set); u(0) of the case, dt = dt_max (the Stage 3/4
            price point).
  problem   s8_linear.make_prob(cx, part) wrapped in s8_stage3._PriceProb (Stage 3/4 child_price's object).
  keys      prices3d.price_keys(...) with Stage 3/4's extra 'caxpy[n]' key = Stage 3/4 child_price's table keys, plus the
            solve keys of prices3d.solve_prices (GMRES: t = a + b k over dt x 0.25, 1, 4, 16, set-up of a new shift on a
            new L) at the poles rhem3.G1 (real) and G2 (complex).
Method (the diagnosis' items 2-4): every key is timed between f brackets (s8_price_pair.measure: 8 rounds, round 1
dropped, 5 f before / 5 f after each batch of 11): r_k = median over the 7 kept rounds of c_k / mean(f before, f after).
GMRES solves: each (shift, dt multiple) point is an f-paired key of its own; the overhead / per-iteration split is then
fitted on the RATIO scale by prices3d.fit_overhead_per_iteration (r = a' + b' k) -> r(solve_x) = a', r(gmres_it_x) = b'.
Set-up of a new shift: a fresh L is made outside the timed window, then L._setup is timed between f brackets (5 per
batch, the same 8 rounds / round 1 dropped).  Iteration counts are read back after the timing and must equal the warm
call's (recorded).  The absolute medians are kept beside the ratios.  No spectra, no table CSV (the Stage 3/4 tables are
not touched).
    python -B s8_combo_price.py --stage 3|4 --part lambda0|lambda0+mu --D D --out DIR      (-> DIR/S<stage>_<L0|L0mu>_D<D>.json)
Refused unless S8_COMBO is on (the combo switch, default off) and S8_PRICE_FPAIR is on."""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
K8 = os.path.join(os.path.dirname(HERE), "section8_20261228")
if K8 not in sys.path:
    sys.path.insert(0, K8)


def _on(name):
    return os.environ.get(name, "").strip().lower() not in ("", "0", "off", "no")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def out_name(stage, part, D):
    return "S%d_%s_D%g.json" % (stage, {"lambda0": "L0", "lambda0+mu": "L0mu"}[part], D)


def _fpair_setup(PP, f, mk, g, dt, rounds=None, nk=5):
    """f-paired set-up of a new shift on a NEW L: the L is made outside the timed window"""
    import jax
    rounds = rounds or PP.ROUNDS
    rr, ab, fall = [], [], []
    for r in range(rounds):
        fb = PP._times(f, PP.NF)
        ts = []
        for _ in range(nk):
            Lf = mk()
            t1 = time.perf_counter()
            jax.block_until_ready(Lf._setup(g, float(dt)))
            ts.append(time.perf_counter() - t1)
        fa = PP._times(f, PP.NF)
        if r == 0:
            continue
        fall.extend(fb + fa)
        rr.append(PP._med(ts) / (0.5 * (PP._med(fb) + PP._med(fa))))
        ab.append(PP._med(ts))
    q = PP._med(rr)
    return dict(ratio=q, rounds=rr, abs_med_s=PP._med(ab), iqr_over_med=(PP._iqr(rr) / q) if q else None,
                flag=bool(q and PP._iqr(rr) / q > 0.05)), fall


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(3, 4), required=True)
    ap.add_argument("--part", choices=("lambda0", "lambda0+mu"), required=True)
    ap.add_argument("--D", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not _on("S8_COMBO"):
        raise SystemExit("s8_combo_price: S8_COMBO is off (the combo switch): refused")
    import s8_price_pair as PP
    if not PP.on():
        raise SystemExit("s8_combo_price: S8_PRICE_FPAIR is off: refused (this block is the f-paired method)")
    dst = os.path.join(a.out, out_name(a.stage, a.part, a.D))
    if os.path.isfile(dst):
        print("done already:", dst, flush=True)
        return 0
    if a.stage == 4:
        import s8_stage4  # noqa: F401  (switches s8_stage3 to d = 3, D levels 0.01, 2, 10, 50; its build_plan)
    import s8_stage3 as S3
    import s8_stage2 as S2
    src = os.environ.get("S8_COEF_SRC")
    if not src or not os.path.isfile(src):
        raise SystemExit("s8_combo_price: S8_COEF_SRC (Stage 2 coefficients.json) missing: %r" % src)
    csha = sha256(src)
    want = os.environ.get("S8_COEF_SHA256")
    if want and want != csha:
        raise SystemExit("s8_combo_price: coefficients sha256 %s != S8_COEF_SHA256 %s" % (csha, want))
    co = json.load(open(src))
    cal = co["calib"]["%d:R" % S3.DIM]
    if a.D not in S3.D_LEVELS:
        raise SystemExit("s8_combo_price: D %g not a Stage %d level %s" % (a.D, a.stage, S3.D_LEVELS))
    import lk_ctx as LC
    LC.enable_x64()
    plan = S3.build_plan(co["coefficients"], cal, a.part, n_scale=S2.N_SCALE)
    import jax
    import jax.numpy as jnp
    from integrators.tools import prices3d as PZ
    from integrators.tools import ledger3d as LG
    from integrators.scheme import rhem3 as R3
    import s8_linear as SL
    w0 = time.time()
    cx, c, rg = S3.make_ctx(plan, a.D)
    u0 = cx.S.u
    prob = S3._PriceProb(SL.make_prob(cx, a.part))
    dt = float(c["dt_max"])
    n = int(u0.size)
    f0 = prob.f(u0, 0.0)
    fc = (f0 + 0.0j).astype(jnp.complex128)
    uc = (u0 + 0.0j).astype(jnp.complex128)
    extra = {LG.vkey("caxpy", n): lambda: uc + complex(0.3, 0.1) * fc}           # Stage 3/4 child_price's extra key
    keys, _ = PZ.price_keys(prob, u0, dt, extra=extra)
    L = prob.Lmake(u0)
    points = {}
    for g, kind in ((R3.G1, "r"), (R3.G2, "c")):
        for m in PZ.SOLVE_DT_MULTS:
            dtm = dt * m
            w, its = L.solve(g, f0, dtm)                                      # warm: compile + set-up of (g, dtm)
            jax.block_until_ready(w)
            k = "solve_%s@dt_x%g" % (kind, m)
            points[k] = dict(kind=kind, shift=str(g), dt_mult=m, dt=dtm, its_warm=int(its))
            keys[k] = (lambda g=g, dtm=dtm: L.solve(g, f0, dtm)[0])
    ratios, fst = PP.measure(keys)
    for k, p in points.items():                                               # iteration count unchanged by the timing
        _, its = L.solve(R3.G1 if p["kind"] == "r" else R3.G2, f0, p["dt"])
        p["its_after"] = int(its)
        p["its_stable"] = p["its_after"] == p["its_warm"]
    sets = {}
    fall_setup = []
    for g, kind in ((R3.G1, "r"), (R3.G2, "c")):
        r, fl = _fpair_setup(PP, keys["f"], lambda: prob.Lmake(u0), g, dt)
        sets["solve_setup_" + kind] = r
        fall_setup.extend(fl)
    fits = {}
    for kind in ("r", "c"):
        pts = [(p["its_warm"], ratios[k]["ratio"]) for k, p in points.items() if p["kind"] == kind]
        aa, bb, note = PZ.fit_overhead_per_iteration(pts)
        fits[kind] = dict(a_ratio=aa, b_ratio=bb, rule=note, points=PZ.fit_details(pts, aa, bb))
    rk = {k: v for k, v in ratios.items() if k not in points}
    rk.update(sets)
    for kind in ("r", "c"):
        rk["solve_" + kind] = dict(ratio=fits[kind]["a_ratio"], fit="ratio scale: r = a' + b' its (overhead)",
                                   flag=any(ratios[k]["flag"] for k, p in points.items() if p["kind"] == kind))
        rk["gmres_it_" + kind] = dict(ratio=fits[kind]["b_ratio"], fit="ratio scale: r = a' + b' its (per iteration)",
                                      flag=rk["solve_" + kind]["flag"])
    cf = fst["median_s"]
    prices = {k: float(v["ratio"]) * cf for k, v in rk.items() if v.get("ratio") is not None}
    prices["f"] = cf
    try:
        gpu = PZ.gpu_model()
    except Exception:                                                         # noqa: BLE001
        gpu = "unknown"
    rec = dict(stage=a.stage, dim=S3.DIM, part=a.part, D=a.D, dt_price=dt, N=cx.N, mu=c["mu"], lambda0=c["lambda0"],
               ratios=rk, solve_points=points, solve_point_ratios={k: ratios[k] for k in points}, solve_fits=fits,
               f_stats=fst, f_setup_brackets_n=len(fall_setup), c_f_s=cf, prices=prices,
               prices_rule="prices[k] = r_k x c_f (c_f = the median of this set's f brackets); the combo summary "
                           "re-forms them with the c_f shared by every set of the same dimension",
               keys=sorted(rk), coef_src=src, coef_sha256=csha, device=str(jax.devices()[0]), gpu_model=gpu,
               laptop=not bool(os.environ.get("SLURM_JOB_ID")), node=os.uname().nodename if hasattr(os, "uname") else None,
               wall_s=time.time() - w0, alone=True, method="s8_price_pair (8 rounds, round 1 dropped, 5 f / 11 k / 5 f)")
    os.makedirs(a.out, exist_ok=True)
    tmp = dst + ".tmp%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, dst)
    flg = sorted(k for k, v in rk.items() if v.get("flag"))
    print("reprice stage %d %s D %g: c_f %.4g s, %d keys, flagged %s, f flag %s (%.0f s)" % (
        a.stage, a.part, a.D, cf, len(rk), flg, fst.get("flag"), rec["wall_s"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
