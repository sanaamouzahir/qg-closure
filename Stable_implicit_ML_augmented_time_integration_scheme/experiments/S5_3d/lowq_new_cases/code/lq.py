"""lq.py -- screening job of the NEW low-q 3-D candidate cases (lq_cases.py; PLAN.md: candidates and the pass rule,
written before the run).  Record only: nothing priced.

  run --case LQ1|LQ2|LQ3 --flux stock|lf|lfsoft --out OUT [--n 64]
      one (case, flux): the context from the analytic state (lq_cases.build), the flux installed at u(0) (stock = the
      production HLLC / Einfeldt f; lf = central flux + dissipation alpha0 frozen at u(0), order_loss ol.install_smooth_
      flux; lfsoft = Rusanov with the smooth local wave speed, order_loss ol3.install_flux 'lfsoft'), then
        reference  RK3 at h_RK3 / REF_SUB from u(0) over SPAN h_RK3 (self-error check at h_RK3 / CHK_SUB); along it,
                   at every integer h_RK3: JAX-Fluids' positivity-limiter counters (e17 make_counted on the live f),
                   min p / min rho, the face-velocity sign-change census (fs.face_flip_mask); the T field statistics
        ladder     dt = m0 x (1, 2, 4) h_RK3, m0 = round(NU0 / acoustic CFL per h_RK3) at u(0) (dt ~ CFL 0.04, 0.08,
                   0.16); window [LEAD, LEAD + WIN] = [8 m0, 24 m0] h_RK3: the formula's exact history for the largest
                   dt starts at the analytic state t = 0; every arm takes WIN / dt steps (16, 8, 4)
        formula    our scheme (rhem3, probe numerics fs.probe_opts: exact J.f, every solve / stop at 1e-12, theta 1e-3,
                   g7 rules) from exact history; its Picard rates q_k = |D_k| / |D_(k-1)| (every pass k >= 1 of every
                   attempt) and the limiter counters on every step state
        member     the one-step member alone (fs.probe_opts member), same ladder
        local      one formula / member step from exact history at LEAD
        RK3        control from the exact state at LEAD at dt = (1/4, 1/2, 1) h_RK3
        smoothness third differences of f along the reference at spacings 1, 2, 4, 8 h_RK3 from LEAD (pair slopes:
                   3 = f smooth along the trajectory), per-entry share with slope < 2 inside / outside the flip mask
  report --out OUT      every json -> OUT/md/LOWQ_SCREEN.md: per (case, flux) tables and the PLAN rule's verdicts
Exit 0 ok, 1 failed.  Every run writes OUT/json/lq_<case>_<flux>.json (skips when complete)."""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "code"), os.path.join(S5, "order_loss", "code"), SI, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

CASES = ("LQ1", "LQ2", "LQ3")
FLUXES = ("stock", "lf", "lfsoft")
SMOOTH_FLUXES = ("lf", "lfsoft")
NU0 = float(os.environ.get("LQ_NU0", "0.04"))           # acoustic CFL of the smallest ladder dt
LADDER = (1, 2, 4)                                        # dt = m0 x LADDER h_RK3
LEAD_K, WIN_K = 8, 16                                     # window [LEAD_K m0, (LEAD_K + WIN_K) m0] h_RK3
REF_SUB = int(os.environ.get("LQ_REF_SUB", "8"))          # reference RK3 at h_RK3 / REF_SUB
CHK_SUB = int(os.environ.get("LQ_CHK_SUB", "4"))          # its self-error check at h_RK3 / CHK_SUB
RK3_FR = (0.25, 0.5, 1.0)                                 # RK3 control dt / h_RK3
SMOOTH_S = (1, 2, 4, 8)                                   # third-difference spacings, h_RK3
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")
ERR_KEYS = ("scheme", "rel_l2") + tuple("rel_" + f for f in FIELDS)
# ---- the pass rule (PLAN.md section 3; constants fixed before the run)
ERR_MIN = 2e-11                                           # a point is used only above max(ERR_MIN, 10 x ref self-error)
MIN_POINTS = 3
Q_MAX = 0.2                                               # median formula q at every ladder dt, every flux
P_FORMULA, P_MEMBER = 4.5, 3.5                            # LS orders (scheme norm) on a smooth flux
RK3_OK = (2.6, 3.4)                                       # harness: RK3 LS order on that flux
U0_TOL = 1e-12                                            # JAX-Fluids u(0) vs the numpy evaluation of the IC strings


def say(msg):
    print("[lq %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def done(p):
    try:
        return bool(json.load(open(p, encoding="utf-8")).get("complete"))
    except (OSError, ValueError):
        return False


def ls_slope(xs, ys):
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if y is not None and x > 0 and y > 0 and math.isfinite(y)]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx > 0 else None


def pair_slopes(xs, ys):
    out = []
    for i in range(len(xs) - 1):
        a, b = ys[i], ys[i + 1]
        out.append(math.log(b / a) / math.log(xs[i + 1] / xs[i]) if (a and b and a > 0 and b > 0
                                                                      and math.isfinite(a) and math.isfinite(b)) else None)
    return out


def qstats(qs):
    v = sorted(x for x in qs if x is not None and math.isfinite(x))
    if not v:
        return dict(n=0, median=None, p90=None, max=None)
    return dict(n=len(v), median=v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2]),
                p90=v[min(len(v) - 1, int(0.9 * len(v)))], max=v[-1])


def git_commit():
    p = os.path.join(SI, "DEPLOY_COMMIT.txt")
    if os.path.isfile(p):
        for tok in open(p, encoding="utf-8").read().split():
            if len(tok) == 40 and all(c in "0123456789abcdef" for c in tok):
                return tok
    return None


# ================================================================================================ one (case, flux)
def run(a):
    fp = os.path.join(a.out, "json", "lq_%s_%s.json" % (a.case, a.flux))
    if done(fp):
        say("%s %s: done" % (a.case, a.flux))
        return 0
    import ol                                            # order_loss helpers (fs / nnj chain before jax)
    import ol3
    import fs as FS
    import nnj as NJ
    import lq_cases as LC
    import jax
    jax.config.update("jax_enable_x64", True)            # float64 mandatory (also asserted by ctx16.make_ctx)
    import jax.numpy as jnp
    from integrators.scheme import march3 as M3
    from integrators.baseline import rk3 as RK
    out = dict(case=a.case, flux=a.flux, N=a.n, commit=git_commit(), job=os.environ.get("SLURM_JOB_ID"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), host=os.uname().nodename,
               device=str(jax.devices()[0]), constants=dict(NU0=NU0, LADDER=LADDER, LEAD_K=LEAD_K, WIN_K=WIN_K,
                                                            REF_SUB=REF_SUB, CHK_SUB=CHK_SUB, RK3_FR=RK3_FR,
                                                            SMOOTH_S=SMOOTH_S), marches=[], local=[], rk3=[])
    tw0 = time.perf_counter()
    case = LC.build(a.case, os.path.join(a.out, "setup", "%s_%s_N%d" % (a.case, a.flux, a.n)), N=a.n)
    out["build_wall_s"] = time.perf_counter() - tw0
    out["info"] = case.info
    out["u0_vs_numpy_ic"] = LC.check_u0(case)
    u0, t0, h = case.u0, float(case.t0), float(case.h)
    pr = case.prob

    class RF:
        Norm = staticmethod(case.cx.S6.Norm)
    out["h_rk3"], out["t0"], out["dx"] = h, t0, case.dx
    out["lambda_max"] = float(case.cx.lambda_max)
    smax0 = float(case.smax(u0))
    acfl_h = smax0 * h / min(case.dx)
    m0 = max(1, int(round(NU0 / acfl_h)))
    Ms = [m0 * k for k in LADDER]
    LEAD, WIN = LEAD_K * m0, WIN_K * m0
    SPAN = LEAD + WIN
    out.update(smax_u0=smax0, acfl_per_h=acfl_h, m0=m0, ladder_dt_over_h=Ms, lead_h=LEAD, win_h=WIN, span_h=SPAN,
               span_time=SPAN * h, ladder_dt=[m * h for m in Ms], ladder_acfl=[acfl_h * m for m in Ms],
               ladder_heat_number=[NJ.xnum(case, u0, m * h) for m in Ms])
    say("%s %s: h_RK3 %.4g, lambda_max %.4g, acfl/h %.4g, m0 %d, ladder %s h (CFL %s), span %d h = %.4g; u0 check %s" % (
        a.case, a.flux, h, out["lambda_max"], acfl_h, m0, Ms, ["%.3f" % x for x in out["ladder_acfl"]], SPAN, SPAN * h,
        out["u0_vs_numpy_ic"]["max"]))
    if a.flux == "lf":
        out["install"] = ol.install_smooth_flux(case, jax, u0)
    elif a.flux == "lfsoft":
        out["install"] = ol3.install_flux(case, jax, u0, "lfsoft")
    wjson(fp, out)
    # ---- limiter counters (the live f, after the flux install) and positivity margins
    import e17_gpu as L17
    if getattr(L17, "jnp", None) is None:
        L17.jnp = jnp
    fc = jax.jit(L17.make_counted(case.cx.ops.RC))
    out["counted_f_vs_prob_f"] = float(jnp.max(jnp.abs(fc(u0)[0] - pr._f(u0))))
    g, Rg = float(case.cx.gas[0]), float(case.cx.gas[1])

    @jax.jit
    def stats(u):
        rho, vel, p, c = ol.prims(case, u)
        T = p / (rho * Rg)
        return jnp.stack([jnp.min(p), jnp.min(rho), jnp.max(T), jnp.min(T), jnp.std(T), jnp.max(jnp.sqrt(
            jnp.sum(vel * vel, axis=0)) / c), 0.5 * jnp.mean(rho * jnp.sum(vel * vel, axis=0))])
    cen = dict(ref=[], steps=[])

    def census(u, where, tag):
        _, cc = fc(u)
        ci, cf = float(cc[0]), float(cc[1])
        if ci > 0 or cf > 0 or not cen[where]:
            cen[where].append([tag, ci, cf])
        cen.setdefault(where + "_n", 0)
        cen[where + "_n"] += 1
        cen.setdefault(where + "_limited", 0)
        cen[where + "_limited"] += int(ci > 0 or cf > 0)
    # ---- reference
    step = RK.make_rk3(pr._f, jit=jax.jit)
    keep = set(range(0, SPAN + 1, m0)) | {LEAD + j * s for s in SMOOTH_S for j in range(4)}
    lat = {}
    tser = []

    def gen():
        u = u0
        lat[0] = u
        census(u, "ref", 0)
        tser.append([0] + [float(x) for x in stats(u)])
        yield u
        for j in range(1, SPAN * REF_SUB + 1):
            u = step(u, h / REF_SUB)
            if j % REF_SUB == 0:
                c = j // REF_SUB
                census(u, "ref", c)
                if c % m0 == 0:
                    tser.append([c] + [float(x) for x in stats(u)])
                if c in keep:
                    lat[c] = u
                yield u
    tw = time.perf_counter()
    mask, flips = FS.face_flip_mask(gen())
    out["ref"] = dict(sub=REF_SUB, wall_s=time.perf_counter() - tw)
    tw = time.perf_counter()
    uc = u0
    for _ in range(SPAN * CHK_SUB):
        uc = step(uc, h / CHK_SUB)
    uT = lat[SPAN]
    fin = bool(jnp.all(jnp.isfinite(uT)))
    d = float(jnp.linalg.norm(uc - uT) / jnp.linalg.norm(uT))
    out["ref"].update(check_sub=CHK_SUB, check_wall_s=time.perf_counter() - tw, finite=fin,
                      self_err_rel_at_T=d / (float(REF_SUB) ** 3 / float(CHK_SUB) ** 3 - 1.0),
                      check_scheme_norm=float(RF.Norm(uT)(uc - uT)), stats_cols=["c", "p_min", "rho_min", "T_max",
                                                                                 "T_min", "T_std", "mach_max", "KE"],
                      stats=tser)
    del uc
    out["flips"] = dict(pairs=len(flips), total_by_direction=[sum(x[dd] for x in flips) for dd in range(3)],
                        pairs_with_flips=sum(1 for x in flips if sum(x) > 0),
                        mask_volume_share=float(jnp.mean(mask.astype(jnp.float64))) if mask is not None else None,
                        spacing_h=1)
    out["census_ref"] = dict(n=cen.get("ref_n", 0), limited=cen.get("ref_limited", 0), rows=cen["ref"][:200])
    say("%s %s reference: %s; flips %s; limited %d of %d" % (a.case, a.flux, {k: out["ref"][k] for k in (
        "wall_s", "self_err_rel_at_T", "finite")}, out["flips"]["total_by_direction"], out["census_ref"]["limited"],
        out["census_ref"]["n"]))
    wjson(fp, out)
    # ---- smoothness of f along the reference (third differences from LEAD)
    try:
        gs = {c: pr._f(lat[c]) for c in sorted({LEAD + j * s for s in SMOOTH_S for j in range(4)})}
        d3 = {s: gs[LEAD + 3 * s] - 3.0 * gs[LEAD + 2 * s] + 3.0 * gs[LEAD + s] - gs[LEAD] for s in SMOOTH_S}
        nrm = [float(jnp.linalg.norm(d3[s])) for s in SMOOTH_S]
        out["smooth"] = dict(s=list(SMOOTH_S), norms=nrm, pair_slopes=pair_slopes(list(SMOOTH_S), nrm),
                             per_field=[pair_slopes(list(SMOOTH_S), [float(jnp.linalg.norm(d3[s][i])) for s in SMOOTH_S])
                                        for i in range(5)],
                             cells=FS.smooth_cells(d3[2], d3[8], mask))
        del gs, d3
    except Exception as ex:                                  # noqa: BLE001
        out["smooth"] = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    for c in list(lat):
        if c % m0 != 0:
            del lat[c]
    wjson(fp, out)
    # ---- our scheme: formula and member over the window from exact history
    base, member = FS.probe_opts()
    cs = LEAD

    def exact_fn(t0_, dt_):
        k1 = (float(t0_) - t0 + float(dt_)) / h
        k2 = k1 + float(dt_) / h
        if abs(k1 - round(k1)) > 1e-6 or abs(k2 - round(k2)) > 1e-6 or int(round(k2)) not in lat:
            raise TypeError("exact start off the lattice: %g %g" % (k1, k2))
        return lat[int(round(k1))], lat[int(round(k2))]
    for kind, opts in (("formula", base), ("member", member)):
        for m in Ms:
            rec = dict(kind=kind, dt_over_h=m, acfl=acfl_h * m)
            tw = time.perf_counter()
            qs, seen = [], set()
            nlim0 = cen.get("steps_limited", 0)

            def on_step(S, r_, u_prev):
                st = getattr(sch, "_last_st", None)
                if st is not None and id(st) not in seen:
                    seen.add(id(st))
                    for at in (st.get("attempts") or []):
                        for p_ in (at.get("passes") or []):
                            if int(p_.get("k") or 0) >= 1:
                                qs.append(p_.get("rate_tested", p_.get("q_D")))
                census(S["u"], "steps", "%s m%d t%.6g" % (kind, m, (float(S["t"]) - t0) / h))
            try:
                sch = NJ.scheme(case, opts=dict(opts, start_exact="on"))
                sch.exact_start_fn = exact_fn
                c_st = cs - 2 * m
                res = M3.march(sch, lat[c_st], t0 + c_st * h, m * h, t0 + SPAN * h, start="ramp1d", on_step=on_step)
                pr.take()
                rec.update(status=res["status"], t_end_over_h=(float(res["t"]) - t0) / h,
                           n_subfb=int(sch.cnt.d.get("n_subfb", 0)), err=FS.err_rec(res["u"], uT, RF, pr.norm),
                           n_steps=sum(1 for r in res["records"] if isinstance(r, dict) and r.get("kind") in (
                               "three_step", "three_step_substep_fallback")),
                           n_records=len(res["records"]), counters={k: v for k, v in sch.cnt.d.items()
                                                                    if isinstance(v, (int, float))})
            except Exception as ex:                          # noqa: BLE001
                rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
                rec["tb"] = traceback.format_exc()[-1500:]
            rec["q"] = qstats(qs)
            rec["q_all"] = [float(x) for x in qs if x is not None][:2000]
            rec["steps_limited"] = cen.get("steps_limited", 0) - nlim0
            rec["wall_s"] = time.perf_counter() - tw
            out["marches"].append(rec)
            say("%s %s %s dt/h %d (CFL %.3f): %s err %s q %s" % (a.case, a.flux, kind, m, acfl_h * m, json.dumps(
                {k: rec.get(k) for k in ("status", "n_subfb", "error", "steps_limited")}),
                (rec.get("err") or {}).get("scheme"), rec["q"]))
            wjson(fp, out)
    out["census_steps"] = dict(n=cen.get("steps_n", 0), limited=cen.get("steps_limited", 0),
                               rows=[r for r in cen["steps"] if r[1] > 0 or r[2] > 0][:200])
    # ---- local: one step from exact history at LEAD
    for kind, opts in (("formula", base), ("member", member)):
        for m in Ms:
            rec = dict(kind=kind, dt_over_h=m)
            try:
                sch = NJ.scheme(case, opts=dict(opts))
                S, _ = sch.exact_history(lat[cs], lat[cs + m], lat[cs + 2 * m], t0 + cs * h, m * h)
                S2, rr = sch.step(S, m * h)
                pr.take()
                rec.update(fell_back=(bool(rr.get("substep_fallback")) if kind == "formula" else None),
                           err=FS.err_rec(S2["u"], lat[cs + 3 * m], RF, pr.norm))
            except Exception as ex:                          # noqa: BLE001
                rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
            out["local"].append(rec)
    wjson(fp, out)
    # ---- RK3 control
    for fr in RK3_FR:
        n = int(round(WIN / fr))
        uu = lat[cs]
        for _ in range(n):
            uu = step(uu, fr * h)
        out["rk3"].append(dict(dt_over_h=fr, n=n, err=FS.err_rec(uu, uT, RF, pr.norm)))
    out["summary"] = summarize(out)
    out["complete"] = True
    out["wall_s"] = time.perf_counter() - tw0
    wjson(fp, out)
    say("%s %s summary: %s" % (a.case, a.flux, json.dumps(out["summary"])[:700]))
    return 0


def summarize(out):
    """LS slopes (scheme norm and every ERR_KEYS) over the usable points: error > max(ERR_MIN, 10 x ref self-error),
    finite; formula rows also status ok and no fallback (n_subfb 0); a slope with < MIN_POINTS points is None"""
    floor = max(ERR_MIN, 10.0 * float((out.get("ref") or {}).get("self_err_rel_at_T") or 0.0))
    s = {"floor": floor}

    def slope(rows, use):
        res, npts, pairs = {}, {}, {}
        for k in ERR_KEYS:
            xs, ys = [], []
            for r in sorted(rows, key=lambda r: r["dt_over_h"]):
                e = (r.get("err") or {}).get(k)
                if use(r) and e is not None and math.isfinite(e) and e > floor:
                    xs.append(r["dt_over_h"])
                    ys.append(e)
            res[k] = ls_slope(xs, ys) if len(xs) >= MIN_POINTS else None
            npts[k] = len(xs)
            pairs[k] = pair_slopes(xs, ys)
        res["n_points"], res["pairs"] = npts, pairs
        return res
    mk = out.get("marches") or []
    s["march_formula"] = slope([r for r in mk if r["kind"] == "formula"],
                               lambda r: r.get("status") == "ok" and not r.get("n_subfb"))
    s["march_member"] = slope([r for r in mk if r["kind"] == "member"], lambda r: r.get("status") == "ok")
    s["local_formula"] = slope([r for r in out.get("local") or [] if r["kind"] == "formula"],
                               lambda r: not r.get("fell_back") and "error" not in r)
    s["local_member"] = slope([r for r in out.get("local") or [] if r["kind"] == "member"], lambda r: "error" not in r)
    s["rk3"] = slope(out.get("rk3") or [], lambda r: True)
    s["q_formula"] = {str(r["dt_over_h"]): (r.get("q") or {}) for r in mk if r["kind"] == "formula"}
    s["q_member"] = {str(r["dt_over_h"]): (r.get("q") or {}) for r in mk if r["kind"] == "member"}
    s["limited_states"] = (out.get("census_ref") or {}).get("limited", 0) + (out.get("census_steps") or {}).get(
        "limited", 0)
    s["census_states"] = (out.get("census_ref") or {}).get("n", 0) + (out.get("census_steps") or {}).get("n", 0)
    return s


# ================================================================================================ report + verdicts
def verdict(rows):
    """the PLAN rule for one case from its (flux -> json) rows: (word, reasons, details).  Each item is 'pass', 'fail'
    or 'none' (no verdict: missing data); PASS needs all three pass, FAIL any fail, else NO VERDICT; STOP first"""
    det = {}
    if set(rows) != set(FLUXES) or not all(r.get("complete") for r in rows.values()):
        return "NO VERDICT", ["incomplete: complete fluxes %s" % sorted(k for k, r in rows.items() if r.get("complete"))], det
    stop = []
    for fl, r in rows.items():
        if (r.get("u0_vs_numpy_ic") or {}).get("max", 1.0) > U0_TOL:
            stop.append("%s: u(0) differs from the IC formula by %.3g" % (fl, r["u0_vs_numpy_ic"]["max"]))
        if not (r.get("ref") or {}).get("finite"):
            stop.append("%s: reference not finite" % fl)
    if stop:
        return "STOP", stop, det
    item = {}
    # (a) q: median formula rate < Q_MAX at every ladder dt, every flux (>= 5 rates per cell)
    qbad, qmiss = [], []
    for fl, r in sorted(rows.items()):
        for m, q in r["summary"]["q_formula"].items():
            if not q or (q.get("n") or 0) < 5:
                qmiss.append("%s dt/h %s" % (fl, m))
            elif q["median"] >= Q_MAX:
                qbad.append("%s dt/h %s median %.3g" % (fl, m, q["median"]))
    item["q"] = "fail" if qbad else ("none" if qmiss else "pass")
    det["q"] = "; ".join(qbad or qmiss) or "every median < %g" % Q_MAX
    # (b) limiters: 0 limited states anywhere
    lim = {fl: r["summary"]["limited_states"] for fl, r in rows.items()}
    nst = {fl: r["summary"]["census_states"] for fl, r in rows.items()}
    item["limiters"] = "pass" if not any(lim.values()) and all(nst.values()) else ("fail" if any(lim.values()) else "none")
    det["limiters"] = "limited %s of %s states" % (lim, nst)
    # (c) order on a smooth flux, with a valid RK3 harness on that flux
    res, orders = {}, {}
    for fl in FLUXES:
        sm = rows[fl]["summary"]
        pf, pm, pr = sm["march_formula"]["scheme"], sm["march_member"]["scheme"], sm["rk3"]["scheme"]
        orders[fl] = dict(formula=pf, member=pm, rk3=pr, formula_rel_l2=sm["march_formula"]["rel_l2"],
                          member_rel_l2=sm["march_member"]["rel_l2"])
        if fl in SMOOTH_FLUXES:
            if pf is None or pm is None or pr is None:
                res[fl] = "none"
            elif not RK3_OK[0] <= pr <= RK3_OK[1]:
                res[fl] = "none"                         # harness invalid on this flux: no verdict from it
            else:
                res[fl] = "pass" if (pf >= P_FORMULA and pm >= P_MEMBER) else "fail"
    det["orders"] = orders
    det["order_by_smooth_flux"] = res
    item["order"] = "pass" if "pass" in res.values() else ("fail" if "fail" in res.values() else "none")
    word = "PASS" if all(v == "pass" for v in item.values()) else (
        "FAIL" if "fail" in item.values() else "NO VERDICT")
    why = ["q %s (%s)" % (item["q"], det["q"]), "limiters %s (%s)" % (item["limiters"], det["limiters"]),
           "order %s (smooth fluxes %s; orders formula/member/RK3: %s)" % (
               item["order"], res, {fl: "%s/%s/%s" % (fmt(o["formula"], "%.2f"), fmt(o["member"], "%.2f"),
                                                      fmt(o["rk3"], "%.2f")) for fl, o in orders.items()})]
    det["items"] = item
    return word, why, det


def fmt(x, f="%.3g"):
    return "–" if x is None else (f % x if isinstance(x, (int, float)) else str(x))


def report(a):
    rows = {}
    for p in sorted(glob.glob(os.path.join(a.out, "json", "lq_*_*.json"))):
        try:
            r = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows.setdefault(r["case"], {})[r["flux"]] = r
    L = ["# New low-q 3-D cases: screening (rules: lowq_new_cases/PLAN.md section 3, fixed before the run)", ""]
    L.append("Pass rule: q (median formula Picard rate) < %g at every ladder dt on every flux; 0 limited states (every "
             "h_RK3 of the reference + every scheme step state, every flux); on a smooth flux (lf or lfsoft) formula LS "
             ">= %g and member LS >= %g (scheme norm, >= %d usable points, no formula fallback) with RK3 LS in [%g, %g]."
             % (Q_MAX, P_FORMULA, P_MEMBER, MIN_POINTS, RK3_OK[0], RK3_OK[1]))
    L.append("")
    L.append("## Verdicts")
    L.append("")
    for c in CASES:
        w, why, det = verdict(rows.get(c, {}))
        L.append("- **%s: %s** — %s" % (c, w, "; ".join(why)))
    L.append("")
    for c in CASES:
        L.append("## %s" % c)
        L.append("")
        rc = rows.get(c, {})
        if not rc:
            L.append("no record")
            L.append("")
            continue
        r0 = next(iter(rc.values()))
        cand = ((r0.get("info") or {}).get("candidate") or {})
        L.append("%s. h_RK3 %s, lambda_max %s, acoustic CFL per h_RK3 %s, m0 %s, ladder dt/h_RK3 %s (CFL %s, heat number "
                 "%s), window [%s, %s] h_RK3 = %s time units." % (
                     cand.get("name"), fmt(r0.get("h_rk3")), fmt(r0.get("lambda_max")), fmt(r0.get("acfl_per_h")),
                     r0.get("m0"), r0.get("ladder_dt_over_h"), [fmt(x) for x in r0.get("ladder_acfl") or []],
                     [fmt(x) for x in r0.get("ladder_heat_number") or []], r0.get("lead_h"), r0.get("span_h"),
                     fmt(r0.get("span_time"))))
        L.append("")
        L.append("| flux | q formula median (max) per dt | q member median | limited / census states | face flips x,y,z "
                 "(mask share) | f smoothness pair slopes | formula LS (pairs) | member LS (pairs) | RK3 LS | local "
                 "formula / member | formula errors (scheme) | fallbacks | ref self-err | u0 check |")
        L.append("|" + "---|" * 14)
        for fl in FLUXES:
            r = rc.get(fl)
            if not r:
                L.append("| %s | no record |" % fl + " |" * 12)
                continue
            sm = r.get("summary") or {}
            if not sm:
                L.append("| %s | incomplete (%s) |" % (fl, "; ".join(m.get("error", "") for m in r.get("marches", [])
                                                                     if m.get("error"))[:200]) + " |" * 12)
                continue
            qf = "; ".join("%s: %s (%s)" % (m, fmt(q.get("median")), fmt(q.get("max")))
                           for m, q in sm["q_formula"].items())
            qm = "; ".join("%s: %s" % (m, fmt(q.get("median"))) for m, q in sm["q_member"].items())
            fl_ = r.get("flips") or {}
            smo = (r.get("smooth") or {}).get("pair_slopes")
            mf, mm = sm["march_formula"], sm["march_member"]
            errs = ", ".join("%s: %s" % (m["dt_over_h"], fmt((m.get("err") or {}).get("scheme")))
                             for m in r["marches"] if m["kind"] == "formula")
            fb = [m.get("n_subfb") for m in r["marches"] if m["kind"] == "formula"]
            L.append("| %s | %s | %s | %s / %s | %s (%s) | %s | %s (%s) | %s (%s) | %s | %s / %s | %s | %s | %s | %s |" % (
                fl, qf, qm, sm["limited_states"], sm["census_states"], fl_.get("total_by_direction"),
                fmt(fl_.get("mask_volume_share")), [fmt(x, "%.2f") for x in smo or []], fmt(mf["scheme"], "%.2f"),
                ", ".join(fmt(x, "%.2f") for x in mf["pairs"]["scheme"]), fmt(mm["scheme"], "%.2f"),
                ", ".join(fmt(x, "%.2f") for x in mm["pairs"]["scheme"]), fmt(sm["rk3"]["scheme"], "%.2f"),
                fmt(sm["local_formula"]["scheme"], "%.2f"), fmt(sm["local_member"]["scheme"], "%.2f"), errs, fb,
                fmt((r.get("ref") or {}).get("self_err_rel_at_T")), fmt((r.get("u0_vs_numpy_ic") or {}).get("max"))))
        L.append("")
        L.append("Rel l2 LS (formula / member): " + "; ".join(
            "%s %s / %s" % (fl, fmt(((rc.get(fl) or {}).get("summary") or {}).get("march_formula", {}).get("rel_l2"),
                                    "%.2f"),
                            fmt(((rc.get(fl) or {}).get("summary") or {}).get("march_member", {}).get("rel_l2"), "%.2f"))
            for fl in FLUXES))
        st = (r0.get("ref") or {}).get("stats") or []
        if st:
            L.append("")
            L.append("Heat-transport dynamics along the reference (flux %s): T std %s -> %s, T max %s -> %s, max Mach %s "
                     "-> %s, min p %s, min rho %s." % (r0["flux"], fmt(st[0][5]), fmt(st[-1][5]), fmt(st[0][3]),
                                                       fmt(st[-1][3]), fmt(st[0][6]), fmt(st[-1][6]),
                                                       fmt(min(x[1] for x in st)), fmt(min(x[2] for x in st))))
        L.append("")
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    p = os.path.join(a.out, "md", "LOWQ_SCREEN.md")
    with open(p + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(p + ".tmp", p)
    print("\n".join(L[:12]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", choices=CASES)
    ap.add_argument("--flux", choices=FLUXES, default="stock")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args(argv)
    try:
        return {"run": run, "report": report}[a.cmd](a)
    except Exception as ex:                                  # noqa: BLE001
        print("FAILED %s: %s\n%s" % (a.cmd, ex, traceback.format_exc()), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
