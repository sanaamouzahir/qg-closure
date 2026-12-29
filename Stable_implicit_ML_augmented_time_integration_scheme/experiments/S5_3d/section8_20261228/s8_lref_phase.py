"""s8_lref_phase.py -- Phases A and B of SPEC_partI_Lref_acoustics_20261228 (sections 3, 4): one HERM(3,1) run per call with
the arm's linear part, the case data of 4.1, the step-equation check A4, and the device prices of the new operation types.
ADDITIVE: every numerical piece is an existing function (s8_stage3.herm_build = the Stage 3 HERM(3,1) NEW through
pa_run.scheme_checked; march3.march with the HERM(1,2) ramp; s8_stage3 ShareHook / _hl_records / herm_summary; prices3d /
s8_st3_post pricing; ts_spec.power_ritz2); the linear part is s8_lref's (switch installed in this process only).
    python -B s8_lref_phase.py run   --arm R2|R3a|R3b|R1 --D D --courant C --out DIR [--mach M] [--tf T] [--series 50]
                                     [--maxsteps N] [--a4]
    python -B s8_lref_phase.py case  --arm ... --D D --out DIR [--mach M] [--maxit 400]
    python -B s8_lref_phase.py price --arm ... --D D --out DIR
ARMS (spec 2.4): R1 = L_lambda0 + L_mu re-formed (the locked part; Stage 3 runs are R1's record, not rerun here -- 'R1' only
  for laptop prices), R2 = s8_lref 'r2', R3a = 'a', R3b = 'b'.
CASE: d = 2, 64^2 slab, lambda0 = 7.08, mu = the Stage 2 calibration of level D (env S8_COEF = coefficients_stage2.json), t_f =
  min(8, 1/(2 nu)) (Stage 3) unless --tf; --mach M: the initial velocity amplitude V0 (the case's own parameter, u = V0 sin x
  cos y, v = -V0 cos x sin y, p = p0 + rho0 V0^2 (cos 2x + cos 2y)/4, rho0 = 1, p0 = 100) set so that max |u|/c at t = 0 = M
  (bisection on the cell-centre grid), in memory (pa_ctx_s8.ic_strings / ic_numpy replaced in this process).
RUNG (4.2): dt = t_f / N, N = ceil(t_f smax(u0) / (dx C)) (the Stage 3 rule); N >= 20 full, 8..19 iteration_only, < 8 not run.
eps_T: |U - R|_2 / |R|_2 with R the Stage 3 RK3 reference at h/2 (env S8_REFDIR/D<D>_h2/state_tf.npy), floor (8/7)|R_h - R|/|R|
  -- only for the Stage 3 cases (no --mach, no --tf).
RECORDS (4.4): Stage 3's end record + q statistics of the full-step attempts (median, p90, max, median of the last q before
  acceptance), halved steps, deepest halving, the rejected-update shares, series every --series steps (L2 norms of the
  deviations of rho, m, E from their volume means; admissibility), the L_ref set-up log; work C with this device's price
  table (price phase) when OUT/../prices_<arm>.json exists.
A4 (--a4): after each accepted full step, the HERM(3,1) step equation (rhem3 HEM3 weights, the f-form of rhem3.step's G)
  E(hL) u - [P(hL) u_n + h EW0 N_n + h EWm1 N_m + h EWm2 N_q + h EW1 N(u) + h^2 EWd Ndot(u)] is recomputed OUTSIDE the solver
  loop with L applied by the DIRECT jvp at u_ref (no FFT, no solve), N = f - L u, Ndot = J f - L f with J f by the scheme's
  own finite-difference product (the locked jf = 'fd') and, beside it, by the exact jvp; reported as |E^-1 R| (FFT inverse)
  / (1 + |u|) in the scheme norm against the full-step stop tolerance 3e-10."""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import s8_stage3 as S3  # noqa: E402  (sets the Stage 3 sys.path; pure python at import)

ARMS = {"R1": None, "R2": "r2", "R3a": "a", "R3b": "b"}
LADDER = (0.16, 0.32, 0.45, 0.6, 0.9, 1.2, 1.8, 2.4, 3.6, 4.8, 7.2, 9.6)
LAMBDA0 = 7.08
V0_BASE = 1.0


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(o, fh, indent=1, default=str)


def coef(D):
    co = json.load(open(os.environ["S8_COEF"]))["coefficients"]
    return float(co["2:%g" % D]["mu"])


def t_final(mu):
    return min(8.0, 1.0 / (2.0 * mu))


# ------------------------------------------------------------------------------------------------ Mach-scaled initial data
def v0_for_mach(M, n=64):
    import numpy as np
    x = (np.arange(n) + 0.5) * 2 * math.pi / n
    X, Y = np.meshgrid(x, x, indexing="ij")

    def mach(V0):
        p = 100.0 + V0 * V0 * (np.cos(2 * X) + np.cos(2 * Y)) / 4.0
        sp = V0 * np.sqrt((np.sin(X) * np.cos(Y)) ** 2 + (np.cos(X) * np.sin(Y)) ** 2)
        return float(np.max(sp / np.sqrt((5.0 / 3.0) * p)))
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mach(mid) < M else (lo, mid)
    return 0.5 * (lo + hi), mach(0.5 * (lo + hi))


def install_v0(V0):
    import pa_ctx_s8 as X8
    r = repr(float(V0))

    def ic_strings(d):
        assert int(d) == 2
        return {"rho": "lambda x,y,z: 1.0 + 0.0*x",
                "u": "lambda x,y,z: %s*jnp.sin(x)*jnp.cos(y) + 0.0*z" % r,
                "v": "lambda x,y,z: -%s*jnp.cos(x)*jnp.sin(y) + 0.0*z" % r,
                "w": "lambda x,y,z: 0.0*x",
                "p": "lambda x,y,z: 100.0 + %s*(jnp.cos(2.0*x) + jnp.cos(2.0*y))/4.0 + 0.0*z" % repr(float(V0) ** 2)}

    def ic_numpy(np, d, X_, Y, Z):
        assert int(d) == 2
        return dict(rho=1.0 + 0 * X_, u=V0 * np.sin(X_) * np.cos(Y), v=-V0 * np.cos(X_) * np.sin(Y), w=0 * X_,
                    p=100.0 + V0 * V0 * (np.cos(2 * X_) + np.cos(2 * Y)) / 4.0)
    X8.ic_strings, X8.ic_numpy = ic_strings, ic_numpy


def make_case(a):
    import pa_ctx_s8 as X8
    mu = coef(a.D)
    info = dict(D=a.D, mu=mu, lambda0=LAMBDA0)
    if a.mach is not None:
        V0, Mg = v0_for_mach(a.mach)
        install_v0(V0)
        info.update(mach_target=a.mach, V0=V0, mach_grid_formula=Mg)
    cx = X8.make_ctx(2, LAMBDA0, mu, n_scale=float(os.environ.get("S8_TEST_NSCALE", "1") or 1))
    info["ic_check"] = X8.ic_check(__import__("numpy"), cx)
    return cx, info


def install_arm(arm):
    v = ARMS[arm]
    import s8_lref as LR
    LR.install(v)
    return "lambda0+mu" if v is None else "lambda0"


class NS:
    pass


def build(a, cx, arm):
    import lk_valid as LV
    part = install_arm(arm)
    staged = os.environ.get("S8_HERM_OPTS_JSON")      # the Stage 3 RUN's own inputs/herm_scheme_options.json (copied)
    if staged:
        wjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), json.load(open(staged)))
    else:
        ho = LV.herm_opts_record(os.environ.get("PA_HERM_OPTS_SRC", LV.HERM_OPTS_SRC))
        if ho:
            wjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), ho)
    sch, prob, chk = S3.herm_build(a, cx, part)
    import s8_lref as LR
    chk["lref_scheme_check"] = LR.check_scheme(sch)
    return sch, prob, chk, part


def rung(cx, C, tf, N=None):
    import pa_ctx_s8 as X8
    s0, dx = X8.smax0(cx), X8.dx_min(cx)
    N = int(N) if N else int(math.ceil(tf * s0 / (dx * C) - 1e-9))   # --N: a Stage 3 rung's own step count
    st = "full" if N >= 20 else ("iteration_only" if N >= 8 else "not_run_N_below_8")
    return dict(courant=C, N=N, dt=tf / N, t_f=tf, courant_actual=(tf / N) * s0 / dx, s0=s0, dx=dx, status=st)


def dev_norms(jnp, U, g):
    out = {}
    for k, sl in (("rho", slice(0, 1)), ("mom", slice(1, 4)), ("E", slice(4, 5))):
        x = U[sl]
        out["l2_dev_" + k] = float(jnp.sqrt(jnp.mean(jnp.sum((x - jnp.mean(x, axis=tuple(range(1, x.ndim)), keepdims=True))
                                                              ** 2, axis=0))))
    out.update(S3.diag(jnp, U, g))
    return out


# ------------------------------------------------------------------------------------------------ A4
class A4:
    """the step equation of every accepted full step, recomputed outside the solver loop (see the module docstring)"""

    def __init__(self, sch, prob, L):
        from integrators.scheme import rhem3 as R3
        self.sch, self.p, self.L, self.H = sch, prob, L, R3.HEM3
        self.rows = []

    def _poly(self, coeffs, v, h):
        out = coeffs[-1] * v
        for c in reversed(coeffs[:-1]):
            out = h * self.L.jvp_ref(out) + c * v
        return out

    def check(self, Sp, S, h, rec):
        jnp, p, H = self.p.jnp, self.p, self.H
        un, um, uq, u = Sp["u"], Sp["um"], Sp["uq"], S["u"]
        f = lambda x: p.f(x, 0.0)                                       # noqa: E731
        fn, fm, fq, fu = f(un), f(um), f(uq), f(u)
        Lj = self.L.jvp_ref
        N = lambda x, fx: fx - Lj(x)                                    # noqa: E731
        out = {}
        def jfd(x, fx):                                  # rhem3._jvp_fd's formula, uncharged (never touches the run's ledger)
            from integrators.scheme import rhem3 as R3
            eps = R3.FD_EPS * (1.0 + float(p.norm(x))) / float(p.norm(fx))
            return (p.f(x + eps * fx, 0.0) - fx) * (1.0 / eps)
        for tag, jf in (("fd", jfd), ("exact", lambda x, fx: p.jvp(x, fx))):
            Nd = jf(u, fu) - Lj(fu)
            rhs = (self._poly(H["P"], un, h) + h * self._poly(H["EW0"], N(un, fn), h)
                   + h * self._poly(H["EWm1"], N(um, fm), h) + h * self._poly(H["EWm2"], N(uq, fq), h)
                   + h * self._poly(H["EW1"], N(u, fu), h) + h * h * self._poly(H["EWd"], Nd, h))
            R = self._poly(H["E"], u, h) - rhs
            # E^-1 R by partial fractions (rhem3 C1, C2, G1, G2) with the FFT solves
            from integrators.scheme import rhem3 as R3
            w1, _ = self.L.solve(R3.G1, R, h)
            w2, _ = self.L.solve(R3.G2, R, h)
            G = R3.C1 * w1 + 2.0 * jnp.real(R3.C2 * w2)
            out[tag] = dict(rel_R=p.norm(R) / p.norm(self._poly(H["E"], u, h)), G_over_1pu=p.norm(G) / (1.0 + p.norm(u)))
        self.rows.append(dict(t=float(S["t"]), h=float(h), kind=rec.get("kind"), status=rec.get("status"),
                              stop=rec.get("stop"), npass=rec.get("npass"), **{k + "_" + kk: v for k, d in out.items()
                                                                               for kk, v in d.items()}))


# ------------------------------------------------------------------------------------------------ one run
def q_stats(passes_csv):
    import csv
    qs, last = [], []
    cur = {}
    for p in csv.DictReader(open(passes_csv, newline="")):
        if p.get("kind") != "full":
            continue
        key = (p.get("step"), p.get("h"))
        if p.get("q") not in (None, ""):
            q = float(p["q"])
            if math.isfinite(q):
                qs.append(q)
                cur[key] = q
        if (p.get("decision") or "").startswith("stop") and key in cur:
            last.append(cur[key])
    qs.sort()
    last.sort()
    md = lambda xs: xs[len(xs) // 2] if xs else None                    # noqa: E731
    return dict(q_median=md(qs), q_p90=(qs[min(len(qs) - 1, int(0.9 * (len(qs) - 1) + 0.5))] if qs else None),
                q_max=(qs[-1] if qs else None), q_n=len(qs), q_last_before_accept_median=md(last), q_last_n=len(last))


def eps_T(np, U, D):
    rd = os.environ.get("S8_REFDIR")
    if not rd:
        return dict(eps_T=None, why="no S8_REFDIR")
    p2, ph = (os.path.join(rd, "D%g_%s" % (D, x), "state_tf.npy") for x in ("h2", "h"))
    if not os.path.isfile(p2):
        return dict(eps_T=None, why="no reference %s" % p2)
    R, Rh = np.load(p2)[:5], np.load(ph)[:5]
    U = np.asarray(U)[:5]
    nr = float(np.linalg.norm(R))
    return dict(eps_T=float(np.linalg.norm(U - R)) / nr, eps_T_linf=float(np.max(np.abs(U - R))) / float(np.max(np.abs(R))),
                floor_l2=(8.0 / 7.0) * float(np.linalg.norm(Rh - R)) / nr)


def price_C(a, sch):
    import s8_st3_post as P
    pp = os.path.join(os.environ.get("S8_PRICES_DIR") or os.path.dirname(os.path.abspath(a.out)), "prices_%s.json" % a.arm)
    if not os.path.isfile(pp):
        return dict(C=None, why="no %s" % pp)
    pr = json.load(open(pp))["prices"]
    counts = S3.led_counts(sch.led)
    main, start = P.split_counts(counts)
    C, miss = P.price(main, pr)
    C2 = P.price_check(main, pr)
    Cs, _ = P.price(start, pr)
    return dict(C=C, C_check_price_run=C2, C_start=Cs, unpriced=miss, price_table=pp, device=json.load(open(pp))["device"])


def cmd_run(a):
    import numpy as np
    import jax.numpy as jnp
    import pa_run as PR
    from integrators.scheme import march3
    os.makedirs(a.out, exist_ok=True)
    if os.path.isfile(os.path.join(a.out, "end.json")):
        print("done already:", a.out)
        return 0
    w0 = time.time()
    cx, info = make_case(a)
    tf = a.tf if a.tf is not None else t_final(info["mu"])
    r = rung(cx, a.courant, tf, a.N)
    meta = dict(arm=a.arm, case=info, rung=r, argv=sys.argv, utc=time.strftime("%FT%TZ", time.gmtime()))
    if r["status"].startswith("not_run"):
        wjson(os.path.join(a.out, "end.json"), dict(meta, status=r["status"]))
        return 0
    sch, prob, chk, part = build(a, cx, a.arm)
    meta["check"] = chk
    wjson(os.path.join(a.out, "meta.json"), meta)
    if not chk["ok"] or not chk["lref_scheme_check"]["ok"]:
        wjson(os.path.join(a.out, "refused.json"), chk)
        return 2
    L = prob.Lmake(cx.S.u) if ARMS[a.arm] is not None else None
    hook = S3.ShareHook(jnp, getattr(prob, "w", None), None)
    sch.pass_hook = hook
    dt = r["dt"]
    tfr = tf if not a.maxsteps else min(tf, (3 + a.maxsteps) * dt)
    g = float(cx.gas[0])
    stf = open(os.path.join(a.out, "steps.jsonl"), "w", buffering=1)
    ser = open(os.path.join(a.out, "series.jsonl"), "w", buffering=1)
    box = dict(n=0, prev=None)
    a4 = A4(sch, prob, L) if (a.a4 and L is not None) else None
    ser.write(json.dumps(dict(t=0.0, n=0, **dev_norms(jnp, cx.S.u, g))) + "\n")

    def on_start(S, srecs):
        for r_ in srecs:
            stf.write(json.dumps({kk: r_.get(kk) for kk in S3.STEP_KEYS}, default=str) + "\n")
        box["prev"] = dict(S)

    def on_step(S, rec, u_prev):
        stf.write(json.dumps({kk: rec.get(kk) for kk in S3.STEP_KEYS}, default=str) + "\n")
        box["n"] += 1
        if a4 is not None and box["prev"] is not None and rec.get("kind") == "three_step" and not rec.get("substep_fallback"):
            a4.check(box["prev"], S, dt, rec)                # an accepted FULL step of size dt (march3 record kind)
        box["prev"] = dict(S)
        if box["n"] % a.series == 0:
            rr = dict(t=float(S["t"]), n=box["n"], wall=time.time() - w0, **dev_norms(jnp, S["u"], g))
            ser.write(json.dumps(rr) + "\n")
            if not rr["admissible"]:
                raise RuntimeError("inadmissible state at t %.5f" % rr["t"])
    status, res, err = "running", None, None
    try:
        res = march3.march(sch, cx.S.u, 0.0, dt, tfr, start="ramp1d", on_start=on_start, on_step=on_step)
        status = res["status"]
    except RuntimeError as ex:
        status, err = "inadmissible", "%s: %s" % (type(ex).__name__, ex)
    except Exception as ex:                                       # noqa: BLE001
        import traceback
        status, err = "crash", "%s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc())
    stf.close()
    ok = res is not None and status in ("ok", "ok_halved")
    if ok:
        ser = open(os.path.join(a.out, "series.jsonl"), "a")
        ser.write(json.dumps(dict(t=float(res["t"]), n=box["n"], final=True, **dev_norms(jnp, res["u"], g))) + "\n")
        ser.close()
    rec_ok, rec_err = S3._hl_records(sch, a.out, status, cx, os.path.basename(a.out), part,
                                     counted=(r["N"] - 3 if ok and not a.maxsteps else None))
    hd = os.path.join(a.out, "hl_records")
    hs = S3.herm_summary(hd) if rec_ok else dict(error=rec_err)
    qs = q_stats(os.path.join(hd, "passes.csv")) if rec_ok else {}
    with open(os.path.join(a.out, "rejected_full_shares.jsonl"), "w") as fh:
        for x in hook.rows:
            fh.write(json.dumps(x, default=str) + "\n")
    sh = [x for x in hook.rows if x.get("share_rho") is not None]
    mean = lambda k: (sum(x[k] for x in sh) / len(sh)) if sh else None    # noqa: E731
    end = dict(meta, status=status, err=err, ok=ok, t_reached=(res or {}).get("t"), wall_s=time.time() - w0,
               halvings=(res or {}).get("halvings"), herm=hs, q=qs, s8_piece=dict(sch.s8_piece),
               counters=dict(sch.cnt.d), ledger=S3.led_counts(sch.led), n_rejected_full=len(hook.rows),
               share_rho_mean=mean("share_rho"), share_mom_mean=mean("share_mom"), share_E_mean=mean("share_E"),
               lref=(dict(rec=L.rec, setup=L.setup_cost(), setup_log=L.setup_log, n_apply=L.n_apply, n_solve=L.n_solve)
                     if L is not None else None), peak_bytes=PR.peak_bytes(), smoke_maxsteps=a.maxsteps or None)
    if ok and a.mach is None and a.tf is None and not a.maxsteps:
        end.update(eps_T(np, res["u"], a.D))
    if ok:
        end["work"] = price_C(a, sch)
    if a4 is not None:
        end["a4"] = a4.rows
    wjson(os.path.join(a.out, "end.json"), end)
    print("run %s D %g C %g N %d: %s eps_T %s q %s halved %s wall %.0f s" % (
        a.arm, a.D, a.courant, r["N"], status, end.get("eps_T"), qs.get("q_max"), hs.get("steps_fell_back"),
        end["wall_s"]), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ case data (4.1)
def cmd_case(a):
    import numpy as np
    import jax.numpy as jnp
    import s8_lref as LR
    import ts_spec as TS
    cx, info = make_case(a)
    g = float(cx.gas[0])
    u0 = cx.S.u
    st = LR.mach_stats(np, u0, g)
    part = install_arm(a.arm)
    import s8_linear as SL
    prob = SL.make_prob(cx, part)
    L = prob.Lmake(u0)
    dot = S3.S2._dot(jnp)
    out = dict(arm=a.arm, case=info, mach_max=st["mach_max"], mach_mean=st["mach_mean"], stats=st)
    if ARMS[a.arm] is not None:
        ev = np.linalg.eigvals(np.asarray(L.S).reshape(-1, L.nf, L.nf)).ravel()
        out["rho_L_symbol"] = float(np.abs(ev).max())
        out["max_abs_im_L_symbol"] = float(np.abs(ev.imag).max())
    for j, (k, A) in enumerate((("L", L.apply), ("JmL", lambda v: prob.jvp(u0, v) - L.apply(v)))):
        t1 = time.time()
        p = TS.power_ritz2(A, S3._rvec_zu(np, jnp, u0.shape, 8101 + j), dot, a.maxit, S3.RHO_TOL)
        out["rho_" + k] = dict(rho=float(p["rho"]), converged=bool(p["converged"]), relres=float(p["relres"]),
                               iters=int(p["iters"]), wall_s=time.time() - t1)
    tf = a.tf if a.tf is not None else t_final(info["mu"])
    out["rungs"] = []
    for C in LADDER:
        r = rung(cx, C, tf)
        r.update(dt_rho_L=r["dt"] * out["rho_L"]["rho"], dt_rho_JmL=r["dt"] * out["rho_JmL"]["rho"])
        out["rungs"].append(r)
    wjson(os.path.join(a.out, "case.json"), out)
    print(json.dumps({k: out[k] for k in ("mach_max", "mach_mean")}), out["rho_L"], out["rho_JmL"], flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ device prices
def cmd_price(a):
    """every ledger key's price alone on this device (prices3d.price_keys + measure, the Stage 3 keys); the solve keys of
    the FFT arms timed directly (solve_r / solve_c = one direct FFT solve with the (shift, dt) set-up cached; gmres_it_* =
    0 (never counted: the direct solve reports 0 iterations); solve_setup_* = one dense inverse of a new (shift, dt));
    R1: prices3d.build_price_table on the locked L_lambda0 + L_mu (Stage 3 child_price's call)"""
    import jax
    import jax.numpy as jnp
    from integrators.tools import prices3d as PZ
    from integrators.tools import ledger3d as LG
    from integrators.scheme import rhem3 as R3
    cx, info = make_case(a)
    part = install_arm(a.arm)
    import s8_linear as SL
    prob = SL.make_prob(cx, part)
    u0 = cx.S.u
    r = rung(cx, 0.6, t_final(info["mu"]))
    dt = r["dt"]
    n = int(u0.size)
    f0 = prob.f(u0, 0.0)
    extra = None
    _ = (n, LG)
    t0 = time.time()
    if ARMS[a.arm] is None:
        path, prices = PZ.build_price_table(S3._PriceProb(prob), u0, dt, "lref_%s_D%g" % (a.arm, a.D), cx.N,
                                            os.path.join(a.out, "tables"), extra=extra, poles=(R3.G1, R3.G2))
        detail = dict(table=path)
    else:
        keys, _ = PZ.price_keys(prob, u0, dt, extra=extra)
        res = PZ.measure(keys)
        prices = {k: v[0] for k, v in res.items()}
        L = prob.Lmake(u0)
        for g, kind in ((R3.G1, "r"), (R3.G2, "c")):
            L._setup(g, dt)
            w, _ = L.solve(g, f0, dt)
            jax.block_until_ready(w)
            ts = []
            for _ in range(3):
                t1 = time.perf_counter()
                for _ in range(PZ.N_UNIT):
                    w, _ = L.solve(g, f0, dt)
                jax.block_until_ready(w)
                ts.append((time.perf_counter() - t1) / PZ.N_UNIT)
            prices["solve_" + kind] = sorted(ts)[1]
            prices["gmres_it_" + kind] = 0.0
            su = []
            for i in range(4):
                L.dS.pop((complex(g), float(dt * (1 + i))), None)
                t1 = time.perf_counter()
                jax.block_until_ready(L._setup(g, dt * (1 + i)))
                su.append(time.perf_counter() - t1)
            prices["solve_setup_" + kind] = sorted(su[1:])[1]
        prob.solves = []
        detail = dict(symbol_form=L.form, note="FFT apply = L_apply; FFT shifted solve per shift = solve_r / solve_c")
    import s8_price_pair as PP
    fpair = None
    if PP.on():                                          # PRICE_SPREAD_DIAGNOSIS.md 5.2-5.4 (switch S8_PRICE_FPAIR)
        keys, _ = PZ.price_keys(prob, u0, dt)
        if ARMS[a.arm] is not None:
            Lp = prob.Lmake(u0)
            keys["solve_r"] = lambda: Lp.solve(R3.G1, f0, dt)[0]
            keys["solve_c"] = lambda: Lp.solve(R3.G2, f0, dt)[0]
        ratios, fst = PP.measure(keys)
        prob.solves = []
        fpair = dict(ratios=ratios, f_stats=fst)
        prices_abs = dict(prices)
        prices = PP.apply(prices, ratios)
    dev = dict(device=str(jax.devices()[0]), gpu_model=PZ.gpu_model(), platform=jax.devices()[0].platform,
               laptop=not bool(os.environ.get("SLURM_JOB_ID")))
    out = dict(arm=a.arm, D=a.D, dt=dt, prices=prices, device=dev, wall_s=time.time() - t0, detail=detail, fpair=fpair,
               prices_median_abs=(prices_abs if fpair else None),
               flag=("LAPTOP CPU prices (not L40S)" if dev["laptop"] else "alone on the card"))
    wjson(os.path.join(a.out, "prices_%s.json" % a.arm), out)
    print("price %s: f %.4g s, L_apply %.4g, solve_r %.4g, solve_c %.4g (%s)" % (
        a.arm, prices["f"], prices.get("L_apply", float("nan")), prices.get("solve_r", float("nan")),
        prices.get("solve_c", float("nan")), dev["device"]), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ Phase B task list
B1_D = (2.0, 10.0, 50.0)
B2_MACH = (0.05, 0.1, 0.2)
B3_COURANT = (0.6, 1.2)


def tasks():
    """one line per run: '<set> <name> <s8_lref_phase.py run args>' (spec 4.3); the rung rule (4.2) is applied by the run
    itself (N < 8: a 'not run' end record, no compute)"""
    out = []
    for D in B1_D:
        for arm in ("R2", "R3a", "R3b"):
            for C in LADDER:
                out.append("B1 %s_D%g_C%g --arm %s --D %g --courant %g" % (arm, D, C, arm, D, C))
    for M in B2_MACH:
        for arm in ("R3a", "R3b"):
            for C in LADDER:
                out.append("B2 %s_D2_M%g_C%g --arm %s --D 2 --mach %g --courant %g" % (arm, M, C, arm, M, C))
    for arm in ("R3a", "R3b"):
        for C in B3_COURANT:
            out.append("B3 %s_D0.01_C%g --arm %s --D 0.01 --courant %g --series 50" % (arm, C, arm, C))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    if (argv if argv is not None else sys.argv[1:])[:1] == ["tasks"]:
        print("\n".join(tasks()))
        return 0
    ap.add_argument("cmd", choices=("run", "case", "price"))
    ap.add_argument("--arm", required=True, choices=tuple(ARMS))
    ap.add_argument("--D", type=float, required=True)
    ap.add_argument("--courant", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mach", type=float, default=None)
    ap.add_argument("--tf", type=float, default=None)
    ap.add_argument("--series", type=int, default=50)
    ap.add_argument("--maxsteps", type=int, default=0)
    ap.add_argument("--maxit", type=int, default=400)
    ap.add_argument("--a4", action="store_true")
    ap.add_argument("--N", type=int, default=0)
    a = ap.parse_args(argv)
    return dict(run=cmd_run, case=cmd_case, price=cmd_price)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
