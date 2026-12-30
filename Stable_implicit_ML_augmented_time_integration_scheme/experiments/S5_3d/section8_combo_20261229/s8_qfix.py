"""s8_qfix.py -- SPEC_5 section 2 (29 Dec 2026): the asymptotic contraction rate q of the plain fixed-point iteration of a
HERM(r,p) step with the linear part held FIXED, at a converged step near t = t_f/2.  ADDITIVE (a new module; the two lanes'
runners are imported, never edited) and OFF by default: every command refuses unless S8_QFIX=on.

    python -B s8_qfix.py point --case K1..K4 --lin Lref|LD|Llock|Lfrozen --member HERM31|HERM33|HERM44|HERM71|HERM62
                               --courant C --out DIR [--root ROOT] [--npass 60] [--nlast 30] [--rel 1e-6] [--seed 7]
    python -B s8_qfix.py point --case KH --lin Lcond --member HERM31 --courant C --out DIR [--kh-n 256] [--kh-chi X]
                               [--kh-tf 8] [--kh-snap STATE_AT_TF2.npy]
    python -B s8_qfix.py lists --work ROOT/work/work_herm.csv --out FILE      (task lines, 3 Courant numbers per cell)
    python -B s8_qfix.py collect --root DIR --csv FILE
    python -B s8_qfix.py orcd-list --out tasks/tasks_67_qfix.txt              (group 67 of the combo job, 30 Dec)

HOW (one point)
  1. The member's normal run at that Courant (the lane's own run_member: Lref / LD by s8_cheap.HermRP, Llock / Lfrozen by
     s8_locked.LockMember) is marched to the first step whose end t_(n+1) reaches t_f/2 (within dt/2).  That step's
     history (the run's own levels) is kept; the run stops there (recorded 'skipped_wall: qfix measurement done').
     HERM(3,1) runs through the generic member path (s8_cheap arm H31G, s8_locked LockMember 'HERM31'): the same step
     equation as the locked rhem3 code; the history of the run differs from the RL run's only at truncation level.
     The member runs with rule set R1 (theta 1); the rule set acts only on the predictor and the stops, not on the map.
  2. The step map Phi(u) = E^-1 [ P u_n + dt sum EW_j N_(n+j) + dt sum EWd_j dt N'_(n+j) ], the history part fixed, is
     the lane's own pass (HermRP._pass; LockMember's combine/apply) with L FIXED:
       Lref, LD   L is constant (FFT symbol), nothing to fix;
       Lfrozen    L formed at u_n (the step's predictor L), kept;
       Llock      L formed ONCE at the base state u* (below), kept (the lock's L at convergence).
     The locked solves run at the fixed tolerance S8_QFIX_SOLVE_TOL (default 1e-12) during the measurement.
  3. Base state u*: the plain iteration from the step's own predictor, at most 60 passes (Llock: L re-formed at each
     iterate, as the lock does, while converging), until the update stops falling below 1e-12 (1 + |u|) or stalls.  If
     it does not converge, u* = the step's fallback state (the locked halving pieces) and base = 'fallback'.
  4. q_spec (SPEC_5 2, literal): v_0 = u* + delta_0, |delta_0| = 1e-6 |u*| (a seeded random direction), v_(k+1) = Phi(v_k)
     for k = 0 .. 59; d_k = |v_(k+1) - v_k|; q_spec = geometric mean of the last 30 ratios d_k / d_(k-1).  Ratios taken
     after d has fallen to the round-off floor (1e3 eps_mach (1 + |u*|)) are flagged (n_floor_last30): they are noise.
     The map's own noise plateau is detected from the sequence (plateau(); n_plateau_last30, noise_plateau,
     q_spec_clean = q_spec over the unflagged ratios, None if all are flagged; roundoff_flag = either flag).
  5. q_pow (the same map, renormalised power iteration -- robust above q = 1 and below the floor): delta_(k+1) =
     (Phi(u* + delta_k) - Phi(u*)) |delta_0| / |...|, g_k = |Phi(u* + delta_k) - Phi(u*)| / |delta_k|; q_pow = geometric
     mean of the last 30 g_k (60 map applications plus one).
  6. Beside them: the step's own observed pass ratios (the converging solve of 3), the run's median observed q up to the
     step, and the scalar-model prediction of Part I 6.1 for the worst undamped mode a linear part without acoustics
     leaves out: q_pred = sqrt(a^2 w^2 + b^2 w^4), a = EW_1(0), b = EWd_1(0) of the member, w = Courant_actual k* sqrt(d),
     k* = 1.58598 (the 6th-order central part of the linear upwind-5 flux; s8 combo report of 29 Dec).  Not applicable
     (None) on Lref, where the acoustic terms are in L.
The norm is the scheme's own norm (prob.norm, the stop rule's).  Records: DIR/qfix.json (terminal; never overwritten),
the run's own end record beside it (run/end.json)."""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
K8 = os.path.join(S5, "section8_20261228")
for _d in (os.path.join(S5, "code"), os.path.join(S5, "lecoanet_kh2d"), K8, HERE):   # pa_ctx_s8's path rule + ours
    if _d not in sys.path:
        sys.path.insert(0, _d)

ENABLE = os.environ.get("S8_QFIX", "off") == "on"
KSTAR = 1.5859783962413356
DIM = 2
NPASS, NLAST, REL, SEED = 60, 30, 1e-6, 7
SOLVE_TOL = float(os.environ.get("S8_QFIX_SOLVE_TOL", "1e-12") or 1e-12)
CHEAP_ARM = {"HERM31": "H31G", "HERM33": "H3", "HERM44": "H1", "HERM71": "H4", "HERM62": "H6"}
CHEAP_VARIANT = {"Lref": "a", "LD": "r2"}
LOCKED_LIN = ("Llock", "Lfrozen")              # + 'Lcond' with --case KH (conduction only in L, the KH scheme)
MEMBERS = ("HERM31", "HERM33", "HERM44", "HERM71", "HERM62")


def say(m):
    print("[s8_qfix %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def need_on():
    if not ENABLE:
        raise SystemExit("s8_qfix: S8_QFIX is off (default): refused")


def gmean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x) and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def plateau(dl, rl, q_pow, ns, nlast=NLAST):
    """the map's own noise plateau in the literal sequence (INCIDENT 29 Dec: the a-priori floor 1e3 eps (1 + |u*|) sat
    10 - 60x below the real noise of one map application, so q_spec read 1.000 unflagged on every converging K2 point).
    Plateau = the last 10 updates within a factor 2 of each other, their mean ratio within 5 % of 1, more than 0.05 above
    q_pow (a real slow rate near 1 is not a plateau) AND at most 1e-10 (1 + |u*|) (round-off size; a stall at a larger
    level, e.g. from a fallback base state, is not noise).  Returns (plateau level or None, number of the last nlast ratios
    whose update is <= 2 x the plateau, q_spec over the other ratios or None)."""
    tail = dl[-10:]
    if q_pow is None or len(tail) < 10 or min(tail) <= 0 or max(tail) / min(tail) >= 2.0:
        return None, 0, gmean(rl[-nlast:])
    g10 = math.exp(sum(math.log(tail[i + 1] / tail[i]) for i in range(9)) / 9)
    if not (abs(g10 - 1.0) < 0.05 and g10 - q_pow > 0.05):
        return None, 0, gmean(rl[-nlast:])
    lev = sorted(tail)[5]
    if lev > 1e-10 * (1.0 + ns):
        return None, 0, gmean(rl[-nlast:])
    last = rl[-nlast:]
    off = len(dl) - len(last)                                   # the update index of each of the last ratios
    keep = [x for j, x in enumerate(last) if dl[off + j] > 2.0 * lev]
    return lev, len(last) - len(keep), gmean(keep)


def scalar_pred(member, w):
    import s8_cheap_coef as CF
    m = CF.MEMBERS[member]()
    a, b = float(m["EW"][1][0]), float(m["EWd"][1][0])
    return dict(a=a, b=b, w=w, q=math.sqrt(a * a * w * w + b * b * w ** 4))


class MeasureDone(Exception):
    pass


# ------------------------------------------------------------------------------------------------ the measurement
def measure(Phi, u0, norm, fallback_u, setL_base=None, step_iter=None, npass=NPASS, nlast=NLAST, rel=REL, seed=SEED):
    """Phi: the fixed-L map; u0: the step's predictor; step_iter: the map used to converge the step (default Phi);
    setL_base(u): fixes L at the base state (Llock) before the q measurements"""
    import numpy as np
    out = dict(npass=npass, nlast=nlast, rel=rel, seed=seed)
    it = step_iter or Phi
    u, nu = u0, 1.0 + norm(u0)
    ds, base = [], None
    for k in range(60):
        un = it(u)
        d = norm(un - u)
        ds.append(d)
        if not math.isfinite(d):
            break
        u = un
        if d <= 1e-12 * nu or (k >= 4 and d >= ds[-2] and d <= 1e-9 * nu):
            base = "fixed_point"
            break
    rat = [ds[i] / ds[i - 1] for i in range(1, len(ds)) if ds[i - 1] > 0 and math.isfinite(ds[i])]
    out.update(step_passes=len(ds), step_d=ds, step_ratios=rat,
               step_q_median=(sorted(rat)[len(rat) // 2] if rat else None))
    if base is None:
        u = fallback_u()
        base = "fallback"
    out["base"] = base
    if setL_base is not None:
        setL_base(u)
    ustar = u
    ns = norm(ustar)
    floor = 1e3 * 2.220446049250313e-16 * (1.0 + ns)
    rng = np.random.default_rng(seed)
    shp = tuple(np.shape(np.asarray(ustar)))
    if DIM == 2 and len(shp) == 4 and shp[0] == 5:
        # the d = 2 slab: the perturbation stays in the state's own subspace (z-uniform, no z momentum), as the slab's
        # state, tangents and solves do (pa_ctx_s8); a 3-D random field would excite the slab's spurious z modes
        r = np.broadcast_to(rng.standard_normal(shp[:3] + (1,)), shp).copy()
        r[3] = 0.0
        out["perturbation"] = "z-uniform, z-momentum 0 (d = 2 slab subspace)"
    else:
        r = rng.standard_normal(shp)
        out["perturbation"] = "full state"
    out["state_shape"] = list(shp)
    r = r * (1.0 / float(norm(r)))
    d0 = rel * ns * r
    nd0 = float(norm(d0))
    # literal (SPEC_5 2)
    v, dl, nonfin = ustar + d0, [], False
    for k in range(npass):
        w = Phi(v)
        dk = float(norm(w - v))
        dl.append(dk)
        if not math.isfinite(dk):
            nonfin = True
            break
        v = w
    rl = [dl[i] / dl[i - 1] for i in range(1, len(dl)) if dl[i - 1] > 0 and math.isfinite(dl[i])]
    last = rl[-nlast:]
    out.update(q_spec=gmean(last), spec_d=dl, spec_ratios=rl, spec_nonfinite=nonfin, floor=floor,
               n_floor_last30=sum(1 for x in dl[-(nlast + 1):] if x < floor))
    # renormalised power iteration
    P0 = Phi(ustar)
    dlt, g = d0, []
    for k in range(npass):
        w = Phi(ustar + dlt) - P0
        nw = float(norm(w))
        if not (math.isfinite(nw) and nw > 0):
            g.append(None)
            break
        g.append(nw / float(norm(dlt)))
        dlt = w * (nd0 / nw)
    gl = [x for x in g[-nlast:] if x is not None]
    out.update(q_pow=gmean(gl), pow_g=g, pow_last10_spread=((max(g[-10:]) / min(g[-10:])) if
                                                             (len(g) >= 10 and all(g[-10:])) else None),
               norm_ustar=ns, fixed_point_residual=float(norm(P0 - ustar)) / (1.0 + ns))
    lev, npl, qcl = plateau(out["spec_d"], out["spec_ratios"], out["q_pow"], ns, nlast)
    out.update(noise_plateau=lev, n_plateau_last30=npl, q_spec_clean=qcl,
               roundoff_flag=bool(out["n_floor_last30"] or npl))
    return out


# ------------------------------------------------------------------------------------------------ the two lanes
def point_cheap(a, t_meas, box):
    import s8_cheap as SC
    cx, info = SC.make_case(a.case, a.root)
    r = SC.rung(cx, a.courant, info["t_f"])
    t_meas[0] = 0.5 * info["t_f"]
    variant = CHEAP_VARIANT[a.lin]
    classes = [SC.HermRP]
    if SC.BLOCKS != "off":
        classes.append(SC.BK.hermfast_class())
    origs = {c: c.step for c in classes}

    class Done(SC.WallLimit):
        pass

    def make(orig):
        def step(self, hist, dt, t):
            if t + dt < t_meas[0] - 0.5 * dt:
                return orig(self, hist, dt, t)
            M = self.setup(dt)
            lev = lambda j: hist[-1 + j]                                  # noqa: E731
            ctx = self._rhist(M, lev)
            u0 = self._predict(M, lev, ctx)

            def Phi(u):
                fu = self.f(u)
                return self._pass(M, u, fu, self.jf_fd(u, fu), ctx)
            qs = list(self.qs)
            res = measure(Phi, u0, lambda v: float(self.p.norm(v)), lambda: self.fallback(hist, dt, t)["u"],
                          npass=a.npass, nlast=a.nlast, rel=a.rel, seed=a.seed)
            res.update(t_step=t, t_step_end=t + dt, dt=dt, run_q_median=(sorted(qs)[len(qs) // 2] if qs else None),
                       run_q_n=len(qs), run_counters=dict(self.cnt), arm=a.arm_used, variant=variant)
            box["res"] = res
            raise Done("qfix measurement done at t %.6g" % (t + dt))
        return step
    for c in classes:
        c.step = make(origs[c])
    try:
        ns = SC._ns(arm=CHEAP_ARM[a.member], case=a.case, courant=a.courant, out=os.path.join(a.out, "run"),
                    variant=variant, maxsteps=0, N=0, root=a.root, a4=False)
        a.arm_used = CHEAP_ARM[a.member]
        os.makedirs(ns.out, exist_ok=True)
        end = SC.run_member(ns, cx, info, r, a.root, variant)
    finally:
        for c in classes:
            c.step = origs[c]
    return end, r, info


def locked_wrapper(a, t_meas, box):
    """the LockMember.step wrapper: below t_f/2 the lane's own step; at the step reaching t_f/2 the measurement"""
    import s8_locked as SL
    orig = SL.LockMember.step

    def step(self, hist, h, t):
        if t + h < t_meas[0] - 0.5 * h:
            return orig(self, hist, h, t)
        sch = self.sch
        u0, Ln, lev = self.predict(hist, h, t)
        n = int(u0.size)
        tab = self.T["pass"]
        c0h, bh = self.combine(tab, self.vecs(lev), h, keep=lambda key: key[1] <= 0)
        tn1 = t + h
        frozen = self.frozen
        solves = getattr(sch.prob_raw, "solves", None)
        n_s0 = len(solves) if isinstance(solves, list) else None

        def Phi(u):
            fu = sch.f(u, tn1)
            Ju = sch.jvp(u, fu, tn1) + sch.ft(u, tn1)
            c0n, bn = self.combine(tab, {("u", 1): u, ("f", 1): fu, ("J", 1): Ju}, h, keep=lambda key: key[1] == 1)
            return self.apply(tab, self._add(c0h, c0n), [self._add(x, y) for x, y in zip(bh, bn)], h, n)

        def Phi_step(u):                                  # converging the step as the lane does (lock: L at the iterate)
            if frozen:
                sch.L, sch.Lpoint = Ln, lev[0]["u"]
            else:
                self.setL(u)
            return Phi(u)

        def setL_base(u):
            if frozen:
                sch.L, sch.Lpoint = Ln, lev[0]["u"]
            else:
                self.setL(u)

        qs = list(self.qs)
        keep = sch._itol
        sch._itol = SOLVE_TOL
        try:
            res = measure(Phi, u0, lambda v: float(self.p.norm(v)), lambda: self.fallback(hist, h, t)["u"],
                          setL_base=setL_base, step_iter=Phi_step, npass=a.npass, nlast=a.nlast, rel=a.rel, seed=a.seed)
        finally:
            sch._itol = keep
        worst = None
        if n_s0 is not None:
            rr = [x.get("rel_true") for x in sch.prob_raw.solves[n_s0:] if isinstance(x, dict)]
            rr = [float(x) for x in rr if x is not None and math.isfinite(float(x))]
            worst = max(rr) if rr else None
        res.update(t_step=t, t_step_end=tn1, dt=h, run_q_median=(sorted(qs)[len(qs) // 2] if qs else None),
                   run_q_n=len(qs), run_counters=dict(self.cnt), solve_tol=SOLVE_TOL, worst_solve_rel_true=worst,
                   L_fixed=("L(u_n)" if frozen else "L(u*)"))
        box["res"] = res
        raise SL.WallLimit("qfix measurement done at t %.6g" % tn1)
    return orig, step


def point_locked(a, t_meas, box):
    import s8_locked as SL
    cx, info = SL.make_case(a.case, a.root)
    rg = [x for x in SL.stage3_rungs(a.case) if abs(x["courant"] - a.courant) < 1e-12]
    if not rg:
        raise SystemExit("s8_qfix: L_lock / L_frozen points use the Stage 3 rungs; %g is not one" % a.courant)
    r = rg[0]
    t_meas[0] = 0.5 * float(r["t_f"])
    orig, step = locked_wrapper(a, t_meas, box)
    SL.LockMember.step = step
    try:
        ns = SL.NS(name="qfix", case=a.case, scheme=a.member, lin=a.lin, rules="R1", budget=SL.B_LOCK, maxsteps=0,
                   a4=False, a4_only=False, out=os.path.join(a.out, "run"), root=a.root, courant=a.courant)
        os.makedirs(ns.out, exist_ok=True)
        SL.stage_inputs(ns.out)
        res = SL.run_member(ns, cx, info, r, a.root)
        end = res[0] if isinstance(res, tuple) else res
    finally:
        SL.LockMember.step = orig
    return end, r, info


def point_kh(a, t_meas, box):
    """KH d = 2 (Lecoanet 2016 slab, lk_ctx; the Part II case): conduction only in L (jaxfluids_heat L3D, the locked
    production KH scheme lk_valid.herm_scheme), HERM(3,1) through s8_locked.LockMember on that scheme.  The state at
    t_f/2: --kh-snap (an npy of the reference state there) or, when absent, SSP-RK3 at the context's h_RK3 from u(0)
    (recorded).  The member's levels from that state: locked HERM(3,1) at dt/8 (march3 ramp1d, every 8th kept, as
    s8_locked.start_levels); the measured step is the next one (t_f/2 + (nlev - 1) dt -> + dt)."""
    import numpy as np
    import jax.numpy as jnp
    import lk_ctx as LC
    import lk_valid as LV
    import s8_locked as SL
    from integrators.scheme import march3
    tf = float(a.kh_tf)
    t_meas[0] = 0.5 * tf
    cx0 = LC.make_ctx(int(a.kh_n), float(a.kh_chi))
    w0 = time.time()
    if a.kh_snap:
        u = jnp.asarray(np.load(a.kh_snap))
        how = "snapshot %s" % a.kh_snap
    else:
        f = jax_f(cx0)
        h = float(cx0.S.h_rk3)
        n = int(math.ceil(t_meas[0] / h - 1e-9))
        h = t_meas[0] / n
        u = cx0.S.u
        for _ in range(n):
            u1 = u + h * f(u)
            u2 = 0.75 * u + 0.25 * (u1 + h * f(u1))
            u = u / 3.0 + (2.0 / 3.0) * (u2 + h * f(u2))
        how = "SSP-RK3 from u(0), %d steps of %.6g" % (n, h)
    cx = LC.make_ctx(int(a.kh_n), float(a.kh_chi), u=u, t=t_meas[0], h=float(cx0.S.h_rk3))
    smax = float(LC.smax_fn(cx)(cx.S.u))
    dxm = min(float(v) for v in cx.ops.sc.dx[:2])
    dt = a.courant * dxm / smax
    sch, prob = LV.herm_scheme(cx)
    mem = SL.LockMember(sch, a.member, "R1", False)
    nlev = mem.nlev
    states = {0: cx.S.u}

    def keep(S, *_):
        j = (S["t"] - t_meas[0]) / dt
        if abs(j - round(j)) <= 1e-9 * max(1.0, abs(j)) and round(j) >= 1:
            states[int(round(j))] = S["u"]
    if nlev > 1:
        res = march3.march(sch, cx.S.u, t_meas[0], dt / 8.0, (nlev - 1) * dt, start="ramp1d", on_start=keep,
                           on_step=keep)
        if any(j not in states for j in range(nlev)):
            raise SystemExit("s8_qfix KH: start march %s (levels %s)" % (res.get("status"), sorted(states)))
    hist = [mem.level(states[j], t_meas[0] + j * dt) for j in range(nlev)]
    t = t_meas[0] + (nlev - 1) * dt
    box["kh"] = dict(N=int(a.kh_n), chi=float(a.kh_chi), t_f=tf, state_at_tf2=how, prep_wall_s=time.time() - w0,
                     smax=smax, dx_min=dxm, L=type(sch.L).__name__ if getattr(sch, "L", None) is not None else None)
    try:
        SL.LockMember.step(mem, hist, dt, t)            # the wrapped step (installed by cmd_point) measures and raises
    except SL.WallLimit:
        pass
    r = dict(courant=a.courant, courant_actual=a.courant, N=int(round(tf / dt)), dt=dt, t_f=tf)
    return dict(status="ok", reason="KH point: no full run"), r, dict(t_f=tf)


def jax_f(cx):
    from integrators.rhs import jaxfluids_heat as JH
    prob = JH.make_problem(cx, cx.norm_weights)
    return lambda u: prob.f(u, 0.0)


def cmd_point(a):
    need_on()
    import lk_ctx as LC
    LC.enable_x64()
    qf = os.path.join(a.out, "qfix.json")
    if os.path.isfile(qf):
        say("done already: %s" % qf)
        return 0
    os.makedirs(a.out, exist_ok=True)
    w0 = time.time()
    t_meas, box = [None], {}
    if a.lin in CHEAP_VARIANT:
        end, r, info = point_cheap(a, t_meas, box)
    elif a.lin in LOCKED_LIN:
        end, r, info = point_locked(a, t_meas, box)
    elif a.lin == "Lcond" and a.case == "KH":
        import s8_locked as SL
        orig, step = locked_wrapper(a, t_meas, box)
        SL.LockMember.step = step
        try:
            end, r, info = point_kh(a, t_meas, box)
        finally:
            SL.LockMember.step = orig
    else:
        raise SystemExit("s8_qfix: unknown linear part %r" % a.lin)
    end = {k: v for k, v in (end or {}).items() if k != "U"}
    wjson(os.path.join(a.out, "run", "end.json"), end)
    res = box.get("res")
    cA = float(r.get("courant_actual") or a.courant)
    rec = dict(case=a.case, lin=a.lin, member=a.member, courant=a.courant, courant_actual=cA, N=r.get("N"),
               t_f=info.get("t_f"), t_meas_target=t_meas[0], wall_s=time.time() - w0, run_status=end.get("status"),
               run_reason=end.get("reason"), utc=time.strftime("%FT%TZ", time.gmtime()), argv=sys.argv,
               kstar=KSTAR, dim=DIM)
    if res is None:
        rec.update(status="failed", why="the run did not reach t_f/2 (%s: %s)" % (end.get("status"), end.get("reason")))
    else:
        rec.update(status="ok", **res)
        rec["scalar_pred"] = (scalar_pred(a.member, cA * KSTAR * math.sqrt(DIM)) if a.lin != "Lref" else None)
        if box.get("kh"):
            rec["kh"] = box["kh"]
    wjson(qf, rec)
    say("%s %s %s C %g: %s q_spec %s q_pow %s (step q median %s, run q median %s, pred %s) base %s wall %.0f s" % (
        a.case, a.lin, a.member, a.courant, rec["status"], rec.get("q_spec"), rec.get("q_pow"), rec.get("step_q_median"),
        rec.get("run_q_median"), (rec.get("scalar_pred") or {}).get("q"), rec.get("base"), rec["wall_s"]))
    return 0


# ------------------------------------------------------------------------------------------------ lists / collect
def cmd_lists(a):
    """3 Courant numbers per (case, linear part, member) from the work tables' largest no-fallback Courant (work_herm.csv
    of the combined job): the rung below, that rung, the rung above (the ladder's own rungs).  Cells with no limit yet are
    written as '# pending' lines.  One task line per point (TASKLIST_FORMAT): qfix_<case>_<lin>_<member>_C<c>"""
    need_on()
    rows = list(csv.DictReader(open(a.work, newline=""))) if (a.work and os.path.isfile(a.work)) else []
    lines = ["# s8_qfix task list (SPEC_5 2): OFF unless S8_QFIX=on; joins an ORCD job only with Sanaa's go",
             "#@ ENV S8_QFIX=on"]
    seen = set()
    for x in rows:
        if x.get("d") != "2" or x.get("scheme") not in MEMBERS or x.get("lin") not in ("Lref", "LD", "Llock", "Lfrozen"):
            continue
        key = (x["case"], x["lin"], x["scheme"])
        if key in seen:
            continue
        seen.add(key)
        ser = [s.split(":") for s in (x.get("fallback_steps_by_courant") or "").split(";") if s]
        cs = sorted(float(c) for c, _ in ser)
        top = x.get("courant_max_no_fallback")
        if not cs or top in (None, ""):
            lines.append("# pending %s %s %s: no no-fallback Courant yet" % key)
            continue
        i = cs.index(float(top))
        pts = sorted(set(cs[max(0, i - 1):i + 2]))
        for c in pts:
            nm = "qfix_%s_%s_%s_C%g" % (x["case"], x["lin"], x["scheme"], c)
            lines.append("%s OUT=qfix/%s DONE=qfix.json EST=900 %s point --case %s --lin %s --member %s --courant %g "
                         "--out {OUT} --root {PROOT}" % (nm, nm, "experiments/S5_3d/section8_combo_20261229/s8_qfix.py",
                                                         x["case"], x["lin"], x["scheme"], c))
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    say("lists: %d lines -> %s" % (len(lines), a.out))
    return 0


COLS = ("case", "lin", "member", "courant", "courant_actual", "status", "base", "q_spec", "n_floor_last30", "n_plateau_last30", "q_spec_clean", "q_pow",
        "pow_last10_spread", "step_q_median", "step_passes", "run_q_median", "pred_q", "pred_w", "fixed_point_residual",
        "worst_solve_rel_true", "t_step_end", "dt", "wall_s", "path")


def cmd_collect(a):
    rows = []
    for p in sorted(glob.glob(os.path.join(a.root, "**", "qfix.json"), recursive=True)):
        e = rjson(p, {})
        sp = e.get("scalar_pred") or {}
        rows.append({**{k: e.get(k) for k in COLS}, "pred_q": sp.get("q"), "pred_w": sp.get("w"), "path": os.path.dirname(p)})
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    say("collect: %d points -> %s" % (len(rows), a.csv))
    return 0


# ------------------------------------------------------------------------------------------------ ORCD list (group 67)
# 30 Dec (Sanaa: the laptop tests move to the cluster): the rest of the laptop q queue (scratchpad qf3/list.txt, 48
# points; the 14 K4 L_D points with a laptop qfix.json stay laptop records) + KH-2D conduction only at the PRODUCTION
# 256 grid (ORCD has the memory; no reduced grid), as ONE combo list, group 67 (tasks_67_qfix.txt), not a gate.
# L_D Courant numbers = 0.75 / 0.97 / 1.12 x each member's d = 2 boundary (MEMBER_COURANT_LIMITS 0.627 / 0.903 / 0.990 /
# 0.724 / 0.912), as on the laptop; L_ref: HERM(3,1) at 1.28 per case.  KH: HERM(3,1) on L_cond at the same 0.75 / 0.97
# / 1.12 x the KH-2D boundary 0.625 (coded acoustic symbol).  One overlap point (K4 L_D HERM(3,1) 0.61, done on the
# laptop) is rerun on the card: the laptop-vs-card consistency check of the 14 kept laptop points (L003).
ORCD_LD = {"HERM31": (0.47, 0.61, 0.70), "HERM33": (0.68, 0.88, 1.01), "HERM44": (0.74, 0.96, 1.11),
           "HERM71": (0.54, 0.70, 0.81), "HERM62": (0.68, 0.88, 1.02)}
ORCD_LREF = 1.28
ORCD_KH = (0.47, 0.61, 0.70)
KH_BOUNDARY = 0.625
LAPTOP_DONE = tuple("K4_LD_%s_C%.2f" % (m, c) for m, cs in sorted(ORCD_LD.items()) for c in cs
                    if not (m == "HERM62" and abs(c - 1.02) < 1e-12))          # the 14 laptop K4 points (qf3/root)
OVERLAP = ("K4", "LD", "HERM31", 0.61)
K_D = {"K1": 89.39, "K2": 17.88, "K3": 3.576, "K4": 17.88}           # = s8_combo_grid.K_D
FFT_COST = {"HERM31": (90.0, 0.32), "HERM33": (45.0, 0.45), "HERM44": (45.0, 0.45), "HERM71": (50.0, 0.55),
            "HERM62": (50.0, 0.5)}                                     # = s8_combo_grid.FFT_COST (alone wall a + b N)
KH_EST_S = 1800.0          # ASSUMED: the SSP-RK3 march to t_f/2 = 4 at 256^2 is not measured on the card


def orcd_points():
    """(name, case, lin, member, courant, overlap) of group 67, in run order K4 (rest), K3, K1, KH"""
    out = []
    for case in ("K4", "K3", "K1"):
        for m in MEMBERS:
            for c in ORCD_LD[m]:
                key = "%s_LD_%s_C%.2f" % (case, m, c)
                ov = (case, "LD", m, c) == OVERLAP
                if key in LAPTOP_DONE and not ov:
                    continue
                out.append((("qfix_overlap_" if ov else "qfix_") + key, case, "LD", m, c, ov))
        out.append(("qfix_%s_Lref_HERM31_C%.2f" % (case, ORCD_LREF), case, "Lref", "HERM31", ORCD_LREF, False))
    for c in ORCD_KH:
        out.append(("qfix_KH_Lcond_HERM31_C%.2f_n256" % c, "KH", "Lcond", "HERM31", c, False))
    return out


def orcd_est(case, lin, member, c):
    """alone wall upper bound (s), the combo cost model (s8_combo_grid.FFT_COST: a + b N): the run to t_f/2 (N/2 steps)
    + the 121 map applications of the measurement counted as one step each (upper bound: a map = one pass <= one step).
    Check: K4 HERM(3,1) 0.47 -> 135 s; laptop CPU measured 149 s (the cost model's '64^2 laptop CPU ~ L40S')"""
    if case == "KH":
        return KH_EST_S
    a, b = FFT_COST[member]
    N = int(math.ceil(K_D[case] / c - 1e-9))
    return a + b * (int(math.ceil(N / 2.0)) + 2 * NPASS + 1)


def orcd_list():
    entry = "experiments/S5_3d/section8_combo_20261229/s8_qfix.py"
    pts = orcd_points()
    tot = sum(orcd_est(p[1], p[2], p[3], p[4]) for p in pts)
    lines = ["# q measurement (SPEC_5 2, s8_qfix.py with the plateau rule of 7dc0300a), group 67: the rest of the laptop q queue "
             "(K4 rest, K3, K1) + KH-2D conduction only at the production 256 grid (compare with the KH-2D boundary %g); "
             "independent of every other group (no gate, no dependant)" % KH_BOUNDARY,
             "# %d points (%d overlap with the laptop), sum of EST %.2f h (alone upper bound: combo cost model FFT_COST a + b "
             "(N/2 + 121); KH %d s each ASSUMED)" % (len(pts), sum(1 for p in pts if p[5]), tot / 3600.0, KH_EST_S),
             "#@ ROOT qfix",
             "#@ ENV S8_QFIX=on S8_LOCKED=on S8_CHEAP=on S8_CHEAP_PRICES={ROOT}/../grid/prices/prices"]
    for nm, case, lin, m, c, ov in pts:
        est = orcd_est(case, lin, m, c)
        if case == "KH":
            lines.append("%s OUT=%s DONE=qfix.json EST=%.0f LANE=3d %s point --case KH --lin Lcond --member %s --courant %.2f "
                         "--kh-n 256 --out {OUT} --root {ROOT}" % (nm, nm, est, entry, m, c))
        else:
            lines.append("%s OUT=%s DONE=qfix.json%s EST=%.0f %s point --case %s --lin %s --member %s --courant %.2f "
                         "--out {OUT} --root {ROOT}/../grid" % (nm, nm, " AFTER=gridprep:case_K4" if case == "K4" else "",
                                                               max(120.0, est), entry, case, lin, m, c))
    return lines


def cmd_orcd_list(a):
    lines = orcd_list()
    with open(a.out, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    say("orcd-list: %d task lines -> %s" % (sum(1 for x in lines if not x.startswith("#")), a.out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("point", "lists", "collect", "orcd-list"))
    ap.add_argument("--case")
    ap.add_argument("--lin")
    ap.add_argument("--member", choices=MEMBERS)
    ap.add_argument("--courant", type=float)
    ap.add_argument("--out")
    ap.add_argument("--root")
    ap.add_argument("--work")
    ap.add_argument("--csv")
    ap.add_argument("--npass", type=int, default=NPASS)
    ap.add_argument("--nlast", type=int, default=NLAST)
    ap.add_argument("--rel", type=float, default=REL)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--kh-n", type=int, default=256)
    ap.add_argument("--kh-chi", type=float, default=2.0e-5)
    ap.add_argument("--kh-tf", type=float, default=8.0)
    ap.add_argument("--kh-snap")
    a = ap.parse_args(argv)
    return {"point": cmd_point, "lists": cmd_lists, "collect": cmd_collect, "orcd-list": cmd_orcd_list}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
