"""rc_legs.py -- the radiative sweep's OWN legs, installed in memory by rc_chain into the production chain's processes:
  spin-up (TO_LANE_2D_001 ruling 1)   ARK3 warm (integrators/baseline/ark3 + the warm-start rule of hfa.ark3_warm_class,
            reproduced below) on the production f, from the paper's u(0) to t0 = 2 in n constant steps,
            n = ceil(t0 SMAX N / 0.6) (acoustic CFL 0.6 at max(c + |u|) = 5.485, the t0 value of the old start states);
            checkpointed (rc_ckpt), resumable bit for bit.  Replaces cs_case.spinup_adaptive (the RK3 spin-up) for the
            LKHr labels only; lk_chain.setup is otherwise unchanged (h_RK3, W, rungs, start file + sha).
  reference (Sanaa: ARK4; TO_LANE_2D_002)   in sfc's ref stage, after its 48 h_RK3 smooth-flux warm-up, the RK3 legs of
            cs_ref are replaced by ARK4 warm (integrators/baseline/ark4.warm_class) legs over the full window T = W h:
              A  dt_min = T / N_min    (N_min = HERM's finest rung, acoustic CFL 0.25 at the start state; = the ARK4
                                        arm at that N; run here too so the order is measured in one process)
              B  dt_min / 2           THE REFERENCE (saved at T: the record's grid is [W])
              C  dt_min / 4           64^2 and 128^2 always; elsewhere only when RC_REF_LEG_C=1 (on demand)
              A_guard  T / N_g        N_g = the rate guard's CFL 0.18 rung (rc_phys.guard_rung): if the guard fires,
                                      HERM's finest N is N_g and this is leg A for remark c (TO_LANE_2D_005); |A_guard - B|
                                      is recorded (leg_A_guard); it enters neither p nor E
            observed order p = log2(|A - B| / |B - C|) (both norms); verdict PASS if p in [3.5, 4.5], 'PASS (reduced
            order)' if p in [1.8, 3.5), 'PASS (round-off floor)' if |A - B| and |B - C| < 1e-13 rel, else FLAG;
            error of B: E = |A - B| / (2^p - 1); without C: p from RC_P_SOURCE (the 128^2 record of the same lambda) else
            p = 1.8 (the largest E).  The V2 price-table sample states (ruling 5) are taken along leg B at T/4, T/2, 3T/4
            and written where cs_samples / rcs.gen_states read them (RUN/work/samples/<case>/u_k%06d_of_26000.npy).
Every leg is checkpointed by rc_ckpt.  Pure python at import."""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(1, HERE)
import rc_ckpt as CK  # noqa: E402
import rc_phys as RP  # noqa: E402

SPIN_CFL = 0.6
SMAX_PLAN = 5.485
P_LO, P_HI, P_RED = 3.5, 4.5, 1.8
FLOOR_REL = 1e-13
GEN_N, GEN_AT = 26000, (0.25, 0.5, 0.75)        # rcs.GEN_N / GEN_AT (checked in test_rc)
CAP = {}


def say(m):
    print("[rc_legs %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def ark3_warm(prob):
    """ARK3 (ARS(3,4,3)) with warm-started stage solves: hfa.ark3_warm_class's rule (stage i starts from the previous
    step's stage-i solution through L3D.solve_x0), written here so the spin-up process need not import hfa"""
    from integrators.baseline import ark3 as A3
    from integrators.tools import ledger3d as LG

    class ARK3Warm(A3.ARK3):
        def __init__(self, *a_, **k_):
            super().__init__(*a_, **k_)
            self._ws, self._si = {}, 0

        def _stages(self, un, t, h):
            self._si = 0
            return super()._stages(un, t, h)

        def _solve(self, L, v, h):
            self._si += 1
            self.c["n_S_real"] += 1
            ss = getattr(self.p, "solves", None)
            n0 = len(ss) if isinstance(ss, list) else None
            fresh = LG.setup_is_fresh(L, A3.G, h)
            key = (self._si, float(h))
            prev = self._ws.get(key)
            with self.led.atomic("solve_r"):
                w, _ = self.timer.time("solve_r", L.solve_x0, A3.G, v, h, None if prev is None else prev[4])
            self._ws[key] = w
            ss = getattr(self.p, "solves", None)
            rec = ss[-1] if (n0 is not None and isinstance(ss, list) and len(ss) > n0) else None
            LG.charge_solve_inner(self.led, "r", rec, fresh)
            return w
    return ARK3Warm(prob)


def ark4_warm(prob):
    from integrators.baseline import ark4 as A4
    return A4.warm_class()(prob)


def spin_steps(N, t0=2.0):
    return int(math.ceil(float(t0) * SMAX_PLAN * int(N) / SPIN_CFL))


# ------------------------------------------------------------------------------------------------ spin-up
def make_spinup(CC):
    """a drop-in for cs_case.spinup_adaptive(root, label, cx, kappa, T0, max_steps=None) -> (u, spin record)"""
    s0 = CC.spinup_adaptive

    def spinup(root, label, cx, kappa, T0, max_steps=None):
        import lk_chain as LKC
        if not LKC.is_lk(label):
            return s0(root, label, cx, kappa, T0, max_steps=max_steps)
        import numpy as np
        import jax.numpy as jnp
        from integrators.rhs import jaxfluids_heat as JH
        import ljc
        N = LKC.case_of_label(label)["N"]
        n = spin_steps(N, T0)
        dt = float(T0) / n
        prob = JH.make_problem(cx, cx.norm_weights)
        sch = ark3_warm(prob)
        u0 = jnp.asarray(cx.S.u)
        d = os.path.join(ljc.case_dir(root, label), "spin_ark3")
        key = dict(label=label, n=n, dt=repr(dt), u0_sha=CK._sha_arr(np, u0),
                   rule="ARK3 warm, acoustic CFL %g" % SPIN_CFL)
        import ctx16
        smax = ctx16.smax_fn(cx)
        dx = min(float(x) for x in cx.ops.sc.dx)
        acfl = []

        def on_step(k, t, u):
            if k % 100 == 0 or k == n:
                acfl.append((k, float(smax(u)) * dt / dx))
        stop = int(max_steps) if max_steps else None
        r = CK.march(sch, u0, float(cx.S.t), dt, n, d, key, np, jnp, on_step=on_step, stop_after=stop, log=say)
        if stop is not None:
            raise CC.StepCheckDone("ARK3 spin-up smoke: %d of %d steps (%s)" % (r["k"], n, r["status"]))
        if r["status"] != "ok":
            raise ljc.Refused("%s: ARK3 spin-up %s at step %d of %d (t %.6g)" % (label, r["status"], r["k"], n, r["t"]))
        spin = dict(n=n, dt=dt, dt_repr=repr(dt), wall_s=r["wall_s"], resumed_from=r["resumed_from"],
                    acfl_max=max(a for _k, a in acfl) if acfl else None, acfl_series=acfl[::max(1, len(acfl) // 50)],
                    counters=dict(sch.c), ckpt_dir=d,
                    rule="TO_LANE_2D_001 ruling 1: ARK3 warm (ARS(3,4,3), warm-started stage solves, S5_SOLVE_TOL) on "
                         "the production f under K = lambda T^3 / rho, u(0) -> t0 in n = ceil(t0 x %g x N / %g) "
                         "constant steps (acoustic CFL %g at max(c + |u|) = %g)" % (SMAX_PLAN, SPIN_CFL, SPIN_CFL,
                                                                                   SMAX_PLAN))
        say("%s: ARK3 spin-up done, %d steps, dt %.4g, acoustic CFL max %s" % (label, n, dt, spin["acfl_max"]))
        return r["u"], spin
    spinup._rc = True
    return spinup


# ------------------------------------------------------------------------------------------------ reference
def herm_n_min(setup, T):
    return RP.herm_rungs(T, float(setup["acfl_per_dt"]))[-1][0]


def guard_n(setup, T):
    """N of the rate guard's CFL 0.18 rung (rc_phys.guard_rung: the same formula rc_job's guard uses)"""
    return RP.guard_rung(T, float(setup["acfl_per_dt"]))[0]


def leg_list(N, Ng, Ngrid):
    """[(leg, n)]: A (HERM's finest planned rung), B = 2 A (THE reference), C = 4 A (64 / 128 or on demand), and A_guard at
    the rate guard's rung Ng (remark c of TO_LANE_2D_005: if the guard fires, HERM's finest N becomes Ng, and leg A for
    that comparison must be an ARK4 leg at exactly that N; built here, before the guard is known, so it holds by
    construction).  A_guard enters neither p nor E (those stay A / B / C)."""
    legs = [("A", int(N)), ("B", 2 * int(N))] + ([("C", 4 * int(N))] if leg_c_wanted(Ngrid) else [])
    if int(Ng) != int(N):
        legs.append(("A_guard", int(Ng)))
    return legs


def run_root():
    r = os.environ.get("LTJ_CASE_ROOT")
    return os.path.dirname(os.path.abspath(r)) if r else None


def leg_c_wanted(N):
    return int(N) <= 128 or os.environ.get("RC_REF_LEG_C") == "1"


def p_source(label):
    """p observed on the 128^2 record of the same lambda (RC_P_SOURCE = that RUN's ref_out json folder)"""
    src = os.environ.get("RC_P_SOURCE")
    if not src:
        return None, "no RC_P_SOURCE"
    lab128 = label.rsplit("_", 1)[0] + "_128"
    for root, _d, fs in os.walk(src):
        if lab128 + ".json" in fs:
            r = json.load(open(os.path.join(root, lab128 + ".json")))
            p = ((r.get("self_convergence") or {}).get("p_used") or {})
            v = (r.get("self_convergence") or {}).get("verdict", "")
            if "round-off" in v:
                return None, "128^2 at round-off"
            return p, os.path.join(root, lab128 + ".json")
    return None, "no 128^2 record of %s under %s" % (lab128, src)


def verdict_of(dAB, dBC, lo=P_LO, hi=P_HI):
    """per norm p and the verdict (pure); ARK4: [3.5, 4.5]; the ARK3 fallback: [2.5, 3.5] (ruling 2b)"""
    p, flo = {}, True
    for k in ("rel_l2", "scheme_norm"):
        a, b = dAB.get(k), (dBC or {}).get(k)
        p[k] = math.log(a / b, 2) if (a and b and a > 0 and b > 0) else None
    flo = (dAB.get("rel_l2") is not None and dAB["rel_l2"] < FLOOR_REL and dBC is not None and
           dBC.get("rel_l2") is not None and dBC["rel_l2"] < FLOOR_REL)
    vals = [x for x in p.values() if x is not None]
    if flo:
        return p, "PASS (round-off floor)"
    if len(vals) == 2 and all(lo <= x <= hi for x in vals):
        return p, "PASS"
    if len(vals) == 2 and all(P_RED <= x < lo for x in vals):
        return p, "PASS (reduced order)"
    return p, "FLAG"


def richardson(dAB, p):
    return {k: (dAB[k] / (2.0 ** p[k] - 1.0) if (dAB.get(k) is not None and p.get(k)) else None)
            for k in ("rel_l2", "scheme_norm")}


def install_ref(L):
    """L = ltj: build_reference_ckpt -> the ARK4 legs for LKHr labels (the stock build for any other label)"""
    b0 = L.build_reference_ckpt

    def build(step, u0, h, window, grid, save, load, norms, finite, wave=None, sub_ref=None, sub_fine=None,
              sub_coarse=None, block=None, ckpt=None):
        lab = (os.environ.get("LK_TASK") or "").split(":", 1)[-1]
        import lk_chain as LKC
        if not LKC.is_lk(lab):
            return b0(step, u0, h, window, grid, save, load, norms, finite, wave=wave, sub_ref=sub_ref,
                      sub_fine=sub_fine, sub_coarse=sub_coarse, block=block, ckpt=ckpt)
        import numpy as np
        import jax.numpy as jnp
        W = int(window)
        if sorted(int(c) for c in grid) != [W]:
            raise L.S.Refused("rc_legs: the reference grid must be [W] (got %s)" % list(grid)[:5])
        prob = CAP.get("prob")
        if prob is None:
            raise L.S.Refused("rc_legs: the smooth-flux problem was not captured (sfc.fingerprint hook)")
        run = run_root()
        su = json.load(open(os.path.join(os.environ["LTJ_CASE_ROOT"], lab, "setup.json")))
        T = W * float(h)
        N = herm_n_min(su, T)
        Ngrid = LKC.case_of_label(lab)["N"]
        Ng = guard_n(su, T)
        legs = leg_list(N, Ng, Ngrid)
        t0 = 0.0
        sdir = os.path.join(run, "work", "samples", lab)
        marks = {int(round(f * 2 * N)): int(round(f * GEN_N)) for f in GEN_AT}
        # ruling 2b (ii): ARK4's 64-step smoke at leg B's step first; ARK4 not finite / not admissible -> ARK3 warm
        smoke = CK.march(ark4_warm(prob), u0, t0, T / (2 * N), 64, os.path.join(run, "rc_ref", lab, "smoke_ark4"),
                         dict(label=lab, leg="smoke", n=64, dt=repr(T / (2 * N)), u0_sha=CK._sha_arr(np, u0)), np, jnp,
                         log=say)
        scheme = "ark4" if smoke["status"] == "ok" else "ark3"
        say("%s: ARK4 64-step smoke at dt_min/2: %s -> reference scheme %s" % (lab, smoke["status"], scheme))
        res = {}
        for attempt in (scheme, "ark3") if scheme == "ark4" else ("ark3",):
            res, bad = {}, None
            for leg, n in legs:
                dt = T / n
                sch = ark4_warm(prob) if attempt == "ark4" else ark3_warm(prob)
                d = os.path.join(run, "rc_ref", lab, "%s_%s" % (attempt, leg))
                key = dict(label=lab, leg=leg, scheme=attempt, n=n, dt=repr(dt), W=W, u0_sha=CK._sha_arr(np, u0))
                on_step = None
                if leg == "B":
                    os.makedirs(sdir, exist_ok=True)

                    def on_step(k, t, u, _m=marks, _s=sdir):
                        if k in _m:
                            p_ = os.path.join(_s, "u_k%06d_of_%d.npy" % (_m[k], GEN_N))
                            np.save(p_ + ".tmp.npy", np.asarray(u))
                            os.replace(p_ + ".tmp.npy", p_)
                stop = os.environ.get("RC_REF_STOP_AFTER")
                r = CK.march(sch, u0, t0, dt, n, d, key, np, jnp, on_step=on_step,
                             stop_after=(int(stop) if stop else None), log=say)
                if r["status"] != "ok":
                    bad = "%s leg %s %s at step %d of %d" % (attempt, leg, r["status"], r["k"], n)
                    break
                res[leg] = dict(u=r["u"], n=n, dt=dt, wall_s=r["wall_s"], resumed_from=r["resumed_from"],
                                counters=dict(sch.c))
                say("%s: %s leg %s done (%d steps, dt %.4g, %.0f s)" % (lab, attempt, leg, n, dt, r["wall_s"]))
                if block:
                    block(r["u"])
            if bad is None:
                scheme = attempt
                break
            say("%s: %s -> %s" % (lab, bad, "fallback to ARK3 (ruling 2b ii)" if attempt == "ark4" else "STOP"))
            if attempt == "ark3":
                raise L.S.Refused("rc_legs: reference failed with ARK4 and ARK3 (%s)" % bad)
        uB = res["B"]["u"]
        if not finite(uB):
            raise L.S.Refused("rc_legs: leg B of %s is not finite" % lab)
        save(W, uB)
        dAB = norms(load(W), res["A"]["u"])
        dBC = norms(load(W), res["C"]["u"]) if "C" in res else None
        dGB = norms(load(W), res["A_guard"]["u"]) if "A_guard" in res else None
        lo, hi = (P_LO, P_HI) if scheme == "ark4" else (2.5, 3.5)
        p, verdict = verdict_of(dAB, dBC, lo, hi)
        p_used, p_src = p, "observed on this case (legs A, B, C)"
        if dBC is None:
            ps, why = p_source(lab)
            p_used = ps if ps else {"rel_l2": P_RED, "scheme_norm": P_RED}
            p_src = why if ps is None else "observed on 128^2, %s" % why
            p_src += "" if ps else " -> p = %g (the largest error estimate)" % P_RED
            verdict = "PASS (p from 128^2)" if ps else "PASS (p = %g assumed)" % P_RED
        E = richardson(dAB, p_used)
        xc = None
        lam_c = LKC.case_of_label(lab)["lam"]
        if Ngrid == 64 and abs(lam_c - 0.01) < 1e-12 and os.environ.get("RC_REF_NO_RK3") != "1":
            class _RK3(object):                       # TO_LANE_2D_001 ruling 2: RK3 h/4 cross-check (sfc's own step)
                def __init__(self, p_):
                    self.p, self._ws = p_, {}

                def step(self, u, t, hh):
                    return step(u, hh)
            n4 = 4 * W
            rx = CK.march(_RK3(prob), u0, t0, float(h) / 4.0, n4, os.path.join(run, "rc_ref", lab, "rk3_h4"),
                          dict(label=lab, leg="rk3_h4", n=n4, dt=repr(float(h) / 4.0), u0_sha=CK._sha_arr(np, u0)),
                          np, jnp, log=say)
            if rx["status"] == "ok":
                dx_ = norms(load(W), rx["u"])
                ok_ = all(dx_.get(k) is not None and E.get(k) is not None and dx_[k] <= 5.0 * max(E[k], FLOOR_REL)
                          for k in ("rel_l2", "scheme_norm"))
                xc = dict(n=n4, dt=float(h) / 4.0, wall_s=rx["wall_s"], diff_vs_B=dx_, ok=ok_,
                          rule="|u_RK3,h/4 - u_B| at T <= 5 x the reference's E (both norms); the RK3 h/4 error itself "
                               "is not estimated here (no h/8 leg): a disagreement is reported, the reference stands")
            else:
                xc = dict(n=n4, status=rx["status"], ok=False)
            say("%s: RK3 h/4 cross-check %s" % (lab, xc))
        sc = dict(verdict=verdict, scheme=scheme, ark4_smoke=smoke["status"], at="T (c = W = %d)" % W, c_sub=W, order_at_T=p, p_used=p_used, p_source=p_src,
                  h4_vs_h8_at_T=dBC or {}, h2_vs_h4_at_T=dAB, richardson_err_h4_at_T=E,
                  rule="TO_LANE_2D_002: " + scheme.upper() + " warm legs A (dt_min = T / %d), B (dt_min / 2, THE reference), C (dt_min / 4, "
                       "%s); p = log2(|A - B| / |B - C|); E = |A - B| / (2^p - 1); keys keep sfc's names "
                       "(h4 = leg B, h8 = leg C, h2 = leg A)" % (N, "run" if dBC is not None else "not run"))
        out = dict(sub_ref=2, sub_fine=4, sub_coarse=1, cs_sub_window=dict(c_sub=W, window=W, rule=sc["rule"]),
                   live_wave_over_alpha0={str(W): (wave(uB) if wave is not None else None)},
                   wall_ref_s=res["B"]["wall_s"], wall_fine_s=(res["C"]["wall_s"] if "C" in res else None),
                   wall_coarse_s=res["A"]["wall_s"], diff_fine={str(W): dBC or dict(rel_l2=None, scheme_norm=None)},
                   diff_coarse={str(W): dAB}, order={str(W): p}, self_convergence=sc,
                   rc_legs={k: dict(n=v["n"], dt=v["dt"], wall_s=v["wall_s"], resumed_from=v["resumed_from"],
                                    counters=v["counters"]) for k, v in res.items()},
                   rk3_h4_cross_check=xc,
                   leg_A_guard=(dict(n=res["A_guard"]["n"], dt=res["A_guard"]["dt"], cfl_target=RP.RATE_GUARD_CFL,
                                     diff_vs_B_at_T=dGB, scheme=scheme,
                                     rule="TO_LANE_2D_005 remark c: leg A at the rate guard's rung (HERM's finest N "
                                          "if the guard fires); not used in p or E")
                                if "A_guard" in res else None),
                   samples_from_leg_B=dict(dir=sdir, marks={str(k): v for k, v in marks.items()},
                                           rule="TO_LANE_2D_001 ruling 5: price-table states along leg B"))
        lw = [v for v in out["live_wave_over_alpha0"].values() if v is not None]
        out["live_wave_over_alpha0_max"] = max(lw) if lw else None
        return out
    build._rc = True
    L.build_reference_ckpt = build
    return build


def install_fingerprint(S):
    """sfc.fingerprint(pr, u0) is called on the smooth-flux problem right before the reference legs: keep pr"""
    if getattr(S.fingerprint, "_rc", False):
        return
    f0 = S.fingerprint

    def fingerprint(pr, u0):
        CAP["prob"] = pr
        return f0(pr, u0)
    fingerprint._rc = True
    S.fingerprint = fingerprint
