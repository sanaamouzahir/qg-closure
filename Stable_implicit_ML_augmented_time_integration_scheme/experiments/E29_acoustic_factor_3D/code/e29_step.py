"""E29 3D step driver (laptop CPU now; the same driver is the candidate cluster harness).  Owner: lane A1.

The implicit-slope step with production pieces IMPORTED READ-ONLY (never re-implemented):
  e8_step.Step8      f (linear-weight JAX-Fluids residual, counted), jfd_n (FD product, eps 1e-7, f_n reused), Geval
                     (true residual, 2 f), L = exact heat JVP at u_n (Lop, counted), Norm of u_n
  e8_step.pred_exactL_pc   exact-L SBDF2 predictor (tau_P 1e-3, tau_cg_pred 1e-3)
  e10_reuse.GCRO / Kept    GCRO(10), kept space carried across the step's passes (item 1), flexible (Z stored)
  e10_lev6 6c heat block   (production M_heat: five factors (I - gamma dt L_k) by Jacobi-CG 1e-3 + one exact-L
                           Richardson correction each)
  e15_gpu.E1Rule + e25_guard (guard |G_k| <= c |G0|, c = 1e-3 heaters / TGV; floor band ON: rescue pass at tau_in/10)
The step algebra (F, Lhs, A) uses the WeightSet coefficients (E28 e28_precond F8w / Lhs8w / A8w; option B = production
to round-off, checked by test_e29_step.py).  Item 2 OFF (true G every pass); items 3 and 5 OFF (full chord with the
W_d term, as spec E29 section 1 writes A; the heaters' production item 3 = A without the W_d term is a declared
deviation, see LOG / draft spec).  Caps 10 passes / 100 inner; tau_in 3e-3 (flow family, E26 'gt' arm).

Preconditioners (form):
  'H'      production 6c heat block only (the base).
  'AC'     the E29 preconditioner: k GMRES iterations on A_lin from zero, right-preconditioned (flexible) by
           P^-1 = mu(B_P)^-1 M_heat^-1 (heat FIRST); mu^-1 by ONE complex shifted solve (pi-elimination + COCG/FFT to
           tau_ac).  k = 1 is the plain product mu(B_P)^-1 M_heat^-1 (GCRO is scale-invariant).
  'ACrev'  control: mu^-1 applied BEFORE the heat block (spec: catastrophic; one confirming run).
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
EXP = os.path.dirname(E29)
sys.path.insert(0, HERE)
import e29_jxf as JX  # noqa: E402  (sets sys.path for E8 / E10 / E17 / cost code)

for p in (os.path.join(EXP, "E15_final_config_validation", "code"), os.path.join(EXP, "E25_e1_guard", "code"),
          os.path.join(EXP, "E12_cheap_variant_decisive", "code"), os.path.join(EXP, "E28_acoustic_factor_F123", "code")):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import e6_core as C  # noqa: E402
import e8_scheme as S6  # noqa: E402
import e8_step as S8  # noqa: E402
import e10_reuse as R  # noqa: E402
import e29_ops as O  # noqa: E402
from e28_weights import WeightSet  # noqa: E402

_F = {}


def _rules():
    """e15_gpu.E1Rule guarded by e25_guard (band on).  e15_gpu is pure python at import."""
    if "F" not in _F:
        import e15_gpu as F
        import e25_guard as GD
        F.R = R
        _F["F"], _F["GD"] = F, GD
    return _F["F"], _F["GD"]


def F8w(ws, L, dt, un, Nn, Nn1):
    n = max(len(ws.P), len(ws.Wn), len(ws.Wnm1))
    c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
    return S6.horner(L, [c(ws.P, k) * un + dt * c(ws.Wn, k) * Nn + dt * c(ws.Wnm1, k) * Nn1 for k in range(n)], dt)


def Lhs8w(ws, L, dt, u, Nu, Ndu):
    n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
    c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
    return S6.horner(L, [c(ws.E, k) * u - dt * c(ws.Wnp1, k) * Nu - dt ** 2 * c(ws.Wd, k) * Ndu for k in range(n)], dt)


def A8w(ws, L, dt, v, Jv, JJv):
    h1 = Jv - L(v)
    h2 = JJv - L(Jv)
    n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
    c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
    return S6.horner(L, [c(ws.E, k) * v - dt * c(ws.Wnp1, k) * h1 - dt ** 2 * c(ws.Wd, k) * h2 for k in range(n)], dt)


class GCROTrue(R.GCRO):
    """Production GCRO(10) + the standing true-residual rule (coordinator 2026-10-09, after E28 T1's false
    convergences): at every 'ok' claim the true residual |b - A delta| is computed (one chord product = 2 f, counted by
    the step's f counter); if it exceeds 1.5 x max(claimed residual, tol |b|) the solve CONTINUES from the true
    residual (same kept space; the remaining new-vector budget = maxnew - used) and the event is logged."""

    def solve(self, b, kept):
        from e29_ops import TRUE_RES
        bn = R.l2(b)
        maxnew0 = self.maxnew
        delta, used, events, rhs = None, 0, [], b
        try:
            while True:
                self.maxnew = maxnew0 - used
                d, r, h1, h2, rec = R.GCRO.solve(self, rhs, kept)
                used += rec["new"]
                delta = d if delta is None else delta + d
                if rec["status"] != "ok" or not TRUE_RES["on"]:
                    break
                rt = b - self.As(delta)[0]
                tn = R.l2(rt)
                TRUE_RES["claims_outer"] += 1
                claim = max(R.l2(r), self.tol * bn)
                events.append({"claimed_rel": R.l2(r) / bn, "true_rel": tn / bn})
                if tn <= 1.5 * claim or TRUE_RES.get("monitor_only", False):   # monitor-only (2026-10-10)
                    if tn > 1.5 * claim:
                        TRUE_RES["false_outer"] += 1
                        TRUE_RES["log"].append({"where": "outer_gcro(monitor)", "claimed": R.l2(r) / bn, "true": tn / bn})
                    r = rt
                    break
                TRUE_RES["false_outer"] += 1
                TRUE_RES["log"].append({"where": "outer_gcro", "claimed": R.l2(r) / bn, "true": tn / bn})
                rec["status"] = "false_converged"
                if used >= maxnew0 or (len(events) > 1 and rec["new"] == 0):   # budget gone / no progress possible
                    rec["status"] = "inner_cap" if used >= maxnew0 else "false_converged_stuck"
                    rec["status"] = "inner_cap"
                    r = rt
                    break
                rhs = rt
        finally:
            self.maxnew = maxnew0
        rec["new"] = used
        rec["true_checks"] = events
        rec["final_rel"] = R.l2(r) / bn if bn > 0 else None
        return delta, r, None, None, rec


class Cx:
    """Minimal context for Step8: ops + gas."""

    def __init__(self, S, ops):
        self.S, self.ops = S, ops
        self.gas = JX.gas_of(S)


def heat_block_class():
    return S8.mheat_class({"prec_heat": "l6c"})


class AcPrec:
    """The E29 preconditioner object, physical units in and out (the caller scales).  Counters and walls kept."""

    def __init__(self, st, mh, form, k=2, tau_ac=1e-6, mu_mode="one", w_mode="hc", ac_maxit=500, tau_cg=None,
                 llin="cell", bp="c6", xL="exact", visc="on", heat="T"):
        """llin: 'cell' (ConvLin, cell-centred frozen coefficients) | 'face' (ConvFace, P6 link J5).
        bp: 'c6' (spec: central-6 B_P) | 'a' (E28 T7 candidate (a) at rest, AcRestA).
        xL: 'exact' (x = dt L, the step's exact heat JVP, inside A_lin) | 'frozen' (frozen-kappa energy-row L_k, the
            6c factors' operator: cheaper, no kappa' / rho-m coupling; the outer GCRO corrects).
        visc: 'on' (L_visc = jvp of the viscous residual) | 'off' (dropped from L_lin; mu = 1e-6 cases).
        heat: DEFAULT 'T' since 2026-10-10 (coordinator: provisional gate base, confirmed on the production GPU code);
            'prod' = production 6c (labelled CONTROL arm only).
            'prod' (production 6c block on the energy row; rho, m pass through) | 'T' (the same 6c block applied in
            TEMPERATURE form: E(x) is block-triangular because x = dt L has only an energy row and L acts on T(rho,m,E);
            its exact inverse keeps rho, m and sets dE = M_EE^-1(r_E - e_T(r)) + e_T(r), with
            e_T = u.dm - |u|^2/2 drho + c_v T drho the energy change at fixed temperature (isothermal slaving).
            The production form handles the rho/m -> E coupling only through one Richardson correction per factor,
            which is 512x off on a rho-noise vector at CFL 8 (E29 LOG); one change, inside P only)."""
        """tau_cg: heat CG tolerance of the heat block INSIDE this preconditioner (None = the step's production 1e-3);
        when given, a separate 6c block with that tolerance is built here (parameter, coordinator 2026-10-09)."""
        if tau_cg is not None:
            mh = heat_block_class()(st.ops, st.un, st.dt, float(tau_cg))
        self.tau_cg = st.c["tau_cg"] if tau_cg is None else float(tau_cg)
        self.st, self.mh, self.form, self.k = st, mh, form, int(k)
        ws, dt, un, ops = st.ws, st.dt, st.un, st.ops
        g, Rg = st.cx.gas
        self.gas = O.Gas(g, Rg)
        dx = 1.0 / un.shape[1]
        t0 = time.perf_counter()
        sc = ops.sc
        Tn = sc.temperature(un)
        kf = sc.kappa_faces(Tn)
        diagLEE = sc.diagK(kf) / (un[0] * sc.cv)             # frozen-kappa energy-row heat diagonal (1/time)
        import functools
        AC = {"c6": O.AcRest, "a": O.AcRestA, "ac": functools.partial(O.AcRestA, diss_speed="c"), "f2k": O.AcF2A}[bp]
        self.ac = AC(self.gas, un, dx, dt, diagLEE=diagLEE if w_mode == "hc" else None)
        self.llin_kind, self.bp = llin, bp
        self.w_mean = float(jnp.mean(self.ac.w))
        self.w_max = float(jnp.max(self.ac.w))
        self.mu = O.MuInv(self.ac, ws, tau_ac, mode=mu_mode, maxit=ac_maxit) if bp != "f2k" else             O.MuInvF2(self.ac, ws, tau_ac)
        if llin == "cell":
            self.conv = O.ConvLin(self.gas, un, dx)
            conv_j = jax.jit(self.conv.apply_real)
        else:
            self.conv = O.ConvFace(self.gas, un, dx)
            conv_j = self.conv.apply_real
        jV = getattr(ops, "_jV", None)             # production Ops has no viscous-only residual (cluster: visc='off')
        assert visc == "off" or jV is not None, "visc='on' needs ops._jV (laptop e29_jxf.make_ops)"
        self.nLlin = 0

        def Llin(v):
            self.nLlin += 1
            return conv_j(v) + jV(un, v) if visc == "on" else conv_j(v)
        self.Llin = Llin
        self.xL = xL
        self.Lx = st.L if xL == "exact" else S6.Lop(ops, un, "frozen")
        alin0 = O.ALin(ws, dt, self.Lx, Llin)

        def alin_timed(v):
            t1 = time.perf_counter()
            z = alin0(v)
            jax.block_until_ready(z)
            self.tim["alin"] += time.perf_counter() - t1
            return z
        alin_timed.cnt = alin0.cnt
        self.alin = alin_timed
        self.inner = O.InnerGMRES(self.alin, self.Pinv, self.k, w=st.norm.w)
        self.tim = {"heat": 0.0, "mu": 0.0, "alin": 0.0, "total": 0.0}
        self.heat_mode = heat
        if heat == "T":
            rho_n, vel_n, p_n = self.gas.prim(un)
            self._u = vel_n
            self._cvT = self.gas.cv * p_n / (rho_n * self.gas.R)
        self.t_build = time.perf_counter() - t0
        self.n_apply = 0
        self.n_heat = 0

    def heat(self, v):
        t0 = time.perf_counter()
        if self.heat_mode == "T":
            eT = jnp.sum(self._u * v[1:4], axis=0) - 0.5 * jnp.sum(self._u ** 2, axis=0) * v[0] + self._cvT * v[0]
            w = jnp.zeros_like(v).at[4].set(v[4] - eT)
            z = v.at[4].set(self.mh.apply(w)[4] + eT)
        else:
            z = self.mh.apply(v)
        jax.block_until_ready(z)
        self.n_heat += 1
        self.tim["heat"] += time.perf_counter() - t0
        return z

    def muinv(self, v):
        t0 = time.perf_counter()
        z = self.mu(v)
        jax.block_until_ready(z)
        self.tim["mu"] += time.perf_counter() - t0
        return z

    def Pinv(self, v):
        if self.form == "HT":                      # control: heat block only (temperature form if heat='T'), no mu^-1
            return self.heat(v)
        if self.form == "ACrev":
            return self.heat(self.muinv(v))
        return self.muinv(self.heat(v))

    def apply(self, v):
        t0 = time.perf_counter()
        self.n_apply += 1
        z = self.Pinv(v) if self.k == 1 else self.inner(v)
        jax.block_until_ready(z)
        self.tim["total"] += time.perf_counter() - t0
        return z

    def counters(self):
        return {"Minv": self.n_apply, "heat_blocks": self.n_heat, "mu_apply": self.mu.cnt["apply"],
                "shift_solves": self.mu.cnt["shift"], "S_matvecs": self.mu.cnt["S"], "cocg_breakdown":
                self.mu.cnt["breakdown"], "Alin": self.alin.cnt["Alin"], "L_in_Alin": self.alin.cnt["L"],
                "Llin": self.nLlin, "tau_cg": self.tau_cg,
                "heat_cg_its": sum(int(x[0]) for app in self.mh.log for x in app),
                "heat_n_Lx": getattr(self.mh, "n_Lx", 0), "w_mean": self.w_mean, "w_max": self.w_max,
                "S_its_per_solve": [int(x[0]) for x in self.mu.its],
                "inner_rel_median": float(np.median(self.inner.rel)) if self.inner.rel else None,
                "inner_rel_max": float(np.max(self.inner.rel)) if self.inner.rel else None}


class Step29(S8.Step8):
    """One implicit-slope step.  hist: un, un1, fn, fn1 and (un2, fn2) or Jfn (step 1)."""

    def __init__(self, cx, hist, dt, ws, state_key, cfg=None):
        c = {"tau_P": 1e-3, "tau_cg_pred": 1e-3, "tau_cg": 1e-3, "tau_in": 3e-3, "inner_cap": 100, "outer_cap": 10,
             "restart": 10}
        c.update(cfg or {})
        super().__init__(cx, hist, dt, c)
        self.ws = ws
        self.state_key = state_key
        self._e1_d, self._e1_forced, self._e1_extrap = [], set(), False
        self.e_hist = list(hist.get("e_hist", []))
        self._lastGd = None
        self._Nh = None

    # e_est for the E1 rule (verbatim logic of e12 StepS2.s2_eest)
    def s2_eest(self):
        Gd = self._lastGd
        if Gd is None or Gd.get("N") is None or Gd.get("Nd") is None:
            return None
        if self._Nh is None:
            h, L = self.h, self.L
            Nn, Nn1 = h["fn"] - L(h["un"]), h["fn1"] - L(h["un1"])
            self._Nh = (Nn, Nn1, h["fn2"] - L(h["un2"]), None) if h.get("un2") is not None else \
                (Nn, Nn1, None, h["Jfn"] - L(h["fn"]))
        Nn, Nn1, Nn2, Ndn = self._Nh
        vec, _ = S8.FM.eest2_vec(self.dt, Gd["N"], Gd["Nd"], Nn, Nn1, Nn2=Nn2, Ndn=Ndn)
        return float(self.norm(vec))

    def heat_xmax(self, iters=20):
        """Heat |x|max of the step: (a) stencil estimate dt (56/27) max|diag L_EE| (frozen kappa; E28 convention), (b)
        power iteration (iters exact-L applications on the energy field of a random vector; diagnostic, NOT counted)."""
        sc = self.ops.sc
        Tn = sc.temperature(self.un)
        kf = sc.kappa_faces(Tn)
        dg = float(jnp.max(jnp.abs(sc.diagK(kf) / (self.un[0] * sc.cv))))
        v = jnp.zeros_like(self.un).at[4].set(jnp.asarray(np.random.default_rng(1).standard_normal(self.un.shape[1:])))
        lam = 0.0
        for _ in range(iters):
            y = self.ops._jG(self.un, v)
            y = jnp.zeros_like(y).at[4].set(y[4])
            lam = float(jnp.linalg.norm(y) / jnp.linalg.norm(v))
            v = y / jnp.linalg.norm(y)
        return {"xmax_stencil": self.dt * dg * 56.0 / 27.0, "xmax_power": self.dt * lam}

    def Geval(self, u, F):
        fu = self.f(u)
        nfu = S6.f_(S6._n2(fu))
        e = S8.EPS_C * (1.0 + S6.f_(S6._n2(u))) / nfu if nfu > 0 else 0.0
        Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
        N, Nd = fu - self.L(u), Jfu - self.L(fu)
        lhs = Lhs8w(self.ws, self.L, self.dt, u, N, Nd)
        Gd = {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e}
        self._lastGd = Gd
        return F - lhs, Gd

    def A(self, v):
        Jv = self.jfd_n(v)
        return A8w(self.ws, self.L, self.dt, v, Jv, self.jfd_n(Jv))

    def run(self, form="H", popts=None):
        F_, GD = _rules()
        GD.install(F_, self.state_key, band=True)
        c, h, dt, ops, L, nrm = self.c, self.h, self.dt, self.ops, self.L, self.norm
        w = nrm.w
        un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
        t_start = time.perf_counter()
        tm = {}

        def T(name, fn_):
            t0 = time.perf_counter()
            out = S8._sync_tree(fn_())
            tm[name] = tm.get(name, 0.0) + time.perf_counter() - t0
            return out
        Nn, Nn1 = T("history", lambda: (fn - L(un), fn1 - L(un1)))
        uP, pinfo, _ = T("predictor", lambda: S8.pred_exactL_pc(ops, un, un1, Nn, Nn1, dt, c["tau_P"], c["tau_cg_pred"]))
        F = T("F", lambda: F8w(self.ws, L, dt, un, Nn, Nn1))
        t0 = time.perf_counter()
        mh = heat_block_class()(ops, un, dt, c["tau_cg"])
        prec = None
        if form != "H":
            prec = AcPrec(self, mh, form, **(popts or {}))
        tm["build"] = time.perf_counter() - t0
        nA = [0]
        tA = [0.0]

        def As(zs):
            t1 = time.perf_counter()
            out = S8._sync_tree(self.A(zs / w) * w)
            tA[0] += time.perf_counter() - t1
            nA[0] += 1
            return out, None, None
        tM = [0.0]

        def Ms(vs):
            t1 = time.perf_counter()
            z = mh.apply(vs / w) if prec is None else prec.apply(vs / w)
            z = S8._sync_tree(z * w)
            tM[0] += time.perf_counter() - t1
            return z
        G0, Gd = T("G", lambda: self.Geval(uP, F))
        g0 = nrm(G0)
        xinfo = self.heat_xmax() if self.c.get("xmax", True) else None
        rule = F_.E1Rule(g0, self)
        vec_bytes = int(np.prod(un.shape)) * 8
        cap_pairs = max(10, min(200, int(10e9 // (2 * vec_bytes))))
        solver = GCROTrue(As, Ms, c["restart"], c["tau_in"], c["inner_cap"], cap_pairs)
        tr0 = dict(O.TRUE_RES, log=None)
        kept = R.Kept()
        outer = []
        status, fired = "not_converged", "cap_hit"
        u, r = uP, G0
        ok0 = math.isfinite(g0) and bool(S6._isfin(G0))
        if not ok0:
            status, fired = "nonfinite", "nonfinite_before_solve"
        k = 0
        while ok0:
            armed = getattr(rule, "band", {}).get("outcome") == "armed_not_run"
            if k >= c["outer_cap"] and not armed:      # pass cap 10 (a rescue armed at pass 10 still runs)
                break
            t1 = time.perf_counter()
            dS, rS, _, _, srec = solver.solve(r * w, kept)
            d = S8._sync_tree(dS / w)
            tm["solve"] = tm.get("solve", 0.0) + time.perf_counter() - t1
            self._e1_d.append(float(nrm(d)))
            u = u + d
            G1, Gd1 = T("G", lambda: self.Geval(u, F))
            g1 = nrm(G1)
            st0, kind, thr = rule.update(g1)
            outer.append({"k": k + 1, "its": srec["new"], "status": srec["status"], "G_over_G0": g1 / g0,
                          "true_checks": srec.get("true_checks"),
                          "d": self._e1_d[-1], "kept": kept.n, "clause": kind,
                          "rescue": bool(rule.band.get("rescue_pass") == k + 1)})
            k += 1
            if not bool(S6._isfin(u)) or not math.isfinite(g1):
                status, fired = "nonfinite", "nonfinite"
                break
            if st0:
                status, fired = ("failed_stop_rule" if kind.startswith("FAIL") else "ok"), kind
                break
            r = G1
        if fired == "cap_hit":
            status = "failed_stop_rule"
        if O.TRUE_RES["on"]:                       # assert-backed: every 'ok' pass carried a true-residual check
            assert all(o["true_checks"] for o in outer if o["status"] == "ok"), "true-residual rule not applied"
        e_acc = self.s2_eest() if status == "ok" else None
        info = {"status": status, "stop": fired, "passes": len(outer), "G0": g0, "outer": outer,
                "inner_its": [o["its"] for o in outer], "inner_total": sum(o["its"] for o in outer),
                "inner_cap_hit": any(o["its"] >= c["inner_cap"] and o["status"] != "ok" for o in outer),
                "guard": rule.guard_summary(), "n_f": self.nf, "n_L": L.n, "n_A": nA[0], "A_s": tA[0], "Minv_s": tM[0],
                "phases_s": tm, "wall_s": time.perf_counter() - t_start, "pred_its": pinfo.get("fgmres_its"),
                "heat_cg_its": sum(int(x[0]) for app in mh.log for x in app), "heat_n_Lx": getattr(mh, "n_Lx", 0),
                "form": form, "popts": dict(popts or {}), "e_est_accept": e_acc, "heat_x": xinfo,
                "true_res": {k: O.TRUE_RES[k] - tr0[k] for k in tr0 if k not in ("on", "log")}}
        if prec is not None:
            info["prec"] = prec.counters()
            info["prec"]["walls"] = dict(prec.tim)
            info["prec"]["build_s"] = prec.t_build
            info["n_L_total"] = L.n                    # L counter includes A_lin's x applications (same Lop)
        fu = self._lastGd["fu"] if self._lastGd is not None else None
        return u, fu, info


# ------------------------------------------------------------------------------------------------ march helpers
def rk3(ops, u, dt, n):
    f = ops._f
    for _ in range(n):
        u1 = u + dt * f(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * f(u1))
        u = u / 3.0 + (2.0 / 3.0) * (u2 + dt * f(u2))
    return u


def acoustic_cfl(gas, u, dt):
    g, Rg = gas
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1) * (u[4] - 0.5 * jnp.sum(u[1:4] * vel, axis=0))
    c = jnp.sqrt(g * p / rho)
    vmax = float(jnp.max(c + jnp.sqrt(jnp.sum(vel ** 2, axis=0))))
    return vmax * dt * u.shape[1], vmax


def march(cx, ws, state_key, M, nsteps, form="H", popts=None, cfg=None, log=None, u0=None, wall_limit=None):
    """1 RK3 start interval (ceil(M) substeps of dt/ceil(M), production convention) + nsteps scheme steps.
    Returns dict with per-step info, end state, end time, start f-calls."""
    S, ops = cx.S, cx.ops
    h = S.h_rk3
    dt = M * h
    u0 = S.u if u0 is None else u0
    ns = int(math.ceil(M - 1e-12))
    t0 = time.perf_counter()
    un = rk3(ops, u0, dt / ns, ns)
    start = {"f": 3 * ns, "wall_s": time.perf_counter() - t0}
    fn, fn1 = ops._f(un), ops._f(u0)
    e = S8.EPS_C * (1.0 + S6.f_(S6._n2(un))) / S6.f_(S6._n2(fn))
    hist = {"un": un, "un1": u0, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}
    start["f"] += 3
    steps = []
    u = un
    for j in range(nsteps):
        st = Step29(cx, hist, dt, ws, state_key, cfg)
        ops.un = un
        u_new, fu, info = st.run(form, popts)
        info["j"] = j + 1
        info["t_end"] = S.t + (j + 2) * dt
        steps.append(info)
        if log is not None:
            log(info)
        if info["status"] != "ok":
            break
        hist = {"un": u_new, "un1": hist["un"], "fn": fu, "fn1": hist["fn"], "un2": hist["un1"], "fn2": hist["fn1"]}
        un = u_new
        u = u_new
        if wall_limit is not None and sum(s["wall_s"] for s in steps) > wall_limit:
            break
    return {"steps": steps, "u_end": u, "t_end": S.t + (len([s for s in steps if s["status"] == "ok"]) + 1) * dt,
            "start": start, "dt": dt, "M": M}


# ------------------------------------------------------------------------------------------------ isolated inner solve
def isolated_setup(st):
    """Predictor, F, 6c block and G0 of a Step29 (one f pair); returns a dict reused across preconditioner variants."""
    c, h, dt, ops, L = st.c, st.h, st.dt, st.ops, st.L
    un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
    Nn, Nn1 = fn - L(un), fn1 - L(un1)
    uP, pinfo, _ = S8.pred_exactL_pc(ops, un, un1, Nn, Nn1, dt, c["tau_P"], c["tau_cg_pred"])
    F = F8w(st.ws, L, dt, un, Nn, Nn1)
    G0, _ = st.Geval(uP, F)
    return {"uP": uP, "F": F, "G0": G0, "g0": st.norm(G0), "pred_its": pinfo.get("fgmres_its")}


def isolated_solve(st, setup, form="H", popts=None, tau=3e-3, cap=100, tau_cg=1e-3):
    """ONE GCRO(10) solve of A delta = G0 (kept space empty = production pass 1), measured."""
    w = st.norm.w
    mh = heat_block_class()(st.ops, st.un, st.dt, tau_cg)
    prec = AcPrec(st, mh, form, **(popts or {})) if form != "H" else None
    nf0, nL0 = st.nf, st.L.n
    t0 = time.perf_counter()
    As = lambda zs: (S8._sync_tree(st.A(zs / w) * w), None, None)  # noqa: E731
    Ms = lambda vs: S8._sync_tree((mh.apply(vs / w) if prec is None else prec.apply(vs / w)) * w)  # noqa: E731
    solver = GCROTrue(As, Ms, 10, tau, cap, 200)
    b = setup["G0"] * w
    d, r, _, _, rec = solver.solve(b, R.Kept())
    true_rel = float(jnp.linalg.norm(b - As(d)[0]) / jnp.linalg.norm(b))
    out = {"form": form, "popts": dict(popts or {}), "tau_cg": tau_cg, "its": rec["new"], "status": rec["status"],
           "final_rel": rec["final_rel"], "true_rel": true_rel, "f": st.nf - nf0, "L": st.L.n - nL0,
           "wall_s": time.perf_counter() - t0, "heat_cg_its": sum(int(x[0]) for app in mh.log for x in app),
           "true_checks": rec.get("true_checks")}
    if prec is not None:
        out["prec"] = prec.counters()
        out["prec"].pop("S_its_per_solve", None)
        out["prec"]["walls"] = dict(prec.tim)
    return out
