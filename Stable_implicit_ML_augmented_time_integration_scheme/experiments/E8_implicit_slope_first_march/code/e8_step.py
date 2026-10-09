"""E8 step (instructions file Section 0): the implicit-slope scheme.  Imports jax -> Slurm only.
Helpers (Norm, Lop, MHeat, phys, first_nonfinite, sync) come from e8_scheme (the E7 copy, unchanged parts); the step
algebra from e8_formulas (laptop-checked by e8_localcheck.py); S0Rule / cap_flags / lk_count / pred_exactL_pc are
defined here and also used by e8_scheme.Step6 (the controls = today's scheme).

  N(u) = f(u) - L u,  Ndot(u) = (f(u + e f(u)) - f(u))/e - L f(u),  e = 1e-7 (1 + |u|_2)/|f(u)|_2
  Gc(u) = F - [E u - dt (EW_{n+1}) N(u) - dt^2 (EW_d) Ndot(u)],  F = P u_n + dt (EW_n) N_n + dt (EW_{n-1}) N_{n-1}
  A v = E v - dt (EW_{n+1})(J_n v - L v) - dt^2 (EW_d)(J_n - L) J_n v  (frozen at u_n, J_n by FD with f_n reused)
  chord: u^0 = u^P, A d = Gc(u^k) by FGMRES(10) right-preconditioned with M = (I - gamma dt L_kappa)^5 (heat only),
         u^{k+1} = u^k + d (d = Z y).  |Gc| = |G_spec| (sign convention only, see e8_formulas).
Arms: S0 tight (instructions 0.5; stop |G| <= max(1e-6 |G0|, 10 floor)), S1 |G| <= 2e-2 |G0|, S2 |G| <= max(0.1 e_est2,
floor_S2) (SPEC.md), T9 |G| <= 1e-9 |G0| (gate test only).  Every arm logs every arm's threshold per pass.
floor_S2 = 10 eps (|F| + |Lhs(u^k)|) + (dt^2/8) 2 eps |f(u^k)| / e_k   (round-off of the sums + of the FD slope).
"""
import time

import numpy as np

import e6_core as C
import e8_formulas as FM
from e8_scheme import (EPS, MHeat, Lop, Norm, _KERN, _isfin, _n2, f_, first_nonfinite, phys, sync)
import jax
import jax.numpy as jnp

EPS_C = 1e-7
STALL_RATIO = 0.9
_MH = {}


def mheat_class(c):
    """Heat preconditioner class for configuration c.  'prec_heat' absent / 'cg1e-3' -> production MHeat (unchanged).
    'l6c' -> E10 Lever-6 arm 6c (production L_kappa factor + one exact-L Richardson correction per factor), IMPORTED
    READ-ONLY from experiments/E10_step_reuse/code/e10_lev6.py (make_mheat), never reimplemented here."""
    ph = c.get("prec_heat")
    if ph in (None, "cg1e-3"):
        return MHeat
    if ph not in _MH:
        assert ph == "l6c", ph
        import os
        import sys
        e10 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "E10_step_reuse", "code")
        if e10 not in sys.path:
            sys.path.append(e10)                       # appended: E8 modules keep precedence
        import e10_lev6 as L6
        import e8_scheme as S6m
        MX = L6.make_mheat(S6m, jnp, C, C.K4)
        MX.arm = [a for a in L6.ARMS if a[0] == "6c"][0]
        assert MX.arm == ("6c", "richardson", None), MX.arm
        _MH[ph] = MX
    return _MH[ph]
STALLED_HIGH = 1e-4


class S0Rule:
    """Instructions 0.5: stop at |G(u^k)| <= max(1e-6 |G(u^0)|, 10 x floor); floor = the smallest |G| reached, registered
    at the first stall (first pass with |G_k| >= 0.9 |G_{k-1}|; non-finite never registers a floor)."""

    def __init__(self, g0, rel=1e-6, fac=10.0):
        self.g0, self.rel, self.fac = float(g0), rel, fac
        self.hist = [float(g0)]
        self.floor = None
        self.stall_pass = None

    def update(self, g):
        prev = self.hist[-1]
        self.hist.append(float(g))
        if self.floor is None and np.isfinite(g) and np.isfinite(prev) and g >= STALL_RATIO * prev:
            self.floor = float(min(x for x in self.hist if np.isfinite(x)))
            self.stall_pass = len(self.hist) - 1
        thr = max(self.rel * self.g0, self.fac * self.floor if self.floor is not None else 0.0)
        if not np.isfinite(g):
            return False, None, thr
        if g <= self.rel * self.g0:
            return True, "S0_rel1e-6", thr
        if self.floor is not None and g <= self.fac * self.floor:
            return True, "S0_10x_floor", thr
        return False, None, thr


def cap_flags(info, c, s0=None):
    """capped = the step ended at a cap: the outer pass cap reached without the stop rule firing, or any pass whose
    FGMRES ended at the inner cap (inner_cap iterations, not converged).  stalled = S0 stopped on a floor > 1e-4 |G0|
    (deviation: such a step is listed with the capped ones and excluded from the verdict)."""
    icap = int(c.get("inner_cap", 100))
    inner_hit = [bool((o.get("fgmres_its") or 0) >= icap and o.get("fgmres_status") != "ok") for o in info["outer"]]
    pass_cap = bool(info.get("stop_fired") == "cap_hit" and info.get("m_outer", 0) >= int(c.get("outer_cap", 10)))
    floor = s0.floor if s0 is not None else None
    g0 = info.get("G0")
    good_g0 = g0 is not None and np.isfinite(g0) and g0 > 0
    stalled = bool(s0 is not None and info.get("stop_fired") == "S0_10x_floor" and floor is not None and good_g0
                   and floor > STALLED_HIGH * g0)
    return {"capped": bool(pass_cap or any(inner_hit)), "capped_pass_cap": pass_cap, "capped_inner_any": any(inner_hit),
            "inner_cap_hit_per_pass": inner_hit, "S0_floor": floor,
            "S0_floor_over_G0": (floor / g0) if (floor is not None and good_g0) else None,
            "S0_stall_pass": s0.stall_pass if s0 is not None else None, "stalled": stalled}


def lk_count(mh, pred_info):
    """L_kappa applications: one per CG iteration + one initial residual per CG solve (heat preconditioner and the
    predictor's preconditioner)."""
    n = 0
    if mh is not None:
        for app in mh.log:
            n += sum(int(x[0]) + 1 for x in app)
    n += int((pred_info or {}).get("pc_cg_its_total", 0)) + int((pred_info or {}).get("pc_cg_solves", 0))
    return n


def _sync_tree(x):
    leaves = [l for l in jax.tree_util.tree_leaves(x) if isinstance(l, jax.Array)]
    if leaves:
        jax.block_until_ready(leaves)
    return x


def pred_exactL_pc(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
    """Instructions 0.4: (3/2 I - dt L) u^P = 2 u_n - u_{n-1}/2 + dt (2 Nbar_n - Nbar_{n-1}), Nbar = f - L u, L = J_G(u_n)
    exact (Nn, Nn1 passed in: the step's own history vectors, this step's L).  Energy-row reduction (the e6_core D1.6
    identity, exactly as FactorSolver.solve): rho, m rows pass through; energy row B w = b_E - q(c0), B = I - (2/3) dt
    L_EE (exact family); right-preconditioned FGMRES(10) to relative residual tau; preconditioner = energy-row
    Jacobi-CG of (I - (2/3) dt L_kappa) (Picard family = the E6b predictor operator) to tau_cg.
    Returns (u^P, info, b) with b = (2/3) rhs for the outside-the-timer five-field check (pred_check5)."""
    rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * Nn - Nn1)
    b = (2.0 / 3.0) * rhs
    ops.un = un                                         # EnergyRow('exact').coupling uses ops.L -> J_G at ops.un
    er = C.EnergyRow(ops, un, "exact")
    key = "kern_exact_" + er.mode
    if key not in _KERN:
        _KERN[key] = C.Kernels(er)
    kern = _KERN[key]
    kern.er = er
    cc = jnp.asarray([1.0, -2.0 / 3.0])
    c0 = er.coupling(b)
    rhsE = b[4] - kern.q(er.params, cc, float(dt), c0)
    erp = C.EnergyRow(ops, un, "picard")
    if "kern_picard" not in _KERN:
        _KERN["kern_picard"] = C.Kernels(erp)
    kp = _KERN["kern_picard"]
    dS = jnp.asarray(C.jacobi_diag(erp, np.asarray([1.0, -2.0 / 3.0]), float(dt)))
    cg_log = []

    def M(r):
        y, its, rel = kp.cg(erp.params, cc, float(dt), r, jnp.zeros_like(r), jnp.asarray(float(tau_cg)),
                            jnp.asarray(C.INNER_MAXIT), dS, jnp.asarray(True))
        cg_log.append(int(its))
        return erp.D * y
    w, rec = C.K4.fgmres(lambda x: kern.B(er.params, cc, float(dt), x), M, rhsE, restart=10, tol=float(tau),
                         maxiter=C.INNER_MAXIT, wall_limit_s=C.INNER_WALL, warmup=False)
    uP = b.at[4].set(w)
    info = {"kind_detail": "exact-L SBDF2, energy-row reduction, FGMRES(10) right-preconditioned by energy-row "
                           "Jacobi-CG of (I - (2/3) dt L_kappa)", "energy_row_mode": er.mode,
            "fgmres_its": rec.get("its"), "fgmres_status": rec.get("status"),
            "fgmres_true_final": rec.get("true_final_residual"), "n_A": rec.get("n_operator_applications"),
            "tau_P": float(tau), "tau_cg_pred": float(tau_cg), "pc_cg_its": cg_log, "pc_cg_solves": len(cg_log),
            "pc_cg_its_total": int(sum(cg_log))}
    return uP, info, b


def pred_check5(L, dt, uP, b):
    """Five-field relative residual of the predictor with the exact five-field L (independent of the energy-row path)."""
    r5 = uP - (2.0 / 3.0) * dt * L(uP) - b
    return f_(_n2(r5)) / max(f_(_n2(b)), 1e-300)


def _phys_from(pdiag, phase):
    for d in pdiag:
        if d.get("phase") == phase:
            if not d.get("finite"):
                return {"finite": False, "first_nonfinite": d.get("first_nonfinite")}
            return {k: d.get(k) for k in ("min_rho", "argmin_rho", "min_p", "argmin_p", "min_T", "argmin_T")}
    return None


class Step8:
    """c keys: arm ('S0' | 'S1' | 'S2' | 'T9'), pred ('exactL_pc' | 'ab2' | 'un'), tau_P, tau_cg_pred, tau_in,
    inner_cap, outer_cap, restart, tau_cg.  hist: un, un1, fn, fn1 and either (un2, fn2) [steps >= 2] or Jfn =
    (f(u_n + e f_n) - f_n)/e [step 1, start history] for the arm-S2 estimate.
    run() returns (u_{n+1}, f(u_{n+1}), Jf(u_{n+1}), info)."""

    def __init__(self, cx, hist, dt, c):
        self.cx, self.ops = cx, cx.ops
        self.h, self.dt, self.c = hist, float(dt), dict(c)
        self.g, self.R = cx.gas
        self.nf = 0
        self.un, self.fn = hist["un"], hist["fn"]
        self.norm = Norm(self.un)
        self.L = Lop(self.ops, self.un, "exact")
        self.unl2 = f_(_n2(self.un))
        self.uP = None
        # chord linearisation point (production: u_n with f_n reused; D2 diagnostic arms may refresh it, see run())
        self.Au, self.Af, self.Aul2 = self.un, self.fn, self.unl2
        self.n_refresh = 0

    def f(self, u):
        self.nf += 1
        return self.ops._f(u)

    def jfd_n(self, v):
        """J v = (f(u_A + e v) - f(u_A))/e, e = 1e-7 (1 + |u_A|_2)/|v|_2, u_A = the chord linearisation point:
        u_n with f_n reused in production (chord frozen at u_n); a D2 diagnostic arm may move u_A to the iterate."""
        nv = f_(_n2(v))
        if nv == 0.0:
            return jnp.zeros_like(v)
        e = EPS_C * (1.0 + self.Aul2) / nv
        return (self.f(self.Au + e * v) - self.Af) / e

    def refresh_A(self, u, fu):
        """D2 diagnostic: move the chord linearisation point to the iterate u (f(u) reused from its residual: no extra
        f evaluation; L stays the heat Jacobian at u_n)."""
        self.Au, self.Af, self.Aul2 = u, fu, f_(_n2(u))
        self.n_refresh += 1

    def A(self, v):
        Jv = self.jfd_n(v)
        return FM.A8(self.L, self.dt, v, Jv, self.jfd_n(Jv))

    def Geval(self, u, F):
        """Gc(u) and the pieces (2 f: f(u), f(u + e f(u)))."""
        fu = self.f(u)
        nfu = f_(_n2(fu))
        e = EPS_C * (1.0 + f_(_n2(u))) / nfu if nfu > 0 else 0.0
        Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
        N, Nd = FM.NNd(self.L, u, fu, Jfu)
        lhs = FM.Lhs8(self.L, self.dt, u, N, Nd)
        return F - lhs, {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e}

    def run(self, phase_diag=True):
        c, h, dt, ops, L, nrm = self.c, self.h, self.dt, self.ops, self.L, self.norm
        arm = c.get("arm", "S0")
        un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
        tm, tmd = {}, {}
        pdiag, nonfin = [], [None]

        def T(name, fn_, diag=False):
            t0 = time.perf_counter()
            out = _sync_tree(fn_())
            d = tmd if diag else tm
            d[name] = d.get(name, 0.0) + time.perf_counter() - t0
            return out

        def chk(phase, x, state_like=False):
            fin = bool(_isfin(x))
            if fin and not phase_diag:
                return
            d = {"phase": phase, "finite": fin}
            if fin and state_like:
                d.update(phys(x, self.g, self.R))
            elif not fin:
                d["first_nonfinite"] = first_nonfinite(x)
                if nonfin[0] is None:
                    nonfin[0] = dict(d["first_nonfinite"], phase=phase)
            pdiag.append(d)

        Nn, Nn1 = T("a_history", lambda: (fn - L(un), fn1 - L(un1)))
        pk = c.get("pred", "exactL_pc")
        pinfo = {"kind": pk}
        b_pred = None
        if pk == "exactL_pc":
            uP, pinfo, b_pred = T("b_predictor", lambda: pred_exactL_pc(ops, un, un1, Nn, Nn1, dt,
                                                                        float(c.get("tau_P", 1e-3)),
                                                                        float(c.get("tau_cg_pred", 1e-3))))
            pinfo["kind"] = pk
        elif pk == "ab2":
            uP = T("b_predictor", lambda: un + dt * (1.5 * fn - 0.5 * fn1))
        elif pk == "un":
            uP = un
        else:
            raise ValueError("pred %r" % pk)
        if b_pred is not None:
            pinfo["five_field_rel_residual"] = T("pred_check5", lambda: pred_check5(L, dt, uP, b_pred), diag=True)
        self.uP = uP
        chk("u^P", uP, True)
        F = T("c_F", lambda: FM.F8(L, dt, un, Nn, Nn1))
        s2 = arm == "S2"
        if h.get("un2") is not None:
            Nn2 = T("e_hist", lambda: h["fn2"] - L(h["un2"]), diag=not s2)
            Ndn = None
        else:
            Nn2 = None
            Ndn = T("e_hist", lambda: h["Jfn"] - L(fn), diag=not s2)
        nF = nrm(F)
        tau_cg = float(c.get("tau_cg", 1e-3))
        t0 = time.perf_counter()
        mh = mheat_class(c)(ops, un, dt, tau_cg)
        sync((mh.dS, mh.er.D, mh.er.kf))
        tm["g_build"] = time.perf_counter() - t0
        tA, tM, nA, nM = [0.0], [0.0], [0], [0]
        kry = {"outer": 0, "nA": 0, "nM": 0}

        def kchk(what, key, x):
            if kry.get("first") is not None or bool(_isfin(x)):
                return
            d = {"phase": "Krylov %s (outer pass %d, call %d)" % (what, kry["outer"], kry[key]), "finite": False,
                 "first_nonfinite": first_nonfinite(x)}
            pdiag.append(d)
            kry["first"] = dict(d["first_nonfinite"], phase=d["phase"])

        def A(v):
            t1 = time.perf_counter()
            out = sync(self.A(v))
            tA[0] += time.perf_counter() - t1
            nA[0] += 1
            kry["nA"] += 1
            kchk("A v", "nA", out)
            return out

        def Minv(v):
            t1 = time.perf_counter()
            z = sync(mh.apply(v))
            tM[0] += time.perf_counter() - t1
            nM[0] += 1
            kry["nM"] += 1
            kchk("M^-1 v", "nM", z)
            return z

        def est(Gd):
            vec, kind = FM.eest2_vec(dt, Gd["N"], Gd["Nd"], Nn, Nn1, Nn2=Nn2, Ndn=Ndn)
            e2 = nrm(vec)
            fl = 10.0 * EPS * (nF + nrm(Gd["lhs"]))
            if Gd["e"] > 0:
                fl += (dt ** 2 / 8.0) * 2.0 * EPS * nrm(Gd["fu"]) / Gd["e"]
            return e2, fl, kind

        u = uP
        Gk, Gd = T("h_G0", lambda: self.Geval(u, F))
        g0 = nrm(Gk)
        chk("f(u^P)", Gd["fu"])
        chk("residual G(u^0)", Gk)
        e2_0, fl_0, ekind = (T("e_est2", lambda: est(Gd), diag=not s2) if bool(_isfin(Gk)) else (None, None, None))
        cap = int(c.get("outer_cap", 10))
        icap = int(c.get("inner_cap", 100))
        s0 = S0Rule(g0)
        w = nrm.w
        outer, Gn = [], [g0]
        status, fired = "not_converged", "cap_hit"
        if nonfin[0] is not None or not np.isfinite(g0):
            cap, status, fired = 0, "nonfinite", "nonfinite_before_solve"
        refresh = c.get("chord_refresh", "none")          # D2 diagnostic only; production = 'none'
        for k in range(cap):
            kry["outer"] = k + 1
            if refresh == "every" or (refresh == "after2" and k == 2):
                self.refresh_A(u, Gd["fu"])
            ml0 = len(mh.log)
            tA0, tM0 = tA[0], tM[0]
            t0 = time.perf_counter()
            xs, orec = C.K4.fgmres(lambda x: A(x / w) * w, lambda y: Minv(y / w) * w, Gk * w,
                                   restart=int(c.get("restart", 10)), tol=float(c.get("tau_in", 1e-3)),
                                   maxiter=icap, wall_limit_s=C.OUTER_WALL, warmup=False)
            d = sync(xs / w)
            tm["i_solve"] = tm.get("i_solve", 0.0) + time.perf_counter() - t0
            u1 = u + d
            G1, Gd1 = T("k_G", lambda: self.Geval(u1, F))
            g1 = nrm(G1)
            chk("u^%d" % (k + 1), u1, True)
            chk("residual G(u^%d)" % (k + 1), G1)
            if bool(_isfin(G1)):
                e2, fl, _ = T("e_est2", lambda: est(Gd1), diag=not s2)
            else:
                e2, fl = None, None
            st0, kind0, thr0 = s0.update(g1)
            thr1 = 2e-2 * g0
            thr2 = max(0.1 * e2, fl) if e2 is not None else None
            Gn.append(g1)
            dn = nrm(d)
            outer.append({"k": k + 1, "fgmres_its": orec.get("its"), "fgmres_status": orec.get("status"),
                          "fgmres_true_final": orec.get("true_final_residual"),
                          "n_A": orec.get("n_operator_applications"), "n_Minv": orec.get("n_precond_applications"),
                          "A_s": tA[0] - tA0, "Minv_s": tM[0] - tM0, "cg_its": mh.log[ml0:],
                          "G_norm": g1, "G_over_G0": g1 / g0 if g0 > 0 else None,
                          "ratio": g1 / Gn[-2] if Gn[-2] > 0 else None, "delta_norm": dn, "delta_zero": dn == 0.0,
                          "e_est2": e2, "S2_floor": fl, "thr_S0": thr0, "thr_S1": thr1, "thr_S2": thr2,
                          "S0_floor": s0.floor, "phys_u_k": _phys_from(pdiag, "u^%d" % (k + 1)),
                          "would_stop": {"S0": bool(st0), "S1": bool(np.isfinite(g1) and g1 <= thr1),
                                         "S2": bool(thr2 is not None and np.isfinite(g1) and g1 <= thr2)}})
            u, Gk, Gd = u1, G1, Gd1
            if not bool(_isfin(u1)) or not np.isfinite(g1) or nonfin[0] is not None:
                status, fired = "nonfinite", "nonfinite"
                break
            if arm == "S0" and st0:
                status, fired = "ok", kind0
                break
            if arm == "S1" and g1 <= thr1:
                status, fired = "ok", "S1_2e-2*G0"
                break
            if arm == "S2" and thr2 is not None and g1 <= thr2:
                status, fired = "ok", "S2_max(0.1*e_est2,floor)"
                break
            if arm == "T9" and g1 <= 1e-9 * g0:
                status, fired = "ok", "T9_1e-9*G0"
                break
        if bool(_isfin(u)):
            chk("u_{n+1}", u, True)
        t_step = sum(tm.values())
        info = {"status": status, "stop_fired": fired, "arm": arm, "m_outer": len(outer), "outer_cap": cap,
                "G0": g0, "G_norms": Gn, "G_final_over_G0": (Gn[-1] / g0) if (g0 > 0 and np.isfinite(g0)) else None,
                "outer": outer, "e_est2_u0": e2_0, "S2_floor_u0": fl_0, "e_est2_kind": ekind,
                "dist_uP": nrm(u - uP) if bool(_isfin(u)) else None, "phase_diag": pdiag,
                "first_nonfinite": nonfin[0], "first_nonfinite_krylov": kry.get("first"),
                "first_nonfinite_any": next((dict(x.get("first_nonfinite") or {}, phase=x["phase"]) for x in pdiag
                                             if x.get("finite") is False), None),
                "phases_s": tm, "diag_phases_s": tmd, "t_step_s": t_step,
                "cost_split_s": {"predictor": tm.get("a_history", 0.0) + tm.get("b_predictor", 0.0),
                                 "residual": tm.get("c_F", 0.0) + tm.get("h_G0", 0.0) + tm.get("k_G", 0.0)
                                 + tm.get("e_hist", 0.0) + tm.get("e_est2", 0.0),
                                 "inner": tm.get("i_solve", 0.0), "setup": tm.get("g_build", 0.0)},
                "n_f": self.nf, "n_L": L.n, "n_A": nA[0], "n_Minv": nM[0], "A_s": tA[0], "Minv_s": tM[0],
                "fgmres_its_total": sum((o["fgmres_its"] or 0) for o in outer),
                "cg_its_total": sum(int(x[0]) for app in mh.log for x in app), "norm_scales": nrm.scales,
                "pred": pinfo, "phys_uP": _phys_from(pdiag, "u^P"), "phys_u_next": _phys_from(pdiag, "u_{n+1}")}
        info.update(cap_flags(info, c, s0))
        info["n_Lk"] = lk_count(mh, pinfo)
        info["chord_refresh"] = refresh
        info["n_refresh"] = self.n_refresh
        info["prec_heat"] = c.get("prec_heat", "cg1e-3")
        info["n_L_exact_prec"] = int(getattr(mh, "n_Lx", 0))         # exact-L products inside M (6c), counted as L
        info["n_L"] = info["n_L"] + info["n_L_exact_prec"]
        return u, Gd["fu"], Gd["Jfu"], info
