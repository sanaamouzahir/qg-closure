"""VERSIONED COPY x4s_eform_v2.py (built by X4_hem_novelty/scheme/code/build_runner_x4e2.py, 2026-10-16):
x4s_eform.py@3de260d5 + the token +wfacc = the +wform record at the ACCEPTED iterate of each MARCH step only (one
measurement per step instead of one per counted residual, none on ramp steps).  Imported only by e31_run_x4e2.py.
Differs from x4s_eform.py@3de260d5 ONLY in the places marked "[v2]".
"""
"""X4 E-form audit switches (Sanaa 2026-10-15 ~18:30), imported by the versioned runner e31_run_x4e.py ONLY when a token
is present.  Both OFF by default; each is ONE change.  Pure python at import (jax used only inside the hooks).

+wform  RECORD ONLY (the trajectory is not changed): at every true residual the step evaluates (StepR.geval_cat, the
        residual the stop rule and the guard see, E-form, Horner, e8_formulas.Lhs8 / F8), this hook also forms the TRUE
        W-form residual by an independent code path (L008):
            G_W = u - sum_j (I - X/p_j)^-1 b_j,
            b_j = c^P_j u_n + dt c^0_j N_n + dt c^-1_j N_{n-1} + dt c^1_j N(u) + dt^2 c^d_j Ndot(u),
            c^w_j = EW(p_j) / prod_{i != j} (1 - p_j/p_i)        (partial fractions of every W = EW/E; conjugate pair -> 2 Re)
        X = dt L with L the step's own exact heat JVP (a SEPARATE Lop object at the step's L point, its own counter);
        N(u), Ndot(u) = the pieces of the stop rule's own evaluation (Gd['N'], Gd['Nd']); N_n, N_{n-1} re-formed with
        the same L as StepR does.  Each shifted solve (I - X/p) y = b: rows 0-3 identity, energy row by right-
        preconditioned GMRES on the EXACT operator (frozen-kappa factor solve of the step's own heat preconditioner as
        the preconditioner, tau 1e-8), stop on the TRUE shifted residual <= 1e-11 (reported per solve).
        Recorded per evaluation (rec['wform']['evals']): |G_E| (production norm; equals the stop rule's number),
        |G_W|, |G_W| / |u|, both per row group (rho+m rows 0-3 / energy row 4), and the cross-path identity
        |G_E + E(X) G_W| / |G_E| (production sign Gc = F - Lhs = -E(X) G_W): ~1e-12 if the E-form residual is computed
        accurately, O(1) if the E-form value is at its Horner rounding floor.  The production heat counters (n_real,
        real_its, ...) and tau of the borrowed preconditioner instance are restored after every use; the work is timed
        into st.t_diag (subtracted from the step wall by e15_gpu.run_step); no f, no production L counted.
+lpred  ONE scheme change: the splitting operator L (x = dt L in every weight, N = f - L u, the history N_n, N_{n-1},
        the chord's L term, and the heat preconditioner built with it) is evaluated at the Hermite predictor u^P
        (+hpred, required) instead of at u_n.  The predictor itself is computed first, exactly as +hpred computes it
        (L at u_n), then L moves: the step's Lop point <- u^P (CacheL cache cleared), the heat preconditioner is built at
        u^P, and the cached u^P (with its predictor CG counts) is returned to StepR.run.  The chord tangent J stays at
        u_n (A = E - dt EW_{n+1}(J_n - L_P) - ...: still the exact derivative of G for the constant splitting L_P).
        Cost of the move: the history products L u_n, L u_{n-1} are formed twice (once at u_n for the predictor, once at
        u^P), counted in n_L.  Steps without +hpred's predictor (Hermite / HEMS start steps) run unchanged and say so.
"""
import sys
import time

WF = {"on": False, "evals": [], "cap": None, "tol": 1e-11, "maxit": 300, "m": 20, "tau_pc": 1e-8, "set": None}
LP = {"on": False, "applied": 0, "skipped": 0, "steps": []}
TOKENS = ("wform", "wfacc", "lpred")                   # [v2] +wfacc


def _poly(c, x):
    return sum(complex(ci) * x ** k for k, ci in enumerate(c))


def residues(nums, poles):
    """{name: [c_j per pole]} for the proper rational functions num/E (E monic at 0: E = prod (1 - x/p_j))."""
    out = {}
    for nm, num in nums.items():
        out[nm] = [_poly(num, p) / _prod([1.0 - p / q for q in poles if q != p]) for p in poles]
    return out


def _prod(xs):
    r = 1.0 + 0.0j
    for x in xs:
        r *= x
    return r


def check_residues(E, nums, poles, xs=(-0.5, -10.0, -1000.0)):
    """Pure check (laptop): sum_j c_j / (1 - x/p_j) == num(x) / E(x) and E(p_j) == 0 (two independent evaluations)."""
    cs = residues(nums, poles)
    worst = max(abs(_poly(E, p)) for p in poles)
    rel = 0.0
    for nm, num in nums.items():
        for x in xs:
            a = sum(c / (1.0 - x / p) for c, p in zip(cs[nm], poles))
            b = _poly(num, x) / _poly(E, x)
            rel = max(rel, abs(a - b) / abs(b))
    return {"max_abs_E_at_poles": worst, "pf_vs_ratio_max_rel": rel}


def install(R31, opts):
    info = {}
    assert not ("wform" in opts and "wfacc" in opts), ("+wform and +wfacc are exclusive", opts)   # [v2]
    if "wform" in opts or "wfacc" in opts:
        info["wform"] = _install_wform(R31, accepted_only=("wfacc" in opts))           # [v2]
    if "lpred" in opts:
        assert "hpred" in opts, "+lpred evaluates L at the Hermite predictor: it needs +hpred"
        info["lpred"] = _install_lpred(R31)
    return info


# ================================================================================================== +wform
def _install_wform(R31, accepted_only=False):            # [v2] accepted_only = +wfacc
    F, O = R31.F, R31.O
    R = F.R
    W8 = R.W8
    d, poles = O.load_set(O.CUR["set"])
    names = {"P": "PCO", "W0": "WN", "Wm1": "WNM1", "W1": "WNP1", "Wd": "WD"}
    E = [float(x) for x in d["E"]]
    assert tuple(E) == tuple(W8.ECO), "+wform: the installed E is not the set's"
    nums = {k: [float(x) for x in getattr(W8, a)] for k, a in names.items()}
    for k, a in (("P", "P"), ("W0", "Wn"), ("Wm1", "Wnm1"), ("W1", "Wnp1"), ("Wd", "Wd")):
        assert len(nums[k]) <= len(E) - 1 or all(x == 0.0 for x in nums[k][len(E) - 1:]), ("+wform: improper", k)
    pl = [complex(p) for p in poles]
    reals = [p for p in pl if p.imag == 0.0]
    ups = [p for p in pl if p.imag > 0.0]
    cs = residues(nums, pl)
    WF.update(on=True, acc=bool(accepted_only), last=None, set=O.CUR["set"],   # [v2] acc, last
              E=E, nums=nums, poles=pl, use=reals + ups, cs=cs,
              check=check_residues(E, nums, pl))
    assert WF["check"]["pf_vs_ratio_max_rel"] < 1e-8, WF["check"]
    base_geval = R.StepR.geval_cat

    def geval_cat(self, u, Fv):
        out = base_geval(self, u, Fv)
        if WF["on"] and WF.get("acc"):                 # [v2] +wfacc: keep a reference only (measured in post_step)
            WF["last"] = (self, u, Fv, out)
        elif WF["on"]:
            t1 = time.perf_counter()
            try:
                WF["evals"].append(_measure(R31, self, u, Fv, out))
            except Exception as ex:                       # noqa: BLE001  fail-soft: never fail a production cell
                WF["evals"].append({"k": len(WF["evals"]), "unavailable": "%s: %s" % (type(ex).__name__, str(ex)[:300])})
            self.t_diag = getattr(self, "t_diag", 0.0) + time.perf_counter() - t1
        return out
    R.StepR.geval_cat = geval_cat
    orig_one, orig_post = R31.run_one_step, R31.post_step

    def run_one_step(S, cx, hist, dt, mem, e_hist, j, M):
        WF["evals"] = []
        WF["last"] = None                                  # [v2]
        WF["cap"] = S.get("cap")
        return orig_one(S, cx, hist, dt, mem, e_hist, j, M)

    def post_step(S, st, rec, fam, ramp=False):
        out = orig_post(S, st, rec, fam, ramp)
        if WF.get("acc"):                              # [v2] +wfacc: march steps only, the last counted residual
            last, WF["last"] = WF["last"], None
            if ramp:
                return out
            t1 = time.perf_counter()
            if last is None:
                ev = {"k": 0, "unavailable": "no counted residual evaluation in this step"}
            else:
                try:
                    ev = _measure(R31, last[0], last[1], last[2], last[3])
                except Exception as ex:                   # noqa: BLE001  fail-soft: never fail a production cell
                    ev = {"k": 0, "unavailable": "%s: %s" % (type(ex).__name__, str(ex)[:300])}
            gl = (rec.get("G_norms_true") or [None])[-1]
            rec["wform"] = {"mode": "wfacc: accepted (last counted) iterate of each march step", "evals": [ev],
                            "at_last_eval": {k: ev.get(k) for k in ("G_E", "G_W", "G_W_over_u", "identity_rel",
                                                                    "solve_rel_max")},
                            "stop_fired": rec.get("stop_fired"),
                            "G_E_equals_stop_rule_last": (ev.get("G_E") == gl) if gl is not None else None,
                            "s_hat_final": rec.get("s_hat_final"), "e_raw_final": rec.get("e_raw_final"),
                            "t_wform_s": time.perf_counter() - t1}
            return out
        ev = list(WF["evals"])
        last = ev[-1] if ev else {}
        rec["wform"] = {"evals": ev, "at_last_eval": {k: last.get(k) for k in (
            "G_E", "G_W", "G_W_over_u", "identity_rel", "solve_rel_max")},
            "stop_fired": rec.get("stop_fired")}
        WF["evals"] = []
        return out
    R31.run_one_step, R31.post_step = run_one_step, post_step
    if not accepted_only and "wform" not in R31.KEEP_RAMP:   # [v2] +wfacc records nothing on ramp steps
        R31.KEEP_RAMP = tuple(R31.KEEP_RAMP) + ("wform",)
    return {"mode": ("wfacc (accepted iterate, march steps)" if accepted_only else "wform (every true residual)"),  # [v2]
            "set": WF["set"], "poles": [[p.real, p.imag] for p in pl], "residue_check": WF["check"],
            "residues": {k: [[c.real, c.imag] for c in v] for k, v in cs.items()},
            "solve": {"tol_true": WF["tol"], "gmres_m": WF["m"], "maxit": WF["maxit"], "pc": "frozen-kappa factor of the "
                      "step's heat preconditioner, tau %g" % WF["tau_pc"]}}


def _borrow(mh):
    keys = ("n_real", "n_cplx", "real_its", "cplx_its", "n_Lx", "tau")
    return {k: getattr(mh, k) for k in keys if hasattr(mh, k)}


def _measure(R31, st, u, Fv, out):
    import jax.numpy as jnp
    R = R31.F.R
    G, Gd = out
    nrm = st.norm
    w = nrm.w
    dt = st.dt
    pt = getattr(st.L, "inner", st.L).un                   # the step's L point (u_n; u^P under +lpred)
    Ld = R.Lop(st.ops, pt, "exact")                        # separate object: production counters untouched
    mh = (WF["cap"] or {}).get("mh")
    assert mh is not None and hasattr(mh, "fr"), "+wform: no Route-2 heat preconditioner instance for this step"
    saved = _borrow(mh)
    mh.tau = WF["tau_pc"]
    srec = []
    x3 = sys.modules.get("x3_heatpc")                      # +pslog / X3 per-solve buffers: diagnostic solves not logged
    x3_active = x3.STEP.get("active") if x3 is not None else None
    if x3 is not None:
        x3.STEP["active"] = False

    def n4(v):
        return float(jnp.sqrt(jnp.sum(jnp.abs(w[4] * v) ** 2)))

    def Lc4(v):                                            # energy row of L v (complex: L Re + i L Im)
        if jnp.iscomplexobj(v):
            return Ld(jnp.real(v))[4] + 1j * Ld(jnp.imag(v))[4]
        return Ld(v)[4]

    def fac(p):
        s = 1.0 / p
        for c, dS, s_ in mh.fr:
            if abs(s_ - s) <= 1e-14 * abs(s):
                return c, dS
        for c, dS, s_, A, cc, dSc, sc in mh.fp:
            if abs(s_ - s) <= 1e-14 * abs(s):
                return c, dS
        raise KeyError(p)

    def shifted(p, b):
        """(I - (dt/p) L) y = b: rows 0-3 y = b; energy row by right-preconditioned GMRES on the exact operator."""
        s = 1.0 / p
        cplx = p.imag != 0.0
        if cplx:
            b = b.astype(jnp.complex128)
        c, dS = fac(p)
        z0 = jnp.zeros_like(b)
        rhs = b[4] + s * dt * Lc4(b.at[4].set(0.0))
        A = lambda y4: y4 - s * dt * Lc4(z0.at[4].set(y4))                       # noqa: E731
        Mp = lambda r4: mh._solve(z0.at[4].set(r4), c, dS, [])[4]               # noqa: E731
        y4, its = _gmres(A, Mp, rhs, WF["tol"], WF["maxit"], WF["m"], n4)
        y = b.at[4].set(y4)
        r = b - y.at[4].set(y4 - s * dt * Lc4(y))                              # true full-vector residual
        rel = n4(r[4]) / max(n4(b[4]), 1e-300)
        srec.append({"pole": [p.real, p.imag], "its": its, "rel_true": rel})
        return y

    try:
        h = st.h
        Nn = h["fn"] - Ld(h["un"])
        Nn1 = h["fn1"] - Ld(h["un1"])
        acc = jnp.zeros_like(u)
        cs = WF["cs"]
        for j, p in enumerate(WF["poles"]):
            if p.imag < 0.0:
                continue
            cP, c0, cm, c1, cd = (cs[k][j] for k in ("P", "W0", "Wm1", "W1", "Wd"))
            if p.imag == 0.0:
                cP, c0, cm, c1, cd = (x.real for x in (cP, c0, cm, c1, cd))
            b = cP * h["un"] + dt * c0 * Nn + dt * cm * Nn1 + dt * c1 * Gd["N"] + dt ** 2 * cd * Gd["Nd"]
            y = shifted(p, b)
            acc = acc + (jnp.real(y) if p.imag == 0.0 else 2.0 * jnp.real(y))
        GW = u - acc
        EGW = R.FM.horner(Ld, dt, [R.FM._c(WF["E"], k) * GW for k in range(len(WF["E"]))]) if False else \
            _horner(Ld, dt, WF["E"], GW)
        gE, gW, un_ = float(nrm(G)), float(nrm(GW)), float(nrm(u))
        mask03 = jnp.zeros((5,) + (1,) * (u.ndim - 1)).at[jnp.arange(4)].set(1.0)
        rec = {"k": len(WF["evals"]), "G_E": gE, "G_W": gW, "u_norm": un_, "G_W_over_u": gW / un_ if un_ > 0 else None,
               "G_E_rows03": float(nrm(G * mask03)), "G_E_row4": float(nrm(G * (1.0 - mask03))),
               "G_W_rows03": float(nrm(GW * mask03)), "G_W_row4": float(nrm(GW * (1.0 - mask03))),
               "identity_rel": float(nrm(G + EGW)) / gE if gE > 0 else None,
               "solve_rel_max": max(x["rel_true"] for x in srec), "solves": srec,
               "L_point": "u_n" if pt is st.un else "moved (+lpred)"}
        return rec
    finally:
        for k, v in saved.items():
            setattr(mh, k, v)
        if x3 is not None:
            x3.STEP["active"] = x3_active


def _horner(L, dt, cs, v):
    """e8_formulas.horner with vecs = c_k v: sum_k c_k X^k v (len(cs) - 1 applications of L)."""
    acc = cs[-1] * v
    for c in cs[-2::-1]:
        acc = c * v + dt * L(acc)
    return acc


def _gmres(A, M, b, tol, maxit, m, n4):
    """Right-preconditioned restarted GMRES on energy-row arrays; stop on the TRUE residual (recomputed per cycle)."""
    import jax.numpy as jnp
    import numpy as np
    bn = n4(b)
    x = jnp.zeros_like(b)
    its = 0
    if bn == 0.0:
        return x, 0
    while its < maxit:
        r = b - A(x)
        rn = n4(r)
        if rn <= tol * bn:
            break
        V, Z = [r / rn], []
        H = np.zeros((m + 1, m), dtype=complex)
        g = np.zeros(m + 1, dtype=complex)
        g[0] = rn
        y = None
        for k in range(m):
            z = M(V[k])
            Z.append(z)
            wv = A(z)
            for i in range(k + 1):
                H[i, k] = complex(jnp.vdot(V[i], wv))
                wv = wv - H[i, k] * V[i]
            H[k + 1, k] = float(jnp.sqrt(jnp.sum(jnp.abs(wv) ** 2)))
            its += 1
            y = np.linalg.lstsq(H[:k + 2, :k + 1], g[:k + 2], rcond=None)[0]
            res = float(np.linalg.norm(g[:k + 2] - H[:k + 2, :k + 1] @ y))
            if H[k + 1, k] == 0.0 or res <= 0.3 * tol * bn or its >= maxit:
                break
            V.append(wv / H[k + 1, k])
        dxv = sum(complex(yi) * zi for yi, zi in zip(y, Z))
        x = x + (dxv if jnp.iscomplexobj(b) else jnp.real(dxv))
    return x, its


# ================================================================================================== +lpred
def _install_lpred(R31):
    F = R31.F
    R = F.R
    S8m = R.S8
    orig_setup = R31.step_setup

    def step_setup(cx, case, *a, **k):
        S = orig_setup(cx, case, *a, **k)
        cls = S["cls"]
        if not getattr(cls, "_x4_lpred", False):
            S["cls"] = _lpred_cls(R31, cls)
        return S
    R31.step_setup = step_setup
    orig_post = R31.post_step

    def post_step(S, st, rec, fam, ramp=False):
        out = orig_post(S, st, rec, fam, ramp)
        rec["lpred"] = getattr(st, "lpred_record", None)
        return out
    R31.post_step = post_step
    if "lpred" not in R31.KEEP_RAMP:
        R31.KEEP_RAMP = tuple(R31.KEEP_RAMP) + ("lpred",)
    LP.update(on=True)
    return {"installed": True, "what": "L (splitting, history N, chord L term, heat preconditioner) at the +hpred "
                                       "predictor; chord tangent at u_n"}


def _lpred_cls(R31, base):
    F = R31.F
    R = F.R
    S8m = R.S8

    class LPredStep(base):
        _x4_lpred = True

        def run(self, mem=None):
            hp = R31.HEMS.get("mod")
            active = hp is not None and hp.HP.get("on") and R31.HPRED["on"] and not R31.HERM["on"]
            if not active:
                LP["skipped"] += 1
                self.lpred_record = {"applied": False, "why": "no +hpred predictor on this step"}
                return super().run(mem)
            h, c, ops, dt = self.h, self.c, self.ops, self.dt
            L = self.L
            Nn, Nn1 = h["fn"] - L(h["un"]), h["fn1"] - L(h["un1"])        # predictor history at u_n (as +hpred)
            prev = F.CUR.get("st")
            F.CUR["st"] = self
            try:
                uP, pinfo, extra = S8m.pred_exactL_pc(ops, h["un"], h["un1"], Nn, Nn1, dt, float(c.get("tau_P", 1e-3)),
                                                      float(c.get("tau_cg_pred", 1e-3)))
            finally:
                F.CUR["st"] = prev
            inner = getattr(L, "inner", L)
            inner.un = uP                                                    # L moves to u^P
            if hasattr(L, "cache"):
                L.cache.clear()
            MH0 = R.MHeat
            pred0 = S8m.pred_exactL_pc

            class MHP(MH0):                                                  # heat preconditioner built at u^P
                def __init__(self, ops_, un_, dt_, tau_):
                    MH0.__init__(self, ops_, uP, dt_, tau_)
            MHP.arm = getattr(MH0, "arm", None)

            def pred_cached(*a, **k):
                return uP, dict(pinfo, lpred="cached +hpred predictor (L at u_n); L moved to u^P after it"), extra
            pred_cached._x4_hpred = True
            R.MHeat, S8m.pred_exactL_pc = MHP, pred_cached
            LP["applied"] += 1
            self.lpred_record = {"applied": True, "pred_cg_its": pinfo.get("pc_cg_its_total")}
            try:
                return super().run(mem)
            finally:
                R.MHeat, S8m.pred_exactL_pc = MH0, pred0
    LPredStep.__name__ = "LPred_" + base.__name__
    return LPredStep
