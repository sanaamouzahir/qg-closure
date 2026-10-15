"""X4 '+posdamp' (scheme lane, 2026-10-15): positivity-damped Newton update with a margin.  OFF by default: the
versioned runner E31/code/e31_run_x4g.py imports this module ONLY when an entry id carries '+posdamp'
(build_runner_x4g.py; ids without the token never import it).

The ONE change.  At every Newton pass k of every step (march, ramp, Hermite, HEM-S), the solver's correction delta_k is
replaced by theta_k delta_k before StepR forms u_{k+1} = u_k + d:
    theta_k = 1                      if u_k + delta_k is admissible WITH MARGIN (one check; the common case);
    theta_k = largest theta in (0,1] with u_k + theta delta_k admissible with margin (bisection, 60 halvings), else.
Admissible with margin (reference = the step's Newton start u^0, i.e. the guess the predictor returned):
    every component finite,  min rho >= eta * min rho(u^0),  min T >= eta * min T(u^0),   eta = 0.1,
    T = p / (rho R) as in e16_gpu.pos_info.  Then p = rho R T >= eta^2 R min rho(u^0) min T(u^0) > 0 and
    kappa = kappa0 T^3 >= eta^3 kappa(min T(u^0)) > 0: strictly inside, never at the edge.
Why this margin (and not min T >= eta T_min(u_k)):
  * the edge caveat of the plain largest-admissible theta (+admguard U2: guarded min p 1.5e-19, T ~ 0, kappa ~ 0)
    is removed: the floor is a fixed positive number for the whole step;
  * reference u^0, not u_k: a per-pass reference ratchets (floor eta^k after k passes; 1e-10 after the 10-pass cap),
    the fixed one does not; u^0 itself satisfies the margin (eta < 1) and so does every damped iterate, so theta = 0 is
    always feasible and, the margin set being convex in the conserved variables ({rho >= a} is a half-space; T >= b is
    p - b R rho >= 0 with p concave in (rho, m, E)), the feasible thetas form ONE interval [0, theta*]: bisection is exact;
  * eta = 0.1: on the hot bump u^0 = u_n and min T(u_n) = 0.393 is the background (the floor of a conduction-dominated
    flow: diffusion does not lower the minimum; adiabatic acoustics moves it by O(1%) at most), so 0.1 never binds on a
    legitimate iterate, while the recorded failures dive to T = -1.3 ... -10.6 (passes 3-10): the rule binds only on the
    overshoot.  A value closer to 1 would damp legitimate cooling of cells above the minimum; closer to 0 brings back the
    edge.  Margins on rho and T (not p) because kappa depends on T and the sound speed on T, and rho > 0 with T > 0
    implies p > 0.
The damped linear residual handed back is (1 - theta) b + theta r (the exact linear residual of theta delta, as E16
arm iii), the stored products dh1 / dh2 are scaled by theta.  E31 runs item 2 OFF (true residual at every pass), so the
damping is not undone by a linear-residual pass (the E16 arm-iii mechanism).  Cost: no f, no tangent; one fused
reduction per pass when silent, <= 62 when it fires; time into st.t_diag.
theta = 0 (no admissible theta above 2^-60) leaves u_k unchanged; the stop rule then fails the step (stall / floor),
recorded as 'theta_zero'.
Records: rec['posdamp'] = {eta, ref (min rho, min T of u^0, floors), passes: [{pass, theta, theta_bracket_hi, fired,
min_rho_after, min_T_after}], n_fired, theta_min}; KEEP_RAMP gets the key; row key 'x4pd'.
Pure python at import (no jax, no numpy at import)."""
import time

PD = {"on": False, "installed": False, "eta": 0.1, "halvings": 60, "n_pass": 0, "n_fired": 0, "theta_min": None}
RULE = ("positivity-damped Newton update: u_{k+1} = u_k + theta_k delta_k, theta_k = 1 if admissible with margin, else "
        "the largest theta in (0, 1] (bisection, 60 halvings) with every component finite, min rho >= eta min rho(u^0), "
        "min T >= eta min T(u^0), eta = 0.1, u^0 = the step's Newton start; linear residual (1-theta) b + theta r")


def bisect_theta(admissible, halvings=60):
    """Largest theta in (0, 1] with admissible(theta), given admissible(0) and not admissible(1) (= E35 R3 rule)."""
    lo, hi = 0.0, 1.0
    for _ in range(int(halvings)):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if admissible(mid):
            lo = mid
        else:
            hi = mid
    return lo, hi


def choose_theta(ok, halvings=60):
    """Pure core.  ok(theta) -> bool (admissible with margin at u_k + (theta dS)/w).  Returns (theta, rec)."""
    if ok(1.0):
        return 1.0, {"fired": False, "theta": 1.0}
    if not ok(0.0):                                   # u_k outside the margin: cannot happen after a damped pass
        return 1.0, {"fired": False, "theta": 1.0, "skipped": "u_k not inside the margin (reference violated)"}
    th, hi = bisect_theta(ok, halvings)
    return th, {"fired": True, "theta": th, "theta_bracket_hi": hi, "theta_zero": th == 0.0}


def damp_out(theta, b, out):
    """Scale a GCRO.solve output (delta, r, dh1, dh2, rec) to theta * delta (exact linear residual of the damped
    update: (1 - theta) b + theta r).  theta == 1 returns `out` itself (no arithmetic)."""
    if theta == 1.0:
        return out
    delta, r, dh1, dh2, rec = out
    delta = theta * delta
    r = (1.0 - theta) * b + theta * r
    dh1 = None if dh1 is None else theta * dh1
    dh2 = None if dh2 is None else theta * dh2
    rec = dict(rec)
    rec["posdamp_theta"] = theta
    return delta, r, dh1, dh2, rec


def mins_fn(xp, g, Rg):
    def mins(u):
        rho = u[0]
        p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        T = p / (rho * Rg)
        fin = xp.all(xp.isfinite(u)) & xp.all(xp.isfinite(T))
        return xp.min(rho), xp.min(T), fin
    return mins


def install(R31):
    """(i) outermost predictor wrapper: stores u^0 and the margin floors on the step object; (ii) R.GCRO -> subclass
    whose solve damps (innermost of the per-step GCRO wrappers: E15's d-recorder and E16's positivity recorder see the
    damped correction); (iii) post_step adds rec['posdamp']; KEEP_RAMP gets the key.  Idempotent."""
    F, Z = R31.F, R31.Z
    R = F.R
    S8m = R.S8
    PD["on"] = True
    if getattr(R.GCRO, "_x4_posdamp", False):
        return {"installed": "already", "rule": RULE}
    jnp = Z.jnp
    if getattr(jnp, "__name__", "") == "numpy":          # unit tests (fake runner on numpy): no jit
        jit = (lambda f: f)
    else:
        import jax
        jit = jax.jit
    J = {}

    def kern(g, Rg):
        key = (float(g), float(Rg))
        if key not in J:
            mins = mins_fn(jnp, *key)

            def cand_ok(u, dS, w, th, rf, tf):
                rmin, tmin, fin = mins(u + (th * dS) / w)
                return fin & (rmin >= rf) & (tmin >= tf)
            J[key] = (jit(mins), jit(cand_ok))
        return J[key]

    origp = S8m.pred_exactL_pc

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        uP, info, b = origp(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
        st = F.CUR["st"]
        if PD["on"] and st is not None:
            t1 = time.perf_counter()
            g, Rg = ops.sc.g, ops.sc.R
            mins, _ = kern(g, Rg)
            rmin, tmin, fin = (x for x in mins(uP))
            rmin, tmin, fin = float(rmin), float(tmin), bool(fin)
            ref = {"min_rho_u0": rmin, "min_T_u0": tmin, "eta": PD["eta"],
                   "rho_floor": PD["eta"] * rmin, "T_floor": PD["eta"] * tmin}
            st._pd = {"u": uP, "gas": (g, Rg), "ref": ref, "active": fin and rmin > 0.0 and tmin > 0.0, "passes": []}
            if not st._pd["active"]:
                ref["inactive"] = "Newton start not admissible: no damping in this step"
            if hasattr(st, "t_diag"):
                st.t_diag += time.perf_counter() - t1
        return uP, info, b
    pred._x4_posdamp = True
    S8m.pred_exactL_pc = pred

    base = R.GCRO

    class GCROPosDamp(base):
        _x4_posdamp = True

        def solve(self, b, kept):
            out = base.solve(self, b, kept)
            st = F.CUR["st"]
            P = getattr(st, "_pd", None) if st is not None else None
            if not PD["on"] or P is None:
                return out
            t1 = time.perf_counter()
            w = st.norm.w
            u, dS = P["u"], out[0]
            k = len(P["passes"]) + 1
            if P["active"] and out[4].get("status") != "nonfinite":
                _, cok = kern(*P["gas"])
                rf, tf = P["ref"]["rho_floor"], P["ref"]["T_floor"]
                th, rec = choose_theta(lambda t: bool(cok(u, dS, w, t, rf, tf)), PD["halvings"])
            else:
                th, rec = 1.0, {"fired": False, "theta": 1.0, "skipped": "inactive or non-finite solve"}
            out = damp_out(th, b, out)
            unew = u + out[0] / w                              # = StepR's u + d (same expression)
            P["u"] = unew
            mins, _ = kern(*P["gas"])
            rmin, tmin, fin = mins(unew)
            rec.update({"pass": k, "min_rho_after": float(rmin), "min_T_after": float(tmin), "finite_after": bool(fin)})
            P["passes"].append(rec)
            PD["n_pass"] += 1
            if rec["fired"]:
                PD["n_fired"] += 1
                PD["theta_min"] = th if PD["theta_min"] is None else min(PD["theta_min"], th)
                R31.log("POSDAMP pass %d: theta %.6g (bracket hi %.6g) -> min rho %.4g min T %.4g (floors %.4g / %.4g)"
                        % (k, th, rec["theta_bracket_hi"], rec["min_rho_after"], rec["min_T_after"],
                           P["ref"]["rho_floor"], P["ref"]["T_floor"]))
            if hasattr(st, "t_diag"):
                st.t_diag += time.perf_counter() - t1
            return out
    R.GCRO = GCROPosDamp

    orig_post = R31.post_step

    def post_step(S, st, rec, fam, ramp=False):
        out = orig_post(S, st, rec, fam, ramp)
        P = getattr(st, "_pd", None)
        if P is None:
            rec["posdamp"] = {"checked": False}
        else:
            ths = [x["theta"] for x in P["passes"]]
            rec["posdamp"] = {"eta": PD["eta"], "ref": P["ref"], "passes": P["passes"],
                              "n_fired": sum(1 for x in P["passes"] if x["fired"]),
                              "theta_min": min(ths) if ths else None,
                              "theta_zero": any(x.get("theta_zero") for x in P["passes"])}
        return out
    R31.post_step = post_step
    if "posdamp" not in R31.KEEP_RAMP:
        R31.KEEP_RAMP = tuple(R31.KEEP_RAMP) + ("posdamp",)
    PD["installed"] = True
    return {"installed": True, "rule": RULE, "eta": PD["eta"], "halvings": PD["halvings"]}


def summary(info):
    """Row key 'x4pd' (counters include the untimed warm-up steps)."""
    return dict(info or {}, n_pass_incl_warmups=PD["n_pass"], n_fired_incl_warmups=PD["n_fired"],
                theta_min=PD["theta_min"])
