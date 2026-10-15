"""X4 '+admguard' (scheme lane, 2026-10-15): admissibility guard on the Newton initial guess.  OFF by default: the
versioned runner E31/code/e31_run_x4g.py imports this module ONLY when an entry id carries '+admguard' (ids without it
never import it; e31_run_x4g.py differs from e31_run_x3.py only in its header, the token, one install block and one
additive row key -- build_runner_x4g.py).

The ONE change.  The step's predictor returns u^P (the SBDF2 exact-L solve, the implicit-Euler ramp predictor, the X4
P10 Hermite predictor '+hpred', or u^P = u_n on the hot bump, E16 arm ii).  Before the pass-0 residual G(u^P):
  * u^P admissible  -> returned unchanged (the SAME array object: no arithmetic of the step is touched);
  * u^P inadmissible -> u^0 = u_n + theta (u^P - u_n), theta = the largest admissible value found by bisection on
    (0, 1] (60 halvings; entries of u^P - u_n that are not finite are set to 0 first).  This is the E35 R3 rule
    (E35_robustness_cost_arms/code/e35_arms.py bisect_theta / install_pred_wrapper), re-implemented here so the
    deployed runner does not import another study's code; tests/x4_admguard_unit.py checks theta against e35_arms.
'Admissible' = the E16 positivity predicate the hot-bump records already use (e16_gpu.pos_ok): every conserved component
finite and rho > 0, p > 0, T = p / (rho R) > 0 in every cell -- so kappa = kappa0 T^3 > 0.  u_n (the accepted state) must
be admissible (asserted when the guard fires).
Why theta and not a fixed fallback order (Hermite -> SBDF2 -> u_n):  {rho > 0, p > 0} is convex in the conserved
variables (rho e = E - |m|^2 / (2 rho) is jointly concave for rho > 0: |m|^2 / rho is the perspective of a convex
function), so along the segment from the admissible u_n the admissible thetas form ONE interval [0, theta*), theta* > 0
(open set); bisection converges to theta* with no f and no tangent; theta -> 0 is exactly the u_n fallback (u_n + 0 du ==
u_n bitwise), so the order-based rule's last resort is contained; and it keeps the predictor's direction instead of
discarding it, while a second predictor would cost a new solve (SBDF2: one FGMRES with the heat block).
Cost: one fused reduction per step when silent; <= 1 + 60 + 1 when it fires; the time goes to st.t_diag (subtracted
from the recorded step wall like the E16 diagnostics).  Records: per step rec['admguard'] (KEEP_RAMP gets the key, so
ramp / Hermite / HEM-S start steps carry it too); the row key 'x4g' (install info + process counters, warm-ups incl.).
Pure python at import (no jax, no numpy at import)."""
import time

ADMG = {"on": False, "installed": False, "halvings": 60, "n_checked": 0, "n_fired": 0, "thetas": []}
RULE = ("admissibility guard on the Newton initial guess: if u^P is not admissible (finite; rho, p, T > 0 in every "
        "cell = e16_gpu.pos_ok), u^0 = u_n + theta (u^P - u_n), theta the largest admissible (bisection, 60 halvings, "
        "non-finite entries of u^P - u_n masked to 0); else u^P unchanged (same object)")


def bisect_theta(admissible, halvings=60):
    """The largest theta in (0, 1] with admissible(theta) True, given admissible(0) True and admissible(1) False;
    returns (lo, hi) = the last admissible bracket end (always admissible) and the first inadmissible one.  Same rule,
    same statements as e35_arms.bisect_theta (unit test asserts equal output)."""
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


def guard(un, uP, ok, xp, halvings=60):
    """Pure core, backend xp (numpy or jax.numpy); ok(u) -> bool is the admissibility predicate.
    Returns (u0, rec).  Silent: u0 is uP itself (identity of object)."""
    if ok(uP):
        return uP, {"fired": False}
    assert ok(un), "admguard: u_n itself is not admissible"
    du = uP - un
    nbad = int(xp.sum(~xp.isfinite(du)))
    if nbad:
        du = xp.where(xp.isfinite(du), du, 0.0)
    th, hi = bisect_theta(lambda t: ok(un + t * du), halvings)
    u0 = un + th * du
    assert ok(u0), ("admguard: the returned guess is not admissible", th)
    return u0, {"fired": True, "theta": th, "theta_bracket_hi": hi, "nonfinite_masked": nbad,
                "theta_is_zero_u_n_fallback": th == 0.0}


def _brief(p):
    """The scalar part of an e16_gpu.pos_info record (min rho / p / T, where positivity is lost)."""
    if p is None:
        return None
    return {k: p.get(k) for k in ("finite", "positive", "min_rho", "min_p", "min_T", "lost")}


def install(R31):
    """Outermost wrapper of StepR's predictor (F.R.S8.pred_exactL_pc), installed after the ramp predictor and after
    +hpred, so it sees the guess the step will actually use, whatever produced it.  Also wraps R31.post_step (adds
    rec['admguard']) and appends 'admguard' to R31.KEEP_RAMP.  Idempotent."""
    F, Z = R31.F, R31.Z
    S8m = F.R.S8
    ADMG["on"] = True
    if getattr(S8m.pred_exactL_pc, "_x4_admguard", False):
        return {"installed": "already", "rule": RULE}
    orig = S8m.pred_exactL_pc

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        uP, info, b = orig(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
        if not ADMG["on"]:
            return uP, info, b
        st = F.CUR["st"]
        gas = st.e16_gas if hasattr(st, "e16_gas") else (ops.sc.g, ops.sc.R)
        t1 = time.perf_counter()
        u0, rec = guard(un, uP, lambda u: Z.G.pos_ok(u, gas), Z.jnp, ADMG["halvings"])
        ADMG["n_checked"] += 1
        rec["source"] = (info or {}).get("e31_predictor") or (info or {}).get("kind_detail") or "SBDF2 exact-L (E8)"
        if rec["fired"]:
            ADMG["n_fired"] += 1
            ADMG["thetas"].append(rec["theta"])
            rec["raw"] = _brief(Z.G.pos_info(uP, gas))
            rec["guarded"] = _brief(Z.G.pos_info(u0, gas))
            nrm = Z.S6.Norm(un)
            rec["dist_u0_un_over_dist_raw"] = None
            if rec["nonfinite_masked"] == 0:
                dr = nrm(uP - un)
                rec["dist_u0_un_over_dist_raw"] = (nrm(u0 - un) / dr) if dr > 0 else None
            if hasattr(st, "_e16_pass"):                # hot-bump class: the E16 records follow the guess used
                st._e16_u = u0
                st._e16_pred = Z.G.pos_info(u0, gas)
                rec["e16_pos_u0_is"] = "the guarded guess (raw predictor output under admguard.raw)"
            info = dict(info or {}, x4_admguard=rec)
            R31.log("ADMGUARD fired: theta %.6g (bracket hi %.6g), raw min p %s min T %s -> min p %s min T %s; source %s"
                    % (rec["theta"], rec["theta_bracket_hi"], rec["raw"].get("min_p"), rec["raw"].get("min_T"),
                       rec["guarded"].get("min_p"), rec["guarded"].get("min_T"), rec["source"]))
        rec["t_s"] = time.perf_counter() - t1
        if st is not None:
            st._x4g = rec
            if hasattr(st, "t_diag"):
                st.t_diag += rec["t_s"]
        return u0, info, b
    pred._x4_admguard = True
    S8m.pred_exactL_pc = pred

    orig_post = R31.post_step

    def post_step(S, st, rec, fam, ramp=False):
        out = orig_post(S, st, rec, fam, ramp)
        g = getattr(st, "_x4g", None)
        rec["admguard"] = g if g is not None else {"fired": False, "checked": False}
        return out
    R31.post_step = post_step
    if "admguard" not in R31.KEEP_RAMP:
        R31.KEEP_RAMP = tuple(R31.KEEP_RAMP) + ("admguard",)
    ADMG["installed"] = True
    return {"installed": True, "rule": RULE, "halvings": ADMG["halvings"]}


def summary(info):
    """Row key 'x4g' (counters include the untimed warm-up steps)."""
    th = ADMG["thetas"]
    return dict(info or {}, n_checked_incl_warmups=ADMG["n_checked"], n_fired_incl_warmups=ADMG["n_fired"],
                theta_min=min(th) if th else None, theta_max=max(th) if th else None)
