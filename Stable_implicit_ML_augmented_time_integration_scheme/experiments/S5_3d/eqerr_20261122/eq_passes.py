"""eq_passes.py -- the 22 Nov equal-error investigation's variants of ONE locked 3-D scheme instance (HERM lock6), installed
BESIDE the production code (no edit of rhem3.py / hermlocked.py; an instance attribute replaces sch._passes_v3 BEFORE
hermlocked.install wraps it, so the exit rule B 19 acts on every variant exactly as on HERM).

Variants (spec HERMES_autonomous_equal_error_spec_20261122.md):
  floor   F        C1: the floor eps_abs factor F (o['newton_tol'] of the full steps and floor_knobs['piece_floor'] of the
                   pieces; the lock's 3e-10 -> F).  The pass loop is rhem3's own.  The start ramp keeps 3e-10 (excluded
                   from the cost).
  oracle_c rho0    T1d: HERMES with an ORACLE in place of the net: c_k = (1 - rho0) e_k, e_k = u* - u_k - d_k, on every
                   gated pass.  Gate as in v2 (bn_config_v2 'gate'): full steps, k >= 2, 0.4 < q_gate <= 2.5 (q_gate = the
                   g7 secant of rhem3._v3_net); the deployed plain-Phi pre-test before the call (floor; theta from k >= 2);
                   stop and floor read |D_k| (v2 stop_full_reads 'D'), the rate test reads q_d (v2
                   rate_test_after_net_reads 'q_d').  Each call is charged as one net call (ledger key 'nn[oracle]', priced
                   by the case's measured net price, + the axpy of D = d + c), as a net would be.
  oracle_c_open rho0  the same with the gate fully open (k >= 1, any finite q_gate): the lever's ceiling without the gate
  oracle_u0 f      T1d: oracle initial guess u0 = u_P + (1 - 1/f)(u* - u_P) on every full-step attempt; L of pass 0 formed
                   at that u0 in place of u_P (the caller's L at u_P is charged as in HERM; the replacement is not charged:
                   equal charge); one net call charged per attempt ('nn[oracle_u0]').  Passes: rhem3's own loop.
  aa  m            C5: Anderson acceleration (type II, depth m, mixing 1; rhem3._aa_corr, the beat_ark3_night port) of the
                   Picard passes, no network.  Same stop rule: v3_decide (and the exit rule) on the plain residual |d_k|
                   and its rate q_d = |d_k| / |d_(k-1)|; a stop accepts u_k + d_k (the plain map's step); otherwise
                   u_(k+1) = u_k + d_k + c_k.  The dot products of the least-squares fit are charged as norms (the V2
                   ops convention prices them at 0, as HERM's own norms).
  shadow_id        identity test of the u* machinery: the oracle_c loop with rho0 = 1 (c = 0, never charged, D = d):
                   must reproduce HERM bit for bit (states, ledger, counters) -- the shadow solve leaves no trace.

u* (oracle variants): before each full-step attempt, an UNCHARGED shadow Picard solve from the attempt's initial iterate
(L re-formed at the iterate every pass, as v3) to |d| <= SHADOW_TOL (1 + |u|) (R8 tight tolerance 1e-12) within
SHADOW_CAP passes; stagnation above SHADOW_ACCEPT (1e-11 (1 + |u|)) or a rate > 1 on 3 consecutive passes -> u* None (the
oracle does not fire on that attempt: the step runs as HERM's).  Every record the shadow touches is restored (the
_exact_norm list of hermlocked.py plus Sd[0], L, Lpoint, the f-cache, the inexact tolerance).  Shadow statistics per
attempt in sch.eq_log.
"""
import copy
import math

from integrators.scheme import rhem3 as R3

SHADOW_TOL = 1.0e-12
SHADOW_ACCEPT = 1.0e-11
SHADOW_CAP = 80
GATE_V2 = dict(k_min=2, q_lower=0.4, q_upper=2.5)
GATE_OPEN = dict(k_min=1, q_lower=-math.inf, q_upper=math.inf)
KINDS = ("floor", "oracle_c", "oracle_c_open", "oracle_u0", "aa", "shadow_id")


def parse(variant):
    """'kind:value' -> (kind, float value); 'shadow_id' -> ('shadow_id', 1.0); 'herm' / '' -> (None, None)"""
    if variant in (None, "", "herm", "none"):
        return None, None
    if variant == "shadow_id":
        return "shadow_id", 1.0
    k, _, v = str(variant).partition(":")
    if k not in KINDS:
        raise ValueError("unknown variant %r (kinds %s)" % (variant, KINDS))
    return k, float(v)


def tag(variant):
    k, v = parse(variant)
    return "herm" if k is None else ("%s_%g" % (k, v)).replace(".", "p").replace("-", "m")


# ------------------------------------------------------------------------------------------------------- shadow (u*)
def _snapshot(sch):
    return dict(cnt=dict(sch.cnt.d), vcyc=len(sch.cnt.vcyc), audit=copy.deepcopy(sch.audit), pair=dict(sch.paircnt),
                ws=dict(sch._ws), slog=(None if sch.solve_log is None else len(sch.solve_log)),
                solves=(len(sch.prob_raw.solves) if isinstance(getattr(sch.prob_raw, "solves", None), list) else None),
                tt=dict(sch.timer.t), tn=dict(sch.timer.n), led=dict(sch.led.counts),
                fcache=(None if sch._fcache is None else list(sch._fcache)), itol=getattr(sch, "_itol", None),
                L=sch.L, Lpoint=getattr(sch, "Lpoint", None), v3cnt=dict(sch.v3cnt),
                last_iter=getattr(sch, "_last_iter", None), g7si=getattr(sch, "_g7_si", None),
                shared=_shared_get(sch.L))


def _shared_get(L):
    """state SHARED between L objects that building one L overwrites (job 30103980): rhs/jaxfluids_heat.L3D.__init__
    sets prob.ops.un = uP (jaxfluids_heat.py:154) and the shared kernel's er (kern.er = self.er, :162), and solves
    count prob.n_heat_jvp_in_solves.  Saved per attribute that exists (the numpy toy has none of them)"""
    out = []
    ops = getattr(getattr(L, "p", None), "ops", None)
    if ops is not None and hasattr(ops, "un"):
        out.append((ops, "un", ops.un))
    if ops is not None and isinstance(getattr(ops, "n", None), dict):      # e6_core EnergyRow.coupling counts here
        out.append((ops, "n", dict(ops.n)))                                 # (ops.n['temp_jvp'], ['energy_row_ops'])
    kern = getattr(L, "kern", None)
    if kern is not None and hasattr(kern, "er"):
        out.append((kern, "er", kern.er))
    prob = getattr(L, "p", None)
    if prob is not None and hasattr(prob, "n_heat_jvp_in_solves"):
        out.append((prob, "n_heat_jvp_in_solves", prob.n_heat_jvp_in_solves))
    return out


def _bind(L):
    """point the shared state at L (as building L did): ops.un = L.uP, kern.er = L.er"""
    ops = getattr(getattr(L, "p", None), "ops", None)
    if ops is not None and hasattr(L, "uP"):
        ops.un = L.uP
    if getattr(L, "kern", None) is not None and hasattr(L, "er"):
        L.kern.er = L.er


def _restore(sch, s):
    sch.cnt.d.clear(); sch.cnt.d.update(s["cnt"])
    del sch.cnt.vcyc[s["vcyc"]:]
    sch.audit.clear(); sch.audit.update(s["audit"])
    sch.paircnt.clear(); sch.paircnt.update(s["pair"])
    sch._ws.clear(); sch._ws.update(s["ws"])
    if s["slog"] is not None:
        del sch.solve_log[s["slog"]:]
    if s["solves"] is not None:
        del sch.prob_raw.solves[s["solves"]:]
    sch.timer.t.clear(); sch.timer.t.update(s["tt"])
    sch.timer.n.clear(); sch.timer.n.update(s["tn"])
    sch.led.counts.clear(); sch.led.counts.update(s["led"])
    if s["fcache"] is not None:
        sch._fcache[:] = s["fcache"]
    sch._itol = s["itol"]
    sch.L, sch.Lpoint = s["L"], s["Lpoint"]
    sch.v3cnt.clear(); sch.v3cnt.update(s["v3cnt"])
    sch._last_iter = s["last_iter"]
    if s["g7si"] is not None:
        sch._g7_si = s["g7si"]
    for obj, attr, val in s["shared"]:
        if attr == "n" and isinstance(val, dict):
            obj.n.clear()
            obj.n.update(val)
        else:
            setattr(obj, attr, val)


def shadow_solve(sch, u0, Sd, setup, G):
    """u* of this attempt's step equation (uncharged, traceless) or None; (u*, info).  Sd[0] must hold L at u0 (the
    caller's); on return Sd[0] is the caller's object again"""
    p = sch.p
    s = _snapshot(sch)
    sd0 = Sd[0]
    hook, sch.pass_hook = sch.pass_hook, None
    info = dict(passes=0, nd_last=None, ok=False, why=None)
    u, ustar = u0, None
    try:
        with sch.led.suppress():
            nu = 1.0 + float(p.norm(u0))
            Sd[0] = setup(u0)                            # a NEW L at u0: the caller's L object (and its solver setup
            g = G(u)                                     # state, which the ledger reads as fresh / reused) is untouched
            nd_prev, up = None, 0
            for i in range(SHADOW_CAP):
                d = -1.0 * g
                nd = float(p.norm(d))
                info.update(passes=i + 1, nd_last=nd / nu)
                if not math.isfinite(nd):
                    info["why"] = "non-finite"
                    break
                u = u + d
                if nd <= SHADOW_TOL * nu:
                    ustar = u
                    info.update(ok=True, why="tol")
                    break
                up = up + 1 if (nd_prev is not None and nd > nd_prev) else 0
                if up >= 3:
                    info["why"] = "rate > 1 on 3 passes"
                    break
                nd_prev = nd
                Sd[0] = setup(u)
                g = G(u)
            else:
                info["why"] = "cap"
            if ustar is None and info["nd_last"] is not None and math.isfinite(info["nd_last"]) and \
                    info["nd_last"] <= SHADOW_ACCEPT and info["why"] in ("cap", "rate > 1 on 3 passes"):
                ustar = u
                info.update(ok=True, why=info["why"] + " (accepted: below 1e-11)")
    except Exception as ex:                              # noqa: BLE001  a shadow failure never fails the run
        info.update(ok=False, why="raised %s: %s" % (type(ex).__name__, str(ex)[:120]))
        ustar = None
    finally:
        Sd[0] = sd0
        _restore(sch, s)
        sch.pass_hook = hook
    return ustar, info


# ------------------------------------------------------------------------------------------------------- the pass loop
def make_passes(sch, kind, val, corr=None):
    """the replacement of sch._passes_v3 for an oracle / aa variant (bound closure); the plain path is rhem3._passes_v3's
    net-None path, line for line, plus the variant's update.  kind 'corr' (ADDITIVE, v2 trainer lane): the oracle loop
    with an external correction object in place of the oracle (no shadow solve): corr.gate_open(it, qg) -> bool,
    corr.correct(sch, it, u, d, nd, nv, qg, un, h, floor_nu) -> (c or None, info dict), corr.charge(sch, n) (the
    ledger of one applied call).  Every other kind is unchanged."""
    p, xp, o = sch.p, sch.p.xp, sch.o
    gate = GATE_OPEN if kind == "oracle_c_open" else GATE_V2
    rho0 = float(val) if kind in ("oracle_c", "oracle_c_open", "shadow_id") else None
    fval = float(val) if kind == "oracle_u0" else None
    orc = kind in ("oracle_c", "oracle_c_open", "corr")  # shadow_id: the shadow solve only, the loop is HERM's
    if kind == "aa":
        o["aa_depth"], o["aa_mix"] = int(val), 1.0
    sch.eq_log = getattr(sch, "eq_log", [])
    sch.eq_cnt = dict(attempts=0, shadow_ok=0, shadow_fail=0, shadow_passes=0, oracle_calls=0, u0_calls=0,
                      gate_closed=0, phi_pre=0, aa_pass=0)

    def _passes_v3(u0, st, Sd, setup, G, un, h, tn1, theta, attempt):
        n = R3._size(u0)
        e_ref = sch._v3_eref.get(float(h))
        log = []
        att = {"attempt": attempt, "passes": log, "reason": None, "crate_p_start": float(st["crate_p"]),
               "e_prev": None, "thr": (float(theta * e_ref) if e_ref is not None else None), "rule": "v3 eq:" + kind,
               "e_ref": e_ref, "e_ref_src": "accepted_full_step_same_dt" if e_ref is not None else "none"}
        st["attempts"].append(att)
        st.update(e_ref_used=e_ref, e_ref_src=att["e_ref_src"])
        st["vecs"] = []
        st["stop"].clear()
        st["hist"] = hist = []
        st["refreshed"] = 0
        st["Lref_at"] = []
        sch.eq_cnt["attempts"] += 1
        ustar, sinfo = None, None
        if kind in ("oracle_c", "oracle_c_open", "oracle_u0", "shadow_id"):
            ustar, sinfo = shadow_solve(sch, u0, Sd, setup, G)
            sch.eq_cnt["shadow_ok" if ustar is not None else "shadow_fail"] += 1
            sch.eq_cnt["shadow_passes"] += int(sinfo["passes"])
            sch.eq_log.append(dict(t1=float(tn1), h=float(h), attempt=attempt, **sinfo))
        u = u0
        if kind == "oracle_u0" and ustar is not None:
            u = u0 + (1.0 - 1.0 / fval) * (ustar - u0)
            s = _snapshot(sch)                           # L at the new initial iterate: NOT charged (equal charge)
            try:
                with sch.led.suppress():
                    Sd[0] = setup(u)
            finally:
                Lnew = (sch.L, getattr(sch, "Lpoint", None))
                _restore(sch, s)
                sch.L, sch.Lpoint = Lnew
                _bind(sch.L)                             # the shared operator state follows the new L (as setup did)
            sch.led.charge("nn[oracle_u0]", 1)
            sch._V("axpy", n, 2)
            sch.eq_cnt["u0_calls"] += 1
        nu = 1.0 + p.norm(u0)                            # nu of the caller's u0 (the lock's floor scale, unchanged)
        floor = float(o["newton_tol"])
        sl = getattr(sch.prob_raw, "solves", None)
        sch._g7_si = len(sl) if isinstance(sl, list) else 0
        g = G(u)
        nd_prev, nform = None, 0
        ndd_prev = None
        nv = dict(d_prev=None, D_prev=None, nD_prev=None, prev_net=False)
        aa_hist = []
        sch._att = {"loop": "v3 eq " + attempt, "corr": hist, "fail_corr": None}
        if sch.pass_hook is not None:
            sch.pass_hook(dict(ev="begin", kind="full", attempt=attempt, u0=u, h=float(h), t1=float(tn1), nu=float(nu)))
        try:
            for it in range(R3.PASS_CAP):
                sch.cnt.d["n_corr"] += 1
                sch.cnt.d["n_pass"] += 1
                sch.cnt.d["n_corr_func"] += 1
                d = -1.0 * g
                nd = float(p.norm(d))
                sch._V("scale", n)
                nd_d, D, ninfo, pre, c = nd, d, None, None, None
                q_d = (nd_d / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
                if orc:
                    qg = None
                    if it > 0 and nv["nD_prev"] is not None:
                        if nv["prev_net"]:
                            qg = float(p.norm(d - nv["d_prev"] + nv["D_prev"])) / max(float(nv["nD_prev"]), 1e-300)
                            sch._V("axpy", n, 2)
                        else:
                            qg = float(nd) / nv["nD_prev"] if nv["nD_prev"] > 0 else 1.0
                    ninfo = dict(net_on=False, q_gate=qg, c=0.0, q_d=q_d)
                    if kind == "corr":
                        open_ = (qg is not None and math.isfinite(qg) and math.isfinite(nd) and
                                 bool(corr.gate_open(it, qg)))
                    else:
                        open_ = (it >= gate["k_min"] and qg is not None and math.isfinite(qg) and
                                 gate["q_lower"] < qg <= gate["q_upper"] and math.isfinite(nd))
                    if not open_:
                        sch.eq_cnt["gate_closed"] += int(it >= 1)
                    elif nd <= floor * nu:
                        pre = "phi_pre_floor"
                    elif it >= 2 and e_ref is not None and R3.fac_g7(qg) * nd <= theta * float(e_ref):
                        pre = "phi_pre_theta"
                    elif kind == "corr":
                        c, cinfo = corr.correct(sch, it, u, d, nd, nv, qg, un, h, floor * nu)
                        ninfo.update(cinfo or {})
                        if c is not None:
                            D = d + c
                            corr.charge(sch, n)
                            nd = float(p.norm(D))
                            sch.eq_cnt["corr_calls"] = sch.eq_cnt.get("corr_calls", 0) + 1
                            ninfo.update(net_on=True, c=float(p.norm(c)))
                    elif ustar is not None:
                        c = (1.0 - rho0) * (ustar - u - d)
                        D = d + c
                        sch.led.charge("nn[oracle]", 1)
                        sch._V("axpy", n, 3)
                        nd = float(p.norm(D))
                        sch.eq_cnt["oracle_calls"] += 1
                        ninfo.update(net_on=True, c=float(p.norm(c)), e=float(p.norm(ustar - u - d)))
                    if pre:
                        sch.eq_cnt["phi_pre"] += 1
                        ninfo["phi_pre"] = pre
                    nv.update(d_prev=d, D_prev=D, nD_prev=nd, prev_net=c is not None, c_last=c)
                elif kind == "aa":
                    aa_hist.append((u, d))
                    del aa_hist[:-(int(o["aa_depth"]) + 1)]
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = {"k": it, "d": nd_d, "D": nd, "D_over_nu": nd / nu, "raw_rate": q, "clean_rate": q,
                       "refreshed_before": it >= 1, "L_at": "iterate" if it >= 1 else "predictor", "test": None}
                if orc:
                    # v2: stop / floor read |D_k|; the rate test reads q_d after a net pass (q_D = q_d otherwise)
                    nds = nd_d if pre else nd
                    qs = (ninfo["q_gate"] if pre else (q_d if nv_prev_net[0] else q))
                    ent.update(ninfo)
                    ent.update(q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds, stop_reads="D (v2), rate q_d")
                elif kind == "aa":
                    nds, qs = nd_d, q_d                  # the residual and its rate
                    ent.update(q_d=q_d, q_stop=qs, nd_stop=nds)
                else:
                    nds, qs = nd, q
                log.append(ent)
                if not math.isfinite(nd):
                    sch.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = ent["reject"] = "rate_nonfinite"
                    raise R3._Reject("rate_nonfinite", it, nd)
                act, kind_ = ("stop", pre) if pre else sch._v3_decide(it, nds, nu, qs, floor, e_ref)
                uk = u
                if kind == "aa" and act != "stop":
                    c = sch._aa_corr(aa_hist, d) if len(aa_hist) >= 2 else None
                    if c is not None:
                        D = d + c
                        sch._V("axpy", n)
                        m = len(aa_hist) - 1
                        sch._V("norm", n, m * (m + 1) // 2 + m)
                        sch.eq_cnt["aa_m_max"] = max(sch.eq_cnt.get("aa_m_max", 0), min(m, int(o["aa_depth"])))
                        sch.eq_cnt["aa_pass"] += 1
                        ent["aa"] = True
                        nd = float(p.norm(D))
                        ent["D"] = nd
                    if not math.isfinite(nd):
                        sch.v3cnt["n_reject_nonfinite"] += 1
                        ent["test"] = ent["reject"] = "rate_nonfinite"
                        raise R3._Reject("rate_nonfinite", it, nd)
                u = u + (d if (act == "stop" and (pre or kind == "aa")) else D)
                sch._last_iter = u
                sch._V("axpy", n)
                hist.append({"k": it, "mode": "picard", "rho": None, "du": nd, "rate": q, "gmres_its": 0,
                             "bound": float(R3.fac_g7(q) * nd) if q is not None else float("nan"),
                             "thr": att["thr"] if att["thr"] is not None else float("nan")})
                sch._g7_solves(ent, sl)
                if not bool(xp.all(xp.isfinite(u))):
                    sch.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = ent["reject"] = "diverged"
                    raise R3._Reject("diverged", it)
                if sch.pass_hook is not None:
                    ev = dict(ev="pass", kind="full", k=it, u=uk, d=d, nd=nds, nu=float(nu), q=qs, act=act,
                              test=kind_)
                    if ninfo is not None:
                        ev.update(D=D, c=c, nd_d=float(nd_d), nD=float(nd), q_D=q, q_d=q_d,
                                  net_on=bool(ninfo.get("net_on")), q_gate=ninfo.get("q_gate"), q_in=None,
                                  cross_l=False, stop_reads="D")
                        if pre:
                            ev["phi_pre"] = pre
                    elif kind == "aa":                   # the recorder reads |D| (applied) as the log does (smoke
                        ev.update(D=D, c=None, nd_d=float(nd_d), nD=float(nd), q_D=q, q_d=q_d,   # 30103980)
                                  net_on=False, q_gate=q_d, q_in=None, cross_l=None, stop_reads="d (Anderson)")
                    sch.pass_hook(ev)
                if act == "stop":
                    ent["test"] = ent["stop"] = kind_
                    sch.v3cnt["n_stop_" + kind_] = sch.v3cnt.get("n_stop_" + kind_, 0) + 1
                    st["Lpt_stop"] = Sd[0].get("Lpt") if isinstance(Sd[0], dict) else None
                    st["nu_stop"] = float(nu)
                    st["stop"].update(kind=kind_, npass=it + 1, e_prev_used=None, rate_stop=qs,
                                      stop_fac=(float(R3.fac_g7(qs)) if qs is not None else None),
                                      e_ref_exists=e_ref is not None, e_ref_src=att["e_ref_src"])
                    sch._pending_formula_stop = float(R3.fac_g7(qs) * nds) if qs is not None else float(nds)
                    st["npass_step"] = it + 1
                    st["refreshed"] = nform
                    if sch.pass_hook is not None:
                        sch.pass_hook(dict(ev="end", kind="full", ok=True, reason=kind_, u=u))
                    return u
                if act == "reject":
                    ent["test"] = ent["reject"] = kind_
                    sch.v3cnt["n_reject_gt1"] += 1
                    raise R3._Reject(kind_, it, qs)
                nv_prev_net[0] = bool(c is not None and kind != "aa")
                Sd[0] = setup(u)
                nform += 1
                sch.v3cnt["n_refresh"] += 1
                nd_prev = nd
                ndd_prev = nd_d
                g = sch._G_at(G, u, nd, nu)
            sch.v3cnt["n_reject_cap"] += 1
            log[-1]["test"] = log[-1]["reject"] = "pass_cap"
            raise R3._Reject("pass_cap", R3.PASS_CAP)
        except R3._Reject as ex:
            att["reason"] = getattr(ex, "kind", "v3")
            st["refreshed"] = nform
            if sch.pass_hook is not None:
                sch.pass_hook(dict(ev="end", kind="full", ok=False, reason=att["reason"], u=None))
            raise
        finally:
            nv_prev_net[0] = False

    nv_prev_net = [False]
    return _passes_v3


def install_corr(sch, corr):
    """ADDITIVE (v2 trainer lane): kind 'corr' on ONE scheme instance (before hermlocked.install, as install)"""
    if getattr(sch, "pass_net", None) is not None:
        raise TypeError("eq corr runs on HERM (no pass net)")
    if not sch._v3:
        raise ValueError("eq corr needs stop_v3 (preset g10p)")
    sch.eq_variant = dict(variant="corr", kind="corr", value=None, corr=getattr(corr, "name", type(corr).__name__))
    sch._passes_v3 = make_passes(sch, "corr", None, corr=corr)
    return sch


def install(sch, variant):
    """install the variant on ONE scheme instance (before hermlocked.install).  Returns sch; records sch.eq_variant"""
    kind, val = parse(variant)
    sch.eq_variant = dict(variant=variant, kind=kind, value=val)
    if kind is None:
        return sch
    if getattr(sch, "pass_net", None) is not None and kind != "floor":
        raise TypeError("eq variant %s runs on HERM (no pass net)" % variant)
    if not sch._v3:
        raise ValueError("eq variants need stop_v3 (preset g10p)")
    if kind == "floor":
        sch.o["newton_tol"] = float(val)
        sch.o["piece_floor"] = float(val)
        sch.floor_knobs["newton_tol"] = float(val)
        sch.floor_knobs["piece_floor"] = float(val)
        return sch
    if kind == "oracle_u0" and val < 1.0:
        raise ValueError("oracle_u0 needs f >= 1")
    sch._passes_v3 = make_passes(sch, kind, val)
    return sch


def patch_nof_core(K, variant):
    """wrap nof_core.build_scheme_class BEFORE hermlocked.patch_nof_core: every scheme gets the variant first, the lock
    second (so the exit rule wraps the variant's pass loop)"""
    b0 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *a, **kw):
        return install(b0(orig, cls, R3m, *a, **kw), variant)
    K.build_scheme_class = build_scheme_class
    kind, val = parse(variant)
    if kind == "floor":
        declare_floor(K, float(val))
    if kind == "aa":
        declare_aa(K)
    return K


AA_OPTIONS = ("aa_depth", "aa_mix")


def declare_aa(K):
    """the Anderson variant's declared overrides (nof FIX_2 mechanism): options_equal_plain_path skips exactly
    AA_OPTIONS, the two options the variant sets (job 30119441 smoke: diff {'aa_depth': [2, 4]}, nothing else)"""
    if getattr(K, "eq_aa_declared", False) or not hasattr(K, "declared_overrides"):
        return K                                         # (a stand-in K without nof's check machinery: nothing to declare)
    d0 = K.declared_overrides

    def declared_overrides(arm, net):
        return set(d0(arm, net)) | set(AA_OPTIONS)
    K.declared_overrides = declared_overrides
    K.eq_aa_declared = True
    return K


FLOOR_OPTIONS = ("newton_tol", "piece_floor")


def declare_floor(K, val):
    """the floor variant's declared overrides (nof's FIX_2 mechanism, as hl_driver.declare_lock_overrides does for the
    lock's start_tol): preset_switches / options_equal_plain_path skip exactly FLOOR_OPTIONS; arm_settings_live expects
    o.newton_tol == THIS variant's floor (nothing else changed).  Smoke 30103980: the floor runs failed these checks"""
    if getattr(K, "eq_floor_declared", None) is not None:
        return K
    d0, a0 = K.declared_overrides, K.arm_expect_check

    def declared_overrides(arm, net):
        return set(d0(arm, net)) | set(FLOOR_OPTIONS)

    def arm_expect_check(arm, sch):
        out = a0(arm, sch)
        if "o.newton_tol" in out:
            live = out["o.newton_tol"]["live"]
            out["o.newton_tol"] = dict(live=live, want=val, ok=bool(live is not None and float(live) == val),
                                       note="eq floor variant: want = the variant's floor")
        return out
    K.declared_overrides = declared_overrides
    K.arm_expect_check = arm_expect_check
    K.eq_floor_declared = val
    return K
