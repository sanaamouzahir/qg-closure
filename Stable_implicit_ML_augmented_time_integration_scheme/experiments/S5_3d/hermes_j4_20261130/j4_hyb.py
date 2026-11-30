"""j4_hyb.py -- S-X4 of TO_LANE_015: two arms that need their own full-step pass loop.  NEW file beside the production
code: rhem3.py / hermlocked.py / eq_passes.py are imported, never edited.  The loop is installed exactly as eq_passes
installs its variants (an instance attribute replaces sch._passes_v3 BEFORE hermlocked.install wraps it, so the lock's
exit rule acts on it as on HERM).

The loop below IS eq_passes.make_passes for kind 'corr' (the stencil's loop of J2: gate, pre-tests, c, D = d + c, stop
and floor read |D_k|, rate test reads q_d after a corrected pass), copied line for line, with two additions:

  HYB    (aa_after = 2)  the stencil fires ONCE at pass k (LIN ONE); pass k + 1 is plain; from pass k + 2 on every pass
         is an Anderson depth-1 pass AS eq_passes' 'aa' ARM DOES IT (copied line for line from the same function: the
         stop rule on the plain residual |d| and its rate q_d, a stop accepts u + d, else u + d + c with
         c = rhem3._aa_corr over the last two (u, d); the same charges).  The Anderson history starts at pass k + 1, so
         its first pair (d_(k+1), d_(k+2)) is a clean secant pair of the plain map.
  GRACE  (grace = 2)     DIAGNOSTIC ONLY: LIN ONE, and on the two passes that follow the fire a 'reject' for
         'rate_gt1' or 'pass_budget' is not applied (the pass goes on); every other test unchanged.  Counted in
         sch.hyb_cnt.  Not a candidate rule.
With aa_after None and grace 0 the loop is the 'corr' loop (test: bit for bit against eq_passes on the toy); with
aa_from_start it is the 'aa' loop of depth 1 (test: bit for bit against eq_passes 'aa:1').
Pieces: plain, as every in-loop arm (the loop is the full-step loop only)."""
import math

from integrators.scheme import rhem3 as R3

RULE = "v3 eq:hyb"


def make_passes(sch, corr, aa_after=None, grace=0, aa_from_start=False):
    p, xp, o = sch.p, sch.p.xp, sch.o
    use_aa = aa_from_start or aa_after is not None
    if use_aa:
        o["aa_depth"], o["aa_mix"] = 1, 1.0
    sch.eq_log = getattr(sch, "eq_log", [])
    sch.eq_cnt = dict(attempts=0, shadow_ok=0, shadow_fail=0, shadow_passes=0, oracle_calls=0, u0_calls=0,
                      gate_closed=0, phi_pre=0, aa_pass=0)
    sch.hyb_cnt = dict(fires=0, aa_pass=0, grace_rate_gt1=0, grace_pass_budget=0)

    def _passes_v3(u0, st, Sd, setup, G, un, h, tn1, theta, attempt):
        n = R3._size(u0)
        e_ref = sch._v3_eref.get(float(h))
        log = []
        att = {"attempt": attempt, "passes": log, "reason": None, "crate_p_start": float(st["crate_p"]),
               "e_prev": None, "thr": (float(theta * e_ref) if e_ref is not None else None), "rule": RULE,
               "e_ref": e_ref, "e_ref_src": "accepted_full_step_same_dt" if e_ref is not None else "none"}
        st["attempts"].append(att)
        st.update(e_ref_used=e_ref, e_ref_src=att["e_ref_src"])
        st["vecs"] = []
        st["stop"].clear()
        st["hist"] = hist = []
        st["refreshed"] = 0
        st["Lref_at"] = []
        sch.eq_cnt["attempts"] += 1
        u = u0
        nu = 1.0 + p.norm(u0)
        floor = float(o["newton_tol"])
        sl = getattr(sch.prob_raw, "solves", None)
        sch._g7_si = len(sl) if isinstance(sl, list) else 0
        g = G(u)
        nd_prev, nform = None, 0
        ndd_prev = None
        nv = dict(d_prev=None, D_prev=None, nD_prev=None, prev_net=False)
        aa_hist = []
        fire_it = None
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
                aa = aa_from_start or (aa_after is not None and fire_it is not None and it >= fire_it + aa_after)
                if not aa:                               # ---- eq_passes 'corr' (the stencil's pass)
                    qg = None
                    if it > 0 and nv["nD_prev"] is not None:
                        if nv["prev_net"]:
                            qg = float(p.norm(d - nv["d_prev"] + nv["D_prev"])) / max(float(nv["nD_prev"]), 1e-300)
                            sch._V("axpy", n, 2)
                        else:
                            qg = float(nd) / nv["nD_prev"] if nv["nD_prev"] > 0 else 1.0
                    ninfo = dict(net_on=False, q_gate=qg, c=0.0, q_d=q_d)
                    open_ = (qg is not None and math.isfinite(qg) and math.isfinite(nd) and bool(corr.gate_open(it, qg)))
                    if not open_:
                        sch.eq_cnt["gate_closed"] += int(it >= 1)
                    elif nd <= floor * nu:
                        pre = "phi_pre_floor"
                    elif it >= 2 and e_ref is not None and R3.fac_g7(qg) * nd <= theta * float(e_ref):
                        pre = "phi_pre_theta"
                    else:
                        c, cinfo = corr.correct(sch, it, u, d, nd, nv, qg, un, h, floor * nu)
                        ninfo.update(cinfo or {})
                        if c is not None:
                            D = d + c
                            corr.charge(sch, n)
                            nd = float(p.norm(D))
                            sch.eq_cnt["corr_calls"] = sch.eq_cnt.get("corr_calls", 0) + 1
                            ninfo.update(net_on=True, c=float(p.norm(c)))
                            if fire_it is None:
                                fire_it = it
                                sch.hyb_cnt["fires"] += 1
                    if pre:
                        sch.eq_cnt["phi_pre"] += 1
                        ninfo["phi_pre"] = pre
                    nv.update(d_prev=d, D_prev=D, nD_prev=nd, prev_net=c is not None, c_last=c)
                    if aa_after is not None and fire_it is not None and it > fire_it:
                        aa_hist.append((u, d))           # the plain pass after the fire: first point of the secant pair
                else:                                    # ---- eq_passes 'aa'
                    aa_hist.append((u, d))
                    del aa_hist[:-(int(o["aa_depth"]) + 1)]
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = {"k": it, "d": nd_d, "D": nd, "D_over_nu": nd / nu, "raw_rate": q, "clean_rate": q,
                       "refreshed_before": it >= 1, "L_at": "iterate" if it >= 1 else "predictor", "test": None}
                if not aa:
                    nds = nd_d if pre else nd
                    qs = (ninfo["q_gate"] if pre else (q_d if nv_prev_net[0] else q))
                    ent.update(ninfo)
                    ent.update(q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds, stop_reads="D (v2), rate q_d")
                else:
                    nds, qs = nd_d, q_d                  # the residual and its rate
                    ent.update(q_d=q_d, q_stop=qs, nd_stop=nds)
                log.append(ent)
                if not math.isfinite(nd):
                    sch.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = ent["reject"] = "rate_nonfinite"
                    raise R3._Reject("rate_nonfinite", it, nd)
                act, kind_ = ("stop", pre) if pre else sch._v3_decide(it, nds, nu, qs, floor, e_ref)
                if grace and fire_it is not None and fire_it < it <= fire_it + grace and act == "reject" and \
                        kind_ in ("rate_gt1", "pass_budget"):                    # GRACE (diagnostic): not applied
                    sch.hyb_cnt["grace_" + kind_] += 1
                    ent["grace"] = kind_
                    act, kind_ = None, None
                uk = u
                if aa and act != "stop":
                    c = sch._aa_corr(aa_hist, d) if len(aa_hist) >= 2 else None
                    if c is not None:
                        D = d + c
                        sch._V("axpy", n)
                        m = len(aa_hist) - 1
                        sch._V("norm", n, m * (m + 1) // 2 + m)
                        sch.eq_cnt["aa_m_max"] = max(sch.eq_cnt.get("aa_m_max", 0), min(m, int(o["aa_depth"])))
                        sch.eq_cnt["aa_pass"] += 1
                        sch.hyb_cnt["aa_pass"] += 1
                        ent["aa"] = True
                        nd = float(p.norm(D))
                        ent["D"] = nd
                    if not math.isfinite(nd):
                        sch.v3cnt["n_reject_nonfinite"] += 1
                        ent["test"] = ent["reject"] = "rate_nonfinite"
                        raise R3._Reject("rate_nonfinite", it, nd)
                u = u + (d if (act == "stop" and (pre or aa)) else D)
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
                    else:
                        ev.update(D=D, c=None, nd_d=float(nd_d), nD=float(nd), q_D=q, q_d=q_d,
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
                nv_prev_net[0] = bool(c is not None and not aa)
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


ARMS = dict(HYB=dict(aa_after=2, grace=0), GRACE=dict(aa_after=None, grace=2),
            PLAIN=dict(aa_after=None, grace=0))       # PLAIN: both additions off (the smoke identity against LIN ONE)


def install(sch, corr, arm):
    """arm 'HYB', 'GRACE' (or 'PLAIN', the identity) on ONE scheme instance (before hermlocked.install), as eq_passes.install_corr"""
    if getattr(sch, "pass_net", None) is not None:
        raise TypeError("j4_hyb runs on HERM (no pass net)")
    if not sch._v3:
        raise ValueError("j4_hyb needs stop_v3 (preset g10p)")
    kw = ARMS[arm]
    sch.eq_variant = dict(variant=arm, kind="hyb", value=None, corr=getattr(corr, "name", type(corr).__name__), **kw)
    sch._passes_v3 = make_passes(sch, corr, **kw)
    return sch
