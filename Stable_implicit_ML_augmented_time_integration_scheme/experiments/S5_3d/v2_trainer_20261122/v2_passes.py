"""v2_passes.py -- HERMES v2 at RUN TIME on the locked twin: the v2 net (v2_net checkpoint: dil2t_w8 cin 26 + saving head)
in the full-step pass loop of ONE locked scheme instance, installed BESIDE the production code exactly as eq_passes
installs its oracle (an instance attribute replaces sch._passes_v3 BEFORE hermlocked.install wraps it, so the lock's exit
rule B 19 acts on HERMES v2 exactly as on HERM).  rhem3.py / hermlocked.py / eq_passes.py are not edited.

The loop = eq_passes.make_passes' oracle loop line for line (gate, pre-tests, stop / floor on |D_k|, rate test q_d after a
net pass, ledger counts), with the oracle's c_k replaced by the net's:
  gate      eq_arms.gate_open(arm, k, q_gate) (v2: full steps, k >= 2, 0.4 < q_gate <= 2.5; arm E from k = 1 on medium)
            + G6: the 7 scalar inputs inside the FIT range widened by the margin (manifest v2_gate; closed -> plain pass,
              counted g6_closed)
            + the saving head: s_hat >= c_n / c_p (rulings v2 R2a; c_n / c_p of the case's price table, given)
  c_k       v2_unroll.correction (= the trainer's forward: features, net, zero-mean projection), D_k = d_k + c_k
  charges   per call: ledger 'nn[v2net]' (priced as one net call at the case's measured price, as eq_passes' oracle),
            the projection's norm + axpy, the update's axpy (+ the q_gate secant's 2 axpy after a net pass, as eq_passes)
Pieces: no net (G5 full).  Recording: the scheme's pass_hook gets eq_passes' event (u, d, D, c, net_on, q_gate) so v2_rec
captures in-loop passes unchanged."""
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import v2_unroll as U  # noqa: E402  (sys.path: this tree first)


def g6_open(z7, g6):
    """z7: the 7 standardised scalars; g6 = manifest v2_gate.G6 {lo, hi, margin}"""
    if g6 is None:
        return True, []
    m = float(g6["margin"])
    bad = [i for i, (v, lo, hi) in enumerate(zip(z7, g6["lo"], g6["hi"]))
           if not (float(lo) - m * (float(hi) - float(lo)) <= float(v) <= float(hi) + m * (float(hi) - float(lo)))]
    return not bad, bad


def make_passes(sch, net, arm="A", cn_over_cp=None, head_gate=True):
    from integrators.scheme import rhem3 as R3
    from eq_arms import gate_open
    p, xp, o = sch.p, sch.p.xp, sch.o
    g6 = (net.meta.get("v2_gate") or {}).get("G6")
    fl = sch.fields
    gamma, dx = float(fl.g), tuple(float(x) for x in fl.dx)
    sch.v2_cnt = dict(attempts=0, net_calls=0, gate_closed=0, phi_pre=0, g6_closed=0, head_declined=0)

    def _passes_v3(u0, st, Sd, setup, G, un, h, tn1, theta, attempt):
        n = R3._size(u0)
        e_ref = sch._v3_eref.get(float(h))
        log = []
        att = {"attempt": attempt, "passes": log, "reason": None, "crate_p_start": float(st["crate_p"]),
               "e_prev": None, "thr": (float(theta * e_ref) if e_ref is not None else None), "rule": "v3 v2net",
               "e_ref": e_ref, "e_ref_src": "accepted_full_step_same_dt" if e_ref is not None else "none"}
        st["attempts"].append(att)
        st.update(e_ref_used=e_ref, e_ref_src=att["e_ref_src"])
        st["vecs"] = []
        st["stop"].clear()
        st["hist"] = hist = []
        st["refreshed"] = 0
        st["Lref_at"] = []
        sch.v2_cnt["attempts"] += 1
        u = u0
        nu = 1.0 + p.norm(u0)
        floor = float(o["newton_tol"])
        sl = getattr(sch.prob_raw, "solves", None)
        sch._g7_si = len(sl) if isinstance(sl, list) else 0
        g = G(u)
        nd_prev, nform, ndd_prev = None, 0, None
        nv = dict(d_prev=None, D_prev=None, nD_prev=None, prev_net=False)
        prev_net_rate = False
        dt = float(getattr(sch, "_bn_dt", None) or getattr(sch, "_v2_dt", None) or h)
        sch._att = {"loop": "v3 v2net " + attempt, "corr": hist, "fail_corr": None}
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
                nd_d, D, pre, c = nd, d, None, None
                q_d = (nd_d / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
                qg = None
                if it > 0 and nv["nD_prev"] is not None:
                    if nv["prev_net"]:
                        qg = float(p.norm(d - nv["d_prev"] + nv["D_prev"])) / max(float(nv["nD_prev"]), 1e-300)
                        sch._V("axpy", n, 2)
                    else:
                        qg = float(nd) / nv["nD_prev"] if nv["nD_prev"] > 0 else 1.0
                ninfo = dict(net_on=False, q_gate=qg, c=0.0, q_d=q_d)
                open_ = (qg is not None and math.isfinite(qg) and math.isfinite(nd) and gate_open(arm, it, qg, "full"))
                if not open_:
                    sch.v2_cnt["gate_closed"] += int(it >= 1)
                elif nd <= floor * nu:
                    pre = "phi_pre_floor"
                elif it >= 2 and e_ref is not None and R3.fac_g7(qg) * nd <= theta * float(e_ref):
                    pre = "phi_pre_theta"
                else:
                    q_in = R3.g7_q_in(it, 1.0, qg, nv["prev_net"])
                    cc, z7 = U.correction(net.params, net.spec, net.meta, d, nv["d_prev"], u, un, fl.kappa(u), gamma,
                                          float(h), dx, q_in, it, dt)
                    ok6, bad6 = g6_open([float(x) for x in z7], g6)
                    sh = None
                    if net.head is not None:
                        sh = float(U.head_apply(net.head, U.head_inputs(z7, nd, floor * nu)))
                    if not ok6:
                        sch.v2_cnt["g6_closed"] += 1
                        ninfo.update(g6_closed=bad6)
                    elif head_gate and (sh is None or cn_over_cp is None or sh < float(cn_over_cp)):
                        sch.v2_cnt["head_declined"] += 1
                        ninfo.update(head=sh, head_declined=True)
                    else:
                        c = cc
                        D = d + c
                        sch.led.charge("nn[v2net]", 1)
                        sch._V("norm", n)                     # the zero-mean projection (nzm's charge)
                        sch._V("axpy", n, 2)                  # projection axpy + D = d + c
                        nd = float(p.norm(D))
                        sch.v2_cnt["net_calls"] += 1
                        ninfo.update(net_on=True, c=float(p.norm(c)), head=sh, q_in=float(q_in))
                if pre:
                    sch.v2_cnt["phi_pre"] += 1
                    ninfo["phi_pre"] = pre
                nv.update(d_prev=d, D_prev=D, nD_prev=nd, prev_net=c is not None)
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = {"k": it, "d": nd_d, "D": nd, "D_over_nu": nd / nu, "raw_rate": q, "clean_rate": q,
                       "refreshed_before": it >= 1, "L_at": "iterate" if it >= 1 else "predictor", "test": None}
                nds = nd_d if pre else nd
                qs = (qg if pre else (q_d if prev_net_rate else q))
                ent.update(ninfo)
                ent.update(q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds, stop_reads="D (v2), rate q_d")
                log.append(ent)
                if not math.isfinite(nd):
                    sch.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = ent["reject"] = "rate_nonfinite"
                    raise R3._Reject("rate_nonfinite", it, nd)
                act, kind_ = ("stop", pre) if pre else sch._v3_decide(it, nds, nu, qs, floor, e_ref)
                uk = u
                u = u + (d if (act == "stop" and pre) else D)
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
                    ev = dict(ev="pass", kind="full", k=it, u=uk, d=d, nd=nds, nu=float(nu), q=qs, act=act, test=kind_,
                              D=D, c=c, nd_d=float(nd_d), nD=float(nd), q_D=q, q_d=q_d, net_on=bool(ninfo["net_on"]),
                              q_gate=qg, q_in=ninfo.get("q_in"), cross_l=False, stop_reads="D")
                    if pre:
                        ev["phi_pre"] = pre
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
                prev_net_rate = c is not None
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
    return _passes_v3


def install(sch, net, arm="A", cn_over_cp=None, head_gate=True):
    """HERMES v2 on ONE scheme instance (before hermlocked.install); a scheme with a production pass net is refused"""
    if getattr(sch, "pass_net", None) is not None:
        raise TypeError("v2 net runs on the HERM scheme (no production pass net)")
    if not sch._v3:
        raise ValueError("v2 net needs stop_v3 (preset g10p)")
    step0 = sch.step

    def step(S, dt, tight=False):
        sch._v2_dt = float(dt)
        return step0(S, dt, tight=tight)
    sch.step = step
    sch._passes_v3 = make_passes(sch, net, arm, cn_over_cp, head_gate)
    sch.v2_variant = dict(arm=arm, cn_over_cp=cn_over_cp, head_gate=head_gate, net=net.meta.get("name"),
                          net_weights_sha256=net.meta.get("weights_sha256"))
    return sch


def wrap_lock_patch(spec, built):
    """this process only (eq_job.wrap_lock_patch's pattern): hermlocked.patch_nof_core installs v2 first, then the lock"""
    from integrators.scheme import hermlocked as HL
    hl0 = HL.patch_nof_core

    def patch_nof_core(K, flags=None, allow_net=False):
        b0 = K.build_scheme_class

        def build(orig, cls, R3m, *aa, **kw):
            s = install(b0(orig, cls, R3m, *aa, **kw), spec["net"], spec.get("arm", "A"), spec.get("cn_over_cp"),
                        spec.get("head_gate", True))
            built.append(s)
            return s
        K.build_scheme_class = build
        return hl0(K, flags, allow_net)
    HL.patch_nof_core = patch_nof_core
    return hl0
