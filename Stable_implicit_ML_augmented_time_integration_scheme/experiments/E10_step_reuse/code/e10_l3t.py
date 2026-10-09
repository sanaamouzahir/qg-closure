"""E10 Lever 3T (coordinator, high priority, 2026-10-06): is the Taylor-Green 128^3 M = 20 stall caused by a non-linear
FD chord product?  Imports jax only in run_entry -> Slurm GPU job only.
    python e10_l3t.py --entries | --remaining      (no jax)
    python e10_l3t.py --entry <id with | as __>
Results: results/levers/entries (ids L3T|...).

Scheme: the plain new scheme = production e8_step.Step8, E8 configuration, S0, every tolerance and cap at production
values.  Two chord products (A only; the residual G keeps the full double-precision f, so the converged answer is the
same):
  prod   : production FD product J_n v = (f(u_n + e v) - f_n)/e, e = 1e-7 (1 + |u_n|)/|v|
  frozen : 3a, jax.jvp of f with the WENO5-Z nonlinear weights frozen at u_n (e10_lev.patch_frozen on a separate
           residual instance; exactly linear in v)
1. Linearity at u_n of the deciding-run start history (start state = the E8 decide stage's: stored state, u_n = RK3 to
   dt): 5 random unit pairs and 5 pairs of chord-history directions (the vectors the production solver applies A to in
   its first step), |P(v1+v2) - P v1 - P v2| / |P v1 + P v2| and |P(2v) - 2 P v| / |2 P v|, for the product J alone
   and for the chord matrix A (both products), each for prod and frozen.
2. Lockstep, 10 steps: the PRODUCTION arm marches (its trajectory = the deciding run's); each step both arms start from
   that history.  Per step: passes, inner its per pass, stop clause, final |G|/|G0|, wall cost (t_f), f and JVP counts;
   one-step error of each answer against RK3 at dt/ceil(M) from the same u_n; |u_frozen - u_prod| / (one-step error)
   at steps where both stopped by the 1e-6 clause.
3. If the frozen arm stops by the 1e-6 clause on >= 8 of the 10 steps: blast 64^3 at M = 5, 5 steps, same two arms.
"""
import argparse
import gc
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e10_gpu as G  # noqa: E402

LV = os.path.join(G.RES, "levers")
ENT_LV = os.path.join(LV, "entries")
TG_ID, BL_ID = "L3T2|TGVr_128|x20", "L3T2|B2_64|x5"   # L3T entries (failed 2026-10-07) kept
REL_CLAUSE = "S0_rel1e-6"


def entries():
    return [TG_ID, BL_ID]


def epath(eid):
    return os.path.join(ENT_LV, eid.replace("|", "__") + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(e)) else 1 for e in entries())


# ================================================================================================ jax part
def make_classes(jvp_frozen):
    S8 = G.S8

    class StepP(S8.Step8):
        """Production step; records the first directions A is applied to (chord-history directions)."""
        rec_dirs = None

        def A(self, v):
            if StepP.rec_dirs is not None and len(StepP.rec_dirs) < 10:
                StepP.rec_dirs.append(v)
            return S8.Step8.A(self, v)

    class StepF(S8.Step8):
        """Production step with the chord product replaced by the frozen-weight JVP (A only)."""
        n_jvp = 0

        def jfd_n(self, v):
            self.n_jvp += 1
            return jvp_frozen(self.un, v)
    return StepP, StepF


def lin_tests(cx, hist, dt, jvp_frozen, dirs):
    E, WK, jnp, FM = G.E, G.WK, G.jnp, G.FM
    un, fn = hist["un"], hist["fn"]
    unl2 = G.f_(G._n2(un))
    st = G.S8.Step8(cx, hist, dt, G.P.cfg(G.P.NEW))
    L = st.L

    def Jp(v):
        return WK.fd_prod(cx.ops._f, un, fn, v, unl2)

    def Jf(v):
        return jvp_frozen(un, v)

    def Ap(v):
        Jv = Jp(v)
        return FM.A8(L, dt, v, Jv, Jp(Jv))

    def Af(v):
        Jv = Jf(v)
        return FM.A8(L, dt, v, Jv, Jf(Jv))
    rel = WK.rel_l2
    pairs = [("random%d" % i, E.random_unit(un.shape, 9100 + 2 * i), E.random_unit(un.shape, 9101 + 2 * i))
             for i in range(5)]
    nd = [d / G.f_(G._n2(d)) for d in dirs]
    pairs += [("chord%d" % i, nd[2 * i], nd[2 * i + 1]) for i in range(min(5, len(nd) // 2))]
    out = []
    for nm, a, b in pairs:
        r = {"pair": nm}
        for lab, P in (("J_prod", Jp), ("J_frozen", Jf), ("A_prod", Ap), ("A_frozen", Af)):
            Pa, Pb, Pab, P2a = P(a), P(b), P(a + b), P(2.0 * a)
            r[lab + "_additivity"] = rel(Pab, Pa + Pb)
            r[lab + "_homogeneity"] = rel(P2a, 2.0 * Pa)
        out.append(r)
    mx = {k: max(x[k] for x in out) for k in out[0] if k != "pair"}
    return {"per_pair": out, "max": mx, "n_chord_pairs": sum(1 for x in out if x["pair"].startswith("chord"))}


def lockstep(cx, eid, M, nsteps, StepP, StepF, record_dirs=False):
    S6, WK, np = G.S6, G.WK, G.np
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    c = G.P.cfg(G.P.NEW)
    for cls in (StepP, StepF):                               # warm-up (compilation), discarded
        cls(cx, hist0, dt, c).run(phase_diag=False)
        gc.collect()
    dirs = []
    hist = dict(hist0)
    steps = []
    for k in range(1, nsteps + 1):
        uref = cx.march_rk3(hist["un"], ns, hs)              # one-step reference from the same u_n
        rec = {"step": k, "arms": {}}
        res = {}
        for nm, cls in (("prod", StepP), ("frozen", StepF)):
            if nm == "prod" and k == 1 and record_dirs:
                StepP.rec_dirs = dirs
            st = cls(cx, hist, dt, c)
            u, f, q, info = st.run(phase_diag=False)
            StepP.rec_dirs = None
            nrm = st.norm
            res[nm] = (u, f)
            rec["arms"][nm] = {"status": info["status"], "stop": info["stop_fired"], "passes": info["m_outer"],
                               "inner_its_per_pass": [o.get("fgmres_its") for o in info["outer"]],
                               "inner_cap_hits": sum(1 for o in info["outer"] if (o.get("fgmres_its") or 0) >= 100),
                               "G_final_over_G0": info["G_final_over_G0"], "G0": info["G0"],
                               "capped": info.get("capped"), "stalled": info.get("stalled"), "n_f": info["n_f"],
                               "n_jvp": getattr(st, "n_jvp", 0), "n_A": info["n_A"],
                               "t_step_tf": info["t_step_s"] * 1e3 / cx.t_f,
                               "chord_products_tf": info["A_s"] * 1e3 / cx.t_f,
                               "precond_tf": info["Minv_s"] * 1e3 / cx.t_f,
                               "one_step_err": nrm(u - uref) if bool(S6._isfin(u)) else None}
        a, b = rec["arms"]["prod"], rec["arms"]["frozen"]
        d = nrm(res["frozen"][0] - res["prod"][0]) if bool(S6._isfin(res["frozen"][0])) else None
        rec["diff_frozen_vs_prod"] = d
        both = a["stop"] == REL_CLAUSE and b["stop"] == REL_CLAUSE
        rec["both_met_1e-6"] = both
        den = a["one_step_err"] if a["stop"] == REL_CLAUSE else b["one_step_err"]
        rec["diff_over_one_step_err"] = (d / den) if (d is not None and den) else None
        rec["error_relative_pass"] = bool(both and rec["diff_over_one_step_err"] is not None
                                          and rec["diff_over_one_step_err"] <= 0.1)
        steps.append(rec)
        G.write_step(eid, k, rec, os.path.join(LV, "steps"))
        G.log("%s step %d: prod %s %d passes %s G/G0 %.1e | frozen %s %d passes %s G/G0 %.1e | diff/err %s" % (
            eid, k, a["stop"], a["passes"], a["inner_its_per_pass"], a["G_final_over_G0"] or -1, b["stop"],
            b["passes"], b["inner_its_per_pass"], b["G_final_over_G0"] or -1, rec["diff_over_one_step_err"]))
        u0, f0 = res["prod"]
        if not bool(S6._isfin(u0)):
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u0, "fn": f0}
        del res
        gc.collect()
    summ = {}
    for nm in ("prod", "frozen"):
        rs = [s["arms"][nm] for s in steps]
        summ[nm] = {"n_steps": len(rs), "stops": {cl: sum(1 for x in rs if x["stop"] == cl)
                                                  for cl in sorted(set(x["stop"] for x in rs))},
                    "passes_mean": float(np.mean([x["passes"] for x in rs])),
                    "inner_its_mean": float(np.mean([i for x in rs for i in x["inner_its_per_pass"] if i is not None])),
                    "inner_cap_hits": sum(x["inner_cap_hits"] for x in rs), "passes_total": sum(x["passes"] for x in rs),
                    "G_final_over_G0_median": float(np.median([x["G_final_over_G0"] for x in rs])),
                    "t_step_tf_mean": float(np.mean([x["t_step_tf"] for x in rs])),
                    "n_f_mean": float(np.mean([x["n_f"] for x in rs])), "n_jvp_mean": float(np.mean([x["n_jvp"] for x in rs]))}
    return {"steps": steps, "summary": summ, "dirs": dirs, "hist0": hist0, "dt": dt}


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    G._jax_imports()
    import e10_lev as LVm
    G.log("start %s" % eid)
    t0 = time.perf_counter()
    if eid == BL_ID:
        import json
        tg = None
        try:
            tg = json.load(open(epath(TG_ID)))["row"]
        except Exception:
            pass
        n_rel = ((tg or {}).get("summary", {}).get("frozen", {}).get("stops", {}) or {}).get(REL_CLAUSE, 0)
        if n_rel < 8:
            G.write(eid, {"status": "not_run:condition", "why": "frozen arm stopped by the 1e-6 clause on %s of 10 "
                                                                  "Taylor-Green steps (< 8)" % n_rel}, ENT_LV)
            return
        cx = G.WK.Ctx("B2", 64)
        M, ns_ = 5.0, 5
    else:
        cx = G.WK.Ctx("TGVr", 128)
        M, ns_ = 20.0, 10
    modes = LVm.ProductModes(cx)
    if modes.jvp_frozen is None:
        G.write(eid, {"status": "not_run:frozen_unavailable", "notes": modes.notes}, ENT_LV)
        return
    StepP, StepF = make_classes(modes.jvp_frozen)

    def body():
        L = lockstep(cx, eid, M, ns_, StepP, StepF, record_dirs=True)
        lin = lin_tests(cx, L["hist0"], L["dt"], modes.jvp_frozen, L["dirs"])
        tim = modes.timings()
        return {"status": "ok", "M": M, "nsteps": ns_, "linearity": lin, "steps": L["steps"],
                "summary": L["summary"], "timings": tim, "product_modes": modes.notes, "t_f_ms": cx.t_f,
                "unit": cx.unit, "wall_s": time.perf_counter() - t0, "slope": "FD (c = 1e-7), production",
                "design": "lockstep, production arm marches (= the deciding run's trajectory); both arms start each "
                          "step from its history; one-step errors against RK3 from the same u_n"}
    row = G.guarded(body)
    G.write(eid, row, ENT_LV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--entries", action="store_true")
    ap.add_argument("--remaining", action="store_true")
    a = ap.parse_args()
    if a.entries:
        print(" ".join(e.replace("|", "__") for e in entries()))
        return
    if a.remaining:
        print(remaining())
        return
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
