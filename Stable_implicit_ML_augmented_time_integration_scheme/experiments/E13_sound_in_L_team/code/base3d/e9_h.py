"""E9 Part H (GPU diagnostic only; not the sound-in-L pilot; no production rule changed).  Imports jax only inside
run_entry -> Slurm GPU job only, never the login node.
    python e9_h.py --entries | --remaining          (no jax)
    python e9_h.py --entry <id with | as __>
Results: results/partH/entries/<id>.json (atomic), results/partH/steps/<id>/step_kkk.json, logs/partH_progress.log.

Scheme = the PLAIN new scheme: production e8_step.Step8, E8 configuration (L = heat Jacobian only, option-B weights,
exact-L SBDF2 predictor, heat-only preconditioner, FGMRES(10), tau_in, caps, S0 stop), production norm.  Two arms:
  (a) prod : Step8 unchanged (production G, FD chord) -- marches; its trajectory = the deciding run's
  (b) Gwn  : Step8 whose residual f is the WENO5-Z flux with the nonlinear weights captured at u_n and held fixed
             (e9_frozen_primal: separate residual instance, reconstruct_xi wrapped in memory), chord product = the exact
             JVP of that flux at u_n (= the lever-3a frozen-weight JVP); full f(u_{n+1}) returned for the history.
             ONE change vs (a): the residual's flux (norm NOT floored).
Lockstep (as E10 lever 3T): each step both arms start from the production arm's history.
H1 (on the Taylor-Green 128^3 deciding-run start state, u_n = RK3 to dt from the stored state): make_frozen_primal
   self-check (capture vs production f; fwn at the capture point), use-mode linearity (additivity + homogeneity on 3
   random pairs), JIT cache size across two states (u_n and RK3-advanced u_n), call-count consistency.
H2 Taylor-Green 128^3, M = 20, 10 steps.  Per step and arm: passes, inner its per pass, inner-cap hits, stop clause,
   final |G|/|G0|, cost in t_f (step wall / t_f), f and JVP counts; one-step error vs RK3 at dt/ceil(M) from the same
   u_n (production norm); |u_Gwn - u_prod| / one-step error.  Step 1 also: a TIGHT production-G solve (stop only on
   |G| <= 1e-8 |G0|, floor clause off, outer cap 20) -> if reached, weight lag = |u_Gwn - u_full| / one-step error.
   Timings: t_f, t_fwn / t_f, t_jvp_frozen / t_f, t_capture / t_f.
H3 Blast 64^3, M = 5, 5 steps, same arms -- only if arm (b) stopped by the 1e-6 clause on >= 8 of the 10 H2 steps."""
import argparse
import gc
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(E9)
E10_CODE = os.path.join(EXP, "E10_step_reuse", "code")
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
RES = os.path.join(E9, "results", "partH")
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
LOGS = os.path.join(E9, "logs")
TG_ID, BL_ID = "H2|TGVr_128|x20", "H2|B2_64|x5"    # v2 ids: the first run (job 25112506, wrapper error) keeps "H|..."
REL = "S0_rel1e-6"


def entries():
    return [TG_ID, BL_ID]


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(e)) else 1 for e in entries())


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "partH_progress.log"), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


def provenance():
    import hashlib
    out = {}
    for d, names in ((HERE, ("e9_h.py", "e9_frozen_primal_v2.py", "e9_h.slurm")), (E10_CODE, ("e10_gpu.py", "e10_lev.py")),
                     (E8_CODE, ("e8_step.py", "e8_scheme.py", "e8_formulas.py", "e8_weights.py", "e8_worker.py"))):
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                out[n] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def write(eid, row):
    os.makedirs(ENT, exist_ok=True)
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now(),
           "code_sha256": provenance()}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def write_step(eid, k, rec):
    d = os.path.join(STEPS, eid.replace("|", "__"))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "step_%03d.json" % k)
    with open(p + ".tmp", "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


# ================================================================================================ jax part
def _imports():
    for p in (E8_CODE, E10_CODE, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import e8_paths as P
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES, "e8_redirect_histories")), ("STEPS_DIR", os.path.join(RES, "e8_redirect_steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES, "attempts")), ("CLAIMS_DIR", os.path.join(RES, "claims")),
                 ("LOGS_DIR", LOGS), ("PROGRESS_LOG", os.path.join(LOGS, "partH_e8_redirect.log")),
                 ("STOP_FILE", os.path.join(RES, "STOP"))):
        setattr(P, k, v)                      # in-memory redirect: nothing written into E8 or E10 folders
    import e10_gpu as G
    G._jax_imports(redirect=False)            # helper imports only (E10 folders are not written: we never call G.write/log)
    import e9_frozen_primal_v2 as FP      # portable wrapper (s_, _dr, eps, _cr only)
    return G, FP


def py(x):
    import numpy as np
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    try:
        import jax
        if isinstance(x, jax.Array) and x.ndim == 0:
            return float(x)
    except Exception:
        pass
    return x


def make_step_gwn(G, fp):
    S8 = G.S8

    class StepGwn(S8.Step8):
        n_jvp = 0

        def __init__(self, cx, hist, dt, c):
            super().__init__(cx, hist, dt, c)
            _, self.Wn = fp["capture"](self.un)

        def f(self, u):
            self.nf += 1
            return fp["fwn"](u, self.Wn)

        def jfd_n(self, v):
            self.n_jvp += 1
            return fp["jvp"](self.un, v, self.Wn)

        def run(self, phase_diag=True):
            u, fu, Jfu, info = S8.Step8.run(self, phase_diag)
            if bool(G.S6._isfin(u)):
                fu = self.ops._f(u)            # full f(u_{n+1}) for the next step's history
                self.nf += 1
                info["n_f"] = self.nf
            return u, fu, Jfu, info
    return StepGwn


class TightS0:
    """Stop only on |G| <= 1e-8 |G0| (the floor clause is off) -- used for ONE reference solve, not as a rule."""
    def __init__(self, g0, rel=1e-8, fac=10.0):
        self.g0, self.rel, self.fac, self.floor, self.stall_pass = float(g0), rel, fac, None, None
        self.hist = [float(g0)]

    def update(self, g):
        import numpy as np
        self.hist.append(float(g))
        thr = self.rel * self.g0
        if not np.isfinite(g):
            return False, None, thr
        return (True, "tight_rel1e-8", thr) if g <= thr else (False, None, thr)


def h1(G, FP, cx, hist0, fp):
    E, jnp, np = G.E, G.jnp, G.np
    un = hist0["un"]
    sc = dict(fp["self_check"])
    _, W = fp["capture"](un)
    rel = G.WK.rel_l2
    lin = []
    for i in range(3):
        a = E.random_unit(un.shape, 7100 + 2 * i) * 1e-6 * G.f_(G._n2(un))
        b = E.random_unit(un.shape, 7101 + 2 * i) * 1e-6 * G.f_(G._n2(un))
        f0 = fp["fwn"](un, W)
        fa, fb, fab, f2a = fp["fwn"](un + a, W) - f0, fp["fwn"](un + b, W) - f0, fp["fwn"](un + a + b, W) - f0, \
            fp["fwn"](un + 2 * a, W) - f0
        ja, jb, jab = fp["jvp"](un, a, W), fp["jvp"](un, b, W), fp["jvp"](un, a + b, W)
        lin.append({"fwn_additivity": rel(fab, fa + fb), "fwn_homogeneity": rel(f2a, 2 * fa),
                    "jvp_additivity": rel(jab, ja + jb), "fwn_increment_vs_jvp": rel(fa, ja)})
    n0 = (fp["fwn"]._cache_size(), fp["jvp"]._cache_size(), fp["capture"]._cache_size())
    u2 = cx.march_rk3(un, 3, cx.S.h_rk3)
    _, W2 = fp["capture"](u2)
    y2 = fp["fwn"](u2, W2)
    j2 = fp["jvp"](u2, un, W2)
    n1 = (fp["fwn"]._cache_size(), fp["jvp"]._cache_size(), fp["capture"]._cache_size())
    sc2 = {"capture_state2_vs_production_f_rel": rel(fp["capture"](u2)[0], cx.ops._f(u2)),
           "fwn_state2_vs_production_f_rel": rel(y2, cx.ops._f(u2)),
           "weights_differ_between_states_max": float(max(jnp.max(jnp.abs(a - b)) for a, b in zip(W, W2)))}
    return {"self_check": sc, "linearity": lin, "linearity_max": {k: max(x[k] for x in lin) for k in lin[0]},
            "jit_cache_sizes_fwn_jvp_capture_before": n0, "after_second_state": n1,
            "jit_stable": bool(n0 == n1), "state2": sc2, "n_weight_arrays": len(W)}


def timings(G, cx, fp, un, W):
    E = G.E
    v = E.random_unit(un.shape, 991)
    out = {}
    for nm, fn in (("fwn", lambda: fp["fwn"](un, W)), ("jvp_frozen", lambda: fp["jvp"](un, v, W)),
                   ("capture", lambda: fp["capture"](un)), ("f_production", lambda: cx.ops._f(un)),
                   ("jvp_production_stable", lambda: cx.ops._jC(un, v))):
        r, _ = E.time_callable(fn, ntimed=10)
        out["t_%s_over_tf" % nm] = (r["mean_ms"] / cx.t_f) if r.get("mean_ms") else None
    out["t_f_ms"] = cx.t_f
    return out


def lockstep(G, cx, eid, M, nsteps, StepGwn, fp, tight_first=True):
    S6, S8, WK, np = G.S6, G.S8, G.WK, G.np
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    c = G.P.cfg(G.P.NEW)
    for cls in (S8.Step8, StepGwn):                          # warm-up (compilation), discarded
        cls(cx, hist0, dt, c).run(phase_diag=False)
        gc.collect()
    hist = dict(hist0)
    steps = []
    for k in range(1, nsteps + 1):
        uref = cx.march_rk3(hist["un"], ns, hs)
        rec = {"step": k, "arms": {}}
        res = {}
        for nm, cls in (("prod", S8.Step8), ("Gwn", StepGwn)):
            st = cls(cx, hist, dt, c)
            u, f, q, info = st.run(phase_diag=False)
            nrm = st.norm
            res[nm] = (u, f)
            rec["arms"][nm] = {"status": info["status"], "stop": info["stop_fired"], "passes": info["m_outer"],
                               "inner_its_per_pass": [o.get("fgmres_its") for o in info["outer"]],
                               "inner_cap_hits": sum(1 for o in info["outer"] if (o.get("fgmres_its") or 0) >= 100),
                               "G_final_over_G0": info["G_final_over_G0"], "G_over_G0_per_pass":
                                   [o.get("G_over_G0") for o in info["outer"]], "G0": info["G0"],
                               "S0_floor_over_G0": info.get("S0_floor_over_G0"), "capped": info.get("capped"),
                               "stalled": info.get("stalled"), "n_f": info["n_f"], "n_jvp": getattr(st, "n_jvp", 0),
                               "n_A": info["n_A"], "t_step_tf": info["t_step_s"] * 1e3 / cx.t_f,
                               "chord_products_tf": info["A_s"] * 1e3 / cx.t_f, "precond_tf": info["Minv_s"] * 1e3 / cx.t_f,
                               "one_step_err": nrm(u - uref) if bool(S6._isfin(u)) else None}
            if k == 1 and nm == "prod" and tight_first:
                saved = S8.S0Rule
                S8.S0Rule = TightS0
                try:
                    ct = dict(c, outer_cap=20)
                    stt = S8.Step8(cx, hist, dt, ct)
                    ut, _, _, it = stt.run(phase_diag=False)
                finally:
                    S8.S0Rule = saved
                rec["tight_full"] = {"stop": it["stop_fired"], "passes": it["m_outer"], "G_final_over_G0": it["G_final_over_G0"],
                                     "inner_its_per_pass": [o.get("fgmres_its") for o in it["outer"]],
                                     "reached_1e-6": bool(it["G_final_over_G0"] is not None and it["G_final_over_G0"] <= 1e-6),
                                     "t_tf": it["t_step_s"] * 1e3 / cx.t_f}
                res["tight"] = (ut, None)
        a, b = rec["arms"]["prod"], rec["arms"]["Gwn"]
        nrm = st.norm                                          # Norm of u_n (identical for both arms)
        if bool(S6._isfin(res["Gwn"][0])):
            d = nrm(res["Gwn"][0] - res["prod"][0])
            rec["diff_Gwn_vs_prod"] = d
            den = b["one_step_err"]
            rec["diff_Gwn_vs_prod_over_one_step_err"] = d / den if den else None
            if "tight" in res and bool(S6._isfin(res["tight"][0])):
                dt_ = nrm(res["Gwn"][0] - res["tight"][0])
                rec["weight_lag_vs_tight_full"] = dt_
                rec["weight_lag_over_one_step_err"] = dt_ / den if den else None
                rec["weight_lag_valid"] = rec["tight_full"]["reached_1e-6"]
        steps.append(rec)
        write_step(eid, k, py(rec))
        log("%s step %d: prod %s %d passes caps %d G/G0 %.1e err %.2e | Gwn %s %d passes caps %d G/G0 %.1e err %.2e | "
            "diff/err %s" % (eid, k, a["stop"], a["passes"], a["inner_cap_hits"], a["G_final_over_G0"] or -1,
                             a["one_step_err"] or -1, b["stop"], b["passes"], b["inner_cap_hits"],
                             b["G_final_over_G0"] or -1, b["one_step_err"] or -1, rec.get("diff_Gwn_vs_prod_over_one_step_err")))
        u0, f0 = res["prod"]
        if not bool(S6._isfin(u0)):
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u0, "fn": f0}
        del res
        gc.collect()
    summ = {}
    for nm in ("prod", "Gwn"):
        rs = [s["arms"][nm] for s in steps]
        summ[nm] = {"n_steps": len(rs), "stops": {cl: sum(1 for x in rs if x["stop"] == cl) for cl in sorted(set(x["stop"] for x in rs))},
                    "passes_mean": float(np.mean([x["passes"] for x in rs])),
                    "inner_its_mean": float(np.mean([i for x in rs for i in x["inner_its_per_pass"] if i is not None] or [0])),
                    "inner_cap_hits": sum(x["inner_cap_hits"] for x in rs), "passes_total": sum(x["passes"] for x in rs),
                    "G_final_over_G0_median": float(np.median([x["G_final_over_G0"] for x in rs if x["G_final_over_G0"] is not None])),
                    "t_step_tf_mean": float(np.mean([x["t_step_tf"] for x in rs])),
                    "one_step_err_median": float(np.median([x["one_step_err"] for x in rs if x["one_step_err"] is not None]))}
    return {"steps": steps, "summary": summ, "hist0": hist0, "dt": dt}


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    G, FP = _imports()
    log("start %s" % eid)
    t0 = time.perf_counter()
    if eid == BL_ID:
        tg = None
        try:
            tg = json.load(open(epath(TG_ID)))["row"]
        except Exception:
            pass
        n_rel = ((tg or {}).get("summary", {}).get("Gwn", {}).get("stops", {}) or {}).get(REL, 0)
        if n_rel < 8:
            write(eid, {"status": "not_run:condition", "why": "Gwn arm stopped by the 1e-6 clause on %s of 10 "
                                                               "Taylor-Green steps (< 8)" % n_rel})
            return
        cx = G.WK.Ctx("B2", 64)
        M, ns_ = 5.0, 5
    else:
        cx = G.WK.Ctx("TGVr", 128)
        M, ns_ = 20.0, 10

    def body():
        fp = FP.make_frozen_primal(cx)
        sc0 = fp["self_check"]                         # GPU smoke on the first call: fail fast on a wiring error
        log("%s frozen-primal self-check %s" % (eid, json.dumps(sc0)))
        if not (sc0["capture_equals_production_f_rel"] <= 1e-10 and sc0["fwn_at_capture_point_rel"] <= 1e-10):
            return {"status": "error:self_check", "self_check": sc0,
                    "why": "capture or fwn does not reproduce the production f at u (threshold 1e-10)"}
        StepGwn = make_step_gwn(G, fp)
        out = {"status": "ok", "M": M, "nsteps": ns_, "t_f_ms": cx.t_f, "slope": "FD (c = 1e-7), production",
               "design": "lockstep; production arm marches (= the deciding run's trajectory); both arms start each step "
                         "from its history; one-step errors vs RK3 at dt/ceil(M) from the same u_n; production norm"}
        h_ = cx.S.h_rk3 * M
        hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, G.WK.nsub_of(M), h_ / G.WK.nsub_of(M)))
        if eid == TG_ID:
            out["H1"] = py(h1(G, FP, cx, hist0, fp))
            log("H1 %s" % json.dumps(out["H1"]["linearity_max"]))
        _, Wn = fp["capture"](hist0["un"])
        out["timings"] = py(timings(G, cx, fp, hist0["un"], Wn))
        L = lockstep(G, cx, eid, M, ns_, StepGwn, fp, tight_first=True)
        out["steps"] = py(L["steps"])
        out["summary"] = py(L["summary"])
        out["wall_s"] = time.perf_counter() - t0
        return out
    try:
        row = body()
    except Exception as ex:
        row = {"status": "error", "error": repr(ex), "trace": traceback.format_exc()}
    write(eid, row)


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
