"""E10 Addendum 2 sequencing: confirm the winning combination in combination on the two lever cells before the rerun.
Imports jax only in run_entry -> Slurm GPU job only.
    python e10_confirm.py --entries | --remaining | --verdict       (no jax)
    python e10_confirm.py --entry <id with | as __>
Reads results/rerun_best2/CONFIG.json (the same file the rerun reads: per-case items, preconditioner arm, per-case
tau_in, product mode).  Cells: weak heater 128^3 at 20x and Taylor-Green 64^3 at M = 2, 10 steps.  Lockstep: the
PRODUCTION baseline (e8_step.Step8, E8 configuration, S0, no reuse) marches; the combination starts each step from its
history.  Answer check (user ruling 2026-10-06): |u_combo - u_baseline| <= 0.1 x the baseline's one-step error at step 1
(against RK3 at dt/ceil(M) from the same u_n).  Results: results/rerun_best2/confirm/.
"""
import argparse
import gc
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e10_gpu as G  # noqa: E402

RR2 = os.path.join(G.RES, "rerun_best2")
CF = os.path.join(RR2, "confirm")
ENT = os.path.join(CF, "entries")
CONF = os.path.join(RR2, "CONFIG.json")
CELLS = [("CF|Q1a_128|x20", "Q1a", 128, 20.0), ("CF|TGVr_64|x2", "TGVr", 64, 2.0)]
NSTEPS = 10


def conf():
    try:
        return json.load(open(CONF))
    except Exception:
        return None


def tau_of(c, st):
    t = c.get("tau_in", 1e-3)
    return float(t.get(st, 1e-3)) if isinstance(t, dict) else float(t)


def entries():
    return [x[0] for x in CELLS]


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(e)) else 1 for e in entries())


def verdict():
    out = {}
    for e in entries():
        try:
            out[e] = json.load(open(epath(e)))["row"].get("summary", {}).get("answer_all_pass", False)
        except Exception:
            out[e] = None
    return "pass" if all(v is True for v in out.values()) else ("missing" if any(v is None for v in out.values())
                                                                else "fail")


def run_cell(cx, eid, st, M, c):
    S6, S8, R, WK, np = G.S6, G.S8, G.R, G.WK, G.np
    V = c["per_case"][st]
    v = G.VARIANTS[V]
    vcfg = {"items": v["items"], "rec": v.get("rec")}
    import e10_prec
    e10_prec.install(c.get("prec", "cg1e-3"))
    cls = R.StepR
    notes = {}
    if c.get("product_mode"):
        import e10_lev as LV
        modes = LV.ProductModes(cx)
        notes = modes.notes
        cls = LV.make_step_class(modes, {"mode": c["product_mode"]})
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    t0 = time.perf_counter()
    hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    cfgB = G.P.cfg(G.P.NEW)
    cfgC = G.P.cfg(G.P.NEW, tau_in=tau_of(c, st))

    def combo(hist, mem):
        st_ = cls(cx, hist, dt, cfgC, vcfg)
        u, f, q, info, mo = st_.run(mem)
        return u, info, mo, st_
    G.prod_step(cx, hist0, dt, "S0")                                 # warm-up (compilation), discarded
    combo(hist0, G.init_mem(V, hist0))
    gc.collect()
    mem = G.init_mem(V, hist0)
    hist, uref = dict(hist0), hist0["un"]
    steps, err1 = [], None
    for k in range(1, NSTEPS + 1):
        uref_new = cx.march_rk3(uref, ns, hs)
        ub, fb, qb, sb, stb = G.prod_step(cx, hist, dt, "S0")
        nrm = stb.norm
        if k == 1:
            err1 = nrm(ub - uref_new)
        u, info, mem, stc = combo(hist, mem)
        d = nrm(u - ub)
        rec = {"step": k, "B": {"t_step_tf": sb["t_step_s"] * 1e3 / cx.t_f, "passes": sb["m_outer"], "n_f": sb["n_f"],
                                "new_vectors": sb["new_vectors_total"], "stop": sb["stop_fired"], "err": nrm(ub - uref_new)},
               "combo": {"t_step_tf": info["t_step_s"] * 1e3 / cx.t_f, "passes": info["m_outer"], "n_f": info["n_f"],
                         "new_vectors": info["new_vectors_total"], "stop": info["stop_fired"], "status": info["status"],
                         "capped": info.get("capped"), "err": nrm(u - uref_new),
                         "diff": d, "answer_ratio": d / err1 if err1 else None,
                         "answer_pass": bool(err1 and d <= 0.1 * err1)}}
        steps.append(rec)
        G.write_step(eid, k, rec, os.path.join(CF, "steps"))
        G.log("%s step %d: B %.1f t_f, combo %.1f t_f, answer %.3g" % (eid, k, rec["B"]["t_step_tf"],
                                                                     rec["combo"]["t_step_tf"], rec["combo"]["answer_ratio"]))
        if not bool(S6._isfin(ub)):
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": ub, "fn": fb}
        uref = uref_new
        del u
        gc.collect()
    mean = lambda a, k_: float(np.mean([s[a][k_] for s in steps]))
    summ = {"B_t_step_tf": mean("B", "t_step_tf"), "combo_t_step_tf": mean("combo", "t_step_tf"),
            "B_passes": mean("B", "passes"), "combo_passes": mean("combo", "passes"),
            "B_n_f": mean("B", "n_f"), "combo_n_f": mean("combo", "n_f"),
            "answer_max": max(s["combo"]["answer_ratio"] for s in steps),
            "answer_all_pass": all(s["combo"]["answer_pass"] for s in steps),
            "status_all_ok": all(s["combo"]["status"] == "ok" for s in steps),
            "n_capped": sum(1 for s in steps if s["combo"]["capped"])}
    summ["t_step_change"] = summ["combo_t_step_tf"] / summ["B_t_step_tf"] - 1.0
    return {"status": "ok", "config": c, "variant": V, "tau_in": tau_of(c, st), "M": M, "steps": steps,
            "summary": summ, "err1_B": err1, "product_modes": notes, "t_f_ms": cx.t_f, "unit": cx.unit,
            "wall_s": time.perf_counter() - t0, "slope": "FD (c = 1e-7), production"}


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    c = conf()
    G._jax_imports()
    _, st, gr, M = [x for x in CELLS if x[0] == eid][0]
    G.log("start %s" % eid)
    cx = G.WK.Ctx(st, gr)
    row = G.guarded(run_cell, cx, eid, st, M, c)
    G.write(eid, row, ENT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--entries", action="store_true")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    a = ap.parse_args()
    if a.entries:
        print(" ".join(e.replace("|", "__") for e in entries()))
        return
    if a.remaining:
        print(remaining())
        return
    if a.verdict:
        print(verdict())
        return
    if conf() is None:
        raise SystemExit("CONFIG.json missing")
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
