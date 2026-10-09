"""E10 rerun stage (user request 2026-10-06, conditional): every new-scheme test of E8 (L = heat Jacobian only) re-run
with the best reuse combination under the ERROR-RELATIVE answer check (user ruling 2026-10-06).  Results in
results/rerun_best (entry ids E10R|...).  Imports jax only inside run_entry -> Slurm GPU jobs only, never the login node.
    python e10_rerun.py --entry <id with | replaced by __>
    python e10_rerun.py --remaining | --entries          (no jax)
The variant is read from results/rerun_best/BEST.json (written by the coordinator-side check, before submission).

How: E8's own march driver (e8_worker.run_march: same start state, same RK3 reference at dt/ceil(M), same per-step
record, E4 grid-scale log on the deciding runs) and order test (e8_worker.run_G_ORDER) are called UNCHANGED; only the
step they call is swapped, in memory, for e10_reuse.StepR with the chosen items:
  run_march -> e8_worker.step_once is replaced by a wrapper that runs StepR, carries the variant's cross-step memory
              (reset whenever the history is a start history: it has Jfn and no u_{n-2}), and adapts the info keys;
  run_G_ORDER -> e8_worker.S8 is replaced by a copy whose Step8 is an adapter around StepR (arm T9 = |G| <= 1e-9 |G0|
              with no floor clause, emulated by S0Rule(rel=1e-9, fac=0)).
Shadow (comparison, outside the timers): at step 1 and at the final step the PLAIN production step (e8_step.Step8, E8
configuration) is run from the variant's own history; |u - u_plain| is divided by the plain step-1 error against the
reference (RK3 at dt/ceil(M) from the same u_n) = the error-relative check.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e10_gpu as G  # noqa: E402

RR = os.path.join(G.RES, "rerun_best")
ENT_R = os.path.join(RR, "entries")
BEST = os.path.join(RR, "BEST.json")


def mt(M):
    return ("%g" % M).replace(".", "p")


def cell_list():
    """(state, grid, M, nsteps, plain entry id, plain results sub, e4)"""
    C = []
    for M in (10, 20, 30, 40):
        C.append(("Q1a", 128, M, 50, "E8H|Q1a_128|x%s|new-S0|n50" % mt(M), "", False))
    C.append(("Q1a", 128, 20, 200, "E8L|Q1a_128|x20|new-S0|n200", "", False))
    for M in (10, 20, 30):
        C.append(("H1", 128, M, 50, "E8H|H1_128|x%s|new-S0|n50" % mt(M), "", False))
    C.append(("H1", 128, 90, 50, "E8N|H1_128|x90|new-S0|n50", "strong90", False))
    for M in (20, 30):
        C.append(("Q1a", 64, M, 50, "E8H|Q1a_64|x%s|new-S0|n50" % mt(M), "", False))
    for M in (1, 1.5, 2):
        C.append(("TGVr", 64, M, 50, "E8T|TGVr_64|x%s|new-S0|n50" % mt(M), "", False))
    C.append(("TGVr", 64, 3, 10, "E8T|TGVr_64|x3|new-S0|n10", "", False))
    for M in (1, 2):
        C.append(("TGVr", 128, M, 20, "E8T|TGVr_128|x%s|new-S0|n20" % mt(M), "", False))
    for M in (0.5, 1):
        C.append(("B2", 64, M, 50, "E8B|B2_64|x%s|new-S0|n50" % mt(M), "", False))
    C.append(("B2", 128, 1, 10, "E8B|B2_128|x1|new-S0|n10", "", False))
    for st, g, M, n in (("TGVr", 128, 20, 200), ("TGVr", 128, 30, 200), ("TGVr", 64, 10, 200), ("B2", 64, 5, 50),
                        ("B2", 128, 10, 50)):
        C.append((st, g, M, n, "E8E|%s_%d|x%s|new-S0|n%d" % (st, g, mt(M), n), "decide", True))
    return C


def best():
    try:
        return json.load(open(BEST))["variant"]
    except Exception:
        return None


def entries():
    v = best() or "UNSET"
    E = []
    for st, g, M, n, pe, ps, e4 in cell_list():
        E.append({"entry_id": "E10R|%s_%d|x%s|best-%s|n%d" % (st, g, mt(M), v, n), "kind": "MARCH", "state": st,
                  "grid": g, "variant": None, "h_mult": float(M), "nsteps": n, "e4": e4, "plain_eid": pe,
                  "plain_sub": ps, "section": "rerun_best", "label": "rerun with best reuse combination %s" % v,
                  "scheme": "new", "arm": "S0"})
    E.append({"entry_id": "E10R|order|Q1a_128|kappa_over_100|best-%s" % v, "kind": "G_ORDER", "state": "Q1a",
              "grid": 128, "variant": "kappa/100", "mults": [1, 2, 4, 8], "T_end_hrk3": 64,
              "plain_eid": "E8G|order|Q1a_128|kappa_over_100", "plain_sub": "*", "section": "rerun_best order"})
    return E


def epath(eid):
    return os.path.join(ENT_R, G_safe(eid) + ".json")


def G_safe(eid):
    import re
    return re.sub(r"[^A-Za-z0-9_.=-]", "_", eid.replace("|", "__"))


def remaining():
    return sum(0 if os.path.exists(epath(e["entry_id"])) else 1 for e in entries())


# ================================================================================================ jax part
def setup():
    G._jax_imports()
    P, WK, R, S8 = G.P, G.WK, G.R, G.S8
    for k, v in (("RESULTS_DIR", RR), ("ENTRIES_DIR", ENT_R), ("HIST_DIR", os.path.join(RR, "histories")),
                 ("STEPS_DIR", os.path.join(RR, "steps")), ("PROGRESS_LOG", os.path.join(G.LOGS, "rerun_progress.log"))):
        setattr(P, k, v)
    V = best()
    assert V in G.VARIANTS and "items" in G.VARIANTS[V], V
    vcfg = {"items": G.VARIANTS[V]["items"], "rec": G.VARIANTS[V].get("rec")}
    ARM = {"arm": "S0"}
    S = {"mem": None, "k": 0, "stash": {}, "shadow": {}}

    def S0R(g0):
        return S8.S0Rule(g0, rel=1e-9, fac=0.0) if ARM["arm"] == "T9" else S8.S0Rule(g0)
    shim = types.SimpleNamespace(**{k: getattr(S8, k) for k in dir(S8) if not k.startswith("__")})
    shim.S0Rule = S0R
    R.S8 = shim                                             # StepR.run resolves S8.* through this module global

    def run_variant(cx, hist, dt, c):
        ARM["arm"] = c.get("arm", "S0")
        if "Jfn" in hist and hist.get("un2") is None:
            S["mem"] = G.init_mem(V, hist)                    # start history: fresh cross-step memory
        st = R.StepR(cx, hist, dt, c, vcfg)
        u, f, q, info, mo = st.run(S["mem"])
        S["mem"] = mo
        ph = info["phases_s"]
        info["G_norms"] = info["G_norms_true"]
        info["fgmres_its_total"] = info["new_vectors_total"]
        info["cost_split_s"] = {"predictor": ph.get("a_history", 0.0) + ph.get("b_predictor", 0.0),
                                "residual": ph.get("c_F", 0.0) + ph.get("h_G0", 0.0) + ph.get("k_G", 0.0),
                                "inner": ph.get("i_solve", 0.0) + ph.get("d_refresh", 0.0),
                                "setup": ph.get("g_build", 0.0)}
        return u, f, q, info, st

    def step_once(cx, e, hist, dt, phase_diag=True):
        c = e["cfg"]
        if not phase_diag:                                    # E8's untimed warm-up step: memory discarded
            u, f, q, info, st = run_variant(cx, hist, dt, c)
            S["mem"] = None
            return u, f, info, st.norm, st
        S["k"] += 1
        k = S["k"]
        u, f, q, info, st = run_variant(cx, hist, dt, c)
        S["stash"][k] = {kk: info.get(kk) for kk in ("f_by_purpose", "n_f_diag", "new_vectors_per_pass", "n_true_G",
                                                     "accept_fail_after_linear_stop", "kept_cap_hit", "item5_applied",
                                                     "item4b_applied", "refresh", "orth_total", "n_L_diag")}
        S["stash"][k]["outer_reuse"] = [{kk: o.get(kk) for kk in ("k", "rhs", "new_vectors", "proj_ratio", "G_lin",
                                                                  "G_true", "chord_defect", "contraction_true")}
                                        for o in info["outer"]]
        if (k == 1 or k == int(e["nsteps"])) and bool(G.S6._isfin(u)):
            nrm = st.norm
            st8 = S8.Step8(cx, hist, dt, c)
            up, fp, qp, ip = st8.run(phase_diag=False)
            rec = {"step": k, "diff_vs_plain": nrm(u - up), "plain_n_f": ip["n_f"], "plain_passes": ip["m_outer"],
                   "plain_t_step_s": ip["t_step_s"], "plain_status": ip["status"],
                   "plain_G_final_over_G0": ip["G_final_over_G0"]}
            if k == 1:
                ns = WK.nsub_of(e["h_mult"])
                uref1 = cx.march_rk3(hist["un"], ns, float(e["h_mult"]) * cx.S.h_rk3 / ns)
                rec["plain_err1"] = nrm(up - uref1)
                rec["variant_err1"] = nrm(u - uref1)
                S["err1"] = rec["plain_err1"]
            e1 = S.get("err1")
            rec["error_relative"] = rec["diff_vs_plain"] / e1 if e1 else None
            rec["error_relative_pass"] = bool(e1 and rec["diff_vs_plain"] <= 0.1 * e1)
            S["shadow"][k] = rec
            del up, fp, qp, st8
            gc.collect()
        return u, f, info, st.norm, st

    class OrderStep:
        """Adapter: the Step8 interface run_G_ORDER uses, backed by StepR with the variant's cross-step memory."""

        def __init__(self, cx, hist, dt, c):
            self.a = (cx, hist, dt, c)

        def run(self, phase_diag=False):
            u, f, q, info, st = run_variant(*self.a)
            return u, f, q, info
    oshim = types.SimpleNamespace(**{k: getattr(S8, k) for k in dir(S8) if not k.startswith("__")})
    oshim.Step8 = OrderStep
    WK.step_once = step_once
    WK.S8 = oshim                                           # only run_G_ORDER constructs S8.Step8 inside e8_worker
    return V, S


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    V, S = setup()
    WK = G.WK
    e = [x for x in entries() if x["entry_id"] == eid][0]
    if e["kind"] == "MARCH":
        e["cfg"] = G.P.cfg(G.P.NEW)
    WK.progress("start %s" % eid)
    try:
        cx = WK.Ctx(e["state"], e["grid"], e.get("variant"))
    except Exception as ex:
        WK.record(e, {"status": "error:context:%s" % type(ex).__name__},
                  {"error": str(ex)[:400], "traceback": traceback.format_exc()[-3000:]}, {"reused": WK.reused_shas()})
        return
    row, extra = WK.guarded(WK.run_one, cx, e)
    for s in row.get("steps") or []:
        s["reuse"] = S["stash"].get(s["step"])
    row["rerun"] = {"variant": V, "variant_items": G.VARIANTS[V]["items"], "variant_rec": G.VARIANTS[V].get("rec"),
                    "shadow": S["shadow"], "plain_eid": e.get("plain_eid"), "plain_sub": e.get("plain_sub"),
                    "slope": "FD (c = 1e-7), production", "e10_code_sha256": G.provenance()}
    extra.setdefault("unit", cx.unit)
    WK.record(e, row, extra, cx.ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--entries", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining() if best() else -1)
        return
    if a.entries:
        print(" ".join(e["entry_id"].replace("|", "__") for e in entries()))
        return
    if best() is None:
        raise SystemExit("BEST.json missing: the rerun stage is conditional and was not released")
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
