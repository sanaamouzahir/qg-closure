"""E10 Addendum 2026-10-06 (user approved), parts A and B.  Imports jax only in run_entry -> Slurm GPU job only.
    python e10_ab.py --entry <id with | as __>     run one entry (skipped if recorded)
    python e10_ab.py --entries | --remaining       (no jax)
Results: results/ab/entries.

A. Preconditioner arms.  Scheme = implicit slope, heat-only L, S0, PER-CASE reuse combination (items 1+2+3+5 on the
   heaters, item 1 alone on Taylor-Green), e10_reuse.StepR.  Only the heat preconditioner M = (I - gamma dt L_k)^5
   changes: each factor solved by Jacobi-CG either to tau_CG in {1e-3 (production), 1e-2, 1e-1} or with a FIXED 1, 2 or
   3 iterations (tol = 0, maxit = k: e6_core Kernels.cg stops at k < maxit).  Lockstep: the 1e-3 arm marches; every arm
   starts each step from that history; answer check = |u_arm - u_1e-3| / (1e-3 arm's one-step error at step 1 against
   RK3 at dt/ceil(M) from the same u_n) <= 0.1.
B. Blast double-start check.  Production step (e8_step.Step8, E8 configuration) from the stored blast 64^3 state at M = 1,
   three starts (pred exactL_pc / ab2 / un), stop S0 and again T9 (|G| <= 1e-9 |G0|, 50-pass cap).  Pairwise spread in
   the scheme norm / one-step error; |G|/|G0|; positivity-limiter cells = cells where f with the lane's positivity
   limiter differs from f without it (same case, same heater/t/dt), per answer; where the answers differ.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e10_gpu as G  # noqa: E402

AB = os.path.join(G.RES, "ab")
ENT_AB = os.path.join(AB, "entries")
ARMS = [("cg1e-3", 1e-3, None), ("cg1e-2", 1e-2, None), ("cg1e-1", 1e-1, None),
        ("it1", 0.0, 1), ("it2", 0.0, 2), ("it3", 0.0, 3)]
A_CELLS = [("A|Q1a_128|x20", "Q1a", 128, 20.0, "V1235"), ("A|H1_128|x20", "H1", 128, 20.0, "V1235"),
           ("A|TGVr_64|x2", "TGVr", 64, 2.0, "V1")]
B_ID = "B|B2_64|x1"
NSTEPS = 10


def entries():
    return [c[0] for c in A_CELLS] + [B_ID]


def epath(eid):
    return os.path.join(ENT_AB, eid.replace("|", "__") + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(e)) else 1 for e in entries())


# ================================================================================================ jax part
def make_arm_mheat(S6, jnp, C):
    class MHeatArm(S6.MHeat):
        """Production MHeat with the CG stop changed per arm (tau, fixed iteration count)."""
        arm = ("cg1e-3", 1e-3, None)

        def apply(self, v, tau=None):
            _, atau, amax = self.arm
            er, kern = self.er, self.kern
            z = v
            rec = []
            maxit = C.INNER_MAXIT if amax is None else int(amax)
            for _ in range(5):
                rhs = z[4]
                y, its, rel = kern.cg(er.params, self.c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(float(atau)),
                                      jnp.asarray(maxit), self.dS, jnp.asarray(True))
                z = z.at[4].set(er.D * y)
                rec.append([int(its), S6.f_(rel)])
            self.log.append(rec)
            return z
    return MHeatArm


def run_A(cx, eid, M, vname):
    S6, S8, R, WK, jnp, C = G.S6, G.S8, G.R, G.WK, G.jnp, G.C
    MHeatArm = make_arm_mheat(S6, jnp, C)
    R.MHeat = MHeatArm                                       # StepR.run resolves MHeat through this module global
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    t0 = time.perf_counter()
    hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    v = G.VARIANTS[vname]
    vcfg = {"items": v["items"], "rec": v.get("rec")}
    c = G.P.cfg(G.P.NEW)

    def step(arm, hist, mem):
        MHeatArm.arm = arm
        st = R.StepR(cx, hist, dt, c, vcfg)
        u, f, q, info, mo = st.run(mem)
        return u, f, info, mo, st
    for arm in ARMS:                                         # untimed warm-up per arm (compilation), discarded
        step(arm, hist0, G.init_mem(vname, hist0))
        gc.collect()
    mems = {a[0]: G.init_mem(vname, hist0) for a in ARMS}
    hist, uref = dict(hist0), hist0["un"]
    unit = cx.unit
    tL = float(unit.get("t_L_exact_ms") or 0.0)
    steps, err1, status = [], None, "ok"
    for k in range(1, NSTEPS + 1):
        uref_new = cx.march_rk3(uref, ns, hs)
        rec = {"step": k, "arms": {}}
        u0 = f0 = None
        for arm in ARMS:
            u, f, info, mo, st = step(arm, hist, mems[arm[0]])
            mems[arm[0]] = mo
            nrm = st.norm
            nv = max(info["new_vectors_total"], 1)
            isolve = info["phases_s"].get("i_solve", 0.0)
            orth = max(isolve - info["A_s"] - info["Minv_s"], 0.0)
            r = {"status": info["status"], "passes": info["m_outer"], "capped": info.get("capped"),
                 "stalled": info.get("stalled"), "new_vectors_per_pass": info["new_vectors_per_pass"],
                 "new_vectors": info["new_vectors_total"], "n_f": info["n_f"], "n_L": info["n_L"],
                 "n_Minv": info["n_Minv"], "cg_its_step": info["cg_its_heat"],
                 "cg_its_per_factor": info["cg_its_heat"] / max(5 * info["n_Minv"], 1),
                 "t_step_tf": info["t_step_s"] * 1e3 / cx.t_f,
                 "per_vector_tf": {"products_incl_their_L": info["A_s"] * 1e3 / cx.t_f / nv,
                                   "CG": info["Minv_s"] * 1e3 / cx.t_f / nv,
                                   "orth_and_bookkeeping": orth * 1e3 / cx.t_f / nv,
                                   "L_all_est": info["n_L"] * tL / cx.t_f / nv},
                 "G_final_over_G0": info["G_final_over_G0"], "err": nrm(u - uref_new)}
            if arm[0] == "cg1e-3":
                u0, f0 = u, f
                if k == 1:
                    err1 = nrm(u - uref_new)
            else:
                d = nrm(u - u0)
                r["diff_vs_1e-3"] = d
                r["answer_ratio"] = d / err1 if err1 else None
                r["answer_pass"] = bool(err1 and d <= 0.1 * err1)
            rec["arms"][arm[0]] = r
            if arm[0] != "cg1e-3":
                del u, f
            gc.collect()
        rec["err1_1e-3"] = err1
        steps.append(rec)
        G.write_step(eid, k, rec, os.path.join(AB, "steps"))
        G.log("%s step %d arms: %s" % (eid, k, {a: (rr["passes"], rr["new_vectors"], rr["cg_its_step"],
                                                    round(rr["t_step_tf"], 1), rr.get("answer_ratio"))
                                               for a, rr in rec["arms"].items()}))
        if not bool(S6._isfin(u0)):
            status = "nonfinite_reference_arm"
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u0, "fn": f0}
        uref = uref_new
    summ = {}
    for a in ARMS:
        rs = [s["arms"][a[0]] for s in steps]
        mean = lambda key: sum(x[key] for x in rs) / len(rs)
        summ[a[0]] = {"passes": mean("passes"), "new_vectors": mean("new_vectors"), "cg_its_step": mean("cg_its_step"),
                      "cg_its_per_factor": mean("cg_its_per_factor"), "t_step_tf": mean("t_step_tf"),
                      "n_f": mean("n_f"), "n_capped": sum(1 for x in rs if x["capped"]),
                      "per_vector_tf": {kk: sum(x["per_vector_tf"][kk] for x in rs) / len(rs)
                                        for kk in rs[0]["per_vector_tf"]},
                      "answer_max": None if a[0] == "cg1e-3" else max(x["answer_ratio"] for x in rs),
                      "answer_all_pass": True if a[0] == "cg1e-3" else all(x["answer_pass"] for x in rs),
                      "status_all_ok": all(x["status"] == "ok" for x in rs)}
    return {"status": status, "M": M, "dt": dt, "variant": vname, "items": v["items"], "arms": [a[0] for a in ARMS],
            "steps": steps, "summary": summ, "err1_1e-3": err1, "t_f_ms": cx.t_f, "unit": unit,
            "wall_s": time.perf_counter() - t0, "slope": "FD (c = 1e-7), production"}


def run_B(cx):
    S6, S8, WK, jnp, np = G.S6, G.S8, G.WK, G.jnp, G.np
    M = 1.0
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    u0 = cx.S.u
    hist = cx.start_hist(u0, cx.march_rk3(u0, ns, dt / ns))
    un = hist["un"]
    uref = cx.march_rk3(un, ns, dt / ns)
    nrm = S6.Norm(un)
    # limiter-off residual (same case / heater / t / dt), for the limiter-cell map
    lim0 = cx.S.lane_limiters
    cx.S.lane_limiters = "off"
    try:
        Roff = cx.S.residual("C", True)
    finally:
        cx.S.lane_limiters = lim0
    f_on, f_off = cx.ops._f, jax_jit(Roff.f)
    w = nrm.w

    def limiter_cells(u):
        d = np.asarray(jnp.abs(f_on(u) - f_off(u)) * w)
        sc = np.asarray(jnp.abs(f_on(u)) * w).max()
        act = d > 1e-12 * sc
        return {"cells_any_field": int(act.any(axis=0).sum()), "per_field": [int(x) for x in act.reshape(5, -1).sum(1)],
                "mask": act.any(axis=0)}

    out = {"M": M, "dt": dt, "h_rk3": h, "t_f_ms": cx.t_f, "unit": cx.unit,
           "limiter_definition": "cells where |f_with_positivity_limiter(u) - f_without(u)| (scheme-norm scaled) > "
                                 "1e-12 x max|f(u)|, any field"}
    for arm, over in (("S0", {}), ("T9", {"arm": "T9", "outer_cap": 50})):
        sols, runs, masks = {}, {}, {}
        for nm, pk in (("heat_implicit_predictor", "exactL_pc"), ("explicit_AB2", "ab2"), ("u_n", "un")):
            st = S8.Step8(cx, hist, dt, G.P.cfg(G.P.NEW, pred=pk, **over))
            u1, _, _, info = st.run(phase_diag=False)
            sols[nm] = u1
            lc = limiter_cells(u1)
            masks[nm] = lc.pop("mask")
            runs[nm] = {"status": info["status"], "stop": info["stop_fired"], "passes": info["m_outer"],
                        "G_final_over_G0": info["G_final_over_G0"], "G0": info["G0"], "G_norms": info["G_norms"],
                        "G_final_abs": info["G_norms"][-1],
                        "capped": info.get("capped"), "stalled": info.get("stalled"), "n_f": info["n_f"],
                        "t_step_tf": info["t_step_s"] * 1e3 / cx.t_f, "one_step_err": nrm(u1 - uref),
                        "dist_uP": info.get("dist_uP"), "limiter": lc}
        e1 = runs["heat_implicit_predictor"]["one_step_err"]
        names = list(sols)
        pairs = {}
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = names[i], names[j]
                d = sols[a] - sols[b]
                D = np.asarray(jnp.abs(d) * w)
                mx = D.max()
                big = D > 0.01 * mx if mx > 0 else np.zeros_like(D, dtype=bool)
                idx = np.argwhere(big)
                fields = [int(x) for x in big.reshape(5, -1).sum(1)]
                cells = big.any(axis=0)
                region = None
                if idx.size:
                    lo, hi = idx[:, 1:].min(0), idx[:, 1:].max(0)
                    region = {"bbox_lo": [int(x) for x in lo], "bbox_hi": [int(x) for x in hi],
                              "argmax": [int(x) for x in np.unravel_index(int(np.argmax(D)), D.shape)]}
                lim_any = masks[a] | masks[b]
                pairs["%s vs %s" % (a, b)] = {"spread": nrm(d), "spread_over_one_step_err": nrm(d) / e1 if e1 else None,
                                              "cells_differing_>1%max": int(cells.sum()),
                                              "cells_per_field_>1%max": fields, "region": region,
                                              "differing_cells_that_are_limiter_cells": int((cells & lim_any).sum())}
        out[arm] = {"runs": runs, "pairs": pairs, "one_step_err_ref": e1,
                    "max_spread_over_err": max(p["spread_over_one_step_err"] for p in pairs.values())}
        del sols
        gc.collect()
    s0, t9 = out["S0"]["max_spread_over_err"], out["T9"]["max_spread_over_err"]
    shrink = t9 / s0 if s0 > 0 else None
    if s0 <= 0.1:
        verdict = "PINNED: spread %.2g <= 0.1 one-step error at S0; the 1.3 was specific to the warm start" % s0
    elif t9 <= 0.1 or (shrink is not None and shrink < 0.1):
        verdict = ("TOO LOOSE: spread %.2g at S0 shrinks to %.2g at 1e-9 (factor %.2g): the tight rule is too loose on "
                   "the blast" % (s0, t9, shrink))
    else:
        verdict = ("MULTIPLE ROOTS (suspected): spread %.2g at S0 and %.2g at 1e-9 (factor %.2g, does not shrink): blast "
                   "excluded from error-relative comparisons" % (s0, t9, shrink))
    out["shrink_factor_T9_over_S0"] = shrink
    out["verdict"] = verdict
    out["status"] = "ok"
    return out


def jax_jit(fn):
    return G.jax.jit(fn)


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    G._jax_imports()
    G.log("start %s" % eid)
    if eid == B_ID:
        cx = G.WK.Ctx("B2", 64)
        row = G.guarded(run_B, cx)
    else:
        _, st, gr, M, vn = [c for c in A_CELLS if c[0] == eid][0]
        cx = G.WK.Ctx(st, gr)
        row = G.guarded(run_A, cx, eid, M, vn)
    G.write(eid, row, ENT_AB)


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
