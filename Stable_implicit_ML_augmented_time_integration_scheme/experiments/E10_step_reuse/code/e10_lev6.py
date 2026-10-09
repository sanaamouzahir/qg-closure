"""E10 Lever 6 (coordinator overnight addition, 2026-10-06): heat preconditioner with the EXACT heat Jacobian.
Imports jax only in run_entry -> Slurm GPU job only.
    python e10_lev6.py --entries | --remaining      (no jax)
    python e10_lev6.py --entry <id with | as __>
Results: results/levers/entries (ids L6|...).

Scheme: the PLAIN new scheme = production e8_step.Step8, E8 configuration (no reuse items), S0; A, G and the stop rule
unchanged.  Only M changes: production M = prod of 5 factors (I - gamma dt L_kappa,EE) (frozen-kappa energy-row CG,
tau_CG 1e-3).  Arms, per factor F = (I - gamma dt L), L = exact heat JVP J_G(u_n) (five-field input, energy-row output):
  base : production factor solve (reference arm; marches)
  6a   : F w = r by FGMRES(10) to 1e-2 relative, right-preconditioned by the production L_kappa factor solve
  6b   : the same to 1e-1
  6c   : w0 = M_k^-1 r, w = w0 + M_k^-1 (r - F w0)  (one Richardson correction with the exact L)
(rows rho, m pass through, as in production: F is the identity on them).  Swapped in memory: e8_step.MHeat.
Lockstep: the base arm marches; every arm starts each step from its history; answer check = |u_arm - u_base| / (base
arm's one-step error at step 1 vs RK3 at dt/ceil(M) from the same u_n) <= 0.1.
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
NSTEPS = 10
ARMS = [("base", None, None), ("6a", "fgmres", 1e-2), ("6b", "fgmres", 1e-1), ("6c", "richardson", None)]
CELLS = [("L6|H1_128|x90", "H1", 128, 90.0, "E8N|H1_128|x90|new-S0|n50", "strong90"),
         ("L6|Q1a_128|x20", "Q1a", 128, 20.0, "E8H|Q1a_128|x20|new-S0|n50", ""),
         ("L6|Q1a_128|x40", "Q1a", 128, 40.0, "E8H|Q1a_128|x40|new-S0|n50", "")]
# coordinator request 2026-10-07: Taylor-Green 128^3 at M = 20 (deciding-run start), base vs 6c, 5 steps
CELLS_TG = [("L6|TGVr_128|x20|n5", "TGVr", 128, 20.0, "E8E|TGVr_128|x20|new-S0|n200", "decide")]
SET = {"main": (CELLS, None, NSTEPS), "tg": (CELLS_TG, ("base", "6c"), 5)}
CUR = {"set": "main"}


def entries():
    return [c[0] for c in SET[CUR["set"]][0]]


def epath(eid):
    return os.path.join(ENT_LV, eid.replace("|", "__") + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(e)) else 1 for e in entries())


# ================================================================================================ jax part
def make_mheat(S6, jnp, C, K4):
    class MHeatX(S6.MHeat):
        arm = ARMS[0]

        def __init__(self, ops, un, dt, tau):
            super().__init__(ops, un, dt, tau)
            self.ops_, self.un_ = ops, un
            self.n_Lx = 0
            self.inner = []

        def fac_k(self, z, rec):
            er, kern = self.er, self.kern
            rhs = z[4]
            y, its, rel = kern.cg(er.params, self.c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(self.tau),
                                  jnp.asarray(C.INNER_MAXIT), self.dS, jnp.asarray(True))
            rec.append([int(its), S6.f_(rel)])
            return z.at[4].set(er.D * y)

        def F(self, w):
            self.n_Lx += 1
            Lw = self.ops_._jG(self.un_, w)
            return w.at[4].set(w[4] - S6.GAMMA * self.dt * Lw[4])

        def apply(self, v, tau=None):
            name, kind, tol = self.arm
            z = v
            rec = []
            for _ in range(5):
                if kind is None:
                    z = self.fac_k(z, rec)
                elif kind == "richardson":
                    w0 = self.fac_k(z, rec)
                    z = w0 + self.fac_k(z - self.F(w0), rec)
                else:
                    x, r = K4.fgmres(self.F, lambda q: self.fac_k(q, rec), z, restart=10, tol=float(tol), maxiter=50,
                                     wall_limit_s=600.0, warmup=False)
                    self.inner.append([r.get("its"), r.get("status"), r.get("true_final_residual")])
                    z = x
            self.log.append(rec)
            return z
    return MHeatX


def run_cell(cx, eid, M, plain_eid, plain_sub):
    _, keep, nsteps = SET[CUR["set"]]
    ARMS_ = [a for a in ARMS if keep is None or a[0] in keep]
    S6, S8, WK, jnp, C, np = G.S6, G.S8, G.WK, G.jnp, G.C, G.np
    K4 = C.K4
    MHeatX = make_mheat(S6, jnp, C, K4)
    S8.MHeat = MHeatX                                          # Step8.run resolves MHeat through this module global
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    t0 = time.perf_counter()
    hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    c = G.P.cfg(G.P.NEW)

    def step(arm, hist):
        MHeatX.arm = arm
        st = S8.Step8(cx, hist, dt, c)
        u, f, q, info = st.run(phase_diag=False)
        return u, f, info, st
    # capture the MHeat instance of each step (for exact-L counts) by wrapping the constructor
    inst = {}
    orig_init = MHeatX.__init__

    def init_capture(self, *a, **k):
        orig_init(self, *a, **k)
        inst["mh"] = self
    MHeatX.__init__ = init_capture
    for arm in ARMS_:                                            # warm-up (compilation), discarded
        step(arm, hist0)
        gc.collect()
    tL = float(cx.unit.get("t_L_exact_ms") or 0.0)
    hist, uref = dict(hist0), hist0["un"]
    steps, err1, status = [], None, "ok"
    for k in range(1, nsteps + 1):
        uref_new = cx.march_rk3(uref, ns, hs)
        rec = {"step": k, "arms": {}}
        u0 = f0 = None
        for arm in ARMS_:
            u, f, info, st = step(arm, hist)
            mh = inst["mh"]
            nrm = st.norm
            nM = max(info["n_Minv"], 1)
            r = {"status": info["status"], "stop": info["stop_fired"], "passes": info["m_outer"],
                 "capped": info.get("capped"), "stalled": info.get("stalled"),
                 "inner_its_per_pass": [o.get("fgmres_its") for o in info["outer"]],
                 "n_f": info["n_f"], "n_A": info["n_A"], "n_Minv": info["n_Minv"], "n_L": info["n_L"],
                 "n_Lk": info["n_Lk"], "precond_exact_L_apps": mh.n_Lx,
                 "precond_cg_solves": sum(len(a) for a in mh.log),
                 "precond_cg_its": sum(int(x[0]) for a in mh.log for x in a),
                 "factor_inner_its_mean": (float(np.mean([x[0] for x in mh.inner])) if mh.inner else None),
                 "factor_inner_not_ok": sum(1 for x in mh.inner if x[1] != "ok"),
                 "precond_tf_step": info["Minv_s"] * 1e3 / cx.t_f, "precond_tf_per_vector": info["Minv_s"] * 1e3 / cx.t_f / nM,
                 "chord_products_tf_step": info["A_s"] * 1e3 / cx.t_f,
                 "t_step_tf": info["t_step_s"] * 1e3 / cx.t_f, "cost_tf_counted": info["n_f"] + 0.055 * info["n_L"] + 0.012 * info["n_Lk"],
                 "L_est_tf_step": info["n_L"] * tL / cx.t_f,
                 "G_final_over_G0": info["G_final_over_G0"], "err": nrm(u - uref_new)}
            if arm is ARMS_[0]:
                u0, f0 = u, f
                if k == 1:
                    err1 = nrm(u - uref_new)
            else:
                d = nrm(u - u0)
                r["diff_vs_base"] = d
                r["answer_ratio"] = d / err1 if err1 else None
                r["answer_pass"] = bool(err1 and d <= 0.1 * err1)
                del u, f
            rec["arms"][arm[0]] = r
            gc.collect()
        steps.append(rec)
        G.write_step(eid, k, rec, os.path.join(LV, "steps"))
        G.log("%s step %d: %s" % (eid, k, {a: (rr["passes"], rr["inner_its_per_pass"], round(rr["t_step_tf"], 1),
                                               rr.get("answer_ratio")) for a, rr in rec["arms"].items()}))
        if not bool(S6._isfin(u0)):
            status = "nonfinite_base_arm"
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u0, "fn": f0}
        uref = uref_new
    summ = {}
    for a in ARMS_:
        rs = [s["arms"][a[0]] for s in steps]
        mean = lambda key: float(np.mean([x[key] for x in rs]))
        inn = [i for x in rs for i in x["inner_its_per_pass"] if i is not None]
        summ[a[0]] = {"passes": mean("passes"), "inner_its_mean": float(np.mean(inn)) if inn else None,
                      "inner_its_max": max(inn) if inn else None, "n_f": mean("n_f"),
                      "precond_tf_step": mean("precond_tf_step"), "precond_tf_per_vector": mean("precond_tf_per_vector"),
                      "chord_products_tf_step": mean("chord_products_tf_step"), "t_step_tf": mean("t_step_tf"),
                      "cost_tf_counted": mean("cost_tf_counted"), "precond_exact_L_apps": mean("precond_exact_L_apps"),
                      "precond_cg_its": mean("precond_cg_its"), "n_capped": sum(1 for x in rs if x["capped"]),
                      "answer_max": None if a is ARMS_[0] else max(x["answer_ratio"] for x in rs),
                      "answer_all_pass": True if a is ARMS_[0] else all(x["answer_pass"] for x in rs),
                      "status_all_ok": all(x["status"] == "ok" for x in rs),
                      "stops": {cl: sum(1 for x in rs if x["stop"] == cl) for cl in sorted(set(x["stop"] for x in rs))},
                      "inner_cap_hits": sum(1 for x in rs for i in x["inner_its_per_pass"] if (i or 0) >= 100),
                      "G_final_over_G0_per_step": [x["G_final_over_G0"] for x in rs]}
    b = summ["base"]["t_step_tf"]
    for a in ARMS_[1:]:
        s = summ[a[0]]
        s["step_cost_change_vs_base"] = s["t_step_tf"] / b - 1.0 if b else None
        s["candidate"] = bool(s["answer_all_pass"] and s["step_cost_change_vs_base"] is not None
                              and s["step_cost_change_vs_base"] < -0.15)
    return {"status": status, "M": M, "dt": dt, "scheme": "plain new scheme (E8 production Step8, S0, no reuse)",
            "arms": [a[0] for a in ARMS_], "steps": steps, "summary": summ, "err1_base": err1, "plain_eid": plain_eid,
            "plain_sub": plain_sub, "t_f_ms": cx.t_f, "unit": cx.unit, "wall_s": time.perf_counter() - t0,
            "slope": "FD (c = 1e-7), production",
            "decision_rule": "candidate if t_step cut > 15% vs base AND answer check passes (strong heater 90x decides)"}


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    G._jax_imports()
    _, st, gr, M, pe, ps = [c for c in SET[CUR["set"]][0] if c[0] == eid][0]
    G.log("start %s" % eid)
    cx = G.WK.Ctx(st, gr)
    row = G.guarded(run_cell, cx, eid, M, pe, ps)
    G.write(eid, row, ENT_LV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--entries", action="store_true")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--set", default="main", choices=list(SET))
    a = ap.parse_args()
    CUR["set"] = a.set
    if a.entries:
        print(" ".join(e.replace("|", "__") for e in entries()))
        return
    if a.remaining:
        print(remaining())
        return
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
