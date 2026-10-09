"""E10 laptop toy test (CPU jax): every gate check and the answer-invariance check (<= 10 tau_stop) of every variant
over 3 steps, on the 8^3 toy of E8b (experiments/E8b_order_diagnosis/code/e8b_toy.py, imported read-only: FakeState /
FakeOps / FakeCtx, f = scalar heat term + artificial advection).  The SAME e10_gpu.run_gate / run_cell code the GPU job
runs is called here; only the context differs.  Plus two bitwise checks that the copied production pieces equal the
production functions: StepR.Aparts vs e8_formulas.A8 (via Step8.A) and StepR.jfd vs Step8.jfd_n.
Usage: python e10_toy.py [--M 20] [--steps 3] [--kappa 0.05]
Output: results/toy/e10_toy_M<M>.json and a printed table.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E10 = os.path.dirname(HERE)
E8B_CODE = os.path.join(os.path.dirname(E10), "E8b_order_diagnosis", "code")
sys.path.insert(0, E8B_CODE)
import e8b_toy as TOY                                     # noqa: E402  (imports E8 code read-only, CPU jax)
sys.path.insert(0, HERE)
import e10_gpu as G                                       # noqa: E402

OUT = os.path.join(E10, "results", "toy")


def bitwise_checks(cx, M):
    G._jax_imports()
    np, jnp, S8, R, WK = G.np, G.jnp, G.S8, G.R, G.WK
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hist = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, dt / ns))
    st8 = S8.Step8(cx, hist, dt, G.P.cfg(G.P.NEW))
    sr = R.StepR(cx, hist, dt, G.P.cfg(G.P.NEW), {"items": (1, 2)})
    v = G.E.random_unit(cx.S.u.shape, 77)
    a8 = np.asarray(st8.A(v))
    ar = np.asarray(sr.Aparts(v)[0])
    j8 = np.asarray(st8.jfd_n(v))
    jr = np.asarray(sr.jfd(v, "prod1"))
    return {"Aparts_equals_A8_bitwise": bool(np.array_equal(a8, ar)), "jfd_equals_jfd_n_bitwise": bool(np.array_equal(j8, jr)),
            "max_abs_A_diff": float(np.max(np.abs(a8 - ar)))}


def table(cell):
    rows = []
    vn = cell["variants"]
    for v in vn:
        recs = [s["B"] if v == "B" else s["runs"].get(v, {}) for s in cell["steps"]]
        inv = [r.get("inv") for r in recs] if v != "B" else [0.0] * len(recs)
        ok = [r.get("inv_pass") for r in recs] if v != "B" else [True] * len(recs)
        rows.append((v, [r.get("status") for r in recs], [r.get("m_outer") for r in recs],
                     [r.get("n_f") for r in recs], [r.get("new_vectors_total") for r in recs], inv, ok,
                     [r.get("err") for r in recs]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=float, default=20.0)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--kappa", type=float, default=0.05)
    a = ap.parse_args()
    G._jax_imports()
    os.makedirs(OUT, exist_ok=True)
    cx = TOY.FakeCtx(a.kappa)
    t0 = time.perf_counter()
    bw = bitwise_checks(cx, a.M)
    gate = G.run_gate(cx, a.M, "TOY")
    cell = G.run_cell(cx, "TOY|x%g|n%d" % (a.M, a.steps), a.M, a.steps, G.HEATER_V, "TOY",
                      steps_dir=os.path.join(OUT, "steps"), warm=False)
    res = {"M": a.M, "steps": a.steps, "kappa": a.kappa, "bitwise": bw, "gate": gate, "cell": cell,
           "wall_s": time.perf_counter() - t0}
    p = os.path.join(OUT, "e10_toy_M%g.json" % a.M)
    with open(p, "w") as fh:
        json.dump(G.WK._py(res), fh, indent=1, default=str)
    print("\n== bitwise:", bw)
    print("== gate status:", gate["status"], gate["checks"])
    print("   tau_stop %.3e  relation_max %s  additivity %s" % (gate["tau_stop"],
          gate["item1_relation_and_additivity"].get("relation_max"),
          gate["item1_relation_and_additivity"].get("additivity_max")))
    for o in gate["item2_identity_per_pass"]:
        print("   identity pass %s rhs=%s mismatch %s floor %s remN %s remNd %s" % (
            o["k"], o["rhs"], o["identity_mismatch_rel"], o["identity_roundoff_floor_rel"], o["remainder_N_rel"],
            o["remainder_Ndot_rel"]))
    print("   item5 G0 extrap rel err", gate["item5_G0_extrap_rel_err"])
    print("   contraction", gate["contraction_measured"])
    print("   rho_lag_pred", gate["rho_lag_pred"], "zL", gate["zL"]["zL_extreme"])
    for n, r in gate["runs"].items():
        print("   gate %-11s status %-14s passes %2s n_f %3s inv %.2e pass %s" % (n, r["status"], r["m_outer"], r["n_f"],
                                                                           r["inv"], r["inv_pass"]))
    print("== cell (%d steps, M = %g): variant | status | passes | n_f | new vec | inv | pass | err" % (a.steps, a.M))
    for row in table(cell):
        print("  %-11s %s %s %s %s %s %s %s" % (row[0], row[1], row[2], row[3], row[4],
                                               ["%.1e" % x if x is not None else None for x in row[5]], row[6],
                                               ["%.3e" % x if x is not None else None for x in row[7]]))
    print("wall %.0f s -> %s" % (res["wall_s"], p))


if __name__ == "__main__":
    main()
