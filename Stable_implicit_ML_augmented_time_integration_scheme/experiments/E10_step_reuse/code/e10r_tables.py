"""E10 rerun-stage tables (pure python, no jax).  Re-uses E8's own comparison table code (e8_compare: summ / col / ROWS /
_e4, imported read-only) so every cell has the same rows as the E8 march / decide / strong90 tables, with the plain
run (E8 entry) and the rerun (best reuse combination) side by side, plus:
  f per step split by purpose and t_f per step, against the plain run's;
  |u - u_plain| / (plain step-1 error) at step 1 and at the final step (error-relative check, <= 0.1), from the shadow
  plain step run from the rerun's own history;
  passes rise > 1 against the plain run is flagged.
    python e10r_tables.py [--out ../report/E10_rerun_tables.md] [--e8-results <dir>]
"""
import argparse
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E10 = os.path.dirname(HERE)
E8_CODE = os.path.join(os.path.dirname(E10), "E8_implicit_slope_first_march", "code")
sys.path.insert(0, E8_CODE)
sys.path.insert(0, HERE)
import e8_compare as EC  # noqa: E402
import e10_rerun as RM  # noqa: E402

E8_RES = os.path.join(os.path.dirname(E10), "E8_implicit_slope_first_march", "results")


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def plain_entry(eid, sub, e8res):
    name = RM.G_safe(eid) + ".json"
    if sub == "*":
        for p in sorted(glob.glob(os.path.join(e8res, "**", name), recursive=True)):
            return jload(p), os.path.relpath(p, e8res)
        return None, None
    p = os.path.join(e8res, sub, "entries", name) if sub else os.path.join(e8res, "entries", name)
    return jload(p), (os.path.relpath(p, e8res) if os.path.exists(p) else None)


def f3(x, f="%.3e"):
    return EC.f3(x, f)


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def cell_md(e, rr, pl, plpath):
    L = []
    n = e["nsteps"]
    picks = tuple(k for k in (1, 10, 20, 25, 50, 200) if k <= n)
    rs = (rr or {}).get("row", {}).get("steps") or []
    ps = (pl or {}).get("row", {}).get("steps") or []
    sr, sp = (EC.summ(rs, picks) if rs else None), (EC.summ(ps, picks) if ps else None)
    lab = "%s %d^3, M = %g, %d steps" % ({"Q1a": "weak heater", "H1": "strong heater", "TGVr": "Taylor-Green",
                                         "B2": "shocked blast"}[e["state"]], e["grid"], e["h_mult"], n)
    L += ["### %s (RK3 = %g t_f per step)" % (lab, 3 * e["h_mult"]), "",
          "plain: %s (%s); rerun: %s" % (e["plain_eid"], plpath or "NOT FOUND", e["entry_id"]), "",
          "| quantity | plain (E8 entry) | rerun (best reuse) |", "|---|---|---|",
          "| run status | %s | %s |" % ((pl or {}).get("row", {}).get("status"), (rr or {}).get("row", {}).get("status"))]
    cp, cr = EC.col(sp), EC.col(sr)
    for i, nm in enumerate(EC.ROWS):
        if nm.startswith("err step"):
            continue
        L.append("| %s | %s | %s |" % (nm, cp[i], cr[i]))
    for k in picks:
        L.append("| err step %d | %s | %s |" % (k, f3((sp or {}).get("err", {}).get(k)), f3((sr or {}).get("err", {}).get(k))))
    for nm2, key in (("min rho", "rho"), ("min p", "p"), ("min T", "T")):
        L.append("| %s (u_{n+1}) | %s | %s |" % (nm2, f3((sp or {}).get("mins", {}).get(key)), f3((sr or {}).get("mins", {}).get(key))))
    for c, x in (("plain", ps), ("rerun", rs)):
        nf = next((s for s in x if not s.get("finite")), None)
        L.append("| first non-finite (%s) | %s | |" % (c, ("step %d: %s" % (nf["step"], nf.get("first_nonfinite"))) if nf else "none"))
    # extra columns
    fb = {k: mean([((s.get("reuse") or {}).get("f_by_purpose") or {}).get(k) for s in rs])
          for k in ("res_base", "res_slope", "prod1", "prod2", "refresh")}
    L.append("| f per step (mean) | %s | %s |" % (f3(mean([s.get("n_f") for s in ps]), "%.1f"), f3(mean([s.get("n_f") for s in rs]), "%.1f")))
    L.append("| f split: residual base / residual slope / product 1 / product 2 / refresh | 2 per residual (1 + passes), "
             "2 per A v (derived) | %s |" % " / ".join(f3(fb[k], "%.1f") for k in fb))
    L.append("| t_f per step (wall, mean) | %s | %s |" % (f3(mean([s.get("t_step_over_tf") for s in ps]), "%.1f"),
                                                          f3(mean([s.get("t_step_over_tf") for s in rs]), "%.1f")))
    sh = (rr or {}).get("row", {}).get("rerun", {}).get("shadow", {}) or {}
    s1 = sh.get("1") or sh.get(1) or {}
    sl = sh.get(str(n)) or sh.get(n) or {}
    L.append("| plain step-1 error (shadow, same state) | %s | |" % f3(s1.get("plain_err1")))
    L.append("| error-relative check at step 1: |u - u_plain| / plain step-1 error (<= 0.1) | | %s (%s) |"
             % (f3(s1.get("error_relative")), "pass" if s1.get("error_relative_pass") else "FAIL" if s1 else "-"))
    L.append("| error-relative check at the final step %d (same state) | | %s (%s) |"
             % (n, f3(sl.get("error_relative")), "pass" if sl.get("error_relative_pass") else "FAIL" if sl else "not reached"))
    pp, pr = (sp or {}).get("passes"), (sr or {}).get("passes")
    flag = (pp is not None and pr is not None and pr > pp + 1.0)
    L.append("| passes rise > 1 vs plain | | %s |" % ("YES: %.2f vs %.2f" % (pr, pp) if flag else "no"))
    if e.get("e4"):
        for q in ("p", "rho"):
            for key, lab2 in (("E4", "scheme"), ("E4_ref", "RK3 ref")):
                a0, g0 = EC._e4(ps, key, q, picks) if ps else (["-"] * len(picks), None)
                a1, g1 = EC._e4(rs, key, q, picks) if rs else (["-"] * len(picks), None)
                L.append("| E4(%s) %s at steps %s | %s | %s |" % (q, lab2, list(picks), " / ".join(a0), " / ".join(a1)))
                L.append("| E4(%s) %s growth per step (late) | %s | %s |" % (q, lab2, f3(g0, "%.4f"), f3(g1, "%.4f")))
    for nm2, key in (("predictor [t_f]", "pred_tf"), ("residuals [t_f]", "resid_tf"), ("chord products A v [t_f]", "chord_tf"),
                     ("preconditioner CG [t_f]", "cg_tf"), ("inner phase total [t_f]", "inner_tf"), ("M build [t_f]", "setup_tf")):
        L.append("| %s | %s | %s |" % (nm2, f3((sp or {}).get(key), "%.2f"), f3((sr or {}).get(key), "%.2f")))
    return L + [""], flag


def order_md(e, rr, pl, plpath):
    L = ["### Order test: weak heater 128^3, kappa_0/100, M = 1, 2, 4, 8, end time t0 + 64 h", "",
         "plain: %s (%s); rerun: %s" % (e["plain_eid"], plpath or "NOT FOUND", e["entry_id"]), "",
         "| solve | M | plain err at t0+64h | rerun err | plain mean passes | rerun mean passes | plain capped | rerun capped |",
         "|---|---|---|---|---|---|---|---|"]
    pa = (pl or {}).get("row", {}).get("arms", {})
    ra = (rr or {}).get("row", {}).get("arms", {})
    for arm in ("T9", "S0"):
        for m in ("1", "2", "4", "8"):
            x = pa.get(arm, {}).get("per_dt", {}).get(m, {})
            y = ra.get(arm, {}).get("per_dt", {}).get(m, {})
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (arm, m, f3(x.get("err_end")), f3(y.get("err_end")),
                                                                    f3(x.get("passes_mean"), "%.2f"), f3(y.get("passes_mean"), "%.2f"),
                                                                    x.get("n_capped"), y.get("n_capped")))
        L.append("| %s slopes | | %s | %s | | | | |" % (arm, [f3(s, "%.2f") for s in pa.get(arm, {}).get("slopes", [])],
                                                     [f3(s, "%.2f") for s in ra.get(arm, {}).get("slopes", [])]))
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(E10, "report", "E10_rerun_tables.md"))
    ap.add_argument("--e8-results", default=E8_RES)
    ap.add_argument("--rr-entries", default=RM.ENT_R)
    a = ap.parse_args()
    V = RM.best()
    L = ["# E10 rerun with the best reuse combination (%s) -- tables" % V, "",
         "Best = the fewest t_f per step among the combinations passing the error-relative check (user ruling "
         "2026-10-06) at every step of both weak-heater cells.  Slope = FD (c = 1e-7).  "
         "Error = accumulated global error vs the RK3 march at h_RK3 from the same start state (scheme norm, scales of u_n); step 1 = the one-step error from the same state.", ""]
    flags = []
    for e in RM.entries():
        rr = jload(os.path.join(a.rr_entries, RM.G_safe(e["entry_id"]) + ".json"))
        pl, plpath = plain_entry(e["plain_eid"], e["plain_sub"], a.e8_results)
        if e["kind"] == "G_ORDER":
            L += order_md(e, rr, pl, plpath)
        else:
            md, fl = cell_md(e, rr, pl, plpath)
            L += md
            if fl:
                flags.append(e["entry_id"])
    L += ["## Cells where passes rose by more than 1 against the plain run", "", (", ".join(flags) or "none"), ""]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
