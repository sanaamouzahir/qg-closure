"""E28 T2/T3 table builder (works on partial results; re-run any time).
Usage: python t2_tables.py [--ws optionB]
Reads results/T2/comp/*.json, results/T2/ref/*.npz, results/T2/march_<ws>/*.json (+ ck/*.npz for errors not yet filled).
Writes results/T2/T2_tables.md + T2_summary.json and results/T3/T3_stops.md + T3_stops.json.

Conventions (stated in every table header):
  mu^-1: TWO-SOLVE form (two complex-shifted solves combined by partial fractions) in every cell of these tables.
  Production carry runs: tau_S 1e-3 (library default), no true check; arms ending S6 / files +tc: tau_S 1e-6 and the
  GCRO true-residual check at every convergence claim (E28 default for new runs, ruling 2026-10-09).
  acoustic CFL = max(c + |u|) dt / dx at U0; M = dt / h_RK3; cell = 1 RK3 start + 30 steps, end time T = 31 dt.
  error = rel_err (E13/E18): sqrt(mean over rho, m, E of |u - uref|^2 / |uref - mean uref|^2), all N = 128 cells,
  vs the RK3 reference (hb <= min(h_RK3/4, dt at CFL 1/32), Richardson e_ref); 'ref-lim' when e_ref > 0.1 err.
  our arm stable = 30 steps accepted (guarded E1) AND no capped inner solve AND err <= 0.1 (E18 criterion).
  'largest guarded step' = largest CFL whose 30 steps were all accepted by the guarded rule (capped passes allowed).
  RK3 / split stable = finite to T and err <= 0.1.
  raw f = linear-weight f evaluations incl. the RK3 start (split: flow-only f = f - f_heat evaluations, listed with
  the heat-CG matvecs separately); wall = perf_counter seconds of the run (laptop, single thread). LOADED: every wall figure since 15:30 was measured on an oversubscribed shared machine (93 % CPU); f-calls are the primary cost; quiet-window reruns of the key cells pending.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402
import t2_comparators as C  # noqa: E402

TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)
STATE_ORDER = ("wave_rest_h0", "wave_rest_h30", "wave_rest_h1000", "spot_rest_h30", "wave_m03_h0", "wave_m03_h30",
               "wave_m07_h0", "wave_m07_h30", "spot_m03_h30", "sod_h0", "sod_h30")
ARM_ORDER = tuple(TC.MAIN_ARMS) + tuple(TC.EXTRA_ARMS)


def fe(x, f="%.2e"):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f % x


def load_refs(name):
    """full-ladder reference if present, else a restricted one (ref_<name>_cfl<c>.npz, t2_comp --max-cfl)."""
    fns = [os.path.join(TC.REFD, "ref_%s.npz" % name)] + sorted(glob.glob(os.path.join(TC.REFD, "ref_%s_cfl*.npz" % name)))
    for fn in fns:
        if os.path.exists(fn):
            d = np.load(fn, allow_pickle=True)
            meta = d["meta"].item()
            meta["file"] = os.path.basename(fn)
            return {m: d["u_%d" % m] for m in meta["mults"]}, meta
    return None, None


def fill_errors(cell, refs, ckdir):
    if cell.get("err_end") is not None or refs is None or not cell.get("completed"):
        return
    suf = ("" if cell.get("slope", "fd") == "fd" else "__" + cell["slope"]) + {"carry": "", "reset": "__nokept", "recompute": "__recompute", "carry_tc": "__tc", "reset_tc": "__nokept__tc",
                "recompute_tc": "__recompute__tc"}[cell.get("kept", "carry")]
    fn = os.path.join(ckdir, "%s__%s%s__cfl%g.npz" % (cell["state"], cell["arm"], suf, cell["cfl"]))
    if not os.path.exists(fn):
        return
    d = np.load(fn)
    for k in TC.CHECK_STEPS:
        if "u_step%d" % k in d:
            cell["errs"][str(k)] = C.rel_err(d["u_step%d" % k], refs[TC.mult_of(cell["cfl"], k)])
    cell["err_end"] = cell["errs"].get(str(TC.N_STEPS))


def submech(s, r):
    m = (s["fail"] or {}).get("mechanism", "capped only")
    if r.get("stop") is None or r["k"] != (s["fail"] or {}).get("step"):
        m = "capped pass(es)" if r.get("capped") else m
        return m + " [earlier step]" if s["fail"] and r["k"] != s["fail"].get("step") else m
    if r.get("stop") == "nonfinite_before_solve":
        return "non-finite: predictor (G0 non-finite before any pass)"
    gh = [g for g in (r["Ghist"] or []) if g is not None]
    if m == "floor" and gh:
        if max(gh) > 1.0:
            m += ": residual GREW (max G/G0 %.1e)" % max(gh)
        else:
            m += ": stall at %.1e G0" % min(gh)
    if any(i >= 100 for i in r["inner"]):
        m += " + inner cap"
    if r["guard_refusals"]:
        m += " + guard refused E1 x%d" % r["guard_refusals"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=None)
    a = ap.parse_args()
    if a.ws is None:
        import e28_weights as EW
        a.ws = EW.WeightSet.from_env().name
    mdir = os.path.join(TC.RES, "march_%s" % a.ws)
    ckdir = os.path.join(mdir, "ck")
    out, summ, stops = [], {"ws": a.ws, "states": {}}, []
    out.append("# E28 T2 tables (weight set %s)\n" % a.ws)
    out.append("Conventions" + __doc__.split("Conventions")[1])
    largest = []
    cost_rows = []
    for name in STATE_ORDER:
        compf = os.path.join(TC.COMPD, "%s.json" % name)
        if not os.path.exists(compf):
            alt = sorted(glob.glob(os.path.join(TC.COMPD, "%s_cfl*.json" % name)))
            compf = alt[0] if alt else compf
        comp = json.load(open(compf)) if os.path.exists(compf) else None
        refs, rmeta = load_refs(name)
        arms = {}
        for arm in ARM_ORDER:
            for suf, lab in (("", ""), ("__nokept", "+nokept"), ("__recompute", "+recompute"), ("__tc", "+tc"), ("__nokept__tc", "+nokept+tc"),
                             ("__cs", "+cs"),
                             ("__cs__nokept", "+cs+nokept")):
                fn = os.path.join(mdir, "%s__%s%s.json" % (name, arm, suf))
                if os.path.exists(fn):
                    arms[arm + lab] = json.load(open(fn))
        if comp is None and not arms:
            continue
        hdr = comp or next(iter(arms.values()))
        tu = (TC.CFL_UNIT * hdr["dx"] / hdr["smax"])
        out.append("\n## %s\n" % name)
        out.append("%s.  N = 128, dx = 1/128, kap0 = %.4g, heat ratio %g, Mach %g, max(c+|u|) = %.4f, h_RK3 = %.4e "
                   "(h_ac %.4e, h_heat %s).  Reference: %s.\n" % (
                       hdr.get("desc", ""), hdr["kap0"], hdr["heat_ratio"], hdr["mach"], hdr["smax"], hdr["h_rk3"],
                       hdr["h_ac"], fe(hdr["h_heat"], "%.4e") if hdr["h_heat"] != float("inf") else "inf",
                       ("hb = %.4e = %.4f h_RK3, %d base steps, e_ref at T(CFL 32) %.2e" % (
                           rmeta["h_base"], rmeta["h_base_over_hrk3"], rmeta["n_base_steps"],
                           rmeta["e_ref"][str(max(rmeta["mults"]))])) if rmeta else "pending"))
        st_sum = {"arms": {}, "comp": {}}
        # ---------------- our arms: ladder table
        out.append("\n### Our scheme, per arm and CFL (30 steps; T = 31 dt)\n")
        out.append("| arm | CFL | M = dt/h_RK3 | dt | T | status | err(T) | ref-lim | raw f total | f/step | wall s [loaded] | "
                   "passes/step | inner/pass (max) | capped steps | guard refusals | clauses | prec | heat-CG matvecs / shifted solves / S matvecs / A_lin matvecs |")
        out.append("|" + "---|" * 18)
        for arm, res in arms.items():
            lg, ls = None, None
            st_sum["arms"][arm] = {}
            for key in sorted(res["cells"], key=float):
                c = res["cells"][key]
                fill_errors(c, refs if (refs is None or TC.mult_of(c["cfl"], TC.N_STEPS) in refs) else None, ckdir)
                e = c.get("err_end")
                er = rmeta["e_ref"].get(str(TC.mult_of(c["cfl"], TC.N_STEPS))) if rmeta else None
                if refs is not None and TC.mult_of(c["cfl"], TC.N_STEPS) not in refs:
                    refs_c = None
                else:
                    refs_c = refs
                reflim = (e is not None and er is not None and er > 0.1 * e)
                stable = bool(c["completed"] and c["capped_steps"] == 0 and e is not None and e <= 0.1)
                if c["completed"]:
                    lg = c["cfl"]
                if stable:
                    ls = c["cfl"]
                c["stable"] = stable
                st_sum["arms"][arm][key] = {k: c.get(k) for k in ("cfl", "M", "dt", "T_end", "status", "completed", "err_end",
                                                                  "f_total", "wall_total_s", "f_per_step", "passes_mean",
                                                                  "inner_per_pass_mean", "inner_per_pass_max",
                                                                  "capped_steps", "guard_refusals", "fail", "prec_label")}
                st_sum["arms"][arm][key]["stable"] = stable
                st_sum["arms"][arm][key]["ref_limited"] = reflim
                out.append("| %s | %g | %.2f | %.3e | %.3f | %s | %s | %s | %d | %.1f | %.1f | %s | %s (%s) | %d | %d | %s | %s | %s |" % (
                    arm, c["cfl"], c["M"], c["dt"], c["T_end"], ("STABLE" if stable else c["status"]), fe(e),
                    "yes" if reflim else "", c["f_total"], c["f_per_step"], c["wall_total_s"], fe(c["passes_mean"], "%.2f"),
                    fe(c["inner_per_pass_mean"], "%.1f"), c["inner_per_pass_max"], c["capped_steps"], c["guard_refusals"],
                    ",".join("%s:%d" % kv for kv in c["clauses"].items()), c.get("prec_label"),
                    "%d / %d / %d / %d" % tuple(c["counts_total"].get(k, 0) for k in ("Sh", "shift", "S", "Alin"))))
                if not c["completed"] or c["capped_steps"] > 0:
                    stops.append({"state": name, "arm": arm, "cfl": c["cfl"], "M": c["M"], "status": c["status"],
                                  "fail": c["fail"], "capped_steps": c["capped_steps"],
                                  "steps": [{k: s.get(k) for k in ("k", "status", "stop", "passes", "inner", "Ghist", "ehist",
                                                                   "dhist", "e0", "floor", "guard_refusals", "capped")}
                                            for s in c["steps"] if s.get("capped") or s.get("fail") is not None]})
            largest.append((name, arm, lg, ls, res["cells"]))
        # ---------------- comparators
        if comp:
            out.append("\n### Comparators on the same f (equal time per CFL: each at the cell end time T = 31 dt)\n")
            out.append("| CFL | T | RK3 own h_RK3: err / raw f / wall s | RK3 at the ladder dt: status, err / f / wall | "
                       "corrected split at the ladder dt: status, err / flow f / heat-CG matvecs / wall | "
                       "split own max (CFL 0.9): err / flow f / heat-CG matvecs / wall | e_ref |")
            out.append("|---|---|---|---|---|---|---|")
            for cfl in TC.LADDER:
                m = TC.mult_of(cfl, TC.N_STEPS)
                T = m * tu
                ro = comp.get("rk3_own", {}).get("errs", {}).get(str(m))
                rl = comp.get("rk3_lad", {}).get("%g" % cfl)
                sl = comp.get("spl_lad", {}).get("%g" % cfl)
                so = comp.get("spl_own", {}).get("errs", {}).get(str(m))

                def lad(r):
                    if r is None:
                        return "pending"
                    if "errs" not in r:
                        return r["status"]
                    ee = r["errs"].get(str(m))
                    if ee is None:
                        return r["status"]
                    cc = ee["counts_cum"]
                    if cc.get("f_flow"):
                        return "%s, %s / %d / %d / %.2f" % (r["status"], fe(ee["err"]), cc["f_flow"], cc["Lk"], ee["wall_cum"])
                    return "%s, %s / %d / %.2f" % (r["status"], fe(ee["err"]), cc["f"], ee["wall_cum"])
                out.append("| %g | %.3f | %s | %s | %s | %s | %s |" % (
                    cfl, T, ("%s / %d / %.2f" % (fe(ro["err"]), ro["counts_cum"]["f"], ro["wall_cum"])) if ro else
                    comp.get("rk3_own", {}).get("status", "pending"),
                    lad(rl), lad(sl),
                    ("%s / %d / %d / %.2f" % (fe(so["err"]), so["counts_cum"]["f_flow"], so["counts_cum"]["Lk"], so["wall_cum"])) if so else
                    comp.get("spl_own", {}).get("status", "pending"),
                    fe(rmeta["e_ref"].get(str(m))) if rmeta else "-"))
                st_sum["comp"]["%g" % cfl] = {"T": T, "rk3_own": ro, "split_own": so,
                                              "rk3_lad": None if rl is None else {k: rl.get(k) for k in ("status", "errs")},
                                              "spl_lad": None if sl is None else {k: sl.get(k) for k in ("status", "errs")}}
        # ---------------- cost at target error (per unit simulated time)
        cands = {}
        for arm, res in arms.items():
            for key, c in res["cells"].items():
                if c.get("stable"):
                    cands.setdefault(arm, []).append((c["err_end"], c["f_total"] / c["T_end"], c["wall_total_s"] / c["T_end"],
                                                      "CFL %g" % c["cfl"], c["T_end"]))
        if comp:
            for m_s, ee in comp.get("rk3_own", {}).get("errs", {}).items():
                if ee["err"] is not None and ee["err"] <= 0.1:
                    T = int(m_s) * tu
                    cands.setdefault("RK3", []).append((ee["err"], ee["counts_cum"]["f"] / T, ee["wall_cum"] / T, "own h", T))
            for m_s, ee in comp.get("spl_own", {}).get("errs", {}).items():
                if ee["err"] is not None and ee["err"] <= 0.1:
                    T = int(m_s) * tu
                    cands.setdefault("split", []).append((ee["err"], ee["counts_cum"]["f_flow"] / T, ee["wall_cum"] / T,
                                                          "own max", T))
            for part, nm in (("rk3_lad", "RK3"), ("spl_lad", "split")):
                for key, r in comp.get(part, {}).items():
                    if "errs" not in r or not r["status"].startswith("ok"):
                        continue
                    m = TC.mult_of(float(key), TC.N_STEPS)
                    ee = r["errs"].get(str(m))
                    if ee and ee["err"] is not None and ee["err"] <= 0.1:
                        T = m * tu
                        fc = ee["counts_cum"]["f"] or ee["counts_cum"].get("f_flow", 0)
                        cands.setdefault(nm, []).append((ee["err"], fc / T, ee["wall_cum"] / T, "CFL %s" % key, T))
        out.append("\n### Cost at target error (cheapest stable cell per scheme; cost PER UNIT SIMULATED TIME: raw f / T and LOADED "
                   "wall s / T; error at that cell's own end time T, listed; horizons differ between cells)\n")
        schemes = [s for s in arms if s in cands] + [s for s in ("RK3", "split") if s in cands]
        out.append("| target | " + " | ".join(schemes) + " |")
        out.append("|---|" + "---|" * len(schemes))
        st_sum["cost_at_target"] = {}
        for tg in TARGETS:
            cells = []
            st_sum["cost_at_target"][str(tg)] = {}
            for s in schemes:
                ok = [x for x in cands[s] if x[0] is not None and x[0] <= tg]
                if not ok:
                    cells.append("none")
                    st_sum["cost_at_target"][str(tg)][s] = None
                    continue
                b = min(ok, key=lambda x: x[1])
                cells.append("%.0f f, %.1f s (%s, T %.2f, err %.1e)" % (b[1], b[2], b[3], b[4], b[0]))
                st_sum["cost_at_target"][str(tg)][s] = {"f_per_T": b[1], "wall_per_T": b[2], "cell": b[3], "T": b[4],
                                                        "err": b[0]}
            out.append("| %.0e | " % tg + " | ".join(cells) + " |")
        # ---------------- horizon-matched: our cheapest target-meeting cell vs RK3 / split at the SAME end time
        out.append("\n### Same horizon: for each target, our stable cell meeting it with the least raw f per unit simulated time (any arm), and RK3 at h_RK3 and "
                   "the corrected split at its own max step to the SAME end time T (absolute raw f and LOADED wall s to T)\n")
        out.append("| target | ours: arm, CFL, T, err, f, wall | RK3 own: err, f, wall | split own: err, flow f, wall | "
                   "f ratio ours/RK3 | wall ratio ours/RK3 |")
        out.append("|---|---|---|---|---|---|")
        st_sum["same_horizon"] = {}
        for tg in TARGETS:
            best = None
            for arm, res in arms.items():
                for key, c in res["cells"].items():
                    if c.get("stable") and c["err_end"] <= tg and (best is None or c["f_total"] / c["T_end"] < best[1]["f_total"] / best[1]["T_end"]):
                        best = (arm, c)
            if best is None or comp is None:
                out.append("| %.0e | none | | | | |" % tg)
                continue
            arm, c = best
            m = TC.mult_of(c["cfl"], TC.N_STEPS)
            ro = comp.get("rk3_own", {}).get("errs", {}).get(str(m))
            so = comp.get("spl_own", {}).get("errs", {}).get(str(m))
            out.append("| %.0e | %s, CFL %g, T %.3f, %.2e, %d, %.1f | %s | %s | %s | %s |" % (
                tg, arm, c["cfl"], c["T_end"], c["err_end"], c["f_total"], c["wall_total_s"],
                ("%s, %d, %.1f" % (fe(ro["err"]), ro["counts_cum"]["f"], ro["wall_cum"])) if ro else "pending",
                ("%s, %d, %.1f" % (fe(so["err"]), so["counts_cum"]["f_flow"], so["wall_cum"])) if so else "pending",
                ("%.2f" % (c["f_total"] / ro["counts_cum"]["f"])) if ro else "-",
                ("%.2f" % (c["wall_total_s"] / ro["wall_cum"])) if ro else "-"))
            st_sum["same_horizon"][str(tg)] = {"arm": arm, "cfl": c["cfl"], "T": c["T_end"], "err": c["err_end"],
                                               "f": c["f_total"], "wall": c["wall_total_s"], "rk3_own": ro, "split_own": so}
        summ["states"][name] = st_sum
    # ---------------- largest guarded step
    out.append("\n## Largest guarded step per (state, arm)\n")
    out.append("| state | arm | largest guarded CFL (30 steps accepted) | largest stable CFL (+ no cap, err <= 0.1) | "
               "first failing CFL: mechanism at step |")
    out.append("|---|---|---|---|---|")
    for name, arm, lg, ls, cells in largest:
        ff = [c for k, c in sorted(cells.items(), key=lambda kv: float(kv[0])) if not c["completed"]]
        fs = ("%g: %s at step %s" % (ff[0]["cfl"], ff[0]["fail"]["mechanism"], ff[0]["fail"].get("step"))) if ff else "none"
        out.append("| %s | %s | %s | %s | %s |" % (name, arm, fe(lg, "%g"), fe(ls, "%g"), fs))
        summ["states"].setdefault(name, {}).setdefault("largest", {})[arm] = {"guarded": lg, "stable": ls, "first_fail": fs}
    open(os.path.join(TC.RES, "T2_tables.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(TC.RES, "T2_summary.json"), "w"), indent=1, default=str)
    json.dump(stops, open(os.path.join(TC.RES3, "T3_stops.json"), "w"), indent=1, default=str)
    # ---------------- T3 stop list
    o3 = ["# E28 T3: every early stop / failed step / capped step (weight set %s)\n" % a.ws,
          "Mechanism of the failing step: non-finite (u or G non-finite) / floor (stall floor > 1e-3 G0 -> the ruled rule "
          "fails the step) / pass cap (10 passes without acceptance); contributing: inner-cap passes (GCRO hit 100) and guard "
          "refusals (E1 would have accepted but |G| > 1e-3 G0).  Capped-but-completed cells are listed too.\n",
          "| state | arm | CFL | M | status | mechanism | step | passes | inner its per pass | G/G0 per pass | e_est per pass "
          "| floor/G0 | guard refusals |", "|" + "---|" * 13]
    for s in stops:
        for r in s["steps"][:3]:
            o3.append("| %s | %s | %g | %.1f | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                s["state"], s["arm"], s["cfl"], s["M"], s["status"], submech(s, r),
                r["k"], r["passes"], r["inner"], " ".join(fe(g, "%.1e") for g in (r["Ghist"] or [])),
                " ".join(fe(g, "%.1e") for g in (r["ehist"] or [])), fe(r["floor"], "%.1e"), r["guard_refusals"]))
    open(os.path.join(TC.RES3, "T3_stops.md"), "w", encoding="utf-8").write("\n".join(o3) + "\n")
    print("tables written:", os.path.join(TC.RES, "T2_tables.md"), os.path.join(TC.RES3, "T3_stops.md"))


if __name__ == "__main__":
    main()
