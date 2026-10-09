"""E5 report assembler (spec 9).  numpy only, no jax.  Run on ORCD as a CPU job (it reads the C3 step increments from
POOL) or anywhere for the tables without the solve-error constant:

    python e5_report.py [--interim]          # writes ../report/E5_report.md (or E5_interim_report.md) + results.csv

Every number comes from the entry JSONs (results/entries) written by the workers; nothing is re-measured.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

import e5_paths as P

ROW_KEYS = ["state", "grid", "h_mult", "z_L", "z_N", "predictor", "precond", "gamma_or_degree", "inner_solver",
            "inner_tol", "warm_start", "outer_solver", "restart", "outer_tol", "k_outer", "inner_iters_per_factor",
            "n_f", "n_heat_jvp", "n_energy_row_ops", "n_full_jvp", "n_vector_ops", "t_predictor", "t_rhs", "t_toprung",
            "t_Minv_total", "t_Av_total", "t_bookkeeping", "t_step", "t_f_job", "t_step_over_tf", "true_residual",
            "step_error_abs_E", "step_error_rel", "predictor_error", "peak_mem_GB", "status"]
NAMES = {"M0": "none", "M1": "5 exact factors", "M2": "3 real factors", "M3": "(I - g dtL)^5", "M4": "Chebyshev (I - g dtL)^5",
         "M5": "one factor I - dtL", "M6": "Jacobi (probed)"}


def load_all():
    out = {}
    for p in glob.glob(os.path.join(P.ENTRIES_DIR, "*.json")):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        out[d["entry"]["entry_id"]] = d
    return out


def f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        x = float(x)
    except Exception:
        return str(x)
    if not np.isfinite(x):
        return str(x)
    if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        return "%.*e" % (nd - 1, x)
    return "%.*g" % (nd + 1, x)


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s + "\n"


def solves(D, phase, mults=(20,), scope=("in_scope",)):
    out = []
    for k, d in D.items():
        e = d["entry"]
        if e.get("kind") != "solve" or e.get("phase") != phase:
            continue
        if mults is not None and e.get("h_mult") not in mults:
            continue
        if scope is not None and P.classify_scope(k, e.get("h_mult")) not in scope:
            continue
        out.append(d)
    return out


def cfg_label(c):
    lab = c["precond"] + ("-P" if c["family"] == "picard" else "")
    if c.get("gamma") is not None and c["precond"] in ("M3", "M4"):
        lab += " g=%s" % c["gamma"]
    if c.get("degree") is not None:
        lab += " d=%d" % c["degree"]
    return lab


def section_units(D):
    s = "## 1. Unit costs (U1-U3), ms and t_f of the same job\n\n"
    rows = []
    for st in P.STATES + ("T1",):
        for g in P.GRIDS:
            sgid = P.sg(st, g)
            r = [P.STATE_DESC[st].split(" (")[0] + (" [out_of_scope_D10]" if st == "T1" else ""), g]
            for kind, items in (("U1", ("tf_C", "tf_E", "tf_G")), ("U2", ("tL", "tJ", "op_exact", "op_picard", "diag_apply")),
                                ("U3", ("axpy", "dot", "norm", "comb4", "comb7", "predictor", "rungs", "rk3_step"))):
                for it in items:
                    d = D.get("%s|%s|%s" % (kind, sgid, it))
                    if d is None:
                        r.append("-")
                        continue
                    row = d["row"]
                    t = (row.get("time") or {}).get("mean_ms")
                    r.append("%s (%s)" % (f(t), f(row.get("over_t_f"))) if t is not None else row.get("status"))
            rows.append(r)
    head = ["state", "N", "f", "f explicit", "f heat", "heat JVP", "full JVP", "energy-row op exact",
            "energy-row op Picard", "diag apply", "axpy", "dot", "norm", "4-term", "7-term", "predictor", "rungs",
            "RK3 step"]
    return s + "Cells: ms (t_f).\n\n" + table(head, rows)


def section_forms(D):
    s = "## 2. Evaluation forms (U4, U5)\n\n"
    rows = []
    for st in P.STATES:
        for g in P.GRIDS:
            for m in (P.M_D11,):
                sgid = P.sg(st, g)
                u4 = D.get("U4|%s|x%d" % (sgid, m))
                u5 = D.get("U5|%s|x%d" % (sgid, m))
                if u4 is None and u5 is None:
                    continue
                a = u4["row"] if u4 else {}
                b = (u5["row"].get("r") or {}) if u5 else {}
                rows.append([st, g, m, f((a.get("horner") or {}).get("mean_ms")), f(a.get("horner_over_t_f")),
                             f((a.get("term_by_term") or {}).get("mean_ms")), f(a.get("rel_diff")),
                             f((b.get("horner") or {}).get("mean_ms")), f(b.get("horner_over_t_f")),
                             f((b.get("alt4") or {}).get("mean_ms")), f(b.get("alt4_over_t_f")),
                             f((b.get("term_by_term") or {}).get("mean_ms")), f(b.get("horner_vs_term")),
                             f(b.get("alt4_vs_term"))])
    head = ["state", "N", "m", "r Horner ms", "t_f", "r term ms", "r rel diff", "Av Horner ms", "t_f", "Av alt4 ms", "t_f",
            "Av term ms", "Horner vs term", "alt4 vs term"]
    return s + table(head, rows)


def solve_rows(ds):
    rows = []
    for d in sorted(ds, key=lambda z: (z["row"].get("state") or "", z["row"].get("grid") or 0,
                                       z["row"].get("h_mult") or 0, z["entry"]["entry_id"])):
        r, c = d["row"], d["entry"]["cfg"]
        nM = r.get("n_Minv_applications") or 0
        tM = (r.get("t_Minv_total") / nM) if (nM and r.get("t_Minv_total") is not None) else None
        inner_tot = sum(sum(v) for v in (r.get("inner_iters_per_factor") or {}).values() if v) if \
            r.get("inner_iters_per_factor") else None
        rows.append([r.get("state"), r.get("grid"), r.get("h_mult"), f(r.get("z_L")), cfg_label(c), c["inner"],
                     f(c["inner_tol"]) if c["inner"] not in ("none", "cheb") else "-", "on" if c["warm"] else "off",
                     c["outer"] + (str(c["restart"]) if c.get("restart") else ""), f(c["outer_tol"]),
                     f(r.get("k_outer")), f(inner_tot), f(tM), f(r.get("t_step_over_tf")), f(r.get("true_residual")),
                     f(r.get("step_error_rel")), r.get("status")])
    return rows


SOLVE_HEAD = ["state", "N", "m", "z_L", "M", "inner", "inner tol", "warm", "outer", "outer tol", "k", "inner its total",
              "ms per M^-1", "t_step / t_f", "true residual", "step error (rel)", "status"]


def section_solves(D, phase, title):
    ds = solves(D, phase)
    nr = [d for k, d in D.items() if d["entry"].get("kind") == "notrun" and d["entry"].get("phase") == phase]
    s = "## %s\n\n" % title
    if not ds and not nr:
        return s + "(no entries yet)\n\n"
    s += table(SOLVE_HEAD, solve_rows(ds))
    if nr:
        s += "Not run (I10): " + "; ".join("%s: %s" % (d["entry"]["entry_id"], d["row"]["status"]) for d in nr) + "\n\n"
    return s


def section_accuracy(D, with_deltas):
    s = "## 7. Accuracy (S4): step error against outer tolerance (C3), solve-error constant\n\n"
    ds = solves(D, "C3")
    groups = defaultdict(list)
    for d in ds:
        r = d["row"]
        groups[(r["state"], r["grid"], r["h_mult"], d["entry"]["cfg"]["outer"], d["entry"]["cfg"].get("restart"))].append(d)
    rows = []
    for key, lst in sorted(groups.items(), key=lambda kv: str(kv[0])):
        ref = [d for d in lst if abs(d["entry"]["cfg"]["outer_tol"] - 1e-12) < 1e-20 and d["row"].get("status") == "ok"]
        dref = None
        if with_deltas and ref and ref[0]["row"].get("delta_file"):
            try:
                dref = np.load(ref[0]["row"]["delta_file"]["path"])
            except Exception:
                dref = None
        for d in sorted(lst, key=lambda z: -z["entry"]["cfg"]["outer_tol"]):
            r = d["row"]
            K = Kr = None
            if dref is not None and r.get("delta_file") and r.get("status") == "ok":
                try:
                    dd = np.load(r["delta_file"]["path"])
                    diff = float(np.linalg.norm(dd - dref))
                    tol = d["entry"]["cfg"]["outer_tol"]
                    K = diff / (tol * float(np.linalg.norm(dref)))
                    Kr = diff / (tol * r["delta_file"]["r_l2"])
                except Exception:
                    pass
            rows.append(list(key) + [f(d["entry"]["cfg"]["outer_tol"]), f(r.get("true_residual")),
                                     f(r.get("step_error_rel")), f(r.get("step_error_abs_E")), f(K), f(Kr), r.get("status")])
    head = ["state", "N", "m", "outer", "restart", "outer tol", "true residual", "step error rel", "step error |E| rms",
            "||d - d_ref|| / (tol ||d_ref||)", "||d - d_ref|| / (tol ||r||)", "status"]
    return s + "d_ref = the same outer solver's 1e-12 solution.\n\n" + table(head, rows)


def section_s5(D):
    s = "## 8. Remainder R (S5)\n\n"
    rows = []
    for k, d in sorted(D.items()):
        if d["entry"].get("kind") != "S5":
            continue
        r = d["row"]
        st = r.get("steps") or {}
        rows.append([k, f((r.get("R_time") or {}).get("mean_ms")), f(r.get("R_over_t_f")), f(r.get("R_norm")),
                     f(r.get("N4_norm_R0")), f((st.get("R0") or {}).get("step_error_rel")),
                     f((st.get("R_exact") or {}).get("step_error_rel")), f(r.get("step_error_ratio_Rexact_over_R0")),
                     r.get("status")])
    return s + table(["entry", "R ms", "R / t_f", "||R||", "||N4 (R=0)||", "step error R=0", "step error R exact",
                      "ratio", "status"], rows)


def section_rule9(D):
    s = "## 9. Cheapest configuration within 1.1x of the best step error, per state, grid and step\n\n"
    rows = []
    for st in P.STATES:
        for g in P.GRIDS:
            sgid = P.sg(st, g)
            rk = D.get("U3|%s|rk3_step" % sgid)
            rk_tf = (rk["row"].get("over_t_f") if rk else None)
            for m in (P.M_D11,):
                ok = []
                for phase in ("C1", "C2", "C3", "C5"):
                    for d in solves(D, phase):
                        r = d["row"]
                        if r.get("state") == st and r.get("grid") == g and r.get("h_mult") == m and r.get("status") == "ok" \
                                and r.get("t_step_mean_ms") is not None:
                            ok.append((d["entry"], r))
                b = P.best_within(ok)
                if b is None:
                    rows.append([st, g, m, "no ok configuration"] + ["-"] * 10)
                    continue
                e, r = b
                tf = r["t_f_job"]
                ph = [r.get(k) for k in ("t_predictor", "t_rhs", "t_toprung", "t_Minv_total", "t_Av_total", "t_bookkeeping")]
                per_time = (r["t_step_over_tf"] / m) if r.get("t_step_over_tf") else None
                rows.append([st, g, m, e["entry_id"].split("|", 3)[3]] + [f(x / tf if x is not None else None) for x in ph] +
                            [f(r["t_step_over_tf"]), f(per_time), f(rk_tf), f(per_time / rk_tf if (per_time and rk_tf) else None)])
    head = ["state", "N", "m", "configuration", "predictor", "right side", "top rung", "M^-1", "A v", "bookkeeping",
            "t_step / t_f", "per RK3-step of time: t_step/(m t_f)", "one RK3 step / t_f", "ratio to RK3"]
    return s + "Phase columns in t_f.\n\n" + table(head, rows)


def section_split(D):
    s = "## 9b. Per-step cost split at 20x (D10 point 5), in t_f of the same job\n\n"
    s += ("(a) predictor + f(u^P); (b) top rung; (c) right side r; (d) the outer solve = k x (M^-1 + A v + bookkeeping), "
          "with the three parts and their per-iteration means; (e) final M^-1 (delta = M^-1 y; 0 for FGMRES, whose "
          "delta = Z y); (f) f(u_{n+1}); M^-1 set-up (M6 probes) and the u^P + delta update listed separately; "
          "check = sum of the phases / measured t_step.\n\n")
    rows = []
    for phase in ("C1", "C2", "C3", "C4", "C5"):
        for d in solves(D, phase):
            r = d["row"]
            sp = r.get("cost_split")
            if not sp or r.get("status") != "ok":
                continue
            t = sp["in_t_f"]
            pi = sp["per_iteration_in_t_f"]
            rows.append([phase, r["state"], r["grid"], d["entry"]["entry_id"].split("|", 3)[3][:60], f(t["a_predictor_plus_fP"]),
                         f(t["b_toprung"]), f(t["c_rhs"]), sp["k_outer"], f(t["d_outer_solve_total"]),
                         f(t["d_Minv_in_loop"]), f(t["d_Av_in_loop"]), f(t["d_bookkeeping_in_loop"]),
                         "%s / %s / %s" % (f(pi["Minv"]), f(pi["Av"]), f(pi["bookkeeping"])), f(t["e_final_Minv"]),
                         f(t["f_final_f"]), f(t["Minv_setup"]), f(t["update_uP_plus_delta"]), f(t["t_step"]),
                         f(sp["sum_over_t_step"])])
    head = ["phase", "state", "N", "configuration", "(a)", "(b)", "(c)", "k", "(d) total", "(d) M^-1", "(d) A v",
            "(d) book", "(d) per it: M^-1 / A v / book", "(e)", "(f)", "set-up", "update", "t_step", "sum / t_step"]
    return s + table(head, rows)


def section_context(D):
    s = "## Context: 1x and 5x (recorded before D11; context_D11) and T1 (out_of_scope_D10)\n\n"
    rows = []
    for k, d in sorted(D.items()):
        e = d["entry"]
        if e.get("kind") != "solve" or e.get("phase") != "C1":
            continue
        lab = P.classify_scope(k, e.get("h_mult"))
        if lab == "in_scope":
            continue
        r = d["row"]
        rows.append([lab, r.get("state"), r.get("grid"), r.get("h_mult"), cfg_label(e["cfg"]), e["cfg"]["inner"],
                     f(r.get("k_outer")), f(r.get("t_step_over_tf")), f(r.get("step_error_rel")), r.get("status")])
    return s + table(["scope", "state", "N", "m", "M", "inner", "k", "t_step / t_f", "step error", "status"], rows)


def section_checks(D):
    s = "## 10. Checks, unfinished entries\n\n"
    rows = []
    for k, d in sorted(D.items()):
        if d["entry"].get("kind") in ("VAL", "D2", "S1", "S2", "S3", "EIG", "HIST", "VSTEP"):
            r = d["row"]
            short = {kk: r[kk] for kk in r if isinstance(r[kk], (int, float, str, bool)) and kk not in ("entry_wall_s",)}
            rows.append([k, r.get("status"), json.dumps(short, default=str)[:400]])
    s += table(["entry", "status", "numbers"], rows)
    bad = [(k, d["row"].get("status")) for k, d in sorted(D.items())
           if str(d["row"].get("status")) not in ("ok", "pass")]
    s += "Entries not ok / not pass (%d):\n\n" % len(bad)
    for k, st in bad:
        s += "- %s: %s\n" % (k, st)
    return s + "\n"


def write_csv(D, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["entry_id", "phase"] + ROW_KEYS)
        for k, d in sorted(D.items()):
            if d["entry"].get("kind") != "solve":
                continue
            r = d["row"]
            w.writerow([k, d["entry"]["phase"]] + [json.dumps(r.get(x)) if isinstance(r.get(x), (dict, list)) else r.get(x)
                                                   for x in ROW_KEYS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", action="store_true")
    ap.add_argument("--no-deltas", action="store_true")
    a = ap.parse_args()
    D = load_all()
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    out = os.path.join(P.REPORT_DIR, "E5_interim_report.md" if a.interim else "E5_report.md")
    st = defaultdict(int)
    for d in D.values():
        st[str(d["row"].get("status"))] += 1
    pl, blocked = P.plan(return_blocked=True)
    planned = sum(len(e) for _, _, e in pl)
    s = "# E5 %sreport: cost of every part of the ML-free scheme\n\n" % ("interim " if a.interim else "")
    s += "Numbers only. Spec: spec/E5_SPEC.md; decisions: spec/COORDINATOR_DECISIONS.md; deviations: report/E5_deviations.md.\n\n"
    s += "Entries recorded: %d (statuses: %s). Planned now: %d; dependent groups not yet planned: %d.\n\n" % (
        len(D), dict(st), planned, blocked)
    s += "**Deviation 1 (spec typo):** M2's second quadratic is I + 0.04872 dtL **+** 0.10158 dt^2L^2 (spec printed -0.10158); built from the computed pairs.\n\n"
    s += section_units(D) + section_forms(D)
    s += section_solves(D, "C1", "3. Preconditioners (C1): inner 1e-6, outer FGMRES(20) to 1e-8")
    s += section_solves(D, "C2", "4a. Inner solver and tolerance (C2)")
    s += section_solves(D, "C3", "4b. Outer solver and tolerance (C3)")
    s += section_solves(D, "C4", "5. Diagnostic bound (C4): A = T5(-dt L) only")
    s += section_solves(D, "C5", "6. Predictors (C5)")
    s += section_accuracy(D, not a.no_deltas)
    s += section_s5(D) + section_rule9(D) + section_split(D) + section_checks(D) + section_context(D)
    open(out, "w").write(s)
    write_csv(D, os.path.join(P.REPORT_DIR, "E5_results.csv"))
    print("wrote", out, len(D), "entries")


if __name__ == "__main__":
    main()
