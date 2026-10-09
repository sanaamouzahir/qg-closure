"""E6b report (report/E6b_report.md; copy of E6 e6_report.py, gate section E6b): numbers only, no conclusions (spec 7).  Pure python; refreshed after every group
(H8d) and at job end.      python e6_report.py"""
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np

import e6b_paths as P


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def g(x, f="%.3g"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        return f % float(x)
    except Exception:
        return str(x)


def entries():
    out = {}
    for f in glob.glob(os.path.join(P.ENTRIES_DIR, "*.json")):
        try:
            r = json.load(open(f))
            out[r["entry"]["entry_id"]] = r
        except Exception:
            pass
    return out


def case_of(state):
    return next((c for c, s in P.CASE_STATE.items() if s == state), state)


def march_table(L, r):
    row = r["row"]
    m = row.get("h_mult")
    L.append("")
    L.append("%s, %d^3, %dx (status %s; cfg %s)" % (P.CASE_DESC.get(case_of(row.get("state")), row.get("state")),
                                                    row.get("grid") or 0, m or 0, row.get("status"), row.get("cfg_name")))
    L.append("")
    if row.get("flag"):
        L.append("Flag: %s" % row["flag"])
        L.append("")
    L.append("| step | m outer | stop | inner its | CG its/M^-1 | pred CG its | |u^P|/|u_n| | cost (t_f) | "
             "cost/(3 m) vs RK3 | step error | e_est | err/e_est | RK3 ref err | dist u^P | min rho | min p | min T | "
             "|u|_2 | first non-finite |")
    L.append("|" + "---|" * 19)
    for s in row.get("steps") or []:
        ph = s.get("phys") or {}
        ctf = s.get("t_step_over_tf")
        j1 = s.get("J1") or {}
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            s["step"], g(s.get("m_outer")), s.get("stop_fired"), "/".join(str(x) for x in s.get("fgmres_its") or []),
            g(s.get("cg_its_per_Minv_mean")), g((j1.get("pred_cg") or {}).get("cg_its")),
            g((j1.get("pred") or {}).get("uP_over_un"), "%.5g"), g(ctf), g(ctf / (3.0 * m) if (ctf and m) else None), g(s.get("step_err")),
            g(s.get("e_est")), g(s.get("err_over_e_est")), g(s.get("rk3_ref_err_est")), g(s.get("dist_uP")),
            g(ph.get("min_rho")), g(ph.get("min_p")), g(ph.get("min_T")), g(s.get("u_norm_l2")),
            s.get("first_nonfinite") or ""))


def write(job=None, group=None, event=None):
    E = entries()
    L = ["# E6b report: the stabilised step (SBDF2 predictor + constant top-rung weight)", "",
         "Generated %s (%s %s).  Numbers only.  Norm: spec 2.9 (normalised RMS) unless marked l2.  Costs in t_f of "
         "the same job.  Decisions H1-H10 and deviations: report/E6b_deviations.md." % (_now(), event or "", group or ""),
         "", "Cases: " + "; ".join("%s = %s" % (P.CASE_STATE[c], P.CASE_DESC[c]) for c in P.CASES), "",
         "## Gate (W3b, W1b, P0 gate; W0b, W2b reported)", "",
         "Gate verdict: **%s**; failures: %s" % (P.gate_verdict(), P.gate_failures()), ""]
    for k in sorted(E):
        if k.split("|")[0] in ("W0b", "W3b", "W1b", "W2b", "P0", "SPEC"):
            row = {kk: vv for kk, vv in E[k]["row"].items() if kk not in ("per_mult", "b_measured", "a_table")}
            L += ["", "%s: %s" % (k, json.dumps(row, default=str)[:3000])]
            if "a_table" in E[k]["row"]:
                L += ["", "| row | r | m | computed | printed | agree (digits) | rel diff |", "|---|---|---|---|---|---|---|"]
                for rn, cells in E[k]["row"]["a_table"].items():
                    for c in cells:
                        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (rn, c["r"], c["m"], g(c["computed"], "%.5g"),
                                                                         c["printed"], c["agree_digits"], g(c["rel_diff"])))
            if "b_measured" in E[k]["row"]:
                L += ["", "| case/grid/multiple | rho new (mode model) | rho old | new decoupled N | new decoupled heat |",
                      "|---|---|---|---|---|"]
                for kk, v in E[k]["row"]["b_measured"].items():
                    if "new" in v:
                        L.append("| %s | %s | %s | %s | %s |" % (kk, g(v["new"]["rho_mode_model"], "%.5g"),
                                                               g(v["old"]["rho_mode_model"]),
                                                               g(v["new"]["rho_decoupled_N_only"]),
                                                               g(v["new"]["rho_decoupled_heat_only"])))
                    else:
                        L.append("| %s | missing | | | |" % kk)
            if "per_mult" in E[k]["row"]:
                L.append("")
                L.append("%s per multiple: %s" % (k, json.dumps(E[k]["row"]["per_mult"], default=str)[:3000]))
    stages = [("J9SMK", "J9 128^3 memory smoke"), ("J9a", "J9 configuration (a): L = exact heat Jacobian"),
              ("J9b", "J9 configuration (b): L = L_kappa everywhere"),
              ("J9c", "J9 configuration (c): E6 baseline, only the predictor = SBDF2 (L exact)"),
              ("J9d", "J9 configuration (d): (c) with L = L_kappa, E6 T6 cells"), ("S1", "S1 stability marches"), ("T1", "T1 baseline marches"), ("SMK", "128^3 smoke"), ("A1", "A1 ablation"), ("P1", "P1 predictor tolerance"), ("T3X", "T3 additions"), ("T3", "T3 accuracy marches"),
              ("T4", "T4 preconditioner attribution"), ("T5", "T5 tolerance sweeps"), ("T6", "T6 choice of L")]
    for stg, title in stages:
        ids = [k for k in sorted(E) if k.split("|")[0] == stg]
        if not ids:
            continue
        L += ["", "## " + title]
        for k in ids:
            r = E[k]
            if r["row"].get("steps") is not None:
                march_table(L, r)
            else:
                L += ["", "%s: %s" % (k, json.dumps({kk: vv for kk, vv in r["row"].items() if kk not in ("steps",)},
                                                    default=str)[:1500])]
            if stg == "T3":
                for s in r["row"].get("steps") or []:
                    if "T3" in s:
                        L.append("")
                        L.append("T3 at step %d: %s" % (s["step"], json.dumps(s["T3"], default=str)[:4000]))
    t2 = [k for k in sorted(E) if k.startswith("T2")]
    if t2:
        L += ["", "## T2 cost of each part (t_f)", "", "| entry | " + " | ".join(
            ["history", "predictor", "slope", "rungs", "top rung", "F", "e_est", "A v", "M_heat", "M_flow", "build",
             "G eval", "FGMRES book/it", "sum of parts", "measured step", "ratio"]) + " |", "|" + "---|" * 17]
        keys = ["history_update", "predictor", "slope", "rungs_ladder", "top_rung", "fixed_part_F", "e_est", "one_Av",
                "one_Mheat", "one_Mflow", "precond_build", "one_G_evaluation", "fgmres_bookkeeping_per_iteration"]
        for k in t2:
            r = E[k]["row"]
            pt = r.get("parts_tf") or {}
            L.append("| %s | " % k + " | ".join(g((pt.get(x) or {}).get("mean_tf")) for x in keys) +
                     " | %s | %s | %s |" % (g(r.get("sum_of_parts_tf")), g(r.get("measured_step_tf")),
                                            g(r.get("sum_over_measured"))))
    bad = [(k, E[k]["row"].get("status")) for k in sorted(E)
           if str(E[k]["row"].get("status")) not in ("ok", "pass")]
    L += ["", "## Failures, cap hits, non-ok statuses", ""]
    for k, st in bad:
        L.append("- %s: %s" % (k, st))
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    p = os.path.join(P.REPORT_DIR, "E6b_report.md")
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, p)
    return p


if __name__ == "__main__":
    print(write(event="manual"))
