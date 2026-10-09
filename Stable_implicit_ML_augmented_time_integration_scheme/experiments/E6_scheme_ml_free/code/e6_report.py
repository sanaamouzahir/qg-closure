"""E6 report (report/E6_report.md): numbers only, no conclusions (spec 7).  Pure python; refreshed after every group
(H8d) and at job end.      python e6_report.py"""
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np

import e6_paths as P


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
    L.append("| step | m outer | stop | inner its | CG its/M^-1 | cost (t_f) | cost/unit time vs RK3 | step error | "
             "e_est | err/e_est | RK3 ref err | dist u^P | min rho | min p | min T | |u|_2 |")
    L.append("|" + "---|" * 16)
    for s in row.get("steps") or []:
        ph = s.get("phys") or {}
        ctf = s.get("t_step_over_tf")
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            s["step"], g(s.get("m_outer")), s.get("stop_fired"), "/".join(str(x) for x in s.get("fgmres_its") or []),
            g(s.get("cg_its_per_Minv_mean")), g(ctf), g(ctf / (3.0 * m) if (ctf and m) else None), g(s.get("step_err")),
            g(s.get("e_est")), g(s.get("err_over_e_est")), g(s.get("rk3_ref_err_est")), g(s.get("dist_uP")),
            g(ph.get("min_rho")), g(ph.get("min_p")), g(ph.get("min_T")), g(s.get("u_norm_l2"))))


def write(job=None, group=None, event=None):
    E = entries()
    L = ["# E6 report: cost, accuracy and iteration counts of the new scheme (ML-free)", "",
         "Generated %s (%s %s).  Numbers only.  Norm: spec 2.9 (normalised RMS) unless marked l2.  Costs in t_f of "
         "the same job.  Decisions H1-H10 and deviations: report/E6_deviations.md." % (_now(), event or "", group or ""),
         "", "Cases: " + "; ".join("%s = %s" % (P.CASE_STATE[c], P.CASE_DESC[c]) for c in P.CASES), "",
         "## Gate", "", "Gate verdict (W0 and W1): **%s**" % P.gate_verdict(), ""]
    w0 = E.get("W0")
    if w0:
        r = w0["row"]
        L += ["W0 status %s (table agreement %s, bounded %s; json vs spec coefficients worst rel %s)." % (
            r["status"], r.get("table_agreement_ok"), r.get("bounded_ok"), g(r.get("json_vs_spec_coeffs_worst_rel"))), "",
            "| z | weight | rational | exact | printed (rational / exact) | agree |", "|---|---|---|---|---|---|"]
        for z, t in (r.get("table") or {}).items():
            for k, v in t.items():
                L.append("| %s | %s | %s | %s | %s / %s | %s |" % (z, k, g(v["rational"], "%.4g"), g(v["exact"], "%.4g"),
                                                               v["printed"][0], v["printed"][1], v["agree"]))
        L += ["", "| weight | max over abs z <= 100 | max over abs z >= 100 | at z=-100 | at z=-1000 | log-log slope 100..1000 |",
              "|---|---|---|---|---|---|"]
        for k, v in (r.get("boundedness") or {}).items():
            L.append("| %s | %s | %s | %s | %s | %s |" % (k, g(v["max_|W|_|z|<=100"]), g(v["max_|W|_|z|>=100"]),
                                                       g(v["|W(-100)|"]), g(v["|W(-1000)|"]), g(v["loglog_slope_100_to_1000"])))
    for wid in [k for k in sorted(E) if k.startswith("W1") or k.startswith("T6W1")]:
        r = E[wid]["row"]
        L += ["", "%s: status %s; L %s; (a) first FGMRES its %s; (b) |u - RK3|/|u_n| %s vs criterion %s (dt^4 u4 %s, "
              "floor %s); (c) poly worst %s, G Horner vs direct %s (term scale %s); outer m %s, stop %s." % (
                  wid, r.get("status"), r.get("L"), r.get("a_first_fgmres_its"), g(r.get("b_rel_diff_vs_rk3")),
                  g(r.get("b_criterion_rel")), g(r.get("b_trunc_dt4_u4_rel")), g(r.get("b_roundoff_floor_rel")),
                  g(r.get("c_poly_worst_rel")), g(r.get("c_G_horner_vs_direct")), g(r.get("c_term_scale")),
                  r.get("outer_m"), r.get("stop_fired"))]
        if "error" in E[wid].get("extra", {}):
            L.append("error: %s" % E[wid]["extra"]["error"])
    for wid in [k for k in sorted(E) if k.startswith("W2")]:
        r = E[wid]["row"]
        L += ["", "%s (%s): orders %s; errors %s" % (wid, case_of(wid.split("|")[1].rsplit("_", 1)[0]),
                                                   [g(x) for x in r.get("orders") or []],
                                                   {k: g(v) for k, v in (r.get("errors") or {}).items()})]
    w3 = E.get("W3")
    if w3:
        r = w3["row"]
        L += ["", "W3 (scalar linear stability, reported): stable fraction of window %s; axes %s; figure %s" % (
            {k: g(v) for k, v in r.get("stable_fraction_of_window", {}).items()}, r.get("axes"), r.get("figure")), "",
            "| case marker | z_L | z_N | rho |", "|---|---|---|---|"]
        for k, mk in (r.get("state_marks") or {}).items():
            L.append("| %s | %s | %s | %s |" % (k, g(mk.get("z_L")), mk.get("z_N") or mk.get("missing"), g(mk.get("rho"))))
    h6 = [k for k in sorted(E) if k.startswith("H6")]
    if h6:
        L += ["", "### H6 blast 64^3 step-1 phase diagnostic"]
        for k in h6:
            row = E[k]["row"]
            L.append("")
            L.append("%s: status %s, first non-finite %s" % (k, row.get("status"),
                                                            (row.get("steps") or [{}])[0].get("first_nonfinite")))
    stages = [("T1", "T1 baseline marches"), ("SMK", "128^3 smoke (H8c)"), ("T3", "T3 accuracy marches"),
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
    p = os.path.join(P.REPORT_DIR, "E6_report.md")
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, p)
    return p


if __name__ == "__main__":
    print(write(event="manual"))
