"""E4 report: report/E4_report.md, NUMBERS ONLY (the supervisor writes the prose).

Pure python.  NO jax: safe on the ORCD login node.  Runs e4_assemble.assemble() and e4_l5 first (rebuilding
results/<L>/table.* and results/L5/*), then writes the report.

    python e4_report.py [--results results_staging]

For a store other than results/ the report goes to <store>/report/E4_report.md, never to report/.
Sections: header (store, status counts), (i) L1 factor counts vs direct T4, (ii) L2 wall per solve by method,
(iii) L3 outer/inner counts, (i) vs (ii), (iv) L4 state table + counts, (v) L5 table with formulas, (vi) L6 norms,
(vii) L7, (viii) checks (CHK entries, state builds incl. stepper pass basis, unit-test job, L5 consistency checks),
(ix) deviations (report/E4_deviations.md verbatim), entries not ok / pending, environment.
"""
import argparse
import glob
import json
import os
import re
from collections import OrderedDict, Counter

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None)
if __name__ == "__main__":
    _A = ap.parse_args()
    if _A.results:
        os.environ["E4_RESULTS_DIR"] = _A.results

import e4_paths as P  # noqa: E402
import e4_assemble as AS  # noqa: E402
import e4_l5 as L5M  # noqa: E402

THR = AS.THR
fmt = AS.fmt
T = AS.md_table
DEV_MD = os.path.join(P.REPORT_DIR, "E4_deviations.md")


def rows_of(tables, L, kind=None, pred=None):
    rs = (tables.get(L) or {}).get("rows") or []
    return [r for r in rs if (kind is None or r["_kind"] == kind) and (pred is None or pred(r))]


def srt(rs):
    def key(r):
        try:
            h = float(r.get("h_mult"))
        except Exception:
            h = -1.0
        return (str(r.get("state")), int(r.get("grid") or 0) if str(r.get("grid")).isdigit() else 0,
                str(r.get("variant")), h)
    return sorted(rs, key=key)


# ------------------------------------------------------------------------------------------------ sections
def sec_L1(tables, launches=("L1",)):
    hdr = ["launch", "state", "N", "rhs", "h/h_RK3", "z_L", "its f1", "f2", "f3", "f4", "total its", "J_G real",
           "wall s", "true res (cplx x)", "true res (Re x)", "Im/Re", "direct T4 its", "direct T4 status",
           "direct T4 true res", "total / direct", "direct source", "status"]
    out = []
    for L in launches:
        for r in rows_of(tables, L, "L1"):
            d = AS.num(r.get("E2T4_its_converged"))
            tot = AS.num(r.get("total_its"))
            out.append([L, r["state"], r["grid"], str(r["variant"]).replace("t4fact_", ""), r["h_mult"], r["z_L"],
                        r["f1_its"], r["f2_its"], r["f3_its"], r["f4_its"], r["total_its"], r["total_JG_real"],
                        r["wall_s"], r["true_res_cplx"], r["true_res_real"], r["im_over_re"], r["E2T4_its_converged"],
                        r["E2T4_status"], r["E2T4_true_res"], (tot / d) if (tot and d) else None,
                        r["E2T4_source"], r["status"]])
    thr = []
    for L in launches:
        for r in rows_of(tables, L, "L1"):
            thr.append([L, r["state"], r["grid"], str(r["variant"]).replace("t4fact_", ""), r["h_mult"]] +
                       ["/".join(fmt(r.get("f%d_its_%s" % (i, t))) for i in range(1, 5)) for t in THR] +
                       [r.get("E2T4_its_%s" % t) for t in THR])
    s = [T(hdr, out), "", "Factor iterations to each threshold (f1/f2/f3/f4) and the direct-T4 counts:", "",
         T(["launch", "state", "N", "rhs", "h/h_RK3"] + ["factors %s" % t for t in THR] + ["direct %s" % t for t in THR],
           thr)]
    return "\n".join(s)


def sec_L2(tables):
    hdr = ["state", "h/h_RK3", "z_L", "operator", "solver", "tol", "its", "matvecs", "J_G real/solve",
           "wall/solve mean ms", "std", "min", "ms/matvec", "ms/it", "true res", "peak GB", "(ms/it)/t_f", "status"]
    rs = rows_of(tables, "L2", "L2")
    rs = sorted(rs, key=lambda r: (str(r["state"]), AS.num(r["h_mult"]) or 0, str(r["op"]), str(r["solver"]),
                                   AS.num(r["tol"]) or 0))
    return T(hdr, [[r["state"], r["h_mult"], r["z_L"], r["op"], r["solver"], r["tol"], r["its"], r["matvecs"],
                    r["JG_real_per_solve"], r["wall_ms_mean"], r["wall_ms_std"], r["wall_ms_min"],
                    r["wall_ms_per_matvec"], r["wall_ms_per_it"], r["true_res"], r["peak_GB"], r["ratio_to_f"],
                    r["status"]] for r in rs])


def l3_pivot(tables, L):
    """(state, N, rhs, m) -> {unprec, prec_1e-10, prec_1e-6: row}."""
    piv = OrderedDict()
    for r in rows_of(tables, L, "L3"):
        k = (r["state"], r["grid"], r["rhs"], r["h_mult"])
        kind = "unprec" if str(r["variant"]).startswith("unprec") else (
            "prec_1e-10" if "1e-10" in str(r["variant"]) else "prec_1e-6")
        piv.setdefault(k, {})[kind] = r
    return piv


def sec_L3(tables, launches=("L3",)):
    hdr = ["launch", "state", "N", "rhs", "h/h_RK3", "z_L", "(i) its", "(i) wall s", "(i) true res", "(i) status",
           "(ii) 1e-10 outer", "inner its", "#M^-1", "J_G real", "J_E", "wall s (incl x)", "true res x", "composite",
           "inner not ok", "max Im/Re", "status", "(ii) 1e-6 outer", "inner its", "wall s", "true res x", "status",
           "(i)/(ii 1e-10)"]
    out = []
    for L in launches:
        for (s, n, rhs, m), d in l3_pivot(tables, L).items():
            u, a, b = d.get("unprec", {}), d.get("prec_1e-10", {}), d.get("prec_1e-6", {})
            ui, ai = AS.num(u.get("outer_its")), AS.num(a.get("outer_its"))
            out.append([L, s, n, rhs, m, (u or a or b).get("z_L"), u.get("outer_its"), u.get("wall_s"),
                        u.get("true_res_x"), u.get("status"), a.get("outer_its"), a.get("total_inner_its"),
                        a.get("n_Minv"), a.get("JG_real_incl_final_x"), a.get("JE_apps_incl_final_x"), a.get("wall_s"),
                        a.get("true_res_x"), a.get("true_res_composite"), a.get("inner_not_ok"),
                        a.get("max_im_over_re"), a.get("status"), b.get("outer_its"), b.get("total_inner_its"),
                        b.get("wall_s"), b.get("true_res_x"), b.get("status"), (ui / ai) if (ui and ai) else None])
    thr = []
    for L in launches:
        for r in rows_of(tables, L, "L3"):
            thr.append([L, r["state"], r["grid"], r["variant"], r["h_mult"]] + [r.get("outer_its_" + t) for t in THR] +
                       [r.get("mean_ms"), r.get("ratio_to_f"), r.get("op_route_E")])
    return "\n".join([T(hdr, out), "", "Outer iterations to each threshold; ms per outer iteration:", "",
                      T(["launch", "state", "N", "variant", "h/h_RK3"] + ["its %s" % t for t in THR] +
                        ["ms/outer it", "(ms/it)/t_f", "J_E route"], thr)])


def sec_states(tables, L, S):
    hdr = ["state", "N", "role", "t", "dx", "h_RK3", "lambda_diff", "lambda_ac", "ratio", "max Mach", "verified",
           "stepper pass basis", "status"]
    out = []
    for r in rows_of(tables, L, "STATE"):
        roles = S.states.get(r["state"], {}).get("roles")
        out.append([r["state"], r["grid"], ",".join(roles) if roles else "-", r["t"], r["dx"], r["h_RK3"],
                    r["lambda_diff"], r["lambda_ac"], r["ratio"], r["max_mach"], r["verified"],
                    r["stepper_pass_basis"], r["status"]])
    return T(hdr, out)


def sec_m4(tables, L):
    piv = OrderedDict()
    for r in rows_of(tables, L, "M4"):
        piv.setdefault((r["state"], r["grid"]), []).append(r)
    hdr = ["state", "N", "abs lambda(J_G)", "Re", "Im", "power its", "abs/lambda_diff", "max abs Ritz J_E k40", "k60",
           "#moved", "max abs Ritz J_C k40", "k60", "#moved"] + ["zL x%d" % m for m in P.H_MULTS] + \
          ["zN x%d" % m for m in P.H_MULTS] + ["zC x%d" % m for m in P.H_MULTS]
    out = []
    for (s, n), rs in piv.items():
        v = {str(r["variant"]).replace("_stable_tangent", "") + ("" if r["h_mult"] == "-" else "|%s" % r["h_mult"]): r
             for r in rs}
        pj = v.get("power_JG", {})
        row = [s, n, pj.get("lam_abs"), pj.get("lam_re"), pj.get("lam_im"), pj.get("count"),
               pj.get("lam_over_lambda_diff")]
        for tag in ("JE", "JC"):
            a40, a60 = v.get("arnoldi_%s_40" % tag, {}), v.get("arnoldi_%s_60" % tag, {})
            row += [a40.get("max_abs_ritz"), a60.get("max_abs_ritz"), a60.get("n_moved")]
        for z in ("zL", "zN", "zC"):
            row += [v.get("%s|%s" % (z, m), {}).get("z_abs") for m in P.H_MULTS]
        out.append(row)
    return T(hdr, out)


def sec_m56(tables, L, kind):
    hdr = ["state", "N", "operator_rhs", "h/h_RK3", "z_L", "its 1e-6", "1e-8", "1e-10", "1e-12", "count", "#J apps",
           "ms/it", "total s", "true final res", "peak GB", "route", "status"]
    return T(hdr, [[r["state"], r["grid"], r["variant"], r["h_mult"], r["z_L"], r["its_1e-6"], r["its_1e-8"],
                    r["its_1e-10"], r["its_1e-12"], r["count"], r["n_J_apps"], r["mean_ms"], r["total_s"],
                    r["true_res"], r["peak_mem_GB"], r["op_route"], r["status"]] for r in rows_of(tables, L, kind)])


def sec_L5(res, states=None):
    sel = [r for r in res if states is None or r["state"] in states]
    idx = OrderedDict(((r["state"], r["grid"], r["m"], r["scheme"], r["variant"]), r) for r in sel)
    hdr = ["state", "N", "m", "h"] + ["%s%s" % (s, "" if v == "-" else " " + v) for s, v in L5M.SCHEME_COLS]
    keys = OrderedDict(((r["state"], r["grid"], r["m"]), r["h"]) for r in sel if r["scheme"] != "RK3")
    rows = []
    for (s, n, m), h in keys.items():
        cells = []
        for sch, v in L5M.SCHEME_COLS:
            r = idx.get((s, n, 1 if sch == "RK3" else m, sch, v))
            cells.append(L5M.NA if (not r or r["ms_per_unit_t"] is None) else
                         "%s (%s)%s" % (fmt(r["ms_per_unit_t"]), fmt(r["ratio_to_RK3"]), L5M.short_tags(r["tags"])))
        rows.append([s, n, m, h] + cells)
    det = T(["state", "N", "m", "scheme", "var", "C ms/step", "ms/t", "/RK3", "tags", "formula", "numbers", "inputs"],
            [[r["state"], r["grid"], r["m"], r["scheme"], r["variant"], r["cost_step_ms"], r["ms_per_unit_t"],
              r["ratio_to_RK3"], ", ".join(r["tags"]), r["formula"], r["numeric"], L5M.inputs_str(r["inputs"])]
             for r in sel])
    return "\n".join(["ms per unit t (ratio to RK3) [input tags other than measured: P proxy, B bound (lower), S measured with a status note, X solve stopped unconverged]:", "", T(hdr, rows), "",
                      "Every number with its formula and inputs:", "", det])


def sec_L6(tables):
    long = (tables.get("L6") or {}).get("long") or []
    return T(AS.L6_COLS, [[r.get(c) for c in AS.L6_COLS] for r in long])


def unit_test_logs():
    out = []
    for p in sorted(glob.glob(os.path.join(P.SLURM_LOGS, "*.log"))):
        try:
            with open(p, errors="replace") as fh:
                txt = fh.read()
        except Exception:
            continue
        if not re.search(r"cmd: (?:\S*/)?test_e4_krylov\.py", txt):
            continue
        job = re.search(r"job (\d+)", txt)
        lines = [ln for ln in txt.splitlines() if ln.startswith(("PASS", "FAIL", "== ALL PASS", "== exit"))
                 or re.match(r"== \d+ FAIL", ln)]
        sha = re.search(r"^([0-9a-f]{64})\s+\*?test_e4_krylov\.py\s*$", txt, re.M)
        out.append({"log": p, "job": job.group(1) if job else None, "test_sha256": sha.group(1) if sha else None,
                    "lines": lines})
    return out


def sec_checks(tables, S, chk):
    out = []
    hdr = ["launch", "state", "N", "variant", "h", "count", "pass", "numbers", "status"]
    rows = []
    for L in P.LAUNCHES:
        for r in rows_of(tables, L, "CHK"):
            rows.append([L, r["state"], r["grid"], r["variant"], r["h_mult"], r["count"], r["chk_pass"],
                         r["chk_numbers"], r["status"]])
    out += ["### CHK entries", "", T(hdr, rows), ""]
    rows = []
    for L in ("L4", "L7"):
        for r in rows_of(tables, L, "STATE"):
            rec = S.e4.get(r["entry_id"]) or {}
            cs = (rec.get("extra") or {}).get("checks_summary")
            rows.append([L, r["state"], r["grid"], r["verified"], r["stepper_pass_basis"], r["failures"], cs,
                         r["status"]])
    out += ["### State builds (L4, L7; E2 states H1/H2/B1/B2 verified in E2)", "",
            T(["launch", "state", "N", "verified", "stepper pass basis", "failures", "checks summary", "status"], rows),
            ""]
    ut = unit_test_logs()
    out += ["### Unit-test job (test_e4_krylov.py)", ""]
    if not ut:
        out.append("No unit-test log found under %s." % P.SLURM_LOGS)
    for u in ut:
        out += ["- log `%s`, job %s, test sha256 %s:" % (u["log"], u["job"], u["test_sha256"]), "", "```"] + \
               u["lines"] + ["```", ""]
    out += ["### L5 consistency checks (L003)", ""]
    c1, c2, c3 = (chk["1_M6_ms_per_it_vs_apply_plus_overhead"], chk["2_3tf_vs_M9_wall_per_step_128"],
                  chk["3_L3i_ms_per_it_vs_blocks"])
    out += ["- (1) %s: range vs linapply + t_ov %s; vs jvp + t_ov %s (%d rows). E2 audit A1: apply J %s ms, am4 op %s "
            "ms, rerun ms/it %s." % (c1["definition"], fmt(c1["range_ratio_to_linapply_plus_ov"]),
                                     fmt(c1["range_ratio_to_jvp_plus_ov"]), len(c1["rows"]),
                                     fmt(c1["audit_A1"]["apply_J_ms"]), fmt(c1["audit_A1"]["apply_am4_op_ms"]),
                                     fmt(c1["audit_A1"]["gmres_rerun_ms_per_it"])),
            "- (2) %s:" % c2["definition"], "",
            T(["state", "lane", "t_f(C)", "tag", "3 t_f", "M9 wall/step", "M9/(3 t_f)", "P3 own t_f",
               "M9/(3 t_f P3 own)", "GPU"],
              [[r["state"], r["lane"], r["t_f_C"], r["t_f_tag"], r["three_t_f"], r["M9_wall_step"],
                r["ratio_M9_over_3tf"], r["P3_timing_t_f"], r["ratio_M9_over_3tf_P3own"], r["gpu"]]
               for r in c2["rows"]]), "",
            "- (3) %s: range vs jvp blocks %s; vs linapply-E blocks %s (%d rows; per-row table in L5_table.md)." % (
                c3["definition"], fmt(c3["range_ratio_to_blocks_jvp"]), fmt(c3["range_ratio_to_blocks_linE"]),
                len(c3["rows"]))]
    return "\n".join(out)


def env_summary():
    envs = {}
    for p in sorted(glob.glob(os.path.join(P.ENV_DIR, "*.json"))):
        d = AS.load_json(p)
        if d:
            envs[os.path.basename(p)[:-5]] = d
    keys = ("jax", "jaxlib", "jaxfluids", "jaxfluids_commit", "python_short", "device_kind", "nvidia_smi",
            "x64_enabled", "numpy", "jax_cuda_plugin", "jvp_rule_in_effect", "stable_tangent_flag")
    rows = []
    for k in keys:
        vals = sorted({json.dumps(v.get(k), sort_keys=True) for v in envs.values()})
        rows.append([k, "; ".join(vals) if vals else "-", len(vals)])
    hosts = sorted({v.get("hostname") for v in envs.values() if v.get("hostname")})
    dates = sorted(v.get("date_utc") for v in envs.values() if v.get("date_utc"))
    return "\n".join(["%d env records (results/env_records). Hosts: %s. Dates (UTC) %s .. %s." % (
        len(envs), ", ".join(hosts) or "-", dates[0] if dates else "-", dates[-1] if dates else "-"), "",
        T(["key", "distinct values", "#"], rows)])


def main():
    summ, tables, S = AS.assemble()
    res, chk, _X = L5M.build(S)
    L5M.write(res, chk)
    R = []
    R += ["# E4 follow-ups: report (numbers only)", "",
          "Assembled %s from `%s`. Per-launch rows and status counts: %s. Unreadable entry files: %d." % (
              summ["assembled_utc"], P.RESULTS_NAME, json.dumps({k: v["status_counts"] for k, v in
                                                                 summ["launches"].items()}), len(summ["unreadable"])),
          "", "Conventions: J_G applications in real JVPs (2 per complex matvec, decision 3); z_L = h |lambda_max(J_G)| "
              "(M4a power, same state/grid); tables per launch with every column in results/<L>/table.csv.", ""]
    R += ["## (i) L1: T4 by four shifted solves, factor counts vs direct T4", "", sec_L1(tables, ("L1",)), ""]
    R += ["## (ii) L2: wall per solve by method", "", sec_L2(tables), ""]
    R += ["## (iii) L3: outer / inner counts, (i) unpreconditioned vs (ii) right-preconditioned", "",
          sec_L3(tables, ("L3",)), ""]
    R += ["## (iv) L4: P3 states", "", "### State table", "", sec_states(tables, "L4", S), "",
          "### M4 eigenvalues and z = h |lambda|", "", sec_m4(tables, "L4"), "",
          "### M5", "", sec_m56(tables, "L4", "M5"), "", "### M6", "", sec_m56(tables, "L4", "M6"), "",
          "### L1", "", sec_L1(tables, ("L4",)), "", "### L3", "", sec_L3(tables, ("L4",)), ""]
    R += ["## (v) L5: cost per unit simulated time (formulas and inputs next to each number)", "",
          "The sanaa_scheme learned remainder is not costed. Full CSV/JSON: results/L5/.", "", sec_L5(res), ""]
    R += ["## (vi) L6: norms for the accuracy limit", "", sec_L6(tables), ""]
    R += ["## (vii) L7: Q1 bridge (Q1a, Q1b)", "", "### State table", "", sec_states(tables, "L7", S), "",
          "### M4", "", sec_m4(tables, "L7"), "", "### M5", "", sec_m56(tables, "L7", "M5"), "",
          "### M6", "", sec_m56(tables, "L7", "M6"), "", "### L1", "", sec_L1(tables, ("L7",)), "",
          "### L3", "", sec_L3(tables, ("L7",)), "", "### L5 rows (Q1a, Q1b)", "",
          sec_L5(res, set(P.L7_STATES)), ""]
    R += ["## (viii) Checks", "", sec_checks(tables, S, chk), ""]
    try:
        with open(DEV_MD) as fh:
            dev = fh.read()
    except Exception as ex:
        dev = "(report/E4_deviations.md not readable: %s)" % ex
    R += ["## (ix) Deviations (report/E4_deviations.md, verbatim)", "", dev.rstrip("\n"), ""]
    bad = []
    for L in P.LAUNCHES:
        for r in (tables.get(L) or {}).get("rows") or []:
            st = r.get("status")
            if st != "ok" or (r["_kind"] == "CHK" and r.get("chk_pass") is not True):
                bad.append([L, r["entry_id"], st, r.get("chk_pass") if r["_kind"] == "CHK" else "-"])
        if L == "L6":
            for r in (tables.get(L) or {}).get("long") or []:
                if r.get("status") != "ok" and r.get("population") is None:
                    bad.append([L, r["entry_id"], r.get("status"), "-"])
    cnt = Counter(b[2].split(":")[0] if isinstance(b[2], str) and b[2].startswith("error") else b[2] for b in bad)
    R += ["## Entries not ok or pending", "", "Counts: %s." % json.dumps(cnt), "",
          T(["launch", "entry", "status", "check pass"], bad), ""]
    R += ["## Environment (results/env_records)", "", env_summary(), ""]
    out = os.path.join(P.REPORT_DIR if P.RESULTS_NAME == "results" else os.path.join(P.RESULTS_DIR, "report"),
                       "E4_report.md")
    AS.write_atomic(out, "\n".join(R) + "\n")
    print("== e4_report -> %s (%d lines)" % (out, len(R)), flush=True)


if __name__ == "__main__":
    main()
