"""shc_report.py -- the both-arms table of the SHC job (no jax): md/SHC_BOTH_ARMS.md + csv/shc_both_arms.csv.
Per arm (g10_plain, g10s_plain) x rung, never pooled: dt, dt/h_RK3, acoustic CFL, errors at T in both norms, passes and
q, fallbacks, full-step stop kinds, piece stop kinds, e_ref source census (attempts + pieces), min rho / min p / theta < 1
census / guard BREAK from the per-step monitor; then per arm row x norm x comparator (RK3, RK4, ARK3, ARK4 cold) the
exact equal-error N*, its f-eq and ours / it (f-eq HEADLINE = total - start: the start is excluded), read from
csv/foc_rows.csv (foc_report, run first by ltj's report).  A missing piece is 'not recorded', never a crash."""
import csv
import glob
import json
import math
import os

CAMP = "halves_fullT_vs_ark3_3d"
CASE = "SHC_64"
ARMS = ("g10_plain", "g10s_plain")
COMPS = ("rk3", "rk4", "ark3", "ark4")
NORMS = ("rel_l2", "scheme")
NR = "not recorded"


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def g(x, f="%.3g"):
    if isinstance(x, str):
        try:
            x = float(x)
        except ValueError:
            return x or NR
    return (f % x) if fin(x) else (NR if x is None else str(x))


def census(vals):
    out = {}
    for v in vals:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def med(v):
    v = sorted(x for x in v if fin(x))
    return v[len(v) // 2] if v else None


def arm_rows(out, arm):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "json", CAMP, "runs", arm + "*", "%s_N*.json" % CASE))):
        if p.endswith((".error.json", ".attempts.json")):
            continue
        try:
            r = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if str(r.get("arm_id", "")).split("__")[0] != arm:
            continue
        r["_path"] = p
        rows.append(r)
    return sorted(rows, key=lambda r: -int(r.get("N") or 0))


def row_summary(r):
    sd = r.get("steps_detail") or []
    atts = [a for s in sd for a in (s.get("attempts") or [])]
    pcs = [p for s in sd for p in (s.get("pieces") or [])]
    qa, qp = [], []
    for s in r.get("steps_log") or []:
        qa += [x for x in (s.get("attempt_rates") or []) if fin(x)]
    for p in pcs:
        qp += [x for x in (p.get("rates") or []) if fin(x)]
    lm = r.get("lean_monitor") or {}
    pps = r.get("passes_per_step") or []
    return dict(arm=str(r.get("arm_id", "")).split("__")[0], arm_id=r.get("arm_id"), N=r.get("N"), dt=r.get("dt"),
                dt_over_h_rk3=r.get("dt_over_h_rk3"), acoustic_cfl_max=r.get("acoustic_cfl_max"),
                status=r.get("status"), completed=r.get("completed"), guard_break=bool(r.get("guard_break")),
                broke_reason=r.get("broke_reason"), err_rel_l2=r.get("err_T_rel_l2"),
                err_scheme=r.get("err_T_scheme_norm"),
                passes_total=sum(int(p or 0) for p in pps) if pps else None,
                passes_per_step_mean=(sum(int(p or 0) for p in pps) / float(len(pps))) if pps else None,
                q_attempt_median=med(qa), q_attempt_max=max(qa) if qa else None, q_piece_median=med(qp),
                q_piece_max=max(qp) if qp else None, fallbacks=r.get("nsubfb"),
                step_stop_kinds=census(s.get("stop") for s in sd), piece_stop_kinds=census(
                    p.get("stop_kind") if p.get("ok") else "reject:%s" % p.get("rule") for p in pcs),
                e_ref_src_attempts=census(a.get("e_ref_src") for a in atts),
                e_ref_src_pieces=census(p.get("e_ref_src") for p in pcs), n_pieces=len(pcs),
                floor_knobs=r.get("floor_knobs"), preset=(r.get("scheme_options") or {}).get("preset"),
                rho_min=lm.get("rho_min"), p_min=lm.get("p_min"), steps_theta_lt_1=lm.get("steps_with_theta_lt_1"),
                faces_theta_lt_1_max=lm.get("faces_theta_lt_1_max"), all_finite=lm.get("all_finite"),
                n_observed=lm.get("n_observed"), sigma=(r.get("smooth_positivity") or {}).get("installed"),
                flux_d=(r.get("smooth_flux") or {}).get("d_repr"), path=r.get("_path"))


def foc_csv(out):
    p = os.path.join(out, "csv", "foc_rows.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return {(x.get("case"), x.get("arm_id"), str(x.get("N"))): x for x in csv.DictReader(fh)}


def write(out, price_root=None, work=None):
    fr = foc_csv(out)
    L = ["# SHC_64 (strong heater, constant density): plain Picard g10 vs g10s, per rung", "",
         "Per arm x rung, never pooled.  Costs in f-eq from the in-job L40S price table (ljc.prices); the HEADLINE excludes "
         "the start (headline = total - start).  Errors at T against the in-job smooth-flux RK3 h/4 reference.  'not "
         "recorded' = absent in the row.", ""]
    rows_csv, nbad = [], 0
    for arm in ARMS:
        R = [row_summary(r) for r in arm_rows(out, arm)]
        L += ["## %s" % arm, "",
              "| N | dt | dt/h_RK3 | acoustic CFL | status | rel l2 at T | scheme at T | passes (mean/step) | q attempts "
              "med / max | q pieces med / max | fallbacks | full-step stops | piece stops | e_ref src (attempts / pieces) | "
              "min rho | min p | steps theta<1 (max faces) | guard |", "|" + "---|" * 18]
        if not R:
            L.append("| no rows | " + " | ".join([NR] * 17) + " |")
            nbad += 1
        for x in R:
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s (%s) | %s / %s | %s / %s | %s | %s | %s | %s / %s | %s | %s | "
                     "%s (%s) | %s |" % (
                         x["N"], g(x["dt"], "%.4e"), g(x["dt_over_h_rk3"], "%.4g"), g(x["acoustic_cfl_max"]),
                         x["status"] or NR, g(x["err_rel_l2"]), g(x["err_scheme"]), g(x["passes_total"], "%d"),
                         g(x["passes_per_step_mean"], "%.2f"), g(x["q_attempt_median"]), g(x["q_attempt_max"]),
                         g(x["q_piece_median"]), g(x["q_piece_max"]), g(x["fallbacks"], "%d"),
                         json.dumps(x["step_stop_kinds"]) if x["step_stop_kinds"] else NR,
                         json.dumps(x["piece_stop_kinds"]) if x["piece_stop_kinds"] else "no pieces",
                         json.dumps(x["e_ref_src_attempts"]) if x["e_ref_src_attempts"] else NR,
                         json.dumps(x["e_ref_src_pieces"]) if x["e_ref_src_pieces"] else "no pieces",
                         g(x["rho_min"]), g(x["p_min"]), g(x["steps_theta_lt_1"], "%d"), g(x["faces_theta_lt_1_max"]),
                         "BREAK (%s)" % (x["broke_reason"] or "") if x["guard_break"] else "no"))
            rows_csv.append(dict({k: v for k, v in x.items() if not isinstance(v, dict)},
                                 **{k: json.dumps(v) for k, v in x.items() if isinstance(v, dict)}))
        L += ["", "### %s: equal error against the comparators (exact N*, both norms)" % arm, "",
              "| N | norm | ours error | ours f-eq headline (start excluded) / start / total | " +
              " | ".join("%s N* / f-eq / ours ÷ it" % s.upper() for s in COMPS) + " |", "|" + "---|" * (4 + len(COMPS))]
        for x in R:
            f = fr.get((CASE, x["arm"], str(x["N"]))) or {}         # foc_rows.csv: arm_id = the base arm (no __T<W>)
            for norm in NORMS:
                cells = []
                for s in COMPS:
                    t = "%s_cold_%s" % (s, norm)
                    v = f.get("%s_verdict" % t)
                    if not f or v in (None, "", "not searched", NR):
                        cells.append("not searched" if f else NR)
                        continue
                    ex = str(f.get("%s_exact" % t)) == "True"
                    cells.append("%s%s / %s / %s" % (f.get("%s_N_star" % t) or "-", "" if ex else " (not exact)",
                                                     g(f.get("%s_feq_N_star" % t), "%.0f"), g(f.get("ratio_%s" % t))))
                L.append("| %s | %s | %s | %s / %s / %s | %s |" % (
                    x["N"], norm, g(x["err_rel_l2"] if norm == "rel_l2" else x["err_scheme"]),
                    g(f.get("feq_headline"), "%.0f"), g(f.get("feq_start"), "%.0f"), g(f.get("feq_total"), "%.0f"),
                    " | ".join(cells)))
        L.append("")
    L += ["Comparator stability limits and runs: md/SMOOTH_FLUX_CMP.md (foc_report); per-step monitor of every run and "
          "the reference: md/LEAN_CHECKS.md."]
    os.makedirs(os.path.join(out, "md"), exist_ok=True)
    with open(os.path.join(out, "md", "SHC_BOTH_ARMS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    os.makedirs(os.path.join(out, "csv"), exist_ok=True)
    keys = []
    for x in rows_csv:
        for k in x:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out, "csv", "shc_both_arms.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys or ["empty"], restval=NR)
        w.writeheader()
        for x in rows_csv:
            w.writerow(x)
    print("[shc_report] %d arm rows (%s); md/SHC_BOTH_ARMS.md" % (len(rows_csv), ", ".join(
        "%s %d" % (a, sum(1 for x in rows_csv if x["arm"] == a)) for a in ARMS)))
    return 1 if nbad else 0
