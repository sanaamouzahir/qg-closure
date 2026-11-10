"""cgp_report.py -- the comparator-gap tables (no jax).  Per case x rung x norm x arm, never pooled.
  1. every rung, each arm (old rule g10_plain = staged run_ltj2 rows, high q only; new rule g10p_plain = this job's full-T
     rows): errors at T in both norms, f-eq cost (locked / in-job L40S prices, start excluded headline; start and total
     beside), f-type counts from the ledger, passes, rates q (median / max over every pass of attempts and pieces),
     fallbacks, leaves (h / h_RK3 histogram), step stops, piece stops, wall;
  2. equal error: for every arm row and norm, each comparator (RK3 / RK4 / ARK3 / ARK4, cold): the exact search record
     (N*, N* - 1, verdict) when written, and the bracket among ALL runs on disk (staged + this job's) with the cost ratio
     arm f-eq / comparator f-eq at N*;
  3. the stage manifest summary.
Writes OUT/md/CMP_GAPS_<PART>.md and OUT/csv/cgp_<part>_rows.csv, cgp_<part>_eqerr.csv.
    python -B cgp.py report --part hq|lq --out OUT --price-root P [--final]"""
import argparse
import csv
import glob
import json
import os

import cgp as CG
import g1s_report as GR

F, H = CG.F, CG.H
fin, g = GR.fin, GR.g


def rates(r):
    qs = []
    for s in r.get("steps_detail") or []:
        for x in list(s.get("attempts") or []) + list(s.get("pieces") or []):
            for q in x.get("rates") or []:
                if fin(q):
                    qs.append(float(q))
    qs.sort()
    return dict(n=len(qs), median=qs[len(qs) // 2] if qs else None, max=qs[-1] if qs else None)


def f_counts(r):
    led = r.get("ledger") or {}
    out = {}
    for k, n in led.items():
        kk = k.split("|", 1)[-1]
        if kk.startswith("f"):
            out[kk] = out.get(kk, 0) + n
    return out


def match_rec(out, scheme, norm, aid, case, N):
    p = (H.match_path(out, aid, case, N, norm, "cold") if scheme == "ark3"
         else F.cmp_match_path(out, scheme, "cold", norm, aid, case, N))
    return GR.load(p) if os.path.exists(p) else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=tuple(CG.PARTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    from integrators.scheme import rhem3 as R3
    part = CG.PARTS[a.part]
    J = CG.G1.jroot(a.out)
    md = ["# Comparator gaps, %s (%s)" % (a.part, "FINAL" if a.final else "interim"), "", part["words"], "",
          "Errors at T against the in-job smooth-flux reference record (rel l2 / scheme norm). Cost = f-eq at the L40S "
          "unit prices of %s, start excluded (headline). Every number per case x rung x norm x arm; nothing pooled." %
          a.price_root, ""]
    rows_csv, eq_csv = [], []
    for c in part["cases"]:
        arms = {arm: GR.rows_of(J, arm) for arm in part["targets"]}
        Ns = sorted({N for d in arms.values() for (cc, N) in d if cc == c}, reverse=True)
        md += ["## %s" % c, ""]
        if not Ns:
            md += ["no arm rows yet", ""]
            continue
        md += ["| N | dt/h_RK3 | arm | completed | rel l2 | scheme | f-eq head | f-eq start | f-eq total | f counts | "
               "passes | q median / max (n) | fallbacks | leaves (h/h_RK3: n) | step stops | piece stops | wall s |",
               "|" + "---|" * 17]
        summ = {}
        win = None
        for N in Ns:
            for arm, d in arms.items():
                r = d.get((c, N))
                if r is None:
                    continue
                win = win or int(r.get("window_h_rk3") or H.WINDOW)
                x = GR.summary(r, R3, a.price_root)
                q, fc = rates(r), f_counts(r)
                summ[(arm, N)] = (r, x)
                md.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s (%d) | %s | %s | %s | %s | "
                          "%s |" % (N, g(x["dt_over_h"], "%.4g"), arm, x["completed"], g(x["e_rel"]), g(x["e_sch"]),
                                    g(x["cost_head"], "%.4g"), g(x["cost_start"], "%.4g"), g(x["cost_total"], "%.4g"),
                                    fc, g(x["n_pass"]), g(q["median"]), g(q["max"]), q["n"], g(x["nsubfb"]),
                                    x["leaves"], x["step_stops"], x["piece_stops"], g(x["wall"], "%.0f")))
                rows_csv.append(dict(case=c, N=N, arm=arm, dt_over_h=x["dt_over_h"], completed=x["completed"],
                                     status=x["status"], broke=x["broke"], e_rel=x["e_rel"], e_sch=x["e_sch"],
                                     feq_head=x["cost_head"], feq_start=x["cost_start"], feq_total=x["cost_total"],
                                     cost_status=x["cost_status"], f_counts=json.dumps(fc), passes=x["n_pass"],
                                     q_median=q["median"], q_max=q["max"], q_n=q["n"], fallbacks=x["nsubfb"],
                                     nsteps=x["nsteps"], leaves=json.dumps(x["leaves"]),
                                     step_stops=json.dumps(x["step_stops"]), piece_stops=json.dumps(x["piece_stops"]),
                                     halvings=json.dumps(x["halvings"]), wall=x["wall"],
                                     floor_knobs=json.dumps(x["floor_knobs"]), path=r.get("_path")))
        st = GR.stored_cmp(J, c, win or H.WINDOW)
        md += ["", "Equal error (runs on disk: %s). Cell = search record N* / N*-1 (verdict) | bracket on disk N* (err) "
               "| cost x = arm f-eq / comparator f-eq at N*." % {s: len(v) for s, v in st.items()}, "",
               "| N | arm | norm | e arm | " + " | ".join(s.upper() for s in CG.COMPS) + " |",
               "|" + "---|" * (4 + len(CG.COMPS))]
        for (arm, N), (r, x) in sorted(summ.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            if not r.get("completed"):
                continue
            aid = r.get("arm_id") or arm
            for nm, ek in CG.G1.NORMS:
                e = r.get(ek)
                if not fin(e):
                    continue
                cells = []
                for s in CG.COMPS:
                    mr = match_rec(a.out, s, nm, aid, c, N)
                    m = GR.eq_search(st[s], e, ek)
                    cr, cs_ = None, None
                    if m["status"] == "bracketed":
                        cs_ = GR.summary(m["row"], R3, a.price_root)
                        if fin(x.get("cost_head")) and cs_ and fin(cs_.get("cost_head")) and cs_["cost_head"] > 0:
                            cr = x["cost_head"] / cs_["cost_head"]
                    srch = ("search N* %s / %s (%s)" % (mr.get("N_star"), mr.get("N_star_minus_1"),
                                                        str(mr.get("verdict"))[:50]) if mr else "no search record")
                    brk = ("bracket %d (%s) / %d, cost x %s" % (m["N_star"], g(m["err_N_star"]), m["N_star_minus_1"],
                                                                 g(cr, "%.3f")) if m["status"] == "bracketed" else
                           "not bracketed (meet >= %s, miss <= %s)" % (m["nearest_meet_N"], m["nearest_miss_below_N"]))
                    cells.append("%s; %s" % (srch, brk))
                    eq_csv.append(dict(case=c, N=N, arm=arm, norm=nm, e_arm=e, comparator=s, search=json.dumps(
                        {k: (mr or {}).get(k) for k in ("N_star", "N_star_minus_1", "err_N_star", "err_N_star_minus_1",
                                                        "verdict", "non_monotone", "n_probes")}),
                        bracket_status=m["status"], N_star=m.get("N_star"), err_N_star=m.get("err_N_star"),
                        N_star_minus_1=m.get("N_star_minus_1"), err_N_star_minus_1=m.get("err_N_star_minus_1"),
                        feq_head_arm=x.get("cost_head"), feq_head_comparator=(cs_ or {}).get("cost_head"),
                        cost_ratio=cr))
                md.append("| %d | %s | %s | %s | %s |" % (N, arm, nm, g(e), " | ".join(cells)))
        md.append("")
    stg = sorted(glob.glob(os.path.join(J, "cgp_stage", "STAGE_%s_*.json" % a.part)))
    if stg:
        m = GR.load(stg[-1])
        md += ["Stage (last of %d): %d items, %d json staged, refused %s" % (len(stg), m["n_items"], m["n_json_staged"],
                                                                           m["refused"]), ""]
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    with open(os.path.join(a.out, "md", "CMP_GAPS_%s.md" % a.part.upper()), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    for name, rows in (("rows", rows_csv), ("eqerr", eq_csv)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(a.out, "csv", "cgp_%s_%s.csv" % (a.part, name)), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys or ["empty"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print("[cgp report] md/CMP_GAPS_%s.md: %d rung rows, %d equal-error cells" % (a.part.upper(), len(rows_csv),
                                                                                len(eq_csv)), flush=True)
    return 0
