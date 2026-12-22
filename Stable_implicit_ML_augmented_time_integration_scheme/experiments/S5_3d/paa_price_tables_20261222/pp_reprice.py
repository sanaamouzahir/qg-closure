"""pp_reprice.py -- LAPTOP re-pricing of the 7 Lecoanet 2-D comparator reports (comparator_vs_HERM_20261222/
kh2d_lecoanet_drho1_*) on the alone-timed tables of pp_table.py.  No jax, no ORCD; json / csv inputs only.
Inputs:
  --tables   the job's fetched output folder (plan.json, tables/<case>__main.json, tables/agree.json, checks/check.json)
  --herm     the HERM campaign records (Downloads/herm_campaign_records_20261214: runs/<case>/rung<r>/seg_*/... json)
  --paa      the comparator RUN's json (paa_job2_run_3: runs/<case>/<ark3|ark4>_rung<r>/{end.json, seg_*/end.json}),
             fetched fresh (the ARK runs of job 33783935 may have finished since 22 Dec)
  --reports  the 22 Dec report folder (its per-case CSVs give the errors and floors; never re-scored here)
Pricing = pp_price (hl_v2price.WPPrice kbar for HERM, cmp20_price.price_new for ARK, lk_chain slab keys).
Rows: every HERM-locked (exit ON) rung at every save of the report; every ARK run whose end.json says completed (whole
run = the compare time).  The C0 HERM exit-OFF and HERMES rows are NOT priced (hh-job ledgers; HERMES net not timed in
this table): listed as such.
Consistency (L003, STOP = rc 3): HERM f, f_fd, solve_r, solve_c, gmres_it_r, gmres_it_c at each save == the report CSV's;
ARK f == stages x steps and solve_r == implicit stages x steps (3 / 5); priced cost > 0; no missing key or fit; the
table's own check (checks/check.json) ok.
Outputs (--out): <report>_priced.csv (every row, all columns), <report>_pairs.csv (every HERM x ARK pair at the compare
time: errors, costs, ratio, verdict), PRICED_SUMMARY.md (one section per case, no pooling across cases).
    python -I pp_reprice.py --tables T --herm H --paa P --reports R --out O"""
import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pp_price as PP  # noqa: E402

REPORT = {"C0": "kh2d_lecoanet_drho1_as_published", "C1": "kh2d_lecoanet_drho1_linearK_low",
          "C2": "kh2d_lecoanet_drho1_linearK_high", "C3": "kh2d_lecoanet_drho1_T3K_low",
          "C4": "kh2d_lecoanet_drho1_T3K_mid", "C5": "kh2d_lecoanet_drho1_T3K_high", "V1": "kh2d_lecoanet_drho1_steam"}
ARK_STAGES = {"ark3": (4, 3), "ark4": (6, 5)}        # (f per step, implicit solves per step): ARS(3,4,3), ARK4(3)6L[2]SA
FLOOR_X = 3.0                                          # the reports' floor-limited mark: err < 3 x floor
NOTES = []


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def report_rows(path):
    return list(csv.DictReader(open(path, newline=""))) if os.path.exists(path) else []


def rep_err(rows, scheme, exit_rule, rung, t):
    for r in rows:
        if r["scheme"] == scheme and r["exit_rule"] == exit_rule and r["rung"] == str(rung) and \
                fnum(r.get("save_t")) is not None and abs(fnum(r["save_t"]) - t) < 1e-9:
            return r
    return None


def price_case(a, case, pl, problems):
    rep = report_rows(os.path.join(a.reports, REPORT[case] + ".csv"))
    tsha = PP.rjson(os.path.join(a.tables, "checks", "check.json"), {}).get("cases", {}).get(case, {}).get("sha256")
    Ns = {int(r["rung"]): (int(r["N"]), float(r["dt"])) for r in pl["rungs"]}
    saves = sorted({fnum(r["save_t"]) for r in rep if r["scheme"] == "HERM" and fnum(r.get("save_t"))})
    rows = []
    for camp, r in PP.HERM_RUNS[case]:
        if r not in Ns:
            continue
        N, dt = Ns[r]
        d = os.path.join(a.herm, camp, "runs", case, "rung%d" % r)
        meta = PP.rjson(os.path.join(d, "meta.json"), {}) or {}
        if repr(float(meta.get("dt", "nan"))) != repr(dt):
            problems.append("%s HERM rung %d: meta dt %r != table dt %r" % (case, r, meta.get("dt"), dt))
        for t in saves:
            tot, st, info = PP.herm_ledger(d, t)
            c = PP.price_herm(a.tables, case, N, tot, st)
            fl = {k: sum(v for kk, v in tot.items() if kk.split("|", 1)[1] == k) for k in
                  ("f", "f_fd", "solve_r", "solve_c", "gmres_it_r", "gmres_it_c")}
            rr = rep_err(rep, "HERM", "ON", r, t) or {}
            for k, v in fl.items():
                if rr and fnum(rr.get(k)) is not None and int(fnum(rr[k])) != v:
                    problems.append("%s HERM rung %d t %g: %s %d != report %s" % (case, r, t, k, v, rr[k]))
            if c["C"] is None or c["missing"] or not c["C"] > 0:
                problems.append("%s HERM rung %d t %g: unpriced %s" % (case, r, t, c["missing"]))
            err, floor = fnum(rr.get("err_rel_l2")), fnum(rr.get("floor"))
            rows.append(dict(case=case, scheme="HERM", exit_rule="ON", rung=r, N=N, dt=dt, save_t=t, status="finished",
                             err_rel_l2=err, floor=floor,
                             floor_limited=(err is not None and floor is not None and err < FLOOR_X * floor),
                             priced_f=c["C"], start_ramp_f=c["start_f"], **fl, rows_superseded=info["superseded"],
                             ramps=info["ramps"], pricing="hl_v2price.WPPrice kbar (start + bookkeeping excluded)",
                             table_sha256=tsha, folder="%s/runs/%s/rung%d" % (camp, case, r), missing=";".join(c["missing"])))
    for sch in ("ark3", "ark4"):
        for r, (N, dt) in sorted(Ns.items()):
            td = os.path.join(a.paa, "runs", case, "%s_rung%d" % (sch, r))
            led, end = PP.ark_ledger(td)
            if not end or end.get("status") != "ok":
                rows.append(dict(case=case, scheme=sch.upper(), rung=r, N=N, dt=dt, status=(end or {}).get("result") or
                                 "not finished (no end.json)", folder="paa_job2_run_3/runs/%s/%s_rung%d" % (case, sch, r)))
                continue
            steps = int(end.get("k") or 0)
            fs, ss = ARK_STAGES[sch]
            if int(led.get("f", -1)) != fs * steps or int(led.get("solve_r", -1)) != ss * steps:
                problems.append("%s %s rung %d: f %s / solve_r %s != %d / %d x %d steps" % (
                    case, sch, r, led.get("f"), led.get("solve_r"), fs, ss, steps))
            c = PP.price_ark(a.tables, case, sch, N, led)
            C = c.get("C_v2_kbar")
            if C is None or c.get("missing") or not C > 0:
                problems.append("%s %s rung %d: unpriced %s" % (case, sch, r, c.get("missing")))
            rr = rep_err(rep, sch.upper(), "", r, pl["t_compare"]) or {}
            err, floor = fnum(rr.get("err_rel_l2")), fnum(rr.get("floor"))
            if not rr:
                NOTES.append("%s %s rung %d: finished but not scored in the report (priced; unranked until scored)" % (
                    case, sch, r))
            rows.append(dict(case=case, scheme=sch.upper(), exit_rule="", rung=r, N=N, dt=dt, save_t=pl["t_compare"],
                             status="finished", err_rel_l2=err, floor=floor,
                             floor_limited=(err is not None and floor is not None and err < FLOOR_X * floor),
                             priced_f=C, C_other=c.get("C_other"), C_solves_kbar=c.get("C_solves_kbar"),
                             f=led.get("f"), f_fd=0, solve_r=led.get("solve_r"), solve_c=0,
                             gmres_it_r=led.get("gmres_it_r"), gmres_it_c=0, steps=steps,
                             pricing="cmp20_price.price_new (warm, %s)" % c.get("solve_pricing"), flags=c.get("flags"),
                             fit=json.dumps(c.get("fits")), table_sha256=tsha,
                             folder="paa_job2_run_3/runs/%s/%s_rung%d" % (case, sch, r), missing=c.get("missing")))
    unpriced = sorted({(r["scheme"], r["exit_rule"], r["rung"]) for r in rep if r["scheme"] in ("HERMES",) or
                       (r["scheme"] == "HERM" and r["exit_rule"] == "OFF")})
    return rows, unpriced


def pairs_of(rows, tc):
    herm = [r for r in rows if r["scheme"] == "HERM" and abs(r["save_t"] - tc) < 1e-9 and r.get("priced_f")]
    ark = [r for r in rows if r["scheme"] in ("ARK3", "ARK4") and r.get("priced_f") and r.get("err_rel_l2") is not None]
    out = []
    for h in herm:
        for k in ark:
            both_floor = bool(h["floor_limited"] and k["floor_limited"])
            acc = "tie (both floor-limited)" if both_floor else ("ARK" if k["err_rel_l2"] < h["err_rel_l2"] else "HERM")
            ratio = k["priced_f"] / h["priced_f"]
            if both_floor:
                v = "cheaper: %s (accuracy unrankable at the floor)" % ("ARK" if ratio < 1 else "HERM")
            elif (k["err_rel_l2"] <= h["err_rel_l2"]) and ratio <= 1:
                v = "ARK dominates (as accurate or more, cheaper or equal)"
            elif (h["err_rel_l2"] <= k["err_rel_l2"]) and ratio >= 1:
                v = "HERM dominates (as accurate or more, cheaper or equal)"
            else:
                v = "trade-off (%s more accurate, %s cheaper)" % (acc, "ARK" if ratio < 1 else "HERM")
            out.append(dict(case=h["case"], t=tc, herm_rung=h["rung"], herm_err=h["err_rel_l2"],
                            herm_floor_limited=h["floor_limited"], herm_f=h["priced_f"], ark=k["scheme"],
                            ark_rung=k["rung"], ark_err=k["err_rel_l2"], ark_floor_limited=k["floor_limited"],
                            ark_f=k["priced_f"], ratio_ark_over_herm=ratio, more_accurate=acc, verdict=v))
    return out


def md_case(case, pl, rows, pairs, unpriced):
    L = ["## %s (%s), compared at t %g" % (case, REPORT[case], pl["t_compare"]), "",
         "| scheme | rung | N | dt | save t | err rel L2 | floor-limited | priced f | start ramp f (excluded) | f | solves r / c | GMRES r / c |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("status") != "finished":
            L.append("| %s | %d | %d | %.5g | – | – | – | not priced: %s | – | – | – | – |" % (
                r["scheme"], r["rung"], r["N"], r["dt"], r["status"]))
            continue
        L.append("| %s%s | %d | %d | %.5g | %g | %s | %s | %s | %s | %s | %s / %s | %s / %s |" % (
            r["scheme"], " (exit ON)" if r["scheme"] == "HERM" else "", r["rung"], r["N"], r["dt"], r["save_t"],
            "%.3g" % r["err_rel_l2"] if r.get("err_rel_l2") is not None else "not scored",
            r.get("floor_limited"), "%.0f" % r["priced_f"] if r.get("priced_f") else "UNPRICED",
            "%.0f" % r["start_ramp_f"] if r.get("start_ramp_f") is not None else "–", r.get("f"), r.get("solve_r"),
            r.get("solve_c"), r.get("gmres_it_r"), r.get("gmres_it_c")))
    L += ["", "| HERM rung | HERM err | HERM f | ARK run | ARK err | ARK f | ARK/HERM | verdict |", "|---|---|---|---|---|---|---|---|"]
    for p in pairs:
        L.append("| %d | %.3g%s | %.0f | %s rung %d | %.3g%s | %.0f | %.3f | %s |" % (
            p["herm_rung"], p["herm_err"], " ⚑" if p["herm_floor_limited"] else "", p["herm_f"], p["ark"], p["ark_rung"],
            p["ark_err"], " ⚑" if p["ark_floor_limited"] else "", p["ark_f"], p["ratio_ark_over_herm"], p["verdict"]))
    if unpriced:
        L += ["", "Not priced here: %s (hh-job ledgers; the HERMES net forward is not in this table)." % ", ".join(
            "%s exit %s rung %s" % u for u in unpriced)]
    return L + [""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--herm", required=True)
    ap.add_argument("--paa", required=True)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(REPORT))
    a = ap.parse_args(argv)
    P = PP.rjson(os.path.join(a.tables, "plan.json"))
    chk = PP.rjson(os.path.join(a.tables, "checks", "check.json"), {}) or {}
    problems = []
    if not chk.get("ok"):
        problems.append("the job's checks/check.json is not ok (or missing)")
    md = ["# Lecoanet 2-D comparator cases re-priced on the alone-timed V2 tables", "",
          "Priced f = RHS-equivalents on the case's own table (pp_table.py, L40S, alone). HERM: hl_v2price.WPPrice kbar, "
          "start ramps and bookkeeping excluded. ARK: cmp20_price.price_new, warm joint fit at the rung's own N, kbar. "
          "⚑ = err < 3 x floor. No number is pooled across cases.", ""]
    for case in a.cases.split(","):
        pl = P["cases"][case]
        rows, unpriced = price_case(a, case, pl, problems)
        pairs = pairs_of(rows, pl["t_compare"])
        PP.wcsv(os.path.join(a.out, REPORT[case] + "_priced.csv"), rows)
        if pairs:
            PP.wcsv(os.path.join(a.out, REPORT[case] + "_pairs.csv"), pairs)
        md += md_case(case, pl, rows, pairs, unpriced)
    md += ["## Consistency checks (L003)", ""] + (["- STOP: %s" % p for p in problems] or
                                                  ["- all pass: HERM counters == the report CSVs at every save; ARK "
                                                   "f / solves == stages x steps; every row priced, cost > 0"])
    md += [""] + ["- note: %s" % n for n in NOTES]
    with open(os.path.join(a.out, "PRICED_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(problems) or "consistency: all pass")
    print("[pp_reprice] wrote %s" % a.out)
    return 3 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
