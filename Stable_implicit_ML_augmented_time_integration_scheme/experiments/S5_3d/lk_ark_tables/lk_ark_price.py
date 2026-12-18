"""lk_ark_price.py -- LAPTOP (CPU, no jax) pricing of the 8 ARK3 runs of the 2-D Lecoanet cases, once the job's
<case>__cmp20.json tables exist, and the ARK3 / HERM ratios.  The checked harness:
  1. gate: the 3-D re-pricing (lk_ark_tables.gate3d) on the laptop copy of cmp20 run_2 must be EXACT (40 of 40);
  2. the fetched tables: sha256 == the job's report/TABLES_SHA256.txt; the job's checks/check.json ok;
     each case's main table sha256 starts with the one in docs (COST_HERM_vs_ARK_lab_cases_20261218.md, table (b));
  3. every run priced by cmp20_price.price_new (T = main + cmp20; lk_ark_tables.price_case: own-N fit from the cmp20
     table, per-solve k, finite); the job's in-job prices (report/ark3_priced_check.csv) must agree EXACTLY;
  4. --write: priced_f / price_source / note of the 8 ARK3 rows filled in docs/cost_tables_20261218/<case>.csv and
     all_cases.csv (every other cell and row byte-identical), and ark3_vs_herm_20261218.csv written: per case and
     target (1e-6 .. 1e-9, relative L2 at T), the cheapest HERM-locked (exit rule on) run and the cheapest ARK3 run
     meeting it, and the ratio ARK3 / HERM.  Without --write: printed only.
    python -B lk_ark_price.py --tree SI --job-out NEWCOPY --run256 R256 --run512 R512 --cmp3d RUN3D --docs DOCS [--write]
Exit 0 ok; 5 gate not exact; 6 a check failed."""
import argparse
import csv
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_ark_tables as LA  # noqa: E402

MAIN_SHA16 = {"LKHc2em5_256": "a98766d6e74b4ef6", "LKHc1em2_256": "23b6025b70b7314e",
              "LKHc4em2_256": "2dbba080b583ca1d", "LKHc1em2_512": "9de98b89346c79c2"}
TARGETS = (1e-6, 1e-7, 1e-8, 1e-9)
RATIO_COLS = ["case", "target_relL2", "herm_N", "herm_priced_f", "herm_err_relL2", "ark3_N", "ark3_priced_f",
              "ark3_err_relL2", "ratio_ark3_over_herm", "ref_floor_T", "floor_limited", "note"]


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if LA.fin(v) else None


def read_csv(p):
    raw = open(p, newline="", encoding="utf-8").read()
    nl = "\r\n" if "\r\n" in raw else "\n"
    rd = csv.DictReader(io.StringIO(raw, newline=""))
    return rd.fieldnames, list(rd), nl, raw


def write_csv(p, cols, rows, nl):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator=nl)
    w.writeheader()
    w.writerows(rows)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        fh.write(buf.getvalue())


def fill_rows(rows, priced, job):
    """the ARK3 rows (case, ARK3, warm, N) of `priced` get priced_f / price_source / note; returns the count filled"""
    by = {(r["case"], int(r["N"])): r for r in priced}
    n = 0
    for r in rows:
        if r["scheme"] != "ARK3" or r["start"] != "warm":
            continue
        p = by.get((r["case"], int(float(r["N"]))))
        if p is None:
            continue
        r["priced_f"] = repr(float(p["priced_f"]))
        r["price_source"] = ("cmp20_price.price_new on tables/%s__main.json (sha %s) + %s__cmp20.json (sha %s, job %s; "
                             "ARK3 family at N %d, per-solve k)" % (r["case"], p["main_sha256"][:16], r["case"],
                                                                     p["cmp20_sha256"][:16], job, p["fit_N"]))
        keep = [x for x in (r.get("note") or "").split("; ") if x and not x.startswith("unpriced") and
                not x.startswith("non-solve part")]
        r["note"] = "; ".join(["priced 18 Dec (ARK3 solve family timed alone on the L40S); solves %.1f f of %.1f f" % (
            float(p["priced_f"]) - float(p["C_other"]), float(p["priced_f"]))] + keep)
        n += 1
    return n


def ratios(rows):
    out = []
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(r)
    for case in sorted(by_case):
        rs = by_case[case]
        herm = [r for r in rs if r["scheme"] == "HERM_locked" and r["status"] == "ok" and r.get("exit_rule") == "true"
                and fnum(r["priced_f"]) is not None and fnum(r["err_relL2_T"]) is not None]
        ark = [r for r in rs if r["scheme"] == "ARK3" and r["status"] == "ok" and fnum(r["priced_f"]) is not None and
               fnum(r["err_relL2_T"]) is not None]
        floor = next((fnum(r["ref_floor_T"]) for r in rs if fnum(r.get("ref_floor_T")) is not None), None)
        for t in TARGETS:
            h = min((r for r in herm if fnum(r["err_relL2_T"]) <= t), key=lambda r: fnum(r["priced_f"]), default=None)
            a = min((r for r in ark if fnum(r["err_relL2_T"]) <= t), key=lambda r: fnum(r["priced_f"]), default=None)
            note = []
            if h is None:
                note.append("HERM not reached")
            if a is None:
                note.append("ARK3 not reached")
            out.append(dict(case=case, target_relL2=t, herm_N=h and h["N"], herm_priced_f=h and h["priced_f"],
                            herm_err_relL2=h and h["err_relL2_T"], ark3_N=a and a["N"],
                            ark3_priced_f=a and a["priced_f"], ark3_err_relL2=a and a["err_relL2_T"],
                            ratio_ark3_over_herm=(fnum(a["priced_f"]) / fnum(h["priced_f"]) if h and a else None),
                            ref_floor_T=floor, floor_limited=(None if floor is None else t / floor < 10),
                            note="; ".join(note)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--job-out", required=True, help="laptop copy of the job's NEW folder (tables/, report/, checks/)")
    ap.add_argument("--run256", required=True)
    ap.add_argument("--run512", required=True)
    ap.add_argument("--cmp3d", required=True)
    ap.add_argument("--docs", required=True, help="docs/cost_tables_20261218")
    ap.add_argument("--spec-json", default=None, help="laptop tests only")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    _LJ, CP = LA.import_tree(a.tree)
    g = LA.gate3d(CP, a.cmp3d)
    print("gate3d: %d rows, %d not exact" % (g["n"], g["not_exact"]))
    if not g["ok"]:
        return 5
    if a.spec_json:
        spec = json.load(open(a.spec_json))
    else:
        spec = [dict(s, run={LA.R256: a.run256, LA.R512: a.run512}[s["run"]]) for s in LA.SPEC]
    why = []
    chk = LA.rjson(os.path.join(a.job_out, "checks", "check.json"), {}) or {}
    if not chk.get("ok"):
        why.append("job check.json not ok")
    want = {}
    for ln in open(os.path.join(a.job_out, "report", "TABLES_SHA256.txt")):
        h, p = ln.split()
        want[p] = h
    jobs = set()
    priced = []
    for s in spec:
        c = s["case"]
        p = "tables/%s__cmp20.json" % c
        got = LA.sha(os.path.join(a.job_out, p)) if os.path.isfile(os.path.join(a.job_out, p)) else None
        if got != want.get(p):
            why.append("%s sha %s != job's %s" % (p, got, want.get(p)))
        msha = LA.sha(os.path.join(s["run"], "tables", "%s__main.json" % c))
        if c in MAIN_SHA16 and not msha.startswith(MAIN_SHA16[c]):
            why.append("%s main table sha %s != docs %s" % (c, msha[:16], MAIN_SHA16[c]))
        rows, pw = LA.price_case(CP, s, os.path.join(a.job_out, "tables"))
        why += ["%s %s" % (c, x) for x in pw]
        jobs.add(str((LA.rjson(os.path.join(a.job_out, p), {}) or {}).get("job")))
        priced += rows
    inj = {}
    pj = os.path.join(a.job_out, "report", "ark3_priced_check.csv")
    for r in csv.DictReader(open(pj, newline="")):
        inj[(r["case"], int(r["N"]))] = float(r["priced_f"])
    for r in priced:
        if inj.get((r["case"], r["N"])) != r["priced_f"]:
            why.append("%s N %d: laptop %r != job %r" % (r["case"], r["N"], r["priced_f"], inj.get((r["case"], r["N"]))))
    for r in priced:
        print("%s ARK3 N %d: %.1f f (non-solve %.1f, fit N %s %s) rel L2 %s %s" % (
            r["case"], r["N"], r["priced_f"] or float("nan"), r["C_other"] or float("nan"), r["fit_N"], r["fit_table"],
            r["err_relL2_T"], r["why"] or "ok"))
    if why:
        print("CHECK FAILED: %s" % why)
        return 6
    job = ",".join(sorted(jobs))
    allp = os.path.join(a.docs, "all_cases.csv")
    cols, rows_all, nl_all, _raw = read_csv(allp)
    rows_all_new = [dict(r) for r in rows_all]
    n_all = fill_rows(rows_all_new, priced, job)
    per_case = {}
    for s in spec:
        cp = os.path.join(a.docs, "%s.csv" % s["case"])
        cc, rr, nl, _r = read_csv(cp)
        rr2 = [dict(r) for r in rr]
        per_case[cp] = (cc, rr2, nl, fill_rows(rr2, priced, job))
    rat = ratios([r for r in rows_all_new if r["case"] in set(s["case"] for s in spec)])
    for r in rat:
        print("ratio %s @ %g: HERM N %s %s f | ARK3 N %s %s f | ARK3/HERM %s %s" % (
            r["case"], r["target_relL2"], r["herm_N"], r["herm_priced_f"], r["ark3_N"], r["ark3_priced_f"],
            r["ratio_ark3_over_herm"], r["note"]))
    if n_all != len(priced) or any(v[3] != sum(1 for p in priced if os.path.basename(k) == p["case"] + ".csv")
                                   for k, v in per_case.items()):
        print("CHECK FAILED: filled %d rows in all_cases.csv for %d priced runs" % (n_all, len(priced)))
        return 6
    if not a.write:
        print("dry: nothing written (--write to fill %d rows + %s)" % (n_all, os.path.join(a.docs,
                                                                                         "ark3_vs_herm_20261218.csv")))
        return 0
    write_csv(allp, cols, rows_all_new, nl_all)
    for cp, (cc, rr2, nl, _n) in per_case.items():
        write_csv(cp, cc, rr2, nl)
    write_csv(os.path.join(a.docs, "ark3_vs_herm_20261218.csv"), RATIO_COLS, rat, "\n")
    print("written: %d rows priced in all_cases.csv + %d case CSVs; ark3_vs_herm_20261218.csv (%d rows)" % (
        n_all, len(per_case), len(rat)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
