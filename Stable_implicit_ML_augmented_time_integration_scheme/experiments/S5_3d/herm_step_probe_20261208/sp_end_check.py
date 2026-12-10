"""sp_end_check.py -- end-of-job assertion (lessons rule 4, second occurrence of "a job did nothing yet ended 0:0").

Reads the RUN's final files only, never the phase / resume markers, and says whether the job delivered:
  v2 (sp_v2_job.slurm): for every case of the job's list (sp_v2_cases.cases(jobs)):
      levels/<case>.json status 'accepted'  -> search/<case>.json with a ladder (N list) and a keep verdict,
                                               probe rows of the case in probe_rows.csv, the reference run's marker ok;
      or a documented terminal status        -> STOP whose reason is physical ("D not within", "D not positive"),
                                               or keep-rule FAIL in search/<case>.json (spec v2 4c).
      Anything else (missing level, mechanical STOP, missing search / rows) is a missing piece.
  s2 (s2_job.slurm): for every case of the case json: <case>/s2/RECORD_COUNTS.md, RECORDS_MANIFEST.csv, s2_checks.json
      exist, and s2_status.json lists no failure for the case.
Exit 0 only when nothing is missing; else 7 with the list.  usage:
    python -B sp_end_check.py v2 --run RUN --jobs A[,B,C]
    python -B sp_end_check.py s2 --run RUN --cases CASES_JSON
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

PHYSICAL_STOP = ("D not within", "D not positive")


def rj(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def check_v2(run, jobs):
    import sp_v2_cases as VC
    miss, ok = [], []
    rows = []
    pr = os.path.join(run, "probe_rows.csv")
    if os.path.isfile(pr):
        with open(pr, newline="") as fh:
            rows = list(csv.DictReader(fh))
    for c in VC.cases(jobs):
        cid = c["id"]
        n0 = len(miss)
        lv = rj(os.path.join(run, "levels", cid + ".json"))
        if not lv:
            miss.append("%s: no level file" % cid)
            continue
        st, why = lv.get("status"), str(lv.get("why", ""))
        if st == "STOP":
            if any(w in why for w in PHYSICAL_STOP):
                ok.append("%s: terminal STOP (%s)" % (cid, why[:80]))
            else:
                miss.append("%s: STOP not terminal (%s)" % (cid, why[:120]))
            continue
        if st != "accepted":
            miss.append("%s: level status %r" % (cid, st))
            continue
        se = rj(os.path.join(run, "search", cid + ".json"))
        if not se:
            miss.append("%s: accepted level but no search/%s.json" % (cid, cid))
            continue
        try:
            import sp_v2_job as VJ
            rule = VJ.SEARCH_RULE
        except Exception:                                          # noqa: BLE001
            rule = None
        if rule and se.get("rule_version") != rule:
            miss.append("%s: search/%s.json is from rule %r, not the current %r" % (cid, cid, se.get("rule_version"), rule))
            continue
        keep = (se.get("keep") or {})
        lad = (se.get("ladder") or {}).get("N") or []
        if keep.get("ok") is False:
            ok.append("%s: terminal keep-rule FAIL (%s)" % (cid, keep.get("rule")))
            continue
        if not lad:
            miss.append("%s: search has no ladder" % cid)
        if not any(r.get("case") == cid for r in rows):
            miss.append("%s: no probe rows" % cid)
        refs = [f for f in os.listdir(os.path.join(run, "done", "runs")) if f.startswith(cid + "_N") and
                f.endswith(".json") and ".failed_" not in f] if os.path.isdir(os.path.join(run, "done", "runs")) else []
        st_ref = [(rj(os.path.join(run, "done", "runs", f)) or {}) for f in refs]
        # job B cut (9 Dec, sp_v2_cases.REF_FACTOR 0 on 128^2 / 256^2): no reference HERM is run there, by design, so the
        # reference is required only where the case table asks for one (job 32474899 failed this check on 2 such cases)
        if int(c.get("ref_factor", 4)) and not any(x.get("leg") == "ref" and x.get("status") == "ok" for x in st_ref):
            miss.append("%s: no finished reference run" % cid)
        if len(miss) == n0:
            ok.append("%s: accepted, ladder %s" % (cid, lad))
    return ok, miss


def check_s2(run, cases_json, case_root=None, only=None):
    cj = rj(cases_json) or {}
    status = rj(os.path.join(run, "s2_status.json")) or {}
    fails = status.get("fails") or []
    miss, ok = [], []
    for c in cj.get("cases", []):
        cid = c["case"]
        if only and cid not in only:
            continue
        s2 = os.path.join(case_root or run, cid, "s2")
        m = [f for f in ("RECORD_COUNTS.md", "RECORDS_MANIFEST.csv", "s2_checks.json")
             if not os.path.isfile(os.path.join(s2, f))]
        if m:
            miss.append("%s: missing %s" % (cid, ", ".join(m)))
        fl = [f for f in fails if (f[0] if isinstance(f, (list, tuple)) else f) == cid]
        if fl:
            miss.append("%s: s2_status failures %s" % (cid, fl))
        if not m and not fl:
            ok.append("%s: records delivered" % cid)
    if not cj.get("cases"):
        miss.append("case json lists no case")
    return ok, miss


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("v2", "s2"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--jobs", default=None)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--case-root", dest="case_root", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    if a.mode == "v2":
        ok, miss = check_v2(a.run, [x.strip() for x in (a.jobs or "").split(",") if x.strip()])
    else:
        ok, miss = check_s2(a.run, a.cases, a.case_root, a.only)
    for x in ok:
        print("END CHECK ok   " + x)
    for x in miss:
        print("END CHECK MISS " + x)
    out = dict(ok=not miss, delivered=ok, missing=miss)
    with open(os.path.join(a.run, "end_check_%s_%s.json" % (os.environ.get("SLURM_JOB_ID", "x"),
                                                           os.environ.get("SLURM_RESTART_COUNT", "0"))), "w") as fh:
        json.dump(out, fh, indent=1)
    print("END CHECK %s: %d delivered, %d missing" % ("OK" if not miss else "FAIL", len(ok), len(miss)))
    return 0 if not miss else 7


if __name__ == "__main__":
    sys.exit(main())
