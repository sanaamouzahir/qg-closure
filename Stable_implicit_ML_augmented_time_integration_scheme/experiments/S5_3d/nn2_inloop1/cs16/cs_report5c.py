"""cs_report5c.py -- wp_report5b.py (unchanged) with ONE rule for the HERM / HERMES rows (coordinator 17 Nov): a run whose
summary has rc 6 = completed by the solver but unpriced IN-RUN only (nof's arithmetic net price refused: 'axpy_slope:
non-positive slope', the launch-floor noise of INCIDENT_LOG 16 Nov) is COUNTED AS COMPLETED; its cost is the V2 table's
(wp_report.price_run, independent of the in-run price, the headline).  Every row carries arith_price_failed (True for
those, False otherwise).  Commands as wp_report.py.
    python -B cs_report5c.py report --plan P --out RUN --census C"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wp16"))
import wp_report5b  # noqa: E402,F401  (installs report2..5 and the read fix on wp_report)
import wp_report as WR  # noqa: E402
import wp_report5 as W5  # noqa: E402

_new0 = WR.new_rows


def pricing_only(sm):
    if not sm or sm.get("rc") != 6 or sm.get("kind") != "completed":
        return False
    probs = sm.get("cost_problems") or []
    return all(("cost" in str(p)) or ("refused" in str(p)) or ("not finite" in str(p)) for p in probs)


def new_rows(out, P, case, T, ag):
    rows = _new0(out, P, case, T, ag)
    for r in rows:
        r["arith_price_failed"] = False
        if r.get("arm") in ("HERM", "HERMES") and r.get("dir") and not r.get("completed"):
            try:
                sm = json.load(open(os.path.join(r["dir"], "summary.json")))
            except (OSError, ValueError):
                continue
            if pricing_only(sm):
                r["completed"] = True
                r["arith_price_failed"] = True
                r["flags"] = ((r.get("flags") or "") + "; in-run arithmetic price refused (rc 6): counted completed, "
                              "V2 cost").strip("; ")
    return rows


WR.new_rows = new_rows

if __name__ == "__main__":
    sys.exit(W5.main())
