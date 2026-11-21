"""cs_report5d.py -- cs_report5c.py (unchanged: wp_report5b + rc 6 pricing-only = completed, flag arith_price_failed) with
wp_report5's pricing-effect table made None-SAFE (coordinator 18 Nov; job 29480557's Eref report crashed on a missing
arithmetic net price: TypeError None / int in wp_report5.effect, so equal_error_v5 / the envelope / the per-run tables were
never written).  A HERMES row whose measured or arithmetic net cost is missing is NOT priced with an invented number: it
is skipped in hermes_pricing_effect.csv and listed in report/hermes_pricing_effect_skipped.csv ('arith price missing' /
'measured price missing').  The headline cost is unchanged: the per-case V2 tables with the measured net price.
Also writes report/runs_not_completed.csv: every HERM / HERMES row of runs_all.csv that is not completed (broken runs,
no error at T; runs never run) -- reported as failures, never dropped.
    python -B cs_report5d.py report --plan P --out TREE --census C"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cs_report5c  # noqa: E402,F401  (wp_report5b chain + the rc 6 rule installed on wp_report)
import wp_report as WR  # noqa: E402
import wp_report5 as W5  # noqa: E402

SKIPPED = []
_effect0 = W5.effect


def effect():
    keep = []
    for r in W5.ROWS:
        if r.get("arm") != "HERMES" or not int(r.get("nn_calls") or 0):
            keep.append(r)
            continue
        miss = [lab for k, lab in (("C_nn_arith", "arith price missing"), ("C_nn_measured", "measured price missing"))
                if not WR.fin(WR.fnum(r.get(k)))]
        if miss:
            SKIPPED.append(dict(case=r.get("case"), N=r.get("N"), arm=r.get("arm"), net_calls=r.get("nn_calls"),
                                completed=r.get("completed"), status=r.get("status"), reason="; ".join(miss),
                                dir=r.get("dir")))
            continue
        keep.append(r)
    rows0 = list(W5.ROWS)
    W5.ROWS[:] = keep
    try:
        return _effect0()
    finally:
        W5.ROWS[:] = rows0


W5.effect = effect


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rc = W5.main(argv)
    out = argv[argv.index("--out") + 1]
    R = os.path.join(out, "report")
    os.makedirs(R, exist_ok=True)
    WR.wcsv(os.path.join(R, "hermes_pricing_effect_skipped.csv"), SKIPPED or [dict(case="", N="", reason="none skipped")])
    bad = []
    try:
        for r in csv.DictReader(open(os.path.join(R, "runs_all.csv"), newline="")):
            if r.get("arm") in ("HERM", "HERMES") and str(r.get("completed")) != "True":
                bad.append(dict(case=r.get("case"), arm=r.get("arm"), N=r.get("N"), status=r.get("status"),
                                rc=r.get("rc"), eps_scheme=r.get("eps_scheme"), eps_rel_l2=r.get("eps_rel_l2"),
                                note=r.get("note") or "", dir=r.get("dir")))
    except OSError:
        pass
    WR.wcsv(os.path.join(R, "runs_not_completed.csv"), bad or [dict(case="", note="all completed")])
    print("[cs_report5d] pricing-effect rows skipped (price missing): %d; runs not completed: %d" % (len(SKIPPED),
                                                                                                   len(bad)), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
