"""test_eq_job_smoke.py -- eq_job.smoke_errT_absent on the identity record of job 30106806 (copied verbatim from its
done/smoke_eq.json): ok becomes True only because err_T_* are absent in BOTH rows; any other difference still fails.
    python -B test_eq_job_smoke.py"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eq_job as E  # noqa: E402

REC = {"err_T_rel_l2": {"identical": False}, "err_T_scheme_norm": {"identical": False}, "errors": {"identical": True},
       "ledger": {"identical": True}, "ledger_by_comp": {"identical": True}, "ok": False,
       "passes.csv": {"identical": True, "rows": 16, "rows_ref": 16}, "pieces.csv": {"identical": True, "rows": 0,
                                                                                     "rows_ref": 0},
       "steps.csv": {"identical": True, "rows": 3, "rows_ref": 3}}
NF = [0]


def check(n, c):
    print("%s %s" % ("PASS" if c else "FAIL", n))
    NF[0] += 0 if c else 1


def main():
    check("30106806 record: ok once err_T is absent in both", E.smoke_errT_absent(REC, {}, {})["ok"])
    check("err_T present in one row: still not identical",
          not E.smoke_errT_absent(REC, {"err_T_rel_l2": 1e-9}, {})["ok"])
    bad = dict(REC, ledger={"identical": False})
    check("a ledger difference still fails", not E.smoke_errT_absent(bad, {}, {})["ok"])
    print("test_eq_job_smoke: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
