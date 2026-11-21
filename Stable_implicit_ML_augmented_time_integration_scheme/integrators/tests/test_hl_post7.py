"""test_hl_post7.py -- hl_post7.py (campaign7 / campaign per-step costs + Section 10) on REAL fetched runs, no jax.
HL_POST7_FETCH = a folder laid out as HL (campaign7/<arm>/<case>/N..../<sub>/ with hl_records/hl_rec.json, row.json,
summary.json, solves_k.csv, solves_k_check.json; done/stage7.json; inputs/v2/TGC_64.json; inputs/wp16/tables/), e.g.
4 runs fetched read-only from hermlocked3d/run_1.  Checks: every run passes nof acceptance, Section 10, the
solve-to-step matching and the sum of step costs == the independent per-solve total; TGVL_64: that total == the
headline C exactly; TGC_64: the per-solve total >= the V2 kbar headline (rcs.py: the kbar form is a lower bound).
    python integrators/tests/test_hl_post7.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SI)
sys.path.insert(1, os.path.join(SI, "experiments", "S5_3d", "hermlocked"))
import hl_post7 as P  # noqa: E402


def main():
    f = os.environ.get("HL_POST7_FETCH")
    if not f:
        print("SKIP: HL_POST7_FETCH not set")
        return 0
    os.environ.setdefault("RUN_TREE_COMMIT", "test")
    rc = P.main(["--hl", f])
    rows = list(csv.DictReader(open(os.path.join(f, "post7", "runs_post7.csv"))))
    ok = rc == 0 and bool(rows) and all(
        r["nof_accepted"] == "1" and r["section10_ok"] == "1" and r["solves_attributed"] == "1"
        and r["step_sum_equals_per_solve_total"] == "1" for r in rows)
    for r in rows:
        x, h = float(r["C_per_solve"]), float(r["C_headline"])
        ok = ok and ((x == h) if r["case"] == "TGVL_64" else (x >= h))
        print("%s %s %s N %s: headline %.1f per-solve %.1f sum steps %.1f" % (
            r["campaign"], r["arm"], r["case"], r["N"], h, x, float(r["sum_C_step"])))
    print("test_hl_post7: %s (%d runs)" % ("OK" if ok else "FAILED", len(rows)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
