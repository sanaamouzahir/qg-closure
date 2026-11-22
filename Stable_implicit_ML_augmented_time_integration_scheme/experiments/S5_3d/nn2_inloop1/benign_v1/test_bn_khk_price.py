"""test_bn_khk_price.py -- laptop test of bn_khk_price on REAL six-KH runs and tables (no jax):
BN_TEST_KHK_RUNS = a folder holding herm_lock6/<case>/N<NNNN>/plain of a few real runs (fetched read only),
BN_TEST_KHK_TABLES = a folder holding <case>__main.json (the job's V2 tables).
Checks: stage (tables copied sha-identical), wiring (only the sample runs planned, HERM arm only), sweep10's DRY matcher
OK on every accepted sample run, hl_price10i + hl_price10kb pricing ok, per-step sums == run cost, cross-checks 1 and 2
exact, a solver-incomplete run recorded (not priced), envelope rows for 4 targets x 2 norms per case.
    python -B test_bn_khk_price.py"""
import csv
import json
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bn_khk_price as KP  # noqa: E402

NFAIL = [0]


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NFAIL[0] += 1


def main():
    runs, tabs = os.environ.get("BN_TEST_KHK_RUNS"), os.environ.get("BN_TEST_KHK_TABLES")
    if not (runs and tabs and os.path.isdir(runs) and os.path.isdir(tabs)):
        print("SKIP: BN_TEST_KHK_RUNS / BN_TEST_KHK_TABLES not set")
        return 0
    d = tempfile.mkdtemp(prefix="khkp_")
    try:
        run = os.path.join(d, "run")
        shutil.copytree(tabs, os.path.join(run, "tables"))
        hl = os.path.join(run, "price_hl")
        shutil.copytree(runs, os.path.join(hl, "runs10"))        # (on ORCD a symlink to RUN/runs; no symlink on Windows)
        os.makedirs(os.path.join(run, "runs"))
        sample = {}
        for c in os.listdir(os.path.join(runs, KP.ARM)):
            sample[c] = sorted(int(n[1:]) for n in os.listdir(os.path.join(runs, KP.ARM, c)))
        cases = sorted(sample)
        check("stage: the sample cases' tables copied, sha-identical", KP.stage(run, hl, cases))
        J8, J10 = KP.wire(cases)
        for c in cases:
            J10.CASES10[c]["rungs"] = tuple(sample[c])
        rows = J10.plan_rows10(os.path.join(hl, "runs10"))
        check("wire: only the sample runs, HERM arm only, sweep10 cases gone",
              len(rows) == sum(len(v) for v in sample.values()) and {r["arm"] for r in rows} == {KP.ARM}
              and not any(r["case"].startswith("TGV") or r["case"] == "KHk0p0336_64" for r in rows))
        check("price8 reads the case's own staged table", J8.inputs_dir(hl, cases[0]).endswith(os.path.join("inputs", "khk6")))
        import hl_price10i as P13
        import hl_price10kb as PKB
        rc = P13.main(["--hl", hl, "--dry"])
        m = json.load(open(os.path.join(hl, "MATCH_OK.json" if rc == 0 else "MATCH_FAIL.json")))
        check("sweep10 DRY matcher OK on every accepted sample run (%s)" % m.get("split"), rc == 0 and m["n_fail"] == 0
              and m["n_ok"] >= 1)
        rc = P13.main(["--hl", hl])
        dn = json.load(open(os.path.join(hl, "price10_ld13", "done.json")))
        check("hl_price10i pricing ok: %s" % {k: dn[k] for k in ("n", "n_accepted", "n_lower_bound", "n_not_completed")},
              rc == 0 and dn["ok"] and dn["n"] == len(rows))
        rc2 = PKB.main(["--hl", hl])
        check("hl_price10kb (mean-count cross-check) ran", os.path.isfile(os.path.join(hl, "price10_fallback_kbar",
                                                                                       "runs10_fallback_kbar.csv")))
        ld = list(csv.DictReader(open(os.path.join(hl, "price10_ld13", "runs10_ld13.csv"))))
        acc = [r for r in ld if r["nof_accepted"] == "1"]
        check("every accepted run: step costs sum to the run cost, solves matched, section 10 ok",
              all(r["step_sum_equals_run_C"] == "1" and r["solves_attributed"] == "1" and r["section10_ok"] == "1"
                  for r in acc))
        check("the solver-incomplete sample run (KH 0.048 N 8) is recorded, not accepted",
              any(r["case"] == "KHk0p048_64" and r["N"] == "8" and r["nof_accepted"] == "0" for r in ld)
              if 8 in sample.get("KHk0p048_64", ()) else True)
        ok, cross = KP.post(hl, cases)
        check("cross-checks 1 + 2 exact (kbar rc %s): %s" % (rc2, {k: v for k, v in cross.items() if k.startswith("n_")}), ok)
        env = list(csv.DictReader(open(os.path.join(hl, "khk_priced", "envelope_targets.csv"))))
        check("envelope: 4 targets x 2 norms per case", len(env) == 8 * len(cases))
        rb = list(csv.DictReader(open(os.path.join(hl, "khk_priced", "runs_by_rung.csv"))))
        check("runs_by_rung: one row per planned rung of each case", len(rb) == len(cases) * len(KP.LADDER))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("== %d failed" % NFAIL[0])
    return 1 if NFAIL[0] else 0


if __name__ == "__main__":
    sys.exit(main())
