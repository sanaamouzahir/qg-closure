"""test_hl_price10i.py -- lane decision 13 pricing (hl_price10i) on REAL sweep runs fetched read-only (HL_SWEEP10_FETCH =
a folder laid out as HL10 with runs10/... (hl_records/hl_rec.json, solves_k.csv, solves_k_check.json, summary.json) and
inputs/cs16/tables/):
  * TGV kappa0 0.2 HERM N 14 (4 unrecorded rejected solves, the diag10 run) and TGV kappa0 0.252 HERMES N 20 (1): the
    record is accepted short by exactly those solves, each inserted as a zero-iteration solve at the end of a rejected
    attempt, the steps sum to the run's per-solve cost, cost_is_lower_bound true, n_unrecorded_rejected_solves = 4 / 1;
  * TGV kappa0 0.2 HERM N 130 (record exact): n_unrecorded 0, cost_is_lower_bound false, the same checks;
  * TGV kappa0 0.2 HERM N 6 (job 29789484's failure: 7 short, 4 of them in the start ramp): 3 run-phase zero-iteration
    solves inserted, the start's 4 recorded as n_unrecorded_start_solves;
  * TGV kappa0 0.317 HERM N 6 and kappa0 0.4 HERM N 8 (job 29790401's failures: raised solves inside REJECTED pieces):
    9 run-phase zero-iteration solves each, matched at the end of rejected attempts or rejected pieces.
    python integrators/tests/test_hl_price10i.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SI)
sys.path.insert(1, os.path.join(SI, "experiments", "S5_3d", "hermlocked"))
import hl_price10i as I  # noqa: E402


def main():
    f = os.environ.get("HL_SWEEP10_FETCH")
    if not f:
        print("SKIP: HL_SWEEP10_FETCH not set")
        return 0
    import hl_driver as D
    ok = True
    for case, arm, N, want in (("TGVk0p2_64", "herm_lock6", 14, 4), ("TGVk0p252_64", "hermes_lock6", 20, 1),
                               ("TGVk0p2_64", "herm_lock6", 130, 0), ("TGVk0p2_64", "herm_lock6", 6, 3),
                               ("TGVk0p317_64", "herm_lock6", 6, 9), ("TGVk0p4_64", "herm_lock6", 8, 9)):
        d = D.run_folder(os.path.join(f, "runs10"), arm, case, N)
        out = os.path.join(f, "test_out", arm, case, "N%04d" % N)
        r = I.one(f, case, arm, N, d, out)
        this = (r["nof_accepted"] and r["n_unrecorded_rejected_solves"] == want and
                r["cost_is_lower_bound"] == (want > 0) and r["solves_attributed"] and r["step_sum_equals_run_C"] and
                r["section10_ok"] and (r["note"] == I.NOTE) == (want > 0))
        print("%s %s %s N %d: record %s, unrecorded %s, lower bound %s, C %.1f (other convention %.1f), steps sum %.1f, "
              "attributed %s, sum check %s" % ("OK  " if this else "FAIL", case, arm, N, r["record"],
                                               r["n_unrecorded_rejected_solves"], r["cost_is_lower_bound"], r["C"],
                                               r["C_other_convention"], r["sum_C_step"], r["solves_attributed"],
                                               r["step_sum_equals_run_C"]))
        ok = ok and this
    rc = I.main(["--hl", f, "--dry"])                         # the DRY machine check over every fetched accepted run
    import json
    m = json.load(open(os.path.join(f, "MATCH_OK.json" if rc == 0 else "MATCH_FAIL.json")))
    this = rc == 0 and m["n_fail"] == 0 and m["n_ok"] == 6 and sum(m["split"].values()) == 6
    print("%s DRY over the fetched accepted runs: %d match, %d fail, split %s" % ("OK  " if this else "FAIL", m["n_ok"],
                                                                                m["n_fail"], m["split"]))
    ok = ok and this
    print("test_hl_price10i: %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
