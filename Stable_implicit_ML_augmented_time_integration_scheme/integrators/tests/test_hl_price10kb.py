"""test_hl_price10kb.py -- the ruling-11a fallback pricing of the sweep (hl_price10kb.step_costs_kbar) on the REAL dry8
records (fixtures dry8_29721644_TGVk0p1_64_<arm>_hl_rec.json): with NO solve record bound, the pricer gives the
mean-count run cost (wp C_v2_kbar); every step is priced from its own ledger at its own mean count; parts + remainder
== C_step; the step sum differs from the run's mean-count cost only through the quadratic term (recorded, not forced).
Needs HL_ITEM7_FETCH (the fetched cs16 tables); else skipped.
    python integrators/tests/test_hl_price10kb.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SI)
sys.path.insert(1, os.path.join(SI, "experiments", "S5_3d", "hermlocked"))
import hl_price10kb as K  # noqa: E402
import hl_job8 as J8  # noqa: E402


def main():
    f = os.environ.get("HL_ITEM7_FETCH")
    if not f:
        print("SKIP: HL_ITEM7_FETCH not set")
        return 0
    import hl_tables as T
    cs = os.path.join(f, "orcd", "scratch", "orcd", "010", "sanaamz", "inloop1", "cs16", "run_1")
    ok = True
    for arm in ("herm_lock6", "hermes_lock6"):
        d = json.load(open(os.path.join(HERE, "fixtures", "dry8_29721644_TGVk0p1_64_%s_hl_rec.json" % arm)))
        rd = T.RecData(d["rec"])
        P = J8.price8(None, "TGVk0p1_64", 130, None, wp_out=cs)          # no run folder: no solve record -> kbar
        tabs = T.build(rd, dict(d["meta"], counted_steps=len(rd.steps)), P)
        C = tabs["runs"][0]["C"]
        sc = K.step_costs_kbar(rd, P, d["meta"]["run"])
        ssum = sum(r["C_step"] for r in sc)
        parts = all(abs(r["C_step"] - r["C_accepted_attempt"] - r["C_rejected_attempts"] - r["C_fallback_pieces"] -
                        r["C_other"]) <= 1e-9 * r["C_step"] for r in sc)
        this = P.solves is None and len(sc) == 3 and all(r["C_step"] > 0 for r in sc) and parts and C > 0 and \
            abs(ssum / C - 1.0) < 0.2
        print("%s %s: no record -> kbar; C %.3f, sum of steps %.3f (ratio %.4f), parts == C_step %s" % (
            "OK  " if this else "FAIL", arm, C, ssum, ssum / C, parts))
        ok = ok and this
    print("test_hl_price10kb: %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
