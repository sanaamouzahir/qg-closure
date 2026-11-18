"""bn_validate17.py -- the §2 classifier against the spec's §17 table, on the cs16 sweep's HERM records.
Reports every mismatch; never adjusts the definitions.
    python -I bn_validate17.py --config bn_config.json --sweep <run_1/solver/HERM> --table fixtures/spec17_table.json
           [--gate-recheck]   also: F steps with a gate-open pass at G3 (config) at the eval rungs (§3 / §15 re-check)
Exit 0 all match, 3 mismatch."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bn_classes as bc  # noqa: E402


def load(sweep, case, n, cc):
    p = os.path.join(sweep, case, "N%04d" % n, "plain", "solves.csv")
    return bc.classify_solves_csv(p, cc) if os.path.isfile(p) else None


def fmt(x):
    return "-" if x is None else "%.2f" % x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--gate-recheck", action="store_true")
    ap.add_argument("--classes", default="classes", help="config block: classes (literal) | classes_alt17")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    cc = cfg[a.classes]
    print("reading: %s (reject_pass_is %s, wild_includes_reject_pass %s)" % (a.classes, cc.get("reject_pass_is"),
                                                                           cc.get("wild_includes_reject_pass")))
    tab = json.load(open(a.table))
    bad = 0
    print("case N | spec F M S L W late | ours F M S L W | late per class (F M S L W) | late(M+S) | ok")
    for case, n, *exp in tab["rows"]:
        st = load(a.sweep, case, n, cc)
        if st is None:
            print(case, n, "MISSING RECORD")
            bad += 1
            continue
        c = bc.census_counts(st)
        ours = [c[k] for k in "FMSLW"]
        ok = ours == exp[:5]
        bad += 0 if ok else 1
        lm = " ".join(fmt(bc.late_median(st, k)) for k in "FMSLW")
        print(case, n, "|", *exp[:5], exp[5], "|", *ours, "|", lm, "|", fmt(bc.late_median(st, "MS")),
              "|", "OK" if ok else "MISMATCH")
    for case, nl in tab.get("L_at_116", {}).items():
        st = load(a.sweep, case, 116, cc)
        got = None if st is None else bc.census_counts(st)["L"]
        ok = got == nl
        bad += 0 if ok else 1
        print(case, 116, "L spec", nl, "ours", got, "OK" if ok else "MISMATCH")
    if a.gate_recheck:
        gate_recheck(a.sweep, cfg)
    print("MISMATCHES", bad)
    return 0 if bad == 0 else 3


def gate_recheck(sweep, cfg):
    """§3 / §15 re-check at the config's G3: F steps (and all steps) with any pass k >= G1 whose plain rate lies in
    (G3, G4]; plain HERM, so q_Phi = plain rate. G2 (plain pre-test) is applied: a pass that stops on the floor or the
    theta test is not gate-open (it is the last pass of an accepted step when the stop reason is floor/theta)."""
    g = cfg["gate"]
    lo, hi, k1 = float(g["G3_q_lower"]), float(g["G4_q_upper"]), int(g["G1_k_min"])
    cc = cfg["classes"]
    print("\nGATE RECHECK G3 > %g, G4 <= %g, k >= %d (plain HERM: q_Phi = plain rate; G2 excludes the stopping pass)"
          % (lo, hi, k1))
    tot = {}
    for case in sorted(os.listdir(sweep)):
        for flow, n in (("TGV", 260), ("KH", 320)):
            if not case.startswith(flow):
                continue
            st = load(sweep, case, n, cc)
            if st is None:
                continue
            nF = nFo = nPo = 0
            for s in st:
                last = len(s["rates"]) - 1
                stop_last = s["reason"] in bc.ACCEPT_REASONS
                opens = [k for k, r in enumerate(s["rates"]) if k >= k1 and r is not None and lo < r <= hi
                         and not (stop_last and k == last)]
                if s["cls"] == "F":
                    nF += 1
                    nFo += 1 if opens else 0
                    nPo += len(opens)
            print("  %s N%d: F steps %d, F steps with >=1 gate-open pass %d, gate-open F passes %d"
                  % (case, n, nF, nFo, nPo))
            t = tot.setdefault(flow, [0, 0, 0])
            t[0] += nF
            t[1] += nFo
            t[2] += nPo
    for f, t in tot.items():
        print("  TOTAL %s: F steps %d, with gate-open pass %d, gate-open passes %d" % (f, *t))


if __name__ == "__main__":
    sys.exit(main())
