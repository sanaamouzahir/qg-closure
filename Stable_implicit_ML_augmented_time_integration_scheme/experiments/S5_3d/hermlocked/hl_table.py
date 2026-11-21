"""hl_table.py -- the V2 component price table of the Part I case TGC_64 WITH the net timing (ruling 7, 19 Nov: each case's
own measured net price, timed alone, V2 protocol) = wp16/wp_table.py UNCHANGED, with the case wired first as lean job 1's
new case (ljc setup records under LTJ_CASE_ROOT, ltj job 'hl' = hl_driver.wire_case), exactly as cs16/cs_table.py wires
the sweep cases before calling the same wp_table.main.  g10p.wire's own ltj.wire('2') is then a no-op.
    <jax py> -B hl_table.py table --case TGC_64 --out OUT --work W --dts hermes:57,260,1821 --tag net
Env: as wp_table (G10P_SRC_OUT / G10P_SRC_WORK = the case's reference OUT / WORK, WP_NET_ZM, WP_NET_ZM_SHA256) +
LTJ_CASE_ROOT.  The net price per call = summary.nn.feq_measured + summary.keys[norm[n]].feq + summary.keys[axpy[n]].feq
of THIS table (the WP / cs16 headline rule, wp_report2.py)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
for _d in (os.path.join(S5, "nn2_inloop1", "wp16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    case = argv[argv.index("--case") + 1] if "--case" in argv else None
    if case != "TGC_64":
        print("[hl_table] --case must be TGC_64 (got %r)" % case, flush=True)
        return 2
    import hl_driver as D
    D.wire_case(case)
    import wp_table
    return wp_table.main(argv)


if __name__ == "__main__":
    sys.exit(main())
