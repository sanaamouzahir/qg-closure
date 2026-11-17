"""cs_ltj.py -- ltj.py's commands on the conduction-sweep cases (job 'cs', wired by cs_wire): the reference stage as ltj
job 1 ran it for TGC_64 (sfc ref: 48 h_RK3 warm-up, RK3 at h_RK3/4 over the window, checkpoints, per-step monitor +
finiteness guard), with ONE change (Sanaa 16 Nov, cost cut (c), a deviation): the h/8 and h/2 self-convergence legs run
over a sub-window only (cs_ref.py, installed as ltj.build_reference_ckpt in this process).  ltj.py / sfc.py unchanged.
    <jax py> -B cs_ltj.py ref    --out OUT --work W --case C --stock-work W
    <jax py> -B cs_ltj.py prices --case C --price-root P        (cs_prices.py adds the feature-build key)
Env: LTJ_CASE_ROOT (the setup records), LTJ_MON / LTJ_DUMP optional (ltj's)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import cs_wire  # noqa: E402
import cs_case  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    L = cs_wire.wire()
    if argv and argv[0] == "ref":
        import cs_ref
        cs_ref.install(L)
    cs_case._peak_at_exit("%s:%s" % (argv[0] if argv else "?", cs_wire_case(argv)))
    return L.main(argv)


def cs_wire_case(argv):
    for i, x in enumerate(argv):
        if x == "--case" and i + 1 < len(argv):
            return argv[i + 1]
    return "?"


if __name__ == "__main__":
    sys.exit(main())
