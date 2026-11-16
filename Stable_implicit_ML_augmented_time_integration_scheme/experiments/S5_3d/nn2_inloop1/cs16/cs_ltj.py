"""cs_ltj.py -- ltj.py's commands on the conduction-sweep cases (job 'cs', wired by cs_wire): the reference stage and
the locked-price table exactly as ltj job 1 ran them for TGC_64 (sfc ref: 48 h_RK3 warm-up, RK3 at h_RK3/4 over the
window + its h/8, h/2 self-convergence legs, checkpoints, per-step monitor + finiteness guard; ljc.prices: the L40S unit
price table at the start state, production f).  ltj.py unchanged.
    <jax py> -B cs_ltj.py ref    --out OUT --work W --case C --stock-work W
    <jax py> -B cs_ltj.py prices --case C --price-root P
Env: LTJ_CASE_ROOT (the setup records), LTJ_MON / LTJ_DUMP optional (ltj's)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import cs_wire  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    L = cs_wire.wire()
    return L.main(argv)


if __name__ == "__main__":
    sys.exit(main())
