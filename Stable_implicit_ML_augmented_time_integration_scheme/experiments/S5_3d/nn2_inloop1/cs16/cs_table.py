"""cs_table.py -- the V2 component price table of one conduction-sweep case = wp16's wp_table.py UNCHANGED (rcs.py
1b542438 V2 protocol: sample states, every component key, the shifted-solve families of HERMES at 3 dts, the net forward
measured inside the installed nzm projection AND arithmetic), with the case wired by cs_wire (ltj job 'cs') first.
    <jax py> -B cs_table.py table --case C --out OUT --work W --dts hermes:N1,N2,N3 [--tag T]
    <jax py> -B cs_table.py dry   --case C --out OUT --work W --dts hermes:N
Env: as wp_table (G10P_SRC_OUT / G10P_SRC_WORK = this sweep's reference OUT / WORK, WP_NET_ZM, WP_NET_ZM_SHA256) +
LTJ_CASE_ROOT."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
for _d in (os.path.join(INL, "wp16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import cs_wire  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cs_wire.wire()
    import wp_table
    return wp_table.main(argv)


if __name__ == "__main__":
    sys.exit(main())
