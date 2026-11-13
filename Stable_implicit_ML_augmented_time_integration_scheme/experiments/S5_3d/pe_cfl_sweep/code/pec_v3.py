"""pec_v3.py -- ADDITIVE config for the KH relax-start job (13 Nov): = pec_v2 (admission from measured peaks, decoupled
OOM cap, budget 0.85, 16 processes) with every task command entering through pec_relax.py (the relax start of
PEC_RELAX_LABELS; every other label runs pec's own setup, unchanged).  Nothing edited.
    python -B pec_v3.py config ...   (as pec.py config)"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import pec as P  # noqa: E402
import pec_v2 as V2  # noqa: E402


def shim_cmd_v3(py, typ, *args):
    cap = max(int(round(P.CAP_FACTOR * P.DECLARED_MIB[typ])), V2.CAP_MIN_MIB)
    return [py, "-B", os.path.join(P.CODE, "pec_shim.py"), "--cap-mib", str(cap), "--",
            os.path.join(P.CODE, "pec_relax.py")] + [str(x) for x in args]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "config":
        print("pec_v3: only 'config'", file=sys.stderr)
        return 2
    V2.install()
    P.shim_cmd = shim_cmd_v3
    if "--budget" not in argv:
        argv += ["--budget", "0.85"]
    if "--max-procs" not in argv:
        argv += ["--max-procs", "16"]
    P.say("pec_v3: tasks enter through pec_relax.py (relax labels %s)" % os.environ.get("PEC_RELAX_LABELS",
                                                                                        "PK4_64,PK5_64"))
    return P.main(argv)


if __name__ == "__main__":
    sys.exit(main())
