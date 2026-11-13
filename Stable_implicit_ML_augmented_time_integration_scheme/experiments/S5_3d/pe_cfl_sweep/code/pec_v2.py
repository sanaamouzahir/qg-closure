"""pec_v2.py -- ADDITIVE config of the sweep's later jobs (13 Nov, Sanaa: KH with dense packing).  pec.py is not edited.

Admission memory from MEASURED peaks: the TGV job 28922344 measured setup 2176, reference 4300, plain arms 4258 MiB
(nvidia-smi per process).  Declared (first-wave admission, before this job measures its own) = measured x 1.25,
rounded up: setup 2720, ref 5376, arms_plain 5323 MiB; after the first task of a type finishes, ltj_sched uses the
largest peak measured IN THIS JOB (the in-job probe), so a heavier KH peak is picked up at once.  The per-process OOM
cap (pec_shim's MEM_FRACTION) is decoupled from admission: max(1.25 x declared, PEC_CAP_MIN_MIB = 11264), so a KH
process that needs more than TGV did is not killed by the cap.  Budget default 0.85 (card), max_procs 16.  Every other
rule is pec.py's (task order, watchdog, guards).  Override: PEC_DECLARED_JSON='{"arms_plain": 6000, ...}'.
    python -B pec_v2.py config ...   (same arguments as pec.py config)"""
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import pec as P  # noqa: E402

MEASURED_TGV = {"setup": 2176, "ref": 4300, "arms_plain": 4258}       # job 28922344, state/sched.json measured_mib
FACTOR = 1.25
CAP_MIN_MIB = int(os.environ.get("PEC_CAP_MIN_MIB", "11264"))


def declared():
    d = dict(P.DECLARED_MIB)
    for k, v in MEASURED_TGV.items():
        d[k] = int(-(-v * FACTOR // 1))
    d.update({k: int(v) for k, v in json.loads(os.environ.get("PEC_DECLARED_JSON") or "{}").items()})
    return d


def shim_cmd_v2(py, typ, *args):
    cap = max(int(round(P.CAP_FACTOR * P.DECLARED_MIB[typ])), CAP_MIN_MIB)
    return [py, "-B", os.path.join(P.CODE, "pec_shim.py"), "--cap-mib", str(cap), "--",
            os.path.join(P.CODE, "pec.py")] + [str(x) for x in args]


def install():
    P.DECLARED_MIB.clear()
    P.DECLARED_MIB.update(declared())
    P.shim_cmd = shim_cmd_v2
    return dict(P.DECLARED_MIB)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "config":
        print("pec_v2: only 'config' (every task command still runs pec.py)", file=sys.stderr)
        return 2
    d = install()
    if "--budget" not in argv:
        argv += ["--budget", "0.85"]
    if "--max-procs" not in argv:
        argv += ["--max-procs", "16"]
    P.say("pec_v2: declared (admission) %s; per-process cap max(1.25 x declared, %d) MiB" % (
        {k: d[k] for k in MEASURED_TGV}, CAP_MIN_MIB))
    return P.main(argv)


if __name__ == "__main__":
    sys.exit(main())
