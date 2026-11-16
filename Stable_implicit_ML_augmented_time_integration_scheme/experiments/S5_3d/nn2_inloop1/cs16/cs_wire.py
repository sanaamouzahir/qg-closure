"""cs_wire.py -- the conduction-sweep cases wired into the lean-job stack IN MEMORY (no existing file edited):
ljc's registries extended (cs_case.extend), ltj.JOBS['cs'] = the sweep's new cases (new=True: ljc.wire from the setup
records under LTJ_CASE_ROOT, exactly ltj job 1's path for TGC_64), and ltj.wire('cs') called BEFORE g10p.wire, so
g10p's own ltj.wire('2') is a no-op (ltj.STATE['wired']) and every later step (sfc.patch with G10P_SRC_OUT = this
sweep's reference OUT, hfa.wire_scheme, nnj.case_of) sees the sweep case.  Pure python (no jax).
    import cs_wire; cs_wire.wire()                 (LTJ_CASE_ROOT must be set)"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import cs_case as CC  # noqa: E402  (sets the stamped tree first on sys.path, ljc importable)

JOB = "cs"


def job_entry():
    return dict(cases=tuple(CC.CASES), arms=(), new=True, ident={},
                words="conduction-strength sweep (16 Nov): TGV / KH twins at fixed kappa0, HERM vs HERMES")


def wire():
    CC.extend()
    import ltj as L
    L.JOBS[JOB] = job_entry()
    os.environ["LTJ_JOB"] = JOB
    if not L.STATE["wired"]:
        L.wire(JOB)
    elif L.STATE.get("job") != JOB:
        raise SystemExit("cs_wire: ltj already wired for job %r" % L.STATE.get("job"))
    return L


def window_of(label):
    import ljc
    rec = ljc.load_record(os.environ["LTJ_CASE_ROOT"], label)
    if not (rec and rec.get("complete")):
        raise SystemExit("cs_wire: %s has no complete setup record" % label)
    return int(rec["window"]), rec
