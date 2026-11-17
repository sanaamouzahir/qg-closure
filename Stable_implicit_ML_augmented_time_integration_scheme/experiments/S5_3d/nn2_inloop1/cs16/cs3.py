"""cs3.py -- cs.py (unchanged) with the case-build task routed through cs_spinguard.py (the 17 Nov resume-point override
+ the high-k growth guard on every KH spin-up).  Every other task, phase and rule is cs.py's.
    python -B cs3.py build|runs|tables|dry --out RUN [--cases ...]"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402

_bt0 = cs.build_tasks


def build_tasks(out, cases, qsteps, *a, **k):
    T = _bt0(out, cases, qsteps, *a, **k)
    for t in T:
        if t.id.startswith("setup:"):
            t.cmd = [x if not x.endswith("cs_case.py") else os.path.join(CODE, "cs_spinguard.py") for x in t.cmd]
    return T


cs.build_tasks = build_tasks

if __name__ == "__main__":
    sys.exit(cs.main())
