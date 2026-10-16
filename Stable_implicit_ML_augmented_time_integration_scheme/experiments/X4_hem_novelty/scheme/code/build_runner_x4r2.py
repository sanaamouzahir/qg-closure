"""Build the VERSIONED runner E31/code/e31_run_x4r2.py (production-form rHEM2, E31 ruling 35) from the COMMITTED and
DEPLOYED e31_run_x4r.py (git HEAD blob, sha256 21f0cf68...; imported by the running round-1 job 26018473, so it is
never edited): the header paragraph, the kind 'RHEMP' in parse(), and ONE early dispatch in run_entry (kind RHEMP ->
X4_hem_novelty/scheme/code/x4_re31_v2.run_entry, imported only for that kind).  Every other kind, RHEM included,
executes the same statements as e31_run_x4r.py.  The chain script e31_job_x4r2.slurm is written by hand (gated, one
job, no successor) and is not produced here.
    python -I build_runner_x4r2.py      -> prints source sha256, output sha256, changed-line count
"""
import difflib
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
SRC_SHA = "21f0cf6899ee4c30f9970e1bfabab4a6297069a0dce1e023087c6411038ebcc2"
KIND_OLD = '    assert kind in ("OURS", "TIGHT", "ONE", "SMOKE", "IDCHK", "XDUMP", "XREPLAY", "RHEM"), eid\n'
KIND_NEW = '    assert kind in ("OURS", "TIGHT", "ONE", "SMOKE", "IDCHK", "XDUMP", "XREPLAY", "RHEM", "RHEMP"), eid\n'
DISP_OLD = ('    if kind == "RHEM":                                # X4R rHEM2(E3) W-form: its own prelude + march (x4_re31)\n'
            '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
            '        import x4_re31 as X4R\n'
            '        return X4R.run_entry(sys.modules[__name__], eid)\n')
DISP_NEW = DISP_OLD + (
    '    if kind == "RHEMP":                               # X4R2 rHEM2(E3) W-form, PRODUCTION FORM (ruling 35; x4_re31_v2)\n'
    '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
    '        import x4_re31_v2 as X4R2\n'
    '        return X4R2.run_entry(sys.modules[__name__], eid)\n')
HEAD0 = '"""VERSIONED COPY e31_run_x4r.py (X4R rHEM2(E3) W-form'


def main():
    src = subprocess.run(["git", "show", "HEAD:./e31_run_x4r.py"], cwd=E31C, capture_output=True, check=True).stdout
    assert hashlib.sha256(src).hexdigest() == SRC_SHA, ("committed e31_run_x4r.py is not the deployed 21f0cf68",
                                                        hashlib.sha256(src).hexdigest())
    s = src.decode("utf-8")
    for a in (KIND_OLD, DISP_OLD, HEAD0):
        assert "\r" not in s and s.count(a) == 1, ("e31_run_x4r.py layout changed: update the builder", a[:50])
    hdr = ('"""VERSIONED COPY e31_run_x4r2.py (X4R2 rHEM2(E3) W-form PRODUCTION FORM, E31 ruling 35; built by\n'
           'X4_hem_novelty/scheme/code/build_runner_x4r2.py): e31_run_x4r.py (sha256 %s...) + the entry kind RHEMP\n'
           '(x4_re31_v2.py -> x4_rhem2_v2.py, imported only for that kind).  Own name and own chain script\n'
           '(e31_job_x4r2.slurm); every other kind, RHEM included, runs the e31_run_x4r.py statements unchanged.\n\n'
           % SRC_SHA[:8])
    out = s.replace(KIND_OLD, KIND_NEW).replace(DISP_OLD, DISP_NEW).replace(HEAD0, hdr + HEAD0[3:])
    p = os.path.join(E31C, "e31_run_x4r2.py")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    nd = sum(1 for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    print("e31_run_x4r.py %s -> e31_run_x4r2.py %s (%d changed lines)" % (
        SRC_SHA, hashlib.sha256(out.encode()).hexdigest(), nd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
