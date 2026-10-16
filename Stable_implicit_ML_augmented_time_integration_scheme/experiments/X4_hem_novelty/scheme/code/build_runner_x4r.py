"""Build the VERSIONED runner E31/code/e31_run_x4r.py (+ chain script e31_job_x4r.slurm) from the COMMITTED
e31_run_x4e.py / e31_job_x4e.slurm (git HEAD blobs): the header paragraph, the kind 'RHEM' in parse(), and ONE early
dispatch in run_entry (kind RHEM -> X4_hem_novelty/scheme/code/x4_re31.run_entry, imported only for that kind).  Every
other kind executes the same statements as e31_run_x4e.py.  Own file names: no live chain is touched.
    python -I build_runner_x4r.py      -> prints source commit, sha256 in / out, diff line count
"""
import difflib
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
KIND_OLD = '    assert kind in ("OURS", "TIGHT", "ONE", "SMOKE", "IDCHK", "XDUMP", "XREPLAY"), eid\n'
KIND_NEW = '    assert kind in ("OURS", "TIGHT", "ONE", "SMOKE", "IDCHK", "XDUMP", "XREPLAY", "RHEM"), eid\n'
DISP_OLD = '    kind, case, M, mode = parse(eid)\n    if kind == "TIGHT" or (kind == "SMOKE" and mode.startswith("tight")):\n'
DISP_NEW = ('    kind, case, M, mode = parse(eid)\n'
            '    if kind == "RHEM":                                # X4R rHEM2(E3) W-form: its own prelude + march (x4_re31)\n'
            '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
            '        import x4_re31 as X4R\n'
            '        return X4R.run_entry(sys.modules[__name__], eid)\n'
            '    if kind == "TIGHT" or (kind == "SMOKE" and mode.startswith("tight")):\n')
HEAD0 = '"""VERSIONED COPY e31_run_x4e.py (X4 E-form audit'


def blob(name):
    return subprocess.run(["git", "show", "HEAD:./" + name], cwd=E31C, capture_output=True, check=True).stdout


def main():
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "e31_run_x4e.py"], cwd=E31C, capture_output=True,
                            text=True, check=True).stdout.strip()
    src = blob("e31_run_x4e.py")
    s = src.decode("utf-8")
    for a in (KIND_OLD, DISP_OLD, HEAD0):
        assert "\r" not in s and s.count(a) == 1, ("e31_run_x4e.py layout changed: update the builder", a[:40])
    hdr = ('"""VERSIONED COPY e31_run_x4r.py (X4R rHEM2(E3) W-form, built by X4_hem_novelty/scheme/code/build_runner_x4r.py):\n'
           'e31_run_x4e.py at commit %s (sha256 %s...) + the entry kind RHEM (x4_re31.py, imported only for that kind).\n'
           'Own name and own chain script (e31_job_x4r.slurm).\n\n' % (commit, hashlib.sha256(src).hexdigest()[:8]))
    out = s.replace(KIND_OLD, KIND_NEW).replace(DISP_OLD, DISP_NEW).replace(HEAD0, hdr + HEAD0[3:])
    p = os.path.join(E31C, "e31_run_x4r.py")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    job = blob("e31_job_x4e.slurm").decode("utf-8")
    assert "\r" not in job
    job2 = job.replace("e31_run_x4e.py", "e31_run_x4r.py").replace("e31_job_x4e.slurm", "e31_job_x4r.slurm").replace(
        "# X4E VERSIONED CHAIN (2026-10-15, copy of e31_job_x3.slurm by build_runner_x4e.py):",
        "# X4R VERSIONED CHAIN (2026-10-15, copy of e31_job_x4e.slurm by build_runner_x4r.py):")
    pj = os.path.join(E31C, "e31_job_x4r.slurm")
    with open(pj, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(job2)
    nd = sum(1 for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    print("e31_run_x4e.py@%s %s -> e31_run_x4r.py %s (%d changed lines); e31_job_x4r.slurm %s" % (
        commit, hashlib.sha256(src).hexdigest(), hashlib.sha256(out.encode()).hexdigest(), nd,
        hashlib.sha256(job2.encode()).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
