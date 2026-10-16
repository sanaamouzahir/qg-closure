"""Build the VERSIONED runner E31/code/e31_run_x4e.py (+ its chain script e31_job_x4e.slurm) from the COMMITTED
e31_run_x3.py / e31_job_x3.slurm (git HEAD blobs): the header paragraph, the tokens 'wform' / 'lpred' in the allowed
option set, one early refusal (+lpred without +hpred), ONE install block after install_set (imports X4_hem_novelty/scheme/code/x4s_eform.py only when a token is
present) and ONE additive row key ('x4e').  Nothing else changes, so without a token the runner executes the same
statements as e31_run_x3.py.  Own file names: the live X3 / X4 chains on e31_run_x3.py are never touched.
    python build_runner_x4e.py      -> prints source commit, sha256 in / out, diff line count
"""
import difflib
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
TOK_OLD = '"hpred", "psbdf2", "edeg3", "p9pc", "p9pc20"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts'
TOK_NEW = ('"hpred", "psbdf2", "edeg3", "p9pc", "p9pc20", "wform", "lpred"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts\n'
           '    assert "lpred" not in opts or "hpred" in opts, ("+lpred = L at the Hermite predictor: needs +hpred", opts)')
INS_OLD = '    info = O.install_set(setname)\n'
INS_NEW = INS_OLD + (
    '    x4e_info = None\n'
    '    if "wform" in opts or "lpred" in opts:            # X4 E-form audit switches (x4s_eform.py), OFF by default\n'
    '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
    '        import x4s_eform as X4E\n'
    '        x4e_info = X4E.install(sys.modules[__name__], opts)\n')
ROW_OLD = '    if x3_info is not None:\n        row["x3"] = x3_info\n'
ROW_NEW = ROW_OLD + '    if x4e_info is not None:\n        row["x4e"] = x4e_info\n'
HEAD0 = '"""VERSIONED COPY e31_run_x3.py (X3 lane'


def blob(name):
    return subprocess.run(["git", "show", "HEAD:./" + name], cwd=E31C, capture_output=True, check=True).stdout


def main():
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "e31_run_x3.py"], cwd=E31C, capture_output=True,
                            text=True, check=True).stdout.strip()
    src = blob("e31_run_x3.py")
    s = src.decode("utf-8")
    for a in (TOK_OLD, INS_OLD, ROW_OLD, HEAD0):
        assert "\r" not in s and s.count(a) == 1, ("e31_run_x3.py layout changed: update the builder", a[:40])
    hdr = ('"""VERSIONED COPY e31_run_x4e.py (X4 E-form audit, built by X4_hem_novelty/scheme/code/build_runner_x4e.py):\n'
           'e31_run_x3.py at commit %s (sha256 %s...) + the tokens +wform / +lpred (x4s_eform.py, imported only when\n'
           'present).  Own name and own chain script (e31_job_x4e.slurm): the chains on e31_run_x3.py never see it.\n\n'
           % (commit, hashlib.sha256(src).hexdigest()[:8]))
    out = s.replace(TOK_OLD, TOK_NEW).replace(INS_OLD, INS_NEW).replace(ROW_OLD, ROW_NEW).replace(HEAD0, hdr + HEAD0[3:])
    p = os.path.join(E31C, "e31_run_x4e.py")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    job = blob("e31_job_x3.slurm").decode("utf-8")
    assert "\r" not in job
    job2 = job.replace("e31_run_x3.py", "e31_run_x4e.py").replace("e31_job_x3.slurm", "e31_job_x4e.slurm").replace(
        "# X3 VERSIONED CHAIN (2026-10-15):", "# X4E VERSIONED CHAIN (2026-10-15, copy of e31_job_x3.slurm by build_runner_x4e.py):")
    pj = os.path.join(E31C, "e31_job_x4e.slurm")
    with open(pj, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(job2)
    nd = sum(1 for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    print("e31_run_x3.py@%s %s -> e31_run_x4e.py %s (%d changed lines); e31_job_x4e.slurm %s" % (
        commit, hashlib.sha256(src).hexdigest(), hashlib.sha256(out.encode()).hexdigest(), nd,
        hashlib.sha256(job2.encode()).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
