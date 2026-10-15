"""Build the VERSIONED runner E31/code/e31_run_x4g.py (+ its chain script e31_job_x4g.slurm) from the COMMITTED
e31_run_x3.py / e31_job_x3.slurm (git HEAD blobs): the header paragraph, the tokens 'admguard' / 'posdamp' in the
allowed option set, TWO install blocks right after the +hpred install (each imports its module, x4s_admguard.py /
x4s_posdamp.py, only when its token is present; the guard must be the outermost guess-producing wrapper, and the posdamp
start recorder sits outside it) and two additive row keys ('x4g', 'x4pd').  Nothing else changes,
so without the token the runner executes the same statements as e31_run_x3.py (plus 'admg_info = None' / 'pd_info = None').  Own file
names: the live X3 / X4 chains on e31_run_x3.py (job 26002023 among them) are never touched.
    python build_runner_x4g.py      -> prints source commit, sha256 in / out, changed-line count
"""
import difflib
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
TOK_OLD = '"hpred", "psbdf2", "edeg3", "p9pc", "p9pc20"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts'
TOK_NEW = '"hpred", "psbdf2", "edeg3", "p9pc", "p9pc20", "admguard", "posdamp"} | set(SLOPE_ARMS) | set(FWR_ARMS), opts'
INS_OLD = '        HPRED["info"] = HEMS["mod"].install_hpred(sys.modules[__name__])\n'
INS_NEW = INS_OLD + (
    '    admg_info = None\n'
    '    if "admguard" in opts:                            # X4 +admguard: guess admissibility guard (x4s_admguard.py), OFF\n'
    '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
    '        import x4s_admguard as X4G                   # by default; outermost predictor wrapper (after +hpred)\n'
    '        admg_info = X4G.install(sys.modules[__name__])\n'
    '    pd_info = None\n'
    '    if "posdamp" in opts:                             # X4 +posdamp: positivity-damped Newton update (x4s_posdamp.py),\n'
    '        sys.path.append(os.path.join(HERE, "..", "..", "X4_hem_novelty", "scheme", "code"))\n'
    '        import x4s_posdamp as X4PD                   # OFF by default; after +admguard (u^0 = the final guess)\n'
    '        pd_info = X4PD.install(sys.modules[__name__])\n')
ROW_OLD = '    if x3_info is not None:\n        row["x3"] = x3_info\n'
ROW_NEW = ROW_OLD + ('    if admg_info is not None:\n        row["x4g"] = X4G.summary(admg_info)\n'
                     '    if pd_info is not None:\n        row["x4pd"] = X4PD.summary(pd_info)\n')
HEAD0 = '"""VERSIONED COPY e31_run_x3.py (X3 lane'


def blob(name):
    return subprocess.run(["git", "show", "HEAD:./" + name], cwd=E31C, capture_output=True, check=True).stdout


def build():
    commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "e31_run_x3.py"], cwd=E31C, capture_output=True,
                            text=True, check=True).stdout.strip()
    src = blob("e31_run_x3.py")
    s = src.decode("utf-8")
    for a in (TOK_OLD, INS_OLD, ROW_OLD, HEAD0):
        assert "\r" not in s and s.count(a) == 1, ("e31_run_x3.py layout changed: update the builder", a[:40])
    hdr = ('"""VERSIONED COPY e31_run_x4g.py (X4 guess guard + positivity damping, built by X4_hem_novelty/scheme/code/build_runner_x4g.py):\n'
           'e31_run_x3.py at commit %s (sha256 %s...) + the tokens +admguard / +posdamp (x4s_admguard.py /\n'
           'x4s_posdamp.py, imported only when present).  Own name and own chain script (e31_job_x4g.slurm): the chains on e31_run_x3.py never see it.\n\n'
           % (commit, hashlib.sha256(src).hexdigest()[:8]))
    out = s.replace(TOK_OLD, TOK_NEW).replace(INS_OLD, INS_NEW).replace(ROW_OLD, ROW_NEW).replace(HEAD0, hdr + HEAD0[3:])
    job = blob("e31_job_x3.slurm").decode("utf-8")
    assert "\r" not in job and "# X3 VERSIONED CHAIN (2026-10-15):" in job
    job2 = job.replace("e31_run_x3.py", "e31_run_x4g.py").replace("e31_job_x3.slurm", "e31_job_x4g.slurm").replace(
        "# X3 VERSIONED CHAIN (2026-10-15):",
        "# X4G VERSIONED CHAIN (2026-10-15, copy of e31_job_x3.slurm by build_runner_x4g.py):")
    return commit, src, s, out, job2


def main():
    commit, src, s, out, job2 = build()
    p = os.path.join(E31C, "e31_run_x4g.py")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    pj = os.path.join(E31C, "e31_job_x4g.slurm")
    with open(pj, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(job2)
    nd = sum(1 for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
             if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    print("e31_run_x3.py@%s %s -> e31_run_x4g.py %s (%d changed lines); e31_job_x4g.slurm %s" % (
        commit, hashlib.sha256(src).hexdigest(), hashlib.sha256(out.encode()).hexdigest(), nd,
        hashlib.sha256(job2.encode()).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
