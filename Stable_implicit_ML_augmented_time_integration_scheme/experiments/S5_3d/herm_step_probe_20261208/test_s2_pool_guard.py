"""test_s2_pool_guard.py -- job 32422639 (9 Dec) STOPped at start-up: S2_CASE_ROOT (an absolute pool path) in the env
tripped trace_pool.  The fix: the job gets only S2_CASE_ROOT_NAME and builds the pool path after the gates.  Checks:
(1) trace_pool --fail still STOPs (exit 1) on an env path into /orcd/pool (a real pool read is still refused);
(2) it passes (exit 0) on the env the job is now given (S2_CASE_ROOT_NAME, scratch RUN, SLURM_EXPORT_ENV of both);
(3) s2_job.slurm: trace_pool and every gate come BEFORE the line that builds the pool path, the guard is lifted only
after it, and no #SBATCH / start-up line names S2_CASE_ROOT.        python -B test_s2_pool_guard.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(os.path.dirname(HERE), "nn2_inloop1", "round2", "trace_pool.py")
SCR = "/orcd/scratch/orcd/010/sanaamz/herm_step_probe/s2_v2_A_3"


def run_tp(extra):
    env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "HOME")}
    env.update(extra)
    return subprocess.call([sys.executable, "-B", TP, "--fail"], env=env, stdout=subprocess.DEVNULL)


def main():
    bad = "/orcd/pool/005/sanaamz/herm_step_probe/s2_v2_A_3"
    on_orcd = os.path.isdir("/orcd/scratch")             # trace_pool resolves by lstat: only meaningful on ORCD
    if on_orcd:                                          # (the job runs this test in its pure unit stage)
        assert run_tp(dict(S2_CASE_ROOT=bad)) == 1, "a pool path in the env must STOP"
        assert run_tp(dict(SLURM_EXPORT_ENV="ALL,RUN=%s,S2_CASE_ROOT=%s" % (SCR, bad))) == 1
        assert run_tp(dict(RUN=SCR, S2_CASE_ROOT_NAME="s2_v2_A_3",
                           SLURM_EXPORT_ENV="ALL,RUN=%s,S2_CASE_ROOT_NAME=s2_v2_A_3" % SCR)) == 0, "the job's env must pass"
    else:
        print("(1)-(2) SKIPPED: not on ORCD (/orcd/scratch absent)")
    L = open(os.path.join(HERE, "s2_job.slurm"), encoding="utf-8").read().splitlines()
    idx = lambda pat: next(i for i, l in enumerate(L) if pat in l and not l.lstrip().startswith("#"))   # noqa: E731
    build = idx("S2_CASE_ROOT=/orcd/pool/")
    lift = idx("export IL_POOL_GUARD=0")
    for pat in ("trace_pool.py --fail", "sp_import_check.py", "s2_job.py identity --run", "s2_job.py identity_v2"):
        assert idx(pat) < build, pat
    assert build < lift < idx("s2_job.py precap_test") < idx("s2_job.py all")
    assert not any("S2_CASE_ROOT" in l for l in L[:build] if not l.lstrip().startswith("#")
                   and "S2_CASE_ROOT_NAME" not in l and 'S2_CASE_ROOT=""' not in l)
    print("test_s2_pool_guard OK: pool env path STOPs; the job's env passes; pool path built after every gate")


if __name__ == "__main__":
    main()
