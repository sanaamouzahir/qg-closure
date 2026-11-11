"""hq_score_task.py -- task (a) of the combined NN2 diagnostic job (spec combined_job/SPEC.txt): the reusable scorer.
Scores the out-of-loop net on ANY trainer-layout records folder (run_reduced, or task (b)'s low-q folder) in the solver's
own norm and the q-free norm.  Stages (each resumable; each a separate process because the net code and the scheme
come from two deployed trees, and nnj.case_of allows ONE case per process):
  1 scan    hq_scan.py scan (trainer tree): per-record diagnostics through the trainer's reader / filter / weight /
            x_of / predictor / to_qfree; includes max|d_k|_f (sd_*), rates from the step's DONE.json pass log
  2 pred    hq_scan.py pred (trainer tree): the net's q-free output p per record (.npy)
  3 scheme  hq_scheme.py --case C (data tree, one process per case): the g10p scheme built as the generator builds it,
            its sch.p.norm / sch.p.dot (the norm the stop rule reads) on e1 = t max|d|, c = p max|d|, d_k; asserts the
            production weights equal the least-squares weights (rc 3 otherwise)
  4 tables  hq_taskA.py: damping baseline (beta_f on TRAIN), best per-field rescale (alpha_f on TRAIN, scheme norm),
            objective-mismatch shares, per case x split x rung x kind x q band and x pass, solve-bootstrap 90 % CIs
  5 check   every per-record scheme quantity finite and one row per record; else rc 4
Usage (one process; it starts the stage processes itself):
  python hq_score_task.py --root <trainer_root> --steps <steps dir> --out <out dir> [--fits F] [--stages scan,pred,scheme,tables,check]
Environment: TRAINER_TREE (deployed e1823c11 tree), DATA_TREE (deployed de0630ca tree), HQ_CODE (this folder), PY (venv
python), MAIN (the main checkout on ORCD, for the generator environment), MODEL (net dir), LSQ (lsq_weights.json),
NSHARD (default 8).  Writes <out>/COMMIT.txt (sha256 of every code file) and <out>/rc_<stage>.txt."""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys

STAGES = ("scan", "pred", "scheme", "tables", "check")
TRAINER_FILES = ("DEPLOY_COMMIT.txt", "experiments/S5_3d/nn2_retrain_v2/code/n2v2_train.py",
                 "experiments/S5_3d/nn2_retrain_v2/code/n2v2_data.py", "experiments/S5_3d/nn2_retrain_v2/code/n2v2_names.py",
                 "ml3d/g7/features.py", "ml3d/g7/models.py")
DATA_FILES = ("DEPLOY_COMMIT.txt", "integrators/rhs/jaxfluids_heat.py", "integrators/scheme/rhem3.py",
              "experiments/S5_3d/g10p_test/code/g10p.py", "experiments/S5_3d/nn12_job/code/nnj.py",
              "experiments/S5_3d/nn2_data_v3/code/n2d3_names.py")
CASES = ("KHr_64", "TGVL_64")


def sh(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def trainer_env():
    e = dict(os.environ)
    e.update(S5_CODE_ROOT=os.environ["TRAINER_TREE"], N2V2_PRESET="g10p", XLA_PYTHON_CLIENT_PREALLOCATE="false",
             XLA_PYTHON_CLIENT_MEM_FRACTION=os.environ.get("HQ_MEM_FRACTION", "0.05"), OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return e


def data_env():
    """the generator's environment (n2d3_body.sh of the data tree)"""
    m, t = os.environ["MAIN"], os.environ["DATA_TREE"]
    e = dict(os.environ)
    e.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    e.update(S5_CODE_ROOT=t, XLA_PYTHON_CLIENT_PREALLOCATE="false", S5_EXPERIMENTS=m + "/experiments",
             INTEGRATORS_EXPERIMENTS=m + "/experiments", HFA_MAIN_ROOT=m, HFA_MAIN_EXPERIMENTS=m + "/experiments",
             HFA_MAINCHAIN=t + "/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256",
             HFA_MAINALL=t + "/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256", S5_SOLVE_TOL="1e-12",
             S5_PIECE_FLOOR="1e-9", S5_ENFORCE_ACFL="0", C3D_ARK3_RULED="1", LTJ_JOB="2",
             G10P_SRC_OUT=m + "/experiments/S5_3d/lean_two_jobs/run_ltj2",
             G10P_SRC_WORK="/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2")
    return e


def stage_rc(rcs):
    """review B1: ANY non-zero return code fails the stage, including a negative one (a process killed by a signal:
    -9 OOM kill, -15 scancel); max() over the raw codes would hide those.  0 iff every code is 0, else max |rc| (>= 1)"""
    rcs = [int(r) for r in rcs]
    return 0 if all(r == 0 for r in rcs) else max(1, max(abs(r) for r in rcs))


def run(cmds, env, cwd, logs, popen=subprocess.Popen):
    ps = [popen(c, env=env, cwd=cwd, stdout=open(l, "a"), stderr=subprocess.STDOUT) for c, l in zip(cmds, logs)]
    rcs = [p.wait() for p in ps]
    for c, l, r in zip(cmds, logs, rcs):
        if r != 0:
            print("[hq_score] process FAILED rc %d (%s): %s" % (r, l, " ".join(str(x) for x in c[1:4])), flush=True)
    return stage_rc(rcs)


def check(out):
    """rc 0 iff (review B1) the scan has exactly the reader's population (n_expected.json, written by hq_scan count:
    n2v2_data.iter_records over the same root / splits, smoke limit applied per shard), no duplicate path, one finite
    scheme row per scan row, no scan errors, production |d_k| = scalar nd to 1e-6, and (review m1) the tables'
    production-dot vs moment-path check within 1e-6"""
    import glob
    scan = list(csv.DictReader(open(os.path.join(out, "per_record.csv"))))
    pe = os.path.join(out, "n_expected.json")
    ne = json.load(open(pe)) if os.path.exists(pe) else {}
    n_exp = ne.get("n_expected")
    n_use_exp = ne.get("n_usable_fd") if not ne.get("limit") else None      # full runs: the usable count must match too
    n_use = sum(1 for r in scan if str(r.get("usable_fd")) == "1")
    tc = os.path.join(out, "tables", "taskA_checks.json")
    tchk = json.load(open(tc)) if os.path.exists(tc) else None
    sch = [r for p in sorted(glob.glob(os.path.join(out, "scheme_norm_per_record_*.csv"))) for r in csv.DictReader(open(p))]
    bad = []
    keys = ["n_e1", "n_r", "n_c", "n_d", "chk_nd"] + ["sq_%s_%s" % (a, f) for a in ("e1", "r", "c")
                                                       for f in ("rho", "mx", "my", "mz", "E")]
    for r in sch:
        for k in keys:
            try:
                v = float(r[k])
            except (TypeError, ValueError, KeyError):
                v = float("nan")
            if not math.isfinite(v):
                bad.append((r.get("path"), k))
    errs = [r for r in scan if r.get("error") not in (None, "", "not recorded")]
    nd_bad = [r["path"] for r in sch if abs(float(r["chk_nd"]) - 1.0) > 1e-6]
    paths = [r.get("path") for r in scan]
    res = dict(n_expected=n_exp, n_usable_expected=n_use_exp, n_scan_usable=n_use, n_scan=len(scan), n_scan_unique=len(set(paths)), n_scheme=len(sch), n_nonfinite=len(bad),
               first_nonfinite=bad[:5], n_scan_errors=len(errs), n_nd_mismatch=len(nd_bad), tables_checks=tchk,
               rule="n_scan = n_expected (reader population); production |d_k| in the scheme norm = scalar nd to 1e-6; "
                    "production dot = moment path to 1e-6")
    ok = (n_exp is not None and len(scan) == n_exp and (n_use_exp is None or n_use == n_use_exp) and len(set(paths)) == len(scan) and len(scan) == len(sch) and
          not bad and not errs and not nd_bad and len(sch) > 0 and (tchk is None or tchk.get("ok") is True))
    res["ok"] = bool(ok)
    json.dump(res, open(os.path.join(out, "check.json"), "w"), indent=1)
    print("[hq_score check] %s %s" % ("OK" if ok else "FAIL", res), flush=True)
    return 0 if ok else 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--limit", type=int, default=0, help="smoke only: score the first n records per shard")
    ap.add_argument("--fits", default=None, help="fits.json of the MAIN records (beta_f, alpha_f from their train split); "
                    "REQUIRED unless --root is run_reduced/trainer_root (review m7: never refit on another folder)")
    a = ap.parse_args()
    main_root = os.path.normpath(a.root).replace(os.sep, "/").endswith("nn2_data_v3/run_reduced/trainer_root")
    if not main_root and not a.fits:
        print("[hq_score] REFUSED: --root is not the main run_reduced records and no --fits given", flush=True)
        return 2
    if a.fits:
        os.environ["HQ_FITS"] = a.fits
    code, py = os.environ["HQ_CODE"], os.environ.get("PY", sys.executable)
    ns = int(os.environ.get("NSHARD", "8"))
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    with open(os.path.join(a.out, "COMMIT.txt"), "w") as fh:     # review m8: commit + every file actually used
        fh.write("code commit %s\ncode dir %s\ntrainer tree %s\ndata tree %s\n" % (
            os.environ.get("HQ_COMMIT", "not given (set HQ_COMMIT)"), code, os.environ["TRAINER_TREE"],
            os.environ["DATA_TREE"]))
        for f in sorted(os.listdir(code)):
            if f.endswith((".py", ".json", ".txt", ".slurm")) and os.path.isfile(os.path.join(code, f)):
                fh.write("%s  %s\n" % (sh(os.path.join(code, f)), f))
        for tree, rels in ((os.environ["TRAINER_TREE"], TRAINER_FILES), (os.environ["DATA_TREE"], DATA_FILES)):
            for rel in rels:
                pth = os.path.join(tree, rel)
                fh.write("%s  %s\n" % (sh(pth) if os.path.isfile(pth) else "MISSING", pth))
    rc = 0
    st = a.stages.split(",")
    lim = ["--limit", str(a.limit)] if a.limit else []
    if "scan" in st:
        r = run([[py, os.path.join(code, "hq_scan.py"), "scan", "--root", a.root, "--steps", a.steps, "--model",
                  os.environ["MODEL"], "--out", a.out, "--shard", str(i), "--nshard", str(ns)] + lim for i in range(ns)],
                trainer_env(), None, [os.path.join(a.out, "log", "scan_%d.log" % i) for i in range(ns)])
        r = stage_rc([r, run([[py, os.path.join(code, "hq_scan.py"), "merge", "--out", a.out]], trainer_env(), None,
                             [os.path.join(a.out, "log", "merge.log")]),
                      run([[py, os.path.join(code, "hq_scan.py"), "count", "--root", a.root, "--out", a.out, "--nshard",
                            str(ns)] + lim], trainer_env(), None, [os.path.join(a.out, "log", "count.log")])])
        open(os.path.join(a.out, "rc_scan.txt"), "w").write("%d\n" % r)
        rc = stage_rc([rc, r])
    if "pred" in st:
        r = run([[py, os.path.join(code, "hq_scan.py"), "pred", "--root", a.root, "--model", os.environ["MODEL"], "--out",
                  a.out, "--shard", str(i), "--nshard", str(ns)] + lim for i in range(ns)],
                trainer_env(), None, [os.path.join(a.out, "log", "pred_%d.log" % i) for i in range(ns)])
        open(os.path.join(a.out, "rc_pred.txt"), "w").write("%d\n" % r)
        rc = stage_rc([rc, r])
    if "scheme" in st:
        cases = sorted(set(r["case"] for r in csv.DictReader(open(os.path.join(a.out, "per_record.csv")))))
        allr = list(csv.DictReader(open(os.path.join(a.out, "per_record.csv"))))

        def stale(c):                                   # review m9: redo a case whose CSV does not match the scan
            pth = os.path.join(a.out, "scheme_norm_per_record_%s.csv" % c)
            if not os.path.exists(pth):
                return True
            have = sorted(r["path"] for r in csv.DictReader(open(pth)))
            return have != sorted(r["path"] for r in allr if r["case"] == c)
        todo = [c for c in cases if stale(c)]
        r = run([[py, "-B", os.path.join(code, "hq_scheme.py"), "--list", os.path.join(a.out, "per_record.csv"), "--pred",
                  os.path.join(a.out, "pred"), "--out", a.out, "--lsq", os.environ["LSQ"], "--case", c] for c in todo],
                data_env(), os.environ["DATA_TREE"], [os.path.join(a.out, "log", "scheme_%s.log" % c) for c in todo]) \
            if todo else 0
        open(os.path.join(a.out, "rc_scheme.txt"), "w").write("%d\n" % r)
        rc = stage_rc([rc, r])
    if "tables" in st:
        r = run([[py, os.path.join(code, "hq_taskA.py"), os.path.join(a.out, "per_record.csv"), a.out,
                  os.path.join(a.out, "tables"), os.path.join(os.environ["MODEL"], "manifest.json")]],
                trainer_env(), None, [os.path.join(a.out, "log", "tables.log")])
        open(os.path.join(a.out, "rc_tables.txt"), "w").write("%d\n" % r)
        rc = stage_rc([rc, r])
    if "check" in st:
        r = check(a.out)
        open(os.path.join(a.out, "rc_check.txt"), "w").write("%d\n" % r)
        rc = stage_rc([rc, r])
    open(os.path.join(a.out, "rc.txt"), "w").write("%d\n" % rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
