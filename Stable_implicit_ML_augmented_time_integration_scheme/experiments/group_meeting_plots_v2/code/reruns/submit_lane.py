"""Submit one GPU lane of denser-save re-runs as an afterany dependency chain (at most one running job per lane; two
lanes = at most two GPU jobs at once).  Each item: prep (prep_rerun.py, unless already prepared) -> sbatch the run's own
run slurm from its code/ folder (n_seg times for restart chains) -> the run's own CPU diag slurm (afterok) when the run
slurm does not already call diagnostics.py.

    python submit_lane.py <lane_name> [--after JOBID] <case>:<run>[:nseg] ...

Job ids appended to experiments/group_meeting_plots_v2/reruns/jobs.jsonl.
"""
import glob, json, os, re, subprocess, sys, datetime

HOME = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
GM = os.path.join(HOME, "experiments", "group_meeting_plots_v2")
RR = os.path.join(GM, "reruns", "cases")
PY = os.path.join(HOME, "env_plots", "bin", "python")
HERE = os.path.dirname(os.path.abspath(__file__))


def sbatch(code_dir, script, dep=None):
    cmd = ["sbatch", "--parsable"] + ([f"--dependency={dep}"] if dep else []) + [script]
    out = subprocess.run(cmd, cwd=code_dir, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"FATAL sbatch {script} in {code_dir}: {out.stderr}")
    return out.stdout.strip().split(";")[0]


def pick(code, N, kind):
    fs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(code, "*.slurm")))
    if kind == "run":
        c = [f for f in fs if re.search(rf"(run{N}|chain{N})\.slurm$", f)] or [f for f in fs if f.endswith("_run.slurm")]
    else:
        c = [f for f in fs if re.search(rf"(diag{N}|_{N}_diag|{N}_diag|S{N}_diag)\.slurm$", f)]
        if not c and N == 64:
            c = [f for f in fs if re.search(r"_diag\.slurm$", f) and not re.search(r"(128|256)_diag", f)]
    if len(c) != 1:
        raise SystemExit(f"FATAL {kind} slurm for N={N} in {code}: {c} (all: {fs})")
    return c[0]


def main():
    lane = sys.argv[1]; args = sys.argv[2:]
    prev = None
    if args and args[0] == "--after":
        prev = args[1]; args = args[2:]
    log = open(os.path.join(GM, "reruns", "jobs.jsonl"), "a")
    for item in args:
        parts = item.split(":")
        case, run = parts[0], parts[1]; nseg = int(parts[2]) if len(parts) > 2 else 1
        dst = os.path.join(RR, case, "runs", run)
        if not os.path.isdir(os.path.join(dst, "code")):
            r = subprocess.run([PY, os.path.join(HERE, "prep_rerun.py"), case, run], capture_output=True, text=True)
            print(r.stdout.strip(), r.stderr.strip())
            if r.returncode != 0:
                raise SystemExit(f"FATAL prep {case} {run}")
        code = os.path.join(dst, "code")
        N = int(run.split("_")[0][1:])
        rs = pick(code, N, "run")
        ids = []
        for k in range(nseg):
            dep = f"afterany:{prev}" if prev else None
            jid = sbatch(code, rs, dep); ids.append(jid); prev = jid
        diag = None
        if "diagnostics.py" not in open(os.path.join(code, rs)).read():
            ds = pick(code, N, "diag")
            diag = sbatch(code, ds, f"afterok:{ids[-1]}")
        rec = dict(lane=lane, case=case, run=run, run_slurm=rs, run_jobs=ids, diag_job=diag,
                   submitted=datetime.datetime.now().isoformat(timespec="seconds"))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"{lane}: {case}__{run}  run {ids}  diag {diag}", flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
