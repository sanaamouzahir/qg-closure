"""Submit the plot job (gm_plots.slurm, CPU) of every group-meeting run, once.

  re-run runs: Slurm dependency afterok on the re-run's diag job (or its last run job when the run slurm does the
               diagnostics itself), from reruns/jobs.jsonl
  archived-kept runs (KEEP in gm_status.py): submitted immediately on the archived run
Submitted plot jobs are recorded in group_meeting_plots_v2/json/plot_jobs.json (a run is never submitted twice unless
--force <gm_name>).
"""
import glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gm_status import KEEP, EXP, GM, RR, src_dir

REC = os.path.join(GM, "json", "plot_jobs.json")


def main():
    force = sys.argv[sys.argv.index("--force") + 1:] if "--force" in sys.argv else []
    only = sys.argv[sys.argv.index("--only") + 1:] if "--only" in sys.argv else None
    rec = json.load(open(REC)) if os.path.exists(REC) else {}
    jobs = {}
    jl = os.path.join(GM, "reruns", "jobs.jsonl")
    if os.path.exists(jl):
        for l in open(jl):
            j = json.loads(l); jobs[f"{j['case']}__{j['run']}"] = j
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(EXP, "videos_group_meeting", "*__*")))
    for gm in names:
        if only is not None and gm not in only:
            continue
        if gm in rec and gm not in force:
            continue
        case, run = gm.split("__")
        dep = None
        if gm in KEEP:
            data = src_dir(gm)
        elif gm in jobs:
            data = os.path.join(RR, case, "runs", run)
            j = jobs[gm]; dep = "afterok:" + (j["diag_job"] or j["run_jobs"][-1])
        else:
            print("no re-run submitted yet:", gm); continue
        if dep:
            st = subprocess.run(["sacct", "-n", "-X", "-j", dep.split(":")[1], "-o", "State"], capture_output=True, text=True).stdout.split()
            if st and st[0] == "COMPLETED":
                dep = None                                   # already finished OK: submit now
            elif st and st[0] in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"):
                print("dependency job failed, not submitted:", gm, dep, st[0]); continue
        cmd = ["sbatch", "--parsable", "-J", "gmv2_" + gm[:40]] + ([f"--dependency={dep}"] if dep else []) + \
              [os.path.join(HERE, "gm_plots.slurm"), data, gm]
        out = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if out.returncode:
            raise SystemExit(out.stderr)
        rec[gm] = dict(job=out.stdout.strip(), data=data, dependency=dep)
        json.dump(rec, open(REC, "w"), indent=1)
        print(gm, rec[gm]["job"], dep)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
