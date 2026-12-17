"""is_wall.py -- the CUMULATIVE wall of a pa_run HERM / HERMES run over all its segments (coordinator requirement 16 Dec,
docs/HERM_WALL_AUDIT_20261216.md: pa_run.child_herm's run end.json wall_s / n_steps are the LAST segment's only).
Additive reader; child_herm unchanged.  Pure python (no numpy / jax).
  run_wall(d, run=None) -> dict:
    per segment seg_XX: wall_s and n_steps from seg_XX/end.json; a segment without end.json falls back on its
    steps.jsonl (wall = sum of the non-start records' wall_s + the start records', steps = the non-start records);
    job / restart from seg_XX/start.json, the GPU of that attempt from RUN/log/gpu_<job>_<restart>.txt (nvidia-smi line
    written by is_job.slurm at segment start)
    wall_total_s = the summed segment walls, n_steps_total = the summed segment steps (steps redone after a requeue
    INCLUDED: they were paid), s_per_step = wall_total_s / n_steps_total
  machine checks (recorded per run, never raise):
    steps_wall_ratio  = sum of steps.jsonl wall_s / segment wall, required in [0.95, 1.01] per segment with an end.json
    slurm             = each segment wall <= the Slurm ElapsedRaw of its attempt (sacct --duplicates; 'not checked'
                        when sacct is unavailable)"""
import glob
import json
import os
import subprocess

RATIO_LO, RATIO_HI = 0.95, 1.01
_SACCT = {}


def _rj(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _steps(p):
    out = []
    for line in (open(p) if os.path.isfile(p) else []):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def sacct_attempts(job):
    """{restart index: ElapsedRaw s} of every attempt of a job (sacct -D lists the requeued attempts in order)"""
    if job in _SACCT:
        return _SACCT[job]
    res = None
    try:
        o = subprocess.check_output(["sacct", "-j", str(job), "-X", "-D", "-n", "-P", "-o", "JobID,ElapsedRaw,Start"],
                                    timeout=60).decode()
        rows = [ln.split("|") for ln in o.strip().splitlines() if ln.strip()]
        res = {i: int(r[1]) for i, r in enumerate(rows) if r[1].strip().isdigit()}
    except Exception:  # noqa: BLE001  record only
        res = None
    _SACCT[job] = res
    return res


def run_wall(d, run=None):
    segs = []
    for s in sorted(glob.glob(os.path.join(d, "seg_*"))):
        st = _rj(os.path.join(s, "start.json")) or {}
        en = _rj(os.path.join(s, "end.json"))
        recs = _steps(os.path.join(s, "steps.jsonl"))
        main = [r for r in recs if not r.get("start")]
        w_steps = sum(float(r.get("wall_s") or 0.0) for r in recs)
        job, rst = st.get("job"), st.get("restart")
        gpu = None
        if run and job:
            g = os.path.join(run, "log", "gpu_%s_%s.txt" % (job, rst if rst is not None else 0))
            if os.path.isfile(g):
                gpu = open(g).read().strip()
        seg = dict(seg=os.path.basename(s), job=job, restart=rst, gpu=gpu, resumed=st.get("resumed"),
                   t0=st.get("t0"), source="end.json" if en else "steps.jsonl (no end.json)",
                   wall_s=float(en["wall_s"]) if en else w_steps,
                   n_steps=int(en["n_steps"]) if en else len(main), status=(en or {}).get("status"),
                   steps_wall_s=w_steps)
        if en and seg["wall_s"] > 0:
            r = w_steps / seg["wall_s"]
            seg["steps_wall_ratio"] = r
            seg["ratio_ok"] = RATIO_LO <= r <= RATIO_HI
        else:
            seg["steps_wall_ratio"], seg["ratio_ok"] = None, None
        att = sacct_attempts(job) if job else None
        if att is None or rst is None or int(rst) not in att:
            seg["slurm_elapsed_s"], seg["slurm_ok"] = None, "not checked"
        else:
            seg["slurm_elapsed_s"] = att[int(rst)]
            seg["slurm_ok"] = seg["wall_s"] <= att[int(rst)]
        segs.append(seg)
    wt = sum(x["wall_s"] for x in segs)
    nt = sum(x["n_steps"] for x in segs)
    ratio_bad = [x["seg"] for x in segs if x["ratio_ok"] is False]
    slurm_bad = [x["seg"] for x in segs if x["slurm_ok"] is False]
    return dict(n_segments=len(segs), wall_total_s=wt, n_steps_total=nt, s_per_step=(wt / nt if nt else None),
                gpus=sorted({x["gpu"] for x in segs if x["gpu"]}), segments=segs,
                check_ratio_ok=not ratio_bad, check_ratio_bad=ratio_bad,
                check_slurm_ok=(not slurm_bad) if any(x["slurm_ok"] in (True, False) for x in segs) else "not checked",
                check_slurm_bad=slurm_bad,
                rule="sum over seg_*/end.json (fallback steps.jsonl); redone steps included; ratio %g-%g; segment wall "
                     "<= Slurm ElapsedRaw of its attempt" % (RATIO_LO, RATIO_HI))
