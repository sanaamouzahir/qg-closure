"""p2d.slurm -- the SLURM job script of a stage, rendered from slurm/partII.slurm.tmpl with EVERY value from the
config (slurm.* and slurm.stages.<stage>.*).  Nothing is submitted: the script is written for Sanaa to read and submit.

Template contract (round2/il2_env.sh pattern): the script sources the configured environment file (overlay + pool
guard), runs trace_pool.py --fail over the configured trees (a job reads no /orcd/pool), checks the GPU type, then
runs ONE stage in the background as a NAMED child; USR1 and TERM -> stop(): TERM to the named child, wait for THAT pid
with a timeout (a loop on kill -0, never a bare 'wait'), KILL if it is still alive, then requeue (USR1) or exit."""
import os
import shlex

from .config import Refused

KEYS = ("partition", "gres", "time", "cpus", "mem", "signal_lead_s", "stop_timeout_s", "env_file", "trace_pool",
        "trace_trees", "gpu_check", "log_dir", "job_name_prefix")


def _get(cfg, stage, k):
    v = cfg.get("slurm.stages.%s.%s" % (stage, k), None)
    return v if v is not None else cfg.get("slurm.%s" % k)


def render(cfg, stage, config_path, overrides, out):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tmpl = cfg.get("slurm.template") if cfg.has("slurm.template") else os.path.join(here, "slurm", "partII.slurm.tmpl")
    with open(tmpl, encoding="utf-8") as fh:
        t = fh.read()
    v = {k: _get(cfg, stage, k) for k in KEYS}
    excl = cfg.get_list("slurm.exclude")
    trees = " ".join("--tree %s" % shlex.quote(str(x)) for x in v["trace_trees"])
    sets = " ".join("--set %s" % shlex.quote(s) for s in (overrides or []))
    subs = dict(PARTITION=v["partition"], GRES=v["gres"], TIME=v["time"], CPUS=str(v["cpus"]), MEM=str(v["mem"]),
                EXCLUDE=",".join(excl), SIGNAL_LEAD=str(int(float(v["signal_lead_s"]))),
                STOP_TIMEOUT=str(int(float(v["stop_timeout_s"]))), JOB_NAME="%s%s" % (v["job_name_prefix"], stage),
                LOG_DIR=v["log_dir"], ENV_FILE=v["env_file"], TRACE_POOL=v["trace_pool"], TRACE_TREES=trees,
                GPU_CHECK=v["gpu_check"], PYTHON=cfg.get("code.python"), PKG=here, STAGE=stage,
                CONFIG=os.path.abspath(config_path), SETS=sets)
    for k, x in subs.items():
        t = t.replace("@%s@" % k, str(x))
    import re
    left = sorted(set(re.findall(r"@([A-Z_]+)@", t)))
    if left:
        raise Refused("template placeholders left unfilled: %s" % left)
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(t)
    return out
