"""p2d.solver_entry -- ONE production solver run (a child process of a stage), with the Part II hook.

    <jax python> -B -m p2d.solver_entry --task TASK.json        (cwd = the package folder; see stages.solver_task)

The run IS the work-precision job's command, unchanged: wp_solver.main([HERM|HERMES, 'run', --case, --N, --arm
plain|IL2, --out, --no-save, --no-eps, (--max-steps k)]) = nof.py (HERM, plain Picard) / il_gen_nocap.py (HERMES, arm
IL2 no-cap, the stamped zero-mean net of N2D3_NET), with the per-solve GMRES record (wp_solvek).  Added in-process,
by wrapping nof_core.install (never editing it):
  * hooks.P2Hook on the live scheme (snapshots, S_diag work, record-only extras), when the task asks for it;
  * a P9 variant's provider on the live scheme (P10 full trajectories), when task.live_variant is set.
The environment (solver tolerances, XLA flags, the reference record, the net) comes from the config and the task;
it is set BEFORE the production modules are imported (rhem3 reads S5_SOLVE_TOL at import)."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from p2d import config as C  # noqa: E402
from p2d import wiring  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    a = ap.parse_args(argv)
    with open(a.task) as fh:
        task = json.load(fh)
    cfg = C.from_dict(task["config"])
    out = task["out"]
    os.makedirs(out, exist_ok=True)
    logp = os.path.join(out, "entry_log.txt")

    def log(m):
        line = "[p2d.solver_entry %s] %s" % (time.strftime("%F %T"), m)
        print(line, flush=True)
        with open(logp, "a") as fh:
            fh.write(line + "\n")

    env = {k: str(v) for k, v in (cfg.get("solver.env", {}) or {}).items()}
    env.update({k: str(v) for k, v in (task.get("env") or {}).items()})
    os.environ.update(env)
    log("task %s: env %s" % (task["id"], sorted(env)))
    wiring.setup_paths(cfg)
    names = ("nof_core", "rhem3", "models", "features", "nzm", "il_net", "wp_solver")
    mods = {r: wiring.mod(cfg, r) for r in names}
    K = mods["nof_core"]
    from p2d import factory as FA
    from p2d import hooks as HK
    fac = FA.SchemeFactory(cfg, mods, log)
    box = {}
    inst0 = K.install

    def install(sch, rec, *aa, **kk):
        hk = task.get("hook")
        if hk:                                           # the inner step wrapper first (see hooks.P2Hook)
            hk = dict(hk, _factory=fac, variant=task["method_label"])
            box["hook"] = HK.P2Hook(hk, sch, None, mods, os.path.join(out, "p2raw"), log)
        sch = inst0(sch, rec, *aa, **kk)
        if task.get("live_variant"):
            fac.install_live(sch, task["live_variant"])
            log("live variant %s installed on %s" % (task["live_variant"], type(sch).__name__))
        if box.get("hook") is not None:
            box["hook"].attach(rec)                      # the collector after the production PassRecorder
        return sch
    K.install = install
    argv_run = [task["wp_who"], "run", "--case", task["case"], "--N", str(task["N"]), "--arm", task["wp_arm"],
                "--out", task["wp_out"]] + list(task.get("wp_flags") or [])
    if task.get("max_steps"):
        argv_run += ["--max-steps", str(int(task["max_steps"]))]
    log("production command: wp_solver.main(%s)" % argv_run)
    t0 = time.time()
    rc = mods["wp_solver"].main(argv_run)
    nprob = None
    if box.get("hook") is not None:
        nprob = box["hook"].finish()
    with open(os.path.join(out, "ENTRY_DONE.json"), "w") as fh:
        json.dump(dict(rc=rc, hook_problems=nprob, wall_s=time.time() - t0, task=task["id"],
                       utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), fh, indent=1)
    log("rc %s, hook problems %s" % (rc, nprob))
    return int(rc or 0) if not nprob else max(int(rc or 0), 5)


if __name__ == "__main__":
    sys.exit(main())
