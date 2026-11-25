"""t2_run.py -- Test 2 driver (DRAFT spec SPEC_test2_net_first_gate_20261125): the stages in order, each resumable (a
done marker RUN/done/<stage>.json; a stage with its marker is skipped on requeue).  Any failed task fails its stage and the
driver exits non-zero (never rc 0 on a failure).
    identity  Test 1's 10-record identity check, unchanged (t1_run.py identity): exit 5 = STOP
    plan      t2_prep.py plan (CPU)
    prep      t2_prep.py case, one process per case, all in parallel, round-robin over the job's cards
              (env = v2_job.env_of(cfg, case), the v2 trainer's case environment; cwd = the tree root)
    train     t2_train.py per (arm, seed); the seeds of one arm in parallel, one card each (round-robin)
    eval      t2_eval.py: the present network P + every trained network, one process
    report    t2_report.py (CPU)
    python t2_run.py all --run RUN --config CFG --data D --plan-json P --sel S --test1 T1CSV --parent DIR
                         --parent-sha SHA --parent-zm-sha SHA [--arms W] [--seeds 0,1,2] [--commit SHA]"""
import argparse
import json
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
PY = sys.executable
STAGES = ("identity", "plan", "prep", "train", "eval", "report")


def say(m):
    print("[t2_run %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def done(run, s):
    return os.path.exists(os.path.join(run, "done", s + ".json"))


def mark(run, s, rec):
    os.makedirs(os.path.join(run, "done"), exist_ok=True)
    with open(os.path.join(run, "done", s + ".json"), "w") as fh:
        json.dump(dict(rec, t=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=1, default=str)


def cards():
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    return [x for x in v.split(",") if x.strip()] or ["0"]


def env_case(cfg, case):
    for d in (os.path.join(S5, "nn2_inloop1", "benign_v1"), os.path.join(S5, "nn2_inloop1", "cs16"),
              os.path.join(S5, "hermlocked"), os.path.join(S5, "v2_trainer_20261122")):
        if d not in sys.path:
            sys.path.insert(1, d)
    import v2_job as VJ
    return VJ.env_of(cfg, case)


def run_all(cmds, logs):
    """[(cmd, env)] in parallel -> rcs (a process that dies is a failure)"""
    ps = []
    for (cmd, env), lg in zip(cmds, logs):
        ps.append(subprocess.Popen(cmd, cwd=SI, env=env, stdout=open(lg, "a"), stderr=subprocess.STDOUT))
    return [p.wait() for p in ps]


def stage(a, s, cfg):
    run = a.run
    T = CODE
    os.makedirs(os.path.join(run, "log"), exist_ok=True)
    if s == "identity":
        rc = subprocess.call([PY, "-B", os.path.join(S5, "test1_geometry_20261124", "t1_run.py"), "identity", "--data",
                              a.data, "--plan", a.plan_json, "--out", os.path.join(run, "identity")], cwd=SI)
        return rc, {}
    if s == "plan":
        return subprocess.call([PY, "-B", os.path.join(T, "t2_prep.py"), "plan", "--run", run, "--data", a.data, "--sel",
                                a.sel, "--test1", a.test1], cwd=SI), {}
    if s == "prep":
        cases = json.load(open(os.path.join(run, "plan.json")))["cases"]
        cs = cards()
        cmds, logs = [], []
        for i, c in enumerate(cases):
            e = env_case(cfg, c)
            e.update(CUDA_VISIBLE_DEVICES=cs[i % len(cs)], XLA_PYTHON_CLIENT_PREALLOCATE="false",
                     XLA_PYTHON_CLIENT_MEM_FRACTION=a.prep_mf, JAX_ENABLE_X64="1")
            cmds.append(([PY, "-B", os.path.join(T, "t2_prep.py"), "case", "--run", run, "--data", a.data, "--config",
                          a.config, "--case", c], e))
            logs.append(os.path.join(run, "log", "prep_%s.log" % c))
        rcs = run_all(cmds, logs)
        return (0 if not any(rcs) else 6), dict(rcs=dict(zip(cases, rcs)))
    if s == "train":
        cs = cards()
        res = {}
        t = time.time()                                  # page-cache warm of the memmaps (il5.slurm's 'warm' step)
        nb = 0
        for f in ("x19_fit.npy", "t_fit.npy", "x19_held.npy", "t_held.npy"):
            with open(os.path.join(run, f), "rb") as fh:
                while True:
                    b = fh.read(1 << 26)
                    if not b:
                        break
                    nb += len(b)
        say("warm: %.1f GB read in %.0f s" % (nb / 1e9, time.time() - t))
        for arm in a.arms.split(","):
            seeds = [int(x) for x in a.seeds.split(",")]
            per = max(1, -(-len(seeds) // len(cs)))          # processes per card in this wave
            cmds, logs = [], []
            for i, sd in enumerate(seeds):
                e = dict(os.environ, CUDA_VISIBLE_DEVICES=cs[i % len(cs)], XLA_PYTHON_CLIENT_PREALLOCATE="false",
                         XLA_PYTHON_CLIENT_MEM_FRACTION="%.2f" % (0.9 / per), JAX_ENABLE_X64="1")
                c = [PY, "-B", os.path.join(T, "t2_train.py"), "--run", run, "--arm", arm, "--seed", str(sd)]
                if arm == "W":
                    c += ["--parent", a.parent, "--parent-sha", a.parent_sha, "--parent-zm-sha", a.parent_zm_sha]
                cmds.append((c, e))
                logs.append(os.path.join(run, "log", "train_%s_s%d.log" % (arm, sd)))
            rcs = run_all(cmds, logs)
            res[arm] = dict(zip(seeds, rcs))
            if any(rcs):
                return 7, res
        return 0, res
    if s == "eval":
        nets = ["P=%s" % a.parent]
        for arm in a.arms.split(","):
            for sd in a.seeds.split(","):
                nets.append("%s_s%s=%s" % (arm, sd, os.path.join(run, "nets", "%s_s%s" % (arm, sd))))
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=cards()[0], XLA_PYTHON_CLIENT_PREALLOCATE="false",
                 XLA_PYTHON_CLIENT_MEM_FRACTION="0.9", JAX_ENABLE_X64="1")
        c = [PY, "-B", os.path.join(T, "t2_eval.py"), "--run", run, "--test1", a.test1]
        for n in nets:
            c += ["--net", n]
        return run_all([(c, e)], [os.path.join(run, "log", "eval.log")])[0], dict(nets=nets)
    if s == "report":
        with open(os.path.join(run, "run_meta.json"), "w") as fh:
            json.dump(dict(commit=a.commit, arms=a.arms, seeds=a.seeds, parent=a.parent, parent_sha=a.parent_sha,
                           wall_s=time.time() - T0[0], cards=cards()), fh, indent=1)
        return subprocess.call([PY, "-B", os.path.join(T, "t2_report.py"), "--run", run], cwd=SI), {}
    raise KeyError(s)


T0 = [time.time()]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("until", choices=STAGES + ("all",))
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--plan-json", required=True, help="arm A's train_r0/plan.json (Test 1's identity check)")
    p.add_argument("--sel", required=True)
    p.add_argument("--test1", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--parent-sha", required=True)
    p.add_argument("--parent-zm-sha", required=True)
    p.add_argument("--arms", default="W")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--prep-mf", default="0.25")
    p.add_argument("--commit", default="")
    a = p.parse_args(argv)
    cfg = json.load(open(a.config))
    os.makedirs(a.run, exist_ok=True)
    for s in STAGES:
        if done(a.run, s):
            say("%s: done (marker)" % s)
        else:
            say("%s: start (cards %s)" % (s, cards()))
            t = time.time()
            rc, rec = stage(a, s, cfg)
            if rc != 0:
                say("%s: FAILED rc %s %s" % (s, rc, rec))
                return int(rc) if int(rc) > 0 else 1
            mark(a.run, s, dict(rec, wall_s=time.time() - t))
            say("%s: ok in %.0f s" % (s, time.time() - t))
        if s == a.until:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
