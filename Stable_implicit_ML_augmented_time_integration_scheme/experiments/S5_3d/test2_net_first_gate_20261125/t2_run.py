"""t2_run.py -- Test 2 driver (DRAFT spec SPEC_test2_net_first_gate_20261125): the stages in order, each resumable (a
done marker RUN/done/<stage>.json; a stage with its marker is skipped on requeue).  Any failed task fails its stage and the
driver exits non-zero (never rc 0 on a failure).
    identity  Test 1's 10-record identity check, unchanged (t1_run.py identity): exit 5 = STOP
    plan      t2_prep.py plan (CPU)
    prep      t2_prep.py case, one process per case, in waves of at most --prep-per-card processes per card (default 3,
              the most one card carried under the former 3-card layout), round-robin over the job's cards
              (env = v2_job.env_of(cfg, case), the v2 trainer's case environment; cwd = the tree root)
    train     t2_train.py per (arm, seed), in waves of at most --train-per-card processes per card (default 1).  ONE
              card (Sanaa 25 Nov: "test 2 should ask for just one gpu") -> the seeds run one after another on it.  The
              command of a seed does not depend on the layout (only CUDA_VISIBLE_DEVICES and the memory fraction do),
              so a seed gives the same network either way.  Resumable per seed: a seed with train/<arm>_s<seed>/DONE.json
              is skipped; a seed cut by a requeue resumes from its per-epoch fit state (fit_overlap state_path).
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


def waves(n, cs, per_card):
    """indices 0..n-1 -> waves [[(i, card)]], each wave at most per_card processes on any card (round-robin)"""
    k = max(1, len(cs) * max(1, int(per_card)))
    return [[(i, cs[(i - w0) % len(cs)]) for i in range(w0, min(n, w0 + k))] for w0 in range(0, n, k)]


def train_cmd(a, arm, sd):
    """the command of one (arm, seed): independent of the card layout"""
    c = [PY, "-B", os.path.join(CODE, "t2_train.py"), "--run", a.run, "--arm", arm, "--seed", str(sd)]
    if arm == "W":
        c += ["--parent", a.parent, "--parent-sha", a.parent_sha, "--parent-zm-sha", a.parent_zm_sha]
    if a.train_epochs is not None:                       # tests only; the job never passes it (t2_train's defaults)
        c += ["--epochs", str(int(a.train_epochs))]
    return c


def train_plan(a, arm, seeds, cs):
    """waves [[(seed, cmd, env, log)]] for one arm; env differs between layouts only by the card and the memory fraction"""
    out = []
    for wv in waves(len(seeds), cs, a.train_per_card):
        per = max(sum(1 for _i, c in wv if c == cc) for _j, cc in wv)       # processes on the busiest card of this wave
        out.append([(seeds[i], train_cmd(a, arm, seeds[i]),
                     dict(os.environ, CUDA_VISIBLE_DEVICES=c, XLA_PYTHON_CLIENT_PREALLOCATE="false",
                          XLA_PYTHON_CLIENT_MEM_FRACTION="%.2f" % (0.9 / per), JAX_ENABLE_X64="1"),
                     os.path.join(a.run, "log", "train_%s_s%d.log" % (arm, seeds[i]))) for i, c in wv])
    return out


def seed_done(run, arm, sd):
    return os.path.exists(os.path.join(run, "train", "%s_s%d" % (arm, sd), "DONE.json"))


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
        rcd = {}
        for wv in waves(len(cases), cs, a.prep_per_card):
            cmds, logs = [], []
            for i, card in wv:
                c = cases[i]
                e = env_case(cfg, c)
                e.update(CUDA_VISIBLE_DEVICES=card, XLA_PYTHON_CLIENT_PREALLOCATE="false",
                         XLA_PYTHON_CLIENT_MEM_FRACTION=a.prep_mf, JAX_ENABLE_X64="1")
                cmds.append(([PY, "-B", os.path.join(T, "t2_prep.py"), "case", "--run", run, "--data", a.data, "--config",
                              a.config, "--case", c], e))
                logs.append(os.path.join(run, "log", "prep_%s.log" % c))
            say("prep wave: %s" % [(cases[i], card) for i, card in wv])
            rcs = run_all(cmds, logs)
            rcd.update(zip([cases[i] for i, _c in wv], rcs))
            if any(rcs):
                return 6, dict(rcs=rcd)
        return 0, dict(rcs=rcd)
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
            res[arm] = {}
            todo = [sd for sd in seeds if not seed_done(run, arm, sd)]
            for sd in seeds:
                if sd not in todo:
                    say("train %s_s%d: DONE.json present, skipped" % (arm, sd))
                    res[arm][sd] = "skipped (done)"
            for wv in train_plan(a, arm, todo, cs):
                say("train wave: %s" % [("%s_s%d" % (arm, sd), e["CUDA_VISIBLE_DEVICES"], e["XLA_PYTHON_CLIENT_MEM_FRACTION"])
                                        for sd, _c, e, _l in wv])
                t1 = time.time()
                rcs = run_all([(c, e) for _s, c, e, _l in wv], [lg for _s, _c, _e, lg in wv])
                for (sd, _c, _e, _l), rc in zip(wv, rcs):
                    res[arm][sd] = rc
                    say("train %s_s%d: rc %s (wave %.0f s)" % (arm, sd, rc, time.time() - t1))
                if any(rcs):
                    return 7, res
            miss = [sd for sd in seeds if not seed_done(run, arm, sd)]
            if miss:                                     # a seed that returned 0 without its DONE.json is a failure
                say("train %s: no DONE.json for seeds %s" % (arm, miss))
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
                           wall_s=time.time() - T0[0], cards=cards(), train_per_card=a.train_per_card,
                           prep_per_card=a.prep_per_card), fh, indent=1)
        return subprocess.call([PY, "-B", os.path.join(T, "t2_report.py"), "--run", run], cwd=SI), {}
    raise KeyError(s)


T0 = [time.time()]


def parser():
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
    p.add_argument("--prep-per-card", type=int, default=3, help="prep processes per card at once (waves)")
    p.add_argument("--train-per-card", type=int, default=1,
                   help="training processes per card at once; 1 = the seeds one after another on one card")
    p.add_argument("--train-epochs", type=int, default=None, help="tests only (the job uses t2_train's defaults)")
    p.add_argument("--commit", default="")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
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
