"""v2_job.py -- the v2 pipeline as ONE job of many parallel tasks (arm A first), every phase resumable (done markers in
RUN/done; a phase whose marker exists is skipped on requeue), each stage opening with a smoke that STOPS the job on failure.
    B_select   CPU: v2_stageb select on the stage A' census (steps.csv) -> RUN/sel
    B_smoke    the shortest generation task alone (identity to the census, u* C6, arrays, index rows): FAIL -> exit 5;
               its device peak -> the packing caps (hl_job.caps, <= 9 processes, cs9 card check)
    B_gen      every (case, rung) task, packed (cs.run_dag), longest first
    B_index    record_index.csv, quotas (C8), C9, C10 -> RUN/data_r0; precision audit on the first 200 records
    C<r>       round r (r = 0, 1, 2; v1 10, config rounds.n_base): v2_train prep on data_r0..data_r<r>, then one worker
               process per case IN PARALLEL on the card (synchronous data parallel); the workers' first update is the
               round's smoke (a worker that dies stops the job)
    L<r+1>     in-loop records with the LAST checkpoint of round r: the same selected steps, HERMES v2 marches (v2_stageb
               gen --net), packed -> RUN/data_r<r+1>
    D          v2_eval all --phase D on the checkpoints of the last round (stage10, smoke incl. the head-closed == HERM
               identity, the SELECT ladder, priced) -> HL/report/v2_runs_D.csv  (scores: v2_scores.py select, CPU)
    S0         the stage-C smoke (v2_smokeC) on this tree first: C1-C6 + C4b; rc != 0 stops the job
Stage E is a separate job after the net is frozen (v2_eval --phase E refuses without FROZEN.json).
    python -B v2_job.py <phase> --config CFG --run RUN --census STEPS_CSV --a-prime A'_RUN [--arm A] [--epochs n]"""
import argparse
import json
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "hermlocked"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
PY = sys.executable
PHASES = ("S0", "B_extra", "B_select", "B_smoke", "B_gen", "B_index", "B_fdspot", "C0", "L1", "C1", "L2", "C2", "D")
ARM_PHASES = ("C0", "D0")      # spec 5: arms B-E train round 1 only (FIT net-off records of arm A), scored on SELECT


def say(m):
    print("[v2_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def done(run, p):
    return os.path.exists(os.path.join(run, "done", p + ".json"))


def mark(run, p, rec):
    os.makedirs(os.path.join(run, "done"), exist_ok=True)
    with open(os.path.join(run, "done", p + ".json"), "w") as fh:
        json.dump(dict(rec, t=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=1, default=str)


def gen_cmd(a, case, rung, data, rnd=0, net=None, cn=None, sel=None):
    c = [PY, "-B", os.path.join(CODE, "v2_stageb.py"), "gen", "--config", a.config, "--sel",
         sel or os.path.join(a.run, "sel"),
         "--case", case, "--rung", str(rung), "--data", data, "--out", os.path.join(data, "twin"), "--census",
         os.path.join(a.run, "census_v2_steps.csv")]
    if net:
        c += ["--net", net, "--round", str(rnd), "--cn", repr(cn), "--arm", a.arm]
    return c


def env_of(cfg, case):
    import bn_aprime as BA
    e = dict(os.environ)
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE"):
        e.pop(k, None)
    e.update(BA.case_env(cfg, case))
    e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    return e


def stat_ok(path):
    """a generation task is DONE only when its gen_stat exists and is good (job 30135386: a task with 41 % unlabelled steps
    must be regenerated on resume, not skipped): no raise, no census-identity break, unlabelled <= MAX_TARGET_FAIL_FRAC"""
    import v2_stageb as B
    if not os.path.exists(path):
        return False
    try:
        st = json.load(open(path))
    except (OSError, ValueError):
        return False
    return (not st.get("raised") and not st.get("identity_bad") and not st.get("regen_fd_spot")
            and not st.get("budget_stop")
            and float(st.get("target_fail_frac", 1.0)) <= B.MAX_TARGET_FAIL_FRAC)


def retry_suffix():
    """job 30206483: cs gives a task up after MAX_TRIES (2) failed rc lines in RUN/done/<id>.rc, and those lines are never
    deleted -- the 9 tasks blocked by leftover twin records (job 30153455, fixed by twin_root in 29d67b24) were therefore
    never retried.  V2_GEN_RETRY=<k> (set at submit by the lane, explicitly) runs the generation tasks under fresh ids
    '<id>_r<k>': tasks already good are still skipped by their done predicate (stat_ok), the rest get MAX_TRIES new
    tries; the old rc files are kept"""
    k = os.environ.get("V2_GEN_RETRY", "").strip()
    return ("_r%s" % k) if k else ""


def pack(a, cfg, data, rnd=0, net=None, cn=None, label="gen"):
    import v2_budget as VB                     # job 30153455: no generation without main's confirmed free-space figure
    if not os.environ.get("V2_GEN_FREE_GB"):
        print("== STOP %s: V2_GEN_FREE_GB unset (main's confirmed scratch free space, GB) -- no budget, no gen" % label,
              flush=True)
        return 6
    bud = VB.set_budget(a.run, os.environ["V2_GEN_FREE_GB"], os.environ.get("V2_GEN_MARGIN_GB", VB.DEFAULT_MARGIN_GB))
    print("== %s byte budget: %s" % (label, json.dumps(bud)), flush=True)
    import cs
    import cs9  # noqa: F401
    import hl_job as J
    import v2_stageb as B
    T = B.tasks(os.path.join(a.run, "sel"))
    sm = json.load(open(os.path.join(a.run, "done", "B_smoke.json")))
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    tasks = []
    for case, rung, mx, ns, npass in T:
        st = os.path.join(data, "gen_stat", "%s_N%04d.json" % (case, rung))
        tasks.append(cs.Task("v2%s_%s_N%04d%s" % (label, case, rung, retry_suffix()), gen_cmd(a, case, rung, data, rnd, net,
                                                                          None if cn is None else cn.get(case)),
                             {k: v for k, v in env_of(cfg, case).items() if os.environ.get(k) != v}, "solver", (),
                             float(mx), done=lambda st=st: stat_ok(st)))
    return cs.run_dag(a.run, tasks, min(nproc, 9), "v2 %s, %d tasks" % (label, len(tasks)))


def epochs_of(a, r):
    """per-round epochs: rounds 1-2 train on 2x / 3x the records (smoke 30118759: ~6.3 s per K 8 sample alone)"""
    e = [int(x) for x in str(a.epochs).split(",")]
    return e[min(r, len(e) - 1)]


def last_ckpt(run, r):
    d = os.path.join(run, "train_r%d" % r, "ckpt")
    eps = sorted(x for x in os.listdir(d) if x.startswith("ep"))
    return os.path.join(d, eps[-1])


def phase(a, cfg, p):
    import v2_stageb as B
    data0 = os.path.join(a.run, "data_r0")
    if p == "S0":                                       # the stage-C smoke again on THIS tree (piecewise VJP, C4b)
        out = os.path.join(a.run, "smokeC")
        rc = subprocess.call([PY, "-B", os.path.join(CODE, "v2_smokeC.py"), "--config", a.config, "--case",
                              "TGVk0p2_64", "--N", "147", "--step", "6", "--max-steps", "10", "--out", out], cwd=SI,
                             env=env_of(cfg, "TGVk0p2_64"), stdout=open(os.path.join(a.run, "log", "S0.log"), "a"),
                             stderr=subprocess.STDOUT)
        res = json.load(open(os.path.join(out, "smoke_C.json")))
        return rc, dict(rc=rc, K_largest_feasible=res.get("K_largest_feasible"), failed=res.get("failed"),
                        C4b=(res.get("checks") or {}).get("C4b_exact_jf_newton"),
                        peaks=[(r["K"], r["peak_gb"]) for r in ((res.get("checks") or {}).get("C5_unroll") or {}).get("runs", [])])
    if p == "B_extra":                                  # v1 7.5 add rungs (cells under 100 distinct steps)
        import hl_job as J
        import bn_lock_run as BL
        root = os.path.join(a.run, "extra", "runs")
        cmds = B.extra_cmds(dict(cfg, _path=a.config), root)
        # a run already complete (nof's own acceptance: rc 0 / 6, hl_job.nof_accept) is not rerun (requeue / resubmit)
        todo = [(c, N, cmd) for c, N, cmd in cmds if not J.nof_accept(BL.run_dir(root, c, N, False), None)[0]]
        procs = [(c, N, subprocess.Popen(cmd, cwd=SI, env=env_of(cfg, c),
                                         stdout=open(os.path.join(a.run, "log", "extra_%s_N%04d.log" % (c, N)), "a"),
                                         stderr=subprocess.STDOUT)) for c, N, cmd in todo]
        rcs = {"%s_N%d" % (c, N): pr.wait() for c, N, pr in procs}
        acc = {"%s_N%d" % (c, N): J.nof_accept(BL.run_dir(root, c, N, False), None) for c, N, _ in cmds}
        if not all(ok for ok, _ in acc.values()):      # job 30122459: rc 6 is nof's production OK (my gate took 0 / 5)
            return 5, dict(rcs=rcs, accept=acc)
        ex = B.extra_tables(cfg, root, os.path.join(a.run, "extra"))
        na, ne = B.merge_census(a.census, ex, os.path.join(a.run, "census_v2_steps.csv"))
        return 0, dict(rcs=rcs, accept=acc, a_prime_rows=na, extra_rows=ne, extra=B.EXTRA_RUNGS)
    a.census_v2 = os.path.join(a.run, "census_v2_steps.csv")
    if p == "B_select":
        sel, ps, flags = B.select(dict(cfg, _path=a.config), a.census_v2, os.path.join(a.run, "sel"))
        return 0, dict(steps=len(sel), passes=len(ps), flags=flags)
    if p == "B_smoke":                                  # main D25 (c): one step of EVERY class F / M / S / L / E
        sel_s, data_s = os.path.join(a.run, "sel_smoke"), os.path.join(a.run, "data_smoke")
        picks = B.smoke_selection(cfg, os.path.join(a.run, "census_v2_steps.csv"), sel_s)
        res, peak, ok = dict(picks=picks, tasks=[]), 0, all(v is not None for v in picks.values())
        labelled = {}
        for case, rung, mx, ns, npass in B.tasks(sel_s):
            rc = subprocess.call(gen_cmd(a, case, rung, data_s, sel=sel_s), env=env_of(cfg, case), cwd=SI)
            sp = os.path.join(data_s, "gen_stat", "%s_N%04d.json" % (case, rung))
            st = json.load(open(sp)) if os.path.isfile(sp) else dict(why="no gen_stat (the task died before writing it)")
            res["tasks"].append(dict(case=case, rung=rung, rc=rc, stat=st))
            peak = max(peak, st.get("peak_bytes") or 0)
            for c, v in (st.get("steps_by_class") or {}).items():
                labelled[c] = labelled.get(c, 0) + int(v.get("wanted", 0)) - int(v.get("failed", 0))
            ok = ok and rc == 0  # rc of v2_stageb gen (its own codes), allow-listed in test_rc_accept
        res["labelled_by_class"] = labelled
        ok = ok and all(labelled.get(c, 0) >= 1 for c in B.SMOKE_CLASSES)
        return (0 if ok else 5), dict(res, peak_bytes=peak)
    if p == "B_gen":
        return pack(a, cfg, data0), {}
    if p == "B_index":
        chk = B.index(cfg, os.path.join(a.run, "sel"), data0)
        os.makedirs(a.out_dl, exist_ok=True)
        B.audit(data0, os.path.join(a.out_dl, "precision_audit.csv"))
        return (0 if chk["ok"] else 6), chk
    if p == "B_fdspot":                                  # main 23 Nov: spot-check the pre-23dadc16 FD residuals
        import csv as _csv
        rows = list(_csv.DictReader(open(os.path.join(data0, "record_index.csv"), newline="")))
        old = sorted({(r["case"], int(r["rung"])) for r in rows if r.get("fd_map_residual_source") == B.FD_SRC_OLD})
        res, bad = dict(old_tasks=old, spot={}), []
        for case in sorted({c for c, _ in old}):
            cmd = [PY, "-B", os.path.join(CODE, "v2_stageb.py"), "fdspot", "--config", a.config, "--data", data0,
                   "--case", case]
            subprocess.call(cmd, cwd=SI, env=env_of(cfg, case))
            sp = os.path.join(data0, "fdspot", "%s.json" % case)
            r = json.load(open(sp)) if os.path.isfile(sp) else dict(bad=["no result"])
            res["spot"][case] = r
            bad += r.get("bad") or []
        if bad:                                          # regenerate the pre-23dadc16 tasks, then re-index
            for c, rg in old:
                sp = os.path.join(data0, "gen_stat", "%s_N%04d.json" % (c, rg))
                st = json.load(open(sp))
                st["regen_fd_spot"] = True
                json.dump(st, open(sp, "w"), indent=1)
            rc = pack(a, cfg, data0)
            chk = B.index(cfg, os.path.join(a.run, "sel"), data0)
            res.update(regenerated=old, rc_regen=rc, index_ok=chk["ok"])
            return (0 if rc == 0 and chk["ok"] else 5), res
        return 0, res
    if p.startswith("C"):
        r = int(p[1:])
        out = os.path.join(a.run, "train_r%d" % r)
        droot = a.data_from or a.run                     # arms B-E: arm A's stage-B records (read only)
        datas = [os.path.join(droot, "data_r%d" % i) for i in range(r + 1)]
        base = [PY, "-B", os.path.join(CODE, "v2_train.py")]
        if not os.path.exists(os.path.join(out, "plan.json")):
            rc = subprocess.call(base + ["prep", "--config", a.config, "--out", out, "--data"] + datas +
                                 ["--round", str(r), "--arm", a.arm, "--epochs", str(epochs_of(a, r)), "--K", str(a.K)],
                                 cwd=SI)
            if rc:
                return rc, dict(why="prep")
        plan = json.load(open(os.path.join(out, "plan.json")))
        ngpu = int(os.environ.get("V2_NGPU", "1"))          # workers round-robin over the job's cards (one job)
        ps = [subprocess.Popen(base + ["worker", "--config", a.config, "--out", out, "--wid", str(w)], cwd=SI,
                               env=dict(env_of(cfg, plan["workers"][w]["case"]),
                                        **({"CUDA_VISIBLE_DEVICES": str(w % ngpu)} if ngpu > 1 else {})),
                               stdout=open(os.path.join(out, "worker_%d.log" % w), "a"), stderr=subprocess.STDOUT)
              for w in range(plan["nw"])]
        rcs = [p_.wait() for p_ in ps]
        return (0 if not any(rcs) else 5), dict(rcs=rcs, ckpt=last_ckpt(a.run, r))
    if p.startswith("L"):
        r = int(p[1:])
        cn = json.load(open(a.cn_json))
        cn = {k: v["cn_over_cp"] for k, v in cn.items()}
        data = os.path.join(a.run, "data_r%d" % r)
        rc = pack(a, cfg, data, r, last_ckpt(a.run, r - 1), cn, "L%d" % r)
        chk = B.index(cfg, os.path.join(a.run, "sel"), data)
        return rc, dict(index=chk)
    if p in ("D", "D0"):
        nets = os.path.join(a.run, "nets_%s.txt" % p)
        d = os.path.join(a.run, "train_r%d" % (2 if p == "D" else 0), "ckpt")
        with open(nets, "w") as fh:
            fh.write("\n".join(os.path.join(d, x) for x in sorted(os.listdir(d))) + "\n")
        rc = subprocess.call([PY, "-B", os.path.join(CODE, "v2_eval.py"), "all", "--config", a.config, "--hl",
                              os.path.join(a.run, "HL"), "--phase", "D", "--nets", nets, "--cn-json", a.cn_json,
                              "--arm", a.arm], cwd=SI)
        return rc, {}
    raise KeyError(p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=PHASES + ("D0", "all", "arm", "arms"))
    ap.add_argument("--arms", default="E,C,D,B", help="main D26 priority after arm A")
    ap.add_argument("--data-from", default=None, help="arms B-E: arm A's RUN (its data_r0, read only)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--census", required=True)
    ap.add_argument("--cn-json", required=True)
    ap.add_argument("--out-dl", default=None)
    ap.add_argument("--arm", default="A")
    ap.add_argument("--epochs", default="2,1,1", help="epochs per round r0,r1,r2 (one number = every round)")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--until", default="D")
    a = ap.parse_args(argv)
    a.out_dl = a.out_dl or os.path.join(a.run, "deliver")
    import hashlib
    raw = open(a.config, "rb").read()
    cfg = json.loads(raw.decode())
    cfg["_path"], cfg["_sha256"] = a.config, hashlib.sha256(raw).hexdigest()   # job 30127393: extra_tables needs _path
    if a.phase == "arms":                                # main D26: arms in priority order, ONE packed job, sequential
        if not a.data_from:
            raise SystemExit("REFUSED: 'arms' needs --data-from <arm A RUN>")
        if not os.path.exists(os.path.join(a.data_from, "done", "B_index.json")):
            raise SystemExit("REFUSED: arm A's stage B is not indexed yet (%s)" % a.data_from)
        base = a.run
        for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
            a.arm, a.run = arm, os.path.join(base, "arm_" + arm)
            os.makedirs(os.path.join(a.run, "log"), exist_ok=True)
            for p in ARM_PHASES:
                if done(a.run, p):
                    continue
                say("arm %s %s: start" % (arm, p))
                rc, rec = phase(a, cfg, p)
                if rc:
                    say("arm %s %s rc %s: arm stopped, next arm (%s)" % (arm, p, rc, json.dumps(rec, default=str)[:300]))
                    break
                mark(a.run, p, rec)
        return 0
    if a.phase == "arm":
        if a.arm == "A" or not a.data_from:
            raise SystemExit("REFUSED: 'arm' runs arms B-E on arm A's records: --arm B..E --data-from <arm A RUN>")
        todo = ARM_PHASES
    else:
        todo = PHASES[:PHASES.index(a.until) + 1] if a.phase == "all" else (a.phase,)
    for p in todo:
        if done(a.run, p):
            say("%s: done (resumed)" % p)
            continue
        say("%s: start" % p)
        rc, rec = phase(a, cfg, p)
        if rc:
            say("%s rc %s: STOP (no later phase started) %s" % (p, rc, json.dumps(rec, default=str)[:500]))
            return rc
        mark(a.run, p, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
