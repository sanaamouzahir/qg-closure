"""truth_campaign.py -- the WHOLE truth campaign (TRUTH_RUNS_SPEC.md sections C, D, E) as lanes inside ONE job.

Lanes (one GPU each; every task = one `truth_run.py run` process, CUDA_VISIBLE_DEVICES pinned, memory fraction set):
  GPU 0: KH 256^3 (dt), then KH 256^3 dt/2 over the first 10 %                               (critical path)
  GPU 1: TGV 256^3, then TGV 256^3 dt/2 10 %;  beside it: E1 128^3 (Re 1600, 11 716 steps)
  GPU 2: TGC 256^3, then TGC 256^3 dt/2 10 %;  beside it: E2 128^3 (P2)
  GPU 3: every 64^3 and 128^3 task, up to POOL_K at once, P1 first, longest first
  (3 GPUs: the GPU-3 pool shares GPU 1, the E2 side task moves to GPU 0.)
Skips: a task with truth_done.json (complete, or its partial window reached) and a guard-stopped one (grid_study exits 3
on guard_stopped.json).  A requeue / manual resubmission continues every unfinished task from its checkpoint.
Per-task logs: OUT/logs/<task>.log, APPENDED, with a header line per start (job, restart count, host, GPU).
After the lanes: check_outputs (grid-study checks) and truth_manifest checks on every run, postprocess per production
flow, truth_predictions per run.  Nothing judges; every return code is printed.

    python -B truth_campaign.py run  --out OUT [--ngpu 4] [--priorities P1,P2,P3]
    python -B truth_campaign.py dry  --out OUT [--ngpu 4] [...]   (no jax, no GPU: inputs verified, lanes, estimates)
    python -B truth_campaign.py plan --out OUT [--priorities ...] (no jax: every task's schedule as 'run' builds it; dry
                                                                   calls it in a fresh process)
"""
import argparse
import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

POOL_K = 6
FRAC_256 = 0.70           # 256^3 process (measured 59.4 GB H100 peak + recorders ~6 GB) beside one 128^3 side task
FRAC_SIDE128 = 0.12       # 17 GB (measured 7.3 GB H200 peak at 128^3, grid study only)
FRAC_POOL = {64: 0.03, 128: 0.12}
# step seconds on one H200, WITH the recorders (estimate: grid-study step x 1.4; 256^3 from the H100 probe 2.93 s)
STEP_S = {64: 0.17, 128: 0.45, 256: 2.9}
SETUP_S = {64: 60, 128: 180, 256: 540}
TESTED_SHAS = {   # the reused-tree modules the toy tests ran against (sha256 prefix, 16)
    "integrators/baseline/ark3.py": "8f581a2c61d32abb", "integrators/tools/ledger3d.py": "697545d261730c4f",
    "integrators/rhs/jaxfluids_heat.py": "39506d105a4c66e4"}
# Layout 'single' (Sanaa 12 Nov: ONE job per GPU): every task on ONE GPU (H200 141 GB).  The 256^3 runs go one at a time
# (two do not fit: 2 x (59.4 measured + recorders) > 85 %), longest first; beside them a memory-budgeted pool of every
# 64^3 / 128^3 task (P1 first, longest first), at most SINGLE_K at once, the sum of the caps <= SINGLE_BUDGET.
# Caps (XLA_PYTHON_CLIENT_MEM_FRACTION of 141 GB): 256^3 0.60 = 84.6 GB (59.4 GB H100 peak + recorders); 128^3 0.07 =
# 9.9 GB (6.7-7.3 GB measured); 64^3 0.02 = 2.8 GB (0.83-0.85 GB measured, recorders included at 64^3 in the smoke).
# Selected by --layout single or GS_LAYOUT=single; the default 'lanes' is the 4-GPU layout above, unchanged.
SINGLE_FRAC = {64: 0.02, 128: 0.07, 256: 0.60}
SINGLE_BUDGET = 0.85
SINGLE_K = 6


def say(msg):
    print("[campaign %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def tasks(priorities, cases_dir=None):
    import grid_study as gs
    import truth_cases as TC
    import truth_run as TR
    # E runs (TRUTH_RUNS_SPEC section E): their case definitions live in truth_cases (TC.E_CASES), NOT in gs.CASES; they
    # are registered here (written under cases_dir = OUT/_truth_cases, the dir truth_run.py uses) before any schedule.
    # 12 Nov crash 28776494: 'run' called tasks() without this and died on KeyError 'E1'; 'dry' had registered them first.
    if cases_dir is not None:
        need = sorted(set(r["case"] for r in TC.campaign(priorities) if r["case"] in TC.E_CASES and r["case"] not in gs.CASES))
        if need:
            TC.register(gs, cases_dir, names=need)
    out = []
    for r in TC.campaign(priorities):
        fam = TC.family(r["case"])
        sch = TR.make_truth_schedule(gs, gs.schedule, r["case"], fam)(r["case"], r["N"], r["dtx"])
        n = sch["n_total"] if r["frac"] == 1.0 else int(round(r["frac"] * sch["n_total"]))
        est = SETUP_S[r["N"]] + n * STEP_S[r["N"]] * (1.0 if r["integrator"] == "ark3" else 3.0)
        out.append(dict(r, n_steps=n, est_s=est))
    return out


def lanes(ts, ngpu):
    big = {"KH": 0, "TGV": 1, "TGC": 2}
    L = {g: dict(big=[], side=[], pool=[]) for g in range(ngpu)}
    pool_gpu = 3 if ngpu >= 4 else 1
    for t in ts:
        if t["N"] >= 256:
            L[big.get(t["case"], 0) % ngpu]["big"].append(t)
        elif t["case"] == "E1" and t["N"] == 128:
            L[1 % ngpu]["side"].append(t)
        elif t["case"] == "E2" and t["N"] == 128:
            L[(2 if ngpu >= 4 else 0) % ngpu]["side"].append(t)
        else:
            L[pool_gpu % ngpu]["pool"].append(t)
    for g in L:
        L[g]["big"].sort(key=lambda t: (t["frac"] != 1.0,))                  # full run first, then the dt/2 window
        L[g]["pool"].sort(key=lambda t: (t["tag"], -t["est_s"]))           # P1 first, longest first
    return L


def est_lane(l):
    big = sum(t["est_s"] for t in l["big"])
    side = sum(t["est_s"] for t in l["side"])
    pool = sum(t["est_s"] for t in l["pool"]) / (POOL_K / 2.0)            # packed: ~K/2 x throughput (smoke: 1.5x at 3)
    share = 1.3 if (l["big"] and (l["side"] or l["pool"])) else 1.0       # GPU sharing slows each process
    return max(big * share, side * share, pool * share)


def single_plan(ts):
    """layout 'single': (256^3 chain longest first, small pool P1 first + longest first)"""
    big = sorted([t for t in ts if t["N"] >= 256], key=lambda t: -t["est_s"])
    small = sorted([t for t in ts if t["N"] < 256], key=lambda t: (t["tag"], -t["est_s"]))
    return big, small


def est_single(big, small):
    chain = sum(t["est_s"] for t in big)
    pool = sum(t["est_s"] for t in small) / (SINGLE_K / 2.0)
    share = 1.3 if (big and small) else 1.0
    return max(chain * share, pool * share), chain, pool


def run_single(py, out, logs, ts, rcs, gpu=0):
    """one GPU: the 256^3 chain in one thread, the small pool in SINGLE_K workers under the memory budget"""
    big, small = single_plan(ts)
    cv = threading.Condition()
    used = [SINGLE_FRAC[256] if big else 0.0]                 # the chain's cap is reserved until the chain ends
    todo = list(small)

    def chain():
        for t in big:
            rcs[t["name"]] = launch(py, out, t, gpu, SINGLE_FRAC[256], logs)
        with cv:
            used[0] -= SINGLE_FRAC[256] if big else 0.0
            cv.notify_all()

    def worker():
        while True:
            with cv:
                while True:
                    if not todo:
                        return
                    pick = next((t for t in todo if used[0] + SINGLE_FRAC[t["N"]] <= SINGLE_BUDGET + 1e-9), None)
                    if pick is not None:
                        todo.remove(pick)
                        used[0] += SINGLE_FRAC[pick["N"]]
                        break
                    cv.wait()
            try:
                rcs[pick["name"]] = launch(py, out, pick, gpu, SINGLE_FRAC[pick["N"]], logs)
            finally:
                with cv:
                    used[0] -= SINGLE_FRAC[pick["N"]]
                    cv.notify_all()
    ths = [threading.Thread(target=chain)] + [threading.Thread(target=worker) for _ in range(SINGLE_K)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()


def run_dir_of(out, name):
    w = os.path.join(out, name + ".where.json")
    return json.load(open(w))["dir"] if os.path.exists(w) else os.path.join(out, name)


def state(out, t):
    d = run_dir_of(out, t["name"])
    if os.path.exists(os.path.join(d, "truth_done.json")):
        return "done"
    if os.path.exists(os.path.join(d, "guard_stopped.json")):
        return "guard"
    return "todo"


def launch(py, out, t, gpu, frac, logs):
    st = state(out, t)
    if st != "todo":
        say("skip (%s) %s" % (st, t["name"]))
        return 0 if st == "done" else 3
    cmd = [py, "-B", os.path.join(HERE, "truth_run.py"), "run", "--case", t["case"], "--N", str(t["N"]), "--out", out,
           "--dt-factor", repr(t["dtx"]), "--frac", repr(t["frac"]), "--integrator", t["integrator"]]
    if t["integrator"] == "rk3":
        cmd += ["--rk3-substeps", "0"]
    if t["solve_tol"] is not None:
        cmd += ["--solve-tol", repr(t["solve_tol"])]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_MEM_FRACTION=repr(frac))
    lg = os.path.join(logs, t["name"] + ".log")
    with open(lg, "a") as fh:
        fh.write("===== %s start: job %s restart %s host %s GPU %d frac %g\n%s\n" % (
            time.strftime("%Y-%m-%d %H:%M:%S"), os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_RESTART_COUNT", "0"),
            os.uname().nodename if hasattr(os, "uname") else "?", gpu, frac, " ".join(cmd)))
        fh.flush()
        say("start %s on GPU %d (frac %g, est %.0f s)" % (t["name"], gpu, frac, t["est_s"]))
        t0 = time.time()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    say("end   %s rc %d (%.0f s)" % (t["name"], rc, time.time() - t0))
    return rc


def run(a):
    py = a.python or sys.executable
    out = a.out
    logs = os.path.join(out, "logs")
    os.makedirs(logs, exist_ok=True)
    ts = tasks(tuple(a.priorities.split(",")), cases_dir=os.path.join(out, "_truth_cases"))
    if a.layout == "single":
        rcs = {}
        say("layout single: one GPU, 256^3 chain + memory-budgeted pool (budget %g)" % SINGLE_BUDGET)
        run_single(py, out, logs, ts, rcs)
        say("all lanes ended")
        for n, rc in sorted(rcs.items()):
            say("rc %-40s %d" % (n, rc))
        finish(py, out, ts)
        return campaign_rc(ts, rcs)
    L = lanes(ts, a.ngpu)
    rcs = {}
    threads = []

    def seq(gpu, items, frac_of):
        for t in items:
            rcs[t["name"]] = launch(py, out, t, gpu, frac_of(t), logs)

    def pool(gpu, items):
        q = queue.Queue()
        for t in items:
            q.put(t)

        def worker():
            while True:
                try:
                    t = q.get_nowait()
                except queue.Empty:
                    return
                rcs[t["name"]] = launch(py, out, t, gpu, FRAC_POOL[t["N"]], logs)
        ws = [threading.Thread(target=worker) for _ in range(POOL_K)]
        for w in ws:
            w.start()
        for w in ws:
            w.join()
    for g, l in L.items():
        alone = not (l["side"] or l["pool"])
        threads.append(threading.Thread(target=seq, args=(g, l["big"], lambda t, al=alone: 0.90 if al else FRAC_256)))
        threads.append(threading.Thread(target=seq, args=(g, l["side"], lambda t: FRAC_SIDE128)))
        threads.append(threading.Thread(target=pool, args=(g, l["pool"])))
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    say("all lanes ended")
    for n, rc in sorted(rcs.items()):
        say("rc %-40s %d" % (n, rc))
    finish(py, out, ts)
    return campaign_rc(ts, rcs)


def campaign_rc(ts, rcs):
    """job exit code: 0 when every task ended 0 (done) or 3 (guard-stopped, a recorded outcome); else 5, failures listed"""
    bad = [(t["name"], rcs.get(t["name"])) for t in ts if rcs.get(t["name"]) not in (0, 3)]
    for n, rc in bad:
        say("FAILED task %s rc %s" % (n, "never launched" if rc is None else rc))
    say("campaign rc %d (%d of %d tasks failed)" % (5 if bad else 0, len(bad), len(ts)))
    return 5 if bad else 0


def plan(a):
    """every task's schedule, built exactly as 'run' builds it (tasks() with the E registration), one line per task;
    exit 1 if any task's schedule cannot be built.  'dry' runs this in a FRESH process, so nothing dry registered
    earlier in its own process can hide a missing case (the 12 Nov crash)."""
    import grid_study as gs
    import truth_cases as TC
    import truth_run as TR
    pr = tuple(a.priorities.split(","))
    fails = []
    try:
        ts = tasks(pr, cases_dir=os.path.join(a.out, "_truth_cases"))
    except Exception as e:                                                      # noqa: BLE001 (reported, exit 1)
        ts = None
        fails.append("tasks() (the run path): %s: %s" % (type(e).__name__, e))
    want = TC.campaign(pr)
    print("== PLAN: %d tasks; schedule of every task (as 'run' builds it)" % len(want))
    print("   %-30s %-4s %4s %5s %4s %6s %10s %6s %10s %7s %7s %7s %5s %9s" % (
        "task", "case", "N", "dtx", "frac", "n_spin", "dt_spin", "n_win", "dt_win", "n_total", "n_steps", "samples",
        "full", "t_end"))
    for r in want:
        try:
            sch = TR.make_truth_schedule(gs, gs.schedule, r["case"], TC.family(r["case"]))(r["case"], r["N"], r["dtx"])
            n = sch["n_total"] if r["frac"] == 1.0 else int(round(r["frac"] * sch["n_total"]))
            print("   %-30s %-4s %4d %5g %4g %6d %10.4g %6d %10.4g %7d %7d %7d %5d %9.5g" % (
                r["name"], r["case"], r["N"], r["dtx"], r["frac"], sch["n_spin"], sch["dt_spin"], sch["n_win"],
                sch["dt_win"], sch["n_total"], n, len([k for k in sch["samples"] if k <= n]),
                len([k for k in sch["full_fields"].values() if k <= n]), gs.time_of(sch, n)))
        except Exception as e:                                                  # noqa: BLE001
            fails.append("%s: %s: %s" % (r["name"], type(e).__name__, e))
    if ts is not None and len(ts) != len(want):
        fails.append("tasks() gave %d tasks, campaign() lists %d" % (len(ts), len(want)))
    for m in fails:
        print("PLAN FAIL: " + m)
    print("PLAN %s: %d of %d task schedules built" % ("PASS" if not fails else "FAIL", len(want) - len(
        [m for m in fails if not m.startswith("tasks()")]), len(want)))
    return 0 if not fails else 1


def finish(py, out, ts):
    """checks + postprocess + predictions; every return code printed, nothing decides"""
    dirs = [run_dir_of(out, t["name"]) for t in ts if os.path.exists(os.path.join(run_dir_of(out, t["name"]),
                                                                                   "result.json"))]
    if dirs:
        say("check_outputs rc %d" % subprocess.call([py, "-B", os.path.join(HERE, "check_outputs.py")] + dirs))
        say("truth_manifest rc %d" % subprocess.call([py, "-B", os.path.join(HERE, "truth_manifest.py")] + dirs))
    post = os.path.join(os.path.dirname(out.rstrip("/")), "post_truth")
    for c in ("TGV", "TGC", "KH"):
        say("postprocess %s rc %d" % (c, subprocess.call([py, "-B", os.path.join(HERE, "postprocess.py"), "--root", out,
                                                          "--case", c, "--out", post, "--no-png"])))
    for d in dirs:
        say("predictions %s rc %d" % (os.path.basename(d), subprocess.call(
            [py, "-B", os.path.join(HERE, "truth_predictions.py"), "--run", d, "--out", d])))


def _sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()[:16]


def dry(a):
    """no jax, no GPU: every input verified, the lanes and the estimates printed; exit 1 on any missing input"""
    import grid_study as gs
    import truth_cases as TC
    bad = []
    ok = lambda c, m: c or bad.append(m)                                        # noqa: E731
    py = a.python or sys.executable
    ok(os.path.exists(py), "python %s missing" % py)
    tree = os.environ.get("GS_TREE", "")
    for rel, sha in TESTED_SHAS.items():
        p = os.path.join(tree, rel)
        ok(os.path.exists(p) and _sha16(p) == sha, "reused module %s missing or sha != tested %s" % (p, sha))
    for c in ("TGV", "TGC", "KH"):
        d = gs.CASES[c]
        ok(os.path.exists(os.path.join(d["dir"], d["case"])), "case file missing: %s" % d["dir"])
        ok(os.path.exists(os.path.join(d["dir"], "numerical_setup.json")), "numerical_setup missing: %s" % d["dir"])
    for f in ("grid_study.py", "truth_run.py", "truth_cases.py", "truth_manifest.py", "rec_steps.py", "rec_fields.py",
              "check_outputs.py", "postprocess.py", "truth_predictions.py"):
        ok(os.path.exists(os.path.join(HERE, f)), "code file missing: %s" % f)
    man = os.path.join(HERE, "DEPLOY_MANIFEST.sha256")
    if os.path.exists(man):
        for line in open(man):
            sha, name = line.split()
            ok(os.path.exists(os.path.join(HERE, name)) and hashlib.sha256(open(os.path.join(HERE, name), "rb").read()
                                                                         ).hexdigest() == sha, "deploy sha mismatch %s" % name)
    else:
        bad.append("no DEPLOY_MANIFEST.sha256 beside the code")
    sroot = os.environ.get("GS_STORED_START_ROOT", "/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work")
    for sub in ("run_ltj2/reference_start/TGVL_64", "run_ltj2/reference_start/KHr_64", "run_ltj1t/reference_start/TGC_64"):
        ok(os.path.exists(os.path.join(sroot, sub, "h4_000000.npy")), "stored start missing: %s" % sub)
    rows = TC.verify_params(gs)
    mism = [r for r in rows if r["status"] == "MISMATCH"]
    # every task's schedule, built by the RUN path in a fresh process (no registration from this process can mask it)
    prc = subprocess.call([sys.executable, "-B", os.path.join(HERE, "truth_campaign.py"), "plan", "--out", a.out,
                           "--priorities", a.priorities])
    sys.stdout.flush()
    ok(prc == 0, "plan (every task's schedule via the run path, fresh process) rc %d" % prc)
    TC.register(gs, os.path.join(a.out, "_dry_cases"))
    for n in TC.E_CASES:
        ok(os.path.exists(os.path.join(gs.CASES[n]["dir"], "case.json")), "E case %s not generated" % n)
    ts = tasks(tuple(a.priorities.split(",")))
    L = lanes(ts, a.ngpu)
    tot_disk = 0.0
    for t in ts:
        N = t["N"]
        n4 = 5 if N >= 256 else 24
        st = 5 * N ** 3 * 8 / 1e9
        tot_disk += n4 * st + 2 * st + (20 * (5 * 128 ** 3 * 8 + 5 * 64 ** 3 * 8) / 1e9 if N >= 256 else 0)
        tot_disk += 160 * 4 * 10 * N * N * 4 / 1e9 * 2                     # float32 slices, + the checkpoint copy
    try:
        sv = os.statvfs(os.path.dirname(a.out.rstrip("/")) or "/")
        free = sv.f_bavail * sv.f_frsize / 1e9
    except (AttributeError, OSError):
        free = float("nan")
    ok(not (free == free) or free > 1.3 * tot_disk, "disk: %.0f GB free < 1.3 x the %.0f GB estimate" % (free, tot_disk))
    print("== section A: %d MISMATCH rows (reported, not fatal):" % len(mism))
    for r in mism:
        print("   %s %s spec %s config %.4g" % (r["quantity"], r["case"], r["spec"], r["config"]))
    print("== %d tasks (%s); disk estimate %.0f GB, free %.0f GB" % (len(ts), a.priorities, tot_disk, free))
    for g, l in L.items():
        print("GPU %d  est %.2f h" % (g, est_lane(l) / 3600.0))
        for k in ("big", "side", "pool"):
            for t in l[k]:
                print("   %-5s %-32s %s %6d steps  est %6.0f s  %s" % (k, t["name"], t["tag"], t["n_steps"], t["est_s"],
                                                                      state(a.out, t)))
    print("== expected wall (critical lane): %.2f h" % (max(est_lane(l) for l in L.values()) / 3600.0))
    if a.layout == "single":
        big, small = single_plan(ts)
        w, ch, pl = est_single(big, small)
        print("== LAYOUT single (this is what 'run' will do; the lanes above are NOT used): one GPU, budget %g, "
              "caps %s, pool K %d" % (SINGLE_BUDGET, SINGLE_FRAC, SINGLE_K))
        for t in big:
            print("   chain %-32s %s %6d steps  est %6.0f s  cap %.2f  %s" % (t["name"], t["tag"], t["n_steps"], t["est_s"],
                                                                         SINGLE_FRAC[256], state(a.out, t)))
        for t in small:
            print("   pool  %-32s %s %6d steps  est %6.0f s  cap %.2f  %s" % (t["name"], t["tag"], t["n_steps"], t["est_s"],
                                                                         SINGLE_FRAC[t["N"]], state(a.out, t)))
        print("== single: chain %.2f h, pool %.2f h packed, expected wall %.2f h (x1.3 sharing)" % (
            ch / 3600.0, pl / 3600.0, w / 3600.0))
    for m in bad:
        print("DRY FAIL: " + m)
    print("DRY %s" % ("PASS" if not bad else "FAIL"))
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "dry", "plan"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ngpu", type=int, default=4)
    ap.add_argument("--priorities", default="P1,P2,P3")
    ap.add_argument("--python", default=None)
    ap.add_argument("--layout", choices=("lanes", "single"), default=os.environ.get("GS_LAYOUT", "lanes"))
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    return dry(a) if a.cmd == "dry" else run(a)


if __name__ == "__main__":
    sys.exit(main())
