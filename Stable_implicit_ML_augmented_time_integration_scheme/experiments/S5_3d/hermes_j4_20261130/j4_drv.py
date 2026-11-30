"""j4_drv.py -- J4 drivers' shared pieces (J4a, J4b): child processes, the stop signal, CUDA MPS (M4), F1 profile,
smoke trainings with their start identities, F2 / F3 / F4, M2 scaling and M3 process count, the training queue in tier
order.  No jax in the drivers."""
import os
import shutil
import signal
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_model as M  # noqa: E402

PY = sys.executable
CARD_BYTES_DEFAULT = 46e9
BENCH_N = (1, 2, 4, 8, 12, 16)
BENCH_S = 60.0
MEM_HEADROOM = 1.2            # M1: measured peak times 1.2
CARD_USE = 0.92
F2_SHARE = 0.30
STOP = {"flag": False}


def say(tag, m):
    JC.say(tag, m)


def on_term(sig, frm):
    STOP["flag"] = True


def install_signals():
    for s in (signal.SIGTERM, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(s, on_term)


def run_log(cmd, log, env=None):
    with open(log, "a") as fh:
        fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
        fh.flush()
        return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)


def spawn(cmd, log, env=None):
    fh = open(log, "a")
    fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
    fh.flush()
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env), fh


def wait_all(procs, poll=5):
    """procs: {key: (Popen, fh)} -> {key: rc}; on the stop signal the children get SIGTERM (they checkpoint)"""
    rcs, sent = {}, False
    while procs:
        for k in list(procs):
            rc = procs[k][0].poll()
            if rc is not None:
                procs[k][1].close()
                rcs[k] = rc
                del procs[k]
        if STOP["flag"] and not sent:
            for pr, _ in procs.values():
                try:
                    pr.send_signal(signal.SIGTERM)
                except OSError:
                    pass
            sent = True
        if procs:
            time.sleep(poll)
    return rcs


def ncpu():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def card():
    """(total bytes, used bytes, utilisation %) of the card, or (default, None, None)"""
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], timeout=30).decode().strip().splitlines()[0]
        t, u, g = (float(x) for x in o.split(","))
        return t * 1024 * 1024, u * 1024 * 1024, g
    except Exception:  # noqa: BLE001
        return CARD_BYTES_DEFAULT, None, None


# ------------------------------------------------------------------------------------------------ M4: CUDA MPS
def mps_start(J, tag):
    """use the CUDA multi-process service if the node offers it (nvidia-cuda-mps-control) and a jax probe runs under it;
    the outcome is recorded (done/m4_<segment>.json) either way"""
    seg = "%s_%s" % (os.environ.get("SLURM_JOB_ID", "x"), os.environ.get("SLURM_RESTART_COUNT", "0"))
    rec = dict(segment=seg, offered=False, used=False, why="")
    exe = shutil.which("nvidia-cuda-mps-control")
    if os.environ.get("J4_NO_MPS") == "1":
        rec["why"] = "switched off (J4_NO_MPS=1)"
    elif exe is None:
        rec["why"] = "nvidia-cuda-mps-control is not on this node's PATH"
    else:
        rec["offered"] = True
        base = os.path.join(os.environ.get("TMPDIR") or "/tmp", "j4mps_%s" % seg)
        os.makedirs(os.path.join(base, "pipe"), exist_ok=True)
        os.makedirs(os.path.join(base, "log"), exist_ok=True)
        env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=os.path.join(base, "pipe"), CUDA_MPS_LOG_DIRECTORY=os.path.join(
            base, "log"))
        try:
            rc = subprocess.call([exe, "-d"], env=env, timeout=60)
            probe = subprocess.call([PY, "-c", "import jax, jax.numpy as jnp; x = jnp.ones((64, 64)); "
                                     "print(float((x @ x).sum()), jax.devices()[0])"], env=env, timeout=600,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if rc == 0 else 1
            if rc == 0 and probe == 0:
                os.environ.update(CUDA_MPS_PIPE_DIRECTORY=env["CUDA_MPS_PIPE_DIRECTORY"],
                                  CUDA_MPS_LOG_DIRECTORY=env["CUDA_MPS_LOG_DIRECTORY"])
                rec.update(used=True, why="daemon started, jax probe ran under it", dir=base)
                with open(os.path.join(J, "done", "mps_dir.txt"), "w") as fh:
                    fh.write(env["CUDA_MPS_PIPE_DIRECTORY"] + "\n")
            else:
                subprocess.run([exe], input=b"quit\n", env=env, timeout=60)
                rec["why"] = "offered, but %s: not used" % ("the daemon did not start (rc %s)" % rc if rc else
                                                             "the jax probe failed under it")
        except Exception as ex:  # noqa: BLE001
            rec["why"] = "offered, but raised %s: %s: not used" % (type(ex).__name__, str(ex)[:200])
    JC.wjson(os.path.join(J, "done", "m4_%s.json" % seg), rec)
    say(tag, "M4 CUDA MPS: %s (%s)" % ("USED" if rec["used"] else "not used", rec["why"]))
    return rec


def mps_stop():
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY") and shutil.which("nvidia-cuda-mps-control"):
        try:
            subprocess.run(["nvidia-cuda-mps-control"], input=b"quit\n", timeout=60)
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------------------------------------ trainer commands
def train_cmd(name, out, src, cf=None, shm=None, extra=()):
    cmd = [PY, "-B", os.path.join(CODE, "j4_train.py"), "--out", out, "--training", name]
    for s in src:
        cmd += ["--src", s]
    if cf and M.TRAININGS[name]["net"] == "LIN+N2" or (cf and M.TRAININGS[name]["scale"] == "rms"):
        cmd += ["--cf", cf]
    if shm:
        cmd += ["--shm", shm]
    return cmd + list(extra)


def f1(J, tag, src, cf, names=("A-T0", "B_s0")):
    """F1 (A2): the parts of one step for one N2 and one LIN+N2 training, each ALONE on the card -> report/f1_shares.*"""
    rows, res = [], {}
    for nm in names:
        out = os.path.join(J, "smoke", "f1")
        rc = run_log(train_cmd(nm, out, src, cf, extra=["--profile", "20"]), os.path.join(J, "log", "f1_%s.log" % nm))
        r = JC.rjson(os.path.join(out, nm, "f1.json"))
        if rc != 0 or not r:
            say(tag, "F1 %s FAILED rc %s" % (nm, rc))
            return None
        res[nm] = r
        for k, v in r["seconds_per_step"].items():
            rows.append(dict(training=nm, net=r["net"], part=k, seconds_per_step=v, share=r["shares"][k],
                             total_s_per_step=r["total_s_per_step"], store=r["store"], note=r["note"] if k == "stencil" else ""))
    os.makedirs(os.path.join(J, "report"), exist_ok=True)
    JC.write_csv(os.path.join(J, "report", "f1_shares.csv"), rows)
    JC.wjson(os.path.join(J, "report", "f1_shares.json"), res)
    say(tag, "F1 written: %s" % {n: {k: round(v, 3) for k, v in r["shares"].items()} for n, r in res.items()})
    return res


def f2_needed(f1res):
    """A2 F2: reading + moving the records is more than 30 % of the step (either training)"""
    return any(r["shares"]["read"] + r["shares"]["to_device"] > F2_SHARE for r in f1res.values())


def smoke_trainings(J, tag, names, src, cf, par=6):
    """20 steps + one validation of every training, `par` at a time; start identities: N2 alone gives r = 1 exactly
    (1e-6); LIN+N2 at the start gives its closed-form fit's r on the same records (2e-4).  -> (ok, peaks, problems)"""
    sm = os.path.join(J, "smoke", "train")
    vr = os.path.join(cf, "rec", "LIN5.csv")
    todo, peaks, bad = list(names), {}, []
    while todo and not STOP["flag"]:
        wave, todo = todo[:par], todo[par:]
        procs = {n: spawn(train_cmd(n, sm, src, cf, extra=["--steps", "20", "--val-every", "20", "--val-max", "16",
                                                            "--smoke"] + (["--val-rids", vr] if os.path.exists(vr) else [])),
                          os.path.join(J, "log", "smoke_%s.log" % n)) for n in wave}
        for n, rc in wait_all(procs).items():
            s = JC.rjson(os.path.join(sm, n, "smoke.json"))
            iv = JC.rjson(os.path.join(sm, n, "init_val.json"))
            if rc != 0 or not s or len(s.get("losses") or []) != 20 or not all(abs(x) < 1e30 for x in s["losses"]):
                bad.append("%s: rc %s, smoke.json %s" % (n, rc, "missing" if not s else "losses not 20 finite"))
                continue
            peaks[n] = s.get("peak_device_bytes") or 0
            cfg = M.TRAININGS[n]
            if iv and iv["n"]:
                if cfg["net"] == "N2":
                    d = max(abs(x - 1.0) for x in iv["r"])
                    if d > 1e-6:
                        bad.append("%s: N2 alone at the start gives r != 1 (max dev %.2e)" % (n, d))
                else:
                    p = os.path.join(cf, "rec", "%s.csv" % cfg["wkey"])
                    lr = {r["rid"]: r["r"] for r in JC.read_recs(p)} if os.path.exists(p) else {}
                    dv = [abs(x - lr[i]) for x, i in zip(iv["r"], iv["rids"]) if i in lr]
                    if dv and max(dv) > 2e-4:
                        bad.append("%s: LIN+N2 at the start vs the fit %s: max dev %.2e" % (n, cfg["wkey"], max(dv)))
                    say(tag, "smoke %s: start identity on %d records, max dev %s" % (n, len(dv), ("%.2e" % max(dv)) if dv else
                                                                                   "n/a"))
            say(tag, "smoke %s: rc %s peak %.2f GB last loss %.4f" % (n, rc, peaks[n] / 1e9, s["losses"][-1]))
    return (not bad and not STOP["flag"]), peaks, bad


def f4(J, tag, src, cf, shm):
    """F4: 20 steps of B with and without F2 / F3 give the same loss to 5 digits -> dict(f2, f3, detail)"""
    L = {}
    for k, extra, sh in (("plain", [], None), ("f2", ["--no-wx"], shm), ("f23", [], shm)):
        out = os.path.join(J, "smoke", "f4_" + k)
        rc = run_log(train_cmd("B_s0", out, src, cf, sh, extra=["--steps", "20", "--val-every", "20", "--val-max", "4",
                                                                 "--smoke"] + extra), os.path.join(J, "log", "f4_%s.log" % k))
        s = JC.rjson(os.path.join(out, "B_s0", "smoke.json"))
        L[k] = s if (rc == 0 and s) else None
    res = dict(rule="20 step losses of B equal to 5 digits (relative 1e-5) with / without", f2=False, f3=False)
    if L["plain"]:
        for k, key in (("f2", "f2"), ("f23", "f3")):
            if L[k] and len(L[k]["losses"]) == 20:
                d = max(abs(a - b) / max(abs(a), 1e-300) for a, b in zip(L["plain"]["losses"], L[k]["losses"]))
                res[key + "_max_rel_dev"] = d
                res[key] = bool(d <= 1e-5) and L[k]["store"] == "shm" and (k == "f2" or bool(L[k]["wx"]))
    if not res["f2"]:
        res["f3"] = False                               # the stored W x lives in the RAM copy
    say(tag, "F4: F2 %s (dev %s), F3 %s (dev %s)" % ("used" if res["f2"] else "NOT used", res.get("f2_max_rel_dev"),
                                                      "used" if res["f3"] else "NOT used", res.get("f3_max_rel_dev")))
    return res


HOST_FIXED = 8e9              # TO_LANE_016 change 1: RAM copy + n x largest host rss x 1.2 + 8 GB <= the job's memory


def job_mem_bytes():
    m = os.environ.get("SLURM_MEM_PER_NODE")
    return int(m) * 1024 * 1024 if m else None


def dir_bytes(d):
    if not d or not os.path.isdir(d):
        return 0
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))


def smoke_rss(J):
    """the largest host memory (max_rss_bytes) of the smoke trainings"""
    sm, out = os.path.join(J, "smoke", "train"), 0
    for n in (os.listdir(sm) if os.path.isdir(sm) else []):
        out = max(out, int((JC.rjson(os.path.join(sm, n, "smoke.json"), {}) or {}).get("max_rss_bytes") or 0))
    return out


def host_cap(n, ram_copy, rss, mem=None):
    """the largest n' <= n with ram_copy + n' x rss x 1.2 + 8 GB <= the job's memory (n when the job has no limit)"""
    mem = job_mem_bytes() if mem is None else mem
    if not mem or not rss:
        return int(n)
    while n > 1 and ram_copy + n * rss * MEM_HEADROOM + HOST_FIXED > mem:
        n -= 1
    return int(n)


def m2(J, tag, src, cf, shm, extra, peaks, name="B_s0", bench_s=BENCH_S):
    """M2 / M3: total steps per second with 1, 2, 4, 8, 12, 16 processes (60 s each, after 3 warm-up steps), the peak
    memory of one training of each kind, and the process count: the largest total steps per second that fits
    (n x peak x 1.2 <= 0.92 x the card)"""
    tot, _, _ = card()
    pk = max(list(peaks.values()) + [1])
    rows, cpu = [], ncpu()
    ram, rss, mem = dir_bytes(shm), smoke_rss(J), job_mem_bytes()
    ns = tuple(int(x) for x in os.environ["J4_BENCH_N"].split(",")) if os.environ.get("J4_BENCH_N") else BENCH_N
    for n in ns:
        if n > cpu or n * pk * MEM_HEADROOM > CARD_USE * tot or host_cap(n, ram, rss, mem) < n or STOP["flag"]:
            rows.append(dict(processes=n, skipped="more than the %d CPUs" % cpu if n > cpu else "does not fit the card"
                             if n * pk * MEM_HEADROOM > CARD_USE * tot else "does not fit the job's memory (RAM copy + n x "
                             "host rss x 1.2 + 8 GB)"))
            continue
        procs = {i: spawn(train_cmd(name, os.path.join(J, "smoke", "bench_%d" % n, str(i)), src, cf, shm,
                                    extra=["--bench", str(bench_s)] + list(extra)),
                          os.path.join(J, "log", "bench_%d_%d.log" % (n, i))) for i in range(n)}
        time.sleep(min(45.0, bench_s))
        _, used, util = card()
        rcs = wait_all(procs)
        bs = [JC.rjson(os.path.join(J, "smoke", "bench_%d" % n, str(i), name, "bench.json")) for i in range(n)]
        ok = all(rc == 0 for rc in rcs.values()) and all(bs)
        rows.append(dict(processes=n, ok=ok, total_steps_per_s=sum(b["steps_per_s"] for b in bs) if ok else None,
                         per_process_steps_per_s=(sum(b["steps_per_s"] for b in bs) / n) if ok else None,
                         peak_bytes_per_process=max(b["peak_device_bytes"] or 0 for b in bs) if ok else None,
                         card_used_bytes=used, card_util_pct=util))
        say(tag, "M2: %d processes -> %s steps/s in total" % (n, rows[-1].get("total_steps_per_s")))
    good = [r for r in rows if r.get("ok")]
    nproc = max(good, key=lambda r: r["total_steps_per_s"])["processes"] if good else 1
    res = dict(rows=rows, card_bytes=tot, peak_bytes_by_training=peaks, peak_bytes_max=pk, processes=nproc,
               rule="largest total steps per second among 1, 2, 4, 8, 12, 16 that fits: n x peak x 1.2 <= 0.92 x card; "
                    "no cap of 9; host memory: RAM copy + n x rss x 1.2 + 8 GB <= the job's memory", cpus=cpu,
               host=dict(ram_copy_bytes=ram, rss_max_bytes=rss, job_mem_bytes=mem))
    return res


def together(sm, n_train, ram_copy=None, cpus=None):
    """the processes at a time -> (n, reason, numbers).
    TO_LANE_013 4d: if the total steps per second still rise at the largest process count M2 measured and the card's
    memory allows every training of the job at once, all tiers would start together; else M3's count and tier order.
    TO_LANE_016: then n <= the job's CPUs - 2, and n is lowered until RAM copy + n x (largest host rss of the smoke
    trainings) x 1.2 + 8 GB <= the job's memory.  ram_copy: the bytes of this segment's copy (default: the smoke's)."""
    ok = sorted([r for r in sm["m2"]["rows"] if r.get("ok")], key=lambda r: r["processes"])
    n = sm["nproc"]
    if not ok or n_train <= n:
        why = ("M3 count %d covers the %d trainings" % (n, n_train)) if n_train <= n else "M3 count"
    else:
        rising = ok[-1]["processes"] == n and (len(ok) == 1 or ok[-1]["total_steps_per_s"] > ok[-2]["total_steps_per_s"])
        fits = n_train * sm["m2"]["peak_bytes_max"] * MEM_HEADROOM <= CARD_USE * sm["m2"]["card_bytes"]
        if rising and fits:
            n, why = n_train, "4d: steps per second still rising at %d processes and %d trainings fit the card" % (n, n_train)
        else:
            why = "tier order: %s" % ("total steps per second do not rise at the largest count" if not rising else
                                      "%d trainings do not fit the card" % n_train)
    host = dict(sm["m2"].get("host") or {})
    if ram_copy is not None:
        host["ram_copy_bytes"] = ram_copy
    cpus = ncpu() if cpus is None else cpus
    cap_cpu = max(1, cpus - 2)
    if n > cap_cpu:
        n, why = cap_cpu, why + "; lowered to the job's CPUs - 2 = %d (tier order decides who waits)" % cap_cpu
    nh = host_cap(n, host.get("ram_copy_bytes") or 0, host.get("rss_max_bytes") or 0, host.get("job_mem_bytes"))
    if nh < n:
        n, why = nh, why + "; lowered to %d by the host-memory guard" % nh
    return n, why, dict(host, cpus=cpus, cpu_cap=cap_cpu, rule="RAM copy + n x rss_max x 1.2 + 8 GB <= job memory; "
                        "n <= CPUs - 2")


def run_queue(J, tag, queue, nproc, mk_cmd, done_fn, on_tier=None, tiers=None, tick=None, ready=None, idle_limit_s=None):
    """trainings in queue order (tier order), at most nproc at a time; returns {name: rc} of the ended ones.  on_tier(t)
    is called once when every training of tier t has ended (scoring of that tier starts while the next tiers train).
    ready(n): the training's inputs exist (J4b waits for J4a's files).  idle_limit_s: when nothing runs and nothing is
    ready for that long IN TOTAL (the clock is the file done/waiting_since.txt: it survives a requeue), the queue ends
    and the trainings left are returned to the caller as not started."""
    running, rcs, told = {}, {}, set()
    wmark = os.path.join(J, "done", "waiting_since.txt")
    poll = 10 if (idle_limit_s is None or idle_limit_s >= 60) else 1
    queue = [n for n in queue if not done_fn(n)]
    pending = list(queue)
    while (pending or running) and not STOP["flag"]:
        for k in list(running):
            rc = running[k][0].poll()
            if rc is not None:
                running[k][1].close()
                rcs[k] = rc
                del running[k]
                say(tag, "training %s ended rc %s" % (k, rc))
        while pending and len(running) < nproc:
            ok = [n for n in pending if ready is None or ready(n)]      # queue order among those whose inputs exist
            if not ok:
                break
            if os.path.exists(wmark):
                os.remove(wmark)
            n = ok[0]
            pending.remove(n)
            running[n] = spawn(mk_cmd(n), os.path.join(J, "log", "train_%s.log" % n))
            say(tag, "training %s started (%d running, %d waiting)" % (n, len(running), len(pending)))
        if on_tier and tiers:
            for t in sorted(set(tiers.values())):
                if t not in told and all(done_fn(n) or n in rcs for n in tiers if tiers[n] == t):
                    told.add(t)
                    on_tier(t)
        if tick:
            tick()
        if pending and not running and idle_limit_s is not None:
            if not os.path.exists(wmark):
                with open(wmark, "w") as fh:
                    fh.write("%f\n" % time.time())
            waited = time.time() - float(open(wmark).read().split()[0])
            if waited > idle_limit_s:
                say(tag, "nothing to start for %.0f s (inputs missing for %s): the queue ends" % (waited, pending))
                break
        time.sleep(poll)
    if STOP["flag"]:
        rcs.update(wait_all(running))
    return rcs
