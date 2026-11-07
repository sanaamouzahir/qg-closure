"""ltj_sched.py -- the in-job task-queue scheduler of the two lean 3-D GPU jobs (spec
experiments/S5_3d/spec/LEAN_TWO_JOBS_spec.md v1, "Memory"; decisions ../LOG.md).  Scheduling only: no number path.

One GPU, many python processes, no fixed per-process memory fraction (XLA_PYTHON_CLIENT_PREALLOCATE=false; the
fraction variable must be unset).  A task (one or more commands run one after the other, one task TYPE each) is
ADMITTED only when all of these hold:
  1. its dependencies have finished with rc 0 (a failed dependency skips it: rc 7, never run); a dependency written
     '~<id>' only needs to have FINISHED (any final rc: the comparators after the arm ladders, as sfc_stages.sh);
  2. fewer than max_procs tasks are alive;
  3. budget:  sum over alive tasks of est(type) + est(new) <= budget x card       (budget <= 0.92, preflight)
  4. memory:  free(nvidia-smi) - reserve >= est(new) + margin,
              reserve = sum over alive tasks of max(0, est(type) - used now by that task)   (what they may still take)
  5. every task that finished since the last admission has EXITED (waitpid returned) and its pids are gone from
     nvidia-smi's compute-apps list (or settle_s passed): its memory is free before it is reused.
est(type) = the declared (conservative) peak until one task of the type has finished; then the largest peak MEASURED
on finished tasks of the type (nvidia-smi per-pid used memory, sampled every poll_s, and the process's own JAX peak
+ the CUDA context when it wrote one), never below what an alive task of the type is using now.
Every task records its measured peak; state/sched.json carries the table (declared, measured, est per type).

Preflight (exit 4, nothing launched): budget > 0.92; PREALLOCATE not 'false'; a fixed memory fraction set; any
declared peak + margin > budget x card; the CONCURRENT DECLARED memory of the configuration (the largest declared
peaks of the first wave = min(max_procs, tasks ready at start) tasks) > 0.92 x card -- the first wave runs on declared
numbers only; unknown dependency / duplicate task id; card total unreadable.
Markers: state/rc/<task>.rc (rc 0 = done, skipped on a requeue / later segment; another rc = retried at once, up to
max_tries attempts in all (counted across segments), then final; the marker of a task is removed when it is
relaunched, so a dependent is never skipped while a retry runs).  A TRY is counted only when its rc marker is written
(7 Nov): a run killed without a marker (a preemption of the whole job: GraceTime 0, nothing reaped; or the scheduler's
own TERM / USR1 stop) does not use a try.  sched.json 'tries_semantics' = 'rc_markers'; a state written by the older
code (tries counted at launch) is converted once on load: a task with no rc marker gets 0 tries (it never ended with
a marker since its last relaunch), a task with a marker keeps its count.  Measured peaks come from rc-0 tasks only.
Stalls: nothing alive and the first ready task held -> a task whose estimate exceeds budget x card is admitted ALONE
(warning); held on memory alone for idle_hold_s (default 1800 s, foreign memory on the card) -> exit 12, no requeue.
A failing nvidia-smi query = no admission this round (never a crash); an unexpected scheduler error stops every task
(no markers written for them) and exits 1.  SIGTERM / SIGUSR1 to the scheduler: no new admission, every alive task's process group
TERM -> 30 s -> KILL, waited for, no rc written for them (they rerun and resume), exit 0.
Exit: 0 when at least one task finished rc 0 (failures listed in state/sched.json and the log); 10 when EVERY task
failed or was skipped; 11 when the config marks gate tasks ("gate": true: the identities and references) and EVERY one
of them ended final with rc != 0 (no science can have run; 7 Nov: job 28121460 exited 0 with every gate failed, because
its setup / price tasks had passed); 13 when the config marks arms tasks ("arms": true) and EVERY one of them ended
final with rc != 0 (7 Nov: job 28233542 exited 0 with all 6 arms tasks rc 1); 12 stalled on foreign memory; 4 preflight
refused.
reset-failed --state DIR: removes every rc marker that is not 0 (a failure or a skip) and its try count, so a resubmit
into the same run folder reruns them; rc-0 markers (finished setups, price tables, ...) are kept.

Backends: the real GPU (nvidia-smi) or a SIMULATED card (--sim DIR: stub tasks write their use to DIR/use_<pid>,
for the CPU dry run).  Commands:
    python -B ltj_sched.py run --config CFG.json --state DIR [--sim DIR --sim-total-mib M]
    python -B ltj_sched.py preflight --config CFG.json [--sim ...]          (the checks only)
    python -B ltj_sched.py stub --mib M --secs S [--rc R] [--grow]          (sim task: holds M MiB for S s)
    python -B ltj_sched.py reset-failed --state DIR                          (before a resubmit: rerun failures / skips)
Config (json): {"budget": 0.92, "margin_mib": 2048, "max_procs": 8, "poll_s": 5, "settle_s": 20, "max_tries": 2,
  "declared_mib": {type: MiB}, "tasks": [{"id": .., "type": .., "deps": [..], "cmds": [[argv..], ..], "log": path,
  "env": {..}, "exclusive": false}]}   exclusive: admitted only on an empty GPU, nothing else admitted while it runs"""
import json
import os
import signal
import subprocess
import sys
import time

BUDGET_MAX = 0.92
CTX_MIB = 600                        # CUDA context + runtime outside JAX's own allocator (added to a JAX-reported peak)
RC_SKIP = 7                          # a dependency failed: never run
LAUNCH_WARN = 20                     # a task launched more often than this: warned (killed again and again?)
TRIES_SEMANTICS = "rc_markers"       # a try = an rc marker written (7 Nov; before: every launch)


class Refused(Exception):
    pass


def say(msg):
    print("[sched %s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, p)


# ------------------------------------------------------------------------------------------------ memory backends
class NvidiaSmi:
    """the allocated GPU: one listed -> it; several -> CUDA_VISIBLE_DEVICES' first entry (index or UUID), else refuse"""
    kind = "nvidia-smi"

    def __init__(self, run=subprocess.run):
        self._run = run
        rows = self._q(["--query-gpu=index,uuid,memory.total,memory.used,memory.free"])
        if not rows:
            raise Refused("nvidia-smi lists no GPU")
        if len(rows) > 1:
            cvd = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
            pick = [r for r in rows if cvd and (r[0] == cvd or r[1] == cvd)]
            if len(pick) != 1:
                raise Refused("nvidia-smi lists %d GPUs and CUDA_VISIBLE_DEVICES %r selects none uniquely" % (
                    len(rows), cvd))
            rows = pick
        self.index, self.uuid = rows[0][0], rows[0][1]
        self.total = int(float(rows[0][2]))

    def _q(self, args):
        r = self._run(["nvidia-smi"] + args + ["--format=csv,noheader,nounits"], capture_output=True, text=True,
                      timeout=30)
        if r.returncode != 0:
            raise Refused("nvidia-smi %s: rc %d %s" % (args[0], r.returncode, (r.stderr or "")[:200]))
        return [[x.strip() for x in ln.split(",")] for ln in r.stdout.strip().splitlines() if ln.strip()]

    def free(self):
        rows = self._q(["--query-gpu=uuid,memory.free"])
        for u, f in rows:
            if u == self.uuid:
                return int(float(f))
        raise Refused("nvidia-smi: the allocated GPU %s vanished" % self.uuid)

    def per_pid(self):
        """{pid: MiB} of the compute processes on this GPU ({} when the namespace hides them)"""
        try:
            rows = self._q(["--query-compute-apps=gpu_uuid,pid,used_memory"])
        except Refused:
            return {}
        out = {}
        for r in rows:
            if len(r) >= 3 and r[0] == self.uuid:
                try:
                    out[int(r[1])] = out.get(int(r[1]), 0) + int(float(r[2]))
                except ValueError:
                    pass
        return out


class SimCard:
    """a simulated card for the CPU dry run: every stub writes its current use to DIR/use_<pid>"""
    kind = "sim"

    def __init__(self, d, total):
        self.d, self.total = d, int(total)
        os.makedirs(d, exist_ok=True)
        self.index, self.uuid = "sim", "sim"

    def per_pid(self):
        out = {}
        for f in os.listdir(self.d):
            if f.startswith("use_"):
                pid = int(f[4:])
                try:
                    os.kill(pid, 0)
                except OSError:
                    continue                         # exited: its memory is free (a stale file is ignored)
                try:
                    out[pid] = int(open(os.path.join(self.d, f)).read().strip() or 0)
                except (OSError, ValueError):
                    pass
        return out

    def free(self):
        return self.total - sum(self.per_pid().values())


# ------------------------------------------------------------------------------------------------ pure rules
def est_of(typ, declared, measured, alive_use=None):
    """the admission estimate of a task type (MiB)"""
    m = measured.get(typ)
    e = int(m) if m else int(declared[typ])
    if alive_use:
        e = max(e, max(alive_use))
    return e


def admissible(typ, alive, declared, measured, free, total, budget, margin, max_procs):
    """(ok, reason).  alive = [(type, used_now_mib)]"""
    if len(alive) >= max_procs:
        return False, "max_procs %d alive" % max_procs
    use_by = {}
    for t, u in alive:
        use_by.setdefault(t, []).append(u)
    e_new = est_of(typ, declared, measured, use_by.get(typ))
    s_alive = sum(est_of(t, declared, measured, use_by.get(t)) for t, _u in alive)
    if s_alive + e_new > budget * total:
        return False, "budget: alive %d + new %d > %.2f x %d MiB" % (s_alive, e_new, budget, total)
    reserve = sum(max(0, est_of(t, declared, measured, use_by.get(t)) - u) for t, u in alive)
    if free - reserve < e_new + margin:
        return False, "memory: free %d - reserve %d < est %d + margin %d MiB" % (free, reserve, e_new, margin)
    return True, "free %d, reserve %d, est %d, alive est %d of %d" % (free, reserve, e_new, s_alive, int(budget * total))


RC_GATES_FAILED = 11
RC_ARMS_FAILED = 13                 # 7 Nov (job 28233542 exited 0 with all 6 arms tasks rc 1): every arms task failed


def arms_verdict(tasks, rcs, final):
    """(all_failed, arms ids): all_failed iff at least one task is an arms task ("arms": true) and every one of them is
    final with rc != 0 (no method row can exist; the comparators then have nothing to match)"""
    arms = [t["id"] for t in tasks if t.get("arms")]
    return bool(arms) and all(final(g) and rcs.get(g) not in (0, None) for g in arms), arms


def gate_verdict(tasks, rcs, final):
    """(all_failed, gate ids): all_failed iff at least one task is a gate and every gate is final with rc != 0"""
    gates = [t["id"] for t in tasks if t.get("gate")]
    return bool(gates) and all(final(g) and rcs.get(g) not in (0, None) for g in gates), gates


def migrate_tries(tries, rc_of):
    """an older sched.json (tries counted at every launch, never given back on a hard kill) -> marker semantics, in
    place: a task with no rc marker -> 0 tries (since its last relaunch it never ended with a marker; at most one extra
    retry is granted where an earlier real failure preceded the kill); a task with a marker keeps its count (reset-failed
    reruns those).  Returns {task: [old, new]} of the changed counts."""
    ch = {}
    for tid in list(tries):
        if rc_of(tid) is None and int(tries[tid]) != 0:
            ch[tid] = [int(tries[tid]), 0]
            tries[tid] = 0
    return ch


def reset_failed(state):
    """remove every rc marker != 0 and its try count (rc-0 markers kept); returns the removed task file names"""
    rcdir, sj = os.path.join(state, "rc"), os.path.join(state, "sched.json")
    gone = []
    for fn in sorted(os.listdir(rcdir)) if os.path.isdir(rcdir) else []:
        if not fn.endswith(".rc"):
            continue
        try:
            r = int(open(os.path.join(rcdir, fn)).read().strip())
        except (OSError, ValueError):
            r = None
        if r != 0:
            os.remove(os.path.join(rcdir, fn))
            gone.append(fn[:-3])
    if os.path.exists(sj):
        d = json.load(open(sj))
        tr = d.get("tries") or {}
        for tid in list(tr):
            if tid.replace(":", "__").replace("/", "_") in gone:
                tr.pop(tid)
        d["tries"] = tr
        d.setdefault("resets", []).append(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), removed=gone))
        wjson(sj, d)
    return gone


def check_config(cfg, total, env=None, ready0=None):
    """the preflight: a list of refusals (empty = ok)"""
    env = os.environ if env is None else env
    bad = []
    b = float(cfg.get("budget", BUDGET_MAX))
    if not 0 < b <= BUDGET_MAX:
        bad.append("budget %g is outside (0, %g]" % (b, BUDGET_MAX))
    if env.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false":
        bad.append("XLA_PYTHON_CLIENT_PREALLOCATE is %r, not 'false'" % env.get("XLA_PYTHON_CLIENT_PREALLOCATE"))
    if env.get("XLA_PYTHON_CLIENT_MEM_FRACTION"):
        bad.append("a fixed memory fraction is set (XLA_PYTHON_CLIENT_MEM_FRACTION=%s): the spec forbids it" %
                   env["XLA_PYTHON_CLIENT_MEM_FRACTION"])
    if not total or total <= 0:
        bad.append("card total memory unreadable")
        return bad
    dec = cfg.get("declared_mib") or {}
    mg = int(cfg.get("margin_mib", 0))
    ids = [t["id"] for t in cfg.get("tasks") or []]
    if len(set(ids)) != len(ids):
        bad.append("duplicate task ids")
    for t in cfg.get("tasks") or []:
        if t.get("type") not in dec:
            bad.append("task %s: type %r has no declared memory" % (t.get("id"), t.get("type")))
        for d in t.get("deps") or []:
            if d.lstrip("~") not in ids:
                bad.append("task %s: unknown dependency %s" % (t.get("id"), d))
    for typ, m in dec.items():
        if int(m) + mg > b * total:
            bad.append("type %s: declared %d + margin %d MiB > %.2f x %d" % (typ, int(m), mg, b, total))
    tasks = cfg.get("tasks") or []
    if ready0 is None:
        ready0 = [t for t in tasks if not t.get("deps")]
    wave = sorted((int(dec.get(t.get("type"), 0)) for t in ready0), reverse=True)[:int(cfg.get("max_procs", 1))]
    if sum(wave) > BUDGET_MAX * total:
        bad.append("concurrent declared memory of the first wave %d MiB (%d tasks) > %.2f x %d MiB" % (
            sum(wave), len(wave), BUDGET_MAX, total))
    if int(cfg.get("max_procs", 0)) < 1:
        bad.append("max_procs < 1")
    return bad


# ------------------------------------------------------------------------------------------------ the scheduler
class Sched:
    def __init__(self, cfg, state, card, now=time.time):
        self.cfg, self.state, self.card, self.now = cfg, state, card, now
        self.tasks = {t["id"]: t for t in cfg["tasks"]}
        self.order = [t["id"] for t in cfg["tasks"]]
        self.declared = {k: int(v) for k, v in cfg["declared_mib"].items()}
        self.budget = float(cfg.get("budget", BUDGET_MAX))
        self.margin = int(cfg.get("margin_mib", 2048))
        self.max_procs = int(cfg.get("max_procs", 4))
        self.poll = float(cfg.get("poll_s", 5))
        self.settle = float(cfg.get("settle_s", 20))
        self.max_tries = int(cfg.get("max_tries", 2))
        self.idle_hold_s = float(cfg.get("idle_hold_s", 1800))
        self.idle_since = None
        self.rcdir = os.path.join(state, "rc")
        os.makedirs(self.rcdir, exist_ok=True)
        self.sj = os.path.join(state, "sched.json")
        old = json.load(open(self.sj)) if os.path.exists(self.sj) else {}
        self.measured = {k: int(v) for k, v in (old.get("measured_mib") or {}).items()}
        self.history = old.get("history") or []
        self.tries = {k: int(v) for k, v in (old.get("tries") or {}).items()}
        self.tries_migrated = old.get("tries_migrated")
        self.launches = {k: int(v) for k, v in (old.get("launches") or {}).items()}   # every launch (record only)
        if old and old.get("tries_semantics") != TRIES_SEMANTICS:
            self.tries_migrated = migrate_tries(self.tries, self.rc)
        self.alive = {}                              # id -> dict(proc, k, peak, t0, pids)
        self.exited = []                             # (pids, t_exit) not yet confirmed gone from the card
        self.stop = False
        self.max_alive_est = 0

    # -- markers
    def rcf(self, tid):
        return os.path.join(self.rcdir, tid.replace(":", "__").replace("/", "_") + ".rc")

    def rc(self, tid):
        try:
            return int(open(self.rcf(tid)).read().strip())
        except (OSError, ValueError):
            return None

    def final(self, tid):
        """True when the task needs no (more) run: rc 0, a skip, or a failure that used its tries"""
        if tid in self.alive:
            return False
        r = self.rc(tid)
        if r is None:
            return False
        return r == 0 or r == RC_SKIP or int(self.tries.get(tid, 0)) >= self.max_tries

    def save(self):
        types = sorted(set(t["type"] for t in self.tasks.values()))
        wjson(self.sj, dict(card=dict(kind=self.card.kind, index=self.card.index, uuid=self.card.uuid,
                                      total_mib=self.card.total),
                            budget=self.budget, margin_mib=self.margin, max_procs=self.max_procs,
                            declared_mib=self.declared, measured_mib=self.measured,
                            est_mib={t: est_of(t, self.declared, self.measured) for t in types if t in self.declared},
                            tries=self.tries, launches=self.launches, tries_semantics=TRIES_SEMANTICS, tries_migrated=self.tries_migrated,
                            history=self.history[-2000:], max_alive_est_mib=self.max_alive_est,
                            rc={tid: self.rc(tid) for tid in self.order}, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                            time.gmtime())))

    # -- process tree
    def pids_of(self, a):
        """the task's process group members (its python commands) that are alive"""
        pg = a["proc"].pid
        out = set([a["cur"]]) if a.get("cur") else set()
        for d in os.listdir("/proc") if os.path.isdir("/proc") else []:
            if d.isdigit():
                try:
                    if os.getpgid(int(d)) == pg:
                        out.add(int(d))
                except OSError:
                    pass
        return out

    def sample(self):
        pp = self.card.per_pid()
        for tid, a in self.alive.items():
            ps = self.pids_of(a)
            a["pids"] |= ps
            u = sum(pp.get(p, 0) for p in ps)
            a["used"] = u
            a["peak"] = max(a["peak"], u)
        return pp

    def launch(self, tid):
        t = self.tasks[tid]
        env = dict(os.environ)
        env.update({k: str(v) for k, v in (t.get("env") or {}).items()})
        peakf = os.path.join(self.state, "peak", tid.replace(":", "__") + ".json")
        os.makedirs(os.path.dirname(peakf), exist_ok=True)
        if os.path.exists(peakf):
            os.remove(peakf)
        env["LTJ_PEAK_FILE"] = peakf
        if os.path.exists(self.rcf(tid)):
            os.remove(self.rcf(tid))                 # a retry: no stale marker while it runs (dependents wait)
        env["LTJ_TASK"] = tid
        log = t.get("log") or os.path.join(self.state, "log", tid.replace(":", "__") + ".log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        # one shell-free runner process per task (own process group): the commands in order, the first nonzero rc ends it
        runner = [sys.executable, "-B", os.path.abspath(__file__), "seq", "--json", json.dumps(t["cmds"])]
        fh = open(log, "a")
        fh.write("== [sched] task %s start %s (try %d)\n" % (tid, time.strftime("%c"), int(self.tries.get(tid, 0)) + 1))
        fh.flush()
        p = subprocess.Popen(runner, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True,
                             cwd=t.get("cwd") or None)
        fh.close()
        self.launches[tid] = int(self.launches.get(tid, 0)) + 1
        if self.launches[tid] > LAUNCH_WARN:
            say("WARNING %s: launched %d times (relaunches without an rc marker: preemptions / stops)" % (
                tid, self.launches[tid]))
        self.alive[tid] = dict(proc=p, peak=0, used=0, t0=self.now(), pids=set([p.pid]), peakf=peakf, cur=None)
        say("launch %s (type %s, pid %d, est %d MiB)" % (tid, t["type"], p.pid,
                                                         est_of(t["type"], self.declared, self.measured)))

    def reap(self):
        done = []
        for tid, a in list(self.alive.items()):
            r = a["proc"].poll()
            if r is None:
                continue
            done.append(tid)
            t = self.tasks[tid]
            jp = None
            try:
                jj = json.load(open(a["peakf"]))
                jp = max(int(x.get("jax_peak_mib") or 0) for x in jj) if isinstance(jj, list) else int(
                    jj.get("jax_peak_mib") or 0)
            except (OSError, ValueError, TypeError):
                jj = None
            peak = max(a["peak"], (jp + CTX_MIB) if jp else 0)
            if r == 0 and peak > 0:
                self.measured[t["type"]] = max(self.measured.get(t["type"], 0), peak)
            marker = not (self.stop and r < 0)
            if not marker:
                say("task %s stopped by the scheduler (signal %d): no rc written, no try used, it reruns" % (tid, -r))
            else:
                self.tries[tid] = int(self.tries.get(tid, 0)) + 1          # a try = an rc marker written
                with open(self.rcf(tid), "w") as fh:
                    fh.write("%d\n" % r)
            self.history.append(dict(task=tid, type=t["type"], rc=r, marker=marker, try_count=self.tries.get(tid, 0),
                                     peak_mib_smi=a["peak"], peak_mib_jax=jp,
                                     peak_mib=peak, wall_s=self.now() - a["t0"], end=time.strftime("%c")))
            self.exited.append((set(a["pids"]), self.now()))
            del self.alive[tid]
            say("end %s rc %s, peak %d MiB (smi %d, jax %s), wall %.0f s" % (tid, r, peak, a["peak"], jp,
                                                                             self.history[-1]["wall_s"]))
        if done:
            self.save()
        return done

    def settled(self, pp):
        """every exited task's pids are gone from the card (or settle_s passed since it exited)"""
        keep = []
        for pids, t1 in self.exited:
            if (pids & set(pp)) and self.now() - t1 < self.settle:
                keep.append((pids, t1))
        self.exited = keep
        return not keep

    def exclusive_alive(self):
        return any(self.tasks[x].get("exclusive") for x in self.alive)

    def ready(self, tid):
        if tid in self.alive or self.final(tid):
            return False
        for d in self.tasks[tid].get("deps") or []:
            if d.startswith("~"):
                if not self.final(d[1:]):
                    return False
            elif self.rc(d) != 0:
                return False
        return True

    def skip_blocked(self):
        """a task whose dependency ended final and not 0 -> rc 7 (never run)"""
        ch = True
        while ch:
            ch = False
            for tid in self.order:
                if self.final(tid) or tid in self.alive:
                    continue
                for d in self.tasks[tid].get("deps") or []:
                    if d.startswith("~"):
                        continue                     # 'finished' dependency: any rc lets it run
                    if self.final(d) and self.rc(d) != 0:
                        with open(self.rcf(tid), "w") as fh:
                            fh.write("%d\n" % RC_SKIP)
                        say("skip %s: dependency %s ended rc %s" % (tid, d, self.rc(d)))
                        ch = True
                        break

    def on_signal(self, signum, _frm):
        say("signal %d: no new admission; stopping %d alive task(s)" % (signum, len(self.alive)))
        self.stop = True

    def kill_all(self, grace=30):
        groups = [a["proc"].pid for a in self.alive.values()]
        for g in groups:
            try:
                os.killpg(g, signal.SIGTERM)
            except OSError:
                pass
        t1 = self.now()
        while self.alive and self.now() - t1 < grace:
            self.reap()
            time.sleep(1)
        for g in groups:                             # every group, also when its leader already died
            try:
                os.killpg(g, signal.SIGKILL)
            except OSError:
                pass
        for a in self.alive.values():
            a["proc"].wait()
        self.reap()

    def run(self):
        signal.signal(signal.SIGTERM, self.on_signal)
        signal.signal(signal.SIGUSR1, self.on_signal)
        self.skip_blocked()
        last_reason = {}
        rc_err = None
        try:
            while not self.stop:
                self.reap()
                self.skip_blocked()
                pend = [t for t in self.order if not self.final(t) and t not in self.alive]
                if not pend and not self.alive:
                    break
                try:
                    pp = self.sample()
                    free = self.card.free()
                except (Refused, subprocess.TimeoutExpired, OSError, ValueError) as ex:
                    say("card query failed (%s): no admission this round" % ex)
                    time.sleep(self.poll)
                    continue
                held_mem = held_big = None
                if self.settled(pp):
                    for tid in [t for t in pend if self.ready(t)]:
                        if self.stop:
                            break
                        typ = self.tasks[tid]["type"]
                        if self.exclusive_alive() or (self.tasks[tid].get("exclusive") and self.alive):
                            continue                 # an exclusive task (price table) runs ALONE on the GPU
                        alive = [(self.tasks[x]["type"], a["used"]) for x, a in self.alive.items()]
                        ok, why = admissible(typ, alive, self.declared, self.measured, free,
                                             self.card.total, self.budget, self.margin, self.max_procs)
                        if not ok and not self.alive and why.startswith("budget"):
                            say("WARNING %s: its estimate alone exceeds the budget (%s): admitted ALONE" % (tid, why))
                            ok, held_big = True, tid
                        if not ok:
                            if why.startswith("memory") and not self.alive:
                                held_mem = tid
                            if last_reason.get(tid) != why.split(":")[0]:
                                say("hold %s: %s" % (tid, why))
                                last_reason[tid] = why.split(":")[0]
                            continue
                        self.launch(tid)
                        if held_big:
                            self.tasks[tid]["exclusive"] = True
                        s_ = sum(est_of(self.tasks[x]["type"], self.declared, self.measured) for x in self.alive)
                        self.max_alive_est = max(self.max_alive_est, s_)
                        self.save()
                        time.sleep(min(self.poll, 2))
                        try:
                            pp = self.sample()
                            free = self.card.free()
                        except (Refused, subprocess.TimeoutExpired, OSError, ValueError):
                            break
                        if not self.settled(pp):
                            break
                if held_mem and not self.alive:
                    self.idle_since = self.idle_since or self.now()
                    if self.now() - self.idle_since > self.idle_hold_s:
                        say("STALL: nothing alive and %s held on memory for %.0f s (foreign memory on the card?): exit 12"
                            % (held_mem, self.now() - self.idle_since))
                        rc_err = 12
                        break
                else:
                    self.idle_since = None
                if not self.alive and not [t for t in pend if self.ready(t)]:
                    blocked = [t for t in pend if not self.final(t)]
                    if blocked:
                        say("nothing alive and %d task(s) cannot become ready (%s): STOP" % (len(blocked),
                                                                                            ",".join(blocked[:8])))
                    break
                time.sleep(self.poll)
        except Exception as ex:                      # noqa: BLE001  stop every task, no markers, exit 1
            say("scheduler error %s: %s: stopping every task (no markers)" % (type(ex).__name__, ex))
            self.stop = True
            rc_err = 1
        finally:
            if self.alive:
                was = self.stop
                self.stop = True                     # killed by us: no rc markers (they rerun on the next segment)
                self.kill_all()
                self.stop = was
            self.save()
        if rc_err:
            return rc_err
        rcs = {t: self.rc(t) for t in self.order}
        ok = [t for t, r in rcs.items() if r == 0]
        bad = [t for t, r in rcs.items() if r not in (0, None)]
        say("summary: %d ok, %d failed / skipped, %d not run; max concurrent est %d MiB of %d" % (
            len(ok), len(bad), sum(1 for r in rcs.values() if r is None), self.max_alive_est, self.card.total))
        for t in bad:
            say("  failed / skipped: %s rc %s" % (t, rcs[t]))
        if self.stop:
            return 0
        if not ok:
            return 10
        allbad, gates = gate_verdict(list(self.tasks.values()), rcs, self.final)
        if allbad:
            say("EVERY gate task failed (%s): no science ran: exit %d" % (", ".join(
                "%s rc %s" % (g, rcs[g]) for g in gates), RC_GATES_FAILED))
            return RC_GATES_FAILED
        allbad, arms = arms_verdict(list(self.tasks.values()), rcs, self.final)
        if allbad:
            say("EVERY arms task failed (%s): no method row: exit %d" % (", ".join(
                "%s rc %s" % (g, rcs[g]) for g in arms), RC_ARMS_FAILED))
            return RC_ARMS_FAILED
        return 0


# ------------------------------------------------------------------------------------------------ CLI
def seq(cmds):
    """the task runner: every command in order (own process), the first nonzero rc ends the task with it"""
    for c in cmds:
        print("== [seq] RUN %s" % " ".join(c), flush=True)
        p = subprocess.Popen(c)
        try:
            r = p.wait()
        except KeyboardInterrupt:
            r = p.wait()
        if r != 0:
            print("== [seq] rc %d" % r, flush=True)
            return r if r > 0 else 128 - r
    return 0


def stub(mib, secs, rc, grow, simdir, fail_once=None):
    """a simulated task: holds mib MiB on the simulated card (grow: ramps to it) for secs, exits rc (fail_once: rc 1
    the first time -- the flag file does not exist yet -- and rc 0 afterwards)"""
    if fail_once:
        if not os.path.exists(fail_once):
            open(fail_once, "w").close()
            rc = 1
        else:
            rc = 0
    p = os.path.join(simdir, "use_%d" % os.getpid())
    t1 = time.time()
    try:
        while time.time() - t1 < secs:
            f = min(1.0, (time.time() - t1) / max(secs / 2.0, 1e-9)) if grow else 1.0
            with open(p, "w") as fh:
                fh.write("%d\n" % int(mib * f))
            time.sleep(0.5)
    finally:
        try:
            os.remove(p)
        except OSError:
            pass
    return rc


def _card(a):
    if a.sim:
        return SimCard(a.sim, a.sim_total_mib)
    return NvidiaSmi()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("run", "preflight", "stub", "seq", "reset-failed"))
    ap.add_argument("--config")
    ap.add_argument("--state")
    ap.add_argument("--sim", default=os.environ.get("LTJ_SIM_DIR"))
    ap.add_argument("--sim-total-mib", type=int, default=46068)
    ap.add_argument("--mib", type=int, default=0)
    ap.add_argument("--secs", type=float, default=1.0)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--grow", action="store_true")
    ap.add_argument("--fail-once", default=None)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "seq":
        return seq(json.loads(a.json))
    if a.cmd == "stub":
        return stub(a.mib, a.secs, a.rc, a.grow, a.sim, a.fail_once)
    if a.cmd == "reset-failed":
        if not a.state:
            say("reset-failed needs --state")
            return 2
        gone = reset_failed(a.state)
        say("reset-failed %s: removed %d marker(s): %s" % (a.state, len(gone), " ".join(gone)))
        return 0
    cfg = json.load(open(a.config))
    try:
        card = _card(a)
    except Refused as e:
        say("PREFLIGHT REFUSED: %s" % e)
        return 4
    bad = check_config(cfg, card.total)
    if bad:
        for b in bad:
            say("PREFLIGHT REFUSED: %s" % b)
        return 4
    say("preflight ok: card %s %s %d MiB, budget %.2f, margin %d MiB, max_procs %d, %d tasks, declared %s" % (
        card.kind, card.index, card.total, float(cfg.get("budget", BUDGET_MAX)), int(cfg.get("margin_mib", 0)),
        int(cfg.get("max_procs", 0)), len(cfg["tasks"]), cfg["declared_mib"]))
    if a.cmd == "preflight":
        return 0
    return Sched(cfg, a.state, card).run()


if __name__ == "__main__":
    sys.exit(main())
