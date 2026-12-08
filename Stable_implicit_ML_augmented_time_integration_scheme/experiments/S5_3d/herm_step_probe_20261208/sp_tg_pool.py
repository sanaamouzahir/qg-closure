"""sp_tg_pool.py -- the GPU work queue of the Taylor-Green probe job: ONE card, child processes packed by MEASURED
peak memory (brief: XLA_PYTHON_CLIENT_MEM_FRACTION = (2 x peak + 1 GiB) / card per process; the sum <= 0.90 of the card;
<= 9 processes).  Callers (one thread per case) submit a task and block on its result, so a case's search legs advance
as its runs finish while other cases fill the card.  Highest priority first (lower number), then submission order.
Allocator failure (the child's log names RESOURCE_EXHAUSTED / out of memory): the task is retried ALONE on the card at
fraction 0.90 -- never with a smaller fraction.  Pure python (subprocess + threading); no jax."""
import os
import re
import subprocess
import threading
import time

GIB = float(1 << 30)
LIMIT, NMAX, ALONE_MF = 0.90, 9, 0.90
OOM_RE = re.compile(r"RESOURCE_EXHAUSTED|[Oo]ut of memory|OOM when allocating|failed to allocate", re.M)


def mf_of(peak_bytes, card_bytes):
    return min(ALONE_MF, (2.0 * float(peak_bytes) + GIB) / float(card_bytes))


def card_bytes():
    """total memory of GPU 0 from nvidia-smi (MiB -> bytes); None if absent"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        name, mib = [x.strip() for x in out[0].split(",")]
        return name, float(mib) * (1 << 20)
    except Exception:                                           # noqa: BLE001
        return None, None


class Task(object):
    def __init__(self, tid, cmd, env, log, peak_key, prio=5, cwd=None):
        self.tid, self.cmd, self.env, self.log, self.peak_key, self.prio, self.cwd = tid, cmd, env, log, peak_key, prio, cwd
        self.done = threading.Event()
        self.rc, self.oom, self.attempts, self.mf, self.wall = None, False, [], None, None


class Pool(object):
    def __init__(self, card, peaks, limit=LIMIT, nmax=NMAX, say=print, peak_of=None):
        self.card, self.peaks, self.limit, self.nmax, self.say = float(card), dict(peaks), limit, nmax, say
        self.peak_of = peak_of                      # task -> measured peak bytes after it ran (or None)
        self.q, self.live, self.seq = [], [], 0
        self.lock = threading.Condition()
        self.stop = False
        self.log_rows = []
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def run(self, task):
        """submit and wait; returns the task (rc, oom, attempts, mf, wall)"""
        with self.lock:
            self.seq += 1
            task._seq, task._alone = self.seq, False
            self.q.append(task)
            self.lock.notify_all()
        task.done.wait()
        return task

    def used(self):
        return sum(t.mf for t, _p, _f, _t0 in self.live)

    def _pick(self):
        if any(t._alone for t, _p, _f, _t0 in self.live):
            return None
        for t in sorted(self.q, key=lambda x: (x.prio, x._seq)):
            mf = ALONE_MF if t._alone else mf_of(self.peaks[t.peak_key], self.card)
            if t._alone:
                if not self.live:
                    return t, mf
                return None                         # an alone task waits for an empty card, ahead of the others
            if len(self.live) < self.nmax and self.used() + mf <= self.limit + 1e-12:
                return t, mf
            return None                             # strict priority order: no overtaking (keeps 3b ahead)
        return None

    def _launch(self, t, mf):
        env = dict(t.env, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.4f" % mf)
        os.makedirs(os.path.dirname(t.log), exist_ok=True)
        fh = open(t.log, "ab")
        fh.write(("\n== sp_tg_pool start %s mf %.4f alone %s %s\n" % (time.strftime("%F %T"), mf, t._alone,
                                                                         " ".join(t.cmd))).encode())
        fh.flush()
        p = subprocess.Popen(t.cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=t.cwd)
        t.mf = mf
        self.live.append((t, p, fh, time.time()))
        self.say("start %s mf %.4f (%d live, %.3f used)%s" % (t.tid, mf, len(self.live), self.used(),
                                                             " ALONE" if t._alone else ""))

    def _loop(self):
        while True:
            with self.lock:
                if self.stop:
                    return
                for x in list(self.live):
                    t, p, fh, t0 = x
                    rc = p.poll()
                    if rc is None:
                        continue
                    fh.close()
                    self.live.remove(x)
                    oom = False
                    try:
                        with open(t.log, "rb") as g:
                            g.seek(max(0, os.path.getsize(t.log) - 400000))
                            oom = bool(rc != 0 and OOM_RE.search(g.read().decode("utf-8", "replace")))
                    except OSError:
                        pass
                    t.attempts.append(dict(rc=rc, oom=oom, mf=t.mf, alone=t._alone, wall_s=time.time() - t0))
                    self.log_rows.append(dict(task=t.tid, rc=rc, oom=oom, mf=t.mf, alone=t._alone, wall_s=time.time() - t0))
                    if oom and not t._alone:
                        t._alone = True
                        self.q.append(t)
                        self.say("%s: allocator failure at mf %.4f -> retried ALONE at %.2f" % (t.tid, t.mf, ALONE_MF))
                        continue
                    if self.peak_of is not None:
                        try:
                            pk = self.peak_of(t)
                            if pk and pk > self.peaks.get(t.peak_key, 0):
                                self.say("measured peak %s: %.3g B > %.3g B (packing updated)" % (
                                    t.peak_key, pk, self.peaks.get(t.peak_key, 0)))
                                self.peaks[t.peak_key] = float(pk)
                        except Exception:                   # noqa: BLE001
                            pass
                    t.rc, t.oom, t.wall = rc, oom, time.time() - t0
                    self.say("%s rc %s (%.0f s)" % (t.tid, rc, t.wall))
                    t.done.set()
                while True:
                    pk = self._pick()
                    if pk is None:
                        break
                    t, mf = pk
                    self.q.remove(t)
                    self._launch(t, mf)
                self.lock.wait(timeout=2.0)

    def kill_all(self):
        with self.lock:
            self.stop = True
            for t, p, fh, _t0 in self.live:
                try:
                    p.terminate()
                except OSError:
                    pass
