"""cs9.py -- cs8.py (unchanged) with the fixes of 17 Nov (coordinator, after job 29456263):
  * PACKING CHECK: a packed pool (nproc > 1) is refused unless nproc x (cap x card + CTX_MIB) <= 0.9 x card (the card
    total, nvidia-smi's memory.total; CTX_MIB = the per-process CUDA context seen there); a task alone needs cap <= 0.9.
    Job 29456263 ran 12 x 0.07 and filled the card to 45.3 of 46 GB (device OOMs).
  * OOM RETRY: a failed attempt whose log segment shows a GPU out-of-memory (RESOURCE_EXHAUSTED / CUDA_ERROR_OUT_OF_MEMORY)
    does not count as a hard try; one extra attempt is allowed (hard tries 2 as before, OOM attempts up to 2 more), and
    a task with an OOM attempt is ordered LAST (it starts when the pool has drained).
  * EREF ARMS ON HOLD (coordinator): the 'runs' phase runs the floor-only arms only, whatever the gate says, unless
    CS_EREF_GO=1.
    python -B cs9.py gate|runs|tables --out RUN"""
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402
import cs8  # noqa: E402

CTX_MIB = 512
OOM_MARKS = ("RESOURCE_EXHAUSTED", "CUDA_ERROR_OUT_OF_MEMORY", "Out of memory")
MAX_OOM_EXTRA = 2


def card_mib():
    v = os.environ.get("CS_CARD_MIB")
    if v:
        return float(v)
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True,
                         text=True, timeout=60).stdout.split()
    return float(out[0])


def packing_ok(nproc, mf, card, ctx=CTX_MIB):
    """pure: (ok, need_mib, limit_mib)"""
    need = (nproc * (float(mf) * card + ctx)) if nproc > 1 else float(mf) * card
    lim = 0.9 * card
    return (need <= lim if nproc > 1 else float(mf) <= 0.9), need, lim


def attempts(out, tid):
    """[(rc, oom)] per finished attempt: rc lines of done/<tid>.rc, OOM from that attempt's log segment"""
    lines = cs.rc_lines(out, tid)
    try:
        log = open(os.path.join(out, "log", tid.replace(":", "_") + ".log"), errors="replace").read()
    except OSError:
        log = ""
    segs = [s for s in log.split("== %s start" % tid)[1:]]
    res = []
    for i, x in enumerate(lines):
        seg = segs[i] if i < len(segs) else ""
        res.append((int(x[0]), any(m in seg for m in OOM_MARKS)))
    return res


def given_up(out, t):
    if os.path.exists(os.path.join(out, "done", t.id + ".final")):
        return True
    at = attempts(out, t.id)
    hard = sum(1 for rc, oom in at if rc > 0 and not oom)
    oom = sum(1 for rc, o in at if rc > 0 and o)
    return hard >= cs.MAX_TRIES or oom > MAX_OOM_EXTRA or (hard + oom) >= cs.MAX_TRIES + MAX_OOM_EXTRA


cs.given_up = given_up
_dag0 = cs.run_dag


def run_dag(out, tasks, nproc, label):
    kinds = sorted(set(t.kind for t in tasks))
    card = card_mib()
    for k in kinds:
        ok, need, lim = packing_ok(nproc if nproc > 1 else 1, cs.mf(k), card)
        cs.say("packing check %s: kind %s, %d x cap %s on %.0f MiB -> %.0f MiB (limit %.0f): %s" % (
            label, k, nproc, cs.mf(k), card, need, lim, "OK" if ok else "REFUSED"))
        if not ok:
            raise SystemExit("cs9: overpacked pool refused (%s, kind %s)" % (label, k))
    for t in tasks:                                       # a task with an OOM attempt goes last
        if any(o for rc, o in attempts(out, t.id) if rc > 0):
            t.est = -1.0
    return _dag0(out, tasks, nproc, label)


cs.run_dag = run_dag


def runs(a):
    if os.environ.get("CS_EREF_GO") == "1":
        return cs8.runs(a)
    T = cs.run_tasks(a.out)
    cs.say("Eref arms ON HOLD (coordinator 17 Nov): floor-only arms only")
    return cs.run_dag(a.out, T, int(os.environ.get("CS_NPROC", "9")), "stage 2 floor-only, %d runs" % len(T))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gate", "runs", "tables"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "gate":
        return cs8.gate(a)
    if a.cmd == "runs":
        return runs(a)
    return cs.tables(a)


if __name__ == "__main__":
    sys.exit(main())
