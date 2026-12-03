"""j4_capkhr.py -- CapKHr: the rerun of KHr_64 N 192 and N 203, both arms, in one job (Sanaa's standing orders: mechanical
fail = fix + resubmit, both arms in ONE job; 2 Dec 2026 ~22:30).  New file; no existing file is edited.

WHY (NOTE_capt3_KHr_zero_labels_20261202.md): in jobs 31400399 / 31407103 every Newton label call of KHr_64 N 192 and
N 203 raised RESOURCE_EXHAUSTED (first request 1.32 GiB) inside the per-process share 0.057 (~2.6 GB), which j4_capnet
sized from the smoke's MARCH peak (1.51 GB, j4_capnet.py:706: J.caps(smoke peak)); the label phase was never measured.
The runs still ended ok with 0 labels (j4_cap.py:638 counts labels, does not gate on them).

THIS FILE = j4_capnet (CapBoth's code path, unchanged: T3, every fire on every step, the relaxed label rule, 90 GB per
arm, check 2 record-only + the precision probe for the network arm) with, bound IN MEMORY in this process only:
  rungs      KHr_64 N 192, 203 (j4_capnet.CAP_RUNGS); no HERM run
  outputs    NIGHT/cap_t3_khr (al1), NIGHT/cap_net_khr (net, CAPNET_SUB); both must be fresh; cap_t3, cap_net,
             cap_net_2 (the two running jobs' folders) are read-only
  smoke      the capture smoke on KHr_64 N 192 (steps 21-30: 10 labels at the failing rung), the T3 check as before;
             every child records its process's device memory peak (cap/mem_peak.json: memory_stats, after the label
             phase) beside the march peak; smoke_khr.json holds both
  memory     the share = max(march peak, process peak) x 1.5 of the card (pack: 4 processes = 2 per arm if they fit
             0.9 x card with 512 MiB context each, else 2 = 1 per arm, else exit 6); preallocate false
  gates      run integrity (not science): a run whose ustar_log or task log holds RESOURCE_EXHAUSTED, or with 0 labelled
             steps when it captured steps, is NOT ok: the child exits 5, the tables fail the run (no DONE, exit 5); the
             smoke fails the same way (it exercises the label phase on KHr N 192)
    python j4_capkhr.py run ...                                 (the child: j4_capnet's run + mem_peak.json + integrity)
    python j4_capkhr.py all --which al1|net --night NIGHT [...]  (j4_capnet's all with the bindings above)
    python j4_capkhr.py pack --night NIGHT                      (prints 'N1 N2 MF')
    python j4_capkhr.py tables|plan|time --night NIGHT [--which ...]"""
import copy
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_capnet as CN  # noqa: E402  (no jax at import)

CAP, HI, J = CN.CAP, CN.HI, CN.J
THIS = os.path.abspath(__file__)
KHR_RUNGS = [("KHr_64", 192), ("KHr_64", 203)]
SUB_AL1, SUB_NET = "cap_t3_khr", "cap_net_khr"
SMOKE_RUNG = ("KHr_64", 192)
SHARE_FACTOR = 1.5
CARD_LIMIT, CTX_MIB = 0.9, 512
OOM_MARK = "RESOURCE_EXHAUSTED"
RUNNING_DIRS = ("cap_t3", "cap_net", "cap_net_2")         # jobs 31400399 / 31407103: read only here
_ORIG = dict(CAP_RUNGS=CN.CAP_RUNGS, ARMS=CN.ARMS, THIS=CN.THIS, SMOKE_CAP=CN.SMOKE_CAP, reads=CN.reads, smoke=CN.smoke,
             runs=CN.runs, tables=CN.tables)


def say(m):
    CN.say("[khr] %s" % m)


def bind():
    """j4_capnet's module names bound to this job's (idempotent); CAPNET_SUB set for this process and its children"""
    arms = copy.deepcopy(_ORIG["ARMS"])
    arms["al1"].update(sub=SUB_AL1, herm=False)
    CN.ARMS, CN.CAP_RUNGS, CN.THIS, CN.SMOKE_CAP = arms, list(KHR_RUNGS), THIS, SMOKE_RUNG
    os.environ["CAPNET_SUB"] = SUB_NET
    CN.reads = lambda a: _ORIG["reads"](a) + [os.path.join(a.night, s) for s in RUNNING_DIRS]
    CN.smoke, CN.runs, CN.tables = smoke_khr, runs_khr, tables_khr


def unbind():
    for k, v in _ORIG.items():
        setattr(CN, k, v)


# ================================================================================================ run integrity
def integrity(d, tasklog=None):
    """a finished capture folder: ok unless RESOURCE_EXHAUSTED in its ustar_log (or the task log), or 0 labelled steps
    with captured steps > 0, or no cap_stat.json"""
    out = dict(dir=d, ok=False, why=[])
    st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), None) if d else None
    if not st:
        out["why"].append("no cap/cap_stat.json")
        return out
    steps, lab = int(st.get("steps") or 0), int(st.get("labelled") or 0)
    out.update(steps=steps, labelled=lab)
    if steps > 0 and lab == 0:
        out["why"].append("0 labelled of %d captured steps" % steps)
    for nm, p in (("ustar_log", os.path.join(d, "cap", "ustar_log.jsonl")), ("task_log", tasklog)):
        txt = open(p, errors="replace").read() if p and os.path.exists(p) else ""
        n = txt.count(OOM_MARK)
        out["%s_oom" % nm] = n
        out["%s_bfc_warnings" % nm] = txt.count("ran out of memory")
        if n:
            out["why"].append("%d x %s in the %s" % (n, OOM_MARK, nm))
    mp = J.rjson(os.path.join(d, "cap", "mem_peak.json"), {}) or {}
    out["process_peak_bytes"] = mp.get("peak_bytes_in_use")
    out["ok"] = not out["why"]
    return out


def mem_peak_record(d):
    """the child's device memory peak after the label phase (jax's memory_stats; None on a device without them)"""
    rec = dict(peak_bytes_in_use=None, bytes_limit=None, device=None,
               note="the process's device peak over the march AND the label phase (j4_capkhr)")
    try:
        import jax
        dev = jax.local_devices()[0]
        ms = dev.memory_stats() or {}
        rec.update(peak_bytes_in_use=ms.get("peak_bytes_in_use"), bytes_limit=ms.get("bytes_limit"), device=str(dev))
    except Exception as ex:                              # noqa: BLE001  recorded
        rec["why"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
    os.makedirs(os.path.join(d, "cap"), exist_ok=True)
    J.wjson(os.path.join(d, "cap", "mem_peak.json"), rec)
    return rec


def run_khr(argv):
    """the child: j4_capnet's run (unchanged), then the memory record and the integrity gate (rc 5 if not ok)"""
    a = CN.parser().parse_args(argv)
    rc = CN.main(argv)
    import hl_driver as D
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    mem_peak_record(d)
    ig = integrity(d)
    J.wjson(os.path.join(d, "cap", "integrity.json"), ig)
    if not ig["ok"]:
        say("RUN NOT OK (integrity): %s" % ig["why"])
        return 5
    return rc


# ================================================================================================ smoke, pack, runs, tables
def smoke_khr(a, which, H):
    """j4_capnet's smoke (its own gates) + integrity of every smoke run + the memory peaks of every phase"""
    mark = os.path.join(H, "done", "smoke_khr.json")
    sm = _ORIG["smoke"](a, which, H)
    rows, ok, peaks = [], bool(sm.get("ok")), []
    for r in sm.get("runs") or []:
        d = r.get("dir")
        ig = integrity(d, os.path.join(H, "log", "smoke_%s.log" % r.get("run")))
        march = r.get("peak_bytes")
        proc = ig.get("process_peak_bytes")
        peaks += [x for x in (march, proc) if x]
        rows.append(dict(run=r.get("run"), case=r.get("case"), N=r.get("N"), march_peak_bytes=march,
                         process_peak_bytes=proc, integrity=ig))
        ok = ok and ig["ok"] and proc is not None
    res = dict(ok=ok, arm=which, runs=rows, peak_all_phases_bytes=max(peaks) if peaks else None, smoke_ok=sm.get("ok"),
               rule="ok = j4_capnet's smoke ok AND every smoke run's integrity (no %s, labelled > 0) AND a process peak "
                    "recorded; the share is sized from peak_all_phases_bytes" % OOM_MARK)
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_khr_FAILED.json"), res)
    say("smoke (%s): %s; peak over all phases %s B" % (which, "OK" if ok else "STOP", res["peak_all_phases_bytes"]))
    return dict(sm, ok=ok, khr=res)


def pack_khr(card_mib, peaks, live, cpus=16):
    """peaks: per arm peak over all phases (bytes); live: per arm bool -> dict(n per arm, mf, ...).  mf = peak x 1.5 /
    card; 4 processes (2 per live arm) if n x (mf card + 512 MiB) <= 0.9 card, else 1 per live arm, else refused"""
    arms = [w for w in ("al1", "net") if live.get(w)]
    pk = max([peaks[w] for w in arms if peaks.get(w)] or [0])
    if not arms or not pk:
        return dict(ok=False, why="no live arm or no measured peak", n={w: 0 for w in ("al1", "net")})
    mf = round(SHARE_FACTOR * pk / (card_mib * 2 ** 20), 3) + 0.001
    per = mf * card_mib + CTX_MIB
    fit = int(CARD_LIMIT * card_mib // per)
    each = 2 if fit >= 2 * len(arms) else (1 if fit >= len(arms) else 0)
    each = min(each, max(1, int(cpus) // max(1, len(arms))))
    n = {w: (each if w in arms else 0) for w in ("al1", "net")}
    return dict(ok=each >= 1, n=n, mf=mf, peak_bytes=pk, per_process_mib=per, fit=fit, card_mib=card_mib,
                rule="mf = %.1f x the peak over the march and label phases / card; 2 per arm if 0.9 card holds them "
                     "(512 MiB context each), else 1 per arm, else refused" % SHARE_FACTOR)


def pack(a):
    import cs9
    card = cs9.card_mib()
    peaks, live = {}, {}
    for w in ("al1", "net"):
        H = CN.arm_dir(a, w)
        s = J.rjson(os.path.join(H, "done", "smoke_khr.json"), {}) or {}
        live[w] = bool(s.get("ok")) and not os.path.exists(os.path.join(H, "done", "DONE"))
        peaks[w] = s.get("peak_all_phases_bytes")
    r = pack_khr(card, peaks, live, a.cpus)
    H = CN.arm_dir(a, "net")
    os.makedirs(os.path.join(H, "done"), exist_ok=True)
    J.wjson(os.path.join(H, "done", "pack_khr_%s_%s.json" % (os.environ.get("SLURM_JOB_ID", "x"),
                                                           os.environ.get("SLURM_RESTART_COUNT", "0"))), r)
    say("pack: %s" % json.dumps(r, default=str))
    if not r["ok"]:
        print("0 0 0")
        return 6
    print("%d %d %.3f" % (r["n"]["al1"], r["n"]["net"], r["mf"]))
    return 0


def runs_khr(a, which, H, sm):
    """j4_capnet.runs with the share of the measured all-phase peak (CAPKHR_MF from 'pack') and --cpus processes"""
    import cs
    mf = float(os.environ.get("CAPKHR_MF") or 0)
    if not mf > 0:
        say("STOP: CAPKHR_MF (the share from 'pack') is not set")
        return 6
    nproc = max(1, min(2, int(a.cpus)))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps (%s): mf %.3f (1.5 x the all-phase peak), %d processes" % (which, mf, nproc))
    tasks = []
    for i, (tid, kind, c, N, cmd, env, base) in enumerate(CN.plan(a, which)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i,
                             done=lambda base=base, c=c, N=N: CAP.cap_run_dir(base, c, N) is not None))
    return cs.run_dag(H, tasks, nproc, "CapKHr %s, %d runs" % (which, len(tasks)))


def tables_khr(a, which, H):
    bad = list(_ORIG["tables"](a, which, H))
    rows = []
    for tid, kind, c, N, cmd, env, base in CN.plan(a, which):
        d = CAP.cap_run_dir(base, c, N)
        ig = integrity(d, os.path.join(H, "log", tid + ".log"))
        rows.append(dict(run=tid, case=c, N=N, ok=ig["ok"], why="; ".join(ig["why"]), steps=ig.get("steps"),
                         labelled=ig.get("labelled"), oom_ustar=ig.get("ustar_log_oom"), oom_task=ig.get("task_log_oom"),
                         bfc_warnings_task=ig.get("task_log_bfc_warnings"), process_peak_bytes=ig.get("process_peak_bytes")))
        if not ig["ok"]:
            bad.append("%s: integrity %s" % (tid, ig["why"]))
    HI._wcsv(os.path.join(H, "report", "capkhr_%s_integrity.csv" % which), rows or [dict(empty=1)])
    return bad


# ================================================================================================ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        return run_khr(argv)
    bind()
    try:
        if argv and argv[0] == "pack":
            a = CN.parser().parse_args(["pack"] + argv[1:])
            return pack(a)
        return CN.main(argv)
    finally:
        unbind()


if __name__ == "__main__":
    sys.exit(main())
