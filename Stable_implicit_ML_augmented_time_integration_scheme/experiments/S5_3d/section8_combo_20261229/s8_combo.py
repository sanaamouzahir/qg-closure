"""s8_combo.py -- ONE job, one L40S, many parallel tasks (Sanaa 29 Dec: "one job with parallel tasks and optimized gpu use";
"for the jobs that are waiting, cancel them and resubmit them as one job with multiple tasks").  The pool driver of the
task-list format TASKLIST_FORMAT.md (this folder): every campaign is ONE list file tasks_<NN>_<campaign>.txt; the driver
merges them (NN order, then line order), runs PHASE=price tasks alone on the card at the job start and again at the end,
PHASE=alone tasks alone at the start, and every other task in a shared pool.  ADDITIVE: the runners are unchanged; each
task writes exactly where its own job wrote, so every collect / post script works unchanged.  Switch S8_COMBO (default
OFF): every command except 'lists --check' and 'dry' refuses to act when it is off.
Lists ('lists' writes them into ROOT/tasks/ once; an existing file is never rewritten): the SPEC_3_rev2 grid
(HERM_partI_cheaper_20261229/SPEC_3_rev2.md; s8_combo_grid.py: 15 gridprep = prices, K4 case + reference, the test gates;
20 G1+G2 K2, K1 / 30 G1+G2 K4, K3 / 40 G3 / 50 G4+G5 HERM(3,1), G6 / 60 G4+G5 new members / 65 G7 members on L_lambda0 (SPEC_8 1) / 70 Phase B leftovers) and
80 reprice (f-paired prices of every Stage 3 and Stage 4 key, both linear parts; s8_combo_price.py).  95 budget: the
B = 40 / 80 reruns appended by 'budget' after the pool (SPEC_3_rev2 2.4).  Phase C and the 28 Dec cheaper ladders are
replaced by the grid (SPEC_3_rev2 1).  D = 0.01 is dropped (S8_COMBO_DROP_D, default "0.01"; principle 5).  Further
lists are read from this folder's tasks/ (deployed with the code).
Lanes: every task is LANE=2d unless its line says 3d; 3-D tasks get min(S8_COMBO_L3, their count) lanes and memory
fraction S8_COMBO_MEM3, 2-D tasks the rest of WIDTH with S8_COMBO_MEM2.  One python process per task (the runners patch
module state per process: s8_lref.install, pa_ctx_s8's one transport per process, s8_lref_phaseC's patches, S8_CHEAP read
at import), XLA CPU single thread, OMP / MKL / OpenBLAS 1 thread.
Resume: a task is done when its DONE markers exist; done tasks are skipped.  Failure: a task that ended without its
markers (rc not 4 / -15, not stopped at the kill time) twice is given up; its AFTER dependants are skipped; both listed.
Before a (re)run a task folder with files but no marker is COPIED to ROOT/partial/ (nothing deleted or moved).
Deadline S8_DEADLINE (job end - 15 min): a pool task starts only if 1.5 x SHARE x EST fits (not checked in the first 10
min of a segment); at S8_COMBO_KILL_AT (default deadline + 7 min) running tasks get SIGTERM.
Records: combo_stamp.json beside every new end.json in a task's OUT (gpu model, node, job, segment, width, wall_shared=1);
ROOT/combo_runs.csv; ROOT/log/pool_rc.jsonl (rc, wall, peak host RSS, peak GPU MB); ROOT/log/price0.jsonl (alone check,
GPU apps, load, node jobs); ROOT/log/gpu_telemetry.csv (nvidia-smi 1 s in Phase 0, 10 s in the pool).
Commands:  python -B s8_combo.py lists|price0|pool|post|prices|recost|dry --root ROOT [--set start|end] [--width N]"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
K8 = os.path.join(S5, "section8_20261228")
CODE = os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(S5))
PY = sys.executable
REL8 = "experiments/S5_3d/section8_20261228/"
RELC = "experiments/S5_3d/section8_combo_20261229/"
ENABLE = os.environ.get("S8_COMBO", "").strip().lower() in ("1", "on", "yes")
SHARE = float(os.environ.get("S8_COMBO_SHARE", "1.5"))
MEM2 = float(os.environ.get("S8_COMBO_MEM2", "0.04"))
MEM3 = float(os.environ.get("S8_COMBO_MEM3", "0.12"))
L3 = int(os.environ.get("S8_COMBO_L3", "3"))
PRICE_MEM_FRAC = 0.5
GIVE_UP = 2
DROP_D = [float(x) for x in os.environ.get("S8_COMBO_DROP_D", "0.01").replace(";", " ").split() if x]
TELEMETRY_Q = ("timestamp,name,clocks.sm,clocks.mem,clocks_throttle_reasons.active,power.draw,temperature.gpu,pstate,"
               "utilization.gpu,memory.used")
STAGE3_D = (2.0, 10.0, 50.0)
STAGE4_D = (0.01, 2.0, 10.0, 50.0)
PARTS = ("lambda0", "lambda0+mu")
PK = {"lambda0": "L0", "lambda0+mu": "L0mu"}
LOCKED_LIN = ("Llock", "Lfrozen", "Llock_l0")     # grid linear parts run by the locked-L lane (Stage-3-style ledgers)
LOCKED_PK = {"Llock": "L0mu", "Lfrozen": "L0mu", "Llock_l0": "L0"}   # -> the Stage 3 reprice set of the same linear part
GRID_D = {"K1": 2.0, "K2": 10.0, "K3": 50.0, "K4": 10.0}
KEYS = ("OUT", "DONE", "AFTER", "EST", "LANE", "PHASE", "PCOPY", "GATE")
KV = re.compile(r"^[A-Z][A-Z0-9_]*=")
UNSET = ("S8_LREF", "S8_PART", "S8_CHEAP", "S8_CHEAP_PRICES", "S8_CHEAP_MAX_RUN_S", "S8_PRICES_DIR", "S8_NPROC",
         "S8_MEM_FRAC", "S8_PRICE_FPAIR", "S8_SERIAL", "S8_EST_JSON", "S8_LONG_D", "S8_TASKSET", "S8_PARTS", "S8_MODE",
         "S8_PACE_STEPS", "S8_PACE_RUNGS", "S8_COMBO")


def say(m):
    print("[s8_combo %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def jline(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps(o, default=str) + "\n")


def utc():
    return time.strftime("%FT%TZ", time.gmtime())


def segment():
    return int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0)


def jobid():
    return os.environ.get("SLURM_JOB_ID", "local")


def dropped(D):
    return any(abs(float(D) - x) < 1e-12 for x in DROP_D)


def _need_on():
    if not ENABLE:
        raise SystemExit("s8_combo: S8_COMBO is off (default): refused")


# ================================================================================================ built-in lists
def list_reprice(outr):
    e = RELC + "s8_combo_price.py"
    L = ["# f-paired re-pricing of every Stage 3 (d = 2) and Stage 4 (d = 3) price key, both linear parts",
         "#@ ROOT %s" % outr, "#@ ENV S8_PRICE_FPAIR=1 S8_COMBO=on"]
    for st, Ds in ((3, STAGE3_D), (4, STAGE4_D)):
        for part in PARTS:
            for D in Ds:
                if dropped(D):
                    continue
                nm = "S%d_%s_D%g" % (st, PK[part], D)
                L.append("%s OUT=. DONE=%s.json PHASE=price EST=%d %s --stage %d --part %s --D %g --out {OUT}"
                         % (nm, nm, 240 if st == 3 else 420, e, st, part, D))
    return L


def cmd_lists(a):
    """write the lists into ROOT/tasks/ (an existing list is kept: a resume uses the same lists): the SPEC_3_rev2 grid
    and the Phase B leftovers (s8_combo_grid.py; Phase C and the 28 Dec cheaper ladders are replaced by the grid,
    SPEC_3_rev2 section 1), and the re-pricing (group 80)"""
    _need_on()
    if os.environ.get("S8_COMBO_PREFLIGHT", "on") != "off":     # import preflight of the deployed code list (STOP on a miss)
        import s8_combo_preflight as PFL
        if PFL.main(["--root", a.root, "--code", CODE]) != 0:
            raise SystemExit("s8_combo: import preflight FAILED (ROOT/log/preflight_*.json): STOP before any task")
    td = os.path.join(a.root, "tasks")
    os.makedirs(td, exist_ok=True)
    import s8_combo_grid as GR
    GR.write_lists(a.root, os.environ.get("OUTG") or os.path.join(a.root, "grid"),
                   os.environ.get("OUTB") or os.path.join(a.root, "phaseB"))
    p = os.path.join(td, "tasks_80_reprice.txt")
    if not os.path.isfile(p):
        with open(p, "w", newline="\n") as fh:
            fh.write("\n".join(list_reprice(os.path.join(a.root, "reprice"))) + "\n")
    tasks = load_all(a.root)
    say("lists: %d tasks (%d price, %d alone, %d pool), %d done" % (
        len(tasks), sum(t["phase"] == "price" for t in tasks), sum(t["phase"] == "alone" for t in tasks),
        sum(t["phase"] == "pool" for t in tasks), sum(task_done(t, "start") for t in tasks)))
    return 0


def cmd_budget(a):
    """SPEC_3_rev2 2.4: every grid rung with a budget rejection is rerun at B = 40 and B = 80 -> ROOT/tasks/tasks_95_budget.txt
    (appended lines only; a line already there is kept).  Reads ROOT/grid ladders/*.json 'rungs'[].budget_rejections."""
    _need_on()
    tasks = [t for t in load_all(a.root) if t["phase"] == "pool" and "grid-ladder" in t["args"][:1]]
    p = os.path.join(a.root, "tasks", "tasks_95_budget.txt")
    have = set()
    if os.path.isfile(p):
        with open(p) as fh:
            have = set(ln.split()[0] for ln in fh if ln.strip() and not ln.startswith("#"))
    new = []
    for t in tasks:
        lad = rjson(os.path.join(out_of(t, a.root), t["done_rel"][0])) if task_done(t) else None
        for r in (lad or {}).get("rungs") or []:
            if not r.get("budget_rejections"):
                continue
            for B in (40, 80):
                nm = "%s_C%g_B%d" % (t["name"], float(r["courant"]), B)
                if nm in have:
                    continue
                args = list(t["args"])
                args[0] = "grid-run"
                args[args.index("--budget") + 1] = str(B)
                args[args.index("--rungs") + 1] = "C%g" % float(r["courant"])
                args[args.index("--name") + 1] = nm
                new.append("%s OUT=runs/%s DONE=end.json EST=%.0f %s %s" % (nm, nm, 2 * t["est_s"] / max(1, len(lad["rungs"])),
                                                                         t["entry"], " ".join(args)))
    if new:
        hdr = not os.path.isfile(p)
        with open(p, "a", newline="\n") as fh:
            if hdr:
                croot = tasks[0]["croot"]
                fh.write("# SPEC_3_rev2 2.4 budget reruns (B = 40, 80), appended by s8_combo.py budget\n#@ ROOT %s\n" % croot)
                fh.write("#@ ENV " + " ".join("%s=%s" % kv for kv in tasks[0]["fenv"].items()) + "\n")
            fh.write("\n".join(new) + "\n")
    say("budget: %d new rerun tasks -> %s" % (len(new), p))
    return 0


# ================================================================================================ list parsing
def list_files(root):
    """ROOT/tasks lists + the code folder's lists.  A code-folder list of a grid group (NN 15 - 69: 65 = G7) is read only when its
    group is switched on in ROOT/GRID_ON (group 15 with any grid group), so GRID_ON is the one switch for the grid and a
    segment that sees the new tree but no GRID_ON yet runs without the grid.  30 Dec: group 66 (the G7 gates) also comes
    with 65 -- every 65 ladder is AFTER the 66 gates, and an AFTER to an unloaded list would stop the segment."""
    import s8_combo_grid as GR
    on = GR.grid_on(root)
    here = []
    for p in glob.glob(os.path.join(HERE, "tasks", "tasks_[0-9][0-9]_*.txt")):
        nn = int(os.path.basename(p)[6:8])
        if 15 <= nn <= 69 and not (nn in on or (nn == 15 and on) or (nn == 66 and 65 in on)):
            continue
        here.append(p)
    fs = glob.glob(os.path.join(root, "tasks", "tasks_[0-9][0-9]_*.txt")) + here
    seen, out = set(), []
    for p in sorted(fs, key=lambda p: (os.path.basename(p), p)):
        b = os.path.basename(p)
        if b in seen:
            raise SystemExit("s8_combo: list %s exists twice (ROOT/tasks and the code folder)" % b)
        seen.add(b)
        out.append(p)
    return out


def parse_list(p, root):
    b = os.path.basename(p)[:-4]
    nn, camp = int(b.split("_")[1]), b.split("_", 2)[2]
    croot, fenv, tasks = None, {}, []
    with open(p) as fh:
        lines = [ln.rstrip("\r\n") for ln in fh]
    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#@"):
            f = s[2:].split()
            if f[0] == "ROOT":
                croot = f[1] if os.path.isabs(f[1]) else os.path.join(root, f[1])
            elif f[0] == "ENV":
                for kv in f[1:]:
                    k, v = kv.split("=", 1)
                    fenv[k] = v
            else:
                raise SystemExit("s8_combo: %s:%d unknown header %s" % (p, i, f[0]))
            continue
        if s.startswith("#"):
            continue
        f = s.split()
        name, kv, j = f[0], {}, 1
        while j < len(f) and KV.match(f[j]):
            k, v = f[j].split("=", 1)
            kv[k] = v
            j += 1
        if j >= len(f):
            raise SystemExit("s8_combo: %s:%d no entry" % (p, i))
        if "OUT" not in kv:
            raise SystemExit("s8_combo: %s:%d no OUT=" % (p, i))
        if croot is None:
            raise SystemExit("s8_combo: %s: no '#@ ROOT' before the first task" % p)
        tasks.append(dict(id="%s:%s" % (camp, name), name=name, camp=camp, nn=nn, line=i, croot=croot, fenv=dict(fenv),
                          out_rel=kv["OUT"], done_rel=[x for x in kv.get("DONE", "end.json").split(";") if x],
                          after=[x if ":" in x else "%s:%s" % (camp, x) for x in kv.get("AFTER", "").split(";") if x],
                          est_s=float(kv.get("EST", "600")), lane=kv.get("LANE", "2d"), phase=kv.get("PHASE", "pool"),
                          pcopy=[x for x in kv.get("PCOPY", "").split(";") if x], gate=kv.get("GATE") == "1",
                          env={k: v for k, v in kv.items() if k not in KEYS}, entry=f[j], args=f[j + 1:]))
    return tasks


def load_all(root):
    ts = []
    for p in list_files(root):
        ts += parse_list(p, root)
    ids = [t["id"] for t in ts]
    dup = sorted(set(x for x in ids if ids.count(x) > 1))
    if dup:
        raise SystemExit("s8_combo: duplicate task ids %s" % dup)
    for t in ts:
        bad = [d for d in t["after"] if d not in ids]
        if bad:
            raise SystemExit("s8_combo: %s AFTER unknown %s" % (t["id"], bad))
    ts.sort(key=lambda t: (t["nn"], t["camp"], t["line"]))
    for i, t in enumerate(ts):
        t["order"] = i
    return ts


def proot(t, root, which):
    return t["croot"] if which == "start" or t["phase"] != "price" else os.path.join(root, "prices_end", t["camp"])


def out_of(t, root, which="start"):
    base = proot(t, root, which) if t["phase"] == "price" else t["croot"]
    return t["out_rel"] if os.path.isabs(t["out_rel"]) else os.path.normpath(os.path.join(base, t["out_rel"]))


def task_done(t, which="start", root=None):
    o = out_of(t, root or "", which)
    return all(os.path.isfile(m if os.path.isabs(m) else os.path.join(o, m)) for m in t["done_rel"])


def gate_failed(t):
    """GATE=1: the task's first marker (json) must hold "ok": true; done + not ok = failed (dependants skipped)"""
    if not t.get("gate") or not task_done(t):
        return False
    m = t["done_rel"][0]
    d = rjson(m if os.path.isabs(m) else os.path.join(out_of(t, ""), m), {}) or {}
    return d.get("ok") is not True


def subst(s, t, root, which):
    pr = proot(t, root, which)
    rep = {"{ROOT}": t["croot"], "{OUT}": out_of(t, root, which), "{CODE}": CODE, "{PROOT}": pr,
           "{PRICES}": os.path.join(pr, "prices"), "{REFDIR}": os.environ.get("S8_REFDIR", ""), "{SET}": which}
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


def task_env(t, root, which, frac, width):
    env = dict(os.environ)
    for k in UNSET:
        env.pop(k, None)
    env.update(IL_DATA_ROOT=os.path.join(t["croot"], "il_data"),
               JAX_COMPILATION_CACHE_DIR=os.path.join(t["croot"], "jax_cache"),
               S5_CODE_ROOT=CODE, S8_COMBO_ROOT=root, S8_COMBO_CAMPAIGN_ROOT=t["croot"],
               S8_COMBO_TASK_OUT=out_of(t, root, which), S8_COMBO_PRICES=os.path.join(proot(t, root, which), "prices"),
               S8_NPROC=str(width), S8_MEM_FRAC="%.3f" % frac)
    xf = env.get("XLA_FLAGS", "")
    for fl in ("--xla_cpu_multi_thread_eigen=false", "intra_op_parallelism_threads=1"):
        if fl.split("=")[0] not in xf:
            xf = (xf + " " + fl).strip()
    env.update(XLA_FLAGS=xf, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
    for k, v in list(t["fenv"].items()) + list(t["env"].items()):
        env[k] = subst(v, t, root, which)
    return env


def argv_of(t, root, which):
    return [PY, "-B", os.path.join(CODE, t["entry"])] + [subst(x, t, root, which) for x in t["args"]]


# ================================================================================================ telemetry
class Telemetry:
    def __init__(self, root, dt):
        self.root, self.dt, self.stop_ev = root, dt, threading.Event()
        self.ok = shutil.which("nvidia-smi") is not None
        self.peak, self.th = {}, None

    def apps(self):
        if not self.ok:
            return []
        try:
            r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            out = []
            for ln in r.stdout.strip().splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) == 2 and p[0].isdigit():
                    try:
                        out.append((int(p[0]), float(p[1])))
                    except ValueError:
                        out.append((int(p[0]), None))
            return out
        except Exception:                                        # noqa: BLE001
            return []

    def _loop(self):
        p = os.path.join(self.root, "log", "gpu_telemetry.csv")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.isfile(p):
            with open(p, "w") as fh:
                fh.write(TELEMETRY_Q + "\n")
        last = 0.0
        while not self.stop_ev.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=" + TELEMETRY_Q, "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=20)
                with open(p, "a") as fh:
                    fh.write(r.stdout)
            except Exception:                                    # noqa: BLE001
                pass
            if time.time() - last > 30:
                last = time.time()
                ap = self.apps()
                for pid, mb in ap:
                    if mb is not None:
                        self.peak[pid] = max(self.peak.get(pid, 0.0), mb)
                jline(os.path.join(self.root, "log", "gpu_apps.jsonl"), dict(utc=utc(), apps=ap))
            self.stop_ev.wait(self.dt)

    def start(self):
        if self.ok:
            self.th = threading.Thread(target=self._loop, daemon=True)
            self.th.start()
        return self

    def stop(self):
        self.stop_ev.set()
        if self.th:
            self.th.join(timeout=30)


_SQ = dict(t=0.0, v=None)


def conditions(tel=None):
    try:
        with open("/proc/loadavg") as fh:
            la = fh.read().strip()
    except OSError:
        la = None
    if time.time() - _SQ["t"] > 60 and shutil.which("squeue"):
        try:
            host = os.uname().nodename.split(".")[0]
            r = subprocess.run(["squeue", "-w", host, "-h", "-o", "%i %u %C %b"], capture_output=True, text=True, timeout=30)
            _SQ["v"] = r.stdout.strip().splitlines()
        except Exception as ex:                                  # noqa: BLE001
            _SQ["v"] = ["squeue failed: %s" % ex]
        _SQ["t"] = time.time()
    return dict(loadavg=la, node_jobs=_SQ["v"], gpu_apps=(tel.apps() if tel else None))


def gpu_info():
    node = os.uname().nodename if hasattr(os, "uname") else None
    if not shutil.which("nvidia-smi"):
        return dict(gpu_model="none (laptop CPU)", node=node)
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.max.sm,clocks.max.mem,power.limit",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        f = [x.strip() for x in r.stdout.strip().split(",")]
        return dict(gpu_model=f[0], gpu_uuid=f[1], driver=f[2], clocks_max_sm=f[3], clocks_max_mem=f[4], power_limit=f[5],
                    node=node)
    except Exception as ex:                                      # noqa: BLE001
        return dict(gpu_model="unknown (%s)" % ex, node=node)


# ================================================================================================ launching
def log_of(t, root, which):
    sfx = "" if which == "start" or t["phase"] != "price" else "_end"
    return os.path.join(t["croot"] if not sfx else proot(t, root, which), "log", "combo_%s%s.log" % (t["name"], sfx))


def launch(t, root, which, frac, width):
    lg = log_of(t, root, which)
    os.makedirs(os.path.dirname(lg), exist_ok=True)
    os.makedirs(out_of(t, root, which), exist_ok=True)
    fh = open(lg, "a")
    fh.write("\n== s8_combo %s (%s) start %s job %s segment %d\n" % (t["id"], which, utc(), jobid(), segment()))
    fh.flush()
    p = subprocess.Popen(argv_of(t, root, which), env=task_env(t, root, which, frac, width), stdout=fh,
                         stderr=subprocess.STDOUT, cwd=CODE, start_new_session=True)
    return p, fh


def rss_kb(pid):
    tot = 0
    try:
        with open("/proc/%d/task/%d/children" % (pid, pid)) as fh:
            kids = [pid] + [int(x) for x in fh.read().split()]
    except OSError:
        kids = [pid]
    for k in kids:
        try:
            with open("/proc/%d/status" % k) as fh:
                for ln in fh:
                    if ln.startswith("VmHWM:"):
                        tot += int(ln.split()[1])
        except OSError:
            pass
    return tot


def _run_dirs(t, root):
    """folders of the task that hold (or will hold) an end.json: the task OUT, and the folders of its markers"""
    o = out_of(t, root)
    ds = set()
    for m in t["done_rel"]:
        if m.endswith("end.json"):
            ds.add(os.path.dirname(os.path.join(o, m)))
    if t["args"][:1] == ["grid-ladder"]:                         # a grid ladder's rung folders
        ds.update(glob.glob(os.path.join(t["croot"], "runs", "%s_C*" % t["name"])))
    return sorted(ds)


def preserve_partial(t, root):
    for d in _run_dirs(t, root):
        if os.path.isdir(d) and not os.path.isfile(os.path.join(d, "end.json")) and os.listdir(d):
            dst = os.path.join(root, "partial", "seg%d_%s" % (segment(), jobid()), t["camp"],
                               os.path.relpath(d, t["croot"]).replace(os.sep, "__"))
            if not os.path.exists(dst):
                shutil.copytree(d, dst)
                jline(os.path.join(root, "log", "partial.jsonl"), dict(utc=utc(), task=t["id"], src=d, copy=dst))


def stamp(t, root, ginfo, width, rec):
    rows = []
    for d in _run_dirs(t, root):
        s = os.path.join(d, "combo_stamp.json")
        if os.path.isfile(os.path.join(d, "end.json")) and not os.path.isfile(s):
            o = dict(task=t["id"], camp=t["camp"], gpu_model=ginfo.get("gpu_model"), node=ginfo.get("node"), job=jobid(),
                     segment=segment(), width=width, wall_shared=1,
                     wall_note="wall measured with up to %d tasks sharing the card; C uses the Phase 0 alone prices, never "
                               "this wall" % width, task_wall_s=rec.get("wall_s"), utc=utc())
            wjson(s, o)
            rows.append(dict(path=d, **{k: o[k] for k in ("task", "camp", "gpu_model", "node", "job", "segment", "width",
                                                           "wall_shared")}))
    if rows:
        p = os.path.join(root, "combo_runs.csv")
        new = not os.path.isfile(p)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)


# ================================================================================================ Phase 0
def cmd_price0(a):
    """PHASE=price tasks (and, for --set start, PHASE=alone tasks after them), ONE AT A TIME, alone on the card"""
    _need_on()
    which = a.set
    tasks = load_all(a.root)
    sel = [t for t in tasks if t["phase"] == "price" or (which == "start" and t["phase"] == "alone")]
    sel.sort(key=lambda t: (t["phase"] != "price", t["order"]))
    only = set(x for x in os.environ.get("S8_COMBO_ONLY", "").split(";") if x)
    if only:
        sel = [t for t in sel if t["id"] in only]
    by = {t["id"]: t for t in tasks}
    deadline = float(os.environ.get("S8_DEADLINE", "0") or 0)
    tel = Telemetry(a.root, 1.0).start()
    ginfo = gpu_info()
    try:
        for t in sel:
            if task_done(t, which, a.root):
                continue
            if any(not task_done(by[d], "start", a.root) for d in t["after"]):
                say("price0 %s: AFTER not done, skipped" % t["id"])
                continue
            if deadline and time.time() + 1.5 * t["est_s"] > deadline:
                say("price0 %s: does not fit before the deadline" % t["id"])
                break
            for f in t["pcopy"]:                                  # e.g. Phase C's plan.json into the end-set folder (a COPY)
                src, dst = os.path.join(t["croot"], f), os.path.join(proot(t, a.root, which), f)
                if os.path.abspath(src) != os.path.abspath(dst) and not os.path.isfile(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(src, dst)
            ap = tel.apps()
            cond = conditions(tel)
            t0 = time.time()
            p, fh = launch(t, a.root, which, PRICE_MEM_FRAC, 1)
            rc = p.wait()
            fh.close()
            rec = dict(task=t["id"], phase=t["phase"], set=which, rc=rc, wall_s=time.time() - t0, utc=utc(),
                       alone=not ap, gpu_apps_before=ap, conditions=cond, gpu=ginfo, done=task_done(t, which, a.root))
            jline(os.path.join(a.root, "log", "price0.jsonl"), rec)
            say("price0 %s %s rc %d (%.0f s)%s" % (which, t["id"], rc, rec["wall_s"], "" if not ap else " NOT ALONE %s" % ap))
    finally:
        tel.stop()
    left = [t["id"] for t in sel if not task_done(t, which, a.root)]
    wjson(os.path.join(a.root, "done", "price0_%s_%s_%d.json" % (which, jobid(), segment())),
          dict(ok=not left, left=left, gpu=ginfo, utc=utc()))
    return 0 if not left else 3


# ================================================================================================ pool
def pick(tasks, run, by, dead, width, l3, skip):
    n3 = sum(1 for k in run if by[k]["lane"] == "3d")
    n2 = len(run) - n3
    left3 = sum(1 for t in tasks if t["lane"] == "3d" and not task_done(t) and not dead(t["id"]))
    res3 = min(l3, left3)
    if len(run) >= width:
        return None
    for t in tasks:
        if t["id"] in run or t["id"] in skip or task_done(t) or dead(t["id"]):
            continue
        if t["lane"] == "3d" and n3 >= l3:
            continue
        if t["lane"] == "2d" and n2 >= width - res3:
            continue
        if all(task_done(by[d]) for d in t["after"]):
            return t
    return None


def cmd_pool(a):
    _need_on()
    alltasks = load_all(a.root)
    by = {t["id"]: t for t in alltasks}
    tasks = [t for t in alltasks if t["phase"] == "pool"]
    only = set(x for x in os.environ.get("S8_COMBO_ONLY", "").split(";") if x)
    if only:
        tasks = [t for t in tasks if t["id"] in only]
    width = int(a.width or os.environ.get("S8_COMBO_WIDTH") or 2)
    l3 = min(L3, max(1, width - 1))
    att_p = os.path.join(a.root, "log", "attempts.json")
    att = rjson(att_p, {}) or {}
    deadline = float(os.environ.get("S8_DEADLINE", "0") or 0)
    kill_at = float(os.environ.get("S8_COMBO_KILL_AT", "0") or 0) or (deadline + 420 if deadline else 0)
    ginfo = gpu_info()
    wjson(os.path.join(a.root, "log", "segment_%d_%s.json" % (segment(), jobid())),
          dict(gpu=ginfo, width=width, l3=l3, mem2=MEM2, mem3=MEM3, share=SHARE, deadline=deadline, kill_at=kill_at,
               utc=utc(), cpus=os.environ.get("SLURM_CPUS_PER_TASK")))
    tel = Telemetry(a.root, 10.0).start()
    gone = set(k for k, n in att.items() if n >= GIVE_UP)
    dep_skip = {}
    failed_now = set()                                           # failed in this segment: retried in a later one
    seg0 = time.time()
    run = {}
    n0 = sum(task_done(t) for t in tasks)
    say("pool: %d tasks, %d done, width %d (3-D lanes %d), mem %.3f / %.3f, deadline %s" % (
        len(tasks), n0, width, l3, MEM2, MEM3, deadline or "none"))
    stopping = False

    def dead(tid):
        if tid in gone or tid in dep_skip:
            return True
        bad = [d for d in by[tid]["after"] if d in gone or d in dep_skip or gate_failed(by[d]) or (d in by and dead(d))]
        if bad:
            dep_skip[tid] = bad
            return True
        return False

    while True:
        now = time.time()
        if kill_at and now > kill_at and run and not stopping:
            say("kill time: SIGTERM to %d children" % len(run))
            stopping = True
            for p, fh, t0, pk in run.values():
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except OSError:
                    pass
        if not stopping and not (deadline and now > deadline):
            skip = set(failed_now)
            while True:
                t = pick(tasks, run, by, dead, width, l3, skip)
                if t is None:
                    break
                if deadline and now > seg0 + 600 and now + 1.5 * SHARE * t["est_s"] > deadline:
                    skip.add(t["id"])
                    continue
                preserve_partial(t, a.root)
                frac = MEM3 if t["lane"] == "3d" else MEM2
                cond = conditions(tel)
                p, fh = launch(t, a.root, "start", frac, width)
                run[t["id"]] = (p, fh, time.time(), 0)
                jline(os.path.join(a.root, "log", "child_conditions.jsonl"),
                      dict(task=t["id"], pid=p.pid, lane=t["lane"], utc=utc(), **cond))
        if not run:
            break
        time.sleep(2.0)
        for tid in list(run):
            p, fh, t0, pk = run[tid]
            pk = max(pk, rss_kb(p.pid))
            run[tid] = (p, fh, t0, pk)
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            t = by[tid]
            ok = task_done(t)
            rec = dict(task=tid, camp=t["camp"], lane=t["lane"], rc=rc, done=ok, wall_s=time.time() - t0, est_s=t["est_s"],
                       peak_rss_mb=pk / 1024.0, peak_gpu_mb=tel.peak.get(p.pid), utc=utc(), segment=segment(),
                       width=width, stopped=stopping)
            jline(os.path.join(a.root, "log", "pool_rc.jsonl"), rec)
            del run[tid]
            stamp(t, a.root, ginfo, width, rec)
            if not ok and not stopping and rc not in (4, -15):
                att[tid] = att.get(tid, 0) + 1
                failed_now.add(tid)
                wjson(att_p, att)
                if att[tid] >= GIVE_UP:
                    gone.add(tid)
                    say("task %s failed %d times: given up" % (tid, att[tid]))
    tel.stop()
    for t in tasks:
        dead(t["id"])
    n1 = sum(task_done(t) for t in tasks)
    left = [t["id"] for t in tasks if not task_done(t) and t["id"] not in gone and t["id"] not in dep_skip]
    blocked = [x for x in left if any(not task_done(by[d]) and by[d]["phase"] != "pool" for d in by[x]["after"])]
    res = dict(n_tasks=len(tasks), done_before=n0, done_after=n1, left=left, blocked_on_phase0=blocked,
               failed_this_segment=sorted(failed_now), given_up=sorted(gone), dep_skipped=dep_skip,
               width=width, l3=l3, gpu=ginfo, utc=utc())
    wjson(os.path.join(a.root, "done", "pool_seg%d_%s.json" % (segment(), jobid())), res)
    say("pool end: done %d -> %d of %d; left %d, given up %d, dep-skipped %d" % (n0, n1, len(tasks), len(left), len(gone),
                                                                               len(dep_skip)))
    return 4 if left else 0


# ================================================================================================ prices summary
def _med(v):
    s = sorted(v)
    m = len(s)
    return 0.5 * (s[(m - 1) // 2] + s[m // 2]) if m else None


def _norm_set(p):
    """one price file of any block -> dict(dim, ratios {key: (ratio, iqr_over_med, flag)}, f_median_s, f_flag, gpu); keys
    of the file's own price table that the f-pair does not cover (e.g. Phase B's gmres_it_x, solve_setup_x) enter as
    price / c_f of the same file, listed in 'not_fpaired'"""
    out = _norm_set0(p)
    d = rjson(p) or {}
    pt = d.get("prices") if isinstance(d.get("prices"), dict) else None
    if out is not None and pt and pt.get("f"):
        miss = sorted(k for k in pt if k != "f" and k not in out["ratios"] and pt[k] is not None)
        for k in miss:
            out["ratios"][k] = (float(pt[k]) / float(pt["f"]), None, False)
        out["not_fpaired"] = miss
    return out


def _norm_set0(p):
    d = rjson(p)
    if d is None:
        return None
    if "fpair" in d and os.path.basename(p).startswith("prices_"):           # Phase B
        fp = d.get("fpair") or {}
        r = {k: (v.get("ratio"), v.get("iqr_over_med"), v.get("flag")) for k, v in (fp.get("ratios") or {}).items()}
        fs = fp.get("f_stats") or {}
        return dict(dim=2, ratios=r, f_median_s=fs.get("median_s"), f_flag=fs.get("flag"),
                    gpu=(d.get("device") or {}).get("gpu_model") if isinstance(d.get("device"), dict) else d.get("device"))
    if "prices_fpair" in d:                                                    # Phase C (Stage 3 price file + f-pair)
        fp = d["prices_fpair"]
        r = {k: (v.get("ratio"), v.get("iqr_over_med"), v.get("flag")) for k, v in (fp.get("ratios") or {}).items()}
        fs = fp.get("f_stats") or {}
        return dict(dim=2, ratios=r, f_median_s=fs.get("median_s"), f_flag=fs.get("flag"), gpu=d.get("device"))
    if "ratio_to_f" in d:                                                      # cheaper
        raw = d.get("raw") or {}
        r = {}
        for k, v in (raw.get("ratios") or {}).items():
            if k == "f" or not v:
                continue
            med = _med(v)
            s = sorted(v)
            iqr = (s[int(0.75 * (len(s) - 1))] - s[int(0.25 * (len(s) - 1))]) / med if med else None
            r[k] = (med, iqr, bool(iqr is not None and iqr > 0.05))
        return dict(dim=2, ratios=r, f_median_s=_med(raw.get("f_bracket") or []) or (d.get("prices") or {}).get("f"),
                    f_flag=raw.get("flag"), gpu=d.get("device"))
    if "solve_fits" in d:                                                      # re-pricing
        r = {k: (v.get("ratio"), v.get("iqr_over_med"), v.get("flag")) for k, v in d["ratios"].items()}
        fs = d.get("f_stats") or {}
        return dict(dim=int(d["dim"]), ratios=r, f_median_s=fs.get("median_s"), f_flag=fs.get("flag"),
                    gpu=d.get("gpu_model"))
    return None


def cmd_prices(a):
    """ROOT/prices/combo_prices.json + prices.csv: per price task and key the start and end ratio r_k = c_k / c_f, r = the
    median of the two sets (two sets: their mean), flags (round IQR / median > 5 %, |r_end / r_start - 1| > 5 %, f's own
    spread per set), ONE c_f per dimension shared by every set (median of all sets' f medians)"""
    tasks = [t for t in load_all(a.root) if t["phase"] == "price"]
    sets, fdim = {}, {}
    for t in tasks:
        fs = {w: os.path.join(out_of(t, a.root, w), t["done_rel"][0]) for w in ("start", "end")}
        s, e = _norm_set(fs["start"]), _norm_set(fs["end"])
        if s is None and e is None:
            continue
        dim = (s or e)["dim"]
        for x in (s, e):
            if x and x.get("f_median_s"):
                fdim.setdefault(dim, []).append(float(x["f_median_s"]))
        rows = {}
        for k in sorted(set((s or {}).get("ratios", {})) | set((e or {}).get("ratios", {}))):
            rs = ((s or {}).get("ratios") or {}).get(k, (None, None, None))
            re_ = ((e or {}).get("ratios") or {}).get(k, (None, None, None))
            vals = [v for v in (rs[0], re_[0]) if v is not None]
            diff = (re_[0] / rs[0] - 1.0) if (rs[0] and re_[0] is not None) else None
            rows[k] = dict(r_start=rs[0], r_end=re_[0], r=(sum(vals) / len(vals) if vals else None), iqr_start=rs[1],
                           iqr_end=re_[1], flag_spread=bool(rs[2] or re_[2]),
                           flag_start_end=bool(diff is not None and abs(diff) > 0.05), start_end_rel=diff, n_sets=len(vals))
        sets[t["id"]] = dict(dim=dim, camp=t["camp"], keys=rows,
                             not_fpaired=sorted(set((s or {}).get("not_fpaired") or []) | set((e or {}).get("not_fpaired") or [])), f_flag_start=(s or {}).get("f_flag"),
                             f_flag_end=(e or {}).get("f_flag"), f_median_start_s=(s or {}).get("f_median_s"),
                             f_median_end_s=(e or {}).get("f_median_s"), gpu=(s or e).get("gpu"), files=fs)
    cf = {dim: _med(v) for dim, v in fdim.items()}
    for st in sets.values():
        c = cf.get(st["dim"])
        st["prices_shared_cf"] = {k: (r["r"] * c if (r["r"] is not None and c) else None) for k, r in st["keys"].items()}
        st["prices_shared_cf"]["f"] = c
    flagged = sorted("%s|%s" % (n, k) for n, st in sets.items() for k, r in st["keys"].items()
                     if r["flag_spread"] or r["flag_start_end"])
    out = dict(c_f_shared_by_dim={str(k): v for k, v in cf.items()}, sets=sets, flagged=flagged,
               f_flagged=sorted(n for n, st in sets.items() if st["f_flag_start"] or st["f_flag_end"]),
               rule="r = median of the start and end sets (two sets: their mean); price = r x c_f(dim), c_f shared by every "
                    "set of that dimension; flags: round IQR / median > 5 %, |r_end / r_start - 1| > 5 %", utc=utc())
    wjson(os.path.join(a.root, "prices", "combo_prices.json"), out)
    with open(os.path.join(a.root, "prices", "prices.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("set", "camp", "dim", "key", "r_start", "r_end", "r", "price_s_shared_cf", "c_f_shared_s", "iqr_start",
                    "iqr_end", "start_end_rel", "flag_spread", "flag_start_end", "gpu"))
        for n, st in sorted(sets.items()):
            for k, r in sorted(st["keys"].items()):
                w.writerow((n, st["camp"], st["dim"], k, r["r_start"], r["r_end"], r["r"], st["prices_shared_cf"].get(k),
                            cf.get(st["dim"]), r["iqr_start"], r["iqr_end"], r["start_end_rel"], int(r["flag_spread"]),
                            int(r["flag_start_end"]), st["gpu"]))
    say("prices: %d sets, c_f shared %s, %d flagged keys" % (len(sets), out["c_f_shared_by_dim"], len(flagged)))
    return 0


def cmd_recost(a):
    """C of every finished run from its ledger counts x the combo prices (shared c_f): ROOT/recost/recost.csv beside the
    runner's own C (no runner record rewritten).  Stage 3 / Stage 4 production: S8_COMBO_STAGE_CSV '3=<runs.csv>;4=...'
    (read only; their counts_json column)"""
    if K8 not in sys.path:
        sys.path.insert(0, K8)
    import s8_stage3  # noqa: F401
    import s8_st3_post as PST
    import s8_cheap as SC
    cp = rjson(os.path.join(a.root, "prices", "combo_prices.json"))
    if not cp:
        raise SystemExit("s8_combo: no prices/combo_prices.json (prices first)")

    def pr(name):
        st = cp["sets"].get(name)
        return {k: v for k, v in st["prices_shared_cf"].items() if v is not None} if st else None
    rows = []

    def add(block, path, runner_C, counts, prices, cheap=False):
        if not counts or not prices:
            return
        if cheap:
            w = SC.work(counts, prices)
            C, miss = w["C"], w["unpriced"]
        else:
            main, _ = PST.split_counts(counts)
            C, miss = PST.price(main, prices)
        rows.append(dict(block=block, path=path, C_runner=runner_C, C_combo=C, unpriced=";".join(sorted(miss or []))))
    ob, og = os.environ.get("OUTB", ""), os.environ.get("OUTG", "")
    for e_p in sorted(glob.glob(os.path.join(ob, "B*", "*", "end.json"))):
        e = rjson(e_p, {})
        add("phaseB", os.path.dirname(e_p), (e.get("work") or {}).get("C"), e.get("ledger"), pr("phaseB:price_%s" % e.get("arm")))
    for e_p in sorted(glob.glob(os.path.join(og, "runs", "*", "end.json"))):
        e = rjson(e_p, {})
        if e.get("lin") in LOCKED_LIN:          # the locked-L lane's runs: Stage-3-style ledger -> Stage 3 L_lock prices
            add("grid", os.path.dirname(e_p), (e.get("work") or {}).get("C"), e.get("ledger"),
                pr("reprice:S3_%s_D%g" % (LOCKED_PK[e["lin"]], GRID_D.get(e.get("case"), 10.0))))
            continue
        add("grid", os.path.dirname(e_p), (e.get("work") or {}).get("C"), e.get("ledger"), pr("gridprep:price_K2"), cheap=True)
    for spec in [x for x in os.environ.get("S8_COMBO_STAGE_CSV", "").split(";") if x]:
        st, path = spec.split("=", 1)
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("counts_json") and not dropped(r["D"]):
                    add("S%s" % st, "%s#%s" % (path, r["id"]), r.get("C"), json.loads(r["counts_json"]),
                        pr("reprice:S%s_%s_D%g" % (st, PK[r["part"]], float(r["D"]))))
    out = os.path.join(a.root, "recost", "recost.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=("block", "path", "C_runner", "C_combo", "unpriced"))
        w.writeheader()
        w.writerows(rows)
    say("recost: %d runs -> %s" % (len(rows), out))
    return 0


def cmd_post(a):
    """each block's own tables by its own script (unchanged), the Stage 4 report without the dropped D (new folder), then
    prices + recost"""
    _need_on()
    rcs = {}
    lg = os.path.join(a.root, "log", "post.log")
    os.makedirs(os.path.dirname(lg), exist_ok=True)
    base = dict(os.environ)

    def run(name, argv, extra=None):
        env = dict(base)
        for k in UNSET:
            env.pop(k, None)
        env.update(extra or {})
        with open(lg, "a") as fh:
            fh.write("\n== %s %s\n" % (name, utc()))
            fh.flush()
            rcs[name] = subprocess.call(argv, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=CODE)
    ob, og = os.environ.get("OUTB"), os.environ.get("OUTG")
    if ob and os.path.isdir(ob):
        run("phaseB collect", [PY, "-B", os.path.join(K8, "s8_lref_collect.py"), os.path.join(ob, "runs.csv")] +
            [os.path.join(ob, s) for s in ("B1", "B2", "B3") if os.path.isdir(os.path.join(ob, s))])
    if og and os.path.isdir(os.path.join(og, "runs")):
        cenv = dict(S8_CHEAP="on", S8_PRICE_FPAIR="on", S8_CHEAP_PRICES=os.path.join(og, "prices"))
        run("grid collect", [PY, "-B", os.path.join(CODE, os.environ.get("S8_GRID_ENTRY", REL8 + "s8_cheap.py")), "collect",
                             "--root", os.path.join(og, "runs"), "--csv", os.path.join(og, "runs.csv")], cenv)
    s4 = [x for x in os.environ.get("S8_COMBO_S4_OUTS", "").split(";") if x]
    if s4:
        run("stage4 report", [PY, "-B", os.path.join(HERE, "s8_combo_s4post.py"), "--dest",
                              os.path.join(a.root, "stage4_report")] + ["--out=%s" % o for o in s4])
    try:
        rcs["prices"] = cmd_prices(a)
        rcs["recost"] = cmd_recost(a)
    except SystemExit as ex:
        rcs["prices/recost"] = str(ex)
    if os.environ.get("S8_COMBO_WORK", "on") != "off":
        try:
            rcs["work"] = cmd_work(a)
        except Exception as ex:                  # noqa: BLE001  (a report table; recorded, never fatal to the job)
            rcs["work"] = "%s: %s" % (type(ex).__name__, ex)
    wjson(os.path.join(a.root, "done", "post_%s_%d.json" % (jobid(), segment())), dict(rc=rcs, utc=utc()))
    say("post: %s" % rcs)
    return 0


def cmd_work(a):
    """SPEC_5 section 1 work tables (s8_combo_work.py) -> ROOT/work/: every run keyed by (d, case, D, linear part,
    scheme, rule set), C at 1e-6 / 1e-8 / 1e-10 with the ratios to the best on the same linear part and to the best
    overall, HERM passes / q / no-fallback Courant.  Read only; on by default in post (S8_COMBO_WORK=off skips it)"""
    import s8_combo_work as W
    ob, og = os.environ.get("OUTB", ""), os.environ.get("OUTG", "")
    st = [tuple(x.split("=", 1)) for x in os.environ.get("S8_COMBO_STAGE_CSV", "").split(";") if x]
    s4 = [x for x in os.environ.get("S8_COMBO_S4_OUTS", "").split(";") if x]
    W.build(a.root, phaseb=(os.path.join(ob, "runs.csv") if ob else None), grid=(og or None), stages=st, s4outs=s4,
            recost=os.path.join(a.root, "recost", "recost.csv"))
    if os.environ.get("S8_COMBO_PAPER", "on") != "off":   # SPEC_12 2: the paper's d = 2 tables -> ROOT/paper/ (new files
        try:                                            # only; work/ untouched; never changes this function's rc)
            import s8_combo_paper as P
            P.build(a.root, grid=(og or None), stages=st, s4outs=s4, recost=os.path.join(a.root, "recost", "recost.csv"))
        except Exception as ex:                          # noqa: BLE001  (a report table; recorded, never fatal)
            os.makedirs(os.path.join(a.root, "paper"), exist_ok=True)
            wjson(os.path.join(a.root, "paper", "paper_error.json"), dict(error="%s: %s" % (type(ex).__name__, ex), utc=utc()))
    return 0


# ================================================================================================ dry / estimate
def simulate(tasks, width, l3):
    """list-schedule the pool tasks with the pool's own pick rule on shared walls (EST x SHARE)"""
    by = {t["id"]: t for t in tasks}
    done = set(t["id"] for t in tasks if t["phase"] != "pool" or task_done(t))
    left = [t for t in tasks if t["id"] not in done]
    run, now, fin = {}, 0.0, {}
    while left or run:
        while len(run) < width:
            n3 = sum(1 for k in run if by[k]["lane"] == "3d")
            res3 = min(l3, sum(1 for x in left if x["lane"] == "3d") + n3)
            pk = None
            for x in left:
                if x["lane"] == "3d" and n3 >= l3:
                    continue
                if x["lane"] == "2d" and len(run) - n3 >= width - res3:
                    continue
                if all(d in done for d in x["after"]):
                    pk = x
                    break
            if pk is None:
                break
            left.remove(pk)
            run[pk["id"]] = now + pk["est_s"] * SHARE
        if not run:
            break
        k = min(run, key=run.get)
        now = run.pop(k)
        done.add(k)
        fin[k] = now
    return now, fin


def cmd_dry(a):
    tasks = load_all(a.root)
    width = int(a.width or os.environ.get("S8_COMBO_WIDTH") or 12)
    l3 = min(L3, max(1, width - 1))
    mk, fin = simulate(tasks, width, l3)
    by = {}
    for t in tasks:
        if t["phase"] == "pool" and not task_done(t):
            by.setdefault(t["camp"], []).append(t["est_s"])
    pz = sum(t["est_s"] for t in tasks if t["phase"] in ("price", "alone") and not task_done(t))
    pe = sum(t["est_s"] for t in tasks if t["phase"] == "price")
    res = dict(n_tasks=len(tasks), n_pool=sum(t["phase"] == "pool" for t in tasks),
               n_price=sum(t["phase"] == "price" for t in tasks), n_alone=sum(t["phase"] == "alone" for t in tasks),
               n_done=sum(task_done(t) for t in tasks), width=width, share=SHARE,
               pool_alone_gpu_h_by_camp={c: round(sum(v) / 3600, 2) for c, v in by.items()},
               pool_alone_gpu_h=round(sum(sum(v) for v in by.values()) / 3600, 2), pool_makespan_h=round(mk / 3600, 2),
               phase0_start_h=round(pz / 3600, 2), phase0_end_h=round(pe / 3600, 2),
               longest_pool_task=max(((t["est_s"], t["id"]) for t in tasks if t["phase"] == "pool"), default=None))
    res["job_wall_h"] = round(res["pool_makespan_h"] + res["phase0_start_h"] + res["phase0_end_h"] + 0.3, 2)
    print(json.dumps(res, indent=1))
    return 0


def cmd_count(a):
    """the number of finished tasks of every phase (start set) -- the job script's progress guard"""
    print(sum(task_done(t, "start", a.root) for t in load_all(a.root)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("lists", "price0", "pool", "budget", "post", "prices", "recost", "work", "dry",
                                           "count"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--set", default="start", choices=("start", "end"))
    ap.add_argument("--width", type=int, default=0)
    a = ap.parse_args(argv)
    return dict(lists=cmd_lists, price0=cmd_price0, pool=cmd_pool, budget=cmd_budget, post=cmd_post, prices=cmd_prices, recost=cmd_recost,
                work=cmd_work, dry=cmd_dry, count=cmd_count)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
