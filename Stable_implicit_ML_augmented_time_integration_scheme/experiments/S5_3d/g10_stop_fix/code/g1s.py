"""g1s.py -- the g10 unified-stop 3-D GPU job (spec experiments/S5_3d/spec/G10_STOP_FIX_spec.md v2.1, Sanaa 8 Nov "build
now and submit asap"; decisions ../LOG.md).  ONE arm, plain Picard + halves (rhem3 preset 'g10s', hfa arm 'g10s_plain'): one stop
rule for full steps and pieces, F(q) |D_k| <= 0.1 e_ref (accepted full-step estimates only) or F(q) |D_k| <= 1e-10 (1 + |u^P|).
Control = the production g10_plain rows of the lean jobs (run_ltj2 high q, run_ltj1t low q), NOT rerun.  NO comparator runs:
the equal-error search uses the STORED comparator runs only ('not bracketed' where a stored pair is missing).

Built on lean_two_jobs (ltj.py, wrapped in-process, never edited): the scheduler (memory admission), the stamped tree
first on sys.path, record-only pre-science checks, the per-step probe / finiteness guard, the tree-check exit line.
Every task process wires the way its case needs: KHr_64 / TGVL_64 = ltj job '2' scope; SHV_64 / TGC_64 = ltj job '1'
(ljc, LTJ_CASE_ROOT = this job's staged copy of the lean setup records).  One in-process fix of ltj (record):
Monitor.dump crashed when the FIRST observed state was already non-finite (self.last None; lean job 28251823's TGVL RK3
search died on it at N 2): the 'last clean' entry is then recorded as not saved, exactly as its own code intended.

Commands
  python -B g1s.py stage  --out OUT --work W --case-root CR --price-root-lq PL [--src-out2 ..] [--src-out1 ..]
                          [--src-pool ..]                                      (no jax; idempotent; copies / symlinks)
  python -B g1s.py config --py PY --out OUT --work W --case-root CR --code-root D --write F [--max-procs ..]   (no jax)
  <jax py> -B g1s.py fpcheck --out OUT --work W --case C     record only: fingerprint + flux d vs the stored records
  <jax py> -B g1s.py arms --out OUT --work W --case C --arm g10s_plain --rungs R --window-h W   (hfa arms via ltj)
  <jax py> -B g1s.py armsmoke --out O --work W --arm A        (CPU dry run) hfa's real arms entry point, TGV16 toy
                                                               (N 8; g10s: two injected fallbacks, so pieces exist)
  python -B g1s.py dryfake --out O                             (CPU dry run) stored control rows as 'new' rows (tagged)
  python -B g1s.py verify --out O [--toy-case TGV16]           (no jax) the written records carry every required quantity
  python -B g1s.py report --out OUT --price-root-hq P --price-root-lq PL [--final]        (no jax) md/G10_STOP_FIX.md
  python -B g1s.py noise ROW.json ...                          (no jax) the per-pass contraction table of stored rows
  python -B g1s.py chains ROW.json ...                         (no jax) the fallback chains of stored rows
Exit 0 ok; 1 failed; 2 refused."""
import hashlib
import json
import math
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                    # the stamped tree FIRST (lean D10), before any import
    sys.path.remove(SI)
sys.path.insert(0, SI)
_LTJ = os.path.join(S5, "lean_two_jobs", "code")
if _LTJ not in sys.path:
    sys.path.insert(0, _LTJ)
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import ltj as L  # noqa: E402  (sfc -> foc -> lowq -> hfa ... no jax)

S, F, H = L.S, L.F, L.H
CAMP = H.CAMPAIGN
ARM = "g10s_plain"
PRESET = "g10s"
CONTROL_ARM = "g10_plain"
# the short GPU check of the floor issue (Sanaa 8 Nov, env G1S_CHECK=1): g10s on chosen rungs + tight controls = g10s with the
# relative test disabled and the floor tightened (the error left once the iteration error is removed)
CHECK = os.environ.get("G1S_CHECK") == "1"
TIGHT_ARMS = {"g10s_tight12_plain": 1e-12, "g10s_tight11_plain": 1e-11}
for _a, _f in TIGHT_ARMS.items():
    H.ARMS[_a] = dict(net=False, substep_net="off",
                      opts={"preset": "g10s", "preset_override": {"newton_tol": _f, "piece_floor": _f}}, floorfix=True,
                      continue_on_break=True, words="tight control: g10s, relative test disabled, floor %g" % _f)
CHECK_RUNGS = {"KHr_64": dict(main=(80, 40, 20), tight12=(80, 20), tight11=(80, 20)),
               "TGVL_64": dict(main=(80, 40, 20), tight12=(80,), tight11=(80,)),
               "TGC_64": dict(main=(1821, 1300, 929), tight12=(1300,), tight11=()),
               "SHV_64": dict(main=(2506, 1790), tight12=(2506,), tight11=())}
FLOOR = 1e-10
MAIN = os.environ.get("HFA_MAIN_ROOT") or os.path.join(os.path.expanduser("~"),
                                                        "Stable_implicit_ML_augmented_time_integration_scheme")
LEAN_POOL = "/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs"
OLD_HQ_PRICES = os.path.join(MAIN, "experiments", "S5_3d", "fullT_group_meeting_plots_3d", "run_fullT3d", "prices",
                             "cost_breakeven_3d_like_1d")
# the four cases: the lean job that ran the control, its run folder, the ladder (high q: ltj SPEC_LADDERS; low q: auto =
# the lean setup record via ljc, expected = run_ltj1t's stored ladder records, checked at config time, record only)
CASES = {
    "KHr_64": dict(job="2", run="run_ltj2", window=2000, rungs=L.SPEC_LADDERS["KHr_64"][1]),
    "TGVL_64": dict(job="2", run="run_ltj2", window=2000, rungs=L.SPEC_LADDERS["TGVL_64"][1]),
    "SHV_64": dict(job="1", run="run_ltj1t", window="auto", rungs="auto", expect_window=56129,
                   expect_rungs=(3508, 2506, 1790, 1278, 913, 652, 466, 333, 238, 170, 121, 87, 62, 44, 32, 23, 16, 12,
                                 11, 8, 6, 4)),
    "TGC_64": dict(job="1", run="run_ltj1t", window="auto", rungs="auto", expect_window=29130,
                   expect_rungs=(1821, 1300, 929, 663, 474, 339, 242, 173, 157, 123, 112, 80, 57)),
}
COMPS = ("rk3", "rk4", "ark3", "ark4")                   # cold, one variant each (the lean jobs' columns)
NORMS = (("rel_l2", "err_T_rel_l2"), ("scheme", "err_T_scheme_norm"))
DECLARED_MIB = {"fpcheck": 8192, "arms_plain": 10240, "gen": 16384, "n2sf_seed": 1024, "table": 1024}


class Refused(Exception):
    pass


def say(msg):
    print("[g1s %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jroot(out):
    return os.path.join(out, "json", CAMP)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=repr)
        fh.write("\n")
    os.replace(tmp, p)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------------------------------------ in-process fixes
def _dump_fixed(self, t, u):
    """ltj.Monitor.dump with the first-state case handled: self.last None (the first observed state is already
    non-finite) -> the 'last clean' entry is recorded as not saved (ltj's own branch), instead of a TypeError (which
    turned a blow-up into a CODE ERROR and, after 2 tries, killed lean job 28251823's TGVL RK3 search at N 2)"""
    if self.last is None:
        self.last = (None, None)
        try:
            return _ORIG_DUMP(self, t, u)
        finally:
            self.last = None
    return _ORIG_DUMP(self, t, u)


_ORIG_DUMP = L.Monitor.dump
if getattr(L.Monitor.dump, "_g1s", None) is None:
    _dump_fixed._g1s = True
    L.Monitor.dump = _dump_fixed


def check_arm(arm):
    """only the stop-fix arm runs in this job (the control is never rerun); the check job adds the tight controls"""
    if arm in TIGHT_ARMS:
        if not CHECK:
            raise Refused("arm %s: only in the check job (G1S_CHECK=1)" % arm)
        return H.ARMS[arm]
    if arm != ARM:
        raise Refused("arm %r: this job runs %s only (the control g10_plain rows are the lean jobs', not rerun)" % (
            arm, ARM))
    spec = H.ARMS.get(ARM)
    if not spec or (spec.get("opts") or {}).get("preset") != PRESET or spec.get("net") or spec.get("substep_net") != "off":
        raise Refused("hfa.ARMS[%r] is not plain Picard with preset %r (%s)" % (ARM, PRESET, spec))
    from integrators.scheme import rhem3 as R3
    sw = R3.preset_switches(PRESET)
    if not (sw.get("newton_tol") == FLOOR and sw.get("piece_floor") == FLOOR and sw.get("stop_unified") == "on"
            and sw.get("piece_stop_cap") is None):
        raise Refused("rhem3 preset %s is not the unified stop: %s" % (PRESET, sw))
    return spec


# ------------------------------------------------------------------------------------------------ stage (no jax)
def _under(p, root):
    p, root = os.path.realpath(p), os.path.realpath(root)
    return p == root or p.startswith(root.rstrip(os.sep) + os.sep)


class Stager:
    """every write goes through here: refused unless the destination lies under one of the destination roots and under
    none of the source roots (a symlink is a destination entry pointing INTO a source: allowed, never written through)"""

    def __init__(self, dst_roots, src_roots):
        self.dst_roots, self.src_roots = [os.path.realpath(x) for x in dst_roots], [os.path.realpath(x) for x in src_roots]
        for d in self.dst_roots:
            for s in self.src_roots:
                if _under(d, s) or _under(s, d):
                    raise Refused("stage: destination root %s and source root %s overlap" % (d, s))
        self.items, self.refused = [], []
        self.symlink, self.islink, self.target = os.symlink, os.path.islink, os.path.realpath    # (laptop tests: no privilege)

    def _check_dst(self, dst):
        par = os.path.dirname(os.path.abspath(dst))
        os.makedirs(par, exist_ok=True)
        rp = os.path.join(os.path.realpath(par), os.path.basename(dst))
        # the LEAF is never resolved (job 28376919 restart, 8 Nov: the stage's own symlink WORK/reference/<case> -> the lean
        # pool resolved into a source root, so the requeued stage refused its own earlier link)
        inside = lambda r: rp == r or rp.startswith(r.rstrip(os.sep) + os.sep)          # noqa: E731
        if not any(inside(d) for d in self.dst_roots) or any(inside(s) for s in self.src_roots):
            raise Refused("stage: refusing to write %s (outside the destination roots or inside a source)" % dst)
        return rp

    def copy(self, src, dst, what):
        """byte copy (tmp + rename), never overwritten: an existing copy with other bytes than the source -> recorded
        as 'source changed' and left as it is (stored runs are write-once)"""
        self._check_dst(dst)
        if os.path.lexists(dst):                         # a restart: same size = the earlier copy (sha recorded then)
            ss, sd = os.path.getsize(src), (os.path.getsize(dst) if os.path.isfile(dst) else None)
            if ss == sd:
                self.items.append(dict(kind="copy", src=src, dst=dst, size=ss, what=what,
                                       status="kept (same size; sha recorded by the stage that copied it)"))
                return False
            hs, hd = sha_file(src), (sha_file(dst) if os.path.isfile(dst) else None)
            self.refused.append(dict(src=src, dst=dst, sha_src=hs, sha_dst=hd,
                                     note="SOURCE CHANGED since the first copy: not overwritten"))
            self.items.append(dict(kind="copy", src=src, dst=dst, sha256=hd, size=sd, what=what,
                                   status="kept (SOURCE CHANGED since the first copy: not overwritten)"))
            return False
        hs = sha_file(src)
        tmp = "%s.g1s_tmp.%d" % (dst, os.getpid())
        shutil.copyfile(src, tmp)
        if sha_file(tmp) != hs:
            os.remove(tmp)
            raise Refused("stage: copy of %s changed under the copy (source being written?)" % src)
        os.replace(tmp, dst)
        self.items.append(dict(kind="copy", src=src, dst=dst, sha256=hs, size=os.path.getsize(src), what=what,
                               status="new"))
        return True

    def link(self, src, dst, what):
        """a symlink dst -> src (read-only input: no task of this job writes into it)"""
        self._check_dst(dst)
        if self.islink(dst):
            if self.target(dst) != os.path.realpath(src):
                raise Refused("stage: %s already links to %s, not %s" % (dst, self.target(dst), src))
            st = "kept"
        elif os.path.exists(dst):
            raise Refused("stage: %s exists and is not a symlink" % dst)
        else:
            self.symlink(src, dst)
            st = "new"
        self.items.append(dict(kind="symlink", src=src, dst=dst, what=what, status=st,
                               n_files=len(os.listdir(src)) if os.path.isdir(src) else None))


SKIP_SUFFIX = (".error.json", ".attempts.json")


def _json_ok(p):
    if p.endswith(SKIP_SUFFIX) or ".tmp" in os.path.basename(p) or not p.endswith(".json"):
        return False
    try:
        with open(p, encoding="utf-8") as fh:
            json.load(fh)
        return True
    except (OSError, ValueError):
        return False


def snapshot_dirs(src_j):
    """(relative dir, words) of the stored folders the report reads (control rows, stored comparator runs + their
    stability / match records)"""
    out = []
    for sub in ("runs", "cmp", "ark3", "cmpmatch", "match", "match_scheme", "ladders"):
        d = os.path.join(src_j, sub)
        if os.path.isdir(d):
            out.append(sub)
    return out


def stage(a):
    """populate this job's roots from the lean jobs (idempotent).  Copied: the reference records (OUT), the low-q setup
    records + start states (case root), the low-q L40S price tables, and a SNAPSHOT of the stored runs the report
    reads (control rows, comparator runs, ARK3 runs, stability / match records; error / attempts rows never).  Symlinked
    (read only, nothing of this job writes there: no ref / cmp task exists): WORK/reference/<case> -> the lean pool's
    reference grid.  Never written: anything under the lean OUT run folders or the lean pool."""
    src_out = {"run_ltj2": a.src_out2, "run_ltj1t": a.src_out1}
    src_pool = a.src_pool
    snap = [os.environ[SNAP_ENV]] if os.environ.get(SNAP_ENV) else []
    stg = (getattr(a, "stager", None) or Stager)([a.out, a.work, a.case_root, a.price_root_lq] + snap,
                                                 [x for x in list(src_out.values()) + [src_pool, a.old_hq_prices] if x])
    t0 = utc()
    for c, d in CASES.items():
        sj = jroot(src_out[d["run"]])
        p = os.path.join(sj, "reference", "%s.json" % c)
        if not os.path.isfile(p):
            stg.refused.append(dict(src=p, note="reference record missing: the case is refused at run time"))
            continue
        stg.copy(p, os.path.join(jroot(a.out), "reference", "%s.json" % c), "reference record (%s)" % d["run"])
        g = os.path.join(src_pool, "work", d["run"], "reference", c)
        if os.path.isdir(g):
            stg.link(g, os.path.join(a.work, "reference", c), "reference grid h4_*.npy (%s, read only)" % d["run"])
        else:
            stg.refused.append(dict(src=g, note="reference grid missing: the case is refused at run time"))
        if d["job"] == "1":
            cs = os.path.join(src_pool, "cases", d["run"], c)
            for root, _ds, fs in os.walk(cs):
                for f in sorted(fs):
                    sp = os.path.join(root, f)
                    if ".tmp" in f:
                        continue
                    stg.copy(sp, os.path.join(a.case_root, c, os.path.relpath(sp, cs)), "lean setup (%s)" % d["run"])
    pr = os.path.join(src_pool, "prices", "run_ltj1t")
    for root, _ds, fs in os.walk(pr):
        for f in sorted(fs):
            if ".tmp" not in f:
                sp = os.path.join(root, f)
                stg.copy(sp, os.path.join(a.price_root_lq, os.path.relpath(sp, pr)), "low-q L40S price table (run_ltj1t)")
    nsnap = {}
    for run, so in src_out.items():
        sj = jroot(so)
        n = 0
        for sub in snapshot_dirs(sj):
            for root, _ds, fs in os.walk(os.path.join(sj, sub)):
                for f in sorted(fs):
                    sp = os.path.join(root, f)
                    if not _json_ok(sp):
                        continue
                    rel = os.path.relpath(sp, sj)
                    top = rel.split(os.sep)
                    if top[0] == "runs" and not top[1].startswith(CONTROL_ARM):
                        continue                         # the control rows only (no net arms)
                    stg.copy(sp, os.path.join(snap_root(a.out, run), "json", CAMP, rel), "snapshot %s" % run)
                    n += 1
        nsnap[run] = n
    man = dict(utc_start=t0, utc_end=utc(), job=os.environ.get("SLURM_JOB_ID"),
               restart=os.environ.get("SLURM_RESTART_COUNT"), sources=dict(out=src_out, pool=src_pool),
               destinations=dict(out=a.out, work=a.work, case_root=a.case_root, price_root_lq=a.price_root_lq,
                                 snapshot=snap_root(a.out, "")),
               snapshot_files=nsnap, n_items=len(stg.items),
               bytes_copied_new=sum(x.get("size", 0) for x in stg.items if x["kind"] == "copy" and x["status"] == "new"),
               bytes_copied_total=sum(x.get("size", 0) for x in stg.items if x["kind"] == "copy"),
               refused=stg.refused, items=stg.items,
               rule="read-only sources: copies are tmp + rename into this job's roots, never overwritten; symlinks only "
                    "to read-only inputs (reference grids); error / attempts rows never copied (lean job 2's RK4 rows "
                    "were refused after 2 ImportError tries of the old tree)")
    seg = "%s_%s" % (os.environ.get("SLURM_JOB_ID") or "nojob", os.environ.get("SLURM_RESTART_COUNT") or "0")
    mp = os.path.join(jroot(a.out), "g1s_stage", "STAGE_%s.json" % seg)
    wjson(mp, man)
    say("stage: %d items (%d new copies, %.1f MB new, %.1f MB total copied), snapshot %s, %d refused -> %s" % (
        len(stg.items), sum(1 for x in stg.items if x["status"] == "new" and x["kind"] == "copy"),
        man["bytes_copied_new"] / 1e6, man["bytes_copied_total"] / 1e6, nsnap, len(stg.refused), mp))
    return 0


SNAP_ENV = "G1S_SNAP"                                    # the snapshot root (the job: the pool; default OUT/snapshot)


def snap_root(out, run):
    return os.path.join(os.environ.get(SNAP_ENV) or os.path.join(out, "snapshot"), run)


# ------------------------------------------------------------------------------------------------ config (no jax)
def _tight_stop(arm):
    """tight control: the relative test off (the unified stop sees no e_ref), the floor from the arm's preset_override"""
    from integrators.scheme import rhem3 as R3
    orig = R3.stop_unified
    R3.stop_unified = lambda q, nD, e_ref, nu, theta, floor: orig(q, nD, None, nu, theta, floor)
    say("%s: relative test DISABLED (rhem3.stop_unified sees no e_ref), floor %g" % (arm, TIGHT_ARMS[arm]))


def n2sf_out():
    return os.environ.get("N2SF_OUT") or os.path.join(MAIN, "experiments", "S5_3d", "nn2_smoothflux_retrain", "run_n2sf")


def n2sf_rows_root():
    """the KH / TGV g10s_plain rows of this job: written by the retrain's gen --phase out (the rows' json/<camp> root)"""
    # Part 1 (Sanaa 8 Nov "split the job"): KH / TGV rows are this job's own; the retrain's rows are read only when Part 2 sets this
    return os.path.join(n2sf_out(), "gen", "out", "json", CAMP) if os.environ.get("G1S_USE_N2SF_ROWS") == "1" else os.path.join(os.sep, "nonexistent_g1s_part1")


def n2sf_env(wc):
    """the retrain's gen / seed environment (nn2_smoothflux_retrain/code/n2sf_body.sh; run_ltj2 read only)"""
    P_ = "/orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain"
    Ln = os.environ.get("N2SF_POOL_BASE") or P_
    return {"FOC_WALL_CONDITION": wc, "LTJ_JOB": "2", "N2SF_OUT": n2sf_out(),
            "N2SF_POOL": os.environ.get("N2SF_POOL") or os.path.join(Ln, "run_n2sf"),
            "N2SF_SRC_OUT": os.environ.get("N2SF_SRC_OUT") or os.path.join(MAIN, "experiments", "S5_3d", "lean_two_jobs", "run_ltj2"),
            "N2SF_SRC_WORK": os.environ.get("N2SF_SRC_WORK") or os.path.join(LEAN_POOL, "work", "run_ltj2"),
            "N2SF_PRICE_ROOT": OLD_HQ_PRICES, "FOC_LASTFIELD": os.path.join(Ln, "lastfield", "run_n2sf"),
            "LTJ_MON": os.path.join(Ln, "monitor", "run_n2sf"), "LTJ_DUMP": os.path.join(Ln, "dumps", "run_n2sf")}


def task_config(a):
    """spec v2.3: the floor-check rungs and the tight controls first, then the full ladders.  KH / TGV plain: the retrain's gen
    --phase out (its recorder, the full ladder); SHV / TGC: this job's arms.  A mid-job table once the check tasks are done"""
    py, me = a.py, os.path.abspath(__file__)
    Lc = lambda *x: [py, "-B", me] + [str(y) for y in x]                    # noqa: E731
    base = ["--out", a.out, "--work", a.work]
    T = []
    wc = "shared GPU (g10 stop-fix job: up to %d processes on one L40S, admitted by measured memory)" % a.max_procs
    # KH / TGV plain run from the retrain's deployed tree (G1S_N2SF_TREE, default this tree): same g10s bytes, its recorder
    n2tree = os.environ.get("G1S_N2SF_TREE") or a.code_root
    n2 = [py, "-B", os.path.join(n2tree, "experiments", "S5_3d", "nn2_smoothflux_retrain", "code", "n2sf.py")]
    nenv = n2sf_env(wc)
    nenv["S5_CODE_ROOT"] = n2tree
    for k_, f_ in (("HFA_MAINCHAIN", "hfa_mainchain.sha256"), ("HFA_MAINALL", "hfa_mainall.sha256")):
        nenv[k_] = os.path.join(n2tree, "experiments", "S5_3d", "halves_fullT_vs_ark3", "code", f_)

    def addn(tid, typ, cmds, deps=(), **kw):
        T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=dict(nenv), cwd=n2tree, exclusive=False,
                      log=os.path.join(a.out, "log", "task_%s.log" % tid.replace(":", "_")), **kw))
    if os.environ.get("G1S_PART2") == "1":               # Part 2 (Sanaa 8 Nov): the KH / TGV g10s ladders through the retrain's gen
        if not os.environ.get("G1S_N2SF_TREE"):
            raise Refused("Part 2 needs G1S_N2SF_TREE (the retrain's deployed tree)")
        addn("seed:n2sf", "n2sf_seed", [n2 + ["seed"]])
        for c in ("KHr_64", "TGVL_64"):
            addn("gen:%s" % c, "gen", [n2 + ["gen", "--phase", "out", "--case", c]], deps=["~seed:n2sf"], arms=True)
        return dict(budget=a.budget, margin_mib=a.margin_mib, max_procs=a.max_procs, poll_s=5, settle_s=20, max_tries=2,
                    declared_mib=dict(DECLARED_MIB), tasks=T, job="g1s_part2",
                    words="g10 stop fix Part 2: KH / TGV g10s ladders via n2sf gen --phase out (tree %s)" % n2tree)
    check_ids = []                                       # Part 1: no retrain tree, no gen; the KH / TGV gen tasks are Part 2's job
    for c, d in CASES.items():
        env = {"FOC_WALL_CONDITION": wc, "LTJ_JOB": d["job"]}
        if d["job"] == "1":
            env["LTJ_CASE_ROOT"] = a.case_root
        rs = d["rungs"] if isinstance(d["rungs"], str) else ",".join(str(x) for x in d["rungs"])

        def add(tid, typ, cmds, deps=(), **kw):
            T.append(dict(id=tid, type=typ, deps=list(deps), cmds=cmds, env=dict(env), cwd=a.code_root, exclusive=False,
                          log=os.path.join(a.out, "log", "task_%s.log" % tid.replace(":", "_")), **kw))
        env["G1S_CHECK"] = "1"                           # the tight-control arms need it
        add("fpcheck:%s" % c, "fpcheck", [Lc("fpcheck", *base, "--case", c)])     # record only: no task depends on it
        for key, arm_ in (("tight12", "g10s_tight12_plain"), ("tight11", "g10s_tight11_plain")):
            if CHECK_RUNGS[c][key]:                      # '~': the check FINISHED, any rc (record only, never blocks)
                add("arms:%s:%s" % (c, key), "arms_plain",
                    [Lc("arms", *base, "--case", c, "--arm", arm_, "--rungs", ",".join(str(x) for x in CHECK_RUNGS[c][key]),
                        "--window-h", d["window"])], deps=["~fpcheck:%s" % c], arms=True)
                check_ids.append("~arms:%s:%s" % (c, key))
        add("arms:%s:check" % c, "arms_plain",
            [Lc("arms", *base, "--case", c, "--arm", ARM, "--rungs", ",".join(str(x) for x in CHECK_RUNGS[c]["main"]),
                "--window-h", d["window"])], deps=["~fpcheck:%s" % c], arms=True)
        check_ids.append("~arms:%s:check" % c)
        if c in ("KHr_64", "TGVL_64"):
            continue                                     # the full KH / TGV ladders are Part 2 (the retrain's gen)
        add("arms:%s:plain" % c, "arms_plain",           # the full ladder (the check rungs' rows are reused)
            [Lc("arms", *base, "--case", c, "--arm", ARM, "--rungs", rs, "--window-h", d["window"])],
            deps=["~arms:%s:check" % c], arms=True)
    T.append(dict(id="table:check", type="table", deps=check_ids, env={"FOC_WALL_CONDITION": wc}, cwd=a.code_root, exclusive=False,
                  cmds=[Lc("checktable", "--out", a.out, "--price-root-hq", a.price_root_hq, "--price-root-lq", a.price_root_lq)],
                  log=os.path.join(a.out, "log", "task_table_check.log")))
    return dict(budget=a.budget, margin_mib=a.margin_mib, max_procs=a.max_procs, poll_s=5, settle_s=20, max_tries=2,
                declared_mib=dict(DECLARED_MIB), tasks=T, job="g1s",
                words="g10 stop fix: %s (preset %s, floors %g) on %s; no comparator runs" % (ARM, PRESET, FLOOR,
                                                                                            ", ".join(CASES)))


def config(a):
    check_arm(ARM)
    cfg = task_config(a)
    bad = [t["id"] for t in cfg["tasks"] if t["type"] not in DECLARED_MIB or any(
        x in t["id"] for x in ("ref:", "setup:", "prices:", "cmp:", "ident:"))]
    if bad:
        raise Refused("config: tasks outside this job's scope %s" % bad)
    s = json.dumps(cfg, indent=1)
    os.makedirs(os.path.dirname(a.write), exist_ok=True)
    with open(a.write, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(s)
    say("config: %d tasks (%s) -> %s" % (len(cfg["tasks"]), cfg["words"], a.write))
    return 0


# ------------------------------------------------------------------------------------------------ fpcheck (jax)
def fpcheck(a):
    """RECORD ONLY (lean D8): the case built the way every science process of this job builds it (ltj wiring + sfc's
    smooth flux + spos), then (1) flux d recomputed by sfc's rule from the stock u0 (d = SOFT_D x mean sound speed at
    the stored u0, c 0) vs the reference record's d (repr), (2) sfc.apply_smooth's f / J f fingerprint at the warmed
    start vs the record (sfc's FP_TOL), (3) d and the reference-record sha vs a stored control row of the lean job.
    PASS / FAIL into json/<camp>/g1s_fpcheck/<case>.json; a FAIL is printed prominently, never fatal."""
    import nnj as NJ                                    # FIRST (no jax before it)
    import numpy as np
    import jax
    import jax.numpy as jnp
    c = a.case
    if c not in CASES:
        raise Refused("fpcheck: %s is not a case of this job" % c)
    S.patch(a.out)                                      # sfc's wrappers (STATE['out'] = OUT: the staged record)
    win = F.win_of(c)
    case = S._ORIG["case_of"](c, win)                   # the stock case (NOT through case_of_x: no smooth flux yet)
    rec, rsha = S.load_record(c)
    g = float(case.cx.gas[0])
    d_re = S.SOFT_D * S.mean_sound_speed(np.asarray(case.u0), g, np)
    S.apply_smooth(case, jax, jnp, np)                  # = case_of_x's step for a fresh case (ltj.install_x inside)
    sf = rec["smooth_flux"]
    ctl = None
    for p in sorted(__import__("glob").glob(os.path.join(snap_root(a.out, CASES[c]["run"]), "json", CAMP, "runs", CONTROL_ARM + "*",
                                                          "%s_N*.json" % c)))[:1]:
        r = json.load(open(p, encoding="utf-8"))
        ctl = dict(row=p, d_repr=(r.get("smooth_flux") or {}).get("d_repr"),
                   record_sha256=(r.get("smooth_flux") or {}).get("record_sha256"))
    fpd = case.sfc["fingerprint_rel_diff"]
    checks = dict(
        d_recomputed_equals_record=repr(float(d_re)) == sf["d_repr"],
        fingerprint_within_tol=bool(fpd <= S.FP_TOL),
        d_equals_control_row=(ctl is not None and ctl["d_repr"] == sf["d_repr"]),
        record_sha_equals_control_row=(ctl is not None and ctl["record_sha256"] == rsha))
    verdict = "PASS" if all(checks.values()) else "FAIL"
    out = dict(case=c, verdict=verdict, checks=checks, d_recomputed_repr=repr(float(d_re)), d_record_repr=sf["d_repr"],
               fingerprint_rel_diff=fpd, fp_tol=S.FP_TOL, fingerprint_label=case.sfc.get("fingerprint_label"),
               record=H.ref_json(a.out, c), record_sha256=rsha, control=ctl, sfc=case.sfc,
               smooth_positivity=getattr(case, "spos", None), rule=fpcheck.__doc__, utc=utc(),
               job=os.environ.get("SLURM_JOB_ID"), code_commit=H.code_commit())
    wjson(os.path.join(jroot(a.out), "g1s_fpcheck", "%s.json" % c), out)
    if verdict != "PASS":
        say("!!!!!!!! FINGERPRINT / FLUX d CHECK FAIL (record only) %s: %s" % (c, checks))
    else:
        say("fpcheck %s: PASS (d %s, fingerprint diff %.3g, control row d + record sha equal)" % (c, sf["d_repr"], fpd))
    return 0


# ------------------------------------------------------------------------------------------------ armsmoke (CPU dry run)
SMOKE_N = 16                                             # window 4 h_RK3, N 16: 2 ramp levels + 13 formula steps + T
INJECT = (1, 2, 3, 4)                                          # g10s smoke: formula steps rejected on purpose (test hook below)


def _inject_rejections(R3, which):
    """dry run only: attempted formula steps in `which` raise StepFail before their attempt, so the real fallback runs: the
    first attempted step is accepted (a full-step estimate exists), then consecutive fallbacks give contiguous halves pieces,
    four equal piece levels, the per-piece estimate and e_ref source 'piece'; afterwards full steps are accepted again"""
    orig = R3.RHEM3._step_body
    box = {}

    def body(self, S, h, tight):
        k = box.get(id(self), 0)
        box[id(self)] = k + 1
        if k in which:
            raise R3.StepFail("g1s armsmoke: injected rejection of formula step %d" % k)
        return orig(self, S, h, tight)
    R3.RHEM3._step_body = body


def _install_records(case):
    """the record wrappers of the job's arms processes on the toy: foc's last field + ltj's per-step probe.  (The smooth
    flux wrappers need an sfc reference record: TGV16 has none.)  Returns None or the reason the probe is unavailable"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    F._ORIG.update(watched=H.watched, one_run=H.one_run)
    H.watched, H.one_run = F.watched_lf, F.one_run_lf
    L._ORIG["one_run"], L._ORIG["watched"] = H.one_run, H.watched
    try:
        case.ltj_probe = L.make_probe(case, jax, jnp, np)
    except Exception as ex:                              # noqa: BLE001  stated by verify, never silently passed
        return "%s: %s" % (type(ex).__name__, str(ex)[:200])
    H.one_run, H.watched = L.one_run_x, L.watched_x
    return None


def armsmoke(a):
    """CPU dry run: hfa's real ref (toy base) + arms entry point on TGV16 (window 4 h_RK3, N 8) for arm a.arm (g10s_plain:
    the new preset, with two injected fallbacks; g10_plain: the control preset, no injection), in THIS process (the
    ltj + g1s import chain of every task), with the job's record wrappers (last field, per-step probe).  Requires a
    completed row (Nt 8), the preset effective, the effective floors, the stop records, every integrators / ml3d module
    from the stamped tree.  The per-quantity check is g1s.py verify on this output."""
    import glob
    import nnj as NJ
    from integrators.scheme import rhem3 as R3
    W = L.SMOKE_W
    toy = ["--window", str(W), "--grid-every", "2"]
    case = NJ.case_of(L.SMOKE_CASE, W)
    probe_err = _install_records(case)
    if a.arm in TIGHT_ARMS:
        _tight_stop(a.arm)
    if a.arm == ARM or a.arm in TIGHT_ARMS:
        _inject_rejections(R3, INJECT)
    sj = os.environ.pop("SLURM_JOB_ID", None)
    ok = []
    try:
        if not os.path.exists(H.ref_json(a.out, L.SMOKE_CASE)):
            rc = H.main(["ref", "--out", a.out, "--work", a.work, "--case", L.SMOKE_CASE, "--toy-base", "2"] + toy)
            ok.append(("hfa ref (toy) rc 0", rc == 0))
        rc = H.main(["arms", "--out", a.out, "--work", a.work, "--case", L.SMOKE_CASE, "--arm", a.arm, "--Ns", str(SMOKE_N)]
                    + toy)
        ok.append(("hfa arms %s, N %d: rc 0" % (a.arm, SMOKE_N), rc == 0))
    finally:
        if sj is not None:
            os.environ["SLURM_JOB_ID"] = sj
    ps = sorted(glob.glob(os.path.join(jroot(a.out), "runs", a.arm + "*", "%s_N%04d.json" % (L.SMOKE_CASE, SMOKE_N))))
    row = json.load(open(ps[0])) if ps else {}
    so = row.get("scheme_options") or {}
    fk = row.get("floor_knobs") or {}
    pre = (H.ARMS[a.arm]["opts"] or {}).get("preset")
    want = H.expected_options(H.ARMS[a.arm])
    ok.append(("one row (%s)" % ps, len(ps) == 1 and bool(row)))
    ok.append(("row status %r, completed %r, Nt %r, err_T_rel_l2 %r" % (row.get("status"), row.get("completed"),
                                                                       row.get("Nt"), row.get("err_T_rel_l2")),
               str(row.get("status", "")).startswith("ok") and row.get("completed") is True and row.get("Nt") == SMOKE_N
               and H.fin(row.get("err_T_rel_l2"))))
    ok.append(("preset %r effective (scheme preset %r)" % (pre, so.get("preset")), so.get("preset") == pre and all(
        so.get(k) == v for k, v in want.items() if k != "theta")))
    fl = (fk.get("newton_tol"), fk.get("piece_floor"), fk.get("piece_stop_cap"), fk.get("stop_unified"))
    if pre == PRESET:
        ok.append(("floors newton_tol, piece_floor, cap, rule = %s" % (fl,), fl == (TIGHT_ARMS.get(a.arm, FLOOR), TIGHT_ARMS.get(a.arm, FLOOR), None, "on")))
        ok.append(("rule_preset.g10s_switches recorded", bool((row.get("rule_preset") or {}).get("g10s_switches"))))
        np_ = sum(len(s_.get("pieces") or []) for s_ in row.get("steps_detail") or [])
        ok.append(("injected fallbacks produced pieces (%d)" % np_, np_ > 0))
        pcs_ = [p_ for s_ in row.get("steps_detail") or [] for p_ in (s_.get("pieces") or []) if p_.get("ok")]
        ats_ = [a_ for s_ in row.get("steps_detail") or [] for a_ in (s_.get("attempts") or [])]
        n4_ = [p_.get("est_prev") for p_ in pcs_ if p_.get("four_levels")]
        ok.append(("pieces with four equal levels and a positive per-piece estimate: %d (values %s)" % (len(n4_), ["%.3g" % x for x in n4_[:4]]),
                   len(n4_) > 0 and all(x and x > 0 for x in n4_)))
        ok.append(("e_ref sources: pieces %s, attempts %s" % (sorted({str(p_.get("e_ref_src")) for p_ in pcs_}), sorted({str(a_.get("e_ref_src")) for a_ in ats_})),
                   "piece" in {p_.get("e_ref_src") for p_ in pcs_} and "piece" in {a_.get("e_ref_src") for a_ in ats_}))
    else:
        pf = float(os.environ.get("S5_PIECE_FLOOR", "1e-9"))
        ok.append(("floors newton_tol, piece_floor, cap, rule = %s" % (fl,), fl == (1e-9, pf, 1e-7, None)))
    if probe_err:
        say("armsmoke %s: per-step probe NOT available on the toy (%s): min rho / min p / theta census not exercised" % (
            a.arm, probe_err))
    n, bad = L.tree_check()
    ok.append(("rhem3 from the stamped tree, has preset %s" % PRESET, PRESET in R3.PRESETS and os.path.normcase(
        os.path.realpath(R3.__file__)).startswith(os.path.normcase(os.path.realpath(SI)) + os.sep)))
    ok.append(("all %d integrators/ml3d modules from the stamped tree (outside: %s)" % (n, bad[:3]), n > 0 and not bad))
    for k, v in ok:
        say("armsmoke %s: %s %s" % (a.arm, "OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 1


def dryfake(a):
    """CPU dry run only (G1S_DRY=1): two stored control rows per case of the snapshot, copied into this OUT's runs/ as
    rows of the new arm (tagged dry_fake), so the REAL report stage prices, orders and searches real stored data"""
    if os.environ.get("G1S_DRY") != "1":
        raise Refused("dryfake is a dry-run step (G1S_DRY=1)")
    import glob
    n = 0
    for c, d in CASES.items():
        ps = sorted(glob.glob(os.path.join(snap_root(a.out, d["run"]), "json", CAMP, "runs", CONTROL_ARM + "*",
                                           "%s_N*.json" % c)))[:3]
        for p in ps:
            r = json.load(open(p, encoding="utf-8"))
            aid = str(r["arm_id"]).replace(CONTROL_ARM, ARM)
            r.update(arm_id=aid, arm=ARM, dry_fake="stored control row relabelled by g1s dryfake: pricing / report test only")
            wjson(H.run_path(a.out, aid, c, r["N"]), r)
            n += 1
    say("dryfake: %d stored control rows relabelled" % n)
    return 0 if n else 1


# ------------------------------------------------------------------------------------------------ noise (no jax)
def noise_table(row):
    """per-pass contraction of a stored row: for every fallback piece (|D_k|, rate_k, nu = stop_value[3] / piece_floor)
    and every full-step attempt pass (|D_k|, rate_tested; nu from the step's pieces, else the start solves' nu): bins of
    log10(|D_k| / nu) (half decades) -> n, median rate, fraction of rates > 0.9 / > 0.98; and the failed pieces (the
    level where their rate first exceeds 0.9)"""
    import collections
    pf = (row.get("floor_knobs") or {}).get("piece_floor") or 1e-9
    ss = row.get("start_solves") or []
    nu0 = ss[0]["nu"] if ss and ss[0].get("nu") else None
    pieces, atts, failed = collections.defaultdict(list), collections.defaultdict(list), []
    hr = float(row.get("h_rk3") or 1.0)
    for s in row.get("steps_detail") or []:
        nu_s = None
        for pc in s.get("pieces") or []:
            sv = pc.get("stop_value") or []
            nu = (sv[3] / pf) if len(sv) == 4 and sv[3] else (nu_s or nu0)
            if not nu:
                continue
            nu_s = nu
            D, rt = pc.get("D") or [], pc.get("rates") or []
            hk = "%.4g" % (pc["h"] / hr)
            for k in range(1, len(D)):
                if k - 1 < len(rt) and D[k] > 0:
                    pieces[(hk, math.floor(math.log10(D[k] / nu) * 2) / 2)].append(rt[k - 1])
            if not pc.get("ok"):
                lv = [D[k] / nu for k in range(1, len(D)) if k - 1 < len(rt) and rt[k - 1] > 0.9]
                failed.append(dict(step=s.get("i"), h_over_hrk3=hk, depth=pc.get("depth"), rule=pc.get("rule"),
                                   level_rate_gt_0p9=lv[0] if lv else None, D_over_nu=[x / nu for x in D], rates=rt))
        nu = nu_s or nu0
        for at in s.get("attempts") or []:
            for e in at.get("passes") or []:
                if nu and e.get("k", 0) > 0 and e.get("D") and e.get("rate_tested") is not None:
                    atts[math.floor(math.log10(e["D"] / nu) * 2) / 2].append(e["rate_tested"])

    def summ(v):
        v = sorted(v)
        return dict(n=len(v), median=v[len(v) // 2], gt_0p9=sum(x > 0.9 for x in v) / len(v),
                    gt_0p98=sum(x > 0.98 for x in v) / len(v))
    return dict(case=row.get("case"), N=row.get("N"), dt_over_h=row.get("dt_over_h_rk3"),
                pieces={"%s|%.1f" % k: summ(v) for k, v in sorted(pieces.items())},
                attempts={"%.1f" % k: summ(v) for k, v in sorted(atts.items())}, failed_pieces=failed,
                bins="log10(|D_k| / (1 + |u^P|)), half decades [b, b + 0.5)")


def chains(paths):
    """fallback chains of stored rows: per step the fallback flag, the attempts' reasons and e_ref source, the pieces' e_ref
    sources; a chain = a full-step attempt rejected, fallback, and the next step that makes an attempt also rejected, so
    reject -> fallback -> reject (skipped attempts do not break a chain and are not counted as rejects)"""
    for p in paths:
        r = json.load(open(p, encoding="utf-8"))
        sd = r.get("steps_detail") or []
        nchain, prev_rej = 0, False
        for k, s in enumerate(sd):
            at = s.get("attempts") or []
            rej = bool(at) and bool(s.get("fell_back"))
            src = sorted({str(a.get("e_ref_src")) for a in at})
            pc = sorted({str(x.get("e_ref_src")) for x in s.get("pieces") or []})
            chain = rej and prev_rej
            nchain += int(chain)
            if at:
                prev_rej = rej
            print("  step %d: fell_back %s stop %s attempts %s e_ref %s piece sources %s%s" % (
                k, s.get("fell_back"), s.get("stop"), [a.get("reason") for a in at], src, pc,
                "  <- CHAIN (reject, fallback, reject)" if chain else ""))
        print("== %s N %s: %d steps, fallbacks %d, chains %d" % (r.get("case"), r.get("N"), len(sd), sum(
            1 for s in sd if s.get("fell_back")), nchain))
    return 0


def noise(paths):
    for p in paths:
        t = noise_table(json.load(open(p, encoding="utf-8")))
        print("== %s N %s dt/h %s" % (t["case"], t["N"], t["dt_over_h"]))
        for k, v in t["pieces"].items():
            print("  piece h/hRK3|bin %-12s n %5d median rate %.3f  >0.9 %.2f  >0.98 %.2f" % (
                k, v["n"], v["median"], v["gt_0p9"], v["gt_0p98"]))
        for k, v in t["attempts"].items():
            print("  full step bin %-6s n %5d median rate %.3f  >0.98 %.2f" % (k, v["n"], v["median"], v["gt_0p98"]))
        lv = sorted(x["level_rate_gt_0p9"] for x in t["failed_pieces"] if x["level_rate_gt_0p9"])
        if lv:
            print("  failed pieces %d: |D|/nu where the rate first exceeds 0.9: min %.2e median %.2e max %.2e" % (
                len(lv), lv[0], lv[len(lv) // 2], lv[-1]))
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def _ap(argv, spec):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    for k, kw in spec:
        ap.add_argument("--" + k, **kw)
    return ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else None
    L.STATE["cmd"] = cmd
    try:
        if cmd == "noise":
            return noise(argv[1:])
        if cmd == "chains":
            return chains(argv[1:])
        if cmd == "stage":
            ev = os.environ.get
            a = _ap(argv, [("out", dict(required=True)), ("work", dict(required=True)), ("case-root", dict(required=True)),
                           ("price-root-lq", dict(required=True)),
                           ("src-out2", dict(default=os.path.join(MAIN, "experiments/S5_3d/lean_two_jobs/run_ltj2"))),
                           ("src-out1", dict(default=os.path.join(MAIN, "experiments/S5_3d/lean_two_jobs/run_ltj1t"))),
                           ("src-pool", dict(default=ev("G1S_SRC_POOL") or LEAN_POOL)),
                           ("old-hq-prices", dict(default=OLD_HQ_PRICES))])
            return stage(a)
        if cmd == "config":
            a = _ap(argv, [("py", dict(required=True)), ("out", dict(required=True)), ("work", dict(required=True)),
                           ("case-root", dict(required=True)), ("code-root", dict(required=True)),
                           ("price-root-hq", dict(required=True)), ("price-root-lq", dict(required=True)),
                           ("write", dict(required=True)), ("budget", dict(type=float, default=0.92)),
                           ("margin-mib", dict(type=int, default=2048)), ("max-procs", dict(type=int, default=8))])
            return config(a)
        if cmd == "report":
            import g1s_report as GR
            return GR.main(argv[1:])
        if cmd == "checktable":
            import g1c_table as GC
            return GC.main(argv[1:])
        if cmd == "verify":
            import g1s_verify as GV
            return GV.main(argv[1:])
        if cmd == "dryfake":
            return dryfake(_ap(argv, [("out", dict(required=True))]))
        if cmd in ("ref", "cmp", "ark3", "setup", "prices", "ident"):
            raise Refused("%s: not a task of this job (references / setups / prices reused; NO comparator runs, "
                          "Sanaa 8 Nov)" % cmd)
        atexit_tree()
        L.wire(os.environ.get("LTJ_JOB", ""))
        if cmd == "armsmoke":
            a = _ap(argv, [("out", dict(required=True)), ("work", dict(required=True)), ("arm", dict(default=ARM))])
            if a.arm not in (ARM, CONTROL_ARM) and a.arm not in TIGHT_ARMS:
                raise Refused("armsmoke: arm %s" % a.arm)
            return armsmoke(a)
        if cmd == "fpcheck":
            a = _ap(argv, [("out", dict(required=True)), ("work", dict(required=True)), ("case", dict(required=True))])
            try:
                return fpcheck(a)
            except Exception as ex:                      # noqa: BLE001  RECORD ONLY: a check that cannot run
                wjson(os.path.join(jroot(a.out), "g1s_fpcheck", "%s.json" % a.case), dict(
                    case=a.case, verdict="FAIL", error="%s: %s" % (type(ex).__name__, ex), utc=utc(),
                    note="record only: the check could not run; the arms go on"))
                say("!!!!!!!! FINGERPRINT / FLUX d CHECK could not run (record only) %s: %s: %s" % (
                    a.case, type(ex).__name__, ex))
                return 0
        if cmd == "arms":
            arm = L._opt(argv, "--arm")
            c = L._opt(argv, "--case")
            if c not in CASES or CASES[c]["job"] != os.environ.get("LTJ_JOB"):
                raise Refused("arms: case %s needs LTJ_JOB %s (got %r)" % (c, CASES.get(c, {}).get("job"),
                                                                           os.environ.get("LTJ_JOB")))
            check_arm(arm)
            if arm in TIGHT_ARMS:
                _tight_stop(arm)
            argv2 = L.resolve_auto(argv)
            d = CASES[c]
            if d.get("expect_rungs"):                    # record only: the lean ladder of run_ltj1t
                rs, w = L._opt(argv2, "--rungs"), L._opt(argv2, "--window-h")
                same = (rs == ",".join(str(x) for x in d["expect_rungs"]) and str(w) == str(d["expect_window"]))
                say("%s: rungs %s window %s %s the lean low-q job's stored ladder" % (
                    c, rs, w, "EQUAL to" if same else "!!! DIFFER from"))
            return S.main(argv2)
        raise Refused("unknown command %r" % cmd)
    except (Refused, L.Refused, S.Refused, F.Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


def atexit_tree():
    import atexit
    atexit.register(L._peak_at_exit)
    atexit.register(L._tree_check_at_exit)


if __name__ == "__main__":
    sys.exit(main())
