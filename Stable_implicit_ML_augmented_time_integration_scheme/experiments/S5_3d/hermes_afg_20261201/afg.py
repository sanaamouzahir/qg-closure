"""afg.py -- job AFG (TO_LANE_038, 1 Dec 2026): the states AFTER A FIRE, made from the stored steps of arm A, no march.
New file; no existing file is edited.  Imported as they are: v2_train.case_scheme, v2_ops3d.Ops3D, v2_unroll
(scheme_constants, phi_forward, pass_inputs, g7_q_in, device_peak_bytes), t2_core (RAW_META, split_of, nrm, mean_floor,
write_csv, load_scalars), t2_prep (PREP_COLS, W_TOL, load_cfg), j4_cf (load_fits, cols, scales, apply_direct, _ne_check,
NE_TOL), j4_common (role_of, set_of, is_sealed), j4_drv (host_cap, card, ncpu, CARD_USE, MEM_HEADROOM), v2_job.env_of.

One record = one stored first gate-open record (case, rung, n, pass k) of Test 2's run_2 (2,757 of seven cases):
  from its record file  u_k, d_tight_k (the residual t2_prep puts in the channels), d_dep_k (the twin's own update),
                        d_(k-1) (= the record's d_prev);   from its step file  S (history), h, dt, u*, w, u_n = S_u
  fire   x = t2_prep's channels of (d_tight_k, d_(k-1), u_k); c = the corrector on x (j4_cf.apply_direct, j4_cf.scales)
         e_k = u* - u_k - d_tight_k;  r at the fire = |e_k - c|_S / |e_k|_S
         u_(k+1) = u_k + d_upd + c,   d_upd = d_dep_k (--update dep, default: the twin's own update, the one check (a)
         is defined against) or d_tight_k (--update tight)
  j = 1  d_(k+1) = Phi(u_(k+1)) - u_(k+1) (v2_unroll.phi_forward on the stored S, tight)
         record 'after1': u = u_(k+1), d = d_(k+1), d_prev = d_upd, D_prev = d_upd + c; target e = u* - u_(k+1) - d_(k+1)
  j = 2  u_(k+2) = u_(k+1) + d_(k+1); d_(k+2) = Phi(u_(k+2)) - u_(k+2)
         record 'after2': u = u_(k+2), d = d_(k+2), d_prev = D_prev = d_(k+1); target e = u* - u_(k+2) - d_(k+2)
  channels of an after record: v2_unroll.pass_inputs with t2_core.RAW_META (t2_prep.one_record's call), pass index k + j,
         q_in = g7_q_in(k + j, 1.0, q_gate, prev_net) with q_gate as v2_unroll.forward forms it: after a fire (j = 1)
         |d - d_prev + D_prev|_S / |D_prev|_S, prev_net True; at j = 2 |d|_S / |D_prev|_S, prev_net False.
  stored: x19 float32 (channels 0..18), t = e / max|d| per field float64 -- Test 2's memmap layout, one folder per stage
         (NIGHT/afg/after1, NIGHT/afg/after2: x19_<fit|held>.npy, t_<fit|held>.npy, index.csv, plan.json, prep/<case>.csv).
Scalars for ALL records (report/afg_scalars.csv); arrays only for the selected ones: per (case, rung), by rank in n,
after2 at rank 0, 2, 4, ..., after1 at rank 0, 8, 16, ...

Commands (python afg.py <cmd> --night NIGHT [--sub afg]):
  dry     the plan, the counts, the bytes, the size check, the smoke rungs; NOTHING is written
  plan    the same, then (only if the size check passes) the memmaps are created empty and the plan is written
  case    (GPU child, one per case) --case C [--smoke-rung N]: the scheme FIRST (before jax), then every rung without a
          done marker; the smoke rung first, then it waits for done/smoke_go.json
  report  merges the per-rung parts, checks a / b / c, tables d / e, AFG_REPORT.md, done/DONE
  all     plan -> smoke (one S-X3 rung of TGVk0p2_64 and one of KHr_64; a failed check stops the job, exit 5) -> every
          other (case, rung) -> report.  Requeue-safe: a rung with done/gen/<case>_N<rung>.json is skipped; the memmaps are
          never recreated (opened r+; the rows are fixed by the plan).
Exit codes: 0 done; 2 an input is missing or differs; 4 a child failed; 5 a gating check failed; 7 size refusal."""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
J4 = os.path.join(S5, "hermes_j4_20261130")
T2 = os.path.join(S5, "test2_net_first_gate_20261125")
V2 = os.path.join(S5, "v2_trainer_20261122")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (J4, T2, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import j4_common as JC  # noqa: E402  (numpy only)
import j4_cf as CF  # noqa: E402  (numpy only)
import t2_core as C  # noqa: E402  (numpy only)

TG = JC.TG
PY = sys.executable
SCR = "/orcd/scratch/orcd/010/sanaamz"
STAGES = ("after1", "after2")
EVERY = dict(after1=8, after2=2)                 # TO_LANE_038 section 3: rank 0, 8, 16 ... / rank 0, 2, 4 ...
SPLITS = ("fit", "held")
MAX_BYTES = 55e9                                 # section 3: at most 55 GB in all
FREE_AFTER = 50e9                                # section 3: (free - 55 GB) >= 50 GB
REC_BYTES_PER_CELL = 19 * 4 + 5 * 8              # x19 float32 + t float64 (30.4 MB per record on 64^3)
SX3 = (("TGVk0p2_64", (156, 165, 175)), ("KHr_64", (215, 226, 246)))     # j4_sx.RUNGS (the six S-X3 rungs)
SX3_REF = dict(fire=0.165, j1=4.37, j2=0.34)     # TO_LANE_038 section 1 (ladder stencil, marched; S-X3)
TOL_A, TOL_B = 1e-10, 1e-6                       # section 4 a, b;  c: j4_cf.NE_TOL (1e-8)
CH_TOL = 1e-9                                    # t2_prep.CHK_TOL (raw constants against the stored ch19..21)
RC_INPUT, RC_CHILD, RC_GATE, RC_SIZE = 2, 4, 5, 7
POLL_S = 5.0
GO_WAIT_S = 3600.0
HIST = ("u", "um", "uq", "f", "fm", "fq", "Jf")  # v2_rec.HIST (checked against v2_train.HIST in the real engine)
REC_KEYS = ("u", "d_tight", "d_dep", "d_prev")


def say(m):
    print("[afg %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=JC._jd)
    os.replace(t, p)


def rjson(p, d=None):
    return JC.rjson(p, d)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_csv(p, rows, cols):
    """full precision (%.17g): the job's own scalar tables"""
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w", newline="") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(_cell(r.get(c, "")) for c in cols) + "\n")
    os.replace(t, p)


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        return "%.17g" % float(v)
    s = str(v)
    if "," in s or "\n" in s or '"' in s:
        s = '"' + s.replace('"', '""') + '"'
    return s


def guard_case(case):
    """sealed cases are never read (TGVk0p317_64, HIT*); a case that is neither FIT nor H stops (j4_common.role_of)"""
    if JC.is_sealed(case):
        raise SystemExit("afg: %s is sealed: never read" % case)
    return JC.role_of(case)


def guard_path(p):
    b = os.path.basename(p)
    if any(b.startswith(s) for s in JC.SEALED_EXACT) or b.startswith("HIT"):
        raise SystemExit("afg: %s belongs to a sealed case: never read" % p)
    return p


def rel2(a, b):
    """|a - b|_2 / |b|_2 (Euclidean, as v2_stageb's c7)"""
    return float(np.linalg.norm((a - b).ravel()) / max(float(np.linalg.norm(b.ravel())), 1e-300))


# ================================================================================================ context
class Ctx(object):
    def __init__(self, night, sub="afg", first=None, data=None, corrector=None, config=None, rec_csv=None, update="dep"):
        self.night = night
        self.D = os.path.join(night, sub)
        self.first = first or (SCR + "/test2_net_first_gate/run_2")
        self.data = data or (SCR + "/v2_trainer/armA/data_r0")
        self.corrector = corrector or os.path.join(night, "j4a", "cf", "W", "A-L1.npz")
        self.config = config or os.path.join(BNV, "bn_config_v2.json")
        self.update = update
        self._rec_csv = rec_csv

    @property
    def rec_csv(self):
        """the per-record file check (b) reads: <cf>/rec/<name>.csv beside the corrector's <cf>/W/<name>.npz"""
        if self._rec_csv:
            return self._rec_csv
        if self.corrector == "none":
            return None
        w = os.path.dirname(self.corrector)
        return os.path.join(os.path.dirname(w), "rec", os.path.basename(self.corrector)[:-4] + ".csv")

    def p(self, *a):
        return os.path.join(self.D, *a)

    def args(self):
        return ["--night", self.night, "--sub", os.path.basename(self.D), "--first", self.first, "--data", self.data,
                "--corrector", self.corrector, "--config", self.config, "--update", self.update] + \
               (["--rec-csv", self._rec_csv] if self._rec_csv else [])


# ================================================================================================ the corrector
class Corrector(object):
    """a closed-form stencil of j4_cf, applied with j4_cf's own convention: W_1 = W sigma (j4_cf.load_fits), the
    per-record factors of j4_cf.scales, c = s (W_1 x) by j4_cf.apply_direct on the STORED channels (float32 values of
    d_k / max|d_k|, d_(k-1) / max|d_k|, as j4_cf._fields reads them from the memmap).  'none': c = 0 (check (a))."""

    def __init__(self, path):
        self.path, self.fires = path, path != "none"
        if not self.fires:
            self.sha, self.name, self.nch = "", "none", 0
            return
        wd = os.path.dirname(os.path.abspath(path))
        if os.path.basename(wd) != "W" or not path.endswith(".npz"):
            raise SystemExit("afg: the corrector must be a j4_cf file <cf>/W/<task>.npz (got %s)" % path)
        self.name = os.path.basename(path)[:-4]
        self.sha = sha_file(path)
        z = np.load(path)
        Wl = CF.load_fits(os.path.dirname(wd), [dict(name=self.name)])[self.name]
        if len(Wl) != 1 or Wl[0] is None:
            raise SystemExit("afg: corrector %s has %d bins / a non-finite W: only a single-bin stencil is applied" % (
                path, len(Wl)))
        offs = [(None if int(a) < 0 else int(a), int(o)) for a, o in np.asarray(z["offs"]).reshape(-1, 2)]
        nf = Wl[0].shape[1]
        if not offs or nf % len(offs) or nf // len(offs) not in (5, 10, 15):
            raise SystemExit("afg: corrector %s: %d features on %d offsets is not a set of the stored channels 0..14" % (
                path, nf, len(offs)))
        self.nch = nf // len(offs)
        self.t = dict(cols=CF.cols(range(self.nch), offs), cols_f=None, a_in=str(z["a_in"]), s_out=str(z["s_out"]),
                      prod=False)
        self.W = Wl[0]

    def apply(self, x15, sd, w, nd, q_k):
        if not self.fires:
            return np.zeros((5,) + tuple(x15.shape[1:]))
        x = np.asarray(x15, np.float64)
        rms = sd * np.sqrt(np.mean(x[:5].reshape(5, -1) ** 2, axis=1))            # j4_cf._fields
        sc = CF.scales(dict(sd=sd, w=w, nd=nd, q_k=q_k), rms)
        return CF.apply_direct(self.t, self.W, sc, x)


# ================================================================================================ the plan
def read_inputs(X):
    """the first gate-open records of run_2 (prep csvs), joined to arm A's record index; sealed cases never opened"""
    pd_ = os.path.join(X.first, "prep")
    if not os.path.isdir(pd_):
        raise SystemExit("afg: %s is missing" % pd_)
    cases, sealed = [], []
    for f in sorted(os.listdir(pd_)):
        if not f.endswith(".csv"):
            continue
        (sealed if JC.is_sealed(f[:-4]) else cases).append(f[:-4])
    idx = {}
    for r in C.read_csv(os.path.join(X.data, "record_index.csv")):
        if JC.is_sealed(r["case"]):
            continue
        idx[(r["case"], int(r["rung"]), int(r["n"]), int(r["k"]))] = r
    recs = []
    for case in cases:
        guard_case(case)
        for p in C.read_csv(guard_path(os.path.join(pd_, "%s.csv" % case))):
            if p["case"] != case:
                raise SystemExit("afg: %s.csv holds a record of %s" % (case, p["case"]))
            key = (case, int(p["N"]), int(p["step"]), int(p["k"]))
            ir = idx.get(key)
            if ir is None or ir["rid"] != p["rid"]:
                raise SystemExit("afg: record %s of run_2 is not in %s/record_index.csv: STOP" % (p["rid"], X.data))
            if (p["split"] == "held") != (key[2] % 5 == 0) or p["split"] != C.split_of(key[2]):
                raise SystemExit("afg: %s split %s vs step %d" % (p["rid"], p["split"], key[2]))
            nx = idx.get((case, key[1], key[2], key[3] + 1))
            o = dict(rid=p["rid"], case=case, N=key[1], step=key[2], k=key[3], split=p["split"],
                     set=JC.set_of(case, key[2]), step_file=ir["step_file"], rec_file=ir["rec_file"],
                     next_rec_file=(nx["rec_file"] if nx else ""), c7_index=ir.get("c7_rel", ""),
                     ch19=ir["ch19"], ch20=ir["ch20"], ch21=ir["ch21"])
            for c in ("q_k", "band", "nd", "ne", "qhat", "qg", "q_in") + tuple("sd%d" % i for i in range(5)):
                o["prep_" + c] = p[c]
            for f in (o["step_file"], o["rec_file"], o["next_rec_file"]):
                if f:
                    guard_path(f)
            recs.append(o)
    if len({r["rid"] for r in recs}) != len(recs):
        raise SystemExit("afg: a record id occurs twice in run_2's prep csvs")
    return recs, cases, sealed


def select(recs):
    """rank in n per (case, rung); after2 at rank 0, 2, 4 ...; after1 at rank 0, 8, 16 ...; a memmap row per stage and
    split (fit = n % 5 != 0, held = n % 5 == 0, as everywhere), in (case, rung, n) order"""
    recs = sorted(recs, key=lambda r: (r["case"], r["N"], r["step"], r["k"]))
    cnt = {st: {sp: 0 for sp in SPLITS} for st in STAGES}
    last, rank = None, 0
    for r in recs:
        g = (r["case"], r["N"])
        if g != last:
            last, rank, seen = g, 0, set()
        if r["step"] in seen:
            raise SystemExit("afg: two first gate-open records of %s N %d step %d" % (r["case"], r["N"], r["step"]))
        seen.add(r["step"])
        r["rank"] = rank
        for st in STAGES:
            r["sel_" + st] = int(rank % EVERY[st] == 0)
            r["row_" + st] = ""
            if r["sel_" + st]:
                r["row_" + st] = cnt[st][r["split"]]
                cnt[st][r["split"]] += 1
        rank += 1
    return recs, cnt


def grid_of(X):
    pj = rjson(os.path.join(X.first, "plan.json"), {}) or {}
    shp = tuple(int(x) for x in (pj.get("shape") or ()))
    if len(shp) != 4 or shp[0] != 5:
        raise SystemExit("afg: %s/plan.json has no (5, nx, ny, nz) shape" % X.first)
    return shp[1:]


def size_check(need, free, on_disk=0.0):
    """TO_LANE_038 section 3: refuse above 55 GB in all, or if (free - what is still to be written of the 55 GB) is
    below 50 GB.  on_disk: bytes this job's own arrays already hold (a requeue); 0 at the first start, where the rule
    reads (free - 55 GB) >= 50 GB as written"""
    why = []
    if need > MAX_BYTES:
        why.append("%.2f GB of arrays > %.0f GB" % (need / 1e9, MAX_BYTES / 1e9))
    if free - max(MAX_BYTES - on_disk, 0.0) < FREE_AFTER:
        why.append("free %.1f GB - %.1f GB still to write < %.0f GB" % (free / 1e9, max(MAX_BYTES - on_disk, 0.0) / 1e9,
                                                                         FREE_AFTER / 1e9))
    return (not why), why


def disk_blocks(paths):
    out = 0.0
    for p in paths:
        try:
            st = os.stat(p)
            out += float(getattr(st, "st_blocks", 0) * 512) if hasattr(st, "st_blocks") else float(st.st_size)
        except OSError:
            pass
    return out


def array_paths(X):
    return [X.p(st, "%s_%s.npy" % (nm, sp)) for st in STAGES for sp in SPLITS for nm in ("x19", "t")]


def b_rids(X):
    """{rid: r} of the 'first' rows of the corrector's per-record file (check b), or None when there is none"""
    p = X.rec_csv
    if p is None:
        return None
    if not os.path.isfile(p):
        raise SystemExit("afg: %s is missing (check (b) reads it)" % p)
    return {r["rid"]: float(r["r"]) for r in C.read_csv(p) if r["iteration"] == "first" and not JC.is_sealed(r["case"])}


def pick_smoke(recs, bref):
    """one S-X3 rung per smoke case: the one with stored pass k + 1 pairs (check a) and rows of the corrector's file
    (check b), most first; -> [(case, rung, pairs, b rows)]"""
    out = []
    for case, Ns in SX3:
        best = None
        for N in Ns:
            g = [r for r in recs if r["case"] == case and r["N"] == N]
            if not g:
                continue
            na = sum(1 for r in g if r["next_rec_file"])
            nb = sum(1 for r in g if bref is not None and r["rid"] in bref)
            key = (min(na, 1) + min(nb, 1), na + nb, -N)
            if best is None or key > best[0]:
                best = (key, (case, N, na, nb))
        if best is not None:
            out.append(best[1])
    return out


PLAN_COLS = ["rid", "case", "N", "step", "k", "split", "set", "rank", "sel_after1", "sel_after2", "row_after1",
             "row_after2", "step_file", "rec_file", "next_rec_file", "c7_index", "ch19", "ch20", "ch21", "prep_q_k", "prep_band", "prep_nd",
             "prep_ne", "prep_qhat", "prep_qg", "prep_q_in"] + ["prep_sd%d" % i for i in range(5)]
INDEX_COLS = ["rid", "case", "N", "step", "k", "split", "row", "src_rid", "step_file", "src_rec_file", "j"]


def after_rid(r, j):
    return "%s|%d|%d|%d|after%d|0" % (r["case"], r["N"], r["step"], r["k"] + j, j)


def build_plan(X):
    recs, cases, sealed = read_inputs(X)
    recs, cnt = select(recs)
    grid = grid_of(X)
    cell = int(np.prod(grid))
    n_arr = {st: sum(cnt[st].values()) for st in STAGES}
    need = float(sum(n_arr.values()) * cell * REC_BYTES_PER_CELL)
    bref = b_rids(X)
    smoke = pick_smoke(recs, bref)
    corr = dict(path=X.corrector, sha256=(sha_file(X.corrector) if X.corrector != "none" else ""), rec_csv=X.rec_csv)
    per = {}
    for r in recs:
        o = per.setdefault(r["case"], dict(records=0, rungs=set(), after1=0, after2=0, pairs_a=0, rows_b=0))
        o["records"] += 1
        o["rungs"].add(r["N"])
        o["after1"] += r["sel_after1"]
        o["after2"] += r["sel_after2"]
        o["pairs_a"] += int(bool(r["next_rec_file"]))
        o["rows_b"] += int(bref is not None and r["rid"] in bref)
    for o in per.values():
        o["rungs"] = len(o["rungs"])
    return dict(recs=recs, cases=cases, sealed_not_read=sealed, cnt=cnt, grid=grid, cell=cell, n_arr=n_arr, need=need,
                bref=bref, smoke=smoke, corrector=corr, per_case=per,
                roles={c: JC.role_of(c) for c in cases}, update=X.update)


def plan_summary(P, free, on_disk, ok, why):
    return dict(records=len(P["recs"]), cases=P["cases"], roles=P["roles"], sealed_not_read=P["sealed_not_read"],
                rungs=len({(r["case"], r["N"]) for r in P["recs"]}), arrays=P["n_arr"], rows=P["cnt"],
                grid=list(P["grid"]), bytes_per_record=P["cell"] * REC_BYTES_PER_CELL, bytes=P["need"],
                gb=P["need"] / 1e9, max_gb=MAX_BYTES / 1e9, free_gb=free / 1e9, on_disk_gb=on_disk / 1e9,
                free_after_rule_gb=FREE_AFTER / 1e9, size_ok=ok, size_why=why, per_case=P["per_case"],
                smoke=[dict(case=c, rung=N, pairs_a=na, rows_b=nb) for c, N, na, nb in P["smoke"]],
                b_rows_in_file=(None if P["bref"] is None else len(P["bref"])),
                b_rows_matched=(None if P["bref"] is None else sum(1 for r in P["recs"] if r["rid"] in P["bref"])),
                corrector=P["corrector"], update=P["update"],
                selection="per (case, rung), rank in n: after2 rank % 2 == 0, after1 rank % 8 == 0",
                split="held = step n % 5 == 0 (Test 2's files); set = j4_common.set_of (fit / V / H)")


def free_bytes(X):
    d = X.D
    while not os.path.isdir(d):
        d = os.path.dirname(d)
    return float(shutil.disk_usage(d).free)


def print_plan(S):
    say("PLAN: %d records of %d cases (%d rungs); arrays after1 %d + after2 %d = %.2f GB (limit %.0f GB); free %.1f GB; "
        "already on disk %.2f GB" % (S["records"], len(S["cases"]), S["rungs"], S["arrays"]["after1"], S["arrays"]["after2"],
                                     S["gb"], S["max_gb"], S["free_gb"], S["on_disk_gb"]))
    for c in S["cases"]:
        o = S["per_case"][c]
        say("  %-14s %-3s records %4d rungs %2d after1 %3d after2 %3d pairs(a) %3d rows(b) %3d" % (
            c, S["roles"][c], o["records"], o["rungs"], o["after1"], o["after2"], o["pairs_a"], o["rows_b"]))
    say("  rows per file: %s; sealed, not read: %s" % (S["rows"], S["sealed_not_read"]))
    say("  smoke rungs: %s" % S["smoke"])
    say("  corrector %s sha256 %s; update %s" % (S["corrector"]["path"], S["corrector"]["sha256"], S["update"]))
    say("  SIZE CHECK: %s %s" % ("ok" if S["size_ok"] else "REFUSED", "; ".join(S["size_why"])))


def smoke_ok_plan(P):
    """the smoke must be able to run checks (a) and (b): both smoke cases present, with a pair and a row"""
    why = []
    have = {c for c, _N, _a, _b in P["smoke"]}
    for case, _Ns in SX3:
        if case not in have:
            why.append("no S-X3 rung of %s among the records" % case)
    for c, N, na, nb in P["smoke"]:
        if na < 1:
            why.append("%s N %d: no step with a stored record at pass k + 1 (check a)" % (c, N))
        if P["bref"] is not None and nb < 1:
            why.append("%s N %d: no record in the corrector's per-record file (check b)" % (c, N))
    return why


def dry(X):
    P = build_plan(X)
    on = disk_blocks(array_paths(X))
    free = free_bytes(X)
    ok, why = size_check(P["need"], free, on)
    S = plan_summary(P, free, on, ok, why)
    print_plan(S)
    sw = smoke_ok_plan(P)
    if sw:
        say("  SMOKE NOT POSSIBLE: %s" % "; ".join(sw))
    say("dry: nothing written")
    return 0 if (ok and not sw) else (RC_SIZE if not ok else RC_INPUT)


def plan(X):
    """size check BEFORE any write; then the plan files and the empty memmaps (never recreated)"""
    P = build_plan(X)
    paths = array_paths(X)
    on = disk_blocks(paths)
    free = free_bytes(X)
    ok, why = size_check(P["need"], free, on)
    S = plan_summary(P, free, on, ok, why)
    print_plan(S)
    if not ok:
        say("plan: REFUSED by the size rule; nothing written")
        return RC_SIZE, None
    sw = smoke_ok_plan(P)
    if sw:
        say("plan: STOP, the smoke cannot run its checks: %s; nothing written" % "; ".join(sw))
        return RC_INPUT, None
    rows = [{c: r.get(c, "") for c in PLAN_COLS} for r in P["recs"]]
    text = "\n".join(",".join(_cell(r[c]) for c in PLAN_COLS) for r in rows)
    sig = dict(records_sha256=hashlib.sha256(text.encode()).hexdigest(), corrector=P["corrector"], update=X.update,
               grid=list(P["grid"]), rows=P["cnt"], first=X.first, data=X.data)
    old = rjson(X.p("plan", "plan.json"))
    if old is not None:
        if old.get("signature") != sig:
            say("plan: %s exists and differs from this start (records, corrector, update or sources): STOP" % X.p(
                "plan", "plan.json"))
            return RC_INPUT, None
        say("plan: exists already and is the same (resumed)")
    shp = tuple(P["grid"])
    for st in STAGES:
        os.makedirs(X.p(st), exist_ok=True)
        for sp in SPLITS:
            for nm, ch, dt in (("x19", 19, np.float32), ("t", 5, np.float64)):
                pth = X.p(st, "%s_%s.npy" % (nm, sp))
                want = (P["cnt"][st][sp], ch) + shp
                if os.path.exists(pth):
                    m = np.load(pth, mmap_mode="r")
                    if tuple(m.shape) != want or m.dtype != np.dtype(dt):
                        say("plan: %s exists with shape %s %s, the plan needs %s %s: STOP (never overwritten)" % (
                            pth, m.shape, m.dtype, want, np.dtype(dt)))
                        return RC_INPUT, None
                    del m
                    continue
                if old is not None:
                    say("plan: %s is missing although the plan exists: STOP" % pth)
                    return RC_INPUT, None
                np.lib.format.open_memmap(pth, mode="w+", dtype=dt, shape=want).flush()
        ix = [dict(rid=after_rid(r, STAGES.index(st) + 1), case=r["case"], N=r["N"], step=r["step"],
                   k=r["k"] + STAGES.index(st) + 1, split=r["split"], row=r["row_" + st], src_rid=r["rid"],
                   step_file=r["step_file"], src_rec_file=r["rec_file"], j=STAGES.index(st) + 1)
              for r in P["recs"] if r["sel_" + st]]
        C.write_csv(X.p(st, "index.csv"), ix, INDEX_COLS)
        wjson(X.p(st, "plan.json"), dict(n=P["cnt"][st], shape=[5] + list(shp),
                                         bytes=sum(P["cnt"][st].values()) * P["cell"] * REC_BYTES_PER_CELL,
                                         cases=P["cases"], data=X.data, first=X.first, stage=st,
                                         records="states %s after a fire of %s (TO_LANE_038); rank %% %d == 0 per (case, "
                                                 "rung)" % ("one pass" if st == "after1" else "two passes",
                                                            P["corrector"]["path"], EVERY[st]),
                                         split="held = step n % 5 == 0"))
    write_csv(X.p("plan", "records.csv"), rows, PLAN_COLS)
    wjson(X.p("plan", "plan.json"), dict(S, signature=sig, t=time.strftime("%F %T")))
    return 0, P


def plan_rows(X):
    rows = C.read_csv(X.p("plan", "records.csv"))
    for r in rows:
        for c in ("N", "step", "k", "rank", "sel_after1", "sel_after2"):
            r[c] = int(r[c])
    return rows


def rung_tag(case, N):
    return "%s_N%04d" % (case, int(N))


def marker(X, case, N):
    return X.p("done", "gen", rung_tag(case, N) + ".json")


def rung_done(X, case, N):
    return (rjson(marker(X, case, N)) or {}).get("ok") is True


# ================================================================================================ one record
def stage_of(eng, corr, us, un, w, u, d, d_prev, k, q_in, q_k):
    """one state (u, d = Phi(u) - u): the target, t2_prep's channels, the corrector on them"""
    wv = w.reshape(-1)
    o = dict(k=int(k), q_in=float(q_in), q_k=float(q_k), ok=False)
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(d))):
        o["why"] = "non-finite state / residual"
        return o
    sd = np.max(np.abs(d), axis=(1, 2, 3))
    e = us - u - d
    ne, nd = C.nrm(e, w), C.nrm(d, w)
    o.update(sd=sd, e=e, ne=ne, nd=nd)
    if not (np.all(sd > 0) and ne > 0 and math.isfinite(ne)):
        o["why"] = "max|d| = 0 in a field or |e|_S not positive"
        return o
    x19, sk, c4, e3 = eng.channels(d, d_prev, u, un, q_in, k)
    t = e / sd[:, None, None, None]
    c = corr.apply(x19[:15], sd, wv, nd, q_k)
    o.update(x19=x19, t=t, c=c, c4=c4, e3=e3, qhat=ne / C.nrm(e + d, w), r=C.nrm(e - c, w) / ne, nc=C.nrm(c, w),
             sk_dev=float(np.max(np.abs(np.asarray(sk, np.float64) - sd))), zm=C.mean_floor(e, w),
             ss=np.sum(t.reshape(5, -1) ** 2, axis=1))
    if not (np.all(np.isfinite(x19)) and np.all(np.isfinite(t)) and np.all(np.isfinite(c))):
        o["why"] = "non-finite channels / target / correction"
        return o
    if o["sk_dev"] > 0:
        o["why"] = "s (sigma 1) != max|d| (t2_prep's check)"
        return o
    o["ok"] = True
    return o


def band_e(q):
    """TO_LANE_038 check e: 0.4-0.6 / 0.6-1 / other"""
    if q is None or not math.isfinite(q):
        return "other"
    return "0.4-0.6" if 0.4 <= q < 0.6 else "0.6-1" if 0.6 <= q < 1.0 else "other"


def prep_row(p, j, st, row, w, ncell, wr):
    """the row t2_prep.one_record writes (t2_prep.PREP_COLS), for an after record"""
    o = dict(rid=after_rid(p, j), case=p["case"], N=p["N"], step=p["step"], k=st["k"], split=p["split"], row=int(row),
             q_k=st["q_k"], band=TG.band_of(st["q_k"]) or "", nd=st["nd"], ne=st["ne"], qhat=st["qhat"],
             ncell=float(ncell), qg=st["q_k"], q_in=st["q_in"], r_zm_floor=st["zm"], dev_ch19_21="", w_rel=wr,
             set=p["set"], src_rid=p["rid"], j=j, r_corr=st["r"])
    for n_, v in (("sd", st["sd"]), ("w", w.reshape(-1)), ("ss", st["ss"]), ("c4", st["c4"]), ("e3", st["e3"])):
        for i, x in enumerate(v):
            o["%s%d" % (n_, i)] = float(x)
    return o


def after_fire(eng, corr, p, s, z, zn=None, update="dep", bref=None, w_tol=1e-14):
    """one stored first gate-open record -> (scalar row, {stage: state or None}, why).  p: its plan row; s, z: its step
    and record files; zn: the stored record of the same step at pass k + 1 (check a) or None"""
    u, dt_, dd, dp = (np.asarray(z[x], np.float64) for x in REC_KEYS)
    us, un, w = np.asarray(s["ustar"], np.float64), np.asarray(s["S_u"], np.float64), np.asarray(s["w"], np.float64)
    k = int(p["k"])
    why = []
    wr = float(np.max(np.abs(np.asarray(eng.wp, np.float64).reshape(-1) - w.reshape(-1))) / np.max(np.abs(w)))
    if w.size != 5 or wr > w_tol:
        why.append("prob.w != step w (rel %.2e)" % wr)
    eng.set_step(s)
    row = dict(rid=p["rid"], case=p["case"], N=p["N"], step=p["step"], k=k, set=p["set"], split=p["split"],
               rank=p["rank"], sel_after1=p["sel_after1"], sel_after2=p["sel_after2"], row_after1=p["row_after1"],
               row_after2=p["row_after2"], update=update, corrector=corr.path, corrector_sha256=corr.sha,
               q_k=C.fnum(p["prep_q_k"]), qhat_prep=C.fnum(p["prep_qhat"]), band=p["prep_band"], w_rel=wr,
               c7_rel=rel2(dt_, dd), nd_dep_k=C.nrm(dd, w), a_pair=int(zn is not None))
    # ---- the fire
    f0 = stage_of(eng, corr, us, un, w, u, dt_, dp, k, C.fnum(p["prep_q_in"]), row["q_k"])
    out = dict(after1=None, after2=None)
    if not f0["ok"]:
        why.append("fire: %s" % f0.get("why"))
        row["why"] = "; ".join(why)
        return row, out, why
    ne_p = C.fnum(p["prep_ne"])
    row.update(nd_k=f0["nd"], ne_fire=f0["ne"], ne_fire_prep_rel_dev=abs(f0["ne"] / ne_p - 1.0), qhat_fire=f0["qhat"],
               r_fire=f0["r"], nc_fire=f0["nc"])
    if not row["ne_fire_prep_rel_dev"] <= CF.NE_TOL:
        why.append("fire: |e|_S %.12g vs run_2's prep csv %.12g" % (f0["ne"], ne_p))
    row["dev_ch19_21"] = max(abs(float(f0["c4"][i]) - C.fnum(p["ch%d" % (19 + i)])) for i in range(3))
    if not row["dev_ch19_21"] <= CH_TOL:                 # t2_prep's check: h, max kappa (sigma dt) and the wave speeds
        why.append("fire: raw constants vs stored ch19..21 (dev %.3e)" % row["dev_ch19_21"])
    if bref is not None and p["rid"] in bref:
        row.update(b_r_ref=bref[p["rid"]], b_dev=abs(f0["r"] - bref[p["rid"]]))
    c0 = f0["c"]
    d_upd = dd if update == "dep" else dt_
    D0 = d_upd + c0
    nD0 = C.nrm(D0, w)
    # ---- check (a): c = 0, against the stored record of pass k + 1
    u_plain = u + d_upd
    d_plain = None
    if zn is not None:
        un1, dn1 = np.asarray(zn["u"], np.float64), np.asarray(zn["d_tight"], np.float64)
        d_plain = eng.phi(u_plain)
        nu1 = float(np.linalg.norm(un1.ravel()))
        row.update(a_dev_u=rel2(u_plain, un1), a_dev_d=rel2(d_plain, dn1),
                   a_dev_u_over_d=float(np.linalg.norm((u_plain - un1).ravel()) / np.linalg.norm(d_upd.ravel())),
                   a_dev_d_over_u=float(np.linalg.norm((d_plain - dn1).ravel()) / nu1),
                   a_dev_u_dep=rel2(u + dd, un1), a_dev_u_tight=rel2(u + dt_, un1))
    # ---- one pass after
    u1 = u + D0
    d1 = d_plain if (d_plain is not None and not corr.fires) else eng.phi(u1)
    n1 = C.nrm(d1, w) if np.all(np.isfinite(d1)) else math.nan
    if corr.fires:                                       # v2_unroll.forward after a net pass: the secant, prev_net True
        qg1 = (C.nrm(d1 - d_upd + D0, w) / max(nD0, 1e-300)) if math.isfinite(n1) else math.nan
    else:
        qg1 = (n1 / nD0) if nD0 > 0 else 1.0
    f1 = stage_of(eng, corr, us, un, w, u1, d1, d_upd, k + 1, eng.q_in(k + 1, qg1, corr.fires), qg1)
    row.update(nd_j1=n1, rate_j1=n1 / f0["nd"], qg_j1=qg1, q_in_j1=f1["q_in"])
    if not f1["ok"]:
        why.append("j = 1: %s" % f1.get("why"))
        row["why"] = "; ".join(why)
        return row, out, why
    row.update(ne_j1=f1["ne"], qhat_j1=f1["qhat"], r_j1=f1["r"], e_ratio_j1=f1["ne"] / f0["ne"])
    out["after1"] = f1
    # ---- two passes after
    u2 = u1 + d1
    d2 = eng.phi(u2)
    n2 = C.nrm(d2, w) if np.all(np.isfinite(d2)) else math.nan
    qg2 = (n2 / n1) if n1 > 0 else 1.0
    f2 = stage_of(eng, corr, us, un, w, u2, d2, d1, k + 2, eng.q_in(k + 2, qg2, False), qg2)
    row.update(nd_j2=n2, rate_j2=qg2, qg_j2=qg2, q_in_j2=f2["q_in"], band_j2=band_e(qg2))
    if not f2["ok"]:
        why.append("j = 2: %s" % f2.get("why"))
        row["why"] = "; ".join(why)
        return row, out, why
    row.update(ne_j2=f2["ne"], qhat_j2=f2["qhat"], r_j2=f2["r"], e_ratio_j2=f2["ne"] / f0["ne"])
    out["after2"] = f2
    row["why"] = "; ".join(why)
    return row, out, why


SCAL_COLS = ["rid", "case", "N", "step", "k", "set", "split", "rank", "sel_after1", "sel_after2", "row_after1",
             "row_after2", "update", "corrector", "corrector_sha256", "q_k", "qhat_prep", "band", "nd_k", "nd_dep_k",
             "c7_rel", "ne_fire", "ne_fire_prep_rel_dev", "qhat_fire", "r_fire", "nc_fire", "nd_j1", "rate_j1", "qg_j1",
             "q_in_j1", "ne_j1", "qhat_j1", "r_j1", "e_ratio_j1", "nd_j2", "rate_j2", "qg_j2", "q_in_j2", "band_j2",
             "ne_j2", "qhat_j2", "r_j2", "e_ratio_j2", "a_pair", "a_dev_u", "a_dev_d", "a_dev_u_over_d", "a_dev_d_over_u",
             "a_dev_u_dep", "a_dev_u_tight", "b_r_ref", "b_dev", "c_ne_dev_after1", "c_ne_dev_after2", "w_rel", "dev_ch19_21", "why",
             "wall_s"]


def prep_cols():
    import t2_prep as TP                                 # numpy only at import
    return list(TP.PREP_COLS) + ["set", "src_rid", "j", "r_corr", "corrector", "corrector_sha256", "update"]


def c_check(mm_paths, sp, rw, pr):
    """check (c) on one written row, read back from the files: finite, and |e|_S from the memmap (t x the csv's sd, the
    csv's w, as j4_cf._fields / _ne_check read them) equal to the csv's ne to j4_cf.NE_TOL -> relative deviation"""
    X19 = np.load(mm_paths[sp][0], mmap_mode="r")
    T = np.load(mm_paths[sp][1], mmap_mode="r")
    x, t = np.asarray(X19[rw]), np.asarray(T[rw], np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(t))):
        return math.inf
    g = lambda n_: np.array([float("%.10g" % pr["%s%d" % (n_, i)]) for i in range(5)])          # noqa: E731
    e = t * g("sd")[:, None, None, None]
    E2 = float(np.sum(g("w") ** 2 * np.einsum("fi,fi->f", e.reshape(5, -1), e.reshape(5, -1))))
    ne = float("%.10g" % pr["ne"])
    try:
        CF._ne_check(dict(rid=pr["rid"], ne=ne), E2)
    except RuntimeError:
        return max(abs(math.sqrt(E2) / ne - 1.0), 2 * CF.NE_TOL)
    return abs(math.sqrt(E2) / ne - 1.0)


def do_rung(X, eng, corr, rows, bref, tol_a_u=TOL_A, tol_a_d=TOL_A, a_d_scale="d", loader=None):
    """every first gate-open record of one (case, rung): scalars for all, arrays for the selected.  -> (ok, stat)"""
    loader = loader or (lambda f: np.load(guard_path(os.path.join(X.data, f))))
    case, N = rows[0]["case"], rows[0]["N"]
    guard_case(case)
    t0 = time.time()
    mmp = {st: {sp: (X.p(st, "x19_%s.npy" % sp), X.p(st, "t_%s.npy" % sp)) for sp in SPLITS} for st in STAGES}
    mm = {st: {sp: tuple(np.load(q, mmap_mode="r+") for q in mmp[st][sp]) for sp in SPLITS
               if any(r["sel_" + st] and r["split"] == sp for r in rows)} for st in STAGES}
    ncell = None
    scal, prep, bad, wrote = [], {st: [] for st in STAGES}, [], []
    T = dict(load=0.0, work=0.0, write=0.0)
    for p in sorted(rows, key=lambda r: r["step"]):
        t1 = time.time()
        s, z = loader(p["step_file"]), loader(p["rec_file"])
        zn = loader(p["next_rec_file"]) if p["next_rec_file"] else None
        z = {x: np.asarray(z[x], np.float64) for x in REC_KEYS}
        t2 = time.time()
        row, out, why = after_fire(eng, corr, p, s, z, zn, X.update, bref)
        t3 = time.time()
        ncell = float(np.prod(z["u"].shape[1:]))
        for j, st in enumerate(STAGES, 1):
            if not p["sel_" + st]:
                continue
            f = out[st]
            if f is None:
                why.append("%s: selected for an array but no finite state" % st)
                continue
            x19m, tm = mm[st][p["split"]]
            rw = int(p["row_" + st])
            x19m[rw] = f["x19"]
            tm[rw] = f["t"]
            pr = prep_row(p, j, f, rw, np.asarray(s["w"], np.float64), ncell, row["w_rel"])
            pr.update(corrector=corr.path, corrector_sha256=corr.sha, update=X.update)
            prep[st].append(pr)
            wrote.append((st, p["split"], rw, pr, row))
        row["wall_s"] = time.time() - t1
        row["why"] = "; ".join(why)
        if why:
            bad.append(dict(rid=p["rid"], why=why))
        scal.append(row)
        T["load"] += t2 - t1
        T["work"] += t3 - t2
        T["write"] += time.time() - t3
    for st in mm:
        for a, b in mm[st].values():
            a.flush()
            b.flush()
    del mm
    for st, sp, rw, pr, row in wrote:                    # check (c): read back from the files
        row["c_ne_dev_" + st] = c_check(mmp[st], sp, rw, pr)
    fin = lambda v: [x for x in v if x is not None and isinstance(x, float) and math.isfinite(x)]       # noqa: E731
    au, ad = fin([r.get("a_dev_u") for r in scal]), fin([r.get("a_dev_d") for r in scal])
    adu = fin([r.get("a_dev_d_over_u") for r in scal])
    bd = [r["b_dev"] for r in scal if "b_dev" in r]
    b_fail = [r["rid"] for r in scal if "b_dev" in r and not r["b_dev"] <= TOL_B * max(1.0, abs(r["b_r_ref"]))]
    b_miss = [r["rid"] for r in rows if bref is not None and r["rid"] in bref and
              not any(s_["rid"] == r["rid"] and "b_dev" in s_ for s_ in scal)]
    cd = [r["c_ne_dev_" + st] for st in STAGES for r in scal if ("c_ne_dev_" + st) in r]
    npair = sum(r["a_pair"] for r in scal)
    a_gate_d = adu if a_d_scale == "u" else ad
    chk = dict(
        a=dict(pairs=npair, compared=len(ad), max_dev_u=max(au) if au else None, max_dev_d_rel_d=max(ad) if ad else None,
               max_dev_d_rel_u=max(adu) if adu else None, tol_u=tol_a_u, tol_d=tol_a_d, d_scale=a_d_scale,
               max_dev_u_dep=max(fin([r.get("a_dev_u_dep") for r in scal]) or [None]),
               max_dev_u_tight=max(fin([r.get("a_dev_u_tight") for r in scal]) or [None]),
               ok=bool(len(ad) == npair and all(x <= tol_a_u for x in au) and all(x <= tol_a_d for x in a_gate_d))),
        b=dict(compared=len(bd), max_dev=max(bd) if bd else None, tol=TOL_B, failed=b_fail[:10], missing=b_miss[:10],
               ok=bool(not b_fail and not b_miss)),
        c=dict(arrays=len(cd), expected=sum(r["sel_" + st] for st in STAGES for r in rows),
               max_ne_dev=max(cd) if cd else None, tol=CF.NE_TOL,
               ok=bool(len(cd) == sum(r["sel_" + st] for st in STAGES for r in rows) and all(x <= CF.NE_TOL for x in cd))))
    hard = [b for b in bad if any(("selected for an array" in y or "prob.w" in y or "prep csv" in y
                                   or "raw constants" in y) for y in b["why"])]
    ok = bool(chk["a"]["ok"] and chk["b"]["ok"] and chk["c"]["ok"] and not hard)
    tag = rung_tag(case, N)
    write_csv(X.p("parts", "scalars", tag + ".csv"), scal, SCAL_COLS)
    for st in STAGES:
        if prep[st]:
            os.makedirs(X.p(st, "prep_parts"), exist_ok=True)
            C.write_csv(X.p(st, "prep_parts", tag + ".csv"), prep[st], prep_cols())
    stat = dict(case=case, rung=N, ok=ok, n=len(scal), checks=chk, bad=bad[:50], n_bad=len(bad), n_hard=len(hard),
                wall_s=time.time() - t0, seconds=T, engine=eng.kind, phi_calls=getattr(eng, "n_phi", None),
                arrays={st: len(prep[st]) for st in STAGES}, peak_bytes=eng.peak(), rss_bytes=rss_self(),
                update=X.update, corrector=corr.path, corrector_sha256=corr.sha, t=time.strftime("%F %T"),
                job=os.environ.get("SLURM_JOB_ID"), segment=os.environ.get("SLURM_RESTART_COUNT", "0"))
    if ok:
        wjson(marker(X, case, N), stat)
    else:
        wjson(X.p("done", "gen_failed", tag + ".json"), stat)
    say("%s: %d records in %.0f s (load %.0f, work %.0f, write %.0f); a %s pairs %d max dev u %s d/|d| %s d/|u| %s; "
        "b %s n %d max %s; c %s n %d max %s; flagged %d -> %s" % (
            tag, len(scal), stat["wall_s"], T["load"], T["work"], T["write"], chk["a"]["ok"], npair,
            chk["a"]["max_dev_u"], chk["a"]["max_dev_d_rel_d"], chk["a"]["max_dev_d_rel_u"], chk["b"]["ok"], len(bd),
            chk["b"]["max_dev"], chk["c"]["ok"], len(cd), chk["c"]["max_ne_dev"], len(bad), "OK" if ok else "FAILED"))
    return ok, stat


def rss_self():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except (ImportError, ValueError, OSError):
        return 0


# ================================================================================================ the real engine
class Engine(object):
    """the case's live scheme (v2_train.case_scheme, BEFORE jax) and its Ops3D: ONE build per case at the config's
    first ladder rung, as t2_prep.case does; h, dt, S, w of every record come from its own step file"""
    kind = "real"

    def __init__(self, cfg, case, root):
        if V2 not in sys.path:
            sys.path.insert(0, V2)
        import v2_train as VT                            # no jax at import
        if "jax" in sys.modules:
            raise RuntimeError("afg: jax imported before the case scheme (s5_run's import-order assert)")
        t0 = time.time()
        sch = VT.case_scheme(cfg, case, root)
        self.build_s = time.time() - t0
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import v2_ops3d as O
        import v2_unroll as U
        assert tuple(VT.HIST) == HIST, VT.HIST
        self.jnp, self.U = jnp, U
        self.ops = O.Ops3D(sch)
        self.C = U.scheme_constants()
        self.wp = np.asarray(self.ops.w, np.float64).reshape(-1)
        self.n_phi = 0
        self.S = self.h = self.dt = None

    def set_step(self, s):
        self.S = {k: self.jnp.asarray(s["S_" + k]) for k in HIST}
        self.S["t"] = float(s["S_t"])
        self.h, self.dt = float(s["h"]), float(s["dt"])

    def phi(self, u):
        _, d, _ = self.U.phi_forward(self.ops, self.C, self.S, self.h, self.jnp.asarray(u))
        self.n_phi += 1
        return np.asarray(d, np.float64)

    def q_in(self, k, qg, prev_net):
        return self.U.g7_q_in(k, 1.0, qg, prev_net)

    def channels(self, d, d_prev, u, un, q_in, k):
        return t2_channels(self.ops.kappa, self.ops.gamma, self.ops.dx, d, d_prev, u, un, self.h, q_in, k, self.dt)

    def peak(self):
        return self.U.device_peak_bytes()


def t2_channels(kappa_fn, gamma, dx, d, d_prev, u, un, h, q_in, k, dt):
    """t2_prep.one_record's own call of v2_unroll.pass_inputs (RAW meta: sigma 1, mu 0, sd 1) -> (channels 0..18
    float32, s (5,), the 4 raw constants, the 3 raw extras)"""
    import jax.numpy as jnp
    import v2_unroll as U
    kap = kappa_fn(jnp.asarray(u))
    ch, sk, c4, e3 = U.pass_inputs(C.RAW_META, jnp.asarray(d), jnp.asarray(d_prev), jnp.asarray(u), jnp.asarray(un), kap,
                                   gamma, h, dx, q_in, k, dt)
    return (np.asarray(ch[0:19]).astype(np.float32), np.asarray(sk, np.float64), np.asarray(c4, np.float64),
            np.asarray(e3, np.float64))


def make_engine(X, case):
    import t2_prep as TP
    cfg = TP.load_cfg(X.config)
    return Engine(cfg, case, X.p("casebuild", case))


# ================================================================================================ the case child
def case_cmd(X, case, smoke_rung=None, tol_a_d=None, a_d_scale=None):
    """every rung of one case without a done marker (the smoke rung first); rc 0 / 5 (a gating check) / 4"""
    guard_case(case)
    rows = [r for r in plan_rows(X) if r["case"] == case]
    if not rows:
        raise SystemExit("afg case: no records of %s in the plan" % case)
    rungs = sorted({r["N"] for r in rows})
    if smoke_rung is not None:
        if smoke_rung not in rungs:
            raise SystemExit("afg case: smoke rung %s is not a rung of %s" % (smoke_rung, case))
        rungs = [smoke_rung] + [N for N in rungs if N != smoke_rung]
    todo = [N for N in rungs if not rung_done(X, case, N)]
    sm = X.p("done", "smoke_%s.json" % case)
    if not todo:
        say("%s: every rung done already" % case)
        return 0
    corr = Corrector(X.corrector)
    bref = b_rids(X)
    eng = make_engine(X, case)
    say("%s: engine %s built in %.0f s; %d rungs to do of %d; corrector %s (%s)" % (
        case, eng.kind, getattr(eng, "build_s", 0.0), len(todo), len(rungs), corr.name, corr.sha[:12]))
    kw = dict(tol_a_d=TOL_A if tol_a_d is None else float(tol_a_d), a_d_scale=a_d_scale or "d")
    for N in todo:
        ok, stat = do_rung(X, eng, corr, [r for r in rows if r["N"] == N], bref, **kw)
        if N == smoke_rung and not (rjson(sm) or {}).get("ok"):
            ck = stat["checks"]
            real = ck["a"]["compared"] >= 1 and (bref is None or ck["b"]["compared"] >= 1) and ck["c"]["arrays"] >= 1
            wjson(sm, dict(ok=bool(ok and real), case=case, rung=N, checks=ck, not_vacuous=bool(real),
                           peak_bytes=stat["peak_bytes"], rss_bytes=stat["rss_bytes"], build_s=getattr(eng, "build_s", None),
                           wall_s=stat["wall_s"], n=stat["n"], n_bad=stat["n_bad"], engine=eng.kind))
            if not (ok and real):
                say("%s: SMOKE FAILED on rung %d: STOP" % (case, N))
                return RC_GATE
            go, t0 = X.p("done", "smoke_go.json"), time.time()
            while not os.path.exists(go):
                if os.path.exists(X.p("done", "smoke_stop.json")) or time.time() - t0 > GO_WAIT_S:
                    say("%s: no go after the smoke: STOP" % case)
                    return RC_GATE
                time.sleep(min(2.0, POLL_S))
            continue
        if not ok:
            say("%s: a gating check failed on rung %d: STOP (done/gen_failed/%s.json)" % (case, N, rung_tag(case, N)))
            return RC_GATE
    return 0


# ================================================================================================ the driver
def env_case(X, case):
    for d in (BNV, os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "hermlocked"), V2):
        if d not in sys.path:
            sys.path.insert(1, d)
    import v2_job as VJ
    import t2_prep as TP
    return VJ.env_of(TP.load_cfg(X.config), case)


def _popen(cmd, env, log):
    os.makedirs(os.path.dirname(log), exist_ok=True)
    fh = open(log, "a")
    fh.write("\n== %s %s\n" % (time.strftime("%c"), " ".join(cmd)))
    fh.flush()
    return subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=SI)


def n_procs(n_cases, peak, rss, card_bytes=None, cpus=None, mem=None):
    """processes on the card (TO_LANE_016 changes 1 and 2, j4_drv's rule): n <= CPUs - 2; n x device peak x 1.2 <=
    0.92 x the card; n x host rss x 1.2 + 8 GB <= the job's memory"""
    import j4_drv as DR
    cpus = DR.ncpu() if cpus is None else cpus
    card_bytes = DR.card()[0] if card_bytes is None else card_bytes
    n = max(1, min(int(n_cases), int(cpus) - 2))
    by_cpu = n
    while n > 1 and peak and n * peak * DR.MEM_HEADROOM > DR.CARD_USE * card_bytes:
        n -= 1
    by_card = n
    n = DR.host_cap(n, 0, int(rss or 0), mem)
    return n, dict(cases=n_cases, cpus=cpus, by_cpu=by_cpu, card_bytes=card_bytes, device_peak_bytes=peak, by_card=by_card,
                   host_rss_bytes=rss, job_mem_bytes=(DR.job_mem_bytes() if mem is None else mem), by_host=n, n=n,
                   rule="n <= CPUs - 2; n x device peak x 1.2 <= 0.92 x card; n x host rss x 1.2 + 8 GB <= job memory")


def child_env(X, case, n_max, env_of=None):
    e = dict((env_of or env_case)(X, case))
    e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.2f" % (0.92 / max(1, n_max)),
             JAX_ENABLE_X64="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return e


def child_argv(X, case, smoke_rung=None, extra=()):
    return [PY, "-B", os.path.join(CODE, "afg.py"), "case"] + X.args() + ["--case", case] + \
        (["--smoke-rung", str(int(smoke_rung))] if smoke_rung is not None else []) + list(extra)


def run_all(X, launch=None, env_of=None, extra=(), poll=POLL_S, limits=None):
    """plan -> smoke -> the rest -> report (module docstring)"""
    launch = launch or _popen
    if os.path.exists(X.p("done", "DONE")):
        say("DONE already")
        return 0
    rc, P = plan(X)                                      # the size rule first: a refusal writes nothing
    if rc:
        return rc
    os.makedirs(X.p("done"), exist_ok=True)
    os.makedirs(X.p("log"), exist_ok=True)
    rows = plan_rows(X)
    cases = sorted({r["case"] for r in rows})
    left = lambda c: [N for N in sorted({r["N"] for r in rows if r["case"] == c}) if not rung_done(X, c, N)]   # noqa: E731
    smoke = {c: N for c, N, _a, _b in P["smoke"]}
    if os.path.exists(X.p("done", "smoke_stop.json")):
        os.replace(X.p("done", "smoke_stop.json"), X.p("done", "smoke_stop_%d.json" % int(time.time())))
    import j4_drv as DR
    n_max = max(1, min(len(cases), DR.ncpu() - 2, int(os.environ.get("AFG_NPROC") or 99)))   # AFG_NPROC: a lower cap
    live, rcs = {}, {}

    def start(c):
        live[c] = launch(child_argv(X, c, smoke.get(c), extra), child_env(X, c, n_max, env_of), X.p("log", "case_%s.log" % c))
        say("start %s%s" % (c, (" (smoke rung %d first)" % smoke[c]) if c in smoke else ""))

    def reap():
        for c in list(live):
            r = live[c].poll()
            if r is not None:
                rcs[c] = r
                del live[c]
                say("end %s rc %s" % (c, r))

    def stop_all(why):
        wjson(X.p("done", "smoke_stop.json"), dict(why=why, t=time.strftime("%F %T")))
        for pr in live.values():
            try:
                pr.terminate()
            except OSError:
                pass
        while live:
            time.sleep(poll)
            reap()
    # ---- smoke
    sm_json = lambda c: rjson(X.p("done", "smoke_%s.json" % c))           # noqa: E731
    if not (rjson(X.p("done", "smoke.json")) or {}).get("ok"):
        for c in smoke:                                  # a failed smoke of an earlier start is kept aside, not read
            old = sm_json(c)
            if old is not None and not old.get("ok"):
                os.replace(X.p("done", "smoke_%s.json" % c), X.p("done", "smoke_%s_failed_%d.json" % (c, int(time.time()))))
            start(c)
        while True:
            time.sleep(poll)
            reap()
            res = {c: sm_json(c) for c in smoke}
            failed = [c for c in smoke if (res[c] is not None and not res[c].get("ok")) or (c in rcs and res[c] is None)
                      or rcs.get(c)]
            if failed:
                stop_all("smoke failed: %s" % failed)
                wjson(X.p("done", "smoke.json"), dict(ok=False, failed=failed, results=res, rcs=rcs))
                say("SMOKE FAILED (%s): STOP, exit %d" % (failed, RC_GATE))
                return RC_GATE
            if all(res[c] is not None for c in smoke):
                break
        wjson(X.p("done", "smoke.json"), dict(ok=True, results=res, t=time.strftime("%F %T")))
        say("smoke passed: %s" % {c: (res[c]["rung"], res[c]["checks"]["a"]["max_dev_d_rel_u"], res[c]["checks"]["b"][
            "max_dev"], res[c]["checks"]["c"]["max_ne_dev"]) for c in smoke})
    res = {c: sm_json(c) or {} for c in smoke}
    peak = max([int(v.get("peak_bytes") or 0) for v in res.values()] + [0])
    rss = max([int(v.get("rss_bytes") or 0) for v in res.values()] + [0])
    n, info = n_procs(n_max, peak, rss, **(limits or {}))
    wjson(X.p("report", "processes.json"), dict(info, n_max_at_start=n_max, mem_fraction_per_process=0.92 / n_max,
                                                job=os.environ.get("SLURM_JOB_ID"),
                                                segment=os.environ.get("SLURM_RESTART_COUNT", "0")))
    say("processes on the card: %d (%s)" % (n, {k: info[k] for k in ("by_cpu", "by_card", "by_host")}))
    wjson(X.p("done", "smoke_go.json"), dict(t=time.strftime("%F %T"), n=n))
    # ---- every other (case, rung)
    queue = [c for c in sorted(cases, key=lambda c: -len(left(c))) if c not in live and c not in rcs and left(c)]
    queue += [c for c in rcs if rcs[c] == 0 and left(c) and c not in queue]         # (a smoke child that ended early)
    stop = False
    while queue or live:
        while queue and len(live) < n and not stop:
            start(queue.pop(0))
        time.sleep(poll)
        reap()
        if any(rcs.values()) and not stop:
            stop, queue = True, []
            say("a child failed (%s): no further case is started" % {c: r for c, r in rcs.items() if r})
    bad = {c: r for c, r in rcs.items() if r}
    if bad:
        report(X, final=False)
        return RC_GATE if RC_GATE in bad.values() else RC_CHILD
    return report(X)


# ================================================================================================ the report
def _med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return (float(np.median(v)) if v else math.nan), len(v)


def _f(r, c):
    return C.fnum(r.get(c))


def report(X, final=True):
    rows = plan_rows(X)
    groups = sorted({(r["case"], r["N"]) for r in rows})
    done_g = [g for g in groups if rung_done(X, *g)]
    scal, stats = [], []
    for c, N in done_g:
        scal += C.read_csv(X.p("parts", "scalars", rung_tag(c, N) + ".csv"))
        stats.append(rjson(marker(X, c, N)))
    os.makedirs(X.p("report"), exist_ok=True)
    complete = len(done_g) == len(groups)
    if scal:
        write_csv(X.p("report", "afg_scalars.csv"), scal, SCAL_COLS)
    cases = sorted({r["case"] for r in rows})
    merged = {}
    for st in STAGES:                                    # the prep csv of a case once all its rungs are done
        for c in cases:
            gs = [g for g in groups if g[0] == c]
            if not all(g in done_g for g in gs):
                continue
            pr = []
            for g in gs:
                f = X.p(st, "prep_parts", rung_tag(*g) + ".csv")
                if os.path.exists(f):
                    pr += C.read_csv(f)
            if pr:
                os.makedirs(X.p(st, "prep"), exist_ok=True)
                with open(X.p(st, "prep", "%s.csv" % c) + ".tmp", "w", newline="") as fh:
                    import csv
                    wr = csv.DictWriter(fh, fieldnames=prep_cols(), extrasaction="ignore")
                    wr.writeheader()
                    wr.writerows(sorted(pr, key=lambda r: (r["split"], int(r["row"]))))
                os.replace(X.p(st, "prep", "%s.csv" % c) + ".tmp", X.p(st, "prep", "%s.csv" % c))
                merged[(st, c)] = len(pr)
    # ---- checks a, b, c over the finished rungs
    fin = lambda col: [x for x in (_f(r, col) for r in scal) if math.isfinite(x)]      # noqa: E731
    bref = b_rids(X)
    got_b = {r["rid"] for r in scal if math.isfinite(_f(r, "b_dev"))}
    plan_rids = {r["rid"] for r in rows}
    b_missing = sorted(set(bref or {}) - got_b) if complete else []
    b_not_in_plan = sorted(set(bref or {}) - plan_rids)
    layout = {}
    if complete:
        for st in STAGES:
            try:
                ls = C.load_scalars(X.p(st))
                layout[st] = {sp: len(ls[sp][0]) for sp in SPLITS}
            except SystemExit as ex:
                layout[st] = "FAILED: %s" % ex
    want_rows = (rjson(X.p("plan", "plan.json")) or {}).get("rows")
    chk = dict(
        complete=complete, rungs_done=len(done_g), rungs=len(groups), records=len(scal), records_planned=len(rows),
        a=dict(pairs=sum(int(r["a_pair"]) for r in scal), compared=len(fin("a_dev_d")),
               max_dev_u=max(fin("a_dev_u") or [math.nan]), max_dev_d_rel_d=max(fin("a_dev_d") or [math.nan]),
               max_dev_d_rel_u=max(fin("a_dev_d_over_u") or [math.nan]),
               max_dev_u_over_d=max(fin("a_dev_u_over_d") or [math.nan]),
               max_dev_u_if_update_dep=max(fin("a_dev_u_dep") or [math.nan]),
               max_dev_u_if_update_tight=max(fin("a_dev_u_tight") or [math.nan]),
               ok=all((s or {}).get("checks", {}).get("a", {}).get("ok") for s in stats)),
        b=dict(rows_in_file_first=(None if bref is None else len(bref)), compared=len(got_b),
               max_dev=max(fin("b_dev") or [math.nan]), missing=b_missing[:20], n_missing=len(b_missing),
               not_first_gate_open_records_of_run_2=b_not_in_plan[:20], tol=TOL_B, file=X.rec_csv,
               ok=bool(all((s or {}).get("checks", {}).get("b", {}).get("ok") for s in stats) and not b_missing)),
        c=dict(arrays=sum(len(fin("c_ne_dev_" + st)) for st in STAGES),
               max_ne_dev=max(fin("c_ne_dev_after1") + fin("c_ne_dev_after2") or [math.nan]), tol=CF.NE_TOL,
               layout_rows=layout, planned_rows=want_rows,
               ok=bool(all((s or {}).get("checks", {}).get("c", {}).get("ok") for s in stats)
                       and (not complete or layout == want_rows))),
        flagged=[dict(rid=r["rid"], why=r["why"]) for r in scal if r.get("why")][:100],
        n_flagged=sum(1 for r in scal if r.get("why")),
        engines=sorted({(s or {}).get("engine") for s in stats}),
        update=X.update, corrector=X.corrector, corrector_sha256=(scal[0]["corrector_sha256"] if scal else ""))
    chk["ok"] = bool(complete and chk["a"]["ok"] and chk["b"]["ok"] and chk["c"]["ok"])
    wjson(X.p("report", "checks.json"), chk)
    # ---- d: medians of r at the fire, j = 1, j = 2
    sx = {(c, N) for c, Ns in SX3 for N in Ns}
    grp = [("case", c, [r for r in scal if r["case"] == c]) for c in cases]
    grp += [("S-X3 rung", "%s N %d" % g, [r for r in scal if (r["case"], int(r["N"])) == g]) for g in sorted(sx)]
    grp += [("set", s_, [r for r in scal if r["set"] == s_]) for s_ in ("fit", "V", "H")]
    med = []
    for kind, name, g in grp:
        o = dict(kind=kind, group=name, n=len(g))
        for col in ("r_fire", "r_j1", "r_j2"):
            m, n = _med([_f(r, col) for r in g])
            v = [x for x in (_f(r, col) for r in g) if math.isfinite(x)]
            o.update({col + "_median": m, col + "_n": n, col + "_share_ge1": (float(np.mean(np.array(v) >= 1.0)) if v
                                                                              else math.nan)})
        o.update(sx3_ref_fire=SX3_REF["fire"], sx3_ref_j1=SX3_REF["j1"], sx3_ref_j2=SX3_REF["j2"])
        med.append(o)
    MC = ["kind", "group", "n"] + [c + s for c in ("r_fire", "r_j1", "r_j2") for s in ("_median", "_n", "_share_ge1")] + \
         ["sx3_ref_fire", "sx3_ref_j1", "sx3_ref_j2"]
    write_csv(X.p("report", "afg_medians_d.csv"), med, MC)
    # ---- e: bands of the plain-map rate at j = 2
    bands = []
    for kind, name, g in [("all", "all", scal)] + [("case", c, [r for r in scal if r["case"] == c]) for c in cases]:
        for which, gg in (("every record", g), ("after2 array records", [r for r in g if str(r["sel_after2"]) == "1"])):
            v = [r.get("band_j2") or "none (no j = 2 state)" for r in gg]
            o = dict(kind=kind, group=name, records=which, n=len(v))
            for b in ("0.4-0.6", "0.6-1", "other", "none (no j = 2 state)"):
                o["n_" + b] = sum(1 for x in v if x == b)
                o["share_" + b] = (o["n_" + b] / float(len(v))) if v else math.nan
            bands.append(o)
    BC = ["kind", "group", "records", "n"] + [p_ + b for b in ("0.4-0.6", "0.6-1", "other", "none (no j = 2 state)")
                                              for p_ in ("n_", "share_")]
    write_csv(X.p("report", "afg_bands_e.csv"), bands, BC)
    # ---- time
    tim = dict(rungs=len(stats), wall_sum_s=sum((s or {}).get("wall_s", 0.0) for s in stats),
               load_s=sum((s or {}).get("seconds", {}).get("load", 0.0) for s in stats),
               work_s=sum((s or {}).get("seconds", {}).get("work", 0.0) for s in stats),
               write_s=sum((s or {}).get("seconds", {}).get("write", 0.0) for s in stats),
               phi_calls=sum(int((s or {}).get("phi_calls") or 0) for s in stats),
               note="process seconds summed over the rungs; several processes share the card")
    wjson(X.p("report", "timing.json"), tim)
    with open(X.p("AFG_REPORT.md") + ".tmp", "w") as fh:
        fh.write("# AFG: after-fire records from the stored steps (TO_LANE_038)\n\n")
        fh.write("Corrector `%s` sha256 `%s`; update `%s`. Records %d of %d planned; rungs %d of %d.\n\n" % (
            X.corrector, chk["corrector_sha256"], X.update, len(scal), len(rows), len(done_g), len(groups)))
        fh.write("| Check | Result | Numbers |\n|---|---|---|\n")
        fh.write("| a | %s | pairs %d, compared %d, largest deviation u %.3e, d / |d| %.3e, d / |u| %.3e |\n" % (
            chk["a"]["ok"], chk["a"]["pairs"], chk["a"]["compared"], chk["a"]["max_dev_u"], chk["a"]["max_dev_d_rel_d"],
            chk["a"]["max_dev_d_rel_u"]))
        fh.write("| b | %s | compared %d of %s rows, largest deviation %.3e, missing %d |\n" % (
            chk["b"]["ok"], chk["b"]["compared"], chk["b"]["rows_in_file_first"], chk["b"]["max_dev"], chk["b"]["n_missing"]))
        fh.write("| c | %s | arrays %d, largest |e|_S deviation %.3e, rows %s |\n\n" % (
            chk["c"]["ok"], chk["c"]["arrays"], chk["c"]["max_ne_dev"], layout))
        fh.write("Medians of r (d), beside S-X3's %.3g / %.3g / %.3g (ladder stencil, marched):\n\n" % (
            SX3_REF["fire"], SX3_REF["j1"], SX3_REF["j2"]))
        fh.write("| Group | n | fire | j = 1 | j = 2 |\n|---|---|---|---|---|\n")
        for o in med:
            fh.write("| %s %s | %d | %.4g | %.4g | %.4g |\n" % (o["kind"], o["group"], o["n"], o["r_fire_median"],
                                                               o["r_j1_median"], o["r_j2_median"]))
        fh.write("\nShare of the j = 2 plain-map rate by band (e):\n\n| Group | Records | n | 0.4-0.6 | 0.6-1 | other |\n"
                 "|---|---|---|---|---|---|\n")
        for o in bands:
            fh.write("| %s | %s | %d | %.4g | %.4g | %.4g |\n" % (o["group"], o["records"], o["n"], o["share_0.4-0.6"],
                                                                 o["share_0.6-1"], o["share_other"]))
        fh.write("\nFlagged records: %d (report/checks.json). Files: report/afg_scalars.csv, report/afg_medians_d.csv, "
                 "report/afg_bands_e.csv, report/checks.json, report/timing.json, report/processes.json; arrays "
                 "after1/, after2/.\n" % chk["n_flagged"])
    os.replace(X.p("AFG_REPORT.md") + ".tmp", X.p("AFG_REPORT.md"))
    say("report: %d / %d rungs, %d records; a %s b %s c %s" % (len(done_g), len(groups), len(scal), chk["a"]["ok"],
                                                              chk["b"]["ok"], chk["c"]["ok"]))
    if not final:
        return RC_CHILD
    if not chk["ok"]:
        say("report: not complete or a gating check failed: no DONE")
        return RC_GATE if complete else RC_CHILD
    if chk["engines"] != ["real"] and os.environ.get("AFG_TEST") != "1":
        say("report: engines %s are not the real one: no DONE" % chk["engines"])
        return RC_INPUT
    with open(X.p("done", "DONE"), "w") as fh:
        fh.write(time.strftime("%c") + "\n")
    say("DONE")
    return 0


# ================================================================================================ main
def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dry", "plan", "case", "report", "all"))
    ap.add_argument("--night", required=True)
    ap.add_argument("--sub", default="afg")
    ap.add_argument("--first", default=None, help="Test 2's run_2 (first gate-open prep); default the ORCD path")
    ap.add_argument("--data", default=None, help="arm A's data_r0; default the ORCD path")
    ap.add_argument("--corrector", default=None, help="<cf>/W/<task>.npz of j4_cf, or 'none' (c = 0); default A-L1")
    ap.add_argument("--rec-csv", default=None, help="the per-record file of check (b); default <cf>/rec/<task>.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--update", default="dep", choices=("dep", "tight"))
    ap.add_argument("--case")
    ap.add_argument("--smoke-rung", type=int, default=None)
    ap.add_argument("--tol-a-d", type=float, default=None, help="check (a) tolerance on d (default 1e-10)")
    ap.add_argument("--a-d-scale", default=None, choices=("u", "d"),
                    help="check (a) on d: deviation relative to |d| (default, the order as written) or to |u| (lead review: literal reading is the default)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    X = Ctx(a.night, a.sub, a.first, a.data, a.corrector, a.config, a.rec_csv, a.update)
    if a.cmd == "dry":
        return dry(X)
    if a.cmd == "plan":
        return plan(X)[0]
    if a.cmd == "case":
        return case_cmd(X, a.case, a.smoke_rung, a.tol_a_d, a.a_d_scale)
    if a.cmd == "report":
        return report(X)
    extra = (["--tol-a-d", repr(a.tol_a_d)] if a.tol_a_d is not None else []) + \
            (["--a-d-scale", a.a_d_scale] if a.a_d_scale else [])
    return run_all(X, extra=extra)


if __name__ == "__main__":
    sys.exit(main())
