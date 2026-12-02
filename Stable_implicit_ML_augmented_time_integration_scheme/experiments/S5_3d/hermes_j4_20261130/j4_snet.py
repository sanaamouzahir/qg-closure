"""j4_snet.py -- S-net (Sanaa's direct order, 2 Dec 2026 ~08:10: "can we do the same in-loop experiment we did for the
linear map"): HERMES in the solver with the trained NETWORK of NN-OOL as the corrector, on the 28 rungs of the ladder,
with the measurements of S-cheap (arm C2) and S-stop (arm A3 = C2 under T3).  New file; no existing file is edited
(j4_sc, j4_ss, j4_sf, j4_nn, j4_sx, hn_inloop and every solver file are imported as they are).  Exit rule ON on every run.

ARMS (ALT, gate 0.4, exit rule ON; the 28 rungs of hn_inloop.J2_CASES: TGVk0p2_64, TGVk0p252_64, KHr_64, KHk0p0336_64,
seven N each):
  NET    NET-LS, the present stop test: S-cheap's child (j4_sc.run_child) through j4_snet_entry.py sc
  NETT3  NET-LS under S-stop's T3 (after a fire a theta stop counts only if |d_k| <= theta e_ref): S-stop's child
         (j4_ss.run_child, its wrappers unchanged, around S-cheap's child) through j4_snet_entry.py ss   -> 56 runs
  NET-LS = R-1 frozen + the pointwise network, L_log (NN-OOL arm LS), seed 2 = the median seed by held-out rho
  (pooled held-out records of TGVk0p252_64 and KHk0p0336_64: median rho vs A-L1 0.7588 / 0.7721 / 0.7665 for seeds
  0 / 1 / 2, offline/rec of job 31318733).  Weights: NIGHT/nn_ool_4/train/LS_s2/params_final.pkl, sha256 pinned
  (j4_snet_entry.PARAMS_SHA), copied by the slurm to NIGHT/snet/W/ and checked again by every child.
REFERENCES, read and never rerun: HERM and AA1 of j2r2 (the ladder's priced records); C2 of sc (S-cheap's table row +
run folder); A3 of sstop (S-stop's table row + run folder).
ORDER INSIDE THE JOB:
 1 guards (the files read, their sha256; the output folder NIGHT/snet only)
 2 memory gate (GPU, alone; exit 6): the fire programs (NET-LS, NET-R1, --check's reference) lowered and compiled at the
   real shapes (5 x 64^3 float64 d, d_prev; the network's float32 weights); need = resident (the weights) + the largest
   program's argument + output + temp - alias bytes (j4_nn.mem_gate, XLA memory_analysis) <= 0.5 x the card
   (46068 MiB, L40S); no cache: the weights are the only thing the fire keeps.  done/snet_mem_gate.json
 3 smoke (one wave, KHr_64 N 203, three steps; exit 5 on any failure):
     R1P    S-cheap's child with S-cheap's own stencil object, W = R-1 (the W_R1 inside the pinned file), sigma 1,
            A-L1's 7 offsets = S-fit's R-1 path (S-fit never ran: its R-1.npz does not exist; this is the defined
            reference)
     NETR1  this job's child, the network replaced by R-1 alone (same features / scaling / output path), --check
     NET    NET-LS, --check (every fire == j4_nn's own LS forward on float32 features, max rel <= 1e-4; finite)
     NETT3  NET-LS under T3, --check (S-stop's asserts; S-fit's T3 smoke conditions, j4_sf.t3_check)
   IDENTITY: NETR1 == R1P: bit for bit (j4_sx.identity), else every passes / steps / pieces cell equal or (numbers)
   within IDENT_REL = 1e-6 relative, row.json's errors and ledger the same way, the fire counts equal and >= 1.
   NETR1's --check: every fire == j4_taskp.roll_fn (S-cheap's map) on W_R1, <= 1e-12.
 4 timing (GPU, alone): the fire as the solver calls it (NET-LS; also NET-R1, R-1P's roll map, A-L1's, the network
   forward alone) and N2 (j4_sc.timing's network call), j4_taskp.med (5 warm-ups, median of 30 blocked calls).
   The price of one fire = (t_fire / t_N2) x the case's N2 price + 1 axpy (j4_sc.fire_price, S-cheap's rule; A-L1's
   measured 0.25).  done/sc_timing.json; the price of one fire formed on the smoke runs (done/sc_price_check.json).
 5 the 56 runs (j4_sc.runs: S-cheap's packing, caps from the smoke's peak, resume)
 6 tables (report/): sn_table.csv (per rung: HERM, AA1, C2, A3 read; NET, NETT3: dt, C, C_without_fire, C_ops, C / HERM,
   C / AA1, C / C2, C / A3 each with the final-time error ratio beside it, passes per accepted full step, steps redone
   in pieces, fires per step, rejections after a fire, S-stop's stop columns), sn_fire_counts.csv, sn_equal_error.csv
   (the planner's envelope rule: per method and case the lower (eps, C) envelope over the seven rungs, log-log
   interpolation, flat beyond the loosest envelope rung, nothing below the tightest; six targets log-spaced from the
   largest of the methods' smallest eps to the largest eps of any method), sn_status.json.
Writes only NIGHT/$SNET_SUB (env, default snet; 2 Dec 2026): json and csv, plus the copy W/LS_s2_params_final.pkl (written by the slurm).
    python j4_snet.py all     --night NIGHT [--smoke-only]
    python j4_snet.py memgate|time --night NIGHT                                     (steps, subprocesses on the card)
    python j4_snet.py tables  --night NIGHT
    python j4_snet.py plan    --night NIGHT                                          (prints the runs, writes nothing)"""
import argparse
import collections
import csv
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_snet_entry as E  # noqa: E402  (no jax at import)
import j4_ss as JSS  # noqa: E402
import j4_sf as SF  # noqa: E402

SC, NN = E.SC, E.NN
SX, HI, J, J8, TP = SC.SX, SC.HI, SC.J, SC.J8, SC.TP
THIS = os.path.abspath(__file__)
ENTRY = os.path.join(CODE, "j4_snet_entry.py")

SUB, LABEL, RULE = "snet", "S-net", "exit rule ON"        # SUB = the default output sub-folder (env SNET_SUB overrides)
# 2 Dec 2026: the output sub-folder is the env variable SNET_SUB (j4_nn's NN_SUB pattern), default "snet" unchanged, so
# the resubmission after job 31350896 (FROM_LANE_092) writes NIGHT/snet_2 and the failed NIGHT/snet stays untouched.
SUB_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
HN_ARM = "LIN_ALT_g0.4"
NET, NET_R1, R1P = E.NET, E.NET_R1, E.R1P
RUNGS28 = list(SC.RUNGS28)
# id, stencil, mode, gate, exit rule, rungs (j4_sc's arm format); the order = the order of the runs on the card
ARMS_SN = (("NET", NET, "ALT", "0.4", "on", RUNGS28), ("NETT3", NET, "ALT", "0.4", "on", RUNGS28))
ARM_N = {x[0]: x for x in ARMS_SN}
VARIANT = {"NETT3": "T3"}
ARM_KIND = {"NET": "sc", "NETT3": "ss"}
SMOKE_RUNG = ("KHr_64", 203)
SMOKE_STEPS = 3
IDENT_REL = 1e-6
# Absolute floor for the elements of LIST cells only (2 Dec 2026, job 31350896, FROM_LANE_092): an element also passes
# when |u - v| <= IDENT_LIST_FLOOR x the cell's scale (max |element| over both cells).  Why: c_mean / net_c_mean_raw
# hold five field means of c; some are ~1e-18 against ~1e-15 for the largest (cancellation in a mean over 64^3 points),
# so a different summation order inflates their RELATIVE difference (largest seen 3.3e-10, on a 5.5e-19 entry).  1e-14 x
# scale is ~45 machine eps of the cell's largest entry: it forgives only cancellation residue, never a real difference
# at the 1e-6 level of the cell.  Scalar cells keep the relative rule alone (unchanged).
IDENT_LIST_FLOOR = 1e-14
REFS_READ = ("HERM", "AA1", "C2", "A3")
C2_TAG, A3_TAG = SF.C2_TAG, SF.A3_TAG
METHODS = ("HERM", "AA1", "C2", "A3", "NET", "NETT3")
RATIOS = (("NET", "HERM"), ("NET", "AA1"), ("NET", "C2"), ("NETT3", "HERM"), ("NETT3", "AA1"), ("NETT3", "A3"),
          ("C2", "HERM"), ("A3", "HERM"), ("AA1", "HERM"))
N_TARGETS = 6


def say(m):
    print("[j4_snet %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def tag_sn(aid):
    """= j4_sc.tag_of under this job's arm lookup"""
    _, st, mode, gate, ex, _ = ARM_N[aid]
    return "%s_%s_%s_g%s_exit%s" % (aid, st.replace("-", ""), mode, gate.replace(".", "p"), ex)


def label_sn(aid):
    _, st, mode, gate, ex, _ = ARM_N[aid]
    return "%s %s %s gate %s %s" % (aid, st, mode, gate, VARIANT.get(aid, "present stop test"))


# ================================================================================================ paths and guards
def sub_of():
    """the output sub-folder of NIGHT: env SNET_SUB, default "snet"; one plain path component (j4_snet.slurm checks the
    same rule)"""
    v = os.environ.get("SNET_SUB", "") or SUB
    if not SUB_RE.match(v) or v in (".", ".."):
        say("STOP: SNET_SUB=%r is not one plain folder name" % v)
        raise SystemExit(2)
    return v


def job_dir(a):
    return os.path.join(a.night, sub_of())


def al1_cf(a):
    return os.path.join(a.night, "j4a", "cf")


def reads(a):
    n = a.night
    return [n, os.path.join(n, "j2r2"), os.path.join(n, "sc"), os.path.join(n, "sstop"), os.path.join(n, "lin"),
            os.path.join(n, "j4a"), os.path.join(n, "nn_ool_4"), os.path.join(n, "sfit"), os.path.join(n, "af")]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    sub = sub_of()
    if h != os.path.realpath(os.path.join(a.night, sub)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, sub))
        raise SystemExit(2)


def guards(a, H):
    """the files this job reads, with their sha256 (done/sn_reads.json).  STOP, exit 2: the weights (source and copy) not
    the pinned file, a reference missing, a file changed between segments"""
    miss = []
    src = os.path.join(a.night, E.PARAMS_SRC)
    out = {}
    for nm, p in (("params_source", src), ("params_copy", E.params_path(H))):
        sha = SC.sha256(p) if os.path.exists(p) else None
        out[nm] = dict(file=p, sha256=sha)
        if sha != E.PARAMS_SHA:
            miss.append("%s has sha256 %s; pinned %s" % (p, sha, E.PARAMS_SHA))
    for p in (os.path.join(a.night, "lin", "DONE"), os.path.join(a.night, "lin", "lin_W.npz"),
              os.path.join(a.night, "sc", "done", "DONE"), os.path.join(a.night, "sc", "report", "sc_table_A.csv"),
              os.path.join(a.night, "sstop", "done", "DONE"), os.path.join(a.night, "sstop", "report", "ss_table.csv")):
        if not os.path.exists(p):
            miss.append("%s missing" % p)
    for p in (os.path.join(a.night, "j2r2", "runs"), os.path.join(a.night, "sc", "runs", C2_TAG),
              os.path.join(a.night, "sstop", "runs", A3_TAG)):
        if not os.path.isdir(p):
            miss.append("%s missing" % p)
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)
    for k, p in (("sc_table", os.path.join(a.night, "sc", "report", "sc_table_A.csv")),
                 ("ss_table", os.path.join(a.night, "sstop", "report", "ss_table.csv")),
                 ("ladder_lin_W", os.path.join(a.night, "lin", "lin_W.npz")),
                 ("A-L1", os.path.join(al1_cf(a), "W", "A-L1.npz"))):
        out[k] = dict(file=p, sha256=(SC.sha256(p) if os.path.exists(p) else None))
    p = os.path.join(H, "done", "sn_reads.json")
    old = J.rjson(p)
    if old and {k: v["sha256"] for k, v in old.items()} != {k: v["sha256"] for k, v in out.items()}:
        say("STOP: a file this job reads changed since its first segment (%s)" % p)
        raise SystemExit(2)
    J.wjson(p, out)
    return out


# ================================================================================================ step 2: memory gate
def field_shape():
    n = round((HI.NVEC // 5) ** (1.0 / 3.0))
    assert 5 * n ** 3 == HI.NVEC
    return (5, n, n, n)


def mem_programs(P, W_R1):
    jax, _ = NN.jx()
    S = jax.ShapeDtypeStruct
    Ps = [(S(W.shape, np.float32), S(b.shape, np.float32)) for W, b in P]
    ds = S(field_shape(), np.float64)
    return [("fire %s" % NET, E.fire_fn(W_R1, NET), (Ps, ds, ds)), ("fire %s" % NET_R1, E.fire_fn(W_R1, NET_R1), (Ps, ds, ds)),
            ("--check reference of %s" % NET, E.ref_fn(W_R1, NET), (Ps, ds, ds))]


def memgate_step(a, card=None, frac=None):
    """-> rc 0 / 6; done/snet_mem_gate.json (j4_nn.mem_gate's record), snet_mem_gate_FAILED.json on failure"""
    H = job_dir(a)
    P, W_R1, path, sha = E.load_params(H)
    resident = int(sum(W.nbytes + b.nbytes for W, b in P) + W_R1.nbytes)
    res = NN.mem_gate(mem_programs(P, W_R1), resident, card=card, frac=frac)
    res.update(params=path, params_sha256=sha, field_shape=list(field_shape()), cache_bytes_on_card=0,
               note="cache-free: the fire keeps the weights only (resident); d, d_prev, X and the hidden layers are the "
                    "program's arguments / temporaries.  Each solver process of the packing holds its own copy; the "
                    "packing itself is capped from the smoke's measured peak (j4_sc.runs, J.caps)")
    J.wjson(os.path.join(H, "done", "snet_mem_gate.json"), res)
    if not res["ok"]:
        J.wjson(os.path.join(H, "done", "snet_mem_gate_FAILED.json"), res)
    say("memory gate: need %.3f GB (resident %.6f GB + largest program %.3f GB) vs budget %.2f GB: %s" % (
        res["need_bytes"] / 1e9, res["resident_bytes"] / 1e9, res["largest_program_bytes"] / 1e9, res["budget_bytes"] / 1e9,
        "OK" if res["ok"] else "REFUSED"))
    return 0 if res["ok"] else 6


# ================================================================================================ the run path
_SC_CMD_OF = SC.cmd_of


def cmd_child(a, H, case, N, kind, stencil, tag, max_steps=None, variant=None, check=False):
    """hn_inloop's child command (arm LIN_ALT_g0.4, exit on) with this job's entry as the script, the child named"""
    base = SX.base_of(H, tag, bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, HN_ARM, "on", HI.attempt_root(base), max_steps)
    cmd = cmd[:2] + [ENTRY, kind] + cmd[3:] + ["--stencil", stencil, "--cf", job_dir(a)]
    if kind == "ss":
        cmd += ["--child", "sc", "--variant", variant]
    if check:
        cmd += ["--check"]
    return cmd, env, base


def cmd_of_sn(a, H, case, N, aid=None, max_steps=None, plain=None, ladder=None):
    """NET / NETT3: the entry's child (--check on smoke runs); anything else: S-cheap's cmd_of, unchanged"""
    if aid not in ARM_N:
        return _SC_CMD_OF(a, H, case, N, aid=aid, max_steps=max_steps, plain=plain, ladder=ladder)
    st = ARM_N[aid][1]
    return cmd_child(a, H, case, N, ARM_KIND[aid], st, tag_sn(aid), max_steps, VARIANT.get(aid), bool(max_steps))


def arm_sn():
    d = {k: v for k, v in SC.ARM.items() if k not in SC.ARM_SG}
    d.update(ARM_N)
    return d


def sn():
    """S-cheap's module names bound to this job's values for the length of one call of S-cheap's own function"""
    return SC._swapped(ARMS=ARMS_SN, ARM=arm_sn(), cmd_of=cmd_of_sn, STENCILS=(NET,), fire_price=SC.fire_price)


def plan(a, H):
    with sn():
        return SC.plan(a, H)                             # NET on the 28 rungs, then NETT3


# ================================================================================================ step 3: smoke
def smoke_items(a, H):
    c, N = SMOKE_RUNG
    ms = SMOKE_STEPS
    it = []
    for key, kind, st, tag, var, chk in (("R1P", "sc", R1P, "R1P_ALT_g0p4_exiton_ref", None, False),
                                         ("NETR1", "sc", NET_R1, "NETR1_ALT_g0p4_exiton_ident", None, True)):
        cmd, env, _ = cmd_child(a, H, c, N, kind, st, tag, ms, var, chk)
        it.append((key, cmd, env, c, N))
    for aid in ("NET", "NETT3"):
        cmd, env, _ = cmd_of_sn(a, H, c, N, aid=aid, max_steps=ms)
        it.append((aid, cmd, env, c, N))
    return it


def _fl(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _num_cmp(x, y, path, bad, worst, rel):
    """nested json values: equal, or numbers within rel (relative); -> worst relative difference"""
    if isinstance(x, dict) and isinstance(y, dict):
        for k in set(x) | set(y):
            worst = _num_cmp(x.get(k), y.get(k), "%s.%s" % (path, k), bad, worst, rel)
        return worst
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            bad.append("%s: lengths %d vs %d" % (path, len(x), len(y)))
            return worst
        for i, (u, v) in enumerate(zip(x, y)):
            worst = _num_cmp(u, v, "%s[%d]" % (path, i), bad, worst, rel)
        return worst
    if x == y:
        return worst
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)      # noqa: E731
    if num(x) and num(y) and math.isfinite(x) and math.isfinite(y):
        r = abs(x - y) / max(abs(x), abs(y))
        if r > rel:
            bad.append("%s: %r vs %r (rel %.3e)" % (path, x, y, r))
        return max(worst, r)
    bad.append("%s: %r vs %r" % (path, x, y))
    return worst


def _list_of(v):
    """a csv cell holding a JSON list of finite numbers -> that list of floats, else None"""
    if not isinstance(v, str) or not v.lstrip().startswith("["):
        return None
    try:
        x = json.loads(v)
    except ValueError:
        return None
    if not isinstance(x, list):
        return None
    num = lambda u: isinstance(u, (int, float)) and not isinstance(u, bool) and math.isfinite(u)      # noqa: E731
    return [float(u) for u in x] if all(num(u) for u in x) else None


def list_cell_cmp(v1, v2, rel=IDENT_REL, floor=IDENT_LIST_FLOOR):
    """two list cells (job 31350896, FROM_LANE_092): element by element, each within rel relative, or within floor x the
    cell's scale (max |element| over both).  -> (problem or None, worst relative difference over the elements judged by
    the relative rule, number of elements that passed by the floor only).  Not two numeric lists, or lengths differ:
    a problem."""
    x, y = _list_of(v1), _list_of(v2)
    if x is None or y is None:
        return "not two numeric lists", 0.0, 0
    if len(x) != len(y):
        return "lengths %d vs %d" % (len(x), len(y)), 0.0, 0
    scale = max([abs(u) for u in x + y] or [0.0])
    worst, nfl, bad = 0.0, 0, []
    for i, (u, v) in enumerate(zip(x, y)):
        if u == v:
            continue
        diff = abs(u - v)
        r = diff / max(abs(u), abs(v))
        if r <= rel:
            worst = max(worst, r)
        elif diff <= floor * scale:
            nfl += 1
        else:
            worst = max(worst, r)
            bad.append("[%d] rel %.3e, abs %.3e > %g x scale %.3e" % (i, r, diff, floor, scale))
    return ("; ".join(bad) if bad else None), worst, nfl


def near_identity(da, db, rel=IDENT_REL):
    """NETR1 (db) against R1P (da): j4_sx.identity (bit for bit, recorded); the gate is: every cell of passes / steps /
    pieces csv (timing columns dropped, cs_erefcmp.rows) equal or, both numbers, within rel; row.json's errors and
    ledger_by_comp the same way"""
    import cs_erefcmp as EC
    out = dict(bitwise=SX.identity(da, db, short=True), tol=rel)
    bad, worst, n, nfloor = [], 0.0, 0, 0
    for f in ("passes.csv", "steps.csv", "pieces.csv"):
        pa, pb = os.path.join(da or "", f), os.path.join(db or "", f)
        if not os.path.exists(pa) and not os.path.exists(pb):
            continue
        x, y = EC.rows(pa), EC.rows(pb)
        if x is None or y is None or len(x) != len(y):
            bad.append("%s: rows %s vs %s" % (f, None if x is None else len(x), None if y is None else len(y)))
            continue
        for i, (r1, r2) in enumerate(zip(x, y)):
            for k in sorted(set(r1) | set(r2)):
                v1, v2 = r1.get(k), r2.get(k)
                n += 1
                if v1 == v2:
                    continue
                f1, f2 = _fl(v1), _fl(v2)
                if (f1 is None or f2 is None) and _list_of(v1) is not None and _list_of(v2) is not None:
                    # list cells (c_mean, net_c_mean_raw, D_share: 5 numbers each): element by element (job 31350896,
                    # FROM_LANE_092: before, any non-bit-identical list cell failed; the largest real difference was
                    # 3.3e-10 relative against the 1e-6 rule)
                    pr, r, nfl = list_cell_cmp(v1, v2, rel)
                    worst, nfloor = max(worst, r), nfloor + nfl
                    if pr:
                        bad.append("%s row %d %s: %r vs %r (%s)" % (f, i, k, v1, v2, pr))
                    continue
                if f1 is None or f2 is None:
                    bad.append("%s row %d %s: %r vs %r" % (f, i, k, v1, v2))
                    continue
                r = abs(f1 - f2) / max(abs(f1), abs(f2))
                worst = max(worst, r)
                if r > rel:
                    bad.append("%s row %d %s: %r vs %r (rel %.3e)" % (f, i, k, v1, v2, r))
    ra = J.rjson(os.path.join(da or "", "row.json"), {}) or {}
    rb = J.rjson(os.path.join(db or "", "row.json"), {}) or {}
    for k in ("errors", "ledger_by_comp"):
        if k not in ra or k not in rb:
            bad.append("row.json: %s missing (%s, %s)" % (k, k in ra, k in rb))
            continue
        worst = _num_cmp(ra[k], rb[k], "row.json:" + k, bad, worst, rel)
    out.update(ok=bool(out["bitwise"].get("ok")) or (not bad and n > 0), cells=n, max_rel=worst, problems=bad[:10],
               n_problems=len(bad), list_floor=IDENT_LIST_FLOOR, list_elements_by_floor=nfloor,
               rule="bit for bit, else every cell equal or within %g relative (numbers); list cells element by element, "
                    "%g relative or <= %g x the cell's max |element|" % (rel, rel, IDENT_LIST_FLOOR))
    return out


def snet_check_ok(d, want_net):
    ck = (J.rjson(os.path.join(d, E.CHECK_FILE), {}) if d else {}) or {}
    ok = bool(ck.get("check_ok")) and ck.get("net") == want_net and ck.get("params_sha256") == E.PARAMS_SHA
    return ok, ck


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    items = smoke_items(a, H)
    got = JSS._launch(H, items)
    res, ok, peaks, rows = dict(tree_commit=J.tree(), runs=[], rung=list(SMOKE_RUNG), steps=SMOKE_STEPS), True, [], {}
    for key, cmd, env, c, N in items:
        rc, d = got[key]
        r = JSS._peak(c, N, d, rc)
        peaks.append(r.get("peak_bytes") or 0)
        v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
        sv = J.rjson(os.path.join(d, "sc_variant.json"), {}) or {}
        fires = (v.get("lin_cnt") or {}).get("fires")
        g = bool(J.nof_accept(d, rc)[0] and r.get("C") is not None and v.get("exit_installed") and not v.get("rec_errors")
                 and sv.get("schemes", 0) >= 1 and (fires or 0) >= 1 and sv.get("map_built"))
        why = []
        if key != "R1P":
            ck_ok, ck = snet_check_ok(d, NET_R1 if key == "NETR1" else NET)
            g = g and ck_ok
            why += [] if ck_ok else ["snet_check.json: %s" % {k: ck.get(k) for k in ("check_ok", "net", "fires",
                                                                                      "check_record")}]
        else:
            ck = J.rjson(os.path.join(d, E.CHECK_FILE), {}) or {}
            g = g and ck.get("corr_class") == "StencilCorr" and sv.get("stencil") == R1P
        t3 = None
        if key == "NETT3":
            t3 = SF.t3_check(d)
            g = g and t3["ok"]
        rows[key] = dict(run=key, case=c, N=N, rc=rc, ok=bool(g), dir=d, C=r.get("C"), failed=r.get("failed"),
                         peak_bytes=r.get("peak_bytes"), lin_cnt=v.get("lin_cnt"), exit=v.get("exit"), sc=sv,
                         snet_check=ck, t3_check=t3, why=why)
        res["runs"].append(rows[key])
        ok = ok and g
    idn = near_identity(rows["R1P"]["dir"], rows["NETR1"]["dir"])
    idn["fires_R1P"] = (rows["R1P"].get("lin_cnt") or {}).get("fires")
    idn["fires_NETR1"] = (rows["NETR1"].get("lin_cnt") or {}).get("fires")
    idn["ok"] = bool(idn["ok"] and idn["fires_R1P"] == idn["fires_NETR1"] and (idn["fires_R1P"] or 0) >= 1)
    ok = ok and idn["ok"]
    res.update(identity_NETR1_vs_R1P=idn, ok=bool(ok), peak_bytes=max(peaks) if peaks else None,
               fires={k: (x.get("lin_cnt") or {}).get("fires") for k, x in rows.items()})
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s (identity NETR1 == R1P: %s, bitwise %s, max rel %.2e; fires %s; runs %s)" % (
        "OK" if ok else "STOP", idn["ok"], (idn["bitwise"] or {}).get("ok"), idn["max_rel"], res["fires"],
        {k: x["ok"] for k, x in rows.items()}))
    return res


# ================================================================================================ step 4: timing
def time_step(a):
    """the fire as the solver calls it and N2, alone on the card (j4_taskp.med).  -> done/sc_timing.json (the file
    j4_sc.fire_price reads; key NET-LS)"""
    H = job_dir(a)
    P, W_R1, path, sha = E.load_params(H)
    jax, jnp = NN.jx()
    from ml3d.g7 import models as Mo
    rng = np.random.default_rng(0)                       # j4_sc.timing's inputs
    sig = jnp.asarray(rng.uniform(size=5))               # noqa: F841  (drawn to keep j4_sc.timing's random stream)
    d, dp = (jnp.asarray(rng.normal(size=field_shape())) for _ in range(2))
    Pj = E.device_params(P)
    f_net, f_r1 = E.fire_fn(W_R1, NET), E.fire_fn(W_R1, NET_R1)
    T, info = {}, {}
    T[NET] = TP.med(lambda: f_net(Pj, d, dp))
    T[NET_R1] = TP.med(lambda: f_r1(Pj, d, dp))
    g_of, _ = NN.make_fns(False, None, "log")
    sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)[:, None, None, None]
    X32 = NN.feats_full(jnp.concatenate([d / sd, dp / sd], axis=0)).astype(jnp.float32)
    gj = jax.jit(g_of)
    T["network_forward_only"] = TP.med(lambda: gj(Pj, X32))
    r1 = TP.roll_fn(E.OFF7)
    W1j, one = jnp.asarray(W_R1, jnp.float64), jnp.ones(5, jnp.float64)
    T[R1P] = TP.med(lambda: r1(W1j, one, d, dp))
    pal1 = os.path.join(al1_cf(a), "W", "A-L1.npz")
    if os.path.exists(pal1):
        st = E._LOAD0("A-L1", al1_cf(a))
        fa, Wa, sa = TP.roll_fn(st["offs"]), jnp.asarray(st["W"], jnp.float64), jnp.asarray(st["sigma"], jnp.float64)
        T["A-L1"] = TP.med(lambda: fa(Wa, sa, d, dp))
        info["A-L1"] = dict(file=pal1, sha256=st["sha256"])
    spec = Mo.layer_spec("dil2t_w8", 26, 5)
    PN = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
    x = jnp.asarray(rng.normal(size=(1, 26) + field_shape()[1:]), jnp.float32)
    fn = jax.jit(lambda P_, x_: Mo.forward(P_, x_, spec, 3, "sep"))
    T["N2"] = TP.med(lambda: fn(PN, x))
    info[NET] = dict(params=path, sha256=sha, charge_per_fire=E.charge_net(NET), what=(
        "the solver's fire: features (A-L1's 70 columns by rolls) + R-1 (float64) + the network (float32) + scaling"))
    info[NET_R1] = dict(params=path, sha256=sha, charge_per_fire=E.charge_net(NET_R1), what="the same path, R-1 alone")
    info[R1P] = dict(what="j4_taskp.roll_fn(A-L1's 7 offsets) with W_R1 (S-cheap's map)")
    info["network_forward_only"] = dict(what="g(P, X32) alone on prebuilt float32 features (record only)")
    out = dict(seconds=T, ratio_to_N2={k: v / T["N2"] for k, v in T.items()}, stencils=info, device=str(jax.devices()[0]),
               rule="median of 30 blocked calls after 5 warm-ups, alone on the card (j4_taskp.med); N2 = j4_sc.timing's "
                    "network call; the price of a fire = ratio x the case's N2 price + 1 axpy (j4_sc.fire_price)")
    J.wjson(os.path.join(H, "done", "sc_timing.json"), out)
    say("timing: %s" % {k: "%.3f ms" % (1e3 * v) for k, v in T.items()})
    return 0


def price_check(a, H, sm):
    with sn():                                           # S-cheap's price_check: NET-LS must price on the smoke runs
        return SC.price_check(a, H, sm)


def runs(a, H, sm):
    say("S-net: %d runs through S-cheap's runs() (its packing, caps, resume; its log label reads 'S-cheap')" % (
        sum(len(x[5]) for x in ARMS_SN)))
    with sn():
        return SC.runs(a, H, sm)


# ================================================================================================ step 6: tables
def dt_of(d):
    """the step h of the run's full attempts (passes.csv, column h; the most common value)"""
    p = d and os.path.join(d, "passes.csv")
    if not p or not os.path.exists(p):
        return None
    c = collections.Counter()
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("kind") == "full" and _fl(r.get("h")) is not None:
                c[_fl(r["h"])] += 1
    return c.most_common(1)[0][0] if c else None


def ref_dirs(a, c, N):
    return dict(HERM=SX.j2_run(a, "HERM", c, N), AA1=SX.j2_run(a, "AA1", c, N),
                C2=HI.run_dir(SX.base_of(os.path.join(a.night, "sc"), C2_TAG), c, N),
                A3=HI.run_dir(SX.base_of(os.path.join(a.night, "sstop"), A3_TAG), c, N))


def own_row(a, H, aid, c, N, herm):
    with sn():
        r = SC.own_row(a, H, aid, c, N, herm, None)
    r.update(label=LABEL, stencil=NET, arm=label_sn(aid), exit="on", rule=RULE, variant=VARIANT.get(aid, "present"),
             note="this job's run; the fire priced at this job's card timing of the network fire (done/sc_timing.json)")
    if r.get("status") == "no records":
        return r
    d = HI.run_dir(SX.base_of(H, tag_sn(aid)), c, N)
    ck = J.rjson(os.path.join(d, E.CHECK_FILE), {}) or {}
    r.update(params_sha256=ck.get("params_sha256"), corr_class=ck.get("corr_class"), net=ck.get("net"))
    r["ok"] = bool(r.get("ok") and ck.get("params_sha256") == E.PARAMS_SHA and ck.get("corr_class") == "NetCorr"
                   and ck.get("net") == NET)
    if aid in VARIANT:                                   # S-stop's counters and its row rule (j4_ss.own_row, j4_sf.own_row)
        ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
        cnt = ss.get("counts") or {}
        r.update(sstop_after_fire=ss.get("after_fire_logged"), sstop_changed=cnt.get("changed"),
                 sstop_theta_removed=cnt.get("theta_removed"), sstop_theta_added=cnt.get("theta_added"),
                 sstop_violations=ss.get("violations"), sstop_cross_check=(ss.get("cross_check") or {}).get("ok"))
        r["ok"] = bool(r["ok"] and ss.get("variant") == VARIANT[aid] and ss.get("violations") == 0
                       and cnt.get("theta_added") == 0 and (ss.get("cross_check") or {}).get("ok") is True)
    return r


FIRST = ("label", "case", "N", "dt", "arm", "arm_id", "stencil", "variant", "exit", "rule", "ok", "status", "C",
         "C_without_fire", "C_ops", "r_C", "r_eps", "r_C_vs_AA1", "r_eps_vs_AA1", "r_C_vs_C2", "r_eps_vs_C2", "r_C_vs_A3",
         "r_eps_vs_A3", "eps", "ppafs", "pps_with_start", "steps", "full_steps_accepted", "steps_fell_back",
         "redone_in_pieces_steps", "rejected_total", "rejected_after_fire", "rejected_f0", "rejected_f1", "rejected_f2",
         "rejected_f3", "rejected_f4", "rejected_f5plus", "fires", "fires_per_step", "price_fire_measured",
         "price_fire_ops", "n2_price", "t_map_ms", "ratio_map_over_N2", "ppafs_after_first_fire", "stop_theta",
         "stop_floor", "stop_phi_pre_floor", "stop_phi_pre_theta", "stop_other", "theta_after_fire", "theta_after_accel",
         "med_last_d_over_eref", "sstop_after_fire", "sstop_changed", "sstop_theta_removed", "sstop_theta_added",
         "sstop_violations", "sstop_cross_check", "params_sha256")
LEGEND = dict(
    dt="the step h of the run's full attempts (passes.csv)",
    C="cost in right-hand-side evaluations (V2 pricer); NET / NETT3: the fire at its MEASURED price (t_fire / t_N2 x the "
      "case's N2 price + 1 axpy, this job's card timing, j4_sc.fire_price); C2 / A3: read, priced at their jobs' timing",
    C_ops="NET / NETT3: the ledger with the fire charged as R-1's arithmetic only (350 taps + 10 scale + 1 norm + 1 axpy, "
          "= sc_variant.json's charge_per_fire); NOT a price of the network: C replaces that charge by the measured fire",
    r_C="C / C of the ladder's HERM (exit rule on), same rung; r_eps = eps / HERM's eps",
    r_C_vs_AA1="C / C of the ladder's Anderson depth 1; r_eps_vs_AA1 the error ratio beside it",
    r_C_vs_C2="C / C of S-cheap's C2 (A-L1, ALT 0.4, present test); r_eps_vs_C2 beside it",
    r_C_vs_A3="C / C of S-stop's A3 (A-L1, ALT 0.4, T3); r_eps_vs_A3 beside it",
    eps="final-time relative error err_rel_l2 (the run's own record)", ppafs="passes per accepted full step",
    steps_fell_back="steps redone in pieces (the pricer's count); redone_in_pieces_steps the same from passes.csv",
    rejected_after_fire="attempts rejected after a fire (rate trajectories); rejected_f0..f5plus by number of fires",
    fires_per_step="fires / counted steps", stop_theta="j4_ss.stop_stats on the run's passes.csv")


def envelope(pts):
    """[(eps, C, N)] -> the lower envelope sorted by eps: the points no other point beats on both eps and C"""
    E_, best = [], math.inf
    for e, C, N in sorted(pts):
        if C < best:
            E_.append((e, C, N))
            best = C
    return E_


def cost_at(E_, t):
    """log C against log eps between envelope rungs; flat beyond the loosest; None below the tightest"""
    if not E_ or t < E_[0][0] * (1 - 1e-12):
        return None
    if t >= E_[-1][0]:
        return E_[-1][1]
    t = max(t, E_[0][0])
    for (e0, c0, _), (e1, c1, _) in zip(E_, E_[1:]):
        if e0 <= t <= e1:
            if e1 == e0:
                return c0
            w = (math.log(t) - math.log(e0)) / (math.log(e1) - math.log(e0))
            return math.exp(math.log(c0) + w * (math.log(c1) - math.log(c0)))
    return None


def equal_error(rows):
    """per case: N_TARGETS targets log-spaced from max over methods of min eps to max over methods of max eps"""
    out = []
    for case in sorted({r["case"] for r in rows}, key=lambda c: [x for x, _ in RUNGS28].index(c)):
        P = {}
        for m in METHODS:
            P[m] = [(_fl(r.get("eps")), _fl(r.get("C")), int(float(r["N"]))) for r in rows
                    if r["case"] == case and r.get("arm_id") == m and r.get("ok") is True and (_fl(r.get("eps")) or 0) > 0
                    and (_fl(r.get("C")) or 0) > 0]
        have = [m for m in METHODS if P[m]]
        base = dict(case=case, held_out=case in ("TGVk0p252_64", "KHk0p0336_64"),
                    rungs_used=json.dumps({m: len(P[m]) for m in METHODS}))
        if len(have) != len(METHODS):
            out.append(dict(base, status="methods without rows: %s" % [m for m in METHODS if not P[m]]))
            continue
        Ev = {m: envelope(P[m]) for m in METHODS}
        lo = max(min(p[0] for p in P[m]) for m in METHODS)
        hi = max(max(p[0] for p in P[m]) for m in METHODS)
        for i in range(N_TARGETS):
            t = math.exp(math.log(lo) + i / float(N_TARGETS - 1) * (math.log(hi) - math.log(lo))) if hi > lo else lo
            v = {m: cost_at(Ev[m], t) for m in METHODS}
            row = dict(base, target_index=i + 1, eps_target=t)
            row.update({"C_%s" % m: v[m] for m in METHODS})
            for x, y in RATIOS:
                row["%s_over_%s" % (x, y)] = (v[x] / v[y]) if (v[x] is not None and v[y]) else None
            row.update({"envelope_rungs_%s" % m: " ".join(str(p[2]) for p in Ev[m]) for m in METHODS})
            row.update(eps_tightest_reached=lo, eps_loosest_reached=hi, rule=(
                "lower envelope (Pareto) per method over its rungs; log-log interpolation between envelope rungs; flat "
                "(cost of the loosest envelope rung) beyond it; nothing below the tightest; %d targets log-spaced from "
                "max over the six methods of min eps to max over them of max eps; exit rule ON; C at measured fire "
                "price" % N_TARGETS))
            out.append(row)
    return out


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    sc, sc_src = SC.sc_rows(a)
    at, a_src = SF.a3_rows(a)
    rows, bad, miss = [], [], []
    for c, N in RUNGS28:
        rd = ref_dirs(a, c, N)
        herm, aa1 = (SC.ladder_row(a, H, arm, "on", c, N) for arm in ("HERM", "AA1"))
        SX.ratios(aa1, herm)
        c2 = SC.sc_row(sc, sc_src, "C2", c, N)
        a3 = SF.a3_row(at, a_src, c, N)
        for name, r in (("HERM", herm), ("AA1", aa1), ("C2", c2), ("A3", a3)):
            r.update(exit="on", rule=RULE, arm_id=name)
            if name in ("C2", "A3"):
                JSS.vs(r, aa1, "AA1")
                if r.get("status") and not r.get("ok"):
                    miss.append("%s %s N %s: %s" % (name, c, N, r["status"]))
            if name == "A3":
                JSS.vs(r, c2, "C2")
            JSS.add_stops(r, rd.get(name))
            r["dt"] = dt_of(rd.get(name))
            rows.append(r)
        for aid, *_ in ARMS_SN:
            r = own_row(a, H, aid, c, N, herm)
            JSS.vs(r, aa1, "AA1")
            JSS.vs(r, c2, "C2")
            JSS.vs(r, a3, "A3")
            d = HI.run_dir(SX.base_of(H, tag_sn(aid)), c, N)
            JSS.add_stops(r, d)
            r["dt"] = dt_of(d)
            if not r.get("ok"):
                bad.append("%s %s N %s" % (aid, c, N))
            rows.append(r)
    rows = [dict([(k, r.get(k)) for k in FIRST] + [(k, v) for k, v in r.items() if k not in FIRST]) for r in rows]
    HI._wcsv(os.path.join(rep, "sn_table.csv"), rows)
    fcols = ("case", "N", "arm_id", "attempts_total", "rejected_total", "rejected_f0", "rejected_f1", "rejected_f2",
             "rejected_f3", "rejected_f4", "rejected_f5plus", "rejected_pass_budget", "rejected_rate_gt1", "stops_status")
    HI._wcsv(os.path.join(rep, "sn_fire_counts.csv"), [{k: r.get(k) for k in fcols} for r in rows])
    ee = equal_error(rows)
    HI._wcsv(os.path.join(rep, "sn_equal_error.csv"), ee or [dict(empty=1)])
    shas = lambda p: dict(file=p, sha256=(SC.sha256(p) if p and os.path.exists(p) else None))       # noqa: E731
    J.wjson(os.path.join(rep, "sn_status.json"), dict(
        label=LABEL, rule="exit rule ON on every row", failed=bad, runs=sum(len(x[5]) for x in ARMS_SN),
        arms={x[0]: label_sn(x[0]) for x in ARMS_SN}, references_read=list(REFS_READ), read_rows_missing=miss,
        columns=LEGEND, tree_commit=J.tree(), s_cheap_table=shas(sc_src), s_stop_table=shas(a_src),
        ladder=os.path.join(a.night, "j2r2"), params=dict(file=E.params_path(H), sha256=E.PARAMS_SHA, source=E.PARAMS_SRC),
        timing=J.rjson(os.path.join(H, "done", "sc_timing.json")), mem_gate=J.rjson(os.path.join(H, "done", "snet_mem_gate.json")),
        equal_error_rows=len(ee),
        note="HERM / AA1: the ladder's priced records; C2: S-cheap's table row; A3: S-stop's table row (each priced at its "
             "own job's card timing); the stop columns of every row from that run's own passes.csv"))
    say("tables: %d rows; failed %s; read rows missing %d; equal-error rows %d" % (len(rows), bad, len(miss), len(ee)))
    return bad


# ================================================================================================ driver
def sub_step(a, H, name, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    cmd = [J.PY, "-B", THIS, name, "--night", a.night]
    with open(os.path.join(H, "log", "sn_%s.log" % name), "a") as lg:
        return subprocess.call(cmd, cwd=J.SI, env=env, stdout=lg, stderr=subprocess.STDOUT)


def all_(a, H):
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    guards(a, H)
    if not (J.rjson(os.path.join(H, "done", "snet_mem_gate.json"), {}) or {}).get("ok"):
        rc = sub_step(a, H, "memgate")
        if rc != 0:
            say("STOP: the memory gate refused or failed (rc %d; done/snet_mem_gate*.json, log/sn_memgate.log)" % rc)
            return 6
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    tm = J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}
    if (tm.get("ratio_to_N2") or {}).get(NET) is None:
        sub_step(a, H, "time")
        tm = J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}
    if (tm.get("ratio_to_N2") or {}).get(NET) is None:
        say("STOP: the timing (done/sc_timing.json) is missing: no price of the fire (log/sn_time.log)")
        return 5
    if not price_check(a, H, sm):
        say("STOP: the price of a fire could not be formed on the smoke runs (done/sc_price_check.json)")
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("all", "memgate", "time", "tables", "plan"))
    ap.add_argument("--night", required=True)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.sub, a.j2, a.sc, a.sq, a.sg, a.only, a.cf = sub_of(), "j2r2", "sc", "sq", "sg", None, None
    H = job_dir(a)
    if a.cmd == "plan":
        for x in plan(a, H):
            print(x[0], " ".join(x[4]))
        return 0
    out_guard(a, H)
    for s in ("log", "done", "report", "smoke", "smoke/results", "W"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    os.environ["HN_SUB"] = a.sub
    if a.cmd == "memgate":
        return memgate_step(a)
    if a.cmd == "time":
        return time_step(a)
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    return all_(a, H)


if __name__ == "__main__":
    sys.exit(main())
