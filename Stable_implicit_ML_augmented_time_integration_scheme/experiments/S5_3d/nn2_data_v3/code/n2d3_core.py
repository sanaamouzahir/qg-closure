"""n2d3_core.py -- the backend-free core of the NN2 data v3 generation (spec experiments/S5_3d/spec/NN2_DATA_V3_spec.md).
No jax import: the same functions run on the numpy toy (laptop tests) and on the 3-D cases (n2d3.py on ORCD).

  plan_list       the sampling table: (case, rung N, split, c_start) of every sampled time step (full plan or pilot)
  split_of        the v2.1 trainer's four splits (held-out rungs; last time third)
  Collector       rhem3's pass_hook: the useful passes of ONE sampled step, full attempt first, then fallback pieces,
                  at most BUDGET; raises StopStep (a BaseException: no scheme handler catches it) once the budget is
                  full inside the fallback tree, so the rest of the tree is never run
  psi_continue    a solve's target by continuing ITS map Psi (L at the iterate every pass, tight solves) to 1e-12 / stall
  solve_target    the route per solve: converged / cut -> psi_continue; diverged (or continuation diverged / failed) ->
                  Newton (the caller's newton()); no root -> None (the solve's records are dropped and counted)
  record_arrays   features (ml3d/g7/features.pass_channels, the ONE builder of training and run time), target columns,
                  scalars of one record in the trainer's format n2v2-record-4 (+ v3 provenance fields)
  Writer          atomic compressed npz writes on one background thread; step DONE marker written last
  install_rescue  N2D3_RESCUE (default off): rejected full attempts continued M passes, rescue records
  assemble        the trainer's folder layout (<root>/out/<split>/<case>/N%04d/r_<j>.npz + meta.json) by hard links"""
import hashlib
import json
import math
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import n2d3_names as NM


# ------------------------------------------------------------------------------------------------ job options (11 Nov)
# Combined NN2 diagnostic job, task (b) LOW-q RECORDS (Sanaa 11 Nov): out-of-loop records in the OPEN gate-rate band
# 0.2 < q_Phi < 0.4, made by THIS generator with every other setting unchanged.  Job options, all read from the
# environment; each one UNSET (the production default) leaves the generator exactly as it was (test_n2d3_lowq):
#   N2D3_QBAND='lo,hi'        the useful-pass window becomes the OPEN band lo < q < hi (default: [Q_LO, Q_HI], closed)
#   N2D3_PLAN_PER_CELL=m      the plan keeps at most m steps per (case, rung, split) cell, evenly spread in time; the
#                             queue runs every cell's first pick before any cell's second (coverage first)
#   N2D3_PLAN_ONLY='sid,...'  the plan keeps only these samples (smoke runs)
#   N2D3_DEADLINE_EPOCH=t     no new step / group starts after time.time() > t (unfinished steps stay resumable)
# Out of loop (no net) q_Phi = q_D = q_d = the plain rate |d_k| / |d_(k-1)| (the rate the stop reads); the band is
# evaluated on it, as the production window is.
QBAND_ENV = "N2D3_QBAND"
PLAN_PER_CELL_ENV = "N2D3_PLAN_PER_CELL"
PLAN_ONLY_ENV = "N2D3_PLAN_ONLY"
DEADLINE_ENV = "N2D3_DEADLINE_EPOCH"
SELECT_RATE_OUT = "q (plain rate |d_k| / |d_(k-1)| = q_Phi = q_D with no net)"


def q_band():
    """(lo, hi, open) of the useful-pass window: (Q_LO, Q_HI, False) = the production [0.4, 1] (N2D3_QBAND unset or
    empty); N2D3_QBAND='lo,hi' -> (lo, hi, True) = the open band lo < q < hi.  A malformed band raises ValueError"""
    v = os.environ.get(QBAND_ENV, "").strip()
    if not v:
        return NM.Q_LO, NM.Q_HI, False
    try:
        lo, hi = (float(x) for x in v.split(","))
    except ValueError:
        raise ValueError("%s=%r: expected 'lo,hi'" % (QBAND_ENV, v))
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi):
        raise ValueError("%s=%r: need finite 0 <= lo < hi" % (QBAND_ENV, v))
    return lo, hi, True


def in_band(q, band=None):
    """q inside the useful-pass window: closed [lo, hi] by default, open (lo, hi) when the band is a job option"""
    lo, hi, op = band or q_band()
    return (lo < q < hi) if op else (lo <= q <= hi)


# RESCUE records (11 Nov, default OFF): training records for the FULL attempts g10p rejects at q > 1.  Unset (or '0'):
# the generator is exactly as before (test_n2d3_rescue).  Set:
#   N2D3_RESCUE=1       a full attempt that the stop rule v3 rejects at its first q > 1 (pass k0 >= 2) is NOT stopped
#                       there: it keeps iterating its own map for up to N2D3_RESCUE_M more passes (default 6), then it is
#                       rejected exactly as production rejects it (same _Reject(kind, k0, q0) -> the same fallback; a
#                       floor / theta stop inside the window, a non-finite pass or a solver error also end the window and
#                       restore the production reject).  Every pass k >= 2 of such an attempt that is not already a
#                       production record becomes a RESCUE record (any q, incl. q > 1; the floor drop is not applied),
#                       labelled by the solve's target from solve_target (status 'diverged' -> the exact-J.f Newton root
#                       from newton_start: the last useful iterate, else the predictor -- the production route for
#                       diverging solves, unchanged).  Rescue records are outside the BUDGET (the pieces' records, their
#                       file names and their bytes are unchanged) and are written after every production record.
#   N2D3_RESCUE_M=m     the extra passes after k0 (0 <= m <= 50; 0 = record the rejecting pass only, production untouched)
#   N2D3_RESCUE_DMAX=x  blow-up guard (default 1.0): the window also ends at the first pass with |d_k| / nu > x (that
#                       pass is recorded; 'inf' = off).  A diverging iterate whose correction exceeds the state carries
#                       nothing a pass net can use and costs passes (toy: q ~ 1e28 within 5 passes)
#   N2D3_RESCUE_K1=1    also pass k = 1 of a rescued attempt (needs N2D3_RESCUE=1).  The label is well defined (the same
#                       u*); the input rate q_1 = |d_1| / |d_0| is pre-asymptotic, the scheme never acts on it and the
#                       gate never calls the net there: such records are for analysis, flagged rescue_class 'pass1'.
RESCUE_ENV = "N2D3_RESCUE"
RESCUE_M_ENV = "N2D3_RESCUE_M"
RESCUE_K1_ENV = "N2D3_RESCUE_K1"
RESCUE_DMAX_ENV = "N2D3_RESCUE_DMAX"
RESCUE_DMAX_DEFAULT = 1.0
RESCUE_M_DEFAULT = 6
RESCUE_M_MAX = 50                     # rhem3.PASS_CAP is 60; k0 >= 2
RESCUE_PRE_CAP = 8                    # non-useful passes k >= 2 BEFORE k0 kept per attempt (the latest; memory bound)


def rescue_opts():
    """None (N2D3_RESCUE unset / '0': production) or dict(M, k1, dmax, pre_cap).  Malformed values raise ValueError"""
    v = os.environ.get(RESCUE_ENV, "").strip()
    k1 = os.environ.get(RESCUE_K1_ENV, "").strip()
    if k1 not in ("", "0", "1"):
        raise ValueError("%s=%r: expected 0 or 1" % (RESCUE_K1_ENV, k1))
    if v in ("", "0"):
        if k1 == "1":
            raise ValueError("%s=1 needs %s=1" % (RESCUE_K1_ENV, RESCUE_ENV))
        return None
    if v != "1":
        raise ValueError("%s=%r: expected 0 or 1" % (RESCUE_ENV, v))
    m = os.environ.get(RESCUE_M_ENV, "").strip()
    try:
        M = int(m) if m else RESCUE_M_DEFAULT
    except ValueError:
        raise ValueError("%s=%r: expected an integer" % (RESCUE_M_ENV, m))
    if not 0 <= M <= RESCUE_M_MAX:
        raise ValueError("%s=%d: need 0 <= M <= %d" % (RESCUE_M_ENV, M, RESCUE_M_MAX))
    x = os.environ.get(RESCUE_DMAX_ENV, "").strip()
    try:
        dmax = float(x) if x else RESCUE_DMAX_DEFAULT
    except ValueError:
        raise ValueError("%s=%r: expected a number or inf" % (RESCUE_DMAX_ENV, x))
    if not dmax > 0.0:                                     # nan / <= 0 refused; inf = no guard
        raise ValueError("%s=%r: need > 0" % (RESCUE_DMAX_ENV, x))
    return dict(M=M, k1=(k1 == "1"), dmax=dmax, pre_cap=RESCUE_PRE_CAP)


def install_rescue(sch, M, dmax=float("inf")):
    """wrap the production scheme INSTANCE (no rhem3 edit): _passes_v3 (the full attempt of stop rule v3) and _v3_decide.
    Inside a full attempt, the first 'reject' (q > 1 at k0 >= 2) is turned into 'continue' for up to M passes; any later
    decision (stop, reject at pass k0 + M) becomes the production reject; the attempt then raises _Reject(kind0, k0, q0),
    the exception production raises at k0, so the fallback is entered exactly as in production.  Pieces call _v3_decide
    outside a full attempt: untouched.  dmax: the window ends at the first pass with |d_k| / nu > dmax (also at k0:
    then the attempt is rejected at k0 as production).  Returns rx: {'attempts': [per attempt: k0, q0, kind0, n_extra, end], 'cur'}"""
    if not getattr(sch, "_v3", False):
        raise ValueError("%s=1 needs the stop rule v3 (preset g10p): this scheme has stop_v3 off" % RESCUE_ENV)
    from integrators.scheme.rhem3 import _Reject
    o_dec, o_pas = sch._v3_decide, sch._passes_v3
    rx = dict(on=False, cur=None, attempts=[], M=int(M), dmax=float(dmax))

    def decide(it, nd, nu, q, floor, e_ref=None):
        act, kind = o_dec(it, nd, nu, q, floor, e_ref)
        if not rx["on"]:
            return act, kind
        a = rx["cur"]
        if a["k0"] is None:
            if act != "reject":
                return act, kind
            a.update(k0=int(it), q0=q, kind0=kind)
            if rx["M"] == 0:
                a["end"] = "M = 0: rejected at k0 as production"
                return act, kind
            if not float(nd) / float(nu) <= rx["dmax"]:
                a["end"] = "blow-up guard at k0: |d| / nu %.3g > %g" % (float(nd) / float(nu), rx["dmax"])
                return act, kind
            return None, None
        a["n_extra"] = int(it) - a["k0"]
        if act == "stop":
            a["end"] = "stop (%s) at pass %d inside the window" % (kind, it)
            return "reject", a["kind0"]
        if a["n_extra"] >= rx["M"]:
            a["end"] = "window of %d passes done" % rx["M"]
            return "reject", a["kind0"]
        if not float(nd) / float(nu) <= rx["dmax"]:
            a["end"] = "blow-up guard at pass %d: |d| / nu %.3g > %g" % (it, float(nd) / float(nu), rx["dmax"])
            return "reject", a["kind0"]
        return None, None

    def passes(u0, st, *a, **kw):
        cur = dict(k0=None, q0=None, kind0=None, n_extra=0, end=None)
        rx["cur"] = cur
        rx["attempts"].append(cur)
        rx["on"] = True
        try:
            return o_pas(u0, st, *a, **kw)
        except Exception as ex:                                # noqa: BLE001  (only re-raised)
            if cur["k0"] is None:
                raise                                          # production's own reject (cap, non-finite): unchanged
            if cur["end"] is None:
                cur["end"] = "%s: %s" % (type(ex).__name__, str(ex)[:160])
            att = (st.get("attempts") or [None])[-1]
            if isinstance(att, dict):                          # the logs say what production would have said
                att["reason"] = cur["kind0"]
                att["rescue"] = dict(cur, q0=(None if cur["q0"] is None else float(cur["q0"])))
                pl = att.get("passes") or []
                if len(pl) > cur["k0"]:
                    pl[cur["k0"]]["test"] = pl[cur["k0"]]["reject"] = cur["kind0"]
                    for e_ in pl[cur["k0"] + 1:]:
                        e_["rescue"] = True
            raise _Reject(cur["kind0"], cur["k0"], cur["q0"]) from None
        finally:
            rx["on"] = False
    sch._v3_decide, sch._passes_v3 = decide, passes
    return rx


def max_abs_f(a):
    """max |a| per field (axis 0 = fields), float64 list"""
    a = np.asarray(a, dtype=np.float64)
    ax = tuple(range(1, a.ndim))
    return (np.max(np.abs(a), axis=ax) if ax else np.array([np.max(np.abs(a))])).tolist()


def deadline():
    """N2D3_DEADLINE_EPOCH as a float, or None (unset: no deadline)"""
    v = os.environ.get(DEADLINE_ENV, "").strip()
    return float(v) if v else None


def past_deadline():
    dl = deadline()
    return dl is not None and time.time() > dl


# ------------------------------------------------------------------------------------------------ plan / splits
def M_of(N):
    """dt / h_RK3 of rung N (the window is N full steps): 2000 / N, real (N 65, 33: not an integer)"""
    return NM.WINDOW / float(N)


def window_of(c):
    """the trainer's window of a step starting at c (h_RK3 from the window start): n2v2_data.window_of"""
    n = NM.N_WINDOWS
    return min(n - 1, max(0, int(n * float(c) / float(NM.WINDOW))))


def third_of(c):
    return min(2, int(3 * window_of(c) // NM.N_WINDOWS))


def split_of(case, N, third):
    """n2v2_data.split_of, phase 'out': held-out rungs -> test_rung (thirds 0-1) / test_both (third 2); training rungs ->
    train (thirds 0-1) / select (third 2)"""
    held = int(N) in tuple(int(x) for x in NM.HOLDOUT_RUNGS.get(case, ()))
    late = int(third) == int(NM.VAL_THIRD)
    return ("test_both" if late else "test_rung") if held else ("select" if late else "train")


def c_start_of(N, i):
    """step i of rung N in the old runs starts at c = (3 + i) M (the 3-step start ramp; checked against the map's step
    times: KH N 100 step 0 at t0 + 60 h_RK3, N 20 step 0 at t0 + 300 h_RK3)"""
    return (3 + int(i)) * M_of(N)


def sample_id(case, N, i):
    return "%s__N%03d__s%03d" % (case, int(N), int(i))


RULE_TAG = {"old rule, smooth flux": "old_smooth", "new rule, smooth flux": "new_smooth",
            "old rule, production flux": "old_prod"}
PLAN_COLS = (("case", "N", "step", "t_map", "c_start", "map_full", "map_piece", "map_tot", "map_rules_with_useful",
              "map_first_useful_pass", "map_piece_sizes", "map_piece_depths") +
             tuple("%s_%s" % (t, x) for t in RULE_TAG.values() for x in ("full", "piece", "tot")))


def make_plan(per_step_csv, rows_csv, out_csv, rules=NM.MAP_RULES):
    """freeze the map into the plan file (laptop, no jax): one row per map step of every rung (all 681), with the useful
    passes per rule (full attempt / pieces), the union columns (map_full / map_piece / map_tot = the MAX over the rules;
    map_rules_with_useful), where they came from (piece sizes h / h_RK3 and depths, any rule), the first useful pass"""
    import csv
    per = {}
    with open(per_step_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["rule"] in rules:
                per.setdefault((r["case"], int(r["N"]), int(r["step"])), {})[r["rule"]] = r
    info = {}
    with open(rows_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["rule"] not in rules:
                continue
            key = (r["case"], int(r["N"]), int(r["step"]))
            d = info.setdefault(key, dict(t=None, first=None, sizes=set(), depths=set()))
            if r["rule"] == NM.MAP_RULE_MODEL:            # the smooth-flux step start = the earliest row time (piece rows
                d["t"] = float(r["t"]) if d["t"] is None else min(d["t"], float(r["t"]))   # carry their own start;
#                                                   the production-flux run has another warmed start t0, same c)
            if int(float(r["n_useful"] or 0)) > 0:
                fp = r.get("first_useful_pass")
                if fp not in (None, ""):
                    d["first"] = int(float(fp)) if d["first"] is None else min(d["first"], int(float(fp)))
                if r["kind"] == "piece":
                    d["sizes"].add("%.4g" % float(r["size_h_over_hrk3"]))
                    d["depths"].add(str(int(float(r["depth"]))))
    out = []
    for key in sorted(per, key=lambda k: (k[0], -k[1], k[2])):
        case, N, i = key
        pr = per[key]
        d = info.get(key, dict(t=None, first=None, sizes=set(), depths=set()))
        row = dict(case=case, N=N, step=i, t_map=d["t"], c_start=round(c_start_of(N, i), 6),
                   map_first_useful_pass=d["first"], map_piece_sizes=" ".join(sorted(d["sizes"], key=float)),
                   map_piece_depths=" ".join(sorted(d["depths"])))
        for rule, tag in RULE_TAG.items():
            x = pr.get(rule)
            for col in ("full", "piece", "tot"):
                row["%s_%s" % (tag, col)] = int(x[col]) if x is not None else ""
        for col in ("full", "piece", "tot"):
            vals = [int(pr[r][col]) for r in pr]
            row["map_" + col] = max(vals) if vals else 0
        row["map_rules_with_useful"] = " ".join(RULE_TAG[r] for r in rules if r in pr and int(pr[r]["tot"]) >= 1)
        out.append(row)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PLAN_COLS)
        w.writeheader()
        for r in out:
            w.writerow(r)
    os.replace(out_csv + ".tmp", out_csv)
    return out


def read_plan(path):
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("N", "step", "map_full", "map_piece", "map_tot"):
            r[k] = int(r[k])
        for k in [c for c in r if c.endswith(("_full", "_piece", "_tot")) and not c.startswith("map_")]:
            r[k] = int(r[k]) if r[k] not in ("", None) else None
        r["c_start"] = float(r["c_start"])
    return rows


def _even(items, stride):
    """every stride-th item, evenly over the list (the first kept)"""
    return list(items[::max(1, int(stride))])


def plan_list(which=NM.DEFAULT_WHICH, cases=None, path=None):
    """[dict(case, N, M, step, c_start, c0, third, window, split, sid, priority, map_*)] in lane order.
    which: 'full' = every map step where ANY of the three rules had >= 1 useful pass, every rung (Sanaa 9 Nov); 'reduced' = every rung, all steps
    whose FULL attempt had useful passes (any rule) + every REDUCED_STRIDE-th of the piece-only steps; 'all' = every map step;
    'pilot' = NM.PILOT.  Order per case: rung by rung (finest first: the in-memory reference sweeps one rung at a time),
    inside a rung steps whose full attempt had useful passes in the map first, then the piece-only steps, each in time
    order (the sweep restarts from the stored state when it has to go back)."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plan", NM.PLAN_CSV)
    allr = read_plan(path)
    rows = []
    for case in (cases or NM.CASES):
        for N in NM.RUNGS[case]:
            rr = sorted((r for r in allr if r["case"] == case and r["N"] == N), key=lambda r: r["step"])
            if which == "pilot":
                want = dict(NM.PILOT.get(case, ())).get(N)
                sel = [r for r in rr if want and r["step"] in want]
            elif which == "all":
                sel = rr
            else:
                elig = [r for r in rr if r["map_tot"] >= 1]
                full = [r for r in elig if r["map_full"] >= 1]
                piece = [r for r in elig if r["map_full"] == 0]
                sel = full + (piece if which == "full" else _even(piece, NM.REDUCED_STRIDE))
            sel = sorted(sel, key=lambda r: (0 if r["map_full"] >= 1 else 1, r["step"]))
            for r in sel:
                M = M_of(N)
                c = c_start_of(N, r["step"])
                th = third_of(c)
                rows.append(dict(r, M=M, c_start=c, c0=c - 2.0 * M, third=th, window=window_of(c), split=split_of(case, N, th),
                                 sid=sample_id(case, N, r["step"]), priority=("full" if r["map_full"] >= 1 else "piece")))
    return plan_options(rows)


def plan_options(rows):
    """the job options N2D3_PLAN_PER_CELL / N2D3_PLAN_ONLY (11 Nov) on a plan; both unset -> rows unchanged (same
    objects).  PER_CELL m: per (case, N, split) cell at most m of its steps, evenly spread over the cell's steps in time
    order (pick 'even': first and last kept); each kept row gains cell_rank (0 = the cell's earliest kept step) and
    plan_per_cell; lane order kept.  ONLY: the samples named (comma separated sids), lane order kept"""
    m = os.environ.get(PLAN_PER_CELL_ENV, "").strip()
    only = os.environ.get(PLAN_ONLY_ENV, "").strip()
    if m:
        m = int(m)
        if m < 1:
            raise ValueError("%s=%d: need >= 1" % (PLAN_PER_CELL_ENV, m))
        cells = {}
        for r in rows:
            cells.setdefault((r["case"], int(r["N"]), r["split"]), []).append(r)
        rank = {}
        for rr in cells.values():
            for i, r in enumerate(pick(sorted(rr, key=lambda r: r["step"]), m, "even")):
                rank[r["sid"]] = i
        rows = [dict(r, cell_rank=rank[r["sid"]], plan_per_cell=m) for r in rows if r["sid"] in rank]
    if only:
        want = set(x.strip() for x in only.split(",") if x.strip())
        rows = [r for r in rows if r["sid"] in want]
    return rows


# ------------------------------------------------------------------------------------------------ the collector
class StopStep(BaseException):
    """raised by the Collector inside the fallback tree once the step's budget of useful passes is full.  A BaseException,
    so no handler of the scheme (except Exception / StepFail / _OneStepFail / ValueError) catches it; the step is abandoned
    (the next sampled step starts from its own reference state)"""


def useful(k, q, nd, nu):
    """Sanaa 9 Nov: clean q in [0.4, 1], counted from pass 2; plus the trainer's Picard-floor drop (declared).  The
    window is q_band(): the production [Q_LO, Q_HI] unless the job option N2D3_QBAND sets an open band (11 Nov)"""
    if q is None or int(k) < NM.K_MIN:
        return False
    try:
        q = float(q)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(q) and in_band(q)):
        return False
    return float(nd) / float(nu) > NM.FLOOR_DROP


def pick(items, n, rule=NM.FULL_PICK):
    """n of the items: 'even' = evenly spread over their order (first and last kept), 'first' = the first n"""
    if len(items) <= n:
        return list(items)
    if rule == "first":
        return list(items[:n])
    if n == 1:
        return [items[len(items) // 2]]
    idx = sorted(set(int(round(i * (len(items) - 1) / float(n - 1))) for i in range(n)))
    return [items[i] for i in idx]


class Collector:
    """rhem3.pass_hook of ONE sampled time step.  Events (rhem3 stop_v3): begin / pass / end of the full attempt and of
    every fallback piece.  Per solve: the pass log (scalars, every pass), the useful passes (host copies of u_k, d_k,
    d_(k-1)), recording stopped at the solve's first q > 1 (k >= 2; passes before it are kept).  Priority: the full
    attempt's useful passes first (at most BUDGET of them, FULL_PICK), then the pieces' in tree order until BUDGET;
    then StopStep.  Device arrays are referenced only for the open solve (and its start states), copied to the host
    for kept records and for solves that need a target."""

    def __init__(self, host, budget=NM.BUDGET, rescue=None):
        self.host, self.budget = host, int(budget)
        self.solves, self.cur = [], None
        self.full_done = False           # the full phase is closed (first piece seen) -> budget_left fixed
        self.left = None
        self.stopped = False
        self.n_events = 0
        self.rescue = rescue             # N2D3_RESCUE (11 Nov): dict(M, k1, pre_cap, rx = install_rescue's state); None = off

    # ---- helpers
    def _open(self, ev):
        if self.cur is not None:         # an open solve without an end event (an exception the hook did not see)
            self._close(False, "no end event (aborted)", None)
        s = dict(id=len(self.solves), kind=ev["kind"], attempt=ev.get("attempt"), depth=ev.get("depth"),
                 h=float(ev["h"]), t0=ev.get("t0"), t1=ev.get("t1"), nu=float(ev["nu"]), passes=[], keep=[],
                 useful_seen=0, rec_stopped_at=None, status=None, reason=None, n_cands=0)
        s["_u0"] = ev.get("u0")                       # device refs (dropped at close unless the solve keeps records)
        s["_uP"] = ev.get("uP", ev.get("u0"))
        s["_dprev"], s["_ulast"], s["_uacc"], s["_lastpair"] = None, None, None, None
        s["_uuse"], s["k_last_useful"] = None, None   # ruling 6: u_k of the solve's last useful pass (Newton start)
        if self.rescue is not None and s["kind"] == "full":
            s["rescue"], s["_rpre"], s["_ratt"] = [], [], (self.rescue.get("rx") or {}).get("cur")
        self.solves.append(s)
        self.cur = s

    def _close(self, ok, reason, u):
        s = self.cur
        if s is None:
            return
        s["status"] = "converged" if ok else ("cut" if reason == "cut" else
                                              "capped" if "cap" in str(reason) else "diverged")
        if s.get("_lastpair") is not None:              # the last iterate u_k + d_k, formed once (review 6)
            s["_ulast"] = s["_lastpair"][0] + s["_lastpair"][1]
            s["_lastpair"] = None
        s["reason"] = reason
        if ok:
            s["_uacc"] = u
        if s.get("_rpre") is not None:                  # rescue: an attempt never rejected at q > 1 keeps no rescue rows
            if s.get("rescue_k0") is None:
                s["rescue"] = []
            s["_rpre"] = None
        if s["kind"] == "full" or s["keep"]:
            self._hostify(s)
        self._drop_refs(s)
        self.cur = None

    def _hostify(self, s):
        h = self.host
        for k in ("_u0", "_uP", "_ulast", "_uacc", "_uuse"):
            if s.get(k) is not None and not isinstance(s.get(k), np.ndarray):
                s[k] = h(s[k])

    def _drop_refs(self, s):
        if s["kind"] != "full" and not s["keep"]:
            for k in ("_u0", "_uP", "_ulast", "_uacc", "_uuse"):
                s[k] = None
        s["_dprev"] = None

    def _close_full_phase(self):
        """the first piece begins: the full attempt(s) are over; keep at most BUDGET of their useful passes"""
        if self.full_done:
            return
        self.full_done = True
        full = [s for s in self.solves if s["kind"] == "full"]
        cand = [(s, r) for s in full for r in s["keep"]]
        chosen = pick(cand, self.budget)
        ids = set(id(r) for _s, r in chosen)
        for s in full:
            s["n_cands"] = len(s["keep"])
            if self.rescue is not None and s.get("rescue_k0") is not None:   # rescue: unpicked useful passes
                s["rescue"] = sorted(s["rescue"] + [dict(r, rescue_class="pre_reject_budget_unpicked")
                                                    for r in s["keep"] if id(r) not in ids], key=lambda r: r["k"])
            s["keep"] = [r for r in s["keep"] if id(r) in ids]
        self.left = self.budget - len(chosen)

    # ---- the hook
    def __call__(self, ev):
        self.n_events += 1
        e = ev.get("ev")
        if e == "begin":
            if ev["kind"] == "piece":
                self._close_full_phase()
                if self.left is not None and self.left <= 0:
                    self.stopped = True
                    raise StopStep("budget %d full from the full attempt" % self.budget)
            self._open(ev)
            return
        s = self.cur
        if s is None:
            return
        if e == "pass":
            k, q, nd, nu = int(ev["k"]), ev.get("q"), float(ev["nd"]), float(ev["nu"])
            row = dict(k=k, D_over_nu=nd / nu, q=(None if q is None else float(q)), test=ev.get("test"),
                       act=ev.get("act"))
            if s["rec_stopped_at"] is None and q is not None and k >= NM.K_MIN and float(q) > 1.0:
                s["rec_stopped_at"] = k                # Sanaa: recording within a solve STOPS at its first q > 1
            u_ok = useful(k, q, nd, nu) and s["rec_stopped_at"] is None
            row["useful"] = bool(u_ok)
            s["passes"].append(row)
            take = u_ok
            if u_ok:
                s["useful_seen"] += 1
                s["_uuse"], s["k_last_useful"] = ev["u"], k
                if s["kind"] == "piece":
                    take = self.left is None or self.left > 0
            if take:
                h = self.host
                s["keep"].append(dict(k=k, q=float(q), nd=nd, nu=nu, test=ev.get("test"), u=h(ev["u"]), d=h(ev["d"]),
                                      d_prev=h(s["_dprev"]), solve=s["id"]))
                if s["kind"] == "piece" and self.left is not None:
                    self.left -= 1
            if self.rescue is not None and s["kind"] == "full":
                self._rescue_pass(s, ev, k, q, nd, nu, take)
            s["_dprev"] = ev["d"]
            s["_lastpair"] = (ev["u"], ev["d"])
            if take and s["kind"] == "piece" and self.left is not None and self.left <= 0:
                self.stopped = True
                self._close(False, "cut", None)
                raise StopStep("budget %d full inside piece %d (pass %d)" % (self.budget, s["id"], k))
            return
        if e == "end":
            self._close(bool(ev.get("ok")), str(ev.get("reason")), ev.get("u"))

    def _rescue_pass(self, s, ev, k, q, nd, nu, take):
        """N2D3_RESCUE: the rescue rows of a full attempt.  The pass of k0 (the first q > 1 the production rejects) and
        every pass after it (the rescue window), plus the attempt's earlier non-useful passes k >= 2 (at most pre_cap,
        the latest) and, with k1, pass 1; production records (take) are never duplicated.  Host copies (u_k, d_k,
        d_(k-1)) as the production records."""
        rz = self.rescue
        a = s.get("_ratt") or {}
        k0 = a.get("k0")
        if take or q is None or k < (1 if rz["k1"] else NM.K_MIN):
            return
        h = self.host
        row = dict(k=k, q=float(q), nd=nd, nu=nu, test=ev.get("test"), u=h(ev["u"]), d=h(ev["d"]),
                   d_prev=h(s["_dprev"]), solve=s["id"])
        if k0 is None or k < k0:                       # before the reject: tentative (dropped if never rejected)
            if s.get("_rpre") is None:
                return
            row["rescue_class"] = "pass1" if k == 1 else "pre_reject_not_useful"
            s["_rpre"].append(row)
            pre = [r for r in s["_rpre"] if r["k"] >= NM.K_MIN]
            if len(pre) > rz["pre_cap"]:
                s["_rpre"].remove(pre[0])
            return
        if s.get("rescue_k0") is None:
            s["rescue_k0"] = k0
            s["rescue"].extend(s["_rpre"] or [])
            s["_rpre"] = []
        row["rescue_class"] = "reject_pass" if k == k0 else "past_reject"
        s["rescue"].append(row)

    def rescue_records(self):
        return [r for s in self.solves for r in (s.get("rescue") or [])]

    def finish(self):
        """after the step (returned, StopStep or StepFail): close an open solve; the full phase if no piece began"""
        if self.cur is not None:
            self._close(False, "no end event (step ended)", None)
        self._close_full_phase()
        return self.solves

    def records(self):
        return [r for s in self.solves for r in s["keep"]]

    def summary(self):
        out = []
        for s in self.solves:
            out.append(dict(id=s["id"], kind=s["kind"], depth=s["depth"], h=s["h"], t0=s["t0"], nu=s["nu"],
                            status=s["status"], reason=s["reason"], npass=len(s["passes"]), useful_seen=s["useful_seen"],
                            kept=len(s["keep"]), full_candidates=s.get("n_cands"), rec_stopped_at=s["rec_stopped_at"],
                            k_last_useful=s.get("k_last_useful"),
                            passes=s["passes"]))
            if self.rescue is not None and s["kind"] == "full":      # N2D3_RESCUE only: no key added otherwise
                a = s.get("_ratt") or {}
                out[-1].update(rescue_k0=s.get("rescue_k0"), rescue_rows=len(s.get("rescue") or []),
                               rescue_n_extra=a.get("n_extra"), rescue_end=a.get("end"),
                               rescue_q0=(None if a.get("q0") is None else float(a["q0"])))
        return out


# ------------------------------------------------------------------------------------------------ targets
def psi_continue(step_fn, u, nu, norm, finite=None, tol=NM.PICARD_TOL, cap=NM.PICARD_CAP, keep_best=False):
    """continue the solve's own map: d = step_fn(u) = Psi(u) - u (L re-formed at u, tight solves); u <- u + d until
    |d| / nu <= tol.  Stall: no new minimum (> 0.1 %) in STALL_PASSES passes; cap.  Diverged: |d| / nu above
    DIVERGE_FACTOR x its best at a continuation pass k >= 2 (a smaller q > 1 is the map's noise: the stall rule decides).
    Returns (u* or None, info); a stalled / capped run is accepted when its best |d| / nu <= STALL_ACCEPT.
    keep_best: info['_best_u'] = the best iterate even when not accepted (for the gap diagnostics only, never a label)."""
    series, best, best_u, since, status = [], float("inf"), None, 0, "cap"
    for k in range(int(cap)):
        d = step_fn(u)
        r = float(norm(d)) / float(nu)
        series.append(r)
        if not math.isfinite(r):
            status = "nonfinite"
            break
        un = u + d
        if finite is not None and not finite(un):
            status = "nonfinite"
            break
        if r <= tol:
            best, best_u, status = r, un, "converged"
            break
        if r < best * 0.999:
            best, best_u, since = r, un, 0
        else:
            since += 1
        if k >= 2 and r > NM.DIVERGE_FACTOR * best:
            status = "diverged"
            break
        if since >= NM.STALL_PASSES:
            status = "diverged" if r > 2.0 * best and all(
                series[-j] > series[-j - 1] for j in range(1, NM.STALL_PASSES + 1)) else "stalled"   # growing every pass
            break
        u = un
    ok = status == "converged" or (status in ("stalled", "cap") and best <= NM.STALL_ACCEPT)
    if ok and status != "converged":
        status += "_accepted"
    info = dict(status=status, ok=ok, passes=len(series), best=(best if math.isfinite(best) else None),
                final=(series[-1] if series else None), series=series)
    if keep_best:
        info["_best_u"] = best_u
    return (best_u if ok else None), info


_PRIVATE = ("series", "_best_u")


def solve_target(s, cont, newton, log=None, polish=None, gap=None):
    """the target of one solve (one u* for all its recorded passes).  s: the Collector's solve; cont(s) -> (u, info) =
    psi_continue from u_acc (converged) or from the last iterate (cut); newton(s) -> (u, info) = Newton on u = Psi(u),
    L at u, exact J.f, from the predictor.  Route: converged / cut / capped -> continuation, then Newton if it fails or
    diverges; diverged -> Newton.  polish(u_newton) -> (u, info): the scheme's own map continued from the Newton root;
    when it converges its root is the label (one map, FD J.f, for every label it can); else the exact-J.f root is kept
    and the record says so (info['map']).  Returns (u* or None, info with route, map, both infos, walls).
    Label rule (Sanaa 10 Nov, NEWTON_POLISH_REQUIRED False): a Newton root is used only when Newton CONVERGED (its own
    residual |Phi(u) - u| <= NEWTON_TOL (1 + |u|), info converged True); then the polished root if the polish CONVERGED to
    PICARD_TOL, else the Newton root itself (route '+newton_root'); a stalled / accepted polish iterate is never the
    label.  NEWTON_POLISH_REQUIRED True restores ruling 2 (unpolished -> dropped).  gap(a, b) -> |a - b| / nu: the gap
    of the Newton root to the continuation's best iterate (info cont_gap_over_nu) when both exist."""
    info = dict(solve_status=s["status"], route=None)
    u, cont_best = None, None
    if s["status"] in ("converged", "cut", "capped"):
        t1 = time.perf_counter()
        u, ci = cont(s)
        cont_best = ci.get("_best_u")
        info.update(cont={k: v for k, v in ci.items() if k not in _PRIVATE}, cont_series=ci.get("series"),
                    wall_cont_s=time.perf_counter() - t1)
        if u is not None:
            info["route"] = "picard_psi"
    if u is None:
        t1 = time.perf_counter()
        u, ni = newton(s)
        info.update(newton=ni, wall_newton_s=time.perf_counter() - t1)
        if u is not None and not ni.get("converged"):   # never a non-converged Newton iterate
            u = None
            info["dropped_reason"] = "Newton not converged (res %s)" % ni.get("res")
        if u is not None:
            info["route"] = "newton_exact" if s["status"] == "diverged" else "newton_exact_after_continuation"
            info["map"] = "exact J.f"
            if gap is not None and cont_best is not None:   # Newton root vs the continuation's best (Picard) iterate
                info["cont_gap_over_nu"] = float(gap(u, cont_best))
            up, pi = None, dict(status="no polish")
            if polish is not None:                      # one map for every label where it converges (review, 9 Nov)
                t1 = time.perf_counter()
                up, pi = polish(u)
                info.update(polish={k: v for k, v in pi.items() if k not in _PRIVATE},
                            wall_polish_s=time.perf_counter() - t1)
                if pi.get("gap_over_nu") is not None:
                    info["polish_gap_over_nu"] = float(pi.get("gap_over_nu"))
            if up is not None and pi.get("status") == "converged":
                u, info["route"], info["map"] = up, info["route"] + "+fd_polish", "FD J.f (the scheme's)"
                info["label"] = "polished root (FD map converged to %.0e)" % NM.PICARD_TOL
            elif not NM.NEWTON_POLISH_REQUIRED:         # Sanaa 10 Nov: the Newton ROOT itself, never a polish iterate
                info["route"] += "+newton_root"
                info["label"] = "Newton root (exact J.f, converged to %.0e (1 + |u|))" % NM.NEWTON_TOL
            else:                                       # ruling 2 (9 Nov night): not polished to 1e-12 -> no label
                info["dropped_reason"] = "Newton root not polished to %.0e by the scheme's FD map (polish %s)" % (
                    NM.PICARD_TOL, pi.get("status"))
                info["route"] += "+unpolished_dropped"
                info["map"] = None
                u = None
    elif info["route"] == "picard_psi":
        info["map"] = "FD J.f (the scheme's)"
        info["label"] = "Picard continuation root (%s)" % (info.get("cont") or {}).get("status")
    info["ok"] = u is not None
    if log is not None:
        log("solve %d (%s, %s): target %s" % (s["id"], s["kind"], s["status"],
                                              info["route"] if u is not None else "NONE (dropped: %s)" % info["route"]))
    return u, info


# ------------------------------------------------------------------------------------------------ records
def rescue_scalars(r, s, ti, sc, rz):
    """the extra scalars of a RESCUE record (N2D3_RESCUE): out of loop q_Phi = q_D = q_d = q (no net); the pass index; the
    attempt kind; past / at the production reject; max|d_f| (and of d_(k-1)) per field; the label route / status"""
    a = s.get("_ratt") or {}
    k, k0 = int(r["k"]), s.get("rescue_k0")
    mdp = max_abs_f(r["d_prev"]) if r.get("d_prev") is not None else None
    mdf = max_abs_f(r["d"])
    return dict(rescue=True, rescue_class=r.get("rescue_class"), q_phi=float(r["q"]), q_D=float(r["q"]),
                q_d=float(r["q"]), select_rate=SELECT_RATE_OUT, pass_index=k, attempt_kind=s["kind"],
                attempt=s.get("attempt"), k_reject=k0, q_reject=(None if a.get("q0") is None else float(a["q0"])),
                past_production_reject=bool(k0 is not None and k > k0),
                at_production_reject=bool(k0 is not None and k == k0), rescue_M=int(rz["M"]), rescue_k1=bool(rz["k1"]),
                rescue_dmax=float(rz["dmax"]),
                rescue_n_extra=a.get("n_extra"), rescue_end=a.get("end"),
                q_identity="no net: q_Phi = q_D = q_d = q by construction (one value under three names)",
                label_route=ti.get("route"), label_ok=bool(ti.get("ok", True)), label_status=sc.get("target_status"),
                max_abs_d_f=mdf, max_abs_d_prev_f=mdp, n_fields=len(mdf))


def k_band(k):
    for i, (a, b) in enumerate(NM.K_BANDS):
        if a <= int(k) <= b:
            return i
    return None


def cast32(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)) or (a.size and float(np.abs(a).max()) > float(np.finfo(np.float32).max)):
        return None
    return a.astype(np.float32)


def solve_sha(sid, s):
    return hashlib.sha256(("%s/solve%03d/%s" % (sid, s["id"], s["kind"])).encode()).hexdigest()


def q_in_of(q):
    """rhem3.g7_q_in for a plain pass (no net): the uncapped secant (the cap applies only after a net pass)"""
    from integrators.scheme.rhem3 import g7_q_in
    return float(g7_q_in(1, 1.0, float(q), False))


def record_arrays(r, un, ustar, d_tight, kappa, gamma, h, dx, featurize=None):
    """(arrays dict, extra scalars) of one record, or (None, reason).  featurize(dup, dup_prev, u, un, kappa, gamma, h, dx,
    q) -> (x19, raw4, s, sd, su) (default: the 3-D builder features_3d); y columns in the v2.1 q-free unit / max|d_k|"""
    fz = featurize or features_3d
    q = float(r["q"])
    x19, raw4, s_leg, sd, su = fz(r["d"], r["d_prev"], r["u"], un, kappa, gamma, h, dx, q)
    x32 = cast32(x19)
    if x32 is None:
        return None, "non-finite inputs"
    sb = np.asarray(sd, dtype=np.float64).reshape((-1,) + (1,) * (np.ndim(r["u"]) - 1))
    cols = {}
    for name, d in (("y_fd_tight", d_tight), ("y_fd", r["d"])):
        v = cast32((np.asarray(ustar) - r["u"] - d) / sb)
        if v is None:
            return None, "non-finite target column %s" % name
        cols[name] = v
    arrs = dict(x19=x32, raw4=np.asarray(raw4, dtype=np.float64), raw4_clean=np.asarray(raw4, dtype=np.float64),
                s=np.asarray(s_leg, dtype=np.float64), sd=np.asarray(sd, dtype=np.float64),
                su=np.asarray(su, dtype=np.float64), **cols)
    return arrs, None


def features_3d(dup, dup_prev, u, un, kappa, gamma, h, dx, q):
    """the trainer's builder (n2v2_data.features_of): features.pass_channels (channels 0..18) + raw_consts at q; sd =
    max|d_k| per field (pass_channels' own sd: the v2.1 q-free scale); su = max|u - u_n| (exact recovery of u - u_n)"""
    from ml3d.g7 import features as F
    AX = tuple(range(1, np.ndim(u)))
    ch, s = F.pass_channels(dup, dup_prev, u, un, kappa, float(gamma), float(h), tuple(dx), None, rate=q, xp=np)
    sd = np.maximum(np.max(np.abs(dup), axis=AX), 1e-300)
    su = np.maximum(np.max(np.abs(u - un), axis=AX), 1e-300)
    vel = F.axis_speeds(u, float(gamma), np)
    raw4 = F.raw_consts(float(h), float(np.max(kappa)), vel, tuple(dx), max(float(q), 1e-3), np)
    return np.asarray(ch[:19], dtype=np.float64), np.asarray(raw4, dtype=np.float64), np.asarray(s), sd, su


def record_scalars(plan, s, r, tinfo, extra, sid, j):
    """the trainer's scalars (n2v2-record-4: format, usable, k, k_band, v2kind, split, case, N, third, window, solve_sha,
    q_clean, q_in_clean, q_in, nd, nu, L_index ...) + the v3 provenance"""
    q = float(r["q"])
    qi = q_in_of(q)
    sc = dict(format=NM.FORMAT, format_v3=NM.FORMAT_V3, usable=1, phase=NM.PHASE, case=plan["case"], N=int(plan["N"]),
              split=plan["split"], third=int(plan["third"]), window=int(plan["window"]), k=int(r["k"]),
              k_band=k_band(r["k"]), v2kind=("att" if s["kind"] == "full" else "piece"), kind_v3=s["kind"],
              attempt=s.get("attempt"), depth=(0 if s["kind"] == "full" else s.get("depth")), h=float(s["h"]),
              dt=float(plan["M"]) * float(extra["h_rk3"]), M=float(plan["M"]), c0=float(plan["c0"]),
              c_start=float(plan["c_start"]), step=plan.get("step"), priority=plan.get("priority"),
              map_full=plan.get("map_full"), map_piece=plan.get("map_piece"), t_step=float(extra["t_step"]),
              t_solve0=(float(s["t0"]) if s.get("t0") is not None else float(extra["t_step"])),
              sample=sid, record_index=int(j), solve_id="%s/solve%03d" % (sid, s["id"]), solve_sha=solve_sha(sid, s),
              q_clean=q, q_in_clean=qi, q_in=qi, q_clean_status=NM.Q_STATUS, rate=q, L_index=int(r["k"]),
              L_index_prev=int(r["k"]) - 1, passes_since_refresh=0, nd=float(r["nd"]), nu=float(r["nu"]),
              D_over_nu=float(r["nd"]) / float(r["nu"]), pass_test=r.get("test"), solve_status=s["status"],
              solve_reason=s["reason"], solve_npass=len(s["passes"]), solve_useful=s["useful_seen"],
              solve_rec_stopped_at=s["rec_stopped_at"], target_route=tinfo.get("route"),
              target_status=(tinfo.get("cont") or {}).get("status") if tinfo.get("route") == "picard_psi"
              else (tinfo.get("newton") or {}).get("converged"),
              target_res=((tinfo.get("cont") or {}).get("best") if tinfo.get("route") == "picard_psi"
                          else (tinfo.get("newton") or {}).get("res")),
              preset=NM.PRESET, budget=NM.BUDGET, q_band_useful=list(q_band()[:2]), k_min=NM.K_MIN,
              floor_drop=NM.FLOOR_DROP, target_column=NM.TARGET_COLUMN, cols=["y_fd", "y_fd_tight"], target_map=tinfo.get("map"),
              target_polish_gap_over_nu=tinfo.get("polish_gap_over_nu"), target_label=tinfo.get("label"),
              target_newton_converged=(tinfo.get("newton") or {}).get("converged"),
              target_newton_res=(tinfo.get("newton") or {}).get("res"), target_newton_tol=NM.NEWTON_TOL,
              target_polish_status=(tinfo.get("polish") or {}).get("status"),
              target_polish_best=(tinfo.get("polish") or {}).get("best"),
              target_polish_passes=(tinfo.get("polish") or {}).get("passes"),
              target_cont_status=(tinfo.get("cont") or {}).get("status"),
              target_cont_best=(tinfo.get("cont") or {}).get("best"),
              target_cont_gap_over_nu=tinfo.get("cont_gap_over_nu"),
              target_diag_gap_over_nu=(tinfo.get("diag_newton") or {}).get("gap_over_nu"),
              newton_polish_required=NM.NEWTON_POLISH_REQUIRED,
              target_newton_start=(tinfo.get("newton") or {}).get("start"), split_unit=NM.SPLIT_UNIT)
    band = q_band()
    if band[2]:                       # the band job option (11 Nov) only: no key added to production records
        d = np.asarray(r["d"], dtype=np.float64)
        ax = tuple(range(1, d.ndim))
        mdf = np.max(np.abs(d), axis=ax) if ax else np.array([np.max(np.abs(d))])
        dp = r.get("d_prev")
        mdp = None
        if dp is not None:
            dp = np.asarray(dp, dtype=np.float64)
            mdp = (np.max(np.abs(dp), axis=ax) if ax else np.array([np.max(np.abs(dp))])).tolist()
        sc.update(q_band_open=True, q_band_rule="%g < q_Phi < %g (open), k >= %d, |d_k| / nu > %g" % (
                      band[0], band[1], NM.K_MIN, NM.FLOOR_DROP),
                  q_phi=q, q_D=q, q_d=q, select_rate=SELECT_RATE_OUT, pass_index=int(r["k"]),
                  q_identity="no net: q_Phi = q_D = q_d = q by construction (one value under three names; the "
                             "independent check of q against the stored d_k is the scorer's)",
                  label_route=tinfo.get("route"), label_ok=bool(tinfo.get("ok", True)), label_status=sc["target_status"],
                  max_abs_d_f=mdf.tolist(), max_abs_d_prev_f=mdp, n_fields=int(mdf.size))
    sc.update({k: v for k, v in extra.items() if k not in sc})
    return sc


# ------------------------------------------------------------------------------------------------ writing
def wjson(p, obj):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = "%s.tmp.%d.%d" % (p, os.getpid(), threading.get_ident())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=_jd)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def _jd(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 16 else "array%s" % (x.shape,)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return str(x)


def savez_atomic(path_, **arrs):
    tmp = path_ + ".tmp.%d.npz" % os.getpid()
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path_)
    return os.path.getsize(path_)


class Writer:
    """compressed npz writes on ONE background thread (zlib releases the GIL: the GPU work goes on); wait() re-raises the
    first failure.  Files appear only complete (tmp + os.replace).  N2D3_KILL_AFTER_RECORDS=n (RESTART TEST ONLY): the
    process dies hard (os._exit 137, like a preemption) right after the n-th put of the process, writes in flight."""

    def __init__(self):
        self.ex = ThreadPoolExecutor(max_workers=1)
        self.fut = []

    def put(self, path_, **arrs):
        self.fut.append(self.ex.submit(savez_atomic, path_, **arrs))
        _KILL[0] += 1
        k = os.environ.get("N2D3_KILL_AFTER_RECORDS")
        if k and _KILL[0] >= int(k):
            print("[n2d3] N2D3_KILL_AFTER_RECORDS=%s reached: hard exit 137 (restart test)" % k, flush=True)
            os._exit(137)

    def wait(self):
        n = 0
        for f in self.fut:
            n += int(f.result())
        self.fut = []
        return n

    def close(self):
        self.ex.shutdown(wait=True)


_KILL = [0]


def lane_loop(rows, out, do_step, log=print, min_free_gb=NM.MIN_FREE_GB, err_dir=None):
    """the resumable loop of a lane: a step with DONE.json is skipped; any other step is (re)done from scratch by
    do_step(row) (run_step rebuilds its folder: an interrupted step leaves no trace); a step that raises is recorded
    (<out>/errors/<sid>.error.json) and the lane goes on; free disk under min_free_gb stops the lane (rc 7).
    Returns (worst rc, counts)."""
    import traceback
    os.makedirs(out, exist_ok=True)
    rc, cnt = 0, dict(skipped=0, done=0, failed=0)
    for pr in rows:
        sid = pr["sid"]
        if step_done(out, sid):
            cnt["skipped"] += 1
            log("%s: done (skipped)" % sid)
            continue
        if past_deadline():                        # job option (11 Nov); unset: never
            cnt["deadline"] = cnt.get("deadline", 0) + 1
            log("%s: not started (deadline %s passed; resumable)" % (sid, os.environ.get(DEADLINE_ENV)))
            continue
        free = shutil.disk_usage(out).free / 1e9
        if free < min_free_gb:
            log("STOP: %.1f GB free on %s < %.0f GB" % (free, out, min_free_gb))
            return max(rc, 7), cnt
        try:
            do_step(pr)
            cnt["done"] += 1
        except Exception as ex:                                # noqa: BLE001
            rc = max(rc, 1)
            cnt["failed"] += 1
            wjson(os.path.join(err_dir or os.path.join(out, "errors"), sid + ".error.json"),
                  dict(sample=sid, error="%s: %s" % (type(ex).__name__, ex), tb=traceback.format_exc()))
            log("%s: FAILED %s\n%s" % (sid, ex, traceback.format_exc()))
    return rc, cnt


def est_cost(r):
    """expected seconds of one sample (single worker) for the longest-first order (not a budget)"""
    nw = NM.NEWTON_S.get((r["case"], int(r["N"])), 30.0)
    return 15.0 + nw * (1.0 + (1.0 if int(r.get("map_full") or 0) >= 1 else 0.0)) + 3.0 * min(NM.BUDGET, int(r.get("map_tot") or 0))


def group_rows(rows, chunk=NM.GROUP_CHUNK):
    """the queue's work units: samples grouped by (case, the stored 100 h_RK3 reference mark at or below their history
    start c0), in time order, cut into chunks of <= chunk samples; each unit = ONE in-memory reference sweep"""
    by = {}
    for r in rows:
        by.setdefault((r["case"], int(math.floor(float(r["c0"]) / 100.0 + 1e-9))), []).append(r)
    out = []
    for (case, blk), rr in sorted(by.items()):
        rr = sorted(rr, key=lambda r: (float(r["c0"]), r["sid"]))
        for j in range(0, len(rr), chunk):
            part = rr[j:j + chunk]
            out.append(dict(gid="%s__b%02d__g%02d" % (case, blk, j // chunk), case=case, block=blk,
                            cost=float(sum(est_cost(r) for r in part)), sids=[r["sid"] for r in part], rows=part))
    return out


def queue_dirs(qdir, case=None):
    t = os.path.join(qdir, "todo")
    return (os.path.join(t, case) if case else t), os.path.join(qdir, "claimed"), os.path.join(qdir, "finished")


def queue_build(qdir, rows, out, log=print):
    """(re)build the queue at a job (re)start: every claim of an earlier segment is stale (its worker is gone) and is
    dropped; the todo list = the groups of the samples WITHOUT a DONE.json, longest expected first (rank prefix)"""
    if os.path.isdir(qdir):
        shutil.rmtree(qdir)
    pend = [r for r in rows if not step_done(out, r["sid"])]
    groups = sorted(group_rows(pend), key=lambda g: (min(int(r.get("cell_rank", 0)) for r in g["rows"]), -g["cost"]))
    for case in sorted(set(r["case"] for r in rows)):
        os.makedirs(queue_dirs(qdir, case)[0], exist_ok=True)
    _t, c, f = queue_dirs(qdir)
    os.makedirs(c, exist_ok=True)
    os.makedirs(f, exist_ok=True)
    for rank, g in enumerate(groups):
        wjson(os.path.join(queue_dirs(qdir, g["case"])[0], "%04d__%s.json" % (rank, g["gid"])), g)
    log("queue: %d pending samples of %d in %d groups (%s)" % (len(pend), len(rows), len(groups), {
        c_: sum(1 for g in groups if g["case"] == c_) for c_ in sorted(set(g["case"] for g in groups))}))
    return groups


def queue_claim(qdir, case, wid):
    """claim the first todo group of the case by an atomic rename (exactly one worker wins a file); None when empty"""
    todo, claimed, _f = queue_dirs(qdir, case)
    for name in sorted(os.listdir(todo)) if os.path.isdir(todo) else []:
        if not name.endswith(".json"):
            continue
        dst = os.path.join(claimed, "%s.%s.json" % (name[:-5], wid))
        try:
            os.rename(os.path.join(todo, name), dst)
        except OSError:                                    # another worker took it first
            continue
        with open(dst) as fh:
            return dst, json.load(fh)
    return None, None


def queue_finish(qdir, path):
    os.replace(path, os.path.join(queue_dirs(qdir)[2], os.path.basename(path)))


def worker_loop(qdir, case, wid, run_group, log=print):
    """claim -> run_group(group) -> finished, until the case's todo list is empty; worst rc"""
    rc, n = 0, 0
    while True:
        if past_deadline():                            # job option (11 Nov); unset: never
            log("worker %s: deadline %s passed: no new group claimed" % (wid, os.environ.get(DEADLINE_ENV)))
            break
        path, g = queue_claim(qdir, case, wid)
        if path is None:
            break
        log("worker %s: claimed %s (%d samples, expected %.0f s)" % (wid, g["gid"], len(g["sids"]), g["cost"]))
        rc = max(rc, int(run_group(g) or 0))
        queue_finish(qdir, path)
        n += 1
    log("worker %s: queue empty after %d groups, rc %d" % (wid, n, rc))
    return rc


def todo_cost(qdir, case):
    """(groups, expected seconds) still in the case's todo list"""
    todo = queue_dirs(qdir, case)[0]
    n, c = 0, 0.0
    for name in (sorted(os.listdir(todo)) if os.path.isdir(todo) else []):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(todo, name)) as fh:
                c += float(json.load(fh).get("cost", 0.0))
            n += 1
        except (OSError, ValueError):                   # claimed (renamed away) while we read: not todo any more
            continue
    return n, c


def next_case(qdir, running, cases=NM.CASES):
    """the dynamic re-split (10 Nov): the case a FREE worker slot should start a worker for = among the cases whose
    todo list is not empty, the one with the largest expected todo seconds per worker it would have (running + 1);
    None when no case has todo work (the slot stays empty).  running: {case: workers of that case still alive}"""
    if past_deadline():                                # job option (11 Nov): no new worker after the deadline
        return None
    best, bc = None, -1.0
    for c in cases:
        n, cost = todo_cost(qdir, c)
        if n == 0:
            continue
        v = (cost if cost > 0 else float(n)) / (1.0 + int(running.get(c, 0)))
        if v > bc:
            best, bc = c, v
    return best


def choose_p(peak_bytes=None, limit_bytes=None, total_gb=None):
    """P workers: fill GPU_FILL of the GPU memory with per-worker max(PEAK_MARGIN x the measured peak,
    PER_WORKER_FLOOR_GB) + CONTEXT_GB; (P, per-worker GB, budget GB, reason).  total_gb = the PHYSICAL GPU memory
    (nvidia-smi memory.total, GiB) when known (10 Nov): JAX's bytes_limit is a PER-PROCESS cap (~75 % of the card with
    preallocation off: 33.3 GiB of the L40S's 45.0 GiB), not the memory the P processes share"""
    tot = float(total_gb) if total_gb else ((float(limit_bytes) / 2 ** 30) if limit_bytes else NM.GPU_TOTAL_GB)
    meas = (float(peak_bytes) / 2 ** 30) if peak_bytes else None
    per = max(NM.PER_WORKER_FLOOR_GB, NM.PEAK_MARGIN * meas if meas else 0.0) + NM.CONTEXT_GB
    budget = NM.GPU_FILL * tot
    if meas is not None and meas + NM.CONTEXT_GB > budget:
        return 0, per, budget, "OOM preflight: one sample's peak %.1f GB exceeds the budget %.1f GB" % (meas, budget)
    P = max(1, min(NM.P_MAX, int(budget // per)))
    return P, per, budget, "measured peak %s GB" % ("%.2f" % meas if meas is not None else "n/a (floor)")


def step_dir(out, sid):
    return os.path.join(out, "steps", sid)


def step_done(out, sid):
    return os.path.exists(os.path.join(step_dir(out, sid), "DONE.json"))


def read_scalars(f):
    with np.load(f, allow_pickle=False) as z:
        sc = json.loads(str(z["_scalars"]))
        sc["_arrays"] = [k for k in z.files if k != "_scalars"]
    return sc


# ------------------------------------------------------------------------------------------------ assemble
def assemble(out, root, log=print):
    """the trainer's layout from the finished steps: <root>/out/<split>/<case>/N%04d/r_<j>.npz (hard links, copies where
    links fail) + meta.json (n_records, format, ...), written last per folder.  Rebuilt from scratch every time (the
    step folders are the source of truth); records whose scalars do not name the folder's split are refused."""
    base = os.path.join(root, NM.PHASE)
    if os.path.isdir(base):
        shutil.rmtree(base)
    groups = {}
    sd = os.path.join(out, "steps")
    for sid in sorted(os.listdir(sd)) if os.path.isdir(sd) else []:
        if not step_done(out, sid):
            continue
        with open(os.path.join(sd, sid, "DONE.json")) as fh:
            dn = json.load(fh)
        sp_ = set()
        for rf in dn.get("records", []):
            f = os.path.join(sd, sid, rf)
            sc = read_scalars(f)
            sp_.add(sc["split"])
            if len(sp_) > 1 or (dn.get("plan") or {}).get("split", sc["split"]) != sc["split"]:
                raise RuntimeError("assemble: sample %s has records in two splits %s (ruling 5: a step's records in ONE "
                                   "split)" % (sid, sorted(str(x) for x in sp_ | {(dn.get("plan") or {}).get("split")})))
            groups.setdefault((sc["split"], sc["case"], int(sc["N"])), []).append((f, sc))
    tot = 0
    for (sp, case, N), recs in sorted(groups.items()):
        d = os.path.join(base, sp, case, "N%04d" % N)
        os.makedirs(d)
        st = dict(piece=0, att=0, per_third=[0, 0, 0], routes={})
        for j, (f, sc) in enumerate(recs):
            dst = os.path.join(d, "r_%d.npz" % j)
            try:
                os.link(f, dst)
            except OSError:
                shutil.copyfile(f, dst)
            st[sc["v2kind"]] += 1
            st["per_third"][int(sc["third"])] += 1
            st["routes"][str(sc.get("target_route"))] = st["routes"].get(str(sc.get("target_route")), 0) + 1
        meta = dict(format=NM.FORMAT, format_v3=NM.FORMAT_V3, case=case, N=N, phase=NM.PHASE, split=sp, n_records=len(recs),
                    stats=st, preset=NM.PRESET, holdout=list(NM.HOLDOUT_RUNGS.get(case, ())), budget=NM.BUDGET,
                    useful=_useful_meta(),
                    targets=dict(picard_tol=NM.PICARD_TOL, picard_cap=NM.PICARD_CAP, stall_accept=NM.STALL_ACCEPT,
                                 newton_tol=NM.NEWTON_TOL, newton_jf=NM.NEWTON_JF, newton_start=NM.NEWTON_START,
                                 newton_polish_required=NM.NEWTON_POLISH_REQUIRED), split_unit=NM.SPLIT_UNIT,
                    sources=sorted(set(os.path.basename(os.path.dirname(f)) for f, _ in recs)), finished=True,
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        wjson(os.path.join(d, "meta.json"), meta)
        tot += len(recs)
        log("assemble %s / %s / N%04d: %d records %s" % (sp, case, N, len(recs), st))
    log("assemble: %d records in %d folders under %s" % (tot, len(groups), base))
    return tot, groups


def _useful_meta():
    lo, hi, op = q_band()
    m = dict(q=[lo, hi], k_min=NM.K_MIN, floor_drop=NM.FLOOR_DROP)
    if op:                            # the band job option (11 Nov) only
        m.update(q_open=True, select_rate=SELECT_RATE_OUT)
    return m


def iter_assembled(root, splits):
    """(path, scalars) in the order n2v2_data.iter_records reads them (the compatibility test's reference loop)"""
    for sp in splits:
        b = os.path.join(root, NM.PHASE, sp)
        if not os.path.isdir(b):
            continue
        for case in sorted(os.listdir(b)):
            for lab in sorted(os.listdir(os.path.join(b, case))):
                dd = os.path.join(b, case, lab)
                if not os.path.exists(os.path.join(dd, "meta.json")):
                    continue
                with open(os.path.join(dd, "meta.json")) as fh:
                    n = json.load(fh)["n_records"]
                for j in range(int(n)):
                    f = os.path.join(dd, "r_%d.npz" % j)
                    yield f, read_scalars(f)


# ------------------------------------------------------------------------------------------------ one sampled step
HIST_KEYS = ("u", "um", "uq", "f", "fm", "fq", "Jf", "t")


def newton_exact(tsch, c, key):
    """the v1 target solver (nn2_smoothflux_retrain n2sf_data.target_solve, LOG D7), re-stated here because that branch is
    not merged: ml3d/g7/data.ustar_of on the SAME scheme object with J.f exact and NK tolerance NEWTON_TOL for this solve
    only (rhem3.jvp dispatches on sch._fcache at every call: None = exact); restored afterwards.  Newton on u = Psi(u)
    with L re-formed at u (full Jacobian; pieces by central differences of the one-step equation), from the predictor."""
    from ml3d.g7 import data as D
    keep_tol = D.NK_TOL
    has = hasattr(tsch, "_fcache")
    keep = (tsch._fcache, tsch.o.get("jf")) if has else None
    D.NK_TOL = NM.NEWTON_TOL
    if has:
        tsch._fcache = None
        tsch.o["jf"] = NM.NEWTON_JF
    try:
        u, info = D.ustar_of(tsch, c, {}, key)
        return u, dict(info, jf=NM.NEWTON_JF, tol=NM.NEWTON_TOL, start=c.get("start_name", "predictor"),
                       start_k=c.get("start_k"))
    finally:
        D.NK_TOL = keep_tol
        if has:
            tsch._fcache, tsch.o["jf"] = keep


def _step_fn(tsch, s, S, dev):
    """d = Psi(u) - u of the solve's own map, L re-formed at u, tight solves: full = rhem3.phi_increment (history S, step
    h); piece = rhem3._onestep_ops at (u0, t0, h), setup(u) then -G(u)"""
    if s["kind"] == "full":
        return lambda u: tsch.phi_increment(S, s["h"], u)[0]
    setup, G, _ = tsch._onestep_ops(dev(s["_u0"]), float(s["t0"]), float(s["h"]))

    def fn(u):
        setup(u)
        return -1.0 * G(u)
    return fn


def newton_start(s, rule=None):
    """ruling 6 (Sanaa 9 Nov night): (state, name, k) the Newton target solve starts from: 'last_useful' = u_k of the
    solve's last useful pass (the Collector's _uuse; every solve with records has one); 'predictor' = the predictor /
    the piece's initial iterate (the old ruling c); the predictor also when no useful iterate exists"""
    rule = rule or NM.NEWTON_START
    if rule == "last_useful" and s.get("_uuse") is not None:
        return s["_uuse"], "last useful iterate", s.get("k_last_useful")
    return s["_uP"], "predictor", 0


def _no_start(_s):
    return None, dict(status="no start state", ok=False)


def run_step(plan, out, make_sch, make_tsch, hist, t_q, dt, h_rk3, host, dev, gamma, dx, StepFail, kappa_fn=None,
             cfl_fn=None, featurize=None, newton_fn=None, diag_both=False, prov=None, block=None, log=print, mem_fn=None):
    """ONE sampled time step, independent of every other: the exact history -> the full-dt attempt + the fallback tree
    under the Collector (stopped at BUDGET useful passes) -> one target per solve with records -> d_tight, features,
    records (compressed, atomic) -> DONE.json last.  Returns the DONE summary."""
    newton_fn = newton_fn or newton_exact
    sid = plan["sid"]
    d = step_dir(out, sid)
    if os.path.isdir(d):
        shutil.rmtree(d)                                   # an interrupted earlier attempt of this step only
    os.makedirs(d)
    W = {}
    t1 = time.perf_counter()
    sch = make_sch()
    W["construct_production_s"] = time.perf_counter() - t1
    rz = rescue_opts()                                     # N2D3_RESCUE (11 Nov); None = production
    if rz is None:
        col = Collector(host)
    else:
        rx = install_rescue(sch, rz["M"], rz["dmax"])
        col = Collector(host, rescue=dict(rz, rx=rx))
    t1 = time.perf_counter()
    S, _ = sch.exact_history(dev(hist[0]), dev(hist[1]), dev(hist[2]), float(t_q), float(dt))
    sch.pass_hook = col
    outcome, fail = None, None
    try:
        S2, rec = sch.step(S, dt)
        if block is not None:
            block(S2["u"])
        outcome = "accepted (fallback)" if rec.get("substep_fallback") else "accepted (full dt)"
    except StopStep as ex:
        outcome = "stopped: %s" % ex
    except StepFail as ex:                                 # the halves at depth 4 failed: the records before it are kept
        outcome, fail = "step failed", "%s: %s" % (type(ex).__name__, str(ex)[:300])
    finally:
        sch.pass_hook = None
    W["production_s"] = time.perf_counter() - t1
    solves = col.finish()
    led = getattr(sch, "led", None)
    del sch
    # ---- targets, one per solve with records
    t1 = time.perf_counter()
    tsch = make_tsch()
    W["construct_target_s"] = time.perf_counter() - t1
    p = tsch.p
    norm = p.norm

    def finite(u):
        return bool(p.xp.all(p.xp.isfinite(u)))
    writer = Writer()
    recs, dropped, tinfos, nbytes = [], [], {}, 0
    W["targets_s"], W["records_s"], W["diag_s"] = 0.0, 0.0, 0.0
    j = 0
    tcache = {}

    def target_of(s):
        """(fn, un_feat, ustar or None, target info) of solve s: one target per solve (production route), cached"""
        if s["id"] in tcache:
            return tcache[s["id"]]
        t1 = time.perf_counter()
        fn = _step_fn(tsch, s, S, dev)
        start = s["_uacc"] if s["status"] == "converged" else s["_ulast"]
        u_ns, ns_name, ns_k = newton_start(s)      # ruling 6: the last useful iterate (ustar_of starts from u_pred / uP)
        if s["kind"] == "full":
            ctx = dict({k: S[k] for k in HIST_KEYS}, kind="three", u_pred=dev(u_ns), h=float(s["h"]), u_next=None,
                       start_name=ns_name, start_k=ns_k)
            un_feat = host(S["u"])
        else:
            ctx = dict(kind="one", u0=dev(s["_u0"]), t0=float(s["t0"]), h=float(s["h"]), uP=dev(u_ns),
                       u_acc=(dev(s["_uacc"]) if s["_uacc"] is not None else None), start_name=ns_name, start_k=ns_k)
            un_feat = host(s["_u0"])
        key = "%s/solve%03d" % (sid, s["id"])

        def cont(s_, fn=fn, start=start):
            return psi_continue(fn, dev(start), s_["nu"], norm, finite, keep_best=True)

        def newton(_s, ctx=ctx, key=key, ts=tsch):
            return newton_fn(ts, ctx, key)
        def polish(u_n, fn=fn, nu=s["nu"]):
            up, pi = psi_continue(fn, dev(u_n), nu, norm, finite, keep_best=True)
            ub = pi.pop("_best_u", None)               # the polish's best iterate: the gap only, never the label
            if ub is not None:
                pi["gap_over_nu"] = float(norm(dev(ub) - dev(u_n))) / nu
            return up, pi

        def gap(a, b, nu=s["nu"]):
            return float(norm(dev(a) - dev(b))) / nu
        ustar, ti = solve_target(s, cont if start is not None else _no_start, newton, log=log, polish=polish,
                                 gap=gap)
        W["targets_s"] += time.perf_counter() - t1
        if diag_both and ustar is not None and ti.get("route") == "picard_psi":
            t2 = time.perf_counter()               # pilot only: the other route on the same solve (label consistency)
            un_, ni = newton_fn(tsch, ctx, key + "/diag")
            ti["diag_newton"] = dict(ni, wall_s=time.perf_counter() - t2, gap_over_nu=(
                float(norm(dev(un_) - dev(ustar))) / s["nu"] if un_ is not None else None))
            W["diag_s"] += time.perf_counter() - t2
        tinfos[s["id"]] = ti
        tcache[s["id"]] = (fn, un_feat, ustar, ti)
        return tcache[s["id"]]

    def write_records(s, rows, fn, un_feat, ustar, ti, resc=False):
        """the records of rows (production keep, or rescue rows when resc) of solve s, labelled by its target ustar"""
        nonlocal j
        t1 = time.perf_counter()
        us = np.asarray(host(ustar), dtype=np.float64)
        us_d = dev(us)
        for r in rows:
            uk = dev(r["u"])
            dtg = host(fn(uk))
            kap = host(kappa_fn(tsch, uk)) if kappa_fn is not None else None
            arrs, why = record_arrays(r, un_feat, us, dtg, kap, gamma, s["h"], dx, featurize)
            if arrs is None:
                dropped.append(dict(solve=s["id"], kind=s["kind"], status=s["status"], n=1, reason=why, k=r["k"],
                                    **({"rescue": True} if resc else {})))
                continue
            ek = float(norm(uk - us_d))
            ex = dict(h_rk3=float(h_rk3), t_step=float(t_q) + 2.0 * float(dt),
                      cfl=(float(cfl_fn(uk, s["h"])) if cfl_fn is not None else None),
                      d_tight_vs_rec=float(np.linalg.norm(dtg - r["d"]) / max(np.linalg.norm(r["d"]), 1e-300)),
                      e_k_over_nu=ek / s["nu"], q_exact=float(norm(uk + dev(r["d"]) - us_d)) / max(ek, 1e-300),
                      step_outcome=outcome)
            sc = record_scalars(plan, s, r, ti, ex, sid, j)
            if resc:
                sc.update(rescue_scalars(r, s, ti, sc, rz))
            arrs["_scalars"] = np.array(json.dumps(sc, default=_jd))
            name = "r_%03d.npz" % j
            writer.put(os.path.join(d, name), **arrs)
            recs.append(name)
            if resc:
                rrecs.append(name)
            j += 1
        if NM.SOLVE_FILE and not (resc and s["keep"]):    # one solve file per solve (a rescued solve with production
            writer.put(os.path.join(d, "solve_%03d.npz" % s["id"]), un=np.asarray(un_feat, dtype=np.float64),
                       ustar=us)                           # records has it already)
        W["records_s"] += time.perf_counter() - t1

    rrecs = []
    try:
        for s in solves:
            if not s["keep"]:
                continue
            fn, un_feat, ustar, ti = target_of(s)
            if ustar is None:
                dropped.append(dict(solve=s["id"], kind=s["kind"], status=s["status"], n=len(s["keep"]),
                                    reason=ti.get("dropped_reason") or "no root"))
                continue
            write_records(s, s["keep"], fn, un_feat, ustar, ti)
        if rz is not None:                                 # N2D3_RESCUE: after every production record (names kept)
            for s in solves:
                if not s.get("rescue"):
                    continue
                fn, un_feat, ustar, ti = target_of(s)      # the SAME target (cached when the solve had records)
                if ustar is None:
                    dropped.append(dict(solve=s["id"], kind=s["kind"], status=s["status"], n=len(s["rescue"]),
                                        reason=ti.get("dropped_reason") or "no root", rescue=True))
                    continue
                write_records(s, s["rescue"], fn, un_feat, ustar, ti, resc=True)
        t1 = time.perf_counter()
        nbytes = writer.wait()
        W["write_wait_s"] = time.perf_counter() - t1
    finally:
        writer.close()
    del tsch
    nk = dict(full=sum(1 for s in solves for _r in s["keep"] if s["kind"] == "full"),
              piece=sum(1 for s in solves for _r in s["keep"] if s["kind"] == "piece"))
    resc = {}
    if rz is not None:                                     # N2D3_RESCUE only: no key added otherwise
        nk["rescue"] = sum(len(s.get("rescue") or []) for s in solves)
        rd = [x for x in dropped if x.get("rescue")]
        resc = {"rescue": dict(
            M=rz["M"], k1=rz["k1"], dmax=rz["dmax"], pre_cap=rz["pre_cap"], n_rows=nk["rescue"], n_records=len(rrecs), records=rrecs,
            n_dropped=sum(x["n"] for x in rd), n_rows_past_reject=sum(1 for s in solves for r in (s.get("rescue") or [])
                                                                 if r["rescue_class"] == "past_reject"),
            attempts=[dict(a, q0=(None if a.get("q0") is None else float(a["q0"]))) for a in rx["attempts"]],
            rule="full attempts rejected at q > 1 (k0 >= 2) continue up to M passes (or to |d| / nu > dmax), then the "
                 "production reject; "
                 "every pass k >= %d of such an attempt that is not a production record is a rescue record (any q); "
                 "label = the solve's production target (diverged -> exact-J.f Newton from newton_start)" % (
                     1 if rz["k1"] else NM.K_MIN),
            note="walls / ledger of the production step include the rescue passes (extra full passes + one Newton "
                 "target per rescued solve)")}
    done = dict(sample=sid, plan=plan, outcome=outcome, step_failed=fail, budget=NM.BUDGET, kept=nk,
                n_records=len(recs), records=recs, dropped=dropped, n_dropped=sum(x["n"] for x in dropped),
                solves=col.summary(), targets={str(k): v for k, v in tinfos.items()}, walls=W, bytes=nbytes,
                ledger=({("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): v
                         for k, v in led.totals_by_key().items()} if hasattr(led, "totals_by_key") else None),
                provenance=prov or {},
                names={k: (getattr(NM, k) if not isinstance(getattr(NM, k), dict) else
                           {str(kk): vv for kk, vv in getattr(NM, k).items()}) for k in dir(NM) if k.isupper()},
                peak_memory=(mem_fn() if mem_fn is not None else None),
                **({"q_band": dict(lo=q_band()[0], hi=q_band()[1], open=True, rule=SELECT_RATE_OUT)}
                   if q_band()[2] else {}),
                **resc,
                wall_note="walls are SHARED-GPU walls: %s worker process(es) on one GPU" % os.environ.get("N2D3_P", "1"),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    wjson(os.path.join(d, "DONE.json"), done)
    log("%s: %s; records %d (full %d, piece %d), dropped %d, solves %d, walls %s, %.1f MB%s" % (
        sid, outcome, len(recs), nk["full"], nk["piece"], done["n_dropped"], len(solves),
        dict((k, round(v, 1)) for k, v in W.items()), nbytes / 1e6,
        "" if rz is None else "; rescue records %d (rows past the reject %d)" % (
            len(rrecs), resc["rescue"]["n_rows_past_reject"])))
    return done
