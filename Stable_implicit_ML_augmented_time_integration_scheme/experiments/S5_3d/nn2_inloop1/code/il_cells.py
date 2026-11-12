"""il_cells.py -- in-loop round 1, spec sections 6 and 8d: the per-cell share table before training.  Writes the table
and ends (nothing is trained or rebalanced here; the s8d trigger is a FLAG in the table / summary only.  Sanaa 12 Nov:
the job continues with the default rule, no stop).

Cell (spec s6) = flow x member x size x pass x third of the window:
  flow    the record's case (KHr_64, TGVL_64, ...)
  member  'full step' (v2kind 'att') | 'piece' (v2kind 'piece')
  size    'dt', 'dt/2', 'dt/4', 'dt/8' (any 'dt/2^j' is labelled, never dropped) = dt / h of the solve, from the record's
          scalars h and dt (NOT 'depth': an out-of-loop piece of depth 0 has h = dt/2); a ratio that is not a power of two
          is refused
  pass    '2', '3', '>=4' from the record's pass index k; k < 2 is labelled '<2' (kept and shown, never dropped)
  third   the record's 'third' scalar (0, 1, 2 = first / middle / last third of the run window)
A record that carries its own cell labels (scalar 'cell', a dict with these five keys) must agree with the labels
derived here: a disagreement is refused (two definitions of one cell never coexist silently).

Per cell:
  records                  usable records: --population trainer (default) = n2v2_train.usable_reason on the trained
                           column; --population il_train = H1's round-1 trainer (il_train.eligible / loopified), the
                           population stage 4 trains on (stage3.sh uses this)
  share_zero_loss          the cell's share of the total ZERO-CORRECTION loss E over the usable records:
                           loss_i = weight_of(sc_i) x |e_i|_S^2 / |d_k,i|_S^2  (n2v2_train: weight_of = min(1, max(q_phi,
                           1e-2)), the solver measure |.|_S from n2v2_train.loss_weights_of with sigma = 1, i.e. the
                           trainer's per-record loss E with c = 0; the trainer's 1/mean(w) normalisation cancels in a share)
                           e = the trained column x max|d_k|_f (default y_fd_tight: u* - u_k - d_tight, u* = exact root)
  share_zero_loss_unweighted   the same without weight_of (record only)
  median_leftover_over_update  median over the cell of |e|_S / |d_k|_S
  median_q_phi             median of n2v2_data.q_select (q_gate = q_phi on in-loop records, q_clean out of loop)
  dropped_exact_root       records dropped because their exact-root solve failed (from the generator's drop log), per cell
  excluded_by_trainer      records present on disk but outside the trainer's population (reason counts), per cell
  nets                     net weights sha (first 8) : count -- records from different generating nets merge by design
  rebalance_trigger        s8d: share_zero_loss > 0.5 (one cell above half of the total)

Footnote rows (spec rule: an aggregate only after the full table): totals per flow.

  python il_cells.py --out DIR [--stage-in <run>/stage2] [--done <run>/stage3/DONE.json]
                     [--root R --splits train_loop select_loop ...] [--dirs D ...] [--drops F ...] [--column y_fd_tight]
Stage interface (lead, 12 Nov): --stage-in DIR waits for DIR/DONE.json, then reads every record npz under DIR and the
exact-root drop log DIR/drops.jsonl (one JSON object per dropped record, the record scalars + reason; REQUIRED: no
silent drops); --done FILE is written LAST (the summary + the table paths).
Solver weights: the loss-E pins (N2V2_SOLVER_WEIGHTS, N2V2_SOLVER_WEIGHTS_SHA256), read by n2v2_train.solver_weights."""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "nn2_retrain_v2", "code"), os.path.join(S5, "nn2_data_v3", "code"),
           os.path.join(S5, "nn2_lock2", "code")):
    if _d not in sys.path:
        sys.path.insert(0 if _d == SI else 1, _d)
import n2v2_train as TR  # noqa: E402
import n2v2_data as V  # noqa: E402

PASS_LABELS = ("<2", "2", "3", ">=4")
MEMBERS = {"att": "full step", "piece": "piece"}
TRIGGER = 0.5                      # s8d: one cell above half of the total zero-correction loss
CELL_KEYS = ("flow", "member", "size", "pass", "third")


# ------------------------------------------------------------------------------------------------ cell labels
def size_label(h, dt):
    """'dt' | 'dt/2^j' from dt / h; refused unless dt / h is a power of two to 1e-9"""
    r = float(dt) / float(h)
    j = int(round(math.log2(r)))
    if j < 0 or abs(r - 2.0 ** j) > 1e-9 * r:
        raise ValueError("size_label: dt / h = %r is not a power of two >= 1" % r)
    return "dt" if j == 0 else "dt/%d" % (2 ** j)


def pass_label(k):
    k = int(k)
    return "<2" if k < 2 else ("2" if k == 2 else ("3" if k == 3 else ">=4"))


def member_of(sc):
    v = sc.get("v2kind")
    if v not in MEMBERS:
        raise ValueError("member_of: v2kind %r (want one of %s)" % (v, sorted(MEMBERS)))
    return MEMBERS[v]


def cell_of(sc):
    """(flow, member, size, pass, third) of one record's scalars (or of a drop-log entry with the same scalars)"""
    third = int(sc["third"])
    if third not in (0, 1, 2):
        raise ValueError("cell_of: third %r" % sc.get("third"))
    c = (str(sc["case"]), member_of(sc), size_label(sc["h"], sc["dt"]), pass_label(sc["k"]), third)
    own = sc.get("cell")
    if isinstance(own, dict):
        o = tuple(own.get(k) for k in CELL_KEYS)
        o = o[:4] + (int(o[4]) if o[4] is not None else None,)
        if o != c:
            raise ValueError("cell_of: the record's own cell labels %s != derived %s (%s)" % (o, c, sc.get("solve_id")))
    return c


def cell_sort_key(c):
    flow, member, size, ps, third = c
    j = 0 if size == "dt" else int(size.split("/")[1])
    return (flow, 0 if member == "full step" else 1, j, PASS_LABELS.index(ps), third)


# ------------------------------------------------------------------------------------------------ the solver measure
def zero_loss(z, sc, w_case, column):
    """(|e|_S^2 / |d_k|_S^2, weight_of) of one record: e = column x max|d_k|_f.  The measure is n2v2_train.loss_weights_of
    with sigma = 1 (kappa_f = 5N (w_f sd_f)^2 / |d_k|_S^2; (1/5N) sum_f kappa_f sum_cells y_f^2 = |e|_S^2 / |d_k|_S^2)"""
    y = np.asarray(z[column], dtype=np.float64)
    kap, _ndx, _r = TR.loss_weights_of(sc, z["x19"], z["sd"], w_case, np.ones(5))
    ncell = int(np.prod(y.shape[1:]))
    zl = float(np.sum(kap * np.sum(y.reshape(5, -1) ** 2, axis=1)) / (5.0 * ncell))
    return zl, TR.weight_of(sc)


# ------------------------------------------------------------------------------------------------ inputs
def iter_dirs(dirs):
    """(path, scalars) of every record npz (a file holding '_scalars') under the folders, sorted"""
    for d in dirs:
        for r, _ds, fs in sorted(os.walk(d)):
            for f in sorted(fs):
                if f.endswith(".npz"):
                    p = os.path.join(r, f)
                    with np.load(p, allow_pickle=False) as z:
                        if "_scalars" not in z.files:
                            continue
                    yield p, V.read_scalars(p)


def read_drops(paths):
    """drop-log entries (exact-root failures): each file a JSON list of dicts, a dict with key 'drops' (a list), or
    JSONL; every entry carries the record scalars cell_of reads"""
    out = []
    for p in paths or ():
        with open(p) as fh:
            txt = fh.read()
        try:
            j = json.loads(txt)
            if isinstance(j, dict):                 # {'drops': [...]}, or a one-line JSONL file (one entry)
                out.extend(j["drops"] if "drops" in j else [j])
            else:
                out.extend(j)
        except ValueError:
            out.extend(json.loads(x) for x in txt.splitlines() if x.strip())
    return out


# ------------------------------------------------------------------------------------------------ the table
POPULATIONS = ("trainer", "il_train")


def population(name="trainer"):
    """(usable(sc, column) -> (ok, why), view(sc) -> the scalars the loss reads) of a record population:
    'trainer'  n2v2_train.usable_reason (the v2.1 trainer's population), scalars as stored;
    'il_train' H1's round-1 trainer (il_train.eligible with IL_OOL_FILTER, default 'round1', as stage 4; il_train.loopified scalars):
               the population stage 4 actually trains on"""
    if name == "trainer":
        return TR.usable_reason, (lambda sc: sc)
    if name == "il_train":
        import il_train as IT
        oolf = os.environ.get("IL_OOL_FILTER") or "round1"                 # = stage4.sh default (H1, Sanaa item 3)
        return (lambda sc, col: IT.eligible(sc, col, oolf)), IT.loopified
    raise ValueError("population %r: one of %s" % (name, POPULATIONS))


def cell_table(recs, w_of_case, column=TR.NM.TARGET_COLUMN, drops=(), pop="trainer"):
    """recs [(path, scalars)], w_of_case {case: (5,) solver weights}, drops [entry], pop a population name.  Returns
    (rows, foot, summary)."""
    usable, view = population(pop)
    cells = {}

    def cell(c):
        return cells.setdefault(c, dict(n=0, loss=0.0, loss_u=0.0, ratio=[], q=[], drop=0, excl={}, nets={}))
    for f, sc in recs:
        c = cell_of(sc)
        ok, why = usable(sc, column)
        sc = view(sc)
        if not ok:
            cell(c)["excl"][why] = cell(c)["excl"].get(why, 0) + 1
            continue
        with np.load(f, allow_pickle=False) as z:
            zl, wq = zero_loss(z, sc, w_of_case[sc["case"]], column)
        g = cell(c)
        g["n"] += 1
        g["loss"] += wq * zl
        g["loss_u"] += zl
        g["ratio"].append(math.sqrt(zl))
        g["q"].append(float(V.q_select(sc)))
        sha = str(sc.get("net_weights_sha256") or "none")[:8]
        g["nets"][sha] = g["nets"].get(sha, 0) + 1
    for e in drops:
        cell(cell_of(e))["drop"] += 1
    tot = sum(g["loss"] for g in cells.values())
    tot_u = sum(g["loss_u"] for g in cells.values())
    rows = []
    for c in sorted(cells, key=cell_sort_key):
        g = cells[c]
        sh = g["loss"] / tot if tot > 0 else float("nan")
        rows.append(dict(zip(CELL_KEYS, c), records=g["n"], share_zero_loss=sh,
                         share_zero_loss_unweighted=(g["loss_u"] / tot_u if tot_u > 0 else float("nan")),
                         median_leftover_over_update=(float(np.median(g["ratio"])) if g["ratio"] else float("nan")),
                         median_q_phi=(float(np.median(g["q"])) if g["q"] else float("nan")),
                         dropped_exact_root=g["drop"], excluded_by_trainer=sum(g["excl"].values()),
                         excluded_reasons=";".join("%s:%d" % kv for kv in sorted(g["excl"].items())),
                         nets=";".join("%s:%d" % kv for kv in sorted(g["nets"].items())),
                         rebalance_trigger=int(sh > TRIGGER)))
    foot = []
    for fl in sorted({r["flow"] for r in rows}):
        rr = [r for r in rows if r["flow"] == fl]
        foot.append(dict(flow=fl, records=sum(r["records"] for r in rr),
                         share_zero_loss=sum(r["share_zero_loss"] for r in rr if r["records"]),
                         dropped_exact_root=sum(r["dropped_exact_root"] for r in rr),
                         excluded_by_trainer=sum(r["excluded_by_trainer"] for r in rr)))
    flagged = [r for r in rows if r["rebalance_trigger"]]
    summary = dict(column=column, population=pop, records=sum(r["records"] for r in rows), cells=len(rows),
                   cells_with_records=sum(1 for r in rows if r["records"]),
                   share_sum=sum(r["share_zero_loss"] for r in rows if r["records"]),
                   dropped_exact_root=sum(r["dropped_exact_root"] for r in rows),
                   excluded_by_trainer=sum(r["excluded_by_trainer"] for r in rows),
                   rebalance_trigger_fired=bool(flagged), trigger=TRIGGER,
                   flagged_cells=[{k: r[k] for k in CELL_KEYS + ("share_zero_loss",)} for r in flagged])
    return rows, foot, summary


def write_table(out, rows, foot, summary):
    os.makedirs(out, exist_ok=True)
    for name, rr in (("il_cells_table.csv", rows), ("il_cells_footnote_per_flow.csv", foot)):
        with open(os.path.join(out, name), "w", newline="") as fh:
            if rr:
                w = csv.DictWriter(fh, fieldnames=list(rr[0].keys()))
                w.writeheader()
                w.writerows(rr)
    with open(os.path.join(out, "il_cells_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)


def wait_for(path, hours=48.0, every=30.0, log=print):
    """block until <path> exists (a stage's DONE.json); SystemExit after <hours>"""
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > hours * 3600.0:
            raise SystemExit("il: %s did not appear within %g h" % (path, hours))
        log("[il] waiting for %s" % path)
        time.sleep(every)
    return path


def write_done(path, obj):
    """the stage's DONE.json, written atomically and last"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(obj, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), fh, indent=1)
    os.replace(tmp, path)


def stage_inputs(stage_in, hours=48.0):
    """(record dirs, drop logs) of a finished stage folder (waits for its DONE.json; the drop log is required)"""
    wait_for(os.path.join(stage_in, "DONE.json"), hours)
    dl = os.path.join(stage_in, "drops.jsonl")
    if not os.path.exists(dl):
        raise SystemExit("il_cells: REFUSED: %s missing (exact-root drops must be counted, never silent)" % dl)
    rd = os.path.join(stage_in, "records")
    return [rd if os.path.isdir(rd) else stage_in], [dl]


def run(recs, w_of_case, out, column=TR.NM.TARGET_COLUMN, drops=(), done=None, extra=None, pop="trainer"):
    """the table from records + weights: written to <out>, then <done> last.  Returns the summary."""
    rows, foot, summary = cell_table(recs, w_of_case, column, drops, pop)
    summary.update(extra or {})
    write_table(out, rows, foot, summary)
    if done:
        write_done(done, dict(summary, out=os.path.abspath(out), stage="il_cells (spec s6 / s8d): table written, STOP"))
    return rows, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage-in")
    ap.add_argument("--done")
    ap.add_argument("--wait-hours", type=float, default=48.0)
    ap.add_argument("--root")
    ap.add_argument("--splits", nargs="*", default=())
    ap.add_argument("--dirs", nargs="*", default=())
    ap.add_argument("--drops", nargs="*", default=())
    ap.add_argument("--column", default=TR.NM.TARGET_COLUMN)
    ap.add_argument("--population", default="trainer", choices=POPULATIONS)
    a = ap.parse_args(argv)
    dirs, dls = list(a.dirs), list(a.drops)
    if a.stage_in:
        d_, l_ = stage_inputs(a.stage_in, a.wait_hours)
        dirs += d_
        dls += l_
    recs = list(V.iter_records(a.root, a.splits)) if a.root else []
    recs += list(iter_dirs(dirs))
    if not recs:
        raise SystemExit("il_cells: no records")
    W = TR.solver_weights()
    rows, summary = run(recs, W["w"], a.out, a.column, read_drops(dls), a.done,
                        dict(solver_weights_sha256_all=W["sha256_all"]), a.population)
    for r in rows:
        print("%-8s %-9s %-5s %-3s %d  n %5d  share %.4f  med |e|/|d| %.4g  med q_phi %.3f  dropped %d%s" % (
            r["flow"], r["member"], r["size"], r["pass"], r["third"], r["records"], r["share_zero_loss"],
            r["median_leftover_over_update"], r["median_q_phi"], r["dropped_exact_root"],
            "  <== ABOVE HALF (s8d)" if r["rebalance_trigger"] else ""))
    print("[il_cells] %d records, %d cells, share sum %.12f, trigger fired: %s. Table written to %s (nothing "
          "rebalanced here; Sanaa 12 Nov: the job continues with the default rule)." % (summary["records"], summary["cells"], summary["share_sum"],
                               summary["rebalance_trigger_fired"], a.out), flush=True)
    return summary


if __name__ == "__main__":
    main()
