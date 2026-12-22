"""pp_price.py -- the V2 price (f-equivalents) of the 2-D paper-anchored HERM and ARK runs on the tables of pp_table.py.
No jax.  Used by pp_table.check (in the job, on ORCD's records) and by pp_reprice.py (laptop, fetched json).
Nothing is re-derived; the production pricers, unchanged:
  slab keys  lecoanet_kh2d/lk_chain.slab_price_keys(256): the pricers name the 64^3 state length as constants; the
             256 x 512 x 5 slab's keys axpy[n] / norm[n] (+ the fdnorm alias, norm in BOOKKEEPING) are set in memory,
             exactly as the Lecoanet 2-D HERM pricing did (lk_job / lk_price_rerun)
  HERM       hermlocked/hl_v2price.WPPrice -- wp_report.price_run('hermes'), the KBAR form (mean GMRES count per solve):
             the paa HERM runs record no per-solve counts (no solves_k.csv), so this is pa_price.py's rule; start
             ('start|' keys, first ramp and every resume ramp) and bookkeeping excluded; joint fits at the rung's own N
  ARK        cmp20/cmp20_price.price_new (group cs16) -- wp_report.price_run(scheme, 'warm', N): the joint fit of
             ark3_r / ark4_r at the rung's own N, warm residuals at w, set-ups at the family set-up; kbar (paa ARK
             records keep whole-run GMRES totals only: 'kbar from the ledger', flagged by price_run itself)
HERM ledger at a save time t: the hm_resumes 6810e082 rule (the 22 Dec comparator reports' herm2d.py): a row of segment
i whose step ENDS after segment i+1's restart time is superseded (dropped); resumed segments' start-ramp rows are kept as
run (their keys are 'start|', so excluded from the price and priced apart as start_ramp_f); per-step ledgers =
hl_records/ledger_by_step.json, rows <= t.  ARK ledger = the sum of every seg_*/end.json ledger (whole run, t_end)."""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
for _d in (os.path.join(S5, "hermlocked"), os.path.join(S5, "nn2_inloop1", "wp16"), os.path.join(S5, "lowq_recost", "code"),
           os.path.join(S5, "cmp20"), os.path.join(S5, "lecoanet_kh2d")):
    if _d not in sys.path:
        sys.path.insert(1, _d)
GRID_N = 256
STATE = {"keys": None}
# the HERM runs of each case: (campaign, rung) -- the campaigns the comparator reports read (C1 rungs 1-3 = campaign_2d_2;
# campaign_2d_5's C1 rung0 is its t 4 cut copy)
HERM_RUNS = {"C0": [("campaign_2d_2", r) for r in range(4)],
             "C1": [("campaign_2d_5", 0)] + [("campaign_2d_2", r) for r in (1, 2, 3)],
             "C2": [("campaign_2d_5", r) for r in range(3)], "C3": [("campaign_2d_5", r) for r in range(3)],
             "V1": [("campaign_2d_5", r) for r in range(3)], "C4": [("campaign_2d_6", r) for r in range(3)],
             "C5": [("campaign_2d_6", r) for r in range(3)]}


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def slab_keys():
    """lk_chain.slab_price_keys(256), once per process (returns its record)"""
    if STATE["keys"] is None:
        import lk_chain
        STATE["keys"] = lk_chain.slab_price_keys(GRID_N)
    return STATE["keys"]


def _lines(p):
    out = []
    for ln in open(p):
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def _load(x):
    return json.loads(x) if isinstance(x, str) else (x or {})


def herm_ledger(run_dir, t_cut):
    """(total, start, info): the HERM run's cumulative ledger to t_cut ('component|key' counts) by the hm_resumes rule;
    start = the ramp rows' ledgers (inside total).  Asserts the record shapes the rule relies on."""
    segs = sorted(glob.glob(os.path.join(run_dir, "seg_*")))
    starts = [rjson(os.path.join(s, "start.json"), {}) or {} for s in segs]
    total, start = {}, {}
    info = dict(segments=len(segs), rows=0, superseded=0, ramps=0, full_rows=0, t_last=None)
    for i, s in enumerate(segs):
        tn = float(starts[i + 1]["t0"]) if i + 1 < len(segs) else None
        raw = _lines(os.path.join(s, "steps.jsonl"))
        L = rjson(os.path.join(s, "hl_records", "ledger_by_step.json"))
        steps, sled = L["steps"], _load(L["start"])
        ramp_of = [str(x.get("kind") or "").startswith("start") or x.get("start") is not None for x in raw]
        if sum(1 for r in ramp_of if not r) != len(steps):
            raise ValueError("%s: %d non-ramp rows vs %d step ledgers" % (s, sum(1 for r in ramp_of if not r), len(steps)))
        i_full = 0
        for x, ramp in zip(raw, ramp_of):
            te = float(x["t"]) if x.get("t") is not None else None
            led = sled if ramp else _load(steps[str(i_full)])
            if not ramp:
                i_full += 1
            info["rows"] += 1
            if tn is not None and te is not None and te > tn + 1e-9:
                info["superseded"] += 1
                continue
            if te is None or te > t_cut + 1e-9:
                continue
            info["ramps" if ramp else "full_rows"] += 1
            info["t_last"] = te if info["t_last"] is None else max(info["t_last"], te)
            for k, v in led.items():
                total[k] = total.get(k, 0) + int(v)
                if ramp:
                    start[k] = start.get(k, 0) + int(v)
    return total, start, info


def ark_ledger(task_dir):
    """(ledger, end): the sum of every segment's end.json ledger; the task's end.json (None when unfinished)"""
    tot = {}
    for p in sorted(glob.glob(os.path.join(task_dir, "seg_*", "end.json"))):
        for k, v in ((rjson(p, {}) or {}).get("ledger") or {}).items():
            tot[k] = tot.get(k, 0) + int(v)
    return tot, rjson(os.path.join(task_dir, "end.json"))


def price_herm(tables_out, case, N, total, start):
    """dict(C=priced f (start + bookkeeping excluded), start_f, missing) by hl_v2price.WPPrice (kbar form)"""
    slab_keys()
    import hl_v2price as V
    P = V.WPPrice(tables_out, case=case)
    P.bind(int(N), None)
    tf, sf = V.flat(total), V.flat(start)
    miss = P.missing(tf)
    if miss:
        return dict(C=None, start_f=None, missing=miss)
    return dict(C=P.run_cost(tf, sf), start_f=(P(sf) if sf else 0.0), missing=[])


def price_ark(tables_out, case, scheme, N, ledger):
    """the cmp20_price.price_new cost dict of one ARK run (warm stage solves; no solves_k -> kbar)"""
    slab_keys()
    import cmp20_price as CP
    T = rjson(os.path.join(tables_out, "tables", "%s__main.json" % case), {}) or {}
    TT = dict(main=T, cmp=T)               # cs16 rule: non-solve keys from main, ARK families from the 'cmp' table
    d = os.path.join(tables_out, "no_solves_k")     # absent folder: no N#####_wp.json -> no per-solve record (kbar)
    return CP.price_new(dict(ledger=ledger), scheme, "warm", int(N), d, TT, "cs16")


def missing_report(tables_out, case, pl, src_root, paa_run=None):
    """every HERM run and every finished ARK run of the case priced on its table: the keys / fits without a price"""
    paa_run = paa_run or os.path.join(src_root, "paa_job2_run_3")
    why, rows = [], []
    Ns = {int(r["rung"]): int(r["N"]) for r in pl["rungs"]}
    for camp, r in HERM_RUNS[case]:
        d = os.path.join(src_root, camp, "runs", case, "rung%d" % r)
        if r not in Ns:
            continue
        try:
            tot, st, _i = herm_ledger(d, pl["t_compare"])
            c = price_herm(tables_out, case, Ns[r], tot, st)
        except (OSError, ValueError, KeyError, TypeError) as ex:
            why.append("HERM rung %d: %s: %s" % (r, type(ex).__name__, str(ex)[:200]))
            continue
        if c["missing"] or c["C"] is None:
            why.append("HERM rung %d unpriced: %s" % (r, c["missing"]))
        rows.append(dict(scheme="HERM", rung=r, C=c["C"]))
    for sch in ("ark3", "ark4"):
        for r, N in sorted(Ns.items()):
            led, end = ark_ledger(os.path.join(paa_run, "runs", case, "%s_rung%d" % (sch, r)))
            if not end or end.get("status") != "ok":
                continue
            c = price_ark(tables_out, case, sch, N, led)
            if c.get("missing") or c.get("C_v2_kbar") is None:
                why.append("%s rung %d unpriced: %s" % (sch, r, c.get("missing")))
            rows.append(dict(scheme=sch.upper(), rung=r, C=c.get("C_v2_kbar")))
    return dict(why=why, rows=rows)


def wcsv(p, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
