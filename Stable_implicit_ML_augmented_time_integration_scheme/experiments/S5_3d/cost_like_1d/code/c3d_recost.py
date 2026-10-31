"""c3d_recost.py -- the cost of every EXISTING 3-D run split into its isolated parts, from the records (Sanaa, 30 Oct;
REUSE_PLAN.md).  CPU only, no jax, nothing re-run.  Per run, per (case, dt, method):
  n_i   how many times each part appears (the run's own ledger: f, jv, hv, L form, L applications, dL applications,
        real / complex shifted solves (overhead, set-ups, GMRES iterations), net forwards, feature builds, kappa / speed,
        vector operations, admissibility checks)
  p_i   the unit price of each part on the GPU the runs used (an NVIDIA L40S for every S5 / g7port job): the price
        table of the case (prices3d), first this study's job tables (OUT/prices/<campaign>, the existing step_profile
        tables COPIED and completed with the missing keys), then $MAIN/experiments/S5_3d/prices/step_profile_20261022,
        then the nn12_job tables; a family point without its own table takes its family's test-case table (flagged)
  T_all = sum_i n_i p_i over EVERY part (the wall model), compared with the run's RECORDED wall: residual = wall - T_all,
        ratio = T_all / wall
  Cmeas = the 1-D cost convention (integrators/tools/cost3d.cost_fields: feature builds -- feat[...], kappa, speed --
        excluded and shown apart; the g7 nets at the arithmetic price when their MAC spec is known, else timed)
Sources (readers; every record is read, never written):
  cells   S5-style rows (s5_run.cell, s5_run.py:452-515; nnj.py:496-500; cam.py; wle.py; lp.py; c3d_gaps.py): 'ledger' /
          'ledger_by_comp', 'wall_s' (median of the timed repeats), 'compile_s' (cold minus median, apart), 'err_T'
  g7port  ORCD records <root>/<set>/<split>/<point>/<rung>/{meta.json, steps.json.gz} (ml3d/g7/data.py:1269, 1292;
          per-step 'ledger' and 'wall_s' written by rhem3.py:825-826 / 843-844 / 906-907).  The steps' ledgers are summed;
          the start ramp's record has no ledger (its wall is listed apart).  THESE WALLS INCLUDE THE DATA RECORDER (kappa
          per pass row, host copies of the rows): the residual is biased upward, and the recorder's kappa is counted.
Outputs: OUT/md/<campaign>/COST_BREAKDOWN_3D.md (one row per run, per (case, dt, method); nothing pooled) and
OUT/csv/<campaign>/cost_components.csv (one row per run x part: n_i, p_i, n_i p_i, share of T_all).
    python -B c3d_recost.py --out OUT --cells ROOT [ROOT ...] --g7port POOLROOT --price-roots DIR [DIR ...]"""
import argparse
import csv
import glob
import gzip
import json
import math
import os
import re
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
if SI not in sys.path:
    sys.path.insert(0, SI)
from integrators.tools import cost3d as CO  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402

CAMPAIGN = "cost_breakeven_3d_like_1d"
G7SETS = {"n2_v3_3d_base": "plain Picard g7 (Job 1 records)",
          "n2_v3_3d_picard_loop1": "Picard + NN2, pinned Picard net in the loop (Job 2P records)",
          "n2_v3_3d_newton_loop1": "Picard + NN2, pinned Newton net in the loop (Job 2N records)"}
FAMILY_TABLE = {"KH": "KHr_64", "TGV": "TGVL_64", "SLABp": "SLABprm_64", "HOT": "HOT_64"}
FEAT_KEYS = ("kappa", "speed")
G7_SPECS = {"n2_v3_3d_picard": (540, 4), "n2_v3_3d_newton": (540, 4)}     # dil2t sep 23 -> 5: MAC/pt, tanh/pt (manifests)
PARTS = (("f", lambda k: k == "f"), ("jv", lambda k: k == "jv"), ("hv", lambda k: k == "hv"),
         ("L form", lambda k: k.startswith("L_form")), ("L apply", lambda k: k == "L_apply"),
         ("dL apply", lambda k: k == "dL_apply"),
         ("solve real: overhead / set-up / GMRES it", lambda k: k in ("solve_r", "solve_setup_r", "gmres_it_r")),
         ("solve complex: overhead / set-up / GMRES it", lambda k: k in ("solve_c", "solve_setup_c", "gmres_it_c")),
         ("net forward", lambda k: k.startswith("nn[")), ("feature build (+ kappa, speed)",
                                                           lambda k: k.startswith("feat[") or k in FEAT_KEYS),
         ("vector ops", lambda k: k.split("[")[0] in ("axpy", "scale", "norm", "dot", "vop", "caxpy")),
         ("admissible", lambda k: k == "admissible"), ("other", lambda k: True))


def _fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def g(x, n=3):
    return ("%." + str(n) + "g") % x if _fin(x) else "n/a"


def part_of(key):
    return next(name for name, f in PARTS if f(key))


# ------------------------------------------------------------------------------------------------ readers
def _own_table(p, f):
    """the row's own price table (nnj rows record an ORCD path); the same file name beside the row's run folder when
    the recorded path does not exist here (a fetched copy)"""
    if not p:
        return None
    if os.path.isfile(p):
        return p
    fn = f.replace("\\", "/")
    if "/json/" in fn:
        run = fn.split("/json/")[0]
        q = os.path.join(run, "prices", os.path.basename(os.path.dirname(p)), os.path.basename(p))
        if os.path.isfile(q):
            return q
    return None


def read_cells(roots):
    """every S5-style cell row under the roots (files named <case>_M<tag>.json under a cells/ or rk3_family/ folder)"""
    out = []
    for r in roots:
        for f in sorted(glob.glob(os.path.join(r, "**", "*.json"), recursive=True)):
            fn = f.replace("\\", "/")
            if fn.endswith((".error.json", ".skipped.json", "_reference.json")) or not ("/cells/" in fn or "/rk3_family/" in fn):
                continue
            try:
                d = json.load(open(f))
            except ValueError:
                continue
            if not isinstance(d, dict) or not (d.get("ledger") or d.get("ledger_by_comp")) or not d.get("case"):
                continue
            parts = fn.split("/")
            meth = d.get("arm") or d.get("method") or (parts[-2] if parts[-2] != "cells" else parts[-3])
            if meth in (None, "cells"):
                meth = parts[-3]
            rel = os.path.relpath(f, r).replace("\\", "/")
            base = "/".join(os.path.normpath(r).replace(os.sep, "/").split("/")[-2:])   # <campaign>/<run>
            camp = base + ("/" + rel.split("/json/")[0] if "/json/" in rel and rel.split("/json/")[0] else "")  # convention-ok: a path join, not a ratio
            out.append(dict(source="cell", file=f, campaign=camp, case=d["case"], method=str(meth), dt=d.get("dt"), M=d.get("M"),
                            counts=CO.counts_of(d), wall=d.get("wall_s"), compile=d.get("compile_s"),
                            own_price_table=_own_table(d.get("price_table"), f),
                            err_T=d.get("err_T"), status=d.get("status"), recorder=False, nsubfb=d.get("nsubfb")))
    return out


def read_g7port(root):
    """every finished g7port run: its steps' ledgers summed, the walls of those steps, the whole-run wall"""
    out = []
    if not root or not os.path.isdir(root):
        return out
    for s, words in G7SETS.items():
        for mp in sorted(glob.glob(os.path.join(root, s, "*", "*", "r?", "meta.json"))):
            d = os.path.dirname(mp)
            sp = os.path.join(d, "steps.json.gz")
            if not os.path.isfile(sp):
                continue
            m = json.load(open(mp))
            st = json.load(gzip.open(sp))
            led, wsum, wnol, nst = {}, 0.0, 0.0, 0
            for x in st:
                if not isinstance(x, dict):
                    continue
                w = float(x.get("wall_s") or 0.0)
                if x.get("ledger"):
                    for ckey, n in x["ledger"].items():
                        c_, k_ = ckey.split("|", 1)
                        led[(c_, k_)] = led.get((c_, k_), 0) + int(n)
                    wsum += w
                    nst += 1
                else:
                    wnol += w
            parts = d.replace("\\", "/").split("/")
            out.append(dict(source="g7port", file=d, campaign="g7port/%s/%s" % (s, parts[-3]), case=parts[-2],  # convention-ok: string formatting, not a ratio
                            method=s, method_words=words, rung=parts[-1], dt=m.get("dt"), M=None, counts=led,
                            wall=wsum, wall_run=m.get("wall"), wall_no_ledger_steps=wnol, steps_with_ledger=nst,
                            compile=None, err_T=None, status="ok" if m.get("finished") else str(m.get("fail")),
                            recorder=True, nsubfb=(m.get("counters") or {}).get("n_subfb"),
                            loop_net=(m.get("loop_net") or {}).get("weights_sha256")))
    return out


# ------------------------------------------------------------------------------------------------ prices
def grid_n(case):
    """the grid N of a case label (E31 twins '<case>_<N>'); the family points are 64^3 (the g7 port's grid)"""
    m = re.match(r"^.*_(16|32|64|128|256)$", str(case))
    return int(m.group(1)) if m else 64


def _gpu_of(path):
    with open(path, newline="") as fh:
        return {r.get("gpu", "") for r in csv.DictReader(fh)}


def find_price(case, roots, own=None):
    """(prices, [tables used], flag): the case's N<N> tables (no scaling table), MERGED KEY BY KEY in priority order --
    the row's own price_table first (nn12 cells: the copy nnjprices appended its nets to), then each root in order (this
    job's completed copies, step_profile_20261022, nn12_job's tables) -- a key takes the first table that holds it; every
    table must be of the first table's GPU model (else skipped).  A family point without a table of its own takes its
    family's test-case tables (flag 'family fallback')."""
    N = grid_n(case)
    for want, flag in ((case, ""), (FAMILY_TABLE.get(str(case).split("_")[0]), "family fallback (%s table)")):
        if not want:
            continue
        tabs = [own] if (own and want == case and os.path.isfile(own)) else []
        for r in roots:
            pats = [os.path.join(r, want, "N%d" % N, "csv", "prices3d_%s_N%d_*.csv" % (want, N)),
                    os.path.join(r, want, "prices3d_%s_N%d_*.csv" % (want, N))]
            tabs += sorted(p for pat in pats for p in glob.glob(pat) if "_scaling_" not in os.path.basename(p))
        if not tabs:
            continue
        gpu0 = _gpu_of(tabs[0])
        merged, used = {}, []
        for t in tabs:
            if _gpu_of(t) != gpu0:
                continue
            new = {k: v for k, v in LG.load_prices(t).items() if k not in merged}
            if new or not used:
                used.append(t)
            merged.update(new)
        return merged, used, (flag % want if flag else "")
    return None, [], "no price table"


def recost(run, prices):
    """per part n_i, p_i, n_i p_i; T_all (every part, timed prices) vs the wall; Cmeas by the 1-D convention"""
    cnt = {}
    for (c_, k_), n in run["counts"].items():
        if n:
            comp = "feat" if k_ in FEAT_KEYS else ("bk" if str(k_).startswith("norm[") else c_)   # c3d.step_total rule
            cnt[(comp, k_)] = cnt.get((comp, k_), 0) + int(n)
    tot = {}
    for (_c, k_), n in cnt.items():
        tot[k_] = tot.get(k_, 0) + n
    miss = sorted(k for k in tot if k not in LG.INFO_KEYS and k not in prices)
    rows = []
    T_all = 0.0
    for k_, n in sorted(tot.items()):
        if k_ in LG.INFO_KEYS:
            rows.append(dict(key=k_, part="informational, not priced", n=n, p=None, t=0.0))
            continue
        p = prices.get(k_)
        t = n * float(p) if p is not None else float("nan")
        if p is not None:
            T_all += t
        rows.append(dict(key=k_, part=part_of(k_), n=n, p=p, t=t))
    specs = {}
    for k_ in tot:
        nm = k_[3:-1] if k_.startswith("nn[") else None
        if nm in G7_SPECS:
            specs[k_] = dict(macs_per_point=G7_SPECS[nm][0], tanh_per_point=G7_SPECS[nm][1], points=grid_n(run["case"]) ** 3)
    nn_keys = [k_ for k_ in tot if k_.startswith("nn[")]
    try:
        cf = CO.cost_fields(cnt, prices, wall=run.get("wall"),
                            nn_specs=specs if (nn_keys and all(k_ in specs for k_ in nn_keys)) else None)
        cm = dict(Cmeas=cf["Cmeas"], T_kept=cf["T_model"], C_feat_excluded=cf["C_feat_excluded"],
                  nn_price="arithmetic" if cf.get("nn_arith_keys") else ("timed" if nn_keys else "-"))
    except (ValueError, CO.PricingError) as e:
        cm = dict(Cmeas=float("nan"), T_kept=float("nan"), C_feat_excluded=float("nan"), nn_price="-",
                  cost_error=str(e)[:200])
    w = run.get("wall")
    return dict(rows=rows, missing=miss, T_all=(T_all if not miss else float("nan")), T_all_priced_part=T_all,
                residual=(w - T_all) if (_fin(w) and not miss) else float("nan"),
                ratio=(T_all / w) if (_fin(w) and w > 0 and not miss) else float("nan"), **cm)  # convention-ok: guarded, w finite and > 0


# ------------------------------------------------------------------------------------------------ report
def dt_of(r):
    return float(r["dt"]) if _fin(r.get("dt")) else float("nan")


def write(out, runs, price_roots):
    md = os.path.join(out, "md", CAMPAIGN)
    cd = os.path.join(out, "csv", CAMPAIGN)
    os.makedirs(md, exist_ok=True)
    os.makedirs(cd, exist_ok=True)
    L = ["# COST_BREAKDOWN_3D: every existing 3-D run split into its parts, T_all = sum n_i p_i against the recorded wall",
         "", "One row per run, per (case, dt, method); nothing is pooled (rule 18). n_i = the run's own ledger counts; p_i = "
         "the case's price table on the L40S (prices3d: 1 warm call + 3 rounds of 11 synchronised calls; solves fitted "
         "a + b k); T_all = sum over EVERY part at the timed prices (the wall model); residual = recorded wall - T_all, "
         "ratio = T_all / wall. Cmeas = the 1-D convention (feature builds, kappa, speed excluded; g7 nets at the "
         "arithmetic price). **The g7port record walls INCLUDE THE DATA RECORDER** (kappa per pass row, host copies of the "
         "rows) AND THE COMPILATION of the first-used kernels (each record run is ONE cold march: no warm-up, no timed "
         "repeat; 'compile' is n/a for them): their residual is biased upward; their wall is the sum of the steps that "
         "carry a ledger (the start ramp has none and is listed apart). Prices: the case's tables merged key by key (the "
         "row's own table first, then the roots in order), the tables used are in cost_components.csv. S5 / nn12 / cam / gap walls are the median of the timed repeats, compile apart.",
         "", "Price roots, in order: " + "; ".join(price_roots) + ".", "",
         "| case | dt | method | source / campaign | status | f | solves r / c | GMRES its r / c | L apply | jv / hv | net "
         "fwd | feat builds | T_all (s) | recorded wall (s) | residual (s) | T_all / wall | Cmeas (f-eq) | compile (s, apart) | "
         "price table | recorder |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    crow = []
    for r in sorted(runs, key=lambda x: (x["case"], dt_of(x), x["method"], x["campaign"])):
        rc = r["recost"]
        n = {}
        for x in rc["rows"]:
            n[x["key"]] = x["n"]
        nf = sum(v for k, v in n.items() if k.startswith("feat["))
        nn = sum(v for k, v in n.items() if k.startswith("nn["))
        L.append("| %s | %s | %s | %s | %s | %d | %d / %d | %d / %d | %d | %d / %d | %d | %d | %s | %s | %s | %s | %s | %s | "
                 "%s | %s |" % (
                     r["case"], g(dt_of(r), 4), r.get("method_words") or r["method"], r["campaign"], r.get("status"),
                     n.get("f", 0), n.get("solve_r", 0), n.get("solve_c", 0), n.get("gmres_it_r", 0), n.get("gmres_it_c", 0),
                     n.get("L_apply", 0), n.get("jv", 0), n.get("hv", 0), nn, nf,
                     g(rc["T_all"]) if not rc["missing"] else "unpriced: " + ", ".join(rc["missing"]),
                     g(r.get("wall")), g(rc["residual"]), g(rc["ratio"]), g(rc.get("Cmeas")), g(r.get("compile")),
                     (os.path.basename(r.get("price_table") or "") + (" (%s)" % r["price_flag"] if r.get("price_flag") else "")),
                     "yes (recorder + compile in the wall)" if r["recorder"] else "no"))
        for x in rc["rows"]:
            crow.append(dict(case=r["case"], dt=r.get("dt"), method=r["method"], campaign=r["campaign"], file=r["file"],
                             key=x["key"], part=x["part"], n=x["n"], price_s=x["p"], seconds=x["t"],
                             share_of_T_all=(x["t"] / rc["T_all"]) if (_fin(rc["T_all"]) and rc["T_all"] > 0 and _fin(x["t"]))
                             else "", wall_s=r.get("wall"), recorder=int(r["recorder"]),
                             price_tables=";".join(r.get("price_tables") or [])))
    rat = [r["recost"]["ratio"] for r in runs if _fin(r["recost"]["ratio"])]
    L += ["", "Footnote (after the full table, for orientation only): T_all / wall over the %d priced runs: median %s, "
          "range %s to %s; split by source in cost_components.csv." % (
              len(rat), g(sorted(rat)[len(rat) // 2]) if rat else "n/a", g(min(rat)) if rat else "n/a",
              g(max(rat)) if rat else "n/a")]
    with open(os.path.join(md, "COST_BREAKDOWN_3D.md"), "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    cols = ["case", "dt", "method", "campaign", "file", "key", "part", "n", "price_s", "seconds", "share_of_T_all", "wall_s",
            "recorder", "price_tables"]
    with open(os.path.join(cd, "cost_components.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for x in crow:
            w.writerow(x)
    return len(L)


def attach(runs, price_roots):
    """price every run with its case's table (find_price) and attach the recost"""
    cache = {}
    for r in runs:
        own = r.get("own_price_table")
        if (r["case"], own) not in cache:
            cache[(r["case"], own)] = find_price(r["case"], price_roots, own)
        pr, used, flag = cache[(r["case"], own)]
        r["price_table"], r["price_tables"], r["price_flag"] = (used[0] if used else None), used, flag
        r["recost"] = recost(r, pr) if pr else dict(rows=[], missing=["(no price table)"], T_all=float("nan"),
                                                    residual=float("nan"), ratio=float("nan"), Cmeas=float("nan"))
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--g7port", default=None)
    ap.add_argument("--price-roots", nargs="*", default=[])
    a = ap.parse_args(argv)
    runs = attach(read_cells(a.cells) + read_g7port(a.g7port), a.price_roots)
    write(a.out, runs, a.price_roots)
    bad = sum(1 for r in runs if r["recost"]["missing"])
    print("== recost: %d runs (%d cell rows, %d g7port runs), %d with unpriced parts; %s" % (
        len(runs), sum(1 for r in runs if r["source"] == "cell"), sum(1 for r in runs if r["source"] == "g7port"), bad,
        os.path.join(a.out, "md", CAMPAIGN, "COST_BREAKDOWN_3D.md")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
