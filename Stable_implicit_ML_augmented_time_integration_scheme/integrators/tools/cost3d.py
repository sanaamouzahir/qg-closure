"""integrators.tools.cost3d -- the measured cost of a 3-D run (the 3-D analogue of the Cmeas parts of HOI
benchmark/recost_v2_fullT.py / recost_old_bigM.py and of benchmark/ledger.price_run):

    Cmeas = sum_k n_k pi_k / pi_f       n_k = the exact ledger counts of the run (tools/ledger3d.py, per (component, key)),
                                        pi_k = the measured price of key k for (case, N, GPU model) (tools/prices3d.py +
                                        ml3d/nnprice.py), pi_f = the price of one f
    coverage = T_model / wall           T_model = sum_k n_k pi_k (s); wall = the run's measured wall (1 warm-up + median of
                                        3, device-synced); printed beside every Cmeas (expected >= 0.8: the untimed rest is
                                        host-side control flow, Arnoldi bookkeeping, Python)
Price coverage preflight: every counted key must have a price (INFO_KEYS excepted: they are counts inside a priced call);
`missing_prices` lists the holes and `require_coverage` refuses (PriceCoverageError) before any number is formed.
Price tables are per (case, N, GPU model) and a run is priced only with a table of ITS GPU model (find_table checks the
table's gpu column against the run's device kind).  Pure python (csv / json), no jax.
"""
import csv
import glob
import math
import os

from integrators.tools import ledger3d as LG


class PriceCoverageError(ValueError):
    pass


def counts_of(row):
    """the ledger counts of an S5 row as {(component, key): n}: ledger_by_comp when recorded, else the flat ledger (main)"""
    byc = row.get("ledger_by_comp")
    if isinstance(byc, dict) and byc:
        return {(c, k): int(n) for c, d in byc.items() for k, n in d.items()}
    return {(LG.MAIN, k): int(n) for k, n in (row.get("ledger") or {}).items()}


def missing_prices(counts, prices):
    """the counted keys without a price (INFO_KEYS are never priced and never missing)"""
    keys = set(k for (_, k), n in counts.items() if n) if any(isinstance(x, tuple) for x in counts) else \
        set(k for k, n in counts.items() if n)
    return sorted(k for k in keys if k not in LG.INFO_KEYS and k not in prices)


def require_coverage(counts, prices, what=""):
    miss = missing_prices(counts, prices)
    if miss:
        raise PriceCoverageError("no price for counted key(s) %s%s" % (miss, (" (%s)" % what) if what else ""))
    return True


def price(counts, prices, wall=None):
    """Cmeas, T_model, per-component C_<comp>, n_<key>, and coverage = T_model / wall (nan without a wall)"""
    require_coverage(counts, prices)
    out = LG.price_run(counts, prices)
    out["coverage"] = LG.coverage(out["T_model"], wall) if wall is not None else float("nan")
    out["f_count"] = sum(n for (c, k), n in counts.items() if k == "f")
    return out


def iteration_scaled(prices, counts, solve_its):
    """the solve prices rescaled to the run's mean GMRES iterations per solve: pi_solve_k x (its_run_k / its_priced_k),
    k = r | c (its_run from the informational vcycle_<k> / solve_<k> counts; its_priced = the priced solve's own count,
    the price table's solve_its column).  A shifted solve is one MG-GMRES run whose cost is ~ linear in its iterations,
    so the per-solve price of a converged solve at the price state is exact only for runs whose solves take as many
    iterations.  Returns (new prices, {k: ratio})"""
    tot = {}
    for (_, key), n in counts.items():
        tot[key] = tot.get(key, 0) + n
    out, ratio = dict(prices), {}
    for k in ("r", "c"):
        ns, nv, ip = tot.get("solve_" + k, 0), tot.get("vcycle_" + k, 0), solve_its.get("solve_" + k)
        if ns and nv and ip and "solve_" + k in prices:
            ratio[k] = (nv / ns) / float(ip)
            out["solve_" + k] = prices["solve_" + k] * ratio[k]
    return out, ratio


def solve_its_of(path):
    """{solve_r: its, solve_c: its} from a prices3d table (column solve_its)"""
    out = {}
    for r in table_rows(path):
        if r.get("key") in ("solve_r", "solve_c") and r.get("solve_its") not in (None, ""):
            out[r["key"]] = float(r["solve_its"])
    return out


def table_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def find_table(root, case, N, device_kind=None):
    """the price table of (case, N) under root/csv whose gpu column names the run's device kind (exactly one)"""
    pat = os.path.join(root, "csv", "prices3d_%s_N%d_*.csv" % (case, int(N)))
    cands = sorted(glob.glob(pat))
    if device_kind:
        keep = []
        for p in cands:
            rows = table_rows(p)
            gpus = set(r.get("gpu", "") for r in rows)
            if any(device_kind in g for g in gpus):
                keep.append(p)
        cands = keep
    if len(cands) != 1:
        raise FileNotFoundError("price table of %s N=%d on %r: %d candidates under %s" % (case, int(N), device_kind,
                                                                                      len(cands), pat))
    return cands[0]


def load_prices(path):
    """{key: median_s}: the prices3d table plus any nnprice rows appended to it (same key / median_s columns)"""
    return LG.load_prices(path)


def grid_of(case):
    """N from the case label (trailing digits: TGVL_64 -> 64, TGV16 -> 16)"""
    tail = ""
    for ch in reversed(str(case)):
        if ch.isdigit():
            tail = ch + tail
        elif tail:
            break
    if not tail:
        raise ValueError("no grid size in case label %r" % case)
    return int(tail)


def cost_row(row, prices, solve_its=None):
    """the cost columns of one S5 row (Cmeas, T_model, coverage against the row's median wall, per component).  With
    solve_its (the price table's iterations of its priced solves): Cmeas uses iteration-scaled solve prices, and the
    plain per-solve figures are kept as Cmeas_per_solve / coverage_per_solve."""
    counts = counts_of(row)
    plain = price(counts, prices, wall=row.get("wall_s"))
    if not solve_its:
        return plain
    pr2, ratio = iteration_scaled(prices, counts, solve_its)
    out = price(counts, pr2, wall=row.get("wall_s"))
    out["Cmeas_per_solve"], out["coverage_per_solve"] = plain["Cmeas"], plain["coverage"]
    out["solve_iteration_ratio"] = ratio
    return out


def fmt(x, f="%.3g"):
    try:
        return f % x if x is not None and not (isinstance(x, float) and math.isnan(x)) else "-"
    except TypeError:
        return str(x)
