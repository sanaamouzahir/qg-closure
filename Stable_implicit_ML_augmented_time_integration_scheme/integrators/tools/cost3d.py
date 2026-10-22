"""integrators.tools.cost3d -- the measured cost of a 3-D run (the 3-D analogue of the Cmeas parts of HOI
benchmark/recost_v2_fullT.py / recost_old_bigM.py and of benchmark/ledger.price_run):

    Cmeas = sum_k n_k pi_k / pi_f       n_k = the exact ledger counts of the run (tools/ledger3d.py, per (component, key)),
                                        pi_k = the measured price of key k for (case, N, GPU model) (tools/prices3d.py +
                                        ml3d/nnprice.py), pi_f = the price of one f
    coverage = T_model / wall           T_model = sum_k n_k pi_k (s); wall = the run's measured wall (1 warm-up + median of
                                        3, device-synced); printed beside every Cmeas, NEVER used as the cost (the cost is
                                        counts x prices measured component by component: independent of node load)
The shifted solves are priced per GMRES iteration (key gmres_it_<r|c>, the run's measured count), plus a per-solve
overhead (solve_<r|c>) and the set-up of each new shift (solve_setup_<r|c>): no iteration rescaling.
Price coverage preflight: every counted key must have a price (INFO_KEYS excepted: the V-cycle counts, equal to the priced GMRES iterations);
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
    out["f_start"] = sum(n for (c, k), n in counts.items() if k == "f" and c == "start")   # the start apart (1-D
    out.setdefault("T_start", 0.0)                                                         # cost_start); Cmeas and
    out.setdefault("C_start", 0.0)                                                         # T_model include it
    # Sanaa 22 Oct (the 1-D main_plots_v3_adjusted.py rule): C_adj = Cmeas - C_start - C_refresh, T_adj likewise.
    # C_refresh = the sticky ledger component 'refresh' (the redundant work of the main steps' slow-pass L refreshes,
    # three-step scheme under the 1-D rules); a scheme without a start ramp / refreshes (RK3, ARK3) has C_adj = Cmeas
    out.setdefault("T_refresh", 0.0)
    out.setdefault("C_refresh", 0.0)
    out["C_adj"] = out["Cmeas"] - out["C_start"] - out["C_refresh"]
    out["T_adj"] = out["T_model"] - out["T_start"] - out["T_refresh"]
    out["f_refresh"] = sum(n for (c, k), n in counts.items() if k == "f" and c == "refresh")
    return out


def table_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def find_table(root, case, N, device_kind=None):
    """the price table of (case, N) under root/<case>/N<N>/csv (root = prices/<campaign>) whose gpu column names the
    run's device kind (exactly one)"""
    pat = os.path.join(root, str(case), "N%d" % int(N), "csv", "prices3d_%s_N%d_*.csv" % (case, int(N)))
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


def cost_row(row, prices):
    """the cost columns of one S5 row: Cmeas = sum_k n_k pi_k / pi_f, T_model = sum_k n_k pi_k (seconds), per-component
    C_<comp>, f count, coverage = T_model / the row's median wall.  The shifted solves enter as their counted GMRES
    iterations x the per-iteration price + one per-solve overhead per solve + their set-ups (no rescaling of any kind)."""
    return price(counts_of(row), prices, wall=row.get("wall_s"))


def fmt(x, f="%.3g"):
    try:
        return f % x if x is not None and not (isinstance(x, float) and math.isnan(x)) else "-"
    except TypeError:
        return str(x)
