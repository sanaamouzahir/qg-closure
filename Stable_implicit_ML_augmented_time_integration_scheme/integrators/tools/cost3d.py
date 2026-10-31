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


# ==================================================================================================================
# THE 1-D COST CONVENTION, for the 3-D lane (spec experiments/S5_3d/spec/COST_3D_like_1D_spec.md v1, 30 Oct 2026).
# Copied, never re-derived (L004 / L009 / L011), from the 1-D package HighOrderIntegration_18oct_v2/HighOrderIntegration:
#   COST_CONVENTION                      benchmark/group.py:104      'nofeat_nobk_arith_v1'
#   split_cost / is_feat_charge          benchmark/ledger.py:254-265 (kept, feat, bk) by component / key
#   feat_excluded_cost                   benchmark/ledger.py:272-279 an unpriced excluded key never blocks, it is listed
#   nn forward at arithmetic price       benchmark/group.py:105-113, 136-153 (axpy_slope), 189-201 (nn_arith_overrides):
#                                        price = (MAC/pt + tanh/pt) x points x b, b = the least-squares slope of axpy[n]
#                                        vs n over several n; no fixed per-call part; the timed price only in C_nn_timed
#   ledger_cost_fields                   benchmark/group.py:216-262  the columns Cmeas, C_feat_excluded,
#                                        C_bookkeeping_excluded, C_nn_timed, C_nn_arith, coverage
# 3-D differences (stated, LOG of experiments/S5_3d/cost_like_1d):
#   * the 3-D ledger (ledger3d) has no bookkeeping component; the 3-D cost code books the stop / rate-test norms and
#     secants under component BK_COMPONENT = 'bk' itself (1-D ledger.BK_COMPONENT; the same exclusion);
#   * the f unit: Cmeas = T_model / price(f) as everywhere in 3-D; f_count = the raw number of f evaluations (both
#     always reported: Sanaa 15 Oct, f count + plain wall);
#   * points of a 3-D net forward = N^3 cells (one net call covers every cell; MAC/pt from the manifest).
# The S5 functions above (price, cost_row) are unchanged.
COST_CONVENTION = "nofeat_nobk_arith_v1"
FEAT_COMPONENT = "feat"
BK_COMPONENT = "bk"
NN_ARITH_RULE = ("(MAC/pt + tanh/pt) * points * b_axpy; b_axpy = LSQ slope of axpy[n] vs n over the table's axpy rows; "
                 "tanh = 1 axpy-point (1-D benchmark/group.py:105-113)")


class PricingError(ValueError):
    pass


def is_feat_charge(comp, key):
    """1-D ledger.is_feat_charge: component 'feat' or a feat[...] key"""
    return comp == FEAT_COMPONENT or str(key).startswith("feat[")


def split_cost(counts):
    """(kept, feat, bk) {(comp, key): n}: bk = every charge booked under BK_COMPONENT; feat = every feature-build charge
    outside bk; kept = the rest (1-D ledger.split_cost)"""
    kept, fx, bk = {}, {}, {}
    for ck, n in LG._counts_by_comp(counts).items():
        if not n:
            continue
        (bk if ck[0] == BK_COMPONENT else fx if is_feat_charge(*ck) else kept)[ck] = n
    return kept, fx, bk


def excluded_cost(excl, prices):
    """(sum n_k pi_k / pi_f over the excluded charges, [unpriced keys]) -- 1-D ledger.feat_excluded_cost"""
    pf = float(prices["f"])
    t, miss = 0.0, []
    for (comp, key), n in sorted(excl.items()):
        if key in LG.INFO_KEYS:
            continue
        if key in prices:
            t += float(n) * float(prices[key])
        else:
            miss.append(key)
    return t / pf, sorted(set(miss))


def axpy_slope(prices):
    """(b s per entry, a s, points): least squares t = a + b n over every axpy[n=*] key of the price dict (1-D
    group.axpy_slope); PricingError without >= 3 distinct n spanning a factor >= 2, or with a non-positive slope"""
    import re
    pts = []
    for k, v in prices.items():
        m = re.match(r"^axpy\[n=(\d+)\]$", str(k))
        if m:
            pts.append((int(m.group(1)), float(v)))
    ns = sorted({n for n, _ in pts})
    if len(ns) < 3 or max(ns) < 2 * min(ns):
        raise PricingError("axpy_slope: axpy rows at n = %s: no slope (need >= 3 lengths spanning x2)" % ns)
    x = [n for n, _ in pts]
    y = [v for _, v in pts]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    b = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sum((xi - mx) ** 2 for xi in x)
    a = my - b * mx
    if not (math.isfinite(b) and b > 0):
        raise PricingError("axpy_slope: non-positive slope %r" % b)
    return b, a, sorted(pts)


def nn_arith_overrides(counts, prices, nn_specs):
    """({nn key: arithmetic price s}, provenance) for every counted nn[...] key; nn_specs = {nn key: dict(macs_per_point,
    tanh_per_point, points)}; a counted nn key without a spec -> PricingError (never a silent timed fallback)"""
    keys = sorted({k for (_, k), n in LG._counts_by_comp(counts).items() if n and str(k).startswith("nn[")})
    if not keys:
        return {}, {}
    miss = [k for k in keys if k not in (nn_specs or {})]
    if miss:
        raise PricingError("nn arithmetic price: counted net key(s) %s have no spec (manifest MAC/pt)" % miss)
    b, a, pts = axpy_slope(prices)
    ov, det = {}, {}
    for k in keys:
        sp = nn_specs[k]
        ov[k] = (int(sp["macs_per_point"]) + int(sp["tanh_per_point"])) * int(sp["points"]) * b
        det[k] = dict(sp, b_axpy_s=b, a_axpy_s=a, price_s=ov[k])
    return ov, dict(rule=NN_ARITH_RULE, keys=det, axpy_points=len(pts))


def cost_fields(counts, prices, wall=None, nn_specs=None):
    """the 1-D cost columns (group.ledger_cost_fields) of one count set {(comp, key): n} in BOTH units:
      Cmeas      f-equivalents of the KEPT charges (feature builds and bookkeeping excluded; nets at arithmetic price)
      T_model    seconds of the kept charges;  f_count = the raw number of f evaluations among the kept charges
      C_feat_excluded, C_bookkeeping_excluded   their amounts (f-equivalents), never part of Cmeas
      C_nn_arith / C_nn_timed                   the net forwards at the arithmetic / the timed price (f-equivalents)
      coverage   T_model / wall (nan without a wall)
    PriceCoverageError when a kept key has no price (INFO_KEYS excepted)."""
    kept, fx, bk = split_cost(counts)
    ov, ovp = nn_arith_overrides(kept, prices, nn_specs) if nn_specs is not None else ({}, {})
    pz = dict(prices)
    pz.update(ov)
    require_coverage(kept, pz)
    pr = LG.price_run(kept, pz)
    pf = float(prices["f"])
    tot = {}
    for (_, k), n in kept.items():
        tot[k] = tot.get(k, 0) + n
    c_fx, fx_miss = excluded_cost(fx, prices)
    c_bk, bk_miss = excluded_cost(bk, pz)
    out = {k: v for k, v in pr.items() if not k.startswith("n_")}
    out.update(f_count=int(tot.get("f", 0)), C_feat_excluded=c_fx, C_feat_excluded_unpriced=" ".join(fx_miss),
               C_bookkeeping_excluded=c_bk, C_bookkeeping_excluded_unpriced=" ".join(bk_miss),
               C_nn_arith=sum(tot.get(k, 0) * ov[k] for k in ov) / pf,
               C_nn_timed=sum(tot.get(k, 0) * float(prices[k]) for k in ov if k in prices) / pf,
               nn_arith_keys=" ".join(sorted(ov)), nn_arith=ovp, cost_convention=COST_CONVENTION,
               coverage=(LG.coverage(pr["T_model"], wall) if wall is not None else float("nan")))
    return out
