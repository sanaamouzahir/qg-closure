"""tcp_axpy.py -- the declared axpy-slope fallback of the TGV comparator price-table fix (28 Dec).  Pure python, no jax.

Why: wp_table.py prices the net forward 'nn[...]' a second way (the 'arithmetic' price = MAC/pt x points x b_axpy, b_axpy =
the least-squares slope of the axpy time vs the vector length, cost3d.axpy_slope).  On the L40S the axpy time is flat at
~0.1 ms (launch + SyncTimer floor) from 12 800 to 1 310 720 entries (job 34485223, every one of the 12 finished TGV
tables), so b_axpy is noise around 0: at the small 2-D 64^2 states it came out NEGATIVE on 3 cases and cost3d.axpy_slope
raised PricingError, which killed the whole table (the solve families and every other key had been timed fine).

Rule (DECLARED in every table it touches, key 'axpy_slope_fallback'):
  * cost3d.axpy_slope is called unchanged first; only its 'non-positive slope' PricingError is caught (every other
    PricingError -- too few lengths -- still raises).
  * for that state: b_axpy_s, arith_s, feq_arith = null (NOT a price; nothing is substituted, nothing is retimed);
    the raw least-squares slope and the axpy points are kept in the record.
  * the table's summary nn arith_s / feq_arith = null as soon as ONE state fell back (a mean over the remaining
    positive-noise states would be a selected-noise number).
  * effect on the comparator costs: none -- ARK3 / ARK4 / RK3 runs charge no nn[...] key (wp_report.price_run's
    C_nn_arith = 0 when nn_calls = 0); the arithmetic net price is a flagged column only (net price = measured, 16 Nov).
Tables where the slope was positive are left exactly as wp_table wrote them."""
import json
import math
import os
import re

RULE = ("axpy-slope fallback (tgv_price_fix_20261228/tcp_axpy.py): cost3d.axpy_slope unchanged first; on its "
        "'non-positive slope' PricingError only, b_axpy_s / arith_s / feq_arith = null for that state (no price "
        "substituted, nothing retimed); summary nn arith_s / feq_arith = null when any state fell back.  Cause: the "
        "axpy time is launch-floor flat (~0.1 ms) over 1.28e4..1.31e6 entries on the L40S, so the slope is noise.  "
        "Comparator (ARK3 / ARK4 / RK3) V2 costs do not use the arithmetic net price.")


def raw_slope(prices):
    """(b, a, sorted points) by the SAME least squares as cost3d.axpy_slope (for the record; no checks)"""
    pts = []
    for k, v in prices.items():
        m = re.match(r"^axpy\[n=(\d+)\]$", str(k))
        if m:
            pts.append((int(m.group(1)), float(v)))
    if len(pts) < 2:
        return float("nan"), float("nan"), sorted(pts)
    x = [n for n, _ in pts]
    y = [v for _, v in pts]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx = sum((xi - mx) ** 2 for xi in x)
    b = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sxx if sxx else float("nan")
    return b, my - b * mx, sorted(pts)


def install(C3, log):
    """replace C3.axpy_slope (module attribute; wp_table reads it at call time) by the fallback; every call appended
    to log as dict(call, fallback, ...).  Returns the original function."""
    orig = C3.axpy_slope
    if getattr(orig, "_tcp_fallback", False):
        raise RuntimeError("tcp_axpy: fallback already installed")

    def axpy_slope(prices):
        i = len(log)
        try:
            out = orig(prices)
        except C3.PricingError as ex:
            if "non-positive slope" not in str(ex):
                raise
            b, a, pts = raw_slope(prices)
            log.append(dict(call=i, fallback=True, error=str(ex), raw_b_axpy_s=b, raw_a_axpy_s=a, axpy_points=pts))
            return float("nan"), a, pts
        log.append(dict(call=i, fallback=False))
        return out

    axpy_slope._tcp_fallback = True
    axpy_slope._tcp_orig = orig
    C3.axpy_slope = axpy_slope
    return orig


def _null(x):
    return None if isinstance(x, float) and not math.isfinite(x) else x


def annotate(tj, log):
    """after wp_table wrote tj: when any call fell back, the declared record + nulls (see the module doc); the file is
    rewritten atomically, 'complete' kept.  No fallback -> the file is NOT touched.  Returns the record (or None)."""
    fb = [e for e in log if e.get("fallback")]
    if not fb:
        return None
    with open(tj) as fh:
        T = json.load(fh)
    ps = T.get("per_state") or []
    if len(ps) != len(log):
        raise RuntimeError("tcp_axpy: %d axpy_slope calls but %d states in %s" % (len(log), len(ps), tj))
    states = []
    for e in fb:
        nn = ps[e["call"]]["nn"]
        for k in ("b_axpy_s", "arith_s", "feq_arith"):
            nn[k] = None
        nn["axpy_slope_fallback"] = dict(raw_b_axpy_s=_null(e["raw_b_axpy_s"]), error=e["error"])
        states.append(dict(state=ps[e["call"]]["state"], raw_b_axpy_s=_null(e["raw_b_axpy_s"]),
                           raw_a_axpy_s=_null(e["raw_a_axpy_s"]), axpy_points=e["axpy_points"]))
    snn = (T.get("summary") or {}).get("nn") or {}
    for k in ("feq_arith", "arith_s"):
        if k in snn:
            snn[k] = dict(mean=None, sd=None, min=None, max=None, cv=None, n_states=0,
                          why="axpy-slope fallback in %d of %d states" % (len(fb), len(ps)))
    rec = dict(rule=RULE, n_states=len(ps), n_fallback=len(fb), states=states,
               positive_slope_states=[ps[e["call"]]["state"] for e in log if not e.get("fallback")])
    T["axpy_slope_fallback"] = rec
    T["convention_change"] = "28 Dec: axpy-slope fallback declared in 'axpy_slope_fallback' (arithmetic net price null)"
    tmp = tj + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(T, fh, indent=1, default=str)
    os.replace(tmp, tj)
    return rec
