"""rc_arith.py -- the V2 price table's ARITHMETIC net price made 'unavailable' (never a crash) when its axpy slope is
non-positive or not finite.  Sanaa 3 Dec 2026 (rc fix5, item a).  wp16/wp_table.py and integrators/tools/cost3d.py are
UNCHANGED on disk; this module re-points, in memory and in the table child only, two names of wp_table:
  * during wp_table.table(): integrators.tools.cost3d.axpy_slope -> guarded(): the production function is called first;
    its PricingError 'non-positive slope' (b <= 0 or b not finite) -> (nan, nan, the points) and the reason is kept for
    that state.  Any other PricingError (fewer than 3 axpy lengths, no x2 span) still raises: a missing row is a defect,
    not noise.  The original function is restored when table() returns.
  * wp_table.wjson (the record writer): each per-state nn block whose b_axpy_s is not finite gets arith_s, feq_arith,
    b_axpy_s, a_axpy_s = None, arith_status 'unavailable' and arith_unavailable_reason (the PricingError text); the
    record gets 'arith_guard' (rule, the states made unavailable).  Records without such a state get only arith_guard.
The measured price path is not touched: nn.measured / feq_measured, every key and family are computed and written by
wp_table's own code.  The summary (wp_table.summarise -> rcs.across, unchanged) keeps finite values only, so the arith
summary is the mean over the states that have one (n_states says how many).
Why (FROM job 31385907, NOTE_rc64_vtable_rc4_20261203.md): at 64^2 the four axpy rows (n, n/2, n/4, n/8) sit at the GPU
launch floor; the least-squares slope is ~1e-12 s/entry and its sign is timing noise (-2.40e-12 / -6.05e-12 at
lambda 0.05, -2.46e-12 at lambda 0.03).  The arith column is the flagged, unreliable one (ruling 16 Nov).
Installed by rc_chain.apply() through lk_chain's POST hook 'wp_table' (every `rc_chain.py entry` child that imports
wp_table, e.g. cs_table.py of the vtable phase)."""
import math

RULE = ("rc fix5 (Sanaa 3 Dec 2026): a non-positive or non-finite axpy slope (cost3d.axpy_slope PricingError 'non-positive "
        "slope') makes the ARITHMETIC net price of that state 'unavailable' (arith_s / feq_arith / b_axpy_s / a_axpy_s "
        "None + the reason); the measured price is unchanged; the summary's arith spread is over the states that have one")
STATE = {"notes": None}


def _fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def guarded(slope0, PricingError):
    """a drop-in for cost3d.axpy_slope: slope0(prices) unless it raises 'non-positive slope' -> (nan, nan, points)"""
    import re

    def axpy_slope(prices):
        notes = STATE["notes"]
        idx = None if notes is None else notes["calls"]
        if notes is not None:
            notes["calls"] += 1
        try:
            return slope0(prices)
        except PricingError as ex:
            if "non-positive slope" not in str(ex):
                raise
            pts = []
            for k, v in prices.items():
                m = re.match(r"^axpy\[n=(\d+)\]$", str(k))
                if m:
                    pts.append((int(m.group(1)), float(v)))
            if notes is not None:
                notes["unavailable"][idx] = "%s: %s" % (type(ex).__name__, ex)
            return float("nan"), float("nan"), sorted(pts)
    axpy_slope._rc_guarded = True
    axpy_slope._stock = slope0
    return axpy_slope


def sanitize(rec, notes=None):
    """in place on a wp_table record: per state with a non-finite nn.b_axpy_s -> the arith fields None + status +
    reason; rec['arith_guard'] always (the rule and the states made unavailable).  Returns rec."""
    if not (isinstance(rec, dict) and isinstance(rec.get("per_state"), list)):
        return rec
    reasons = (notes or {}).get("unavailable") or {}
    gone = []
    for i, st in enumerate(rec["per_state"]):
        nn = st.get("nn") if isinstance(st, dict) else None
        if not isinstance(nn, dict) or _fin(nn.get("b_axpy_s")):
            continue
        why = reasons.get(i) or "b_axpy_s not finite (%r)" % (nn.get("b_axpy_s"),)
        for k in ("arith_s", "feq_arith", "b_axpy_s", "a_axpy_s"):
            nn[k] = None
        nn["arith_status"] = "unavailable"
        nn["arith_unavailable_reason"] = why
        gone.append(dict(state=st.get("state"), index=i, reason=why))
    rec["arith_guard"] = dict(rule=RULE, unavailable=gone, n_states=len(rec["per_state"]),
                              n_unavailable=len(gone))
    return rec


def install(W):
    """re-point wp_table (module W): table() runs with the guarded slope; wjson() sanitises the record it writes"""
    if getattr(W.table, "_rc_arith", False):
        return W
    table0, wjson0 = W.table, W.wjson

    def wjson(p, o):
        if isinstance(o, dict) and isinstance(o.get("per_state"), list) and "nn_net" in o:
            sanitize(o, STATE["notes"])
        return wjson0(p, o)

    def table(a, dry=False):
        from integrators.tools import cost3d as C3
        s0 = C3.axpy_slope
        prev = STATE["notes"]
        STATE["notes"] = dict(calls=0, unavailable={})
        C3.axpy_slope = guarded(getattr(s0, "_stock", s0), C3.PricingError)
        try:
            return table0(a, dry)
        finally:
            C3.axpy_slope = s0
            STATE["notes"] = prev
    table._rc_arith = True
    table._stock = table0
    wjson._rc_arith = True
    wjson._stock = wjson0
    W.table, W.wjson = table, wjson
    return W
