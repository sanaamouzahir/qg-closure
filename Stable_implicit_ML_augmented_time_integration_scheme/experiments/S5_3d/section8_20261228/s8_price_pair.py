"""s8_price_pair.py -- the f-paired price ratios of PRICE_SPREAD_DIAGNOSIS.md (Stage 4, 29 Dec 2026) section 5 item 2/3/4,
ADDITIVE (prices3d untouched), behind the switch S8_PRICE_FPAIR (unset / '0' = OFF: nothing is measured or changed).
For every key k: ROUNDS rounds (round 1 dropped as warm-up); in each round NF calls of f just before and NF just after a
batch of NK calls of k (each call synchronised); r_k(round) = median(k) / mean(median(f before), median(f after)).
Ratio price r_k = median over the kept rounds.  Also f's state statistics: IQR / median and the fraction of f calls within
3 % of the minimum; a key is FLAGGED when its round ratios' IQR / median > 5 %.
apply(prices, ratios): the prices C is computed with -> {k: r_k * c_f} (c_f unchanged), the absolute medians kept apart by
the caller.  C needs only c_k / c_f, so the ratio cancels a slow window shared by k and its f bracket."""
import os
import time

ROUNDS, NF, NK = 8, 5, 11            # 8 rounds, the first dropped (item 4: warm rounds) -> 7 kept (item 2)


def on():
    return os.environ.get("S8_PRICE_FPAIR", "0") not in ("", "0", "off")


def _block(x):
    try:
        import jax
        jax.block_until_ready(x)
    except Exception:                                  # noqa: BLE001  (numpy problems)
        pass
    return x


def _times(fn, n):
    out = []
    for _ in range(n):
        t1 = time.perf_counter()
        _block(fn())
        out.append(time.perf_counter() - t1)
    return out


def _med(xs):
    s = sorted(xs)
    m = len(s)
    return 0.5 * (s[(m - 1) // 2] + s[m // 2]) if m else float("nan")


def _iqr(xs):
    s = sorted(xs)
    m = len(s)
    return s[int(0.75 * (m - 1))] - s[int(0.25 * (m - 1))] if m else float("nan")


def measure(keys, f_key="f"):
    """keys: {name: callable}; f_key's callable is the bracket.  -> {name: dict(ratio, rounds, abs_med_s, flag)}, f_stats"""
    f = keys[f_key]
    for fn in keys.values():
        _block(fn())
    res, fall = {}, []
    for k, fn in keys.items():
        if k == f_key:
            continue
        rr, ab = [], []
        for r in range(ROUNDS):
            fb = _times(f, NF)
            tk = _times(fn, NK)
            fa = _times(f, NF)
            if r == 0:
                continue
            fall.extend(fb + fa)
            ff = 0.5 * (_med(fb) + _med(fa))
            rr.append(_med(tk) / ff)
            ab.append(_med(tk))
        q = _med(rr)
        res[k] = dict(ratio=q, rounds=rr, abs_med_s=_med(ab), iqr_over_med=_iqr(rr) / q if q else None,
                      flag=bool(q and _iqr(rr) / q > 0.05))
    fm = _med(fall)
    fmin = min(fall) if fall else float("nan")
    f_stats = dict(n=len(fall), median_s=fm, min_s=fmin, iqr_over_med=_iqr(fall) / fm if fm else None,
                   frac_within_3pct_of_min=(sum(1 for x in fall if x <= 1.03 * fmin) / len(fall)) if fall else None,
                   halves_med_ratio=(_med(fall[len(fall) // 2:]) / _med(fall[:len(fall) // 2])) if len(fall) > 3 else None)
    f_stats["flag"] = bool((f_stats["iqr_over_med"] or 0) > 0.05 or abs((f_stats["halves_med_ratio"] or 1) - 1) > 0.05)
    return res, f_stats


def apply(prices, ratios):
    """prices C uses: every measured key -> r_k * c_f (c_f = prices['f'] unchanged); keys without a ratio unchanged"""
    out = dict(prices)
    cf = float(prices["f"])
    for k, d in ratios.items():
        if k in out and d.get("ratio") is not None:
            out[k] = float(d["ratio"]) * cf
    return out
