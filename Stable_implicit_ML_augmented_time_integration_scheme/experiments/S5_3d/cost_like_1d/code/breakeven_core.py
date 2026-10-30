"""breakeven_core.py -- the arithmetic of the 1-D cost break-even study (spec results/mseas_fetch_20261029/spec/COST_BREAKEVEN_1D_spec.md
v1). Pure python + numpy, no package imports: every function here is a tested identity, nothing is measured here.

Conventions (one per method, per (case, dt), on ONE step; iterate u_0 is the shared start, cost 0):
  per-pass costs   c[j] = cost of the pass that maps iterate j to iterate j + 1 (j = 0 .. K-1), in one unit (f-equivalents OR s)
  one-time cost    c0   (Newton: the work before its first pass; Picard / Picard + NN2: 0)
  cumulative       C[0] = 0, C[k] = c0 + c[0] + ... + c[k-1]  (k >= 1)           -> cumulative(c0, c)
                   with a constant c[j] = c this is the spec's C(k) = c0 + k c.
  k_conv           first k with e_k <= e_target (None if never)                    -> k_conv(e, e_target)
  cost to converge C[k_conv]                                                       -> cost_to_converge(...)
  break-even       the Newton iteration count n* at which Newton's cumulative cost equals Picard + NN2's cost to converge,
                   C_N(n*) = C_PN(k_conv^PN), on the piecewise-linear interpolation of C_N over n (measured passes; beyond them
                   extended by the mean measured pass cost, flagged). EXISTS iff n* >= 1, i.e. some Newton count n >= 1 has
                   C_N(n) <= C_PN(k_conv^PN). Newton is actually cheaper iff its own k_conv^N <= n*. A curve value exactly equal
                   to the target counts as a break-even AT that n (tie).                  -> breakeven(...)
                   Also k_pn_star = C_N(k_conv^N) / mean c_PN: the Picard + NN2 pass count that costs as much as Newton's converged
                   solve (Picard + NN2 is cheaper iff k_conv^PN < k_pn_star).
NaN safety (L016): a non-finite cost or error never compares as converged / cheaper; such inputs give None / NaN results and a
reason string, never an exception and never a silent number."""
import math
import numpy as np

def _fin(x):
    try: return math.isfinite(float(x))
    except (TypeError, ValueError): return False

def cumulative(c0, c):
    """[C_0 .. C_K]: C_0 = 0, C_k = c0 + sum_{j<k} c[j]. Non-finite inputs propagate as NaN from their index on."""
    out = [0.0]; acc = float(c0) if _fin(c0) else float('nan')
    for x in c:
        acc = acc + (float(x) if _fin(x) else float('nan')); out.append(acc)
    return out

def k_conv(e, e_target):
    """first k with a finite e_k <= e_target; None when none (or e_target not finite)"""
    if not _fin(e_target): return None
    for k, x in enumerate(e):
        if _fin(x) and float(x) <= float(e_target): return k
    return None

def cost_to_converge(C, k):
    """C[k], or NaN when k is None / out of range / non-finite"""
    if k is None or k < 0 or k >= len(C) or not _fin(C[k]): return float('nan')
    return float(C[k])

def cost_at_error(e, C, e_level):
    """the least cumulative cost at which the method's error is <= e_level: min C_k over k with e_k <= e_level (NaN if never)"""
    best = float('nan')
    for x, c in zip(e, C):
        if _fin(x) and _fin(c) and float(x) <= e_level and not (best <= float(c)): best = float(c)
    return best

def extend(C, n_max):
    """C extended to index n_max by the mean measured per-pass increment (C[-1] - C[1]) / (len - 2) when >= 2 passes measured,
    else (C[1] - C[0]); returns (C_ext, n_measured). Non-finite C -> returned unchanged."""
    C = [float(x) for x in C]; n_meas = len(C) - 1
    if n_max <= n_meas or n_meas < 1 or not all(_fin(x) for x in C): return C, n_meas
    inc = (C[-1] - C[1]) / (n_meas - 1) if n_meas >= 2 else C[1] - C[0]
    out = list(C)
    while len(out) - 1 < n_max: out.append(out[-1] + inc)
    return out, n_meas

def breakeven(C_newton, target, n_cap=1000):
    """dict(exists, n_star, tie, extrapolated, reason) for Newton's cumulative curve C_newton (index = iteration count) against the
    target cost (Picard + NN2's cost to converge). n_star = the real n where the piecewise-linear C_N crosses the target (largest
    such n: C_N is non-decreasing for non-negative costs)."""
    if not _fin(target): return dict(exists=None, n_star=float('nan'), tie=False, extrapolated=False, reason='target cost not finite')
    if len(C_newton) < 2 or not all(_fin(x) for x in C_newton): return dict(exists=None, n_star=float('nan'), tie=False, extrapolated=False, reason='Newton curve not finite or empty')
    C, n_meas = extend(C_newton, n_cap); t = float(target)
    if any(b < a for a, b in zip(C, C[1:])): return dict(exists=None, n_star=float('nan'), tie=False, extrapolated=False, reason='Newton curve decreasing (negative pass cost)')
    if C[1] > t: return dict(exists=False, n_star=float('nan'), tie=False, extrapolated=False, reason='one Newton pass (with its set-up) already costs more than Picard + NN2 to converge')
    last = max(n for n in range(1, len(C)) if C[n] <= t)
    if last == len(C) - 1: return dict(exists=True, n_star=float('inf'), tie=False, extrapolated=True, reason=f'Newton still cheaper at n = {last} (cap)')
    if C[last] == t: ns, tie = float(last), True
    else: ns, tie = last + (t - C[last]) / (C[last + 1] - C[last]), False
    return dict(exists=True, n_star=float(ns), tie=tie, extrapolated=bool(ns > n_meas), reason='')

def k_pn_star(newton_cost_to_converge, c_pn_mean):
    """the Picard + NN2 pass count costing as much as Newton's converged solve (NaN when not finite / c_pn <= 0)"""
    if not (_fin(newton_cost_to_converge) and _fin(c_pn_mean)) or float(c_pn_mean) <= 0: return float('nan')
    return float(newton_cost_to_converge) / float(c_pn_mean)

def mean_min_max(xs, max_ulps=8):
    """(mean, min, max) of ONE population xs (e.g. Newton's per-iteration costs of one step, one unit). All three are NaN when xs is
    empty or holds any non-finite value: min, max and mean are never taken over different subsets (L001; Python's min / max with a
    NaN are order-dependent). The mean is math.fsum(xs) / len(xs), then held inside [min, max]. Mathematically min <= mean <= max,
    but the division rounds: three bit-identical values 174.90540229025368 average to 1 ulp (2.8e-14) BELOW their min (job 1904679,
    GBLhiM_Nt6 steps 1 and 2, f units), which gave a negative error bar. A deviation larger than max_ulps ulp of max(|min|, |max|) is
    not rounding and raises ValueError (never clamped)."""
    xs = [float(x) for x in xs]; nan = float('nan')
    if not xs or not all(math.isfinite(x) for x in xs): return nan, nan, nan
    lo, hi = min(xs), max(xs); m = math.fsum(xs) / len(xs)
    tol = max_ulps * math.ulp(max(abs(lo), abs(hi)))
    if m < lo - tol or m > hi + tol: raise ValueError(f'mean {m!r} outside [{lo!r}, {hi!r}] by more than {max_ulps} ulp: not rounding')
    return min(max(m, lo), hi), lo, hi

def ranking(costs):
    """method names sorted by finite cost (cheapest first); non-finite costs last, in input order"""
    fin = sorted([k for k, v in costs.items() if _fin(v)], key=lambda k: float(costs[k]))
    return fin + [k for k, v in costs.items() if not _fin(v)]

def same_ranking(costs_f, costs_wall):
    """(True / False, ranking f, ranking wall): f-units and wall must rank the methods the same way (spec 3, L003)"""
    a, b = ranking(costs_f), ranking(costs_wall); return a == b, a, b

def identity_ok(C, c0, c, k, table_value, rtol=1e-12):
    """the spec-3 consistency check: C[k] from the curve == c0 + sum c[:k] computed independently == the table's value"""
    if k is None: return not _fin(table_value)
    direct = (float(c0) if k > 0 else 0.0) + float(sum(float(x) for x in c[:k]))
    a = cost_to_converge(C, k)
    if not (_fin(a) and _fin(table_value)): return False
    sc = max(abs(direct), 1e-300)
    return abs(a - direct) <= rtol * sc and abs(a - float(table_value)) <= rtol * sc
