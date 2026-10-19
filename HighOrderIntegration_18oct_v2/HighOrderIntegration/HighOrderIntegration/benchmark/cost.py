"""benchmark/cost.py — the cost model (counted, never wall time) and cost-at-target-error.
C = n_f + n_J + 0.5 n_L + r_heat n_S + 2 MAC / (n * flops_per_f_point)
n_f: right-hand sides, n_J: tangents, n_L: applications of L, n_S: shifted solves (factorisation included, no reuse
assumed), MAC: multiply-accumulates of the learned components. The Counters class (integrators/base.py) holds the counts;
this module holds the table logic.
Counted currencies on every row (names fixed by Sanaa, 18 Oct evening):
  'cost'   C_5: r_heat = 5 (solve = 5 f), ML at 30 flops per f-point;
  'cost1d' C_1: r_heat = 1 (a 1-D tridiagonal solve costs about one f), ML at 30 flops per f-point;
  'cost3d' r_heat = 5, ML at 3000 flops per f-point (the declared 3-D right-hand side).
'wall' is the measured wall time (one run, one core) and is reported beside the counts, never alone.
WALL_REPORTED = False (Sanaa R6, 19 Oct): until the v5 banded solver lands, wall stays in the rows but goes into NO table or
figure (compare.py, figures.py read this one constant).
dt_max(): the ONE reader of the bisected stability limit (results/limits/<group>/, written by protocols.save_limit through
benchmark/group.py); compare.py and figures.py both use it (review M1, 19 Oct)."""
import os, json, math
from .. import paths
from ..io.naming import parse_label
WALL_REPORTED = False
CURRENCIES = {'cost': 'C_5', 'cost1d': 'C_1', 'cost3d': 'C_5^{3\\mathrm{D}}', 'wall': 't_{\\mathrm{wall}}'}
COUNTED = ('cost', 'cost1d', 'cost3d')
START_KEY = {'cost': 'cost_start', 'cost1d': 'cost_start1d', 'cost3d': 'cost_start3d'}     # the start's cost per currency

def _fin(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def cost_at(rows, target, key='cost'):
    """the cheapest stable run meeting the target, capped by the log-log interpolation at the first crossing of the
    ladder; 'stability-limited' when the coarsest stable step already beats the target. A non-finite or non-positive
    value of `key` on a stable run gives (None, 'invalid') — never a guessed number."""
    st = sorted([r for r in rows if r['stable'] and not r.get('rejected_regime') and r['err'] > 0], key=lambda r: r['dt'], reverse=True)
    if not st: return None, 'unstable'
    if not all(_fin(r.get(key)) and r[key] > 0 for r in st): return None, 'invalid'
    met = [r[key] for r in st if r['err'] <= target]
    if st[0]['err'] <= target:
        v = min(met); return v, ('stability-limited' if v == st[0][key] else 'interp')
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb = math.log(a['err']), math.log(b['err']); w = (la - math.log(target)) / (la - lb)
            v = math.exp((1 - w) * math.log(a[key]) + w * math.log(b[key]))
            return (min(v, min(met)) if met else v), 'interp'
    return None, 'not reached'

def steady_rows(rows, key='cost'):
    """rows with the counted start-up removed from `key` and the remainder scaled to the whole interval (what a long
    run pays). Exact in every currency: the start's cost is the row field START_KEY[key] (cost_start from the protocol;
    cost_start1d / cost_start3d from benchmark/group.py). Without it: for cost3d with no ML anywhere (nMAC = 0) the
    start's 3-D cost equals cost_start exactly; otherwise the row is dropped (the table cell reads '—')."""
    out = []
    for r in rows:
        cs = r.get(START_KEY[key], None)
        if not _fin(cs):
            if key == 'cost3d' and _fin(r.get('nMAC', 0)) and float(r.get('nMAC', 0)) == 0 and _fin(r.get('cost_start')): cs = float(r['cost_start'])
            elif key == 'cost' and r.get('cost_start') in (None, ''): cs = 0.0       # protocol rows always carry it; absent = no start
            else: continue
        ns = int(r.get('nsteps', 0) or 0); N = int(r['N']); r2 = dict(r)
        if cs > 0 and ns > 0 and _fin(r.get(key)): r2[key] = max(float(r[key]) - cs, 1.0) * N / ns
        out.append(r2)
    return out

def limit_path(group, physics, M, scheme):
    """results/limits/<group>/<physics>__N<M>__<scheme>.json — the name protocols.save_limit writes"""
    return os.path.join(paths.results_dir('testing', 'json', 'limits', group), f'{physics}__N{int(M)}__{scheme}.json')

def dt_max(group, rows, scheme, missing='raise'):
    """(dt_max, capped) of one (setting, M, scheme) from the bisection file; rows = that pair's rows. (None, False) when no
    stable row exists or the stored value is not finite and positive. A missing file raises FileNotFoundError
    (missing='raise') or gives (None, False) (missing='none'); the coarsest stable rung is never substituted for it."""
    st = [r for r in rows if r['scheme'] == scheme and r['stable'] and not r.get('rejected_regime') and r['err'] > 0]
    if not st: return None, False
    fn = limit_path(group, parse_label(st[0]['label'])['physics'], st[0]['M'], scheme)
    if not os.path.exists(fn):
        if missing == 'raise': raise FileNotFoundError(f'no stability limit {fn} (run the ladder through benchmark/group.py or run.py ladder)')
        return None, False
    with open(fn) as fh: d = json.load(fh)
    v = float(d['dt_max'])
    if not (math.isfinite(v) and v > 0): return None, False
    return v, bool(d.get('capped', False))
