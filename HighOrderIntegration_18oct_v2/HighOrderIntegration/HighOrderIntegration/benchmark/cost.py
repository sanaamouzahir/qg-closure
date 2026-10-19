"""benchmark/cost.py — the cost model (counted, never wall time) and cost-at-target-error.
C = n_f + n_J + 0.5 n_L + 5 n_S + 2 MAC / (n * flops_per_f_point)      (1-D currency: 30 flops per f point; 3-D: 3000)
n_f: right-hand sides, n_J: tangents, n_L: applications of L, n_S: shifted solves (each charged 5 f: factorisation
included, no reuse assumed), MAC: multiply-accumulates of the learned components. The Counters class (integrators/base.py)
holds the counts; this module holds the table logic."""
import math

def cost_at(rows, target, key='cost'):
    """the cheapest stable run meeting the target, capped by the log-log interpolation at the first crossing of the
    ladder; 'stability-limited' when the coarsest stable step already beats the target"""
    st = sorted([r for r in rows if r['stable'] and not r.get('rejected_regime') and r['err'] > 0], key=lambda r: r['dt'], reverse=True)
    if not st: return None, 'unstable'
    met = [r[key] for r in st if r['err'] <= target]
    if st[0]['err'] <= target:
        v = min(met); return v, ('stability-limited' if v == st[0][key] else 'interp')
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb = math.log(a['err']), math.log(b['err']); w = (la - math.log(target)) / (la - lb)
            v = math.exp((1 - w) * math.log(a[key]) + w * math.log(b[key]))
            return (min(v, min(met)) if met else v), 'interp'
    return None, 'not reached'

def steady_rows(rows):
    """rows with the counted start-up removed and the remainder scaled to the whole interval (what a long run pays)"""
    out = []
    for r in rows:
        r2 = dict(r); cs = float(r.get('cost_start', 0) or 0); ns = int(r.get('nsteps', 0) or 0); N = int(r['N'])
        if cs > 0 and ns > 0: r2['cost'] = max(float(r['cost']) - cs, 1.0) * N / ns
        out.append(r2)
    return out
