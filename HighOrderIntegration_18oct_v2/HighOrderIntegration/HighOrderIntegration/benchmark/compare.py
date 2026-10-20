"""benchmark/compare.py — tables from a results group: cost at target error per (physics label, M, T, scheme) in every
counted currency, total and steady, with the measured wall time beside it; speed-up of a scheme over one or more
references; largest stable step. Reads results/testing/csv/rows/<group>/*.csv (one row per file).

  python -m HighOrderIntegration.benchmark.compare <group> [ours=SANAA5-ML] [refs=ARK3[,ROS3P,...]]   -> results/testing/md/tables/<group>.md

Columns (cost.py; Sanaa's names, 18 Oct evening):
  cost    C_5: solve = 5 f, ML at 30 flops per f-point (1-D MAC price);
  cost1d  C_1: solve = 1 f, ML at 30 flops per f-point (the 1-D price of the 1-D study);
  cost3d  solve = 5 f, ML at 3000 flops per f-point (3-D MAC price);
  wall    measured seconds at the same target (log-log interpolated like the cost), beside the counts, never a cost;
          NOT printed while cost.WALL_REPORTED is False (Sanaa R6, 19 Oct: no wall in any table until the v5 banded solver).
  dt_max  the bisected largest stable step (results/limits/<group>/, cost.dt_max — the same reader as figures.py F-D);
          '(cap)' = the coarsest ladder rung was already stable; '—' = no limits file. dt_stable_rung = the largest stable
          LADDER step, printed beside it (not the stability limit).
"steady" = the run with its counted start removed and the rest scaled to the whole interval (cost.steady_rows, exact in
every currency: the start's cost per currency is a row field written by benchmark/group.py; rows without it give '—').

Markers on a cost cell (the coarsest stable ladder point already meets the target, so the cell is that run's cost):
  [stab]  a coarser step of the same ladder was run and was unstable / rejected -> the cost is set by STABILITY;
  [floor] no coarser step was run -> the cost is set by the coarsest step of the LADDER, not by stability.
A cell without a marker is the log-log interpolation at the first crossing of the target."""
import sys, os, math, collections
from ..io.records import read_rows
from ..io.naming import parse_label
from .. import paths
from .cost import cost_at, steady_rows, COUNTED, WALL_REPORTED, dt_max
TARGETS = (1e-3, 1e-6, 1e-8)
# R16 (Sanaa 19 Oct): SANAA5-ML-clean = the 18 Oct estimator (bit-identical to estimator3's) + another predictor: not a
# separate arm. Its rows are left out of every table (counted in the table header). The registry key stays (D.5.3 check).
DROPPED_ARMS = ('SANAA5-ML-clean',)

def by_setting(rows):
    """physics + M + T (T is in the label tail, so it is added explicitly: runs of one setting at two T never merge)"""
    g = collections.defaultdict(list)
    for r in rows:
        d = parse_label(r['label']); g[d['physics'] + f"__N{int(r['M'])}_t{r['T']:g}"].append(r)
    return g

def _ok(r): return bool(r['stable']) and not r.get('rejected_regime')

def _fin(v): return v is not None and isinstance(v, (int, float)) and math.isfinite(v)

def _marker(rows, how):
    """split cost_at's 'stability-limited' into [stab] (a coarser step ran and failed) and [floor] (no coarser step ran)"""
    if how != 'stability-limited': return ''
    st = [r for r in rows if _ok(r) and r['err'] > 0]
    if not st: return ''
    dmax = max(r['dt'] for r in st)
    return '[stab]' if any((not _ok(r)) and r['dt'] > dmax for r in rows) else '[floor]'

def _cell(rows, t, key='cost', digits=0):
    v, how = cost_at(rows, t, key=key)
    if not _fin(v): return '—', None
    s = f'{v:,.{digits}f}' if digits else f'{v:,.0f}'
    return s + _marker(rows, how), v

def table(group, ours='SANAA5-ML', ref='ARK3', out=None):
    refs = [x for x in (ref.split(',') if isinstance(ref, str) else ref) if x]
    rows = read_rows(paths.rows_dir(group)); nd = sum(r['scheme'] in DROPPED_ARMS for r in rows)
    rows = [r for r in rows if r['scheme'] not in DROPPED_ARMS]; be = sorted({str(r.get('backend', '?')) for r in rows})
    L = [f'# {group}: cost at target error (back-end {",".join(be)})', '',
         'cost = C_5 (solve = 5 f), cost1d = C_1 (solve = 1 f), cost3d = solve 5 f with ML at the 3-D price (3000 flops per '
         'f-point; cost and cost1d use 30). steady = start removed. '
         + ('wall = measured seconds at the same target, beside the counts, never a cost. ' if WALL_REPORTED else
            'Wall time is not reported until the v5 banded solver (R6). ')
         + 'dt_max = bisected stability limit ((cap) = coarsest rung already stable); dt_stable_rung = largest stable ladder step. '
         '[stab] = cost set by a stability limit (a coarser ladder step failed); [floor] = cost set by '
         'the coarsest ladder step (not a stability limit). — = target not reached / not reconstructable. '
         'EXPRB43 on F5 (dense Jacobian) is run only to M = 512 (v5: sparse phi-actions, stencil Jacobians).'
         + (f' Rows of {", ".join(DROPPED_ARMS)} left out ({nd}; R16: not a separate arm).' if nd else ''), '']
    head = ['scheme', 'target'] + list(COUNTED) + [f'steady({k})' for k in COUNTED] + (['wall'] if WALL_REPORTED else []) + ['dt_max', 'dt_stable_rung']
    for setting, rs in sorted(by_setting(rows).items()):
        schemes = sorted({r['scheme'] for r in rs}); st_rows = {k: steady_rows(rs, key=k) for k in COUNTED}
        L += [f'## {setting}', '', '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
        for s in schemes:
            sr = [r for r in rs if r['scheme'] == s]; st = [r for r in sr if _ok(r)]
            v, capped = dt_max(group, sr, s, missing='none')
            dmax = f'{v:.2e}' + (' (cap)' if capped else '') if v is not None else '—'
            drung = f"{max(r['dt'] for r in st):.2e}" if st else '—'
            for t in TARGETS:
                cells = [_cell(sr, t, k)[0] for k in COUNTED] + [_cell([r for r in st_rows[k] if r['scheme'] == s], t, k)[0] for k in COUNTED]
                cells += ([_cell(sr, t, 'wall', digits=2)[0]] if WALL_REPORTED else []) + [dmax, drung]
                L.append(f'| {s} | {t:.0e} | ' + ' | '.join(cells) + ' |')
        L.append('')
        for rf in refs:
            sp = []
            for t in TARGETS:
                part = []
                for key in COUNTED:
                    a, _ = cost_at([r for r in rs if r['scheme'] == rf], t, key=key); b, _ = cost_at([r for r in rs if r['scheme'] == ours], t, key=key)
                    part.append(f"{key} " + ('—' if not (_fin(a) and _fin(b) and b > 0) else f'{a / b:.2g}×'))
                ma = _marker([r for r in rs if r['scheme'] == rf], cost_at([r for r in rs if r['scheme'] == rf], t)[1])
                mb = _marker([r for r in rs if r['scheme'] == ours], cost_at([r for r in rs if r['scheme'] == ours], t)[1])
                sp.append(f"{t:.0e}: " + ', '.join(part) + (f' ({rf}{ma})' if ma else '') + (f' ({ours}{mb})' if mb else ''))
            L += [f'speed-up of {ours} over {rf} (total cost) at ' + '; '.join(sp)]
        L.append('')
    text = '\n'.join(L)
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'w', encoding='utf-8') as fh: fh.write(text)
    return text

if __name__ == '__main__':
    g = sys.argv[1]; ours = sys.argv[2] if len(sys.argv) > 2 else 'SANAA5-ML'; ref = sys.argv[3] if len(sys.argv) > 3 else 'ARK3'
    print(table(g, ours, ref, out=paths.results_file('testing', f'{g}.md', 'tables')))
