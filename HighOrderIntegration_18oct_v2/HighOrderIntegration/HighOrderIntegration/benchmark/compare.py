"""benchmark/compare.py — tables from a results group: cost at target error per (physics label, M, T, scheme) in both
counted currencies, total and steady, with the measured wall time beside it; speed-up of a scheme over one or more
references; largest stable step. Reads results/rows/<group>/*.csv (one row per file).

  python -m HighOrderIntegration.benchmark.compare <group> [ours=SANAA5-ML] [refs=ARK3[,ROS3P,...]]

Cost is COUNTED (cost.py: 1-D currency 'cost', 3-D currency 'cost3d'); wall time is recorded beside it and is never a cost.
"steady" = the run with its counted start removed and the rest scaled to the whole interval (cost.steady_rows). For the
3-D currency the start's 3-D cost is the row field 'cost_start3d' (written by benchmark/group.py); for rows without it
(benchmark.run CLI rows) it equals 'cost_start' exactly when the run used no ML (nMAC = 0), otherwise it is not
reconstructable and the cell reads '—'.

Markers on a cost cell (the coarsest stable ladder point already meets the target, so the cell is that run's cost):
  [stab]  a coarser step of the same ladder was run and was unstable / rejected -> the cost is set by STABILITY;
  [floor] no coarser step was run -> the cost is set by the coarsest step of the LADDER, not by stability.
A cell without a marker is the log-log interpolation at the first crossing of the target."""
import sys, os, math, collections
from ..io.records import read_rows
from ..io.naming import parse_label
from .. import paths
from .cost import cost_at, steady_rows
TARGETS = (1e-3, 1e-6, 1e-8)

def by_setting(rows):
    """physics + M + T (T is in the label tail, so it is added explicitly: runs of one setting at two T never merge)"""
    g = collections.defaultdict(list)
    for r in rows:
        d = parse_label(r['label']); g[d['physics'] + f"__N{int(r['M'])}_t{r['T']:g}"].append(r)
    return g

def _ok(r): return bool(r['stable']) and not r.get('rejected_regime')

def _fin(v): return v is not None and isinstance(v, (int, float)) and math.isfinite(v)

def steady3d_rows(rows):
    """3-D currency version of cost.steady_rows: key 'cost3d' with the start's 3-D cost removed; rows whose start cost in
    the 3-D currency is unknown are dropped (cell '—')."""
    out = []
    for r in rows:
        cs3 = r.get('cost_start3d', None)
        if not _fin(cs3):
            if float(r.get('nMAC', 0) or 0) == 0: cs3 = float(r.get('cost_start', 0) or 0)     # no ML anywhere: the currencies coincide
            else: continue
        ns = int(r.get('nsteps', 0) or 0); N = int(r['N']); r2 = dict(r)
        if cs3 > 0 and ns > 0: r2['cost3d'] = max(float(r['cost3d']) - cs3, 1.0) * N / ns
        out.append(r2)
    return out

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
    rows = read_rows(paths.results_dir(group))
    L = [f'# {group}: cost at target error', '',
         'C = counted f-equivalents (1-D currency: ML at 30 flops per f-point; 3-D: 3000). steady = start removed. wall = measured '
         'seconds at the same target (log-log interpolated like the cost), recorded beside the cost, never used as a cost. '
         '[stab] = cost set by a stability limit (a coarser ladder step failed); [floor] = cost set by the coarsest ladder step '
         '(not a stability limit). — = target not reached / not reconstructable.', '']
    for setting, rs in sorted(by_setting(rows).items()):
        schemes = sorted({r['scheme'] for r in rs}); m1 = steady_rows(rs); m3 = steady3d_rows(rs)
        head = ['scheme']
        for t in TARGETS: head += [f'C1d@{t:.0e}', f'C3d@{t:.0e}', f'steady1d@{t:.0e}', f'steady3d@{t:.0e}', f'wall_s@{t:.0e}']
        head += ['dt_max']
        L += [f'## {setting}', '', '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
        for s in schemes:
            sr = [r for r in rs if r['scheme'] == s]; st = [r for r in sr if _ok(r)]
            cells = []
            for t in TARGETS:
                cells += [_cell(sr, t)[0], _cell(sr, t, 'cost3d')[0], _cell([r for r in m1 if r['scheme'] == s], t)[0],
                          _cell([r for r in m3 if r['scheme'] == s], t, 'cost3d')[0], _cell(sr, t, 'wall', digits=2)[0]]
            cells.append(f"{max(r['dt'] for r in st):.2e}" if st else '—')
            L.append(f'| {s} | ' + ' | '.join(cells) + ' |')
        L.append('')
        for rf in refs:
            sp = []
            for t in TARGETS:
                part = []
                for key, tag in (('cost', '1-D'), ('cost3d', '3-D')):
                    a, ha = cost_at([r for r in rs if r['scheme'] == rf], t, key=key); b, hb = cost_at([r for r in rs if r['scheme'] == ours], t, key=key)
                    part.append(f"{tag} " + ('—' if not (_fin(a) and _fin(b) and b > 0) else f'{a / b:.2g}×'))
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
    print(table(g, ours, ref, out=os.path.join(paths.RESULTS, 'tables', f'{g}.md')))
