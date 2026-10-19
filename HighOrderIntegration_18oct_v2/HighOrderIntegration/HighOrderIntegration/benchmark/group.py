"""benchmark/group.py — the benchmark of one group (splits.py setting list x a list of schemes), one (setting, scheme) pair
per array task. Replaces the heredoc of scripts/orcd_benchmark.sbatch and scripts/run_group.sh.

  python -m HighOrderIntegration.benchmark.group count <group> "<scheme> <scheme> ..."      -> number of pairs (the array size)
  python -m HighOrderIntegration.benchmark.group list  <group> "<schemes>"                  -> index, scheme, setting, ladder
  python -m HighOrderIntegration.benchmark.group run   <group> "<schemes>" <index>          -> rows of pair <index>
  python -m HighOrderIntegration.benchmark.group all   <group> "<schemes>"                  -> every pair, serially

Ladder = the setting's OWN ladder in splits.py (e.g. LADDER_ALL = 4, 6, 8, 12, ... 96, plus the T0/T3 extras), ascending,
not the doubling ladder of protocols.ladder. Each Nt is one protocols.run_one (frozen rules: ramp start, Radau reference,
counted cost); the protocol's stop rule is kept: stop once err <= FLOOR at two stable points. Adaptive settings ('tol', ...)
run protocols.run_adaptive per tolerance. Resumable: an Nt whose row file already exists is read, not rerun.

Two fields are added to each constant-step row (protocols.py is not changed):
  nMAC_start   ML multiply-accumulates spent in the start (counted at the end of practical_start; 0 for one-step schemes,
               whose ramp runs inside advance and has no ML), and
  cost_start3d the start's counted cost in the 3-D currency = cost_start - 2 nMAC_start / (n * 30) + 2 nMAC_start / (n * 3000).
With them compare.py forms the 3-D steady cost exactly."""
import os, sys, csv
from ..ml.training import splits
from ..integrators import registry
from ..integrators.base import Counters
from .protocols import run_one, run_adaptive, save_row, FLOOR
from ..io.naming import run_label
from .. import paths

def pairs(group, schemes):
    """[(setting index, (family, kwargs, ladder), scheme)] in a fixed order: settings outer, schemes inner"""
    S = splits.settings(group)
    return [(i, st, s) for i, st in enumerate(S) for s in schemes]

def _row_path(label, scheme, group):
    return os.path.join(paths.results_dir(group), f'{label}__{scheme}.csv')

def _read_row(path):
    with open(path, newline='') as fh: r = next(csv.DictReader(fh))
    err = float(r['err']); return dict(err=err, stable=r['stable'] == 'True', rejected_regime=r.get('rejected_regime') == 'True')

def run_one_counted(eq, scheme, Nt):
    """protocols.run_one with the start's MAC count recorded (the registry constructor is wrapped for this call only)"""
    make = registry.REGISTRY[scheme]; snap = {}
    def factory(p, **kw):
        s = make(p, **kw); ps = s.practical_start
        def practical_start(*a, **k):
            h = ps(*a, **k); snap['nMAC_start'] = s.c.nMAC; return h
        s.practical_start = practical_start; return s
    registry.REGISTRY[scheme] = factory
    try: row = run_one(eq, scheme, Nt)
    finally: registry.REGISTRY[scheme] = make
    m = float(snap.get('nMAC_start', 0)); n = eq.n
    row['nMAC_start'] = m
    row['cost_start3d'] = float(row.get('cost_start', 0) or 0) - 2.0 * m / (n * Counters.FLOPS_PER_F_POINT_1D) + 2.0 * m / (n * Counters.FLOPS_PER_F_POINT_3D)
    return row

def run_pair(group, setting, scheme, verbose=True, floor=None):
    fam, kw, lad = setting; eq = splits.make_equation(fam, kw); floor = FLOOR if floor is None else floor
    os.makedirs(paths.results_dir(group), exist_ok=True)
    if lad and lad[0] == 'tol':
        for tol in lad[1:]:
            r = run_adaptive(eq, scheme, tol); p = save_row(r, group)
            if verbose: print(f'  {scheme} tol={tol:g} err={r["err"]:.2e} C={r["cost"]:.0f} -> {os.path.basename(p)}', flush=True)
        return
    nstable = 0
    for Nt in sorted(set(int(x) for x in lad)):
        path = _row_path(run_label(eq, Nt=Nt), scheme, group)
        if os.path.exists(path): r = _read_row(path); how = 'kept'
        else: r = run_one_counted(eq, scheme, Nt); save_row(r, group); how = 'run'
        if verbose: print(f'  {scheme:16s} Nt={Nt:5d} err={r["err"]:.2e} ({how})', flush=True)
        if r['stable'] and not r['rejected_regime']:
            nstable += 1
            if r['err'] <= floor and nstable >= 2: break

def main(argv):
    cmd, group, schemes = argv[0], argv[1], argv[2].split()
    for s in schemes:
        if s not in registry.REGISTRY: raise SystemExit(f'unknown scheme {s!r} (not in integrators/registry.py)')
    P = pairs(group, schemes)
    if cmd == 'count': print(len(P))
    elif cmd == 'list':
        for k, (i, (fam, kw, lad), s) in enumerate(P): print(k, s, i, fam, kw, lad)
    elif cmd == 'run':
        k = int(argv[3])
        if not 0 <= k < len(P): raise SystemExit(f'index {k} out of range: group {group} x {len(schemes)} schemes has {len(P)} pairs')
        i, st, s = P[k]; print(f'pair {k}/{len(P)}: setting {i} {st[0]} {st[1]} scheme {s}', flush=True); run_pair(group, st, s)
    elif cmd == 'all':
        for k, (i, st, s) in enumerate(P): print(f'pair {k}/{len(P)}', flush=True); run_pair(group, st, s)
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
