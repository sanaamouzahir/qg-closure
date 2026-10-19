"""benchmark/group.py — the benchmark of one group (splits.py setting list x a list of schemes), one (setting, scheme) pair
per array task. Replaces the heredoc of scripts/orcd_benchmark.sbatch and scripts/run_group.sh.

  python -m HighOrderIntegration.benchmark.group count <group> "<scheme> <scheme> ..."      -> number of pairs (the array size)
  python -m HighOrderIntegration.benchmark.group list  <group> "<schemes>"                  -> index, scheme, setting, ladder
  python -m HighOrderIntegration.benchmark.group run   <group> "<schemes>" <index>          -> rows of pair <index>
  python -m HighOrderIntegration.benchmark.group all   <group> "<schemes>"                  -> every pair, serially

Ladder (Sanaa ruling, 18 Oct evening; supersedes the 18:30 splits-ladder ruling): every constant-step benchmark runs the
CAMPAIGN ladder Nt = Nmin, 2 Nmin, ... <= Nmax with (Nmin, Nmax) = splits.CAMPAIGN_LADDER = (4, 2^15), whatever ladder the
splits.py setting carries (splits ladders are for data generation and validation only; no benchmark table is built from
them). Each Nt is one protocols.run_one (frozen rules: ramp start, Radau reference, counted cost); the protocol's stop rule
is kept: stop once err <= FLOOR at two stable points. After the ladder the largest stable step is bisected
(protocols.stability_limit) and stored by protocols.save_limit in results/testing/json/limits/<group>/ (read by figures.fig_D).
Adaptive settings ('tol', ...) run protocols.run_adaptive per tolerance. Resumable: an Nt whose row file already exists is
read, not rerun, and when every rung was read and the limits file exists the bisection is not redone (review L2).
Forced rerun (Sanaa R6: wall rows at M >= 512 are redone after the v5 banded solver): HOI_RERUN_MMIN=<M> reruns and
overwrites every rung of settings with M >= <M> (and redoes the bisection); unset = resume as above.
References: when benchmark/refcache.py has a cached Radau reference for the setting (M >= 2048 job, orcd_refcache.sbatch) it
is installed first; the reference is the identical object Equation.reference() would compute.
ETDRK4 / EXPRB43 (dense phi-functions) are not paired with settings of M > 512 (18 Oct 18:55).

Three fields are added to each constant-step row (by this module; the frozen protocol rules are not changed here):
  nMAC_start   ML multiply-accumulates spent in the start (counted at the end of practical_start; 0 for one-step schemes,
               whose ramp runs inside advance and has no ML),
  cost_start3d the start's counted cost in the 3-D MAC currency = cost_start - 2 nMAC_start / (n * 30) + 2 nMAC_start / (n * 3000),
  cost_start1d the start's counted cost in C_1 (solve = 1 f), recorded by Integrator.advance at the end of the start.
With them cost.steady_rows forms the steady cost exactly in every currency."""
import os, sys, csv, math
from ..ml.training import splits
from ..integrators import registry
from ..integrators.base import Counters
from .protocols import run_one, run_adaptive, save_row, save_limit, stability_limit, FLOOR
from ..io.naming import run_label
from .. import paths
from . import refcache
from .cost import limit_path
from ..io.naming import physics_label

DENSE_PHI = ('ETDRK4', 'EXPRB43'); DENSE_PHI_MAX_M = 512      # dense phi-functions: run only to M = 512 (18 Oct 18:55)

def campaign_ladder():
    """the benchmark ladder: Nmin, 2 Nmin, ... <= Nmax with (Nmin, Nmax) = splits.CAMPAIGN_LADDER"""
    nmin, nmax = splits.CAMPAIGN_LADDER; out = []; N = int(nmin)
    while N <= nmax: out.append(N); N *= 2
    return out

def pairs(group, schemes):
    """[(setting index, (family, kwargs, ladder), scheme)] in a fixed order: settings outer, schemes inner; dense-phi
    schemes are not paired with M > 512"""
    S = splits.settings(group)
    return [(i, st, s) for i, st in enumerate(S) for s in schemes if not (s in DENSE_PHI and int(st[1].get('M', 128)) > DENSE_PHI_MAX_M)]

def _row_path(label, scheme, group):
    return os.path.join(paths.rows_dir(group), f'{label}__{scheme}.csv')

def _read_row(path):
    with open(path, newline='') as fh: r = next(csv.DictReader(fh))
    err = float(r['err']); return dict(err=err, N=int(r['N']), dt=float(r['dt']), stable=r['stable'] == 'True', rejected_regime=r.get('rejected_regime') == 'True')

def run_one_counted(eq, scheme, Nt):
    """protocols.run_one with the start's MAC count recorded (the registry constructor is wrapped for this call only)"""
    make = registry.REGISTRY[scheme]; snap = {}
    def factory(p, **kw):
        s = make(p, **kw); ps = s.practical_start; snap['integrator'] = s
        def practical_start(*a, **k):
            h = ps(*a, **k); snap['nMAC_start'] = s.c.nMAC; return h
        s.practical_start = practical_start; return s
    registry.REGISTRY[scheme] = factory
    try: row = run_one(eq, scheme, Nt)
    finally: registry.REGISTRY[scheme] = make
    m = float(snap.get('nMAC_start', 0)); n = eq.n
    row['nMAC_start'] = m
    row['cost_start3d'] = float(row.get('cost_start', 0) or 0) - 2.0 * m / (n * Counters.FLOPS_PER_F_POINT_1D) + 2.0 * m / (n * Counters.FLOPS_PER_F_POINT_3D)
    s = snap.get('integrator'); cs1 = getattr(s.c, 'cost_start1d', None) if s is not None else None
    row['cost_start1d'] = float(cs1) if cs1 is not None else math.nan          # nan: the run failed before its start ended
    return row

def run_pair(group, setting, scheme, verbose=True, floor=None):
    fam, kw, lad = setting; eq = splits.make_equation(fam, kw); floor = FLOOR if floor is None else floor
    if refcache.install(eq): print(f'  reference from cache {refcache.cache_path(eq)}', flush=True)   # E.1: M >= 2048 references cached by orcd_refcache.sbatch
    os.makedirs(paths.rows_dir(group), exist_ok=True)
    if lad and lad[0] == 'tol':
        for tol in lad[1:]:
            r = run_adaptive(eq, scheme, tol); p = save_row(r, group)
            if verbose: print(f'  {scheme} tol={tol:g} err={r["err"]:.2e} C={r["cost"]:.0f} -> {os.path.basename(p)}', flush=True)
        return
    M = int(getattr(eq, 'M', eq.n)); mmin = os.environ.get('HOI_RERUN_MMIN', '').strip()
    rerun = bool(mmin) and M >= int(mmin)
    nstable = 0; rows = []; all_kept = True
    for Nt in campaign_ladder():
        path = _row_path(run_label(eq, Nt=Nt), scheme, group)
        if os.path.exists(path) and not rerun: r = _read_row(path); how = 'kept'
        else: r = run_one_counted(eq, scheme, Nt); save_row(r, group); how = 'rerun' if rerun else 'run'; all_kept = False
        rows.append(r)
        if verbose: print(f'  {scheme:16s} Nt={Nt:5d} err={r["err"]:.2e} ({how})', flush=True)
        if r['stable'] and not r['rejected_regime']:
            nstable += 1
            if r['err'] <= floor and nstable >= 2: break
    lp = limit_path(group, physics_label(eq), M, scheme)
    if all_kept and os.path.exists(lp):
        if verbose: print(f'  {scheme:16s} limit kept -> {os.path.basename(lp)}', flush=True)
        return
    lim = stability_limit(eq, scheme, rows); p = save_limit(lim, eq, scheme, group)
    if verbose: print(f'  {scheme:16s} dt_max={lim["dt_max"]:.4e} capped={lim["capped"]} -> {os.path.basename(p)}', flush=True)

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
