"""benchmark/protocols.py — the FROZEN fairness rules of every benchmark row (a change needs a decision in specs/DECISIONS.md):
  * start: 'ramp' for every scheme — the first step [0, dt] as the substeps dt/16, dt/16, dt/8, dt/4, dt/2 (one-step schemes
    take them directly; SANAA builds its history with them, levels at dt, 2dt, 3dt; multistep competitors keep the EXACT
    history, a start they get for free and SANAA does not);
  * constant step dt = T/Nt after the start; the reference solution is Radau (scipy) at rtol 1e-12 on the same
    semi-discretisation; the error is the relative L2 norm of the full state at T;
  * a run is 'stable' when it finishes with a finite error <= 10; a SANAA run in which more than half of the steps were
    rejected and redone by the one-step member is flagged rejected_regime (not credited as a step of the formula);
  * the ladder: Nt = Nmin, 2 Nmin, ... until the error reaches FLOOR (after two stable points) or Nt > Nmax;
  * cost = counted f-equivalents (cost.py), never wall time, wall time recorded beside it.
Ported from bench1d/runner.py (18 Oct) with the run-label convention and one CSV per run."""
import os, time, math, json, numpy as np
from ..integrators.registry import REGISTRY
from ..integrators.linear.solvers import KrylovRational
from ..integrators.base import Counters
from ..equations.base import rel_err
from ..io.naming import run_label
from ..io.records import write_row
from .. import paths

RAMP = (1 / 16, 1 / 16, 1 / 8, 1 / 4, 1 / 2)
START = os.environ.get('HOI_START', 'ramp')
FLOOR = float(os.environ.get('HOI_FLOOR', 1e-9))
REF_RTOL = 1e-12

def run_one(equation, name, Nt, backend=KrylovRational, start=None, T=None, opts=None, record=None):
    """one constant-step run -> one row (dict). record: a list to collect training records (SANAA classes only)."""
    start = START if start is None else start
    T = equation.T if T is None else T
    kw = {} if record is None else {'record': record}
    s = REGISTRY[name](equation, backend=backend, **kw)
    if opts: s.opts.update(opts)
    dt = T / Nt
    try:
        u = s.advance(equation.u0(), dt, T, start=start)
    except Exception as e:
        u = None; s.c.nfail += 1; s.err_msg = str(e)[:80]
    err = np.inf if u is None else rel_err(u, equation.ref_at(T))
    if not np.isfinite(err) or err > 10: err = np.inf
    row = dict(label=run_label(equation, Nt=Nt), family=equation.family, equation=equation.name, n=equation.n, M=getattr(equation, 'M', equation.n),
               scheme=name, N=Nt, Nt=Nt, dt=dt, T=T, err=err, stable=bool(np.isfinite(err)), fail=getattr(s, 'err_msg', ''), **s.c.as_dict())
    row['rejected_regime'] = bool(row.get('nsubfb', 0) > 0.5 * max(row.get('nsteps', 0), 1))
    row['cost'] = s.c.cost(n=equation.n)
    row['cost3d'] = s.c.cost(n=equation.n, flops_per_f_point=Counters.FLOPS_PER_F_POINT_3D)
    ck = getattr(s, 'e_check', [])
    if ck:
        lr = np.log10([max(l, 1e-300) / max(e, 1e-300) for _, e, l in ck]); row['est_rms_log'] = float(np.sqrt(np.mean(lr ** 2))); row['est_max_log'] = float(np.abs(lr).max())
    row['params'] = json.dumps(equation.params, default=str)
    return row

def run_adaptive(equation, name, tol, backend=KrylovRational, T=None, opts=None, h0=None):
    T = equation.T if T is None else T
    s = REGISTRY[name](equation, backend=backend)
    if opts: s.opts.update(opts)
    try: u = s.advance_adaptive(equation.u0(), T, tol, h0=h0)
    except Exception as e: u = None; s.c.nfail += 1; s.err_msg = str(e)[:80]
    err = np.inf if u is None else rel_err(u, equation.ref_at(T))
    if not np.isfinite(err) or err > 10: err = np.inf
    row = dict(label=run_label(equation, tol=tol), family=equation.family, equation=equation.name, n=equation.n, M=getattr(equation, 'M', equation.n),
               scheme=name, tol=tol, N=0, Nt=0, dt=float('nan'), T=T, err=err, stable=bool(np.isfinite(err)), fail=getattr(s, 'err_msg', ''), **s.c.as_dict())
    row['cost'] = s.c.cost(n=equation.n); row['cost3d'] = s.c.cost(n=equation.n, flops_per_f_point=Counters.FLOPS_PER_F_POINT_3D)
    row['params'] = json.dumps(equation.params, default=str)
    return row

def ladder(equation, name, Nmin=4, Nmax=2 ** 15, backend=KrylovRational, verbose=True, floor=None, group=None):
    """constant-step ladder; writes one CSV per run into results/rows/<group>/ when group is given"""
    floor = FLOOR if floor is None else floor
    rows = []; N = Nmin; nstable = 0
    while N <= Nmax:
        r = run_one(equation, name, N, backend); rows.append(r)
        if group: save_row(r, group)
        if verbose: print(f"   {name:10s} Nt={N:6d} dt={r['dt']:.3e} err={r['err']:.2e} C={r['cost']:.0f} (nf {r['nf']} nJ {r['nJ']} nL {r['nL']} nS {r['nS']}) {r.get('fail','')}", flush=True)
        if r['stable'] and not r['rejected_regime']:
            nstable += 1
            if r['err'] <= floor and nstable >= 2: break
        N *= 2
    return rows

def stability_limit(equation, name, rows, backend=KrylovRational):
    """largest stable dt: the largest stable ladder point, refined by integer bisection against the next larger unstable one"""
    st = [r for r in rows if r['stable'] and not r.get('rejected_regime')]
    if not st: return dict(scheme=name, dt_max=0.0, capped=False)
    Ns = min(r['N'] for r in st)
    larger_unstable = [r['N'] for r in rows if not (r['stable'] and not r.get('rejected_regime')) and r['N'] < Ns]
    if not larger_unstable: return dict(scheme=name, dt_max=equation.T / Ns, capped=True)
    lo, hi = max(larger_unstable), Ns
    for _ in range(8):
        if hi - lo <= 1: break
        mid = (lo + hi) // 2; r = run_one(equation, name, mid, backend)
        if r['stable'] and not r['rejected_regime']: hi = mid
        else: lo = mid
    return dict(scheme=name, dt_max=equation.T / hi, capped=False)

def save_row(row, group):
    path = os.path.join(paths.results_dir(group), f"{row['label']}__{row['scheme']}.csv"); write_row(path, row); return path
