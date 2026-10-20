"""benchmark/protocols.py — the FROZEN fairness rules of every benchmark row (a change needs a decision in specs/DECISIONS.md):
  * start: 'ramp' for every scheme — the first step [0, dt] as the substeps dt/16, dt/16, dt/8, dt/4, dt/2 (one-step schemes
    take them directly; SANAA builds its history with them, levels at dt, 2dt, 3dt; multistep competitors keep the EXACT
    history, a start they get for free and SANAA does not);
  * constant step dt = T/Nt after the start; the reference solution is Radau (scipy) at rtol 1e-12 on the same
    semi-discretisation; the error is the relative L2 norm of the full state at T;
  * a run is 'stable' when it finishes with a finite error <= 10; a SANAA run in which more than half of the steps were
    rejected and redone by the one-step member is flagged rejected_regime (not credited as a step of the formula);
  * the ladder: Nt = Nmin, 2 Nmin, ... until the error reaches FLOOR (after two stable points) or Nt > Nmax;
  * cost = counted f-equivalents (cost.py), never wall time, wall time recorded beside it;
  * (18 Oct 18:55) every row carries BOTH currencies: `cost` (solve = 5 f, the 3-D price) and `cost1d` (solve = 1 f,
    the 1-D price), the stiffness number `sigma` = max_t 4 kappa_max / dx^2 of the run (from the reference solution),
    and `spec`, the equation spec string that rebuilds the equation (benchmark/run.py parse_spec);
  * the linear back-end is Banded by default (direct cyclic-banded solves, O(M bw^2) per solve; L and the banded Jacobian in
    operator form); HOI_BACKEND=krylov restores the dense KrylovRational back-end (dense L / J, the 673d8444 arithmetic);
    the two agree under rule R15 (errors to round-off, counts identical or one flipped step decision, listed);
  * R13 rows also carry q_loc / dt_cap (convective contraction envelope, F3/F4/F6), reason (why a rung is unstable or
    rejected; unstable rungs are kept as rows) and the reference provenance (ref_kind, ref_path, ref_rtol, ref_atol).
  * (Sanaa ruling 2026-10-20, option A) F3 sindecay n = 0 is no exception: its ERROR reference is the same semi-discrete
    Radau (rtol 1e-12, atol 1e-13; time error only), so the ladder stop sees the Radau-based error. The exact Cole-Hopf
    series (BurgersConduction1D.cole_hopf) is kept as a recorded extra on those rows only: err_coleHopf (the run's error
    against the series) and ref_coleHopf_dist (||Radau(T) - CH(T)|| / ||CH(T)||, the spatial error). Every other row is unchanged.
Ported from bench1d/runner.py (18 Oct) with the run-label convention and one CSV per run."""
import os, time, math, json, inspect, numpy as np
from ..integrators.registry import REGISTRY
from ..integrators.linear.solvers import KrylovRational
from ..integrators.linear.banded import Banded
from ..integrators.base import Counters
from ..equations.base import rel_err, Equation
from ..io.naming import run_label
from ..io.records import write_row
from .. import paths
from .cost import PRICES, START_KEY, reprice

RAMP = (1 / 16, 1 / 16, 1 / 8, 1 / 4, 1 / 2)
START = os.environ.get('HOI_START', 'ramp')
BACKEND = {'banded': Banded, 'krylov': KrylovRational}[os.environ.get('HOI_BACKEND', 'banded')]
FLOOR = float(os.environ.get('HOI_FLOOR', 1e-9))
REF_RTOL = 1e-12

def has_cole_hopf(equation):
    """F3 sindecay with n = 0: the exact Cole-Hopf series exists (recorded extra only; Sanaa ruling 2026-10-20, option A)"""
    return (getattr(equation, 'family', None) == 'F3' and getattr(equation, 'case', None) == 'sindecay'
            and float(getattr(equation, 'n_exp', 1.0)) == 0.0)

def error_ref(equation, T):
    """the ERROR reference of a benchmark row at T: the semi-discrete Radau (Equation.reference, rtol 1e-12; the cache that
    refcache.prepare installs) for the Cole-Hopf settings, whose own ref_at returns the series; equation.ref_at elsewhere (unchanged)"""
    return Equation.ref_at(equation, T) if has_cole_hopf(equation) else equation.ref_at(T)

def cole_hopf_fields(equation, u, T):
    """the recorded Cole-Hopf extras of a row: {} unless has_cole_hopf; err_coleHopf (inf when the run failed, as err),
    ref_coleHopf_dist = ||Radau(T) - CH(T)|| / ||CH(T)||"""
    if not has_cole_hopf(equation): return {}
    ch = equation.cole_hopf(T)
    e = np.inf if u is None else rel_err(u, ch)
    if not np.isfinite(e) or e > 10: e = np.inf
    return dict(err_coleHopf=float(e), ref_coleHopf_dist=float(rel_err(error_ref(equation, T), ch)))

def run_one(equation, name, Nt, backend=None, start=None, T=None, opts=None, record=None):
    """one constant-step run -> one row (dict). record: a list to collect training records (SANAA classes only)."""
    start = START if start is None else start; backend = BACKEND if backend is None else backend
    T = equation.T if T is None else T
    kw = {} if record is None else {'record': record}
    s = REGISTRY[name](equation, backend=backend, **kw)
    if opts: s.opts.update(opts)
    dt = T / Nt
    try:
        u = s.advance(equation.u0(), dt, T, start=start)
    except Exception as e:
        u = None; s.c.nfail += 1; s.err_msg = str(e)[:80]
    err = np.inf if u is None else rel_err(u, error_ref(equation, T))
    if not np.isfinite(err) or err > 10: err = np.inf
    row = dict(label=run_label(equation, Nt=Nt), family=equation.family, equation=equation.name, n=equation.n, M=getattr(equation, 'M', equation.n),
               scheme=name, N=Nt, Nt=Nt, dt=dt, T=T, err=err, stable=bool(np.isfinite(err)), fail=getattr(s, 'err_msg', ''), **s.c.as_dict())
    row['rejected_regime'] = bool(row.get('nsubfb', 0) > 0.5 * max(row.get('nsteps', 0), 1))
    row.update(envelope_fields(equation, dt)); row['reason'] = unstable_reason(row)       # unstable rungs are KEPT as rows (R13)
    row.update(ref_provenance(equation)); row.update(cole_hopf_fields(equation, u, T))
    for key, price in PRICES.items(): row[key] = reprice(row, price)     # the currencies, from the row's own measured counters
    row.update(start_fields(s.c, equation.n))
    row['sigma'] = stiffness_number(equation, T); row['spec'] = equation_spec(equation); row['backend'] = s.lin.name
    ck = getattr(s, 'e_check', [])
    if ck:
        lr = np.log10([max(l, 1e-300) / max(e, 1e-300) for _, e, l in ck]); row['est_rms_log'] = float(np.sqrt(np.mean(lr ** 2))); row['est_max_log'] = float(np.abs(lr).max())
    row['params'] = json.dumps(equation.params, default=str)
    return row

def envelope_fields(equation, h):
    """q_loc (the contraction factor of SANAA-5's corrections from the reference, benchmark/envelope.py) and dt_cap (the step
    with q_loc = 1) for F3/F4/F6 with diff2 + upw5; None elsewhere (R13 additions, 19 Oct night)"""
    from . import envelope
    if not envelope.applies(equation): return dict(q_loc=None, dt_cap=None)
    return dict(q_loc=envelope.q_loc(equation, h), dt_cap=envelope.dt_cap(equation))

def unstable_reason(row):
    """why a rung is not a usable stable point ('' when it is): the failure message, else the error test, else the rejected
    regime; q_loc >= 1 is appended (convection outside the contraction envelope)"""
    why = []
    if not row['stable']: why.append(row.get('fail') or 'non-finite final state or error > 10')
    if row.get('rejected_regime'): why.append(f"rejected regime: {row.get('nsubfb')} of {row.get('nsteps')} steps redone")
    if why and row.get('q_loc') is not None and row['q_loc'] >= 1.0: why.append(f"q_loc = {row['q_loc']:.3g} >= 1 (outside the contraction envelope)")
    return '; '.join(why)

def ref_provenance(equation):
    """where the reference of this row comes from (R13 / comparator plan item 6): kind, path, tolerance. Radau for every
    setting, F3 sindecay n = 0 included (Sanaa ruling 2026-10-20, option A; the Cole-Hopf series is cole_hopf_fields)"""
    src = getattr(equation, '_ref_source', '')
    return dict(ref_kind='radau', ref_path=src or 'computed in-run (equations/base.py Equation.reference)', ref_rtol=REF_RTOL, ref_atol=1e-13)

def start_fields(c, n):
    """the start's measured counters (nf_start .. nMAC_start, Counters.start_counts at the end of the start) and its cost in
    every currency = reprice of them (START_KEY). A run that failed before its start ended has no start counters: the
    start costs are nan (measured unknown, never a default) and steady_rows drops the row (merge rule, 19 Oct)."""
    sc = getattr(c, 'start_counts', None); out = {}
    if sc is None: return {k: float('nan') for k in START_KEY.values()}
    for k, v in sc.items(): out[k + '_start'] = v
    srow = dict(out, n=n, w_ft=c.w_ft, **c.measured_weights())      # the run's measured w_phi, w_NN (R13) price the start too
    for key, price in PRICES.items(): out[START_KEY[key]] = reprice(srow, price, suffix='_start')
    return out

def run_adaptive(equation, name, tol, backend=None, T=None, opts=None, h0=None):
    T = equation.T if T is None else T; backend = BACKEND if backend is None else backend
    s = REGISTRY[name](equation, backend=backend)
    if opts: s.opts.update(opts)
    try: u = s.advance_adaptive(equation.u0(), T, tol, h0=h0)
    except Exception as e: u = None; s.c.nfail += 1; s.err_msg = str(e)[:80]
    err = np.inf if u is None else rel_err(u, error_ref(equation, T))
    if not np.isfinite(err) or err > 10: err = np.inf
    row = dict(label=run_label(equation, tol=tol), family=equation.family, equation=equation.name, n=equation.n, M=getattr(equation, 'M', equation.n),
               scheme=name, tol=tol, N=0, Nt=0, dt=float('nan'), T=T, err=err, stable=bool(np.isfinite(err)), fail=getattr(s, 'err_msg', ''), **s.c.as_dict())
    for key, price in PRICES.items(): row[key] = reprice(row, price)
    row['sigma'] = stiffness_number(equation, T); row['spec'] = equation_spec(equation); row['backend'] = s.lin.name
    row['reason'] = unstable_reason(row); row.update(ref_provenance(equation)); row.update(cole_hopf_fields(equation, u, T))
    row['params'] = json.dumps(equation.params, default=str)
    return row

def stiffness_number(equation, T=None, nsample=65):
    """sigma = max_t 4 kappa_max(t) / dx^2: the magnitude of the largest eigenvalue of the conduction operator over the run
    (Gershgorin on the tridiagonal rows of the 2nd-order stencil gives spec(L) in [-4 kappa_max/dx^2, 0]); sampled on the
    cached reference solution. None when the equation has no diffusivity or no dx (scalar tests, acoustics): sigma is then
    undefined, never guessed."""
    diff = getattr(equation, 'diffusivity', None)
    if not hasattr(equation, 'dx') or diff is None: return None
    T = equation.T if T is None else T
    kmax = max(float(np.max(np.real(diff(equation.ref_at(t))))) for t in np.linspace(0.0, T, nsample))
    return 4.0 * kmax / equation.dx ** 2

_ATTR = {'kappa0': 'k0', 'n_exp': 'n_exp', 'Lvar': 'Lvar', 'M': 'M'}
def equation_spec(equation):
    """'F1:M=128,S=50,...' — every constructor argument of the family class read back from the instance (benchmark/run.py
    parse_spec rebuilds the identical equation; figures.py needs it for the reference solution and sigma)."""
    parts = []; seen = set()
    for cls in type(equation).__mro__:                       # the subclass's own arguments first, then what it passes on through **kw
        if '__init__' not in cls.__dict__: continue
        for name in list(inspect.signature(cls.__init__).parameters)[1:]:
            if name in ('kw', 'kwargs') or name in seen: continue
            attr = _ATTR.get(name, name)
            if not hasattr(equation, attr): continue
            seen.add(name); v = getattr(equation, attr); parts.append(f'{name}={v}')
    return f'{equation.family}:' + ','.join(parts)

def ladder(equation, name, Nmin=4, Nmax=2 ** 15, backend=None, verbose=True, floor=None, group=None, limits=True):
    """constant-step ladder; writes one CSV per run into results/testing/csv/rows/<group>/ when group is given, and (limits=True) the
    bisection result of stability_limit to results/testing/json/limits/<group>/<physics>__N<M>__<scheme>.json (read by figures.fig_D)"""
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
    if group and limits: save_limit(stability_limit(equation, name, rows, backend), equation, name, group)
    return rows

def save_limit(lim, equation, name, group):
    from ..io.naming import physics_label
    d = paths.results_dir('testing', 'json', 'limits', group); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{physics_label(equation)}__N{getattr(equation, 'M', equation.n)}__{name}.json")
    json.dump(dict(lim, label=equation.label(), scheme=name), open(path, 'w')); return path

def stability_limit(equation, name, rows, backend=None):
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
    path = os.path.join(paths.rows_dir(group), f"{row['label']}__{row['scheme']}.csv"); write_row(path, row); return path
