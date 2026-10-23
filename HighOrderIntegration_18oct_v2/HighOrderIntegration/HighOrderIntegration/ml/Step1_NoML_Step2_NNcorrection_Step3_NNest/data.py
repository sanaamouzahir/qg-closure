"""data.py — THE data lane of this generation: one generating run per (setting, rung) writes everything the nets of steps 2 and 3
need, now or later. Nothing is regenerated afterwards.

The generating run: the reference scheme `rHEM3` with the base options (BASE_OPTS: picard_rate 0.9, stop_bound 'exact'),
banded back-end, ramp start, constant step h = T/N_t from t = 0 to T, EVERY step's correction loop run to
|delta| <= 1e-12 (1 + |u|) (`pass_tight`), so the recorded u* is the step's fixed point and the state handed to the next step
carries the accumulated error of the simulation. With `net=<name>` the same run has that N_2 inside the pass loop (the
iterates are the net-corrected ones, the target keeps its definition) and writes to the split '<split>_loop'.

Written per run, in data/<split>/<family>/<run_label>/ :
  passes.npz        one row per correction pass (PASS_KEYS): t, k, u^(k), dup (Picard increment), dup_prev, rate (q: carried on
                    pass 0, secant after), delta (the applied update), corr (the net's correction, zeros without a net), scale (s),
                    bound (the stop bound B_k), thr (theta e_prev), refreshed (L refreshes so far in the step), t_pass (wall s),
                    h, t_step, ustar (u*), un, kappa (at the iterate), dx, npass, e_prev (the step's stop-rule estimate),
                    vel (|a(x, t_{n+1})|, zeros without a prescribed velocity), crate_start (the carried rate at step start)
  records.npz       one row per formula step (RECORD_KEYS of the step lane): un, um, uq, fn, fm, fq, uP, u1, alpha, e_sharp,
                    e_bound, kappa, upp, dx, h, t, ncorr, Jf1 — the estimator's (N_3) data, also N_1's if ever revived
  trace.npz         the pass trace of the stop rule: (t, it, mode, rate, nd, thr, refreshed) per pass incl. sub-step fallbacks
  meta.json         setting, M, N_t, T, options, counters, measured weights, wall, code hash, the loop net's manifest (if any),
                    finished flag, record counts
Rejected steps (sub-step fallback: the formula's Picard loop does not contract at that h) produce no pass/step records — the
run keeps going with the one-step member, the trace shows it, meta counts it (nsubfb).

  python -m HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.data generate <split> [--M 512,1024,2048] [--families F3,F4] [--net passnet5w] [--workers W] [--tight 1e-12] [--limit K]
  python -m ... data count <split>
CLI: --M defaults to 512,1024,2048 and any M < 512 is refused (Sanaa, 21 Oct); generate() itself still takes any M (tests).
Resumable: a run whose folder holds meta.json with finished=true is skipped.  Loaders: load_passes, load_steps, equations."""
import os, sys, json, time, hashlib, numpy as np
from ... import paths
from ...integrators.registry import REGISTRY
from ...integrators.sanaa.rhem3 import DATA_GEN_RULES_V as _DATA_RULES     # data generation keeps the legacy rules (rhem3.py)
from ...integrators.linear.banded import Banded
from ...io.naming import run_label
from ...io.records import write_records
from ..training import splits

BASE_OPTS = dict(picard_rate=0.9, stop_bound='exact')
PASS_KEYS = ('t', 'k', 'u', 'dup', 'dup_prev', 'rate', 'delta', 'corr', 'scale', 'bound', 'thr', 'refreshed', 't_pass',
             'h', 't_step', 'ustar', 'un', 'kappa', 'dx', 'npass', 'e_prev', 'vel', 'crate_start', 'q_in')
OPTIONAL_PASS_KEYS = ('q_in',)    # q_in: the q actually fed to the net at that pass (rhem3, R7 / R3a); NaN-filled when the scheme does not record it
RECORD_KEYS = ('h', 't', 'un', 'um', 'uq', 'fn', 'fm', 'fq', 'uP', 'u1', 'alpha', 'e_sharp', 'e_bound', 'kappa', 'upp', 'dx', 'ncorr', 'Jf1')
TRACE_KEYS = ('t', 'it', 'mode', 'rate', 'nd', 'thr', 'refreshed')

def code_hash():
    """sha1 of the scheme and of this lane (so a record can be traced to the code that wrote it)"""
    here = os.path.dirname(__file__); files = [os.path.join(here, '..', '..', 'integrators', 'sanaa', 'rhem3.py'), os.path.join(here, '..', '..', 'integrators', 'sanaa', 'rhem2.py'), __file__]
    h = hashlib.sha1()
    for f in files: h.update(open(f, 'rb').read())
    return h.hexdigest()[:12]

def settings_for(split, Ms=None, families=None):
    """the (family, kwargs, ladder) list of a split restricted to resolutions Ms and families; a resolution the grid does not
    hold (e.g. 2048) is served by the M=512 parameter sets at that M. '<split>_loop' uses the base split's settings."""
    base = split[:-5] if split.endswith('_loop') else split
    S = splits.settings(base); have = {kw['M'] for _, kw, _ in S}
    out = []
    for M in (Ms or sorted(have)):
        if M in have: out += [(f, kw, l) for f, kw, l in S if kw['M'] == M]
        else: out += [(f, {**kw, 'M': M}, l) for f, kw, l in S if kw['M'] == 512]
    return [(f, kw, l) for f, kw, l in out if (not families or f in families) and not (l and l[0] == 'tol')]

def _complete(recs, keys):
    """the pass records that carry every key (a pass that raised inside the scheme leaves a partial record; R3b guard: such
    records are dropped and counted instead of crashing the stacking)"""
    ok = [r for r in recs if all(k in r for k in keys if k not in OPTIONAL_PASS_KEYS)]
    return ok, len(recs) - len(ok)

def _stack(recs, keys):
    out = {}
    for k in keys:
        vals = [r.get(k, np.nan) if k in OPTIONAL_PASS_KEYS else r[k] for r in recs]
        if k in OPTIONAL_PASS_KEYS: vals = [np.nan if v is None else v for v in vals]
        if k == 'dup_prev': vals = [np.zeros_like(r['dup']) if v is None else v for r, v in zip(recs, vals)]
        out[k] = np.stack([np.asarray(v) for v in vals])
    return out

def generate_setting(family, kw, ladder, split, tight=1e-12, net=None, verbose=True):
    """one setting, every rung of its ladder -> the four files per run; returns the run directories"""
    eq = splits.make_equation(family, kw); out = []; split_out = split if net is None or split.endswith('_loop') else split + '_loop'
    net_meta = None
    if net is not None:
        mp = os.path.join(os.path.dirname(paths.model_path(net)), 'manifest.json')
        net_meta = json.load(open(mp)) if os.path.exists(mp) else {'name': net}
    for Nt in ladder:
        label = run_label(eq, Nt=Nt); d = os.path.join(paths.data_dir(split_out, family), label); mp = os.path.join(d, 'meta.json')
        if os.path.exists(mp) and json.load(open(mp)).get('finished'): out.append(d); continue
        prec, rec, trace = [], [], []
        s = REGISTRY['rHEM3'](eq, backend=Banded, record=rec, rules_v=_DATA_RULES, **({'pass_net': net} if net else {}))
        s.opts.update(BASE_OPTS, record_passes=prec, pass_tight=tight, pass_trace=trace); dt = eq.T / Nt; t0 = time.time()
        try: u = s.advance(eq.u0(), dt, eq.T, start='ramp'); err_msg = ''
        except Exception as e: u = None; err_msg = str(e)[:120]
        ok = u is not None and np.all(np.isfinite(u))
        os.makedirs(d, exist_ok=True)
        prec, n_incomplete = _complete(prec, PASS_KEYS) if ok else (prec, 0)
        if ok and prec: np.savez_compressed(os.path.join(d, 'passes.npz'), **_stack(prec, PASS_KEYS))
        srecs = [{k: r[k] for k in RECORD_KEYS if k in r} for r in rec] if ok else []
        meta = dict(label=label, split=split_out, family=family, equation=eq.name, params=eq.params, kwargs=kw, M=getattr(eq, 'M', eq.n), n=eq.n, Nt=Nt, dt=dt, T=eq.T,
                    scheme='rHEM3', backend='Banded', opts=dict(BASE_OPTS, pass_tight=tight, pass_net=net), theta_gen=s.opts.get('E1', 0.1), finished=bool(ok), fail=err_msg,
                    n_pass_records=len(prec) if ok else 0, n_pass_incomplete=n_incomplete, n_pass_incomplete_scheme=getattr(s, 'n_pass_incomplete', 0), n_step_records=len(srecs), counters=s.c.as_dict(), measured=s.c.measured_weights(), wall=time.time() - t0,
                    code_hash=code_hash(), loop_net=net_meta, record_fields=dict(kind=family, N=Nt, label=label))
        write_records(d, srecs, meta)                                                         # records.npz + meta.json
        if trace:
            tr = np.array([(a, b, 0 if c == 'picard' else 1, e, f, g, r) for a, b, c, e, f, g, r in trace], dtype=float)
            np.savez_compressed(os.path.join(d, 'trace.npz'), **{k: tr[:, i] for i, k in enumerate(TRACE_KEYS)})
        out.append(d)
        if verbose: print(f"  {label}: {len(prec) if ok else 0} pass / {len(srecs)} step records, {s.c.nsubfb} sub-step fallbacks{'' if ok else ' (FAILED: ' + err_msg + ')'} ({time.time() - t0:.0f}s)", flush=True)
    return out

def generate(split, Ms=None, families=None, net=None, workers=1, tight=1e-12, limit=None, verbose=True):
    """every setting of the split at the resolutions Ms (default: all the grid holds), base run or with `net` in the loop"""
    S = settings_for(split, Ms, families)
    if limit: S = S[:limit]
    if verbose: print(f"{split}{'_loop (' + net + ')' if net else ''}: {len(S)} settings, M = {sorted({kw['M'] for _, kw, _ in S})}", flush=True)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool: pool.starmap(generate_setting, [(f, kw, l, split, tight, net, verbose) for f, kw, l in S])
    else:
        for f, kw, l in S: generate_setting(f, kw, l, split, tight, net, verbose)

def _runs(split, families=None, Ms=None):
    base = paths.data_dir(split)
    if not os.path.isdir(base): return
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        for lab in sorted(os.listdir(os.path.join(base, fam))):
            d = os.path.join(base, fam, lab); mp = os.path.join(d, 'meta.json')
            if not os.path.exists(mp): continue
            m = json.load(open(mp))
            if Ms and m.get('M') not in Ms: continue
            yield fam, lab, d, m

def load_passes(splits_csv, families=None, Ms=None, per_run=None, kmax=None, seed=0):
    """pass records of the splits (comma-separated) as a list of dicts (PASS_KEYS + family, label, M); dup_prev is None on
    pass 0. per_run: at most that many records per run, a seeded random subset among the passes k <= kmax (the M=512 grid holds
    ~10^6 records). Rows are copied (a row view would keep each run's whole array alive)."""
    rng = np.random.default_rng(seed); recs = []
    for sp in splits_csv.split(','):
        for fam, lab, d, m in _runs(sp.strip(), families, Ms) or []:
            p = os.path.join(d, 'passes.npz')
            if not os.path.exists(p): continue
            z = np.load(p); arrs = {k: z[k] for k in z.keys()}; n = arrs['u'].shape[0]
            idx = np.arange(n) if kmax is None else np.nonzero(arrs['k'] <= kmax)[0]
            if per_run is not None and len(idx) > per_run: idx = np.sort(rng.choice(idx, per_run, replace=False))
            for i in idx:
                r = {k: np.array(arrs[k][i]) for k in arrs}; r['dup_prev'] = None if int(r['k']) == 0 else r['dup_prev']
                r.update(family=fam, label=lab, M=m['M']); recs.append(r)
    return recs

def load_steps(splits_csv, families=None, Ms=None, per_run=None, seed=0):
    """[(equation, [step records])] per run of the splits; per_run subsamples the steps of a run (seeded)"""
    out = []
    for sp in splits_csv.split(','):
        for fam, lab, d, m in _runs(sp.strip(), families, Ms) or []:
            if not os.path.exists(os.path.join(d, 'records.npz')): continue
            recs, meta = _read_steps(d, per_run, seed); out.append((splits.make_equation(m['family'], m['kwargs']), recs))
    return out

def _read_steps(d, per_run=None, seed=0):
    """(step records, meta) of one run: io.records.read_records' content (one dict per step, plus meta['record_fields']), with
    per_run = at most that many steps, a seeded random subset (default_rng(seed) per run, as the call read_records(d, per_run,
    seed) passed the seed per run), kept in step order; rows copied (no view keeps the run's arrays alive); each array loaded once"""
    with np.load(os.path.join(d, 'records.npz')) as z: arrs = {k: z[k] for k in z.keys()}
    meta = json.load(open(os.path.join(d, 'meta.json')))
    n = arrs[next(iter(arrs))].shape[0] if arrs else 0; idx = np.arange(n)
    if per_run is not None and n > per_run: idx = np.sort(np.random.default_rng(seed).choice(n, per_run, replace=False))
    extra = dict(meta.get('record_fields', {})); recs = []
    for i in idx:
        r = {k: np.array(arrs[k][i]) for k in arrs}; r.update(extra); recs.append(r)
    return recs, meta

def equations(splits_csv, families=None):
    """{run label: equation} for the runs of the splits (from meta.json)"""
    eqs = {}
    for sp in splits_csv.split(','):
        for fam, lab, d, m in _runs(sp.strip(), families) or []: eqs[lab] = splits.make_equation(m['family'], m['kwargs'])
    return eqs

def count(split):
    n = dict(runs=0, finished=0, pass_records=0, step_records=0, fallback_steps=0)
    for fam, lab, d, m in _runs(split) or []:
        n['runs'] += 1; n['finished'] += int(bool(m.get('finished'))); n['pass_records'] += m.get('n_pass_records', 0); n['step_records'] += m.get('n_step_records', 0); n['fallback_steps'] += m.get('counters', {}).get('nsubfb', 0)
    return n

if __name__ == '__main__':
    a = sys.argv[1:]; cmd, split = a[0], a[1]; opt = lambda k, d, f=str: f(a[a.index(k) + 1]) if k in a else d
    if cmd == 'generate':
        Ms = [int(x) for x in opt('--M', '512,1024,2048').split(',')]; fam = opt('--families', None)
        if min(Ms) < 512: raise SystemExit(f'data generate: M = {[m for m in Ms if m < 512]} refused: v3 data is M >= 512 only (Sanaa, 21 Oct)')
        generate(split, Ms, fam.split(',') if fam else None, net=opt('--net', None), workers=opt('--workers', 1, int), tight=opt('--tight', 1e-12, float), limit=opt('--limit', None, int))
    elif cmd == 'count': print(count(split))
