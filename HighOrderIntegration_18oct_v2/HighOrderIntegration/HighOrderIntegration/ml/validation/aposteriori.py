"""ml/validation/aposteriori.py — a-posteriori validation simulations (Sanaa R8, lane 4): every validation setting
(splits.settings('val'), its own ladder) is integrated with the ML scheme and with SANAA-5 without ML, Krylov back-end,
ramp start, constant step (the frozen protocol), and one row per (family, M, Nt) reports:
  stability    finite end state and err <= 10 (protocol rule), failed runs, steps redone by the substep fallback (nsubfb),
               rejected_regime, predictor fallbacks (npredfb, npredguard), ML switched off (nmloff), for both runs;
  accuracy     relative L2 error vs the Radau reference at T, both runs;
  ML vs no-ML  ||u_ML - u_noML|| / ||u_noML|| at the real final state T ('final', from advance) and the max over the common
               accepted step times (from the step records of both runs);
  network      estimator: |log10(e_ML / e_exact)| at EVERY ML-estimated step, e_exact = the embedded estimate the net is
               trained to predict (rhem3.py e_vec), from a second ML run with est_check = 1 (its end state is compared with the
               first run: 'diag_same_traj'); predictor: the scheme's own net re-evaluated on each accepted step's inputs,
               ||u_ML_pred - u1|| / ||u1 - u_n|| and / ||u_quintic - u1||, u1 = the accepted corrected state (the fixed
               point to the production stop rule), plus the fraction of steps that really used the net (records' uP);
  cost         counted C_5 (cost) and C_1 (cost1d), both runs (the diagnostic run's counts are not used).
Schemes are registry keys: ML = SANAA5-ML-v2 (production) or SANAA5-ML / SANAA5-ML-jaxlegacy (18 Oct nets, dry run);
no ML = SANAA5-noML (the SANAA5-ML option set, est = exact embedded estimate, pred = rational: no network anywhere).

  python -m HighOrderIntegration.ml.validation.aposteriori count
  python -m HighOrderIntegration.ml.validation.aposteriori run <index> [ML=SANAA5-ML-v2] [NOML=rHEM3] [Nts=all|4,8,...]
  python -m HighOrderIntegration.ml.validation.aposteriori table [ML=SANAA5-ML-v2]
Outputs (R7 layout): results/validation/csv/aposteriori/<ML>/<physics>__N<M>.csv (one per setting; rerun overwrites),
results/validation/{csv,md,json}/aposteriori/<ML>/aposteriori_full.{csv,md,json} (the full table, no pooling)."""
import os, sys, csv, json, math, glob, numpy as np
from ..training import splits
from ...integrators.registry import REGISTRY
from ...integrators.linear.solvers import KrylovRational
from ...equations.base import rel_err
from ...io.naming import physics_label
from ..features import pred_channels3
from ...integrators.sanaa.coefficients import QUINTIC
from ... import paths

ML_DEFAULT, NOML_DEFAULT = 'SANAA5-ML-v2', 'SANAA5-noML'
FLAGS = ('nfail', 'nsubfb', 'npredfb', 'npredguard', 'nmloff', 'nsteps')

def out_dir(ext, ml):
    # R7: results/validation/<ext>/aposteriori/<ML scheme>/ (to be routed through the shared results-layout helper when it exists)
    return os.path.join(paths.RESULTS, 'validation', ext, 'aposteriori', ml)

def _run(eq, name, Nt, opts=None):
    """one constant-step ramp run on the Krylov back-end -> (u(T) or None, integrator, accepted-step records)"""
    rec = []; s = REGISTRY[name](eq, backend=KrylovRational, record=rec)
    if opts: s.opts.update(opts)
    try: u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp')
    except Exception as e: u = None; s.c.nfail += 1; s.err_msg = str(e)[:80]
    return u, s, rec

def _err(eq, u):
    if u is None or not np.all(np.isfinite(u)): return math.inf
    e = rel_err(u, eq.ref_at(eq.T)); return e if (np.isfinite(e) and e <= 10) else math.inf

def _states(rec):
    return {round(float(r['t']) + float(r['h']), 12): r['u1'] for r in rec}

def _pred_errors(s, rec):
    """the scheme's own predictor net on each accepted step: (ratios to the increment, ratios to the quintic, used-net count)"""
    if not hasattr(s, '_ml_pred'): return [], [], 0
    net, meta = s._ml_pred; CH = meta['channels']; a, b, used = [], [], 0
    for r in rec:
        h = float(r['h']); uq, um, un, fq, fm, fn = (r[k] for k in ('uq', 'um', 'un', 'fq', 'fm', 'fn'))
        ch, sQ = pred_channels3(uq, um, un, fq, fm, fn, h, r['kappa'], float(r['dx']))
        uQ = QUINTIC[0] * uq + QUINTIC[1] * h * fq + QUINTIC[2] * um + QUINTIC[3] * h * fm + QUINTIC[4] * un + QUINTIC[5] * h * fn
        uML = uQ + sQ * net.forward(ch[CH][None, :, :])[0, 0]
        if not np.all(np.isfinite(uML)): continue
        inc = np.linalg.norm(r['u1'] - un); eq_ = np.linalg.norm(uQ - r['u1'])
        if inc > 0: a.append(float(np.linalg.norm(uML - r['u1']) / inc))
        if eq_ > 0: b.append(float(np.linalg.norm(uML - r['u1']) / eq_))
        if np.array_equal(r['uP'], uML): used += 1
    return a, b, used

def _stats(x):
    x = [v for v in x if np.isfinite(v)]
    return (float(np.median(x)), float(np.max(x)), len(x)) if x else (math.nan, math.nan, 0)

def one(eq, fam, Nt, ml, noml):
    u1, s1, r1 = _run(eq, ml, Nt)                                      # production ML run: stability, accuracy, cost, predictor
    u0, s0, r0 = _run(eq, noml, Nt)                                    # SANAA-5 without ML
    ud, sd, _ = _run(eq, ml, Nt, opts=dict(est_check=1))               # diagnostic ML run: exact estimate at every step
    row = dict(family=fam, M=int(getattr(eq, 'M', eq.n)), Nt=Nt, physics=physics_label(eq), T=float(eq.T), ml=ml, noml=noml, backend=s1.lin.name)
    for tag, u, s in (('ml', u1, s1), ('noml', u0, s0)):
        e = _err(eq, u); row[f'stable_{tag}'] = bool(np.isfinite(e)); row[f'err_{tag}'] = e
        for k in FLAGS: row[f'{k}_{tag}'] = int(getattr(s.c, k))
        row[f'rejected_regime_{tag}'] = bool(s.c.nsubfb > 0.5 * max(s.c.nsteps, 1)); row[f'fail_{tag}'] = getattr(s, 'err_msg', '')
        row[f'cost_{tag}'] = s.c.cost(n=eq.n); row[f'cost1d_{tag}'] = s.c.cost(r_heat=1.0, n=eq.n)
    ok = u1 is not None and u0 is not None and np.all(np.isfinite(u1)) and np.all(np.isfinite(u0))
    row['d_final'] = float(np.linalg.norm(u1 - u0) / np.linalg.norm(u0)) if ok else math.nan
    A, B = _states(r1), _states(r0); common = sorted(set(A) & set(B))
    d_t = [float(np.linalg.norm(A[t] - B[t]) / np.linalg.norm(B[t])) for t in common if np.all(np.isfinite(A[t])) and np.linalg.norm(B[t]) > 0]
    row['d_max_t'] = max(d_t) if d_t else math.nan; row['n_common_t'] = len(d_t)
    ck = getattr(sd, 'e_check', [])
    lg = [abs(math.log10(max(m, 1e-300) / max(e, 1e-300))) for _, e, m in ck if e > 0 and m > 0]
    row['est_rms_log'] = float(np.sqrt(np.mean(np.square(lg)))) if lg else math.nan; row['est_max_log'] = max(lg) if lg else math.nan; row['est_n'] = len(lg)
    row['diag_same_traj'] = bool(ud is not None and u1 is not None and np.array_equal(ud, u1))
    a, b, used = _pred_errors(s1, r1)
    row['pred_inc_med'], row['pred_inc_max'], row['pred_n'] = _stats(a); row['pred_vs_quintic_med'], row['pred_vs_quintic_max'], _ = _stats(b)
    row['pred_used'] = used; row['n_records'] = len(r1)
    return row

def run(index, ml=ML_DEFAULT, noml=NOML_DEFAULT, Nts=None):
    S = splits.settings('val')
    if not 0 <= index < len(S): raise SystemExit(f'index {index} out of range: {len(S)} validation settings')
    fam, kw, lad = S[index]; eq = splits.make_equation(fam, kw); rows = []
    for Nt in (Nts or lad):
        r = one(eq, fam, int(Nt), ml, noml); rows.append(r)
        print(f"{fam} M{r['M']} Nt{Nt:5d} err ml {r['err_ml']:.2e} noml {r['err_noml']:.2e} d_final {r['d_final']:.1e} est {r['est_rms_log']:.2f} pred {r['pred_inc_med']:.2e} C {r['cost_ml']:.0f}/{r['cost_noml']:.0f}", flush=True)
    d = out_dir('csv', ml); os.makedirs(d, exist_ok=True); p = os.path.join(d, f"{physics_label(eq)}__N{int(getattr(eq, 'M', eq.n))}.csv")
    with open(p, 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return p, rows

COLS = [('family', '{}'), ('M', '{}'), ('Nt', '{}'), ('stable_ml', '{}'), ('stable_noml', '{}'), ('nsubfb_ml', '{}'), ('nsubfb_noml', '{}'),
        ('npredfb_ml', '{}'), ('nmloff_ml', '{}'), ('err_ml', '{:.3e}'), ('err_noml', '{:.3e}'), ('d_final', '{:.2e}'), ('d_max_t', '{:.2e}'),
        ('est_rms_log', '{:.3f}'), ('est_max_log', '{:.3f}'), ('est_n', '{}'), ('pred_inc_med', '{:.2e}'), ('pred_inc_max', '{:.2e}'),
        ('pred_vs_quintic_med', '{:.3f}'), ('pred_used', '{}'), ('n_records', '{}'), ('cost_ml', '{:.1f}'), ('cost_noml', '{:.1f}'),
        ('cost1d_ml', '{:.1f}'), ('cost1d_noml', '{:.1f}'), ('physics', '{}')]

def _fmt(v, f):
    try: return f.format(float(v)) if f != '{}' else str(v)
    except (TypeError, ValueError): return str(v)

def table(ml=ML_DEFAULT):
    files = sorted(glob.glob(os.path.join(out_dir('csv', ml), '*__N*.csv')))
    rows = [r for p in files for r in csv.DictReader(open(p, newline=''))]
    if not rows: raise SystemExit(f'no rows under {out_dir("csv", ml)}')
    rows.sort(key=lambda r: (r['family'], int(r['M']), r['physics'], int(r['Nt'])))
    outs = {}
    for ext in ('csv', 'md', 'json'): os.makedirs(out_dir(ext, ml), exist_ok=True); outs[ext] = os.path.join(out_dir(ext, ml), f'aposteriori_full.{ext}')
    with open(outs['csv'], 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(outs['json'], 'w') as fh: json.dump(rows, fh, indent=0)
    head = [c for c, _ in COLS]
    with open(outs['md'], 'w', encoding='utf-8') as fh:
        fh.write(f"# A-posteriori validation: {rows[0]['ml']} vs {rows[0]['noml']} (no ML), back-end {rows[0]['backend']}, every validation setting x Nt\n\n"
                 'err = rel L2 vs Radau at T; d_final = ||u_ML(T) - u_noML(T)|| / ||u_noML(T)|| at the real final state; d_max_t = max of the same over the '
                 'common accepted step times; est = |log10(e_ML / e_exact)| over every ML-estimated step (est_check = 1 diagnostic run); pred_inc = '
                 '||u_pred,ML - u1|| / ||u1 - u_n||, pred_vs_quintic = ||u_pred,ML - u1|| / ||u_quintic - u1||, u1 = accepted corrected state; '
                 'cost = C_5, cost1d = C_1 (counted). No pooling: one line per (setting, Nt).\n\n')
        fh.write('| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n')
        for r in rows: fh.write('| ' + ' | '.join(_fmt(r[c], f) for c, f in COLS) + ' |\n')
    return outs

def main(argv):
    kv = dict(a.split('=', 1) for a in argv[1:] if '=' in a); pos = [a for a in argv[1:] if '=' not in a]
    ml, noml = kv.get('ML', ML_DEFAULT), kv.get('NOML', NOML_DEFAULT)
    for s in (ml, noml):
        if s not in REGISTRY: raise SystemExit(f'unknown scheme {s!r}')
    if argv[0] == 'count': print(len(splits.settings('val')))
    elif argv[0] == 'run':
        Nts = None if kv.get('Nts', 'all') == 'all' else [int(x) for x in kv['Nts'].split(',')]
        print(run(int(pos[0]), ml, noml, Nts)[0])
    elif argv[0] == 'table': print(table(ml))
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
