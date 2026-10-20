"""ml/validation/t7_est_compare.py — ML-2b (19 Oct): an estimator arm against its bases, from comparator rows
(results/testing/csv/rows/<group>/, written by benchmark/run.py). Reads rows only; runs nothing.

  python -m HighOrderIntegration.ml.validation.t7_est_compare [--arm SANAA5-ML-est2] [--base SANAA5-ML-v2,SANAA5-num]
        [--group T7] [--mode tol|gate3] [--out NAME.csv]

Bases (R17): the first base is the one-change ablation (SANAA5-ML-v2 for SANAA5-ML-est2; SANAA5-mlEst-v2 for the quintic
twin SANAA5-mlEst-est2); SANAA5-num is THE no-ML arm. One output row per (cell, scheme); a cell with a scheme missing names
it in 'missing' (never dropped silently); a row without a usable M / tol / Nt is listed in 'unusable' rows, not dropped.
Default bases (integrator, 20 Oct): the v2-net arm and SANAA5-num only. R17's SANAA5-ML carries the 18 Oct nets unless
HOI_NET_MAP points it at the v2 nets (comparator_launch_lines.sh); in that case its rows ARE the v2 arm: pass --base SANAA5-ML,SANAA5-num.

--mode tol (T7, adaptive; cell = (family, M, spec, tol)): nsteps (accepted), nrej, rej_rate = nrej/(nsteps+nrej), err,
err_over_tol, cost, cost1d, cost3d. The arm row carries, per base b, the raw base values (nrej__b, nsteps__b,
err_over_tol__b, cost1d__b, cost3d__b), the ratios (NaN when the base value is 0) and the ML-2b pass rule pass__b / why__b:
  1. nrej_arm <= nrej_b, strictly < where nrej_b >= 2 (counts, not ratios: 0 vs 0 passes);
  2. err/tol <= 1 where the base has err/tol <= 1; where the base missed (err/tol > 1), arm err/tol <= the base's;
  3. cost1d and cost3d ratios <= 1.05.
--mode gate3 (T0campaign, fixed steps; cell = (family, M, spec, Nt)): err and passes_per_step = nnewton/nsteps; per base,
the gate-3 form (the ML estimate moves the pass stop theta*e_prev, so it changes the accepted state): where err_b < 1e-3,
err_arm <= err_b (gate3__b / why__b), plus passes_ratio__b.
Full table only; no pooling. Output: results/testing/csv/t7_est/<group>__<arm>.csv and the .md (R7)."""
import os, sys, csv, collections, numpy as np
from ... import paths
from ...io.records import read_rows

COST_CAP, GATE3_ERR = 1.05, 1e-3

def _f(v):
    try: return float(v)
    except (TypeError, ValueError): return float('nan')

def _ratio(a, b): return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else float('nan')

def _cells(rows, want, mode):
    cell = collections.defaultdict(dict); bad = []
    for r in rows:
        s = r.get('scheme')
        if s not in want: continue
        M, x = _f(r.get('M')), _f(r.get('tol') if mode == 'tol' else (r.get('Nt') or r.get('N')))
        if not (np.isfinite(M) and np.isfinite(x) and x > 0):
            bad.append(dict(scheme=s, label=r.get('label', ''), unusable='M or ' + ('tol' if mode == 'tol' else 'Nt') + ' missing/NaN')); continue
        ns, nr, err = _f(r.get('nsteps')), _f(r.get('nrej')), _f(r.get('err'))
        v = dict(nsteps=ns, nrej=nr, err=err, cost=_f(r.get('cost')), cost1d=_f(r.get('cost1d')), cost3d=_f(r.get('cost3d')), stable=str(r.get('stable')))
        if mode == 'tol': v.update(rej_rate=nr / (ns + nr) if ns + nr > 0 else float('nan'), err_over_tol=err / x)
        else: v.update(passes_per_step=_ratio(_f(r.get('nnewton')), ns))
        cell[(str(r.get('family')), int(M), str(r.get('spec', '')), x if mode == 'tol' else int(x))][s] = v
    return cell, bad

def tol_rule(a, b):
    """(ok, why) of the T7 rule, arm values a vs base values b"""
    why = []
    if not a['nrej'] <= b['nrej']: why.append('nrej>base')
    elif b['nrej'] >= 2 and not a['nrej'] < b['nrej']: why.append('nrej not < base (base>=2)')
    if b['err_over_tol'] <= 1:
        if not a['err_over_tol'] <= 1: why.append('missed tol where base met it')
    elif not a['err_over_tol'] <= b['err_over_tol']: why.append('worse miss than base')
    for c in ('cost1d', 'cost3d'):
        q = _ratio(a[c], b[c])
        if not q <= COST_CAP: why.append(f'{c} ratio {q:.3g}')
    return not why, ';'.join(why)

def gate3_rule(a, b):
    if not (np.isfinite(b['err']) and b['err'] < GATE3_ERR): return True, 'base err >= 1e-3 (not gated)'
    return (True, '') if a['err'] <= b['err'] else (False, f"err {a['err']:.3g} > base {b['err']:.3g}")

def table(rows, arm, bases, mode='tol'):
    """rows -> (out rows, unusable rows); see module doc"""
    want = [arm] + list(bases); cell, bad = _cells(rows, want, mode); xk = 'tol' if mode == 'tol' else 'Nt'; out = []
    for key in sorted(cell, key=lambda k: (k[0], k[1], k[2], -k[3] if mode == 'tol' else k[3])):
        fam, M, spec, x = key; have = cell[key]; missing = ';'.join(s for s in want if s not in have)
        for s in want:
            if s not in have:
                if s == arm: out.append(dict(family=fam, M=M, spec=spec, **{xk: x}, scheme=arm, missing=missing))
                continue
            row = dict(family=fam, M=M, spec=spec, **{xk: x}, scheme=s, missing=missing, **have[s])
            if s == arm:
                for b in bases:
                    if b not in have: continue
                    A, B = have[s], have[b]
                    if mode == 'tol':
                        row.update({f'{k}__{b}': B[k] for k in ('nrej', 'nsteps', 'err_over_tol', 'cost1d', 'cost3d')})
                        row.update({f'nrej_ratio__{b}': _ratio(A['nrej'], B['nrej']), f'steps_ratio__{b}': _ratio(A['nsteps'], B['nsteps']),
                                    f'cost1d_ratio__{b}': _ratio(A['cost1d'], B['cost1d']), f'cost3d_ratio__{b}': _ratio(A['cost3d'], B['cost3d']),
                                    f'err_ratio__{b}': _ratio(A['err'], B['err'])})
                        ok, why = tol_rule(A, B); row[f'pass__{b}'] = ok; row[f'why__{b}'] = why
                    else:
                        row.update({f'err__{b}': B['err'], f'passes_per_step__{b}': B['passes_per_step'], f'passes_ratio__{b}': _ratio(A['passes_per_step'], B['passes_per_step'])})
                        ok, why = gate3_rule(A, B); row[f'gate3__{b}'] = ok; row[f'why__{b}'] = why
            out.append(row)
    return out, bad

def to_markdown(out, bad, group, arm, bases, mode='tol'):
    g = lambda v: '' if v is None else (f'{v:.3g}' if isinstance(v, float) else str(v))
    if mode == 'tol':
        cols = ['family', 'M', 'tol', 'scheme', 'nsteps', 'nrej', 'rej_rate', 'err', 'err_over_tol', 'cost', 'cost1d', 'cost3d']
        cols += [f'{k}__{b}' for b in bases for k in ('nrej_ratio', 'cost1d_ratio', 'cost3d_ratio', 'pass', 'why')] + ['missing']
        title = f'{group}: {arm} vs {", ".join(bases)}; one row per (family, M, tol, scheme). err_over_tol > 1 = tolerance missed.'
    else:
        cols = ['family', 'M', 'Nt', 'scheme', 'nsteps', 'err', 'passes_per_step', 'cost1d', 'cost3d']
        cols += [f'{k}__{b}' for b in bases for k in ('passes_ratio', 'gate3', 'why')] + ['missing']
        title = f'{group}: gate-3 form, {arm} vs {", ".join(bases)}; err must not be worse where the base err < 1e-3.'
    L = [title, '', '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in out: L.append('| ' + ' | '.join(g(r.get(k)) for k in cols) + ' |')
    if bad: L += ['', 'Unusable rows (not in the table):'] + [f"- {b['scheme']} {b['label']}: {b['unusable']}" for b in bad]
    return '\n'.join(L) + '\n'

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    arm = opt('--arm', 'SANAA5-ML-est2'); bases = opt('--base', 'SANAA5-ML-v2,SANAA5-num').split(',')
    mode = opt('--mode', 'tol'); group = opt('--group', 'T7' if mode == 'tol' else 'T0campaign')
    if mode not in ('tol', 'gate3'): raise SystemExit('--mode must be tol or gate3')
    rows = read_rows(paths.rows_dir(group))
    if not rows: raise SystemExit(f'no rows in {paths.rows_dir(group)} (comparator rows not produced yet)')
    out, bad = table(rows, arm, bases, mode)
    keys = list(dict.fromkeys(k for r in out for k in r))
    path = opt('--out') or f'{group}__{arm}.csv'
    if not os.path.dirname(path): path = paths.results_file('testing', path, 't7_est')
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in out: w.writerow(r)
    md = paths.results_file('testing', os.path.splitext(os.path.basename(path))[0] + '.md', 't7_est'); text = to_markdown(out, bad, group, arm, bases, mode)
    open(md, 'w', encoding='utf-8').write(text); print(text, end=''); print('wrote', path, md)
