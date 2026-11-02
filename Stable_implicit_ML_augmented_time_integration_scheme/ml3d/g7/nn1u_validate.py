"""ml3d/g7/nn1u_validate.py -- the tables of the 3-D u0-direct NN1 (plan experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md
sections 9.5, 9.6; rulings 30 Oct, section 10).  Every table is per (split, case, Delta-t rung, q band, after_fallback),
never pooled-only; the q >= 1 band is listed FIRST (Sanaa 30 Oct: at q > 1 there is no reason u_R is a good start -- that
regime is the point of NN1).  q band = the stored per-step q_geo, bands [0, 0.4), [0.4, 1), [1, inf) (q_geo None -> lowest
band, counted).  Reports only: nothing here is a gate except 'finite' (a NaN rho is counted, never dropped).

  feas     from the base-lane records, BEFORE any training: rho of u_n, u_Q, u_H and of the flat mean m (rho_m = the form-A
           g = 0 start) against u*, all over |u_R - u*|_w (rho_R = 1); the needed relative accuracy of each output form,
           r_abs = |u_R - u*|_w / |u* - m|_w and r_inc = |u_R - u*|_w / |u* - u_n|_w; no-root and truth-floor counts; the
           static start costs (E^-1 actions, vector ops, net MAC).
  apriori  a model on the records of the lanes: rho = |u0 - u*|_w / |u_R - u*|_w per record (nn1u.rho on u0 = nn1u.start
           of the net output: an independent path from the trainer's SW / DEN), with the reference rhos beside it.
  online   two lanes over the same cells (the base lane = no nets vs an in-loop lane = NN1 in the loop), from the scheme's
           own step records (steps.json.gz): per step the E^-1 actions, f, Jf, L-forms, passes (all attempts), wall
           (wall_s; the NN1 feature build is excluded via rec['nn1u']['feat_wall'] and reported apart), sub-step
           fallbacks, retries (b), rate fallbacks to u_R, guard fallbacks, lazy u_R actions, NN1 starts (a) and first-step
           overrides; the step's q band is the BASE run's q_geo at the same step index (the band is fixed from the base
           run, plan 9.1).  Accepted-state check from the in-loop records: nk_vs_accepted, basin_other.  Verdict per cell
           and band: cheaper (mean E^-1 actions per step lower) with no more fallbacks and no worse accepted error.
  python -B -m ml3d.g7.nn1u_validate feas --root DATA --select SEL.json --out F
  python -B -m ml3d.g7.nn1u_validate apriori --root DATA --select SEL.json --model DIR --lanes base[,loop] --out F
  python -B -m ml3d.g7.nn1u_validate online --root DATA --select SEL.json --lane loop|val [--splits train,val] --out F
(F = a path without extension: F.json + F.md are written)"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d import nn1u as N1U  # noqa: E402
from ml3d.g7 import nn1u_data as UD  # noqa: E402

BAND_ORDER = (2, 1, 0)                   # q >= 1 first


def _nrm(a, w):
    from ml3d import nn12 as N12
    return float(N12.wnorm(np.asarray(a, np.float64), None if w is None else np.asarray(w), np))


def _q(vals, p):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return float(np.percentile(v, p)) if v else float('nan')


def _key(r):
    return (r['split'], r['case'], r['label'], float(r['run_dt']), N1U.band_of(r.get('q_geo')), int(r.get('after_fallback', 0)))


def _sortkey(k):
    return (BAND_ORDER.index(k[4]), k[0], k[1], k[2], k[5])


def _write(out, obj, md_lines):
    from ml3d.g7 import data as D
    D._wjson(out + '.json', obj)
    with open(out + '.md', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(md_lines) + '\n')


def _cells(select_path, split):
    return UD.selected_cells(UD.load_selection(select_path), split)


# ------------------------------------------------------------------------------------------------ feasibility
def ref_rhos(r):
    """per record: the reference starts against u* over |u_R - u*|_w and the needed accuracies (NaN when undefined)"""
    from ml3d.features3d import hermite_u
    w = r.get('w')
    us, uR, un, um = r['ustar'], r['uR'], r['un'], r['um']
    den = _nrm(uR - us, w)
    m, _ = N1U.abs_units(un, w, np)
    mb = m[:, None, None, None] * np.ones_like(un)
    uH = hermite_u(un, um, r['fn'], r['fm'], float(r['h']))

    def rr(x):
        v = _nrm(x - us, w)
        return v / den if den > 0 and math.isfinite(den) else float('nan')
    dm, dn = _nrm(us - mb, w), _nrm(us - un, w)
    return dict(rho_n=rr(un), rho_Q=rr(r['uQ']), rho_H=rr(uH), rho_m=rr(mb), uR_err=den,
                r_abs=den / dm if dm > 0 else float('nan'), r_inc=den / dn if dn > 0 else float('nan'),
                truth_floor=int(den <= 1e-12 * (1.0 + _nrm(us, w))))


def start_costs(macs_by_arm=None, cells=64 ** 3):
    """the static cost of each start (from the code: rhem3.py:1178-1189, :1196-1200, :1501-1505; ml3d/nn1u.py)"""
    rows = [dict(start='u_R', E_inv_actions=1, vector_ops='4 N-vector combos + Horner', net_MAC=0),
            dict(start='u_Q', E_inv_actions=0, vector_ops='5 axpy + 1 scale', net_MAC=0),
            dict(start='u_H', E_inv_actions=0, vector_ops='3 axpy + 1 scale', net_MAC=0),
            dict(start='u_n', E_inv_actions=0, vector_ops='none', net_MAC=0)]
    for arm, mpp in sorted((macs_by_arm or {}).items()):
        rows.append(dict(start='NN1 %s' % arm, E_inv_actions=(1 if N1U.needs_uR(arm) else 0),
                         vector_ops=('feature build (excluded) + 1 axpy' if N1U.needs_uR(arm) else
                                     'feature build (excluded) + 1 axpy + the u_R right-hand side that rhem3 still builds '
                                     '(setup L(u_n), 4 N-vectors, Horner sums; no solve; removable only by a rhem3 change)'),
                         net_MAC=int(mpp) * cells,
                         note='+ 1 lazy E^-1 action (+ 1 L re-form after a failed attempt) when the guard / non-finite / '
                              'rate fallback fires'))
    return rows


def feas(root, select_path, splits=('train', 'val')):
    from ml3d import models3d as M3
    groups, rows = {}, []
    for sp in splits:
        for r in UD.iter_records(root, ['base'], sp, _cells(select_path, sp)):
            k = _key(r)
            g = groups.setdefault(k, dict(n=0, no_root=0, q_none=0, recs=[]))
            g['n'] += 1
            g['q_none'] += int(not _fin(r.get('q_geo')))
            if 'ustar' not in r:
                g['no_root'] += 1
                continue
            g['recs'].append(ref_rhos(r))
    for k in sorted(groups, key=_sortkey):
        g = groups[k]
        R = g['recs']
        row = dict(split=k[0], case=k[1], rung=k[2], dt=k[3], band=N1U.band_name(k[4]), after_fallback=k[5], n=g['n'],
                   no_root=g['no_root'], q_none=g['q_none'], truth_floor=sum(x['truth_floor'] for x in R))
        for f in ('rho_n', 'rho_Q', 'rho_H', 'rho_m', 'r_abs', 'r_inc', 'uR_err'):
            row[f + '_med'] = _q([x[f] for x in R], 50)
        row['r_abs_min'] = _q([x['r_abs'] for x in R], 0)
        row['r_inc_min'] = _q([x['r_inc'] for x in R], 0)
        rows.append(row)
    macs = {}
    for arm in N1U.ARMS:
        sp = M3.layer_spec('nn1d7', N1U.n_channels(arm), 5)
        macs[arm] = M3.macs_per_point(sp, 'sep')
    return dict(table=rows, start_costs=start_costs(macs), note='rho_R = 1 by definition; q >= 1 band first',
                family_filter=UD.family_filter(UD.load_selection(select_path)))


def feas_md(F):
    L = ['# NN1 (u0 predicted directly) - feasibility table, base lane (no nets), before any training', '',
         'Each row is one (split, case, step size, q band, after-fallback) cell. rho = |start - u*|_w / |u_R - u*|_w '
         '(u_R = 1). r_abs and r_inc = the relative accuracy each output form needs to match u_R. The q >= 1 band is first.',
         '', '| split | case | rung | dt | q band | after fallback | n | q n/a | no root | truth floor | rho u_n | rho u_Q | '
         'rho u_H | rho m | r_abs | r_inc |', '|' + '---|' * 16]
    for r in F['table']:
        L.append('| %s | %s | %s | %.4g | %s | %d | %d | %d | %d | %d | %.3g | %.3g | %.3g | %.3g | %.2g | %.2g |' % (
            r['split'], r['case'], r['rung'], r['dt'], r['band'], r['after_fallback'], r['n'], r['q_none'], r['no_root'],
            r['truth_floor'], r['rho_n_med'], r['rho_Q_med'], r['rho_H_med'], r['rho_m_med'], r['r_abs_med'],
            r['r_inc_med']))
    L += ['', 'Medians per cell. Start costs (one step):', '', '| start | E^-1 actions | vector ops | net MAC |',
          '|---|---|---|---|']
    for c in F['start_costs']:
        L.append('| %s | %s | %s | %s |' % (c['start'], c['E_inv_actions'], c['vector_ops'], c['net_MAC']))
    return L


# ------------------------------------------------------------------------------------------------ a priori
def apriori(root, select_path, model_dir, lanes, splits=('val', 'train')):
    from ml3d import models3d as M3
    from ml3d.g7 import nn1u_train as UT
    UT._x64()
    net = M3.load_net(model_dir)
    m = M3.load_manifest(model_dir)
    arm = m['nn1u_arm']
    form, _ = N1U.split_arm(arm)
    groups = {}
    nonfinite = 0
    for sp in splits:
        for r in UD.iter_records(root, lanes, sp, _cells(select_path, sp)):
            if 'ustar' not in r:
                continue
            from ml3d import nn12 as N12
            x, craw = UT.raw_as_fed(arm, r)                  # the trainer's / scheme's builder path (jax.numpy)
            c = np.asarray(N12.standardise(craw, m['consts'], np), np.float64)
            g = np.asarray(net.infer(x, c), np.float64)
            u0 = N1U.start(form, g, r['un'], r['um'], r.get('w'), np)
            rho = N1U.rho(u0, r['ustar'], r['uR'], r.get('w'), np)
            nonfinite += int(not math.isfinite(rho))
            ref = ref_rhos(r)
            k = (r['lane'],) + _key(r)
            groups.setdefault(k, []).append(dict(rho=rho, lr2=N1U.log_rho2(rho), qn=int(not _fin(r.get('q_geo'))), **ref))
    rows = []
    for k in sorted(groups, key=lambda k: (BAND_ORDER.index(k[5]), k[1], k[0], k[2], k[3], k[6])):
        G = groups[k]
        rows.append(dict(lane=k[0], split=k[1], case=k[2], rung=k[3], dt=k[4], band=N1U.band_name(k[5]),
                         after_fallback=k[6], n=len(G), rho_med=_q([x['rho'] for x in G], 50),
                         rho_p10=_q([x['rho'] for x in G], 10), rho_p90=_q([x['rho'] for x in G], 90),
                         mean_log_rho2=float(np.mean([x['lr2'] for x in G])) if G else float('nan'),
                         frac_rho_lt1=float(np.mean([x['rho'] < 1 for x in G])) if G else float('nan'),
                         rho_n_med=_q([x['rho_n'] for x in G], 50), rho_Q_med=_q([x['rho_Q'] for x in G], 50),
                         rho_H_med=_q([x['rho_H'] for x in G], 50), truth_floor=sum(x['truth_floor'] for x in G),
                         q_none=sum(x['qn'] for x in G)))
    return dict(model=model_dir, name=m.get('name'), arm=arm, weights_sha256=m.get('weights_sha256'), lanes=list(lanes),
                n_nonfinite_rho=nonfinite, table=rows, family_filter=UD.family_filter(UD.load_selection(select_path)))


def apriori_md(A):
    L = ['# NN1 %s (arm %s) - a-priori rho per cell, q >= 1 band first' % (A['name'], A['arm']), '',
         'rho = |u0 - u*|_w / |u_R - u*|_w; rho < 1 means a better start than the rational predictor (accuracy only; the '
         'cost verdict is the online table). Non-finite rho: %d (counted, not dropped).' % A['n_nonfinite_rho'], '',
         '| lane | split | case | rung | dt | q band | after fallback | n | rho median | p10 | p90 | share rho<1 | '
         'mean log rho^2 | rho u_n | rho u_Q | rho u_H | truth floor | q n/a |', '|' + '---|' * 18]
    for r in A['table']:
        L.append('| %s | %s | %s | %s | %.4g | %s | %d | %d | %.3g | %.3g | %.3g | %.2f | %.3g | %.3g | %.3g | %.3g | %d | %d |' % (
            r['lane'], r['split'], r['case'], r['rung'], r['dt'], r['band'], r['after_fallback'], r['n'], r['rho_med'],
            r['rho_p10'], r['rho_p90'], r['frac_rho_lt1'], r['mean_log_rho2'], r['rho_n_med'], r['rho_Q_med'],
            r['rho_H_med'], r['truth_floor'], r['q_none']))
    return L


# ------------------------------------------------------------------------------------------------ online
def _steps(dd):
    from ml3d.g7 import data as D
    return [r for r in D._rjson(os.path.join(dd, 'steps.json.gz'))
            if isinstance(r, dict) and r.get('kind') in ('three_step', 'three_step_substep_fallback')]


def _npass(r):
    if r.get('kind') == 'three_step':
        return sum(len((a or {}).get('passes') or []) for a in ((r.get('g7') or {}).get('attempts') or []))
    return int(r.get('attempt_npass') or 0)


def step_cost(r):
    fl = r.get('nn1u') or {}
    fw = float(fl.get('feat_wall') or 0.0)
    return dict(actions=float(r.get('n_actions') or 0), f=float(r.get('n_f') or 0), J=float(r.get('n_J') or 0),
                Lform=float(r.get('n_Lform') or 0), passes=float(_npass(r)), wall=float(r.get('wall_s') or 0.0) - fw,
                feat_wall=fw, pre_nn1_wall=float(fl.get('pre_nn1_wall') or 0.0),
                subfb=float(r.get('kind') == 'three_step_substep_fallback'),
                retry=float(fl['retry']) if 'retry' in fl else float(bool((r.get('g7') or {}).get('retry'))),
                rate_fb_R=float(fl.get('rate_fb_R', 0)), guard_fb=float(fl.get('guard_fb', 0)),
                lazy_uR=float(fl.get('lazy_uR', 0)), nn1=float(fl.get('nn1_start', 0)),
                first_override=float(fl.get('first_override', 0)))


COST_KEYS = ('actions', 'f', 'J', 'Lform', 'passes', 'wall', 'feat_wall', 'pre_nn1_wall', 'subfb', 'retry', 'rate_fb_R',
             'guard_fb', 'lazy_uR', 'nn1', 'first_override')
ACC_TOL = 1.1                    # "no worse accepted-state error": lane median <= 1.1 x base median (+ 1e-14), declared


def _fin(*v):
    return all(x is not None and math.isfinite(float(x)) for x in v)


def verdict(row, lane):
    """the per-cell, per-band verdict of plan 9.5: cheaper to converge (mean E^-1 actions per step lower) WITHOUT more
    sub-step fallbacks, more retries, and without a worse accepted-state error; 'n/a' when an operand is not finite (L016)"""
    a, ab = row['%s_actions' % lane], row['base_actions']
    fb, fbb = row['%s_subfb' % lane], row['base_subfb']
    rt, rtb = row['%s_retry' % lane], row['base_retry']
    e, eb = row['%s_acc_err_med' % lane], row['base_acc_err_med']
    if not _fin(a, ab, fb, fbb, rt, rtb):
        return 'n/a (no steps on one side)'
    if not a < ab:
        return 'not cheaper'
    probs = []
    if fb > fbb:
        probs.append('more sub-step fallbacks')
    if rt > rtb:
        probs.append('more retries')
    if not _fin(e, eb):
        probs.append('accepted error n/a')
    elif e > ACC_TOL * eb + 1e-14:
        probs.append('worse accepted error')
    return 'cheaper' if not probs else 'cheaper but ' + ', '.join(probs)


def online(root, select_path, lane, splits=('train', 'val')):
    """per (split, case, rung, q band of the base step): mean per-step costs, base lane vs the in-loop lane; the accepted-
    state error (|u* - u_accepted| / (1 + |u_accepted|), nk_vs_accepted) per band from each lane's own drawn records
    (record band = the record's own q_geo); steps with q_geo None are counted per row (they sit in the lowest band)"""
    out, verdicts = [], []
    for sp in splits:
        cells = _cells(select_path, sp)
        base = {(c, l): (dd, m) for c, l, dd, m in UD.runs(root, 'base', sp, cells) or []}
        for c, l, dd, m in UD.runs(root, lane, sp, cells) or []:
            if (c, l) not in base:
                continue
            bs, ls = _steps(base[(c, l)][0]), _steps(dd)
            qg = [UD._q_geo(r) for r in bs]
            bands = [N1U.band_of(q) for q in qg]
            recs = {who: list(UD.iter_records(root, [ln], sp, [(c, l)])) for who, ln in (('base', 'base'), (lane, lane))}
            for b in BAND_ORDER:
                ib = [i for i, x in enumerate(bands) if x == b]
                if not ib:
                    continue
                row = dict(split=sp, case=c, rung=l, dt=m['dt'], band=N1U.band_name(b), n_steps_base=len(ib),
                           n_steps_lane=sum(1 for i in ib if i < len(ls)),
                           n_q_none=sum(1 for i in ib if qg[i] is None or not math.isfinite(qg[i])),
                           lane_finished=m.get('finished'), base_finished=base[(c, l)][1].get('finished'))
                for who, S in (('base', bs), (lane, ls)):
                    cs = [step_cost(S[i]) for i in ib if i < len(S)]
                    for k in COST_KEYS:
                        row['%s_%s' % (who, k)] = float(np.mean([x[k] for x in cs])) if cs else float('nan')
                    rb = [r for r in recs[who] if N1U.band_of(r.get('q_geo')) == b]
                    row['%s_acc_err_med' % who] = _q([float(r['nk_vs_accepted']) for r in rb
                                                      if r.get('nk_vs_accepted') is not None], 50)
                    row['%s_acc_err_n' % who] = len(rb)
                row['lane_basin_other'] = sum(int(r.get('basin_other', 0)) for r in recs[lane]
                                              if N1U.band_of(r.get('q_geo')) == b)
                row['verdict'] = verdict(row, lane)
                out.append(row)
    for r in out:
        if r['band'] == N1U.band_name(2):
            verdicts.append('%s %s %s q>=1: %s (E^-1 actions per step %.2f vs %.2f base; sub-step fallbacks %.2f vs %.2f; '
                            'retries %.2f vs %.2f; accepted error %.2g vs %.2g)' % (
                                r['split'], r['case'], r['rung'], r['verdict'], r['%s_actions' % lane], r['base_actions'],
                                r['%s_subfb' % lane], r['base_subfb'], r['%s_retry' % lane], r['base_retry'],
                                r['%s_acc_err_med' % lane], r['base_acc_err_med']))
    out.sort(key=lambda r: (BAND_ORDER.index([N1U.band_name(i) for i in range(3)].index(r['band'])), r['split'],
                            r['case'], r['rung']))
    return dict(lane=lane, table=out, verdicts_q_ge_1=verdicts, acc_tol=ACC_TOL,
                family_filter=UD.family_filter(UD.load_selection(select_path)),
                note=('per-step means per (cell, q band); wall excludes the NN1 feature build (own column feat_wall); '
                      'pre_nn1_wall = the step work before NN1 (for inputs free it holds the u_R right-hand side that rhem3 '
                      'still builds); the band of a step is the base run q_geo at the same step index; an accepted '
                      'attempt has every pass rate <= 1, so the q >= 1 band holds sub-step fallback steps; never pooled'))


def online_md(O):
    ln = O['lane']
    L = ['# NN1 in the loop (lane %s) vs no nets (base lane) - cost per step, q >= 1 band first' % ln, '',
         'Per cell and q band: mean per step of the E^-1 actions (the dominant cost), passes, plain wall (feature build '
         'excluded, shown apart; "pre-NN1 wall" = the step work before NN1, which for the free inputs still holds the u_R '
         'right-hand side rhem3 builds), sub-step fallbacks, retries, rate fallbacks to u_R, guard fallbacks, lazy u_R '
         'actions, NN1 starts and first-step NN1 starts; accepted-state error = median |u* - u_accepted| / (1 + '
         '|u_accepted|) of each lane drawn records in that band. Note: an accepted attempt has every pass rate <= 1, '
         'so the q >= 1 band holds the sub-step fallback steps.', '',
         '| split | case | rung | dt | q band | steps | q n/a | E^-1 base | E^-1 NN1 | passes base | passes NN1 | wall base | '
         'wall NN1 | feat wall | pre-NN1 wall | fallbacks base | fallbacks NN1 | retries base | retries NN1 | rate fb u_R | '
         'guard fb | lazy u_R | NN1 starts | first-step NN1 | acc err base | acc err NN1 | other basin | verdict |',
         '|' + '---|' * 28]
    for r in O['table']:
        L.append('| %s | %s | %s | %.4g | %s | %d | %d | %.2f | %.2f | %.2f | %.2f | %.3g | %.3g | %.3g | %.3g | %.2f | %.2f | '
                 '%.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2g | %.2g | %d | %s |' % (
                     r['split'], r['case'], r['rung'], r['dt'], r['band'], r['n_steps_base'], r['n_q_none'],
                     r['base_actions'], r['%s_actions' % ln], r['base_passes'], r['%s_passes' % ln], r['base_wall'],
                     r['%s_wall' % ln], r['%s_feat_wall' % ln], r['%s_pre_nn1_wall' % ln], r['base_subfb'],
                     r['%s_subfb' % ln], r['base_retry'], r['%s_retry' % ln], r['%s_rate_fb_R' % ln],
                     r['%s_guard_fb' % ln], r['%s_lazy_uR' % ln], r['%s_nn1' % ln], r['%s_first_override' % ln],
                     r['base_acc_err_med'], r['%s_acc_err_med' % ln], r['lane_basin_other'], r['verdict']))
    L += ['', 'Verdicts in the q >= 1 band:'] + ['- ' + v for v in O['verdicts_q_ge_1']]
    return L


def _cli(a):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('feas', 'apriori', 'online'))
    ap.add_argument('--root', required=True)
    ap.add_argument('--select', required=True)
    ap.add_argument('--model')
    ap.add_argument('--lanes', default='base')
    ap.add_argument('--lane', default='loop')
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--out', required=True)
    x = ap.parse_args(a)
    sps = tuple(s for s in x.splits.split(',') if s)
    if x.cmd == 'feas':
        F = feas(x.root, x.select, sps)
        _write(x.out, F, feas_md(F))
        print('feasibility: %d cells' % len(F['table']))
        return 0
    if x.cmd == 'apriori':
        A = apriori(x.root, x.select, x.model, x.lanes.split(','), sps)
        _write(x.out, A, apriori_md(A))
        print('a priori %s: %d cells, %d non-finite rho' % (A['name'], len(A['table']), A['n_nonfinite_rho']))
        return 0
    O = online(x.root, x.select, x.lane, sps)
    _write(x.out, O, online_md(O))
    print('online %s: %d rows' % (x.lane, len(O['table'])))
    for v in O['verdicts_q_ge_1']:
        print('  ' + v)
    return 0


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
