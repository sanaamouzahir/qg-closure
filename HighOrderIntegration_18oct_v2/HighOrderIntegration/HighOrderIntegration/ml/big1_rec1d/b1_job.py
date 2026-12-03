"""b1_job.py -- the 1-D record job of big-training stage 1 (d = 1): census -> section-7 selection -> capture -> labels -> raw records.

    python -B -s b1_job.py all   --run RUN --s5-tree S5 [--workers N] [--cases ...] [--quota JSON] [--resume]
    python -B -s b1_job.py plan  --run RUN --s5-tree S5            (writes nothing but RUN/plan.csv; RUN must not exist)
    python -B -s b1_job.py merge --run RUN --s5-tree S5            (index / tables / MANIFEST from the finished case parts)

ONE TASK PER CONFIGURATION (fresh process, longest first; the selection pools a configuration's rungs and is independent of the
other configurations, so per-configuration tasks give exactly the global selection):
  1 census   every rung of the hermLOCKED ladder: plain HERM (b1_rec.build_scheme = the campaign's series ptol1e-7_B19, exit rule
             ON, no net), HLRecorder only; RUN/census_runs/<case>/N<rung>/{solves.csv, steps.csv, row.json} (3-D solver format)
  2 rows     bn_census.read_solver_dir + v2_stageb.class_v2 -> RUN/census/<case>_steps.csv
  3 select   bn_select.select_steps + netoff_passes (config: bn_config_v2.json + the 1-D split and quotas) -> RUN/sel/<case>/
  4 capture  each rung holding selected steps again, same scheme, + b1_rec.Capture of the selected steps (first full attempt) and of
             the fallback pieces of the selected L / E steps; stops after the last selected step.  IDENTITY: every picked pass's
             |d_k| / floor equals the census d_over_floor to 1e-5 and every captured attempt has the census class inputs (passes,
             reason) -> else the configuration FAILS (no DONE)
  5 label    one u* per step / piece (b1_label), the records (b1_write) -> RUN/data/{steps,recs}, RUN/index_parts/<case>.csv
  6 DONE     RUN/done/<case>.DONE (a resubmit with --resume skips it)
MERGE: RUN/data/record_index.csv, RUN/tables/{quotas_realised.csv, label_residual_by_case.csv, records_by_case.csv, flags.csv},
RUN/data/MANIFEST.csv (every file of RUN/data with bytes and sha256).
Exit: 0 all done; 1 a configuration failed (listed in RUN/FAILED.txt); 2 refused (identity / inputs)."""
import argparse
import json
import math
import os
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

FIT, VAL = 'FIT', 'SELECT'


def echo(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _f(x, nd=17):
    return '' if x is None or (isinstance(x, float) and not math.isfinite(x)) else ('%.*g' % (nd, x) if isinstance(x, float) else x)


# ------------------------------------------------------------------------------------------------ one configuration
def case_task(t):
    """one configuration end to end in this (fresh) process; never raises -> result dict"""
    t0 = time.time()
    res = dict(case=t['case'], ok=False, wall_s=0.0)
    try:
        res.update(_case(t))
        res['ok'] = not res.get('fail')
    except Exception as e:                           # noqa: BLE001
        res['fail'] = '%s: %s' % (type(e).__name__, str(e)[:300])
        res['tb'] = traceback.format_exc()[-3000:]
    res['wall_s'] = time.time() - t0
    try:
        import resource
        res['rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:                                # noqa: BLE001
        res['rss_mb'] = None
    d = os.path.join(t['run'], 'results')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, t['case'] + '.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    if res['ok']:
        os.makedirs(os.path.join(t['run'], 'done'), exist_ok=True)
        with open(os.path.join(t['run'], 'done', t['case'] + '.DONE'), 'w') as fh:
            fh.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    return res


def _case(t):
    import b1_cases as C
    import b1_rec as R
    import b1_select as SL
    import b1_label as LB
    import b1_write as WR
    cfg, run, tree = t['cfg'], t['run'], t['s5_tree']
    BN, BC, BS, VS, NK, NM = SL.s5(tree)
    cfg5, dc = SL.config(tree, t['fit_cases'], t.get('quota'))
    case = cfg['case']
    rungs = cfg['rungs'] if not t.get('rungs') else [n for n in cfg['rungs'] if n in t['rungs']]
    walls = dict(census=0.0, capture=0.0, label=0.0)
    # 1 census
    dirs = {}
    for N in rungs:
        d = os.path.join(run, 'census_runs', case, 'N%04d' % N)
        tw = time.time()
        r = R.run(cfg, N)
        R.write_census_run(d, cfg, N, r)
        walls['census'] += time.time() - tw
        dirs[N] = d
    # 2 rows
    rows = SL.census_case(tree, cfg5, dirs, case, cfg['kappa0'], cfg['role'])
    if t.get('max_n') is not None:
        rows = [r for r in rows if int(r['n']) <= int(t['max_n'])]
    SL.classes(tree, cfg5, rows)
    cols = tuple(BN.STEP_COLS) + ('class_v2', 'class_count_k1')
    WR.write_csv(os.path.join(run, 'census', case + '_steps.csv'), rows, cols)
    # 3 select
    sel, ps, flags = SL.select(tree, dc, rows)
    sd = os.path.join(run, 'sel', case)
    WR.write_csv(os.path.join(sd, 'selected_steps.csv'), sel, BS.SEL_COLS)
    WR.write_csv(os.path.join(sd, 'selected_passes_netoff.csv'), ps, BS.PASS_COLS)
    with open(os.path.join(sd, 'selected_steps_flags.json'), 'w') as fh:
        json.dump(dict(flags=flags, class_col='class_v2'), fh, indent=1)
    with open(os.path.join(sd, 'cfg_b1_1d.json'), 'w') as fh:
        json.dump(dc, fh, indent=1)
    # 4 + 5 capture, label, write
    data = os.path.join(run, 'data')
    for sub in ('steps', 'recs'):
        os.makedirs(os.path.join(data, sub), exist_ok=True)
    cen = {(int(r['rung']), int(r['n'])): r for r in rows}
    selk = {(int(s['rung']), int(s['n'])): s for s in sel}
    picks = {}
    for p in ps:
        picks.setdefault((int(p['rung']), int(p['n'])), []).append(p)
    idx_rows, bad, nolabel, stats = [], [], [], dict(pieces_seen=0, pieces_with_records=0, piece_records=0, full_records=0,
                                                       rebuilt_reject_pass=0, label_methods={}, label_walls=[], second_attempts=0)
    for N in sorted({k[0] for k in selk}):
        want = sorted(n for (rg, n) in selk if rg == N)
        pfor = [n for n in want if selk[(N, n)]['class'] in ('L', 'E')]
        tw = time.time()
        r = R.run(cfg, N, want=want, pieces_for=pfor, stop_after=max(want), capture=True)
        walls['capture'] += time.time() - tw
        cap = r['cap']
        stats['second_attempts'] += cap.n_second_attempts
        if cap.broken:
            raise RuntimeError('capture recorder broken at %s N %d: %s' % (case, N, cap.broken))
        dt = float(r['T']) / N
        s = r['s']
        tau = float(s.hl_tags['tau'])
        ptol = float(s.hl_tags['piece_tol'])
        for n in want:
            tl = time.time()
            c = cap.caps.get(n)
            sr, cr = selk[(N, n)], cen[(N, n)]
            if c is None or c.get('att') is None:
                bad.append(dict(case=case, rung=N, n=n, why='not captured'))
                continue
            # identity against the census: the class inputs and every picked pass
            if int(c['att']['passes']) != int(cr['passes']):
                bad.append(dict(case=case, rung=N, n=n, why='passes %s vs census %s' % (c['att']['passes'], cr['passes'])))
                continue
            fl = tau * c['nu']
            cdof = json.loads(cr['d_over_floor'])
            mp = LB.FullMap(s, c)
            passes = list(c['passes'])
            al = c['att_last']
            rejected = c['att']['outcome'] != 'accepted'
            if rejected and len(passes) < int(c['att']['passes']) and al['u'] is not None and al['it'] == len(passes):
                d_rb = mp.d(al['u'])                   # the rejecting pass production raised on before on_pass (rate test)
                rel = abs(float(np.linalg.norm(d_rb)) - al['nd']) / max(al['nd'], 1e-300)
                if not rel <= 1e-12:
                    bad.append(dict(case=case, rung=N, n=n, why='rebuilt |d_k| differs from the scheme by %.2e' % rel))
                    continue
                passes.append(dict(k=al['it'], u=al['u'], d=d_rb, nd=float(np.linalg.norm(d_rb)), rebuilt=True))
                stats['rebuilt_reject_pass'] += 1
            ks = sorted(int(p['k']) for p in picks.get((N, n), []))
            crates = json.loads(cr['rates'])
            idbad = []
            for k in ks:
                got = passes[k]['nd'] / fl if k < len(passes) else None
                ref = cdof[k] if k < len(cdof) else None
                if got is None or ref is None or abs(got - float(ref)) > 1e-5 * max(abs(float(ref)), 1e-300):
                    idbad.append((k, got, ref))
                    continue
                qg = passes[k]['nd'] / passes[k - 1]['nd'] if k >= 1 and passes[k - 1]['nd'] > 0 else None
                qr = crates[k] if k < len(crates) else None
                if qg is None or qr is None or abs(qg - float(qr)) > 1e-5 * max(abs(float(qr)), 1e-6):
                    idbad.append((k, 'q', qg, qr))     # the census rate (the scheme's q_k, 6 digits) == |d_k| / |d_(k-1)| captured
            if idbad:
                bad.append(dict(case=case, rung=N, n=n, why='identity d_over_floor %s' % idbad))
                continue
            # the label
            if rejected:
                u_start = min(passes, key=lambda p: p['nd'])['u']
            else:
                u_start = c['u_out'] if c['u_out'] is not None else passes[-1]['u'] + passes[-1]['d']
            us, ui = LB.label(mp, u_start, c['nu'], rejected, NK)
            walls['label'] += time.time() - tl
            stats['label_walls'].append(ui['wall_s'])
            mkey = '%s|%s' % (ui['method'], ui['rule'])
            stats['label_methods'][mkey] = stats['label_methods'].get(mkey, 0) + 1
            if us is None:
                nolabel.append(dict(case=case, rung=N, n=n, cls=sr['class'], log=ui['log']))
                continue
            sf = WR.write_step(data, case, N, n, c, us, dt)
            part = SL.part_of(sr)
            base = dict(case=case, kappa0=cfg['kappa0'], flow='1D', rung=N, dt=dt, n=n, source='net-off', round=0, split=sr['split'],
                        twin_class=sr['class'], class_index_k=sr['class'], class_count_k1=cr.get('class_count_k1', ''),
                        twin_passes=cr['passes'], twin_reject_pass=cr['reject_pass'], net_prev=0, solve_tol='',
                        ustar_residual_over_nu=_f(ui['res_over_nu']), ustar_method=ui['method'], label_rule=ui['rule'],
                        fd_map_residual=_f(ui['res_over_nu']), fd_map_residual_source='b1_rec1d: the label map is the deployed map (1-D)',
                        fd_off=int(ui['res_over_nu'] > 1e-11), net_sha256='', nonconverged='', c8_off='', fallback_last3='',
                        step_file=os.path.relpath(sf, data).replace(os.sep, '/'), d=1, n_f=1, family=cfg['family'], M=cfg['M'],
                        role=cfg['role'], part=part, label_res=_f(ui['res']), label_newton_res=_f(ui['newton_res']),
                        label_jvp=ui['jvp'], label_wall_s=_f(ui['wall_s'], 4), nu=_f(c['nu']), step_outcome=c['step_outcome'],
                        att_reason=(c['att']['reason'] or 'accepted'), attempt=('rejected' if rejected else 'accepted'),
                        fitv=('fit' if n % 5 else 'V'))
            pk = {int(p['k']): p for p in picks.get((N, n), [])}
            for k in ks:
                p = passes[k]
                d_t = mp.d(p['u'])
                d_p = passes[k - 1]['d'] if k >= 1 else None
                c7 = float(np.linalg.norm(d_t - p['d']) / max(float(np.linalg.norm(p['d'])), 1e-300))
                rf = WR.write_rec(data, case, N, n, k, p['u'], d_t, p['d'], d_p)
                e = us - p['u'] - d_t
                ne = float(np.linalg.norm(e))
                q = (p['nd'] / passes[k - 1]['nd']) if k >= 1 and passes[k - 1]['nd'] > 0 else float('nan')
                idx_rows.append(dict(base, rid='%s|%d|%d|%d|netoff|0' % (case, N, n, k), level='full', k=k, pick=pk[k]['pick'],
                                     q_phi=_f(q), q_D=_f(q), q_d=_f(q), d_over_floor=_f(p['nd'] / fl), D_over_floor=_f(p['nd'] / fl),
                                     Dprev_over_floor=(_f(passes[k - 1]['nd'] / fl) if k >= 1 else ''), seed=pk[k]['seed'],
                                     sha256=WR.sha_file(rf), c7_rel=_f(c7), census_d_over_floor=cdof[k],
                                     rec_file=os.path.relpath(rf, data).replace(os.sep, '/'), ne=_f(ne),
                                     label_res_over_e=_f(ui['res'] / ne if ne > 0 else float('inf')), d_norm=_f(p['nd']), floor=_f(fl)))
                stats['full_records'] += 1
            # the fallback pieces of a rejected first attempt
            if rejected and sr['class'] in ('L', 'E'):
                for j, pc in enumerate(c['pieces'], start=1):
                    stats['pieces_seen'] += 1
                    pp = SL.piece_picks(tree, dc, case, N, n, pc, ptol)
                    if not pp:
                        continue
                    tl = time.time()
                    pm = LB.PieceMap(s, pc)
                    nu_p = 1.0 + float(np.linalg.norm(pc['passes'][0]['u']))
                    prej = pc['outcome'] != 'accepted'
                    if prej:
                        p_start = min(pc['passes'], key=lambda x: x['nd'])['u']
                    else:
                        p_start = pc['u_end']
                    ups, pui = LB.label(pm, p_start, nu_p, prej, NK)
                    walls['label'] += time.time() - tl
                    stats['label_walls'].append(pui['wall_s'])
                    mkey = 'piece:%s|%s' % (pui['method'], pui['rule'])
                    stats['label_methods'][mkey] = stats['label_methods'].get(mkey, 0) + 1
                    if ups is None:
                        nolabel.append(dict(case=case, rung=N, n=n, piece=pc['pid'], log=pui['log']))
                        continue
                    psf = WR.write_piece_step(data, case, N, n, j, pc, pc['uL'][-1], ups, dt, nu_p)
                    stats['pieces_with_records'] += 1
                    flp = ptol * nu_p
                    byk = {int(x['k']): (i, x) for i, x in enumerate(pc['passes'])}
                    for k, why, q, dof in pp:
                        i, x = byk[k]
                        d_t = pm.d(x['u'])
                        d_p = pc['passes'][i - 1]['d'] if i >= 1 else None
                        c7 = float(np.linalg.norm(d_t - x['d']) / max(float(np.linalg.norm(x['d'])), 1e-300))
                        rf = WR.write_rec(data, case, N, n, k, x['u'], d_t, x['d'], d_p, j=j)
                        e = ups - x['u'] - d_t
                        ne = float(np.linalg.norm(e))
                        idx_rows.append(dict(base, rid='%s|%d|%d|p%d|%d|netoff|0' % (case, N, n, j, k), level='piece', k=k, pick=why,
                                             q_phi=_f(q), q_D=_f(q), q_d=_f(q), d_over_floor=_f(dof), D_over_floor=_f(dof),
                                             Dprev_over_floor=(_f(pc['passes'][i - 1]['nd'] / flp) if i >= 1 else ''),
                                             seed=BS.sub_seed(int(dc['stage_b']['seed']), SL.PIECE_SEED_TAG, case, N, n, pc['pid']),
                                             sha256=WR.sha_file(rf), c7_rel=_f(c7), census_d_over_floor='',
                                             step_file=os.path.relpath(psf, data).replace(os.sep, '/'),
                                             rec_file=os.path.relpath(rf, data).replace(os.sep, '/'), ne=_f(ne),
                                             label_res_over_e=_f(pui['res'] / ne if ne > 0 else float('inf')),
                                             ustar_residual_over_nu=_f(pui['res_over_nu']), ustar_method=pui['method'], label_rule=pui['rule'],
                                             fd_map_residual=_f(pui['res_over_nu']), fd_off=int(pui['res_over_nu'] > 1e-11),
                                             label_res=_f(pui['res']), label_newton_res=_f(pui['newton_res']), label_jvp=pui['jvp'],
                                             label_wall_s=_f(pui['wall_s'], 4), nu=_f(nu_p), floor=_f(flp), d_norm=_f(x['nd']),
                                             piece_id=pc['pid'], piece_depth=pc['depth'], piece_h=_f(pc['h']), piece_outcome=pc['outcome'],
                                             attempt=('rejected' if prej else 'accepted')))
                        stats['piece_records'] += 1
    import b1_write as WR2
    WR2.write_csv(os.path.join(run, 'index_parts', case + '.csv'), idx_rows, WR2.index_cols(VS))
    out = dict(case=case, rungs=rungs, census_rows=len(rows), selected_steps=len(sel), selected_passes=len(ps), flags=flags,
               records=len(idx_rows), identity_bad=bad, no_label=nolabel, walls=walls, stats=stats,
               n_steps_census=len(rows), fail=('identity / capture: %d step(s)' % len(bad)) if bad else '')
    return out


# ------------------------------------------------------------------------------------------------ merge
def merge(run, tree, cases):
    import b1_select as SL
    import b1_write as WR
    BN, BC, BS, VS, NK, NM = SL.s5(tree)
    cols = WR.index_cols(VS)
    rows = []
    for c in cases:
        p = os.path.join(run, 'index_parts', c['case'] + '.csv')
        if os.path.isfile(p):
            rows += WR.read_csv(p)
    data = os.path.join(run, 'data')
    os.makedirs(data, exist_ok=True)
    WR.write_csv(os.path.join(data, 'record_index.csv'), rows, cols)
    # realised quotas per cell (full-step records; pieces apart)
    quota, realised, steps_drawn = {}, {}, {}
    flags = []
    for c in cases:
        sd = os.path.join(run, 'sel', c['case'])
        if not os.path.isfile(os.path.join(sd, 'selected_steps.csv')):
            continue
        for s in WR.read_csv(os.path.join(sd, 'selected_steps.csv')):
            key = (s['case'], SL.part_of(s), s['class'])
            quota[key] = int(s['quota'])
            steps_drawn[key] = steps_drawn.get(key, 0) + 1
        fj = json.load(open(os.path.join(sd, 'selected_steps_flags.json')))
        flags += fj['flags']
    for r in rows:
        if r['level'] != 'full':
            continue
        key = (r['case'], r['part'], r['twin_class'])
        realised[key] = realised.get(key, 0) + 1
    qrows = []
    for key in sorted(set(quota) | set(realised)):
        q = quota.get(key, 0)
        qrows.append(dict(case=key[0], part=key[1], **{'class': key[2]}, quota=q, steps_drawn=steps_drawn.get(key, 0),
                          records=realised.get(key, 0), short=int(realised.get(key, 0) < q)))
    T = os.path.join(run, 'tables')
    WR.write_csv(os.path.join(T, 'quotas_realised.csv'), qrows, ('case', 'part', 'class', 'quota', 'steps_drawn', 'records', 'short'))
    WR.write_csv(os.path.join(T, 'flags_add_rungs.csv'), flags, ('case', 'split', 'cls', 'available', 'need', 'action'))
    # label residual distribution per case and records per case
    lres, byc = [], {}
    for r in rows:
        byc.setdefault(r['case'], []).append(r)
    for case, rs in sorted(byc.items()):
        v = np.array([float(r['label_res_over_e']) for r in rs if r['label_res_over_e'] not in ('', None)])
        meth = {}
        for r in rs:
            meth[r['ustar_method'] + '|' + r['label_jvp']] = meth.get(r['ustar_method'] + '|' + r['label_jvp'], 0) + 1
        qs = np.quantile(v, (0.0, 0.5, 0.9, 0.99, 1.0)) if v.size else [float('nan')] * 5
        lres.append(dict(case=case, records=len(rs), min=_f(float(qs[0]), 4), median=_f(float(qs[1]), 4), q90=_f(float(qs[2]), 4),
                         q99=_f(float(qs[3]), 4), max=_f(float(qs[4]), 4), over_1e_2=int((v > 1e-2).sum()), methods=json.dumps(meth, sort_keys=True)))
    WR.write_csv(os.path.join(T, 'label_residual_by_case.csv'), lres,
                 ('case', 'records', 'min', 'median', 'q90', 'q99', 'max', 'over_1e_2', 'methods'))
    rc = []
    for case, rs in sorted(byc.items()):
        n = len(rs)
        rc.append(dict(case=case, role=rs[0]['role'], records=n, full=sum(r['level'] == 'full' for r in rs),
                       piece=sum(r['level'] == 'piece' for r in rs), rejected_attempt=sum(r['attempt'] == 'rejected' for r in rs),
                       share_pieces=_f(sum(r['level'] == 'piece' for r in rs) / n, 4),
                       share_rejected=_f(sum(r['twin_class'] in ('L', 'E') for r in rs) / n, 4),
                       FIT=sum(r['part'] == 'FIT' for r in rs), SELECT_tail=sum(r['part'] == 'SELECT_tail' for r in rs),
                       SELECT_case=sum(r['part'] == 'SELECT_case' for r in rs)))
    WR.write_csv(os.path.join(T, 'records_by_case.csv'), rc, ('case', 'role', 'records', 'full', 'piece', 'rejected_attempt', 'share_pieces',
                                                             'share_rejected', 'FIT', 'SELECT_tail', 'SELECT_case'))
    man = WR.manifest(data)
    return dict(records=len(rows), files=len(man), bytes=sum(int(m['bytes']) for m in man))


# ------------------------------------------------------------------------------------------------ pool + CLI
def pool_run(tasks, workers):
    import multiprocessing as mp
    ctx = mp.get_context('fork' if os.name != 'nt' else 'spawn')
    out = []
    if workers <= 1:
        for t in tasks:
            r = case_task(t)
            out.append(r)
            echo('%s %s %.0f s records %s %s' % ('OK  ' if r['ok'] else 'FAIL', r['case'], r['wall_s'], r.get('records'), r.get('fail', '')))
        return out
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(case_task, tasks):
            out.append(r)
            echo('[%d/%d] %s %s %.0f s records %s rss %s MB %s' % (len(out), len(tasks), 'OK  ' if r['ok'] else 'FAIL', r['case'], r['wall_s'],
                                                                 r.get('records'), r.get('rss_mb'), r.get('fail', '')))
    return out


def identity(a):
    return dict(pkg_manifest_sha256=os.environ.get('B1_PKG_MANIFEST_SHA', ''), pkg_commit=os.environ.get('B1_PKG_COMMIT', ''),
                s5_commit=os.environ.get('B1_S5_COMMIT', ''), s5_tree=os.path.abspath(a.s5_tree), quota=a.quota or '',
                cases=a.cases or 'all', rungs=a.rungs or 'all', max_n=a.max_n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('all', 'plan', 'merge'))
    ap.add_argument('--run', required=True)
    ap.add_argument('--s5-tree', required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--cases', nargs='*', default=None)
    ap.add_argument('--rungs', nargs='*', type=int, default=None, help='tests only: a subset of the ladder')
    ap.add_argument('--max-n', type=int, default=None, help='tests only: census rows with n <= max-n')
    ap.add_argument('--quota', default=None, help='JSON overriding b1_select.QUOTA_DEFAULT')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args(argv)
    import b1_cases as C
    cfgs = C.configs(only=set(a.cases) if a.cases else None)
    if not cfgs:
        echo('no configuration'); return 2
    fit_cases = [c['case'] for c in C.configs(roles=(FIT,))]
    ident = identity(a)
    idp = os.path.join(a.run, 'run_identity.json')
    if a.stage in ('all', 'plan'):
        if os.path.exists(a.run) and not a.resume:
            echo('REFUSED: %s exists (a new RUN folder per job; --resume to continue the same identity)' % a.run); return 2
        if a.resume:
            if not os.path.isfile(idp):
                echo('REFUSED: --resume but no %s' % idp); return 2
            old = json.load(open(idp))
            if old != ident:
                echo('REFUSED: --resume with a different identity: %s vs %s' % (old, ident)); return 2
        os.makedirs(a.run, exist_ok=True)
        if not os.path.isfile(idp):
            json.dump(ident, open(idp, 'w'), indent=1)
        import b1_write as WR
        WR.write_csv(os.path.join(a.run, 'plan.csv'), C.table(cfgs), ('case', 'role', 'order_row', 'family', 'setting', 'T', 'rungs', 'kind',
                                                                     'ladder_source'))
        if a.stage == 'plan':
            echo('plan: %d configurations -> %s' % (len(cfgs), os.path.join(a.run, 'plan.csv'))); return 0
    quota = json.loads(a.quota) if a.quota else None
    if a.stage == 'all':
        import b1_select as SL
        import b1_write as WR
        mods = SL.s5(a.s5_tree)
        fs = [m.__file__ for m in mods] + [os.path.join(a.s5_tree, 'nn2_inloop1', 'benign_v1', 'bn_config_v2.json')]
        with open(os.path.join(a.run, 's5_files_%s.sha256' % os.environ.get('SLURM_JOB_ID', 'local')), 'w') as fh:
            for f in fs:
                fh.write('%s  %s\n' % (WR.sha_file(f), os.path.relpath(f, a.s5_tree).replace(os.sep, '/')))
    echo('b1_job %s on %s: %d configurations, workers %d, run %s' % (a.stage, socket.gethostname(), len(cfgs), a.workers, a.run))
    fails = []
    if a.stage == 'all':
        tasks = []
        for c in cfgs:
            if os.path.isfile(os.path.join(a.run, 'done', c['case'] + '.DONE')):
                continue
            tasks.append(dict(case=c['case'], cfg=c, run=a.run, s5_tree=a.s5_tree, fit_cases=fit_cases, quota=quota, rungs=a.rungs,
                              max_n=a.max_n, cost=c['M'] * sum(c['rungs'])))
        tasks.sort(key=lambda t: -t['cost'])
        echo('%d done earlier, %d to run' % (len(cfgs) - len(tasks), len(tasks)))
        res = pool_run(tasks, a.workers)
        fails = [r for r in res if not r['ok']]
        if fails:
            with open(os.path.join(a.run, 'FAILED.txt'), 'a') as fh:
                for r in fails:
                    fh.write('%s %s\n' % (r['case'], r.get('fail')))
    m = merge(a.run, a.s5_tree, cfgs)
    echo('merge: %d records, %d files, %.3f GB -> %s' % (m['records'], m['files'], m['bytes'] / 1e9, os.path.join(a.run, 'data')))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
