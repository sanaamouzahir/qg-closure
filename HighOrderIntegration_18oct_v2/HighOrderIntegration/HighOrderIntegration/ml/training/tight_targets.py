"""ml/training/tight_targets.py — ML-1e (ML round 2, 19 Oct): TIGHT predictor targets. For every stored record, the
production corrections are run again from the record's own predictor input (the stored uP) with the SAME history,
step, scheme options and L refresh (L_at='iterate'), but with the stop rule theta = E1 = 0: the loop then stops only at
||du|| <= TIGHT_TOL (1 + ||uP||), TIGHT_TOL = 1e-9 (rhem3.py's newton_tol test). The result u1_tight is the fixed
point of the correction (u = G(u) with L = J(u)); the production target u1 is the same loop stopped at
rate ||du|| <= 0.1 e_prev (theta_gen = 0.1). The state trajectory is the production one: nothing is re-simulated, only
the target field of each record is recomputed.

Data: written to a NEW root that mirrors the splits, paths.DATA_TIGHT/<split>/<family>/<run_label>/ (default
$HOI_ROOT/data_tight, override HOI_DATA_TIGHT): u1_tight.npz (u1_tight [nrec, n], tight_ok, tight_ncorr, tight_nd,
tight_nLrefresh, e_prev, d_abs = ||u1 - u1_tight||, q_noise = d_abs / (0.1 e_prev), d_target_rms) + meta_tight.json
(source sha256 of records.npz and meta.json, counts, wall). The source records (data/<split>/...) are opened read-only
and never written. Test groups are refused (training reads train / val only; the R2 gate).

  python -m HighOrderIntegration.ml.training.tight_targets regen_index <split> <i>     (setting i of splits.settings: all its rungs)
  python -m HighOrderIntegration.ml.training.tight_targets regen_folder <records dir> [--limit K]
  python -m HighOrderIntegration.ml.training.tight_targets noise <split> [--max-records K --seed S]   (target-noise table per
        (family, M, Nt) on the trainer's population: every clean record, or the trainer's K-subsample)
  python -m HighOrderIntegration.ml.training.tight_targets qc <split>
  python -m HighOrderIntegration.ml.training.tight_targets array_plan <split>          (the chunks of datasets.array_plan)
Slurm: scripts/orcd_tight.sbatch. Trainer: train_predictor_jax --target u1_tight (records whose tight solve failed are
dropped, counted in the manifest)."""
import os, sys, json, time, math, hashlib, numpy as np
from ... import paths
from ...integrators.registry import REGISTRY
from ...integrators.sanaa.rhem3 import DATA_GEN_RULES_V as _DATA_RULES     # data generation keeps the legacy rules (rhem3.py)
from ...integrators.linear.solvers import KrylovRational
from ...integrators.linear.banded import Banded
from ...io.naming import run_label
from ..features import quintic_u, hermite_u
from . import splits

TIGHT_TOL = 1e-9            # the stop of the tight loop: ||du|| <= TIGHT_TOL (1 + ||uP||)
THETA_GEN = 0.1             # the generator's stop theta (rhem3.py default E1); per folder the value is read from meta['theta_gen']
FIELD = 'u1_tight'; NPZ = 'u1_tight.npz'; META = 'meta_tight.json'
BACKENDS = {'KrylovRational': KrylovRational, 'Banded': Banded}
STATUS = {0: 'ok', 4: 'ok (Newton switch)', 1: 'exception', 2: 'non-finite or inadmissible', 3: 'not converged (60 corrections)'}
OK_STATUS = (0, 4)

def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def check_split(split):
    if paths.is_test_split(split): raise ValueError(f'tight targets: {split} is a test group (evaluation only, R2); train / val only')

def tight_dir_of(src_dir):
    """the mirror folder of a records folder: DATA_TIGHT/<split>/<family>/<label> (src = data_root/<split>/<family>/<label>)"""
    src = os.path.normpath(src_dir); lab = os.path.basename(src); fam = os.path.basename(os.path.dirname(src)); sp = os.path.basename(os.path.dirname(os.path.dirname(src)))
    check_split(sp)
    return os.path.join(paths.tight_dir(sp, fam), lab)

def _eprev(t, h, es):
    """e_prev of each record = e_sharp of the previous record when it is the previous constant step (t_prev + h == t), else
    nan (first record of a run, or a gap left by a substep fallback, which resets e_prev in the scheme). The R16 convention,
    computed by THE one predecessor rule, predmetric.annotate / linked (integrator 20 Oct: the lane's own copy is removed)."""
    from ..validation import predmetric
    lite = predmetric.annotate([dict(t=float(t[i]), h=float(h[i]), e_sharp=float(es[i])) for i in range(len(t))])
    return np.array([r['_eprev'] for r in lite], dtype=float)

def tight_one(eq, scheme, backend, r, tol=TIGHT_TOL, theta=0.0):
    """one record: the production step at the record's history from the record's uP with stop theta (0 = tight).
    Returns (u, status, ncorr, nd_last, nLrefresh). If the functional corrections stop contracting before the tight stop
    (rate > 0.5 after the 3 L refreshes; laptop probe: F4 Nt = 32, ||du|| stalls near 2e-8 against 1.8e-8), the record is
    solved again with the scheme's own Newton-Krylov switch (newton_switch=True, the hybrid solver's Newton branch; L then
    stays at its last refresh): status 4, counted. Total corrections over both attempts in ncorr."""
    u, st, nc, nd, nl = _tight_try(eq, scheme, backend, r, tol, theta, False)
    if st == 1:
        u, st, nc2, nd, nl2 = _tight_try(eq, scheme, backend, r, tol, theta, True); nc += nc2; nl += nl2
        if st == 0: st = 4
    return u, st, nc, nd, nl

def _tight_try(eq, scheme, backend, r, tol, theta, newton_switch):
    h = float(r['h']); tn = float(r['t']); tm, tq = tn - h, tn - 2.0 * h
    kw = dict(newton_switch=True) if newton_switch else {}
    s = REGISTRY[scheme](eq, backend=backend, E1=float(theta), newton_tol=float(tol), pred_given=np.asarray(r['uP'], dtype=float), substep_fallback=False, **dict(dict(rules_v=_DATA_RULES), **kw))
    s.hist = [(tq, np.array(r['uq'], dtype=float)), (tm, np.array(r['um'], dtype=float)), (tn, np.array(r['un'], dtype=float))]
    # the history's f (and J f + f_t at t_n) exactly as the production run computed them (stored): no re-evaluation
    s._fc = {float(tn): [np.array(r['fn'], dtype=float), np.array(r['upp'], dtype=float) if 'upp' in r else None], float(tm): [np.array(r['fm'], dtype=float), None], float(tq): [np.array(r['fq'], dtype=float), None]}
    # e_prev: any value != None selects the corrections path (no first-step estimate); with theta = 0 its value does not
    # enter the stop, and the backends here have exact actions (no estimate-driven inner tolerance)
    es = float(r.get('_eprev', math.nan)); s.e_prev = es if (math.isfinite(es) and es > 0) else 1.0
    nu = 1.0 + float(np.linalg.norm(r['uP']))
    try:
        with np.errstate(all='ignore'): u = s._step_core(tn, h)
    except Exception: return None, 1, int(s.c.nnewton), math.nan, int(s.c.nLrefresh)
    nd = float(getattr(s, '_last_delta', math.nan))
    if u is None or not np.all(np.isfinite(u)) or not eq.admissible(u): return None, 2, int(s.c.nnewton), nd, int(s.c.nLrefresh)
    if theta == 0.0 and not (nd <= tol * nu): return None, 3, int(s.c.nnewton), nd, int(s.c.nLrefresh)
    return u, 0, int(s.c.nnewton), nd, int(s.c.nLrefresh)

def regen_folder(src_dir, out_dir=None, tol=TIGHT_TOL, limit=None, force=False, verbose=True):
    """all records of one run folder -> out_dir/u1_tight.npz + meta_tight.json (atomic writes). Resumable: skipped when
    meta_tight.json is complete for the same source sha256 and tol. The source folder is only read."""
    tight_dir_of(src_dir)                                  # R3: the test-group refusal runs even when out_dir is given
    out_dir = out_dir or tight_dir_of(src_dir); mp = os.path.join(src_dir, 'meta.json'); rp = os.path.join(src_dir, 'records.npz'); om = os.path.join(out_dir, META)
    meta = json.load(open(mp)); src_sha = _sha(rp) if os.path.exists(rp) else None
    if not force and os.path.exists(om):
        try:
            old = json.load(open(om))
            if old.get('complete') and old.get('src_records_sha256') == src_sha and old.get('tol') == tol and old.get('limit') == limit: return old
        except (OSError, ValueError): pass
    t0 = time.time(); os.makedirs(out_dir, exist_ok=True)
    tm = dict(label=meta.get('label'), split=meta.get('split'), family=meta.get('family'), M=meta.get('M'), Nt=meta.get('Nt'), scheme=meta.get('scheme'), backend=meta.get('backend'),
              theta_gen=meta.get('theta_gen'), tol=tol, theta_tight=0.0, limit=limit, src_dir=os.path.abspath(src_dir), src_records_sha256=src_sha, src_meta_sha256=_sha(mp))
    if not meta.get('finished') or src_sha is None:
        tm.update(nrecords=0, n_ok=0, status_counts={}, complete=True, note='source run unfinished or without records: nothing to regenerate', wall=0.0)
        _write_json(om, tm); return tm
    eq = splits.make_equation(meta['family'], meta['kwargs'])
    if run_label(eq, Nt=meta['Nt']) != meta['label']: raise RuntimeError(f"tight: {src_dir}: the equation rebuilt from meta kwargs gives label {run_label(eq, Nt=meta['Nt'])}, meta says {meta['label']}")
    with np.load(rp) as z: A = {k: z[k] for k in z.files}
    n = A['u1'].shape[0] if limit is None else min(int(limit), A['u1'].shape[0]); M = A['u1'].shape[1]
    ep = _eprev(A['t'].astype(float), A['h'].astype(float), A['e_sharp'].astype(float))
    U = np.full((n, M), np.nan); st = np.zeros(n, np.int8); nc = np.zeros(n, np.int32); nd = np.full(n, np.nan); nl = np.zeros(n, np.int32)
    backend = BACKENDS[meta.get('backend', 'KrylovRational')]
    for i in range(n):
        r = {k: A[k][i] for k in A}; r['_eprev'] = ep[i]
        u, st[i], nc[i], nd[i], nl[i] = tight_one(eq, meta['scheme'], backend, r, tol=tol)
        if u is not None: U[i] = u
    d_abs = np.linalg.norm(A['u1'][:n] - U, axis=1)
    th = float(meta.get('theta_gen') if meta.get('theta_gen') is not None else THETA_GEN)
    assert th > 0, f'{src_dir}: theta_gen {th}'
    q = d_abs / (th * ep[:n])
    sQ = np.array([max(float(np.abs(quintic_u(A['uq'][i], A['um'][i], A['un'][i], A['fq'][i], A['fm'][i], A['fn'][i], float(A['h'][i]))
                                    - hermite_u(A['un'][i], A['um'][i], A['fn'][i], A['fm'][i], float(A['h'][i]))).max()), 1e-300) for i in range(n)])
    d_tgt = np.sqrt(np.mean(((A['u1'][:n] - U) / sQ[:, None]) ** 2, axis=1))       # the noise in the trainer's target units (u - u_Q)/s_Q
    _write_npz(os.path.join(out_dir, NPZ), dict(u1_tight=U, tight_ok=np.isin(st, OK_STATUS), tight_status=st, tight_ncorr=nc, tight_nd=nd, tight_nLrefresh=nl, e_prev=ep[:n], d_abs=d_abs,
                                                 d_rel=d_abs / np.maximum(np.linalg.norm(U, axis=1), 1e-300), q_noise=q, d_target_rms=d_tgt, src_idx=np.arange(n)))
    tm.update(nrecords=int(n), n_ok=int(np.isin(st, OK_STATUS).sum()), n_newton_switch=int((st == 4).sum()), status_counts={STATUS[k]: int((st == k).sum()) for k in STATUS if (st == k).any()},
              ncorr_mean=float(nc.mean()) if n else 0.0, wall=time.time() - t0, wall_per_record=(time.time() - t0) / max(n, 1), complete=True, date=time.strftime('%Y-%m-%d %H:%M'))
    _write_json(om, tm)
    if verbose: print(f"  {meta['label']}: {tm['n_ok']}/{n} tight ({tm['status_counts']}), {tm['wall']:.1f}s", flush=True)
    return tm

def _write_json(path, obj):
    tmp = path + '.tmp'; json.dump(obj, open(tmp, 'w'), indent=1, default=str); os.replace(tmp, path)
def _write_npz(path, arrays):
    tmp = path + '.tmp.npz'; np.savez_compressed(tmp, **arrays); os.replace(tmp, path)

def regen_index(split, i, tol=TIGHT_TOL, verbose=True):
    """setting i of splits.settings(split) (the index of orcd_generate.sbatch): every rung that has a records folder"""
    check_split(split); f, kw, lad = splits.settings(split)[i]; out = []
    if lad and lad[0] == 'tol': return out
    eq = splits.make_equation(f, kw)
    for Nt in lad:
        d = os.path.join(paths.data_dir(split, f), run_label(eq, Nt=Nt))
        if not os.path.exists(os.path.join(d, 'meta.json')):
            if verbose: print(f'  {os.path.basename(d)}: no source records folder (run not generated): skipped', flush=True)
            continue
        out.append(regen_folder(d, tol=tol, verbose=verbose))
    return out

def load_field(src_dir):
    """the tight field of one records folder: (u1_tight [nrec, n], ok [nrec]); FileNotFoundError when not regenerated"""
    p = os.path.join(tight_dir_of(src_dir), NPZ)
    if not os.path.exists(p): raise FileNotFoundError(f'no tight targets for {src_dir} (expected {p}): run tight_targets regen first')
    with np.load(p) as z: return z['u1_tight'], z['tight_ok']

def _folders(split):
    for sp in [s.strip() for s in split.split(',') if s.strip()]:
        check_split(sp); base = paths.data_dir(sp)
        if not os.path.isdir(base): continue
        for fam in sorted(os.listdir(base)):
            fd = os.path.join(base, fam)
            if not os.path.isdir(fd): continue
            for lab in sorted(os.listdir(fd)):
                d = os.path.join(fd, lab)
                if os.path.exists(os.path.join(d, 'meta.json')): yield sp, fam, d

def noise_table(split, max_records=None, seed=0, write=True):
    """the target-noise size per (family, M, Nt) on ONE stated population (lesson L001): the records the trainer reads,
    datasets.load_for_training(split, max_records, seed, target='u1_tight') = iter_records(attach='u1_tight') after clean()
    and the tight-ok drop (max_records None: every clean record; K: the trainer's balanced subsample, same seed and policy),
    restricted to records with an e_prev (R16: the previous record is the previous constant step); records without e_prev
    are only counted. Columns, all on that population: q = ||u_1 - u_1,tight|| / (theta_gen e_prev) = the target noise in
    stop-tolerance units (R16's non-rate ratio; the production stop is rate-aware, min(1, rho) ||du|| <= theta e_prev, so
    q <~ 1/(1 - rho) by construction; q is NOT a zero-correction fraction); frac_above_tol = fraction with q > 1 (above the
    non-rate stop tolerance); rel = ||u_1 - u_1,tight|| / ||u_1,tight||; tgt = rms of the noise in the trainer's target
    units (u - u_Q)/s_Q. Written to results/<stage>/{csv,md}/ML1e/tight_noise_<split>[_K<K>].{csv,md}."""
    from . import datasets
    stream, info, _ = datasets.load_for_training(split, max_records=max_records, seed=seed, target='u1_tight', keys=('un', 'um', 'u1', 'h', 't'))
    cells = {}; Z = {}
    for r in stream:
        d = r['_folder']
        if d not in Z:
            with np.load(os.path.join(tight_dir_of(d), NPZ)) as z: Z = {d: {k: z[k] for k in ('e_prev', 'd_rel', 'd_target_rms', 'tight_status', 'tight_ncorr', 'q_noise')}}
        z = Z[d]; i = int(r['_idx'])
        c = cells.setdefault((str(r['kind']), int(r['M']), int(r['N'])), dict(q=[], rel=[], tgt=[], nc=[], n=0, n_noep=0, n_nsw=0))
        if not np.isfinite(z['e_prev'][i]): c['n_noep'] += 1; continue
        c['n'] += 1; c['q'].append(float(z['q_noise'][i])); c['rel'].append(float(z['d_rel'][i])); c['tgt'].append(float(z['d_target_rms'][i]))
        c['nc'].append(int(z['tight_ncorr'][i])); c['n_nsw'] += int(z['tight_status'][i] == 4)
    st = lambda v, f: float(f(v)) if len(v) else math.nan
    rows = []
    for (fam, M, Nt) in sorted(cells):
        c = cells[(fam, M, Nt)]
        rows.append(dict(family=fam, M=M, Nt=Nt, n=c['n'], n_no_eprev=c['n_noep'], n_newton_switch=c['n_nsw'],
                         q_med=st(c['q'], np.median), q_p95=st(c['q'], lambda v: np.percentile(v, 95)), q_max=st(c['q'], np.max),
                         frac_above_tol=st(c['q'], lambda v: np.mean(np.asarray(v) > 1.0)),
                         rel_med=st(c['rel'], np.median), rel_max=st(c['rel'], np.max), tgt_rms_med=st(c['tgt'], np.median),
                         tgt_rms_p95=st(c['tgt'], lambda v: np.percentile(v, 95)), ncorr_tight_mean=st(c['nc'], np.mean)))
    if max_records is None:
        pop = f'every clean record of {split}'; ndrop = info.get('stats', {}).get('records_dropped_tight', 0)
    else:
        pop = f"the trainer's balanced subsample K = {int(max_records)} of {split} (seed {seed}; {info.get('n_selected')} selected of {info.get('n_available')})"; ndrop = info.get('n_dropped_tight', 0)
    if write and rows:
        stage = paths.stage_of_split(split); tag = split.replace(',', '+') + ('' if max_records is None else f'_K{int(max_records)}')
        import csv
        cp = paths.results_file(stage, f'tight_noise_{tag}.csv', 'ML1e')
        with open(cp, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        mdp = paths.results_file(stage, f'tight_noise_{tag}.md', 'ML1e')
        with open(mdp, 'w') as fh:
            fh.write(f'Target noise of the production predictor target u_1 (stop theta_gen = 0.1) against the tight fixed point (stop ||du|| <= {TIGHT_TOL:g} (1 + ||u||)), split {split}.\n'
                     f'Population (every column): {pop}, read through iter_records(attach=u1_tight) after clean() and the tight-ok drop '
                     f'({ndrop} dropped by the tight solve), restricted to records with an e_prev ("no e_prev": counted, not used).\n'
                     'q = target noise in stop-tolerance units = ||u_1 - u_1,tight|| / (theta_gen e_prev) (R16 non-rate ratio). The production stop is rate-aware, '
                     'min(1, rho) ||du|| <= theta e_prev, so q <~ 1/(1 - rho) by construction; q is not a zero-correction fraction. '
                     'frac above tol = fraction with q > 1 (above the non-rate stop tolerance). rel = ||u_1 - u_1,tight|| / ||u_1,tight||; '
                     'tgt = rms of the noise in target units (u - u_Q)/s_Q.\n\n')
            fh.write('| family | M | Nt | n | no e_prev | Newton sw. | q med | q p95 | q max | frac above tol | rel med | rel max | tgt rms med | tgt rms p95 | corr/step |\n|' + '---|' * 15 + '\n')
            for r in rows:
                fh.write('| ' + ' | '.join(str(r[k]) if isinstance(r[k], (int, str)) else f'{r[k]:.3g}' for k in ('family', 'M', 'Nt', 'n', 'n_no_eprev', 'n_newton_switch', 'q_med', 'q_p95', 'q_max', 'frac_above_tol', 'rel_med', 'rel_max', 'tgt_rms_med', 'tgt_rms_p95', 'ncorr_tight_mean')) + ' |\n')
        print('written', cp, mdp)
    return rows

def qc(split):
    """runs with records / regenerated (complete, same source sha) / missing / with failed records"""
    n_src = n_done = n_stale = 0; missing = []; nrec = nok = 0
    for sp, fam, d in _folders(split):
        m = json.load(open(os.path.join(d, 'meta.json')))
        if not m.get('finished') or not m.get('nrecords'): continue
        n_src += 1; om = os.path.join(tight_dir_of(d), META)
        if not os.path.exists(om): missing.append(os.path.basename(d)); continue
        t = json.load(open(om))
        if not t.get('complete') or t.get('src_records_sha256') != _sha(os.path.join(d, 'records.npz')): n_stale += 1; missing.append(os.path.basename(d)); continue
        n_done += 1; nrec += t.get('nrecords', 0); nok += t.get('n_ok', 0)
    print(f'{split}: {n_done} of {n_src} runs with records regenerated ({n_stale} stale), {nok} of {nrec} records tight-converged; missing {len(missing)}')
    for lab in missing[:20]: print('  missing', lab)
    return dict(src=n_src, done=n_done, stale=n_stale, missing=missing, records=nrec, ok=nok)

if __name__ == '__main__':
    cmd = sys.argv[1]; args = sys.argv[2:]
    def opt(name, default, cast=str): return cast(args[args.index(name) + 1]) if name in args else default
    if cmd == 'regen_index': regen_index(args[0], int(args[1]))
    elif cmd == 'regen_folder': regen_folder(args[0], limit=opt('--limit', None, int), force='--force' in args)
    elif cmd == 'noise': noise_table(args[0], max_records=opt('--max-records', None, lambda v: int(float(v))), seed=opt('--seed', 0, int))
    elif cmd == 'qc': sys.exit(0 if not qc(args[0])['missing'] else 3)
    elif cmd == 'array_plan':
        from .datasets import array_plan
        check_split(args[0])
        for r in array_plan(args[0], chunk=opt('--chunk', 400, int), time_small=opt('--time', '02:00:00'), time_huge='12:00:00'):
            print(r['chunk'], r['mem'], r['time'], r['offset'], r['stride'], r['ntasks'], f"{r['first']}-{r['last']}")
    else: raise SystemExit(f'unknown command {cmd}')
