"""ml3d/v3/train.py -- THE training code of the 3-D generation (JAX + Flax + optax): N_2 (step-2 pass-correction net) and
N_3 (step-3 estimator net), from the records of ml3d/v3/data.py, with or without the in-loop records.  Port of HOI
ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/train.py (torch); same targets, weights, selection and manifest fields.

N_2  sample = one pass record on the FULL periodic grid (no crops: Sanaa 2026-10-22; ml3d/lazy3d.py builds each sample
     from its record when its batch is drawn, and refuses any array that is not the run's full (N, N, N) grid);
     target per cell and field  y = (u* - u^(k) - dup_k) / s,  s = max(q, 1e-3) max|dup_k| (per field)
     records with the placeholder rate (q >= 0.999: pass 0 of a run's first step) are left out (1-D rule), and so are
     records whose fixed-point floor makes u* unfit as a target (--floor-rule: 'both' (default) = the plan's step rule
     floor > 1e-3 theta e_prev OR the per-pass rule floor > 1e-3 q |dup_k|_w; 'step', 'pass', 'none');
     loss  mean of w (net - y)^2, w = max(q, 1e-2) / mean over the training samples (--rate-weight; unweighted otherwise);
     validation loss weighted the same way; Adam (coupled L2 1e-6), lr 2e-3, schedule 'step3' (x0.3 every epochs // 3: the
     torch StepLR of 1-D), batch 32, early stopping on the validation loss (patience 40).
N_3  target log10(e_sharp / e_bound) from the 9 scalars of features3d.est_features (computed IN-RUN by the generator with
     the same function the scheme uses; --recompute rebuilds them from the stored alpha fields on the 1-in-5 subsample),
     standardised by the training mean / std (mu, sd); loss mse; batch 64; the scheme uses e_bound 10^min(0, net).
Manifest (<models>/<name>/manifest.json): the 1-D fields (kind, arch, cin, cout, features_version, channels, consts | mu/sd,
macs_per_point | macs, target, loss, data, epochs, best_epoch, best_val, history, band_table, seed, train_device, date) plus
framework 'jax-flax', variant, nconst, const_names, film_hidden, receptive_field, params, xla_flags.
Records whose float64 values are non-finite or overflow float32 are dropped and counted (manifest data.n_dropped_*).

  python -B -m ml3d.v3.train N2 <name> --root DATA --models MODELS [--arch dil4] [--variant full|sep] [--train train]
        [--val val] [--loop] [--rate-weight] [--cases tgv,kh] [--per-run 6] [--kmax 6] [--epochs 120] [--seed 0]
        [--schedule step3|drop80|cosine|constant] [--device auto|gpu|cpu] [--resume | --fresh]
        [--floor-rule both|step|pass|none] [--q-source rate|q_in]
  python -B -m ml3d.v3.train N3 <name> --root DATA --models MODELS [--per-run 40] [--epochs 400] [--recompute] ...
--loop: the '<split>_loop' records are added to both training and validation."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d import features3d as F  # noqa: E402
from ml3d import io3d, leak3d  # noqa: E402

BANDS = ((0.0, 1e-2), (1e-2, 1e-1), (1e-1, 0.4), (0.4, 1.0))
_F32 = float(np.finfo(np.float32).max)


def _cast32(a):
    """float64 -> float32, or None when non-finite or beyond the float32 range (no blind cast; 1-D _cast32)"""
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)) or (a.size and float(np.abs(a).max()) > _F32):
        return None
    return a.astype(np.float32)


def _splits(s):
    return [x.strip() for x in s.split(',') if x.strip()]


# ------------------------------------------------------------------------------------------------ loaders
def load_passes(splits_csv, root, cases=None, Ns=None, per_run=None, kmax=None, seed=0):
    """pass rows of the splits as dicts (io3d.RunReader.pass_row + case, label, N); per_run: at most that many rows per run
    (a seeded random subset among k <= kmax)"""
    rng = np.random.default_rng(seed)
    out = []
    for sp in _splits(splits_csv):
        for case, lab, d, m in io3d.runs(root, sp, cases, Ns) or []:
            if not m.get('finished') or not m.get('n_pass_records'):
                continue
            R = io3d.RunReader(d)
            k = np.array(R.arr('p_k'))
            idx = np.arange(len(k)) if kmax is None else np.nonzero(k <= kmax)[0]
            if per_run is not None and len(idx) > per_run:
                idx = np.sort(rng.choice(idx, per_run, replace=False))
            for i in idx:
                r = R.pass_row(int(i))
                r.update(case=case, label=lab, N=m.get('setting', {}).get('N'), split=sp)
                out.append(r)
            R.close()
    return out


def load_pass_refs(splits_csv, root, cases=None, Ns=None, per_run=None, kmax=None, seed=0):
    """the pass rows of the splits as SCALAR dicts (no fields: the samples are built lazily, ml3d/lazy3d.PassSamples) with
    '_dir', '_i', 'N', 'case', 'label', 'split'; per_run: at most that many rows per run (seeded, among k <= kmax)"""
    rng = np.random.default_rng(seed)
    out = []
    for sp in _splits(splits_csv):
        for case, lab, d, m in io3d.runs(root, sp, cases, Ns) or []:
            if not m.get('finished') or not m.get('n_pass_records'):
                continue
            R = io3d.RunReader(d)
            k = np.array(R.arr('p_k'))
            idx = np.arange(len(k)) if kmax is None else np.nonzero(k <= kmax)[0]
            if per_run is not None and len(idx) > per_run:
                idx = np.sort(rng.choice(idx, per_run, replace=False))
            sc = {key: np.array(R.arr('p_' + key)) for key in io3d.PASS_SCALAR_KEYS if R.arr('p_' + key) is not None}
            vc = {key: np.array(R.arr('p_' + key)) for key in io3d.PASS_VECTOR_KEYS if R.arr('p_' + key) is not None}
            for i in idx:
                r = {key: float(v[i]) for key, v in sc.items()}
                r.update({key: v[i] for key, v in vc.items()})
                r.update(_dir=d, _i=int(i), case=case, label=lab, N=m.get('setting', {}).get('N'), split=sp)
                out.append(r)
            R.close()
    return out


def load_steps(splits_csv, root, cases=None, Ns=None, per_run=None, seed=0, with_fields=False):
    """[(meta, scalars dict, [field dicts or None])] per run"""
    rng = np.random.default_rng(seed)
    out = []
    for sp in _splits(splits_csv):
        for case, lab, d, m in io3d.runs(root, sp, cases, Ns) or []:
            if not m.get('finished') or not m.get('n_step_records'):
                continue
            R = io3d.RunReader(d)
            S = R.step_scalars()
            n = len(S['h'])
            idx = np.arange(n)
            if per_run is not None and n > per_run:
                idx = np.sort(rng.choice(n, per_run, replace=False))
            S = {k: v[idx] for k, v in S.items()}
            fl = None
            if with_fields:
                fl = [R.step_fields(int(fr)) if fr >= 0 else None for fr in S['field_row']]
            R.close()
            out.append((dict(m, case=case, label=lab, split=sp, _dir=d), S, fl))
    return out


# ------------------------------------------------------------------------------------------------ N_2
def _row_scales(r, q):
    return dict(sd=r['sd'], su=r['su'], kmax=r['kmax'], vmax=r['vmax'], q=max(q, 1e-3), craw=r['craw'])


FLOOR_RULES = ('both', 'step', 'pass', 'none')


def floor_excluded(r, rule='both'):
    """True when a pass row's fixed-point floor makes it unfit as a target (io3d floor flags; rule 'both' = the plan's
    step rule D10 OR the per-pass rule)"""
    st = bool(r.get('floor_bad', 0.0))
    pa = bool(r.get('floor_pass_bad', 0.0)) if np.isfinite(r.get('floor_pass_bad', 0.0)) else False
    return {'both': st or pa, 'step': st, 'pass': pa, 'none': False}[rule]


def consts_n2(rows, kmax=None, floor_rule='both', q_source='rate'):
    """(mu, sd) of the 4 constants over the training rows (raw values as stored, before standardisation; with q_source
    'q_in' the log10 q column follows row_q)"""
    C = [np.concatenate([np.asarray(r['craw'], dtype=float)[:3], [np.log10(max(row_q(r, q_source)[0], 1e-3))]])
         for r in rows if (kmax is None or int(r['k']) <= kmax) and float(r['rate']) < 0.999
         and not floor_excluded(r, floor_rule)]
    C = np.array(C, dtype=np.float64)
    if not len(C):
        raise ValueError('N2: no training pass records after the kmax / q < 0.999 / floor filters')
    C = C[np.all(np.isfinite(C), axis=1)]
    if not len(C):
        raise ValueError('N2: every training record has a non-finite constant')
    return C.mean(0), C.std(0) + 1e-12


Q_SOURCES = ('rate', 'q_in')


def row_q(r, q_source='rate'):
    """the contraction rate a pass row is trained with.  'rate' (default, 1-D parity): r['rate'] (on pass 0 the carried
    min(1, crate_p)); 'q_in': the rate the scheme actually FED the net (the last measured secant rate on pass 0), recorded
    only when a net was in the loop -- NaN otherwise, then 'rate' is used (counted).  Decision for Sanaa."""
    if q_source == 'q_in':
        qi = float(r.get('q_in', float('nan')))
        if np.isfinite(qi):
            return qi, True
    return float(r['rate']), False


def build_n2(rows, consts, kmax=None, dropped=None, floor_rule='both', q_source='rate'):
    """(X list (17, c, c, c), C list (4,), Y list (5, c, c, c), Q array, N array) -- one sample per crop"""
    X, C, Y, Q, Ns = [], [], [], [], []
    nbad = nfloor = 0
    for r in rows:
        if kmax is not None and int(r['k']) > kmax:
            continue
        q, used_qin = row_q(r, q_source)
        if float(r['rate']) >= 0.999:                     # the placeholder pass (1-D rule), whatever the q source
            continue
        if q_source == 'q_in' and not used_qin and dropped is not None:
            dropped['q_in_missing'] = dropped.get('q_in_missing', 0) + 1
        if floor_excluded(r, floor_rule):
            nfloor += 1
            continue
        sc = _row_scales(r, q)
        if q_source == 'q_in':                            # the raw constant log10 q follows the q actually used
            sc['craw'] = np.concatenate([np.asarray(r['craw'], dtype=float)[:3], [np.log10(max(q, 1e-3))]])
        dx = tuple(r['dx'])
        from ml3d.lazy3d import assert_full
        for key in ('u', 'du', 'dstar', 'dup', 'kappa', 'vel'):
            assert_full(r[key], r.get('N') or np.shape(r['u'])[-1], 'pass record %s' % key)
        dp = None if r['dup_prev'] is None else r['dup_prev'].astype(np.float64)
        du = r['du'].astype(np.float64)                     # u^(k) - u_n (formed in float64 at write time)
        x, c, s = F.pass_channels(r['dup'].astype(np.float64), dp, du, np.zeros_like(du), r['kappa'].astype(np.float64),
                                  r['vel'].astype(np.float64), float(r['h']), dx, consts, rate=q, xp=np, scales=sc)
        y = F.n2_target(r['dstar'].astype(np.float64), np.zeros_like(du), r['dup'].astype(np.float64), s, xp=np)
        x32, c32, y32 = _cast32(x), _cast32(c), _cast32(y)
        if x32 is None or c32 is None or y32 is None:
            nbad += 1
            continue
        X.append(x32)
        C.append(c32)
        Y.append(y32)
        Q.append(q)
        Ns.append(r.get('N') or 0)
    if dropped is not None:
        dropped['nonfinite'] = dropped.get('nonfinite', 0) + nbad
        dropped['floor_bad'] = dropped.get('floor_bad', 0) + nfloor
    return X, C, Y, np.array(Q), np.array(Ns)


def _predict(net, X, C, chunk=16):
    import jax.numpy as jnp
    out = []
    for i in range(0, len(X), chunk):
        xb = jnp.asarray(np.stack(X[i:i + chunk]))
        cb = None if C is None else jnp.asarray(np.stack(C[i:i + chunk]))
        out.append(np.asarray(net.apply_batch(net.params, xb, cb), dtype=np.float64))
    return np.concatenate(out) if out else np.zeros((0,))


def band_table_lazy(net, G, chunk=4):
    """band_table over lazy groups (ml3d/lazy3d.PassSamples): the same numbers, the samples built per chunk"""
    import jax.numpy as jnp
    res, tot, Q, Ns = [], [], [], []
    for g in G:
        for i in range(0, len(g), chunk):
            idx = np.arange(i, min(i + chunk, len(g)))
            X, C, Y, _ = g.get(idx)
            P = np.asarray(net.apply_batch(net.params, jnp.asarray(X), jnp.asarray(C)), dtype=np.float64)
            for p, y in zip(P, Y):
                res.append(float(np.mean((p - y) ** 2)))
                tot.append(float(np.mean(np.asarray(y, dtype=np.float64) ** 2)))
            Q += list(g.q[idx])
            Ns += list(g.N[idx])
    return _bands(np.array(res), np.array(tot), np.array(Q), np.array(Ns))


def _bands(res, tot, Q, Ns):
    out = {}
    for N in sorted(set(Ns.tolist())) + ['all']:
        m0 = (Ns == N) if N != 'all' else np.ones(len(Ns), bool)
        row = {}
        for lo, hi in BANDS:
            m = m0 & (Q >= lo) & (Q < hi)
            den = float(tot[m].mean()) if m.sum() else 0.0
            row['q[%g,%g)' % (lo, hi)] = (float(1 - res[m].mean() / den) if m.sum() and den > 0 and np.isfinite(den)
                                          else None, int(m.sum()))
        out[str(N)] = row
    return out


def band_table(net, X, C, Y, Q, Ns):
    """explained variance of the N_2 target by contraction-rate band (and by N): the screening test"""
    P = _predict(net, X, C)
    res = np.array([float(np.mean((p - y) ** 2)) for p, y in zip(P, Y)])
    tot = np.array([float(np.mean(np.asarray(y, dtype=np.float64) ** 2)) for y in Y])
    out = {}
    for N in sorted(set(Ns.tolist())) + ['all']:
        m0 = (Ns == N) if N != 'all' else np.ones(len(Ns), bool)
        row = {}
        for lo, hi in BANDS:
            m = m0 & (Q >= lo) & (Q < hi)
            den = float(tot[m].mean()) if m.sum() else 0.0
            row['q[%g,%g)' % (lo, hi)] = (float(1 - res[m].mean() / den) if m.sum() and den > 0 and np.isfinite(den)
                                          else None, int(m.sum()))
        out[str(N)] = row
    return out


def _model_dir(models, name):
    if not models:
        raise SystemExit('--models (or env ML3D_MODELS) is required')
    return os.path.join(models, name)


def train_n2(name, root, models, arch='dil4', variant='full', train_split='train', val_split='val', cases=None, Ns=None,
             per_run=6, kmax=6, epochs=120, rate_weight=True, loop=False, seed=0, schedule='step3', device='auto',
             resume=False, fresh=False, floor_rule='both', q_source='rate', log=sys.stdout):
    from ml3d import fit3d, models3d
    tr_s = ','.join([train_split] + ([train_split + '_loop'] if loop else []))
    va_s = ','.join([val_split] + ([val_split + '_loop'] if loop else []))
    print(leak3d.check_training(tr_s, va_s), file=log, flush=True)
    from ml3d.lazy3d import PassSamples, by_shape
    tr = load_pass_refs(tr_s, root, cases, Ns, per_run, kmax, seed)
    va = load_pass_refs(va_s, root, cases, Ns, per_run, kmax, seed)
    consts = consts_n2(tr, kmax, floor_rule, q_source)
    dtr, dva = {}, {}

    def keep(refs, dropped):                              # the 1-D filters on the scalars: k <= kmax, placeholder q, floor
        out = []
        for r in refs:
            if (kmax is not None and int(r['k']) > kmax) or float(r['rate']) >= 0.999:
                continue
            if floor_excluded(r, floor_rule):
                dropped['floor_bad'] = dropped.get('floor_bad', 0) + 1
                continue
            out.append(r)
        return out
    qf = lambda r: row_q(r, q_source)[0]                  # noqa: E731
    G = by_shape(PassSamples, keep(tr, dtr), consts, qf)
    Gv = by_shape(PassSamples, keep(va, dva), consts, qf)
    dtr['nonfinite'] = sum(g.n_dropped for g in G)
    dva['nonfinite'] = sum(g.n_dropped for g in Gv)
    print('N2 %s: dropped train %s, val %s' % (name, dtr, dva), file=log, flush=True)
    n_tr, n_va = sum(len(g) for g in G), sum(len(g) for g in Gv)
    if not n_tr:
        raise ValueError('N2 %s: empty training set (%d rows read from %s)' % (name, len(tr), tr_s))
    if not n_va:
        raise ValueError('N2 %s: empty validation set (%d rows read from %s)' % (name, len(va), va_s))
    Qall = np.concatenate([g.q for g in G])
    wmean = float(np.mean(np.maximum(Qall, 1e-2))) if rate_weight else 1.0
    for g in G + Gv:                                      # w = max(q, 1e-2) / mean over the TRAINING samples (1-D)
        g.w = (np.maximum(g.q, 1e-2) / wmean if rate_weight else np.ones(len(g))).astype(np.float32)
    cin = G[0].sample(0)[0].shape[0]
    net = models3d.build('N2', arch, cin, 5, variant, nconst=len(F.N2_CONSTS), seed=seed, name=name)
    d = _model_dir(models, name)
    st, done = fit3d.resume_setup(d, resume, fresh)
    if done is not None:
        return None, done
    print('N2 %s (%s/%s, %d MAC/cell, RF %d): train %d full-field samples, val %d; loop=%s rate_weight=%s' % (
        name, arch, variant, net.meta['macs_per_point'], net.meta['receptive_field'], n_tr, n_va, loop, rate_weight),
        file=log, flush=True)
    os.makedirs(d, exist_ok=True)
    info = fit3d.fit(net, G, Gv, epochs, lr=2e-3, wd=1e-6,
                     batch=32, patience=40, schedule=schedule, seed=seed, log=log, device=device, state_path=st,
                     resume=resume, config_extra=dict(kind='N2', arch=arch, variant=variant, rate_weight=rate_weight,
                                                      loop=loop, per_run=per_run, kmax=kmax))
    bt = band_table_lazy(net, Gv)
    meta = dict(kind='N2', arch=arch, variant=variant, cin=int(cin), cout=5, nconst=len(F.N2_CONSTS),
                features_version=F.FEATURES_VERSION['N2'], channels=list(F.N2_CHANNELS), const_names=F.N2_CONSTS,
                consts=(consts[0].tolist(), consts[1].tolist()), macs_per_point=net.meta['macs_per_point'],
                target='(u*-u^(k)-dup)/s, s = max(q,1e-3) max|dup| per field',
                loss='mse weighted by max(q,1e-2)' if rate_weight else 'mse',
                data=dict(train=tr_s, val=va_s, cases=cases, N=Ns, per_run=per_run, kmax=kmax, loop=loop, n_train=n_tr,
                          n_val=n_va, full_fields=True, n_dropped_train=dtr.get('nonfinite', 0), n_dropped_val=dva.get('nonfinite', 0),
                          n_floor_bad_train=dtr.get('floor_bad', 0), n_floor_bad_val=dva.get('floor_bad', 0), root=root,
                          floor_rule=floor_rule, q_source=q_source, n_q_in_missing_train=dtr.get('q_in_missing', 0)),
                epochs=epochs, best_epoch=info['best_epoch'], best_val=info['best_val'], history=info['history'],
                band_table=bt, seed=seed, train_device=info['device'], xla_flags=info['xla_flags'], tf32=dict(note='JAX/XLA: no TF32 switch; XLA_FLAGS recorded', xla_flags=info['xla_flags']), schedule=schedule,
                date=time.strftime('%Y-%m-%d %H:%M'), complete=True)
    models3d.save_net(d, net, meta)
    print('N2 %s: val %.4e at epoch %d; band table (all): %s; saved %s' % (
        name, info['best_val'], info['best_epoch'],
        [(k, None if v[0] is None else round(v[0], 2)) for k, v in bt['all'].items()], d), file=log, flush=True)
    return net, meta


# ------------------------------------------------------------------------------------------------ N_3
def build_n3(groups, recompute=False, ewom=F.EWOM_RHEM3, dropped=None):
    """(X (n, 9), Y (n, 1)) float32 from step scalars; steps without a positive finite e_sharp / e_bound are skipped (1-D),
    non-finite / overflowing ones dropped and counted"""
    X, Y = [], []
    nbad = 0
    for m, S, fl in groups:
        wl = (m.get('fields') or {}).get('w')
        w = None if wl is None else np.asarray(wl, dtype=np.float64).reshape((-1, 1, 1, 1))
        for i in range(len(S['h'])):
            es_, eb_ = float(S['e_sharp'][i]), float(S['e_bound'][i])
            if not (np.isfinite(es_) and es_ > 0 and eb_ > 0):
                continue
            if recompute:
                if fl is None or fl[i] is None:
                    continue
                dx = tuple(S['dx'][i])
                f, eb, _ = F.est_features(fl[i]['alpha'].astype(np.float64), float(S['h'][i]),
                                          fl[i]['kappa'].astype(np.float64), dx, w, ewom=ewom, xp=np)
                f = np.asarray(f)
            else:
                f = np.asarray(S['feats'][i], dtype=np.float64)
            y = np.log10(es_) - f[0]                     # log10(e_sharp / e_bound), e_bound of the features (1-D)
            if np.all(np.isfinite(f)) and np.isfinite(y) and float(np.abs(f).max()) <= _F32:
                X.append(f)
                Y.append([y])
            else:
                nbad += 1
    if dropped is not None:
        dropped['nonfinite'] = dropped.get('nonfinite', 0) + nbad
    return (np.array(X, dtype=np.float32).reshape(-1, len(F.N3_FEATURES)), np.array(Y, dtype=np.float32).reshape(-1, 1))


def train_n3(name, root, models, train_split='train', val_split='val', cases=None, Ns=None, per_run=40, epochs=400, seed=0,
             recompute=False, schedule='step3', batch=64, patience=40, device='auto', resume=False, fresh=False,
             generation='v3', log=sys.stdout):
    from ml3d import fit3d, models3d
    print(leak3d.check_training(train_split, val_split), file=log, flush=True)
    dtr, dva = {}, {}
    X, Y = build_n3(load_steps(train_split, root, cases, Ns, per_run, seed, recompute), recompute, dropped=dtr)
    Xv, Yv = build_n3(load_steps(val_split, root, cases, Ns, per_run, seed, recompute), recompute, dropped=dva)
    if not len(X):
        raise ValueError('N3 %s: empty training set (split %s)' % (name, train_split))
    if not len(Xv):
        raise ValueError('N3 %s: empty validation set (split %s)' % (name, val_split))
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xs, Xvs = (X - mu) / sd, (Xv - mu) / sd
    net = models3d.build('N3', seed=seed, name=name)
    d = _model_dir(models, name)
    st, done = fit3d.resume_setup(d, resume, fresh)
    if done is not None:
        return None, done
    os.makedirs(d, exist_ok=True)
    print('N3 %s: train %d steps val %d; target rms %.3f' % (name, len(X), len(Xv), float(np.sqrt(np.mean(Y.astype(np.float64) ** 2)))),
          file=log, flush=True)
    G = [(Xs.astype(np.float32), None, Y, np.ones(len(Xs), np.float32))]
    Gv = [(Xvs.astype(np.float32), None, Yv, np.ones(len(Xvs), np.float32))]
    info = fit3d.fit(net, G, Gv, epochs, lr=2e-3, wd=1e-6, batch=batch, patience=patience, schedule=schedule, seed=seed,
                     log=log, device=device, state_path=st, resume=resume,
                     config_extra=dict(kind='N3', recompute=recompute, generation=generation))
    rms = float(np.sqrt(info['best_val']))
    meta = dict(kind='N3', arch='mlp', cin=int(X.shape[1]), cout=1, features_version=F.FEATURES_VERSION['N3'],
                features=F.N3_FEATURES, mu=mu.tolist(), sd=sd.tolist(), macs=net.meta['macs'], target='log10(e_sharp/e_bound)',
                loss='mse', data=dict(train=train_split, val=val_split, cases=cases, N=Ns, per_run=per_run, n_train=len(X),
                                      n_val=len(Xv), n_dropped_train=dtr.get('nonfinite', 0),
                                      n_dropped_val=dva.get('nonfinite', 0), recompute=recompute, root=root),
                epochs=epochs, best_epoch=info['best_epoch'], best_val=info['best_val'], val_rms_log=rms,
                history=info['history'], seed=seed, train_device=info['device'], xla_flags=info['xla_flags'], tf32=dict(note='JAX/XLA: no TF32 switch; XLA_FLAGS recorded', xla_flags=info['xla_flags']),
                schedule=schedule, generation=generation, date=time.strftime('%Y-%m-%d %H:%M'), complete=True)
    models3d.save_net(d, net, meta)
    print('N3 %s: val mse %.4e (rms log10 ratio %.3f) at epoch %d; saved %s' % (name, info['best_val'], rms,
                                                                                info['best_epoch'], d), file=log, flush=True)
    return net, meta


def _cli(a):
    if not a or a[0] in ('-h', '--help') or '--help' in a:
        print(__doc__)
        raise SystemExit(0)
    from ml3d import fit3d
    fit3d.deterministic_env()
    kind, name = a[0], a[1]

    def opt(k, d, f=str):
        return f(a[a.index(k) + 1]) if k in a else d
    root = opt('--root', os.environ.get('ML3D_DATA'))
    models = opt('--models', os.environ.get('ML3D_MODELS'))
    cs = opt('--cases', None)
    cs = cs.split(',') if cs else None
    Ns = opt('--N', None)
    Ns = [int(x) for x in Ns.split(',')] if Ns else None
    kw = dict(train_split=opt('--train', 'train'), val_split=opt('--val', 'val'), cases=cs, Ns=Ns, seed=opt('--seed', 0, int),
              device=opt('--device', 'auto'), resume='--resume' in a, fresh='--fresh' in a,
              schedule=opt('--schedule', 'step3'))
    if kind == 'N2':
        train_n2(name, root, models, opt('--arch', 'dil4'), opt('--variant', 'full'), per_run=opt('--per-run', 6, int),
                 kmax=opt('--kmax', 6, int), epochs=opt('--epochs', 120, int), rate_weight='--rate-weight' in a,
                 loop='--loop' in a, floor_rule=opt('--floor-rule', 'both'), q_source=opt('--q-source', 'rate'), **kw)
    elif kind == 'N3':
        train_n3(name, root, models, per_run=opt('--per-run', 40, int), epochs=opt('--epochs', 400, int),
                 recompute='--recompute' in a, **kw)
    else:
        raise SystemExit('train: kind must be N2 or N3, got %r' % kind)


if __name__ == '__main__':
    _cli(sys.argv[1:])
