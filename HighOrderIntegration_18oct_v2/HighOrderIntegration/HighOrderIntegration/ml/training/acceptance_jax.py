"""ml/training/acceptance_jax.py — the D.5 checks of the JAX trainer and the marker file that gates the JAX trainers.

  python -m HighOrderIntegration.ml.training.acceptance_jax roundtrip [--file <weights.pkl> --arch <name>]
                                                                                 -> results/training/json/D5/D5_roundtrip.json
  python -m HighOrderIntegration.ml.training.acceptance_jax seeds <numpy|jax> <est|pred> [--workers W]
                                                                                 -> results/training/json/D5/D5_seeds_<fw>_<net>.json
  python -m HighOrderIntegration.ml.training.acceptance_jax compare              -> results/training/json/D5/D5_seedspread.json
  python -m HighOrderIntegration.ml.training.acceptance_jax mark [--d53 <json>]  -> $HOI_MODELS/D5_ACCEPTED.json only if all pass
  python -m HighOrderIntegration.ml.training.acceptance_jax check-marker         -> exit 0 iff the marker is valid for THIS code/data

  python -m HighOrderIntegration.ml.training.acceptance_jax fixed-epoch <est|pred>  -> D5_fixed_epoch.json + D5_fixed_epoch_<net>.csv

D.5.2 (Sanaa ruling 19 Oct, R1; replaces the 18 Oct 1e-10-at-every-epoch rule): numpy and JAX trainers on the SAME
regenerated legacy data. PASS per net iff
  (1) FIXED-EPOCH CURVES MATCH (curve_rule): 50 epochs, no early stopping, same seed, same init and batch order, each
      framework loading the data through its own code path, inputs identical, all values finite. The gate also trains a
      CONTROL itself: JAX vs JAX with every init weight moved by one ulp (np.nextafter), same data and batch order.
      Divergence onset = the first epoch where the control gap (train or val, relative) exceeds 1e-12 (None if never).
      (a) before onset: numpy-vs-JAX train AND val gaps <= 1e-12 relative at every epoch;
      (b) from onset on: at every epoch, each gap <= max(10 x the control gap of the same curve, 1e-12); AND
  (2) the pre-registered seeds 0..4 of each framework (exact seed sets, finite values; anything else is FAIL), early
      stopped as usual, satisfy |mean_jax - mean_numpy| <= 2 sigma_numpy (sample std, ddof 1).
A JAX seed outside [min_numpy - sigma, max_numpy + sigma] is then ACCEPTED (the curves show the port is exact and the
early-stopping pick is round-off jitter) and recorded as a band exception in D5_seedspread.json and in the marker.
Metrics: estimator val rms log-error (unclipped, the trainer's), predictor val residual rms. The JAX estimator runs with
--numpy-perm (numpy permutes with default_rng(0) whatever the seed), so both spreads come from the init seed only.

The marker is BOUND (S3 review A2): it records a fingerprint = sha256 over the code the trainers depend on (git commit too
when the tree is tracked), the data roots, the record counts of every legacy split and their sha256, and the model names.
check-marker recomputes all of them and refuses on any mismatch; its path is fixed ($HOI_MODELS/D5_ACCEPTED.json).
Every D5_*.json carries the same fingerprint and mark refuses inputs made by other code or data."""
import os, sys, json, time, hashlib, subprocess, numpy as np
from ... import paths

TR = 'legacy_train_small,legacy_train_small2,legacy_burgers_small'; VA = 'legacy_val_clean,legacy_burgers_val'
LEGACY = ('legacy_train_small', 'legacy_train_small2', 'legacy_burgers_small', 'legacy_val_clean', 'legacy_burgers_val')
SEEDS = (0, 1, 2, 3, 4)                                   # pre-registered seed set (ruling 18 Oct)
METRIC = {'est': 'val_rms_log', 'pred': 'val_residual_rms'}
MODEL_NAMES = dict(legacy=['estimator3_jaxlegacy', 'predictor3_jaxlegacy'], ensemble=['estimator3_v2', 'predictor3_v2'])
MARKER = 'D5_ACCEPTED.json'

def _p(name): return os.path.join(paths.MODELS, name)
def _r(name):
    """R7: the D.5 reports (D5_*.json, D5_fixed_epoch_<net>.csv) live in results/training/<ext>/D5/; the marker
    (MARKER) stays in $HOI_MODELS beside the nets it gates (models/ is unchanged by R7)"""
    return _p(name) if name == MARKER else paths.results_file('training', name, 'D5')
def _write(name, obj):
    f = _r(name); os.makedirs(os.path.dirname(f), exist_ok=True); tmp = f + '.tmp'
    with open(tmp, 'w') as fh: json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, f); print('wrote', f); return f
def _read(name):
    with open(_r(name)) as fh: return json.load(fh)

# ---------------------------------------------------------------- fingerprint (what a marker certifies)
def code_files():
    """the code the JAX trainers and their acceptance depend on: ml/**, io/**, paths.py, the coefficient tables of features"""
    pkg = os.path.join(paths.PKG_ROOT, 'HighOrderIntegration'); out = []
    for sub in ('ml', 'io'):
        for root, dirs, files in os.walk(os.path.join(pkg, sub)):
            dirs[:] = sorted(d for d in dirs if d != '__pycache__')
            out += [os.path.join(root, f) for f in sorted(files) if f.endswith('.py')]
    out += [os.path.join(pkg, 'paths.py'), os.path.join(pkg, 'integrators', 'sanaa', 'coefficients.py')]
    return sorted(out)

def code_sha256():
    """sha256 over (relative path, content with CRLF -> LF) of code_files(): independent of checkout line endings"""
    h = hashlib.sha256(); base = paths.PKG_ROOT
    for f in code_files():
        with open(f, 'rb') as fh: b = fh.read().replace(b'\r\n', b'\n')
        h.update(os.path.relpath(f, base).replace('\\', '/').encode() + b'\0' + b + b'\0')
    return h.hexdigest()

def legacy_counts():
    from . import datasets
    c = {s: int(datasets.count_on_disk(s)) for s in LEGACY}
    return c, hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()

def git_info():
    """commit of the code that trained the net; 'tracked' False if this folder is not under git (then the hash names the
    enclosing repo, not this code)"""
    d = paths.PKG_ROOT
    def run(*a):
        try: return subprocess.run(['git', *a], cwd=d, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError): return ''
    h = run('rev-parse', 'HEAD'); st = run('status', '--porcelain', '--', '.')
    return dict(hash=h or None, tracked=bool(h) and not st.startswith('??'), dirty=bool(st))

def fingerprint():
    c, ch = legacy_counts()
    return dict(code_sha256=code_sha256(), git=git_info(), data=os.path.abspath(paths.DATA), data_legacy=os.path.abspath(paths.DATA_LEGACY),
                legacy_counts=c, legacy_counts_sha256=ch)

def fingerprint_diff(old, new=None):
    """list of mismatches between a recorded fingerprint and the current one (empty = same code, same data)"""
    new = new or fingerprint(); probs = []
    if not isinstance(old, dict): return ['no fingerprint recorded']
    for k in ('code_sha256', 'data', 'data_legacy', 'legacy_counts_sha256'):
        if old.get(k) != new.get(k): probs.append(f'{k}: recorded {old.get(k)!r}, now {new.get(k)!r}')
    og = old.get('git') or {}
    if og.get('tracked') and og.get('hash') != (new.get('git') or {}).get('hash'): probs.append(f"git commit: recorded {og.get('hash')}, now {(new.get('git') or {}).get('hash')}")
    return probs

# ---------------------------------------------------------------- D.5.1 round trip
def _contract(meta, arch_name):
    """the meta keys the scheme reads (rhem3.py:23-33, :115-122, :217-221)"""
    if arch_name == 'estimator':
        return [k for k in ('mu', 'sd', 'macs') if k not in meta] + ([] if np.asarray(meta.get('mu', np.zeros(9))).shape == (9,) else ['mu shape'])
    return [k for k in ('arch', 'channels', 'macs_per_point') if k not in meta] + ([] if meta.get('arch') == arch_name else ['arch string'])

def roundtrip(file=None, arch_name=None):
    """D.5.1: models_jax.save -> models.Net.load -> numpy forward == jax forward to 1e-6 on 100 inputs, every architecture
    with random weights; with file: the same for a TRAINED weights file plus the scheme's meta contract"""
    import pickle, tempfile
    from .. import models_jax as mj
    rows = {}
    names = [arch_name] if file else ['estimator', 'tiny2', 'tiny', 'small', 'small3', 'mid', 'medium', 'dilated', 'tiny5', 'linear']
    for name in names:
        rng = np.random.default_rng(7); spec = mj.arch(name)
        x = rng.standard_normal((100, 9)) if name == 'estimator' else rng.standard_normal((100, spec[0][1], 37))
        with tempfile.TemporaryDirectory() as d:
            if file: p, meta = mj.load(file, spec); f = file; missing = _contract(meta, name)
            else:
                p = [rng.standard_normal(s) * 0.5 for s in mj.shapes(spec)]; f = os.path.join(d, 'w.pkl'); mj.save(f, p, dict(arch=name), spec); missing = []
            yj = np.asarray(mj.forward(mj.to_device(p), mj.jnp.asarray(x), spec))
            net = mj.numpy_net(spec, seed=1); net.load(f); raw = pickle.load(open(f, 'rb'))
        ok_types = all(type(q) is np.ndarray and q.dtype == np.float64 and q.shape == r.shape for q, r in zip(raw['params'], net.params())) and len(raw['params']) == len(net.params())
        err = float(np.abs(net.forward(x) - yj).max())
        rows[name] = dict(max_abs_diff=err, types_ok=bool(ok_types), meta_missing=missing, ok=bool(ok_types and err <= 1e-6 and not missing))
    res = dict(check='D.5.1 round-trip', file=file, rows=rows, passed=all(r['ok'] for r in rows.values()), fingerprint=fingerprint(), date=time.strftime('%Y-%m-%d %H:%M'))
    if not file: _write('D5_roundtrip.json', res)
    print('round-trip', 'PASS' if res['passed'] else 'FAIL', {k: f"{v['max_abs_diff']:.1e}" + (f" meta missing {v['meta_missing']}" if v['meta_missing'] else '') for k, v in rows.items()})
    return res

# ---------------------------------------------------------------- D.5.2 seeds
PROV = 'acc_provenance.json'

def _done(fw, net, seed, fp=None):
    """reuse an earlier run of this seed only if it is finished AND was trained on this data with this code: its
    acc_provenance.json must match the current fingerprint (S3 review A4); otherwise it is retrained"""
    d = _p(f"acc_{'np' if fw == 'numpy' else 'jax'}_{net}_s{seed}"); f = os.path.join(d, 'manifest.json')
    if not (os.path.exists(f) and os.path.exists(os.path.join(d, PROV))): return None
    with open(f) as fh: m = json.load(fh)
    with open(os.path.join(d, PROV)) as fh: pv = json.load(fh)
    if fw == 'jax' and m.get('complete') is not True: return None
    if fingerprint_diff(pv.get('fingerprint'), fp) or pv.get('n_train') != m.get('n_train'): return None
    return dict(seed=seed, value=float(m[METRIC[net]]), n_train=m['n_train'], n_val=m['n_val'], reused=True)

def _one(args):
    """one seed; an exception is returned as an error row (one failed worker must not lose the others)"""
    fw, net, seed = args
    fp = fingerprint(); r = _done(fw, net, seed, fp)
    if r: return r
    try:
        r = _run(fw, net, seed)
        d = _p(f"acc_{'np' if fw == 'numpy' else 'jax'}_{net}_s{seed}")
        with open(os.path.join(d, PROV), 'w') as fh: json.dump(dict(fingerprint=fp, n_train=r['n_train'], date=time.strftime('%Y-%m-%d %H:%M')), fh, indent=1, default=str)
        return r
    except (Exception, MemoryError) as e: return dict(seed=seed, value=float('nan'), error=f'{type(e).__name__}: {e}'[:200])

def _run(fw, net, seed):
    if fw == 'numpy':
        from . import train_estimator as te, train_predictor as tp
        if net == 'est': te.main(f'acc_np_est_s{seed}', TR, VA, None, 400, seed)
        else: tp.main(f'acc_np_pred_s{seed}', 'small', TR, VA, None, 400, seed)
        with open(os.path.join(_p(f'acc_np_{net}_s{seed}'), 'manifest.json')) as fh: m = json.load(fh)
        return dict(seed=seed, value=float(m[METRIC[net]]), n_train=m['n_train'], n_val=m['n_val'])
    from . import train_estimator_jax as tej, train_predictor_jax as tpj
    if net == 'est': r = tej.main(f'acc_jax_est_s{seed}', TR, VA, None, 400, seed, numpy_perm=True, no_gate=True)
    else: r = tpj.main(f'acc_jax_pred_s{seed}', 'small', TR, VA, None, 400, seed, no_gate=True)
    with open(os.path.join(_p(f'acc_jax_{net}_s{seed}'), 'manifest.json')) as fh: m = json.load(fh)
    return dict(seed=seed, value=float(m[METRIC[net]]), n_train=m['n_train'], n_val=m['n_val'], best_epoch=r['best_epoch'], epochs_run=r['epochs_run'])

def seeds(fw, net, seed_list=SEEDS, workers=1):
    t0 = time.time(); jobs = [(fw, net, s) for s in seed_list]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool: rows = pool.map(_one, jobs)
    else: rows = [_one(j) for j in jobs]
    bad = [r for r in rows if 'error' in r]
    if bad: print('seeds with errors (rerun the same command to resume):', *[f"{r['seed']}: {r['error']}" for r in bad], sep='\n  ')
    return _write(f'D5_seeds_{fw}_{net}.json', dict(framework=fw, net=net, metric=METRIC[net], train=TR, val=VA, data_root=paths.DATA_LEGACY,
                                                    fingerprint=fingerprint(), rows=rows, wall=time.time() - t0))

def verdict(np_vals, jax_vals, np_seeds=None, jax_seeds=None):
    """the ruling's rule. Lists or {seed: value} dicts. FAIL unless both seed sets equal SEEDS exactly and all values are finite."""
    if isinstance(np_vals, dict): np_seeds, np_vals = sorted(np_vals), [np_vals[s] for s in sorted(np_vals)]
    if isinstance(jax_vals, dict): jax_seeds, jax_vals = sorted(jax_vals), [jax_vals[s] for s in sorted(jax_vals)]
    a, b = np.asarray(np_vals, float), np.asarray(jax_vals, float)
    ns = list(np_seeds) if np_seeds is not None else list(range(len(a))); js = list(jax_seeds) if jax_seeds is not None else list(range(len(b)))
    if sorted(int(s) for s in ns) != list(SEEDS) or sorted(int(s) for s in js) != list(SEEDS):
        return dict(passed=False, reason=f'seed sets must both be exactly {list(SEEDS)} (numpy {sorted(ns)}, jax {sorted(js)})')
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))): return dict(passed=False, reason='non-finite value among the seeds')
    s = float(a.std(ddof=1)); lo, hi = float(a.min() - s), float(a.max() + s)
    c1 = abs(b.mean() - a.mean()) <= 2 * s; c2 = bool(np.all((b >= lo) & (b <= hi)))
    return dict(mean_numpy=float(a.mean()), sigma_numpy=s, mean_jax=float(b.mean()), mean_diff=float(b.mean() - a.mean()), band=[lo, hi],
                mean_within_2sigma=bool(c1), all_jax_in_band=c2, passed=bool(c1 and c2))

FIXED_EPOCHS, CURVE_TOL, CTRL_RATIO = 50, 1e-12, 10.0   # Sanaa ruling 19 Oct (R1): round-off before onset, <= 10x control after
CURVE_RULE = 'R1-19oct: onset = first epoch control gap > 1e-12; before onset gap <= 1e-12; after, gap <= max(10 x control, 1e-12)'

def _rel(a, b):
    return np.abs(a - b) / np.maximum(np.abs(a), 1e-300)

def curve_rule(hn, hj, hc, epochs=FIXED_EPOCHS, tol=CURVE_TOL, ratio=CTRL_RATIO):
    """R1 (19 Oct). hn, hj, hc: per-epoch (train, val) losses of numpy, JAX and the one-ulp JAX control. gap = |n - j| / |n|,
    control gap = |c - j| / |j|, per curve. Raises if no value is finite; any non-finite value is a FAIL."""
    N, J, C = (np.asarray(h, float).reshape(-1, 2) for h in (hn, hj, hc))
    allv = np.concatenate([N.ravel(), J.ravel(), C.ravel()])
    if not np.any(np.isfinite(allv)): raise ValueError('curve_rule: no finite loss value in any curve')
    base = dict(rule=CURVE_RULE, tol=tol, ratio=ratio, epochs=epochs)
    if not (len(N) == len(J) == len(C) == epochs): return dict(base, passed=False, why=f'curve lengths {len(N)}, {len(J)}, {len(C)} != {epochs}')
    if not np.all(np.isfinite(allv)): return dict(base, passed=False, why='non-finite loss value in a curve')
    g, c = _rel(N, J), _rel(J, C)
    over = np.flatnonzero(c.max(1) > tol); onset = int(over[0]) if len(over) else None
    pre = np.arange(epochs) < (onset if onset is not None else epochs)
    bad_a = [int(e) for e in np.flatnonzero(pre & (g.max(1) > tol))]
    bad_b = [int(e) for e in np.flatnonzero(~pre & np.any(g > np.maximum(ratio * c, tol), 1))]
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(g <= tol, 0.0, g / c)                              # gaps at round-off count as ratio 0
    rpost = r[~pre].max(1) if np.any(~pre) else np.zeros(0)
    ib = np.flatnonzero(g.max(1) > tol)
    return dict(base, passed=not bad_a and not bad_b, onset_epoch=onset, first_gap_over_tol=int(ib[0]) if len(ib) else None,
                epochs_failing_a=bad_a, epochs_failing_b=bad_b,
                max_gap_pre_onset=float(g[pre].max()) if np.any(pre) else None,
                max_ratio_post_onset=float(rpost.max()) if len(rpost) else None,
                epoch_max_ratio=int(np.flatnonzero(~pre)[int(np.argmax(rpost))]) if len(rpost) else None,
                final_gap=[float(g[-1, 0]), float(g[-1, 1])], final_control_gap=[float(c[-1, 0]), float(c[-1, 1])],
                why='curves match (R1)' if not bad_a and not bad_b else
                    (f'gap > {tol:g} before onset at epochs {bad_a}' if bad_a else '') + ('; ' if bad_a and bad_b else '') +
                    (f'gap > {ratio:g} x control after onset at epochs {bad_b}' if bad_b else ''))

def _ulp(params):
    return [np.nextafter(np.asarray(p, float), np.inf) for p in params]

def fixed_epoch(net, epochs=FIXED_EPOCHS, seed=0, tol=CURVE_TOL):
    """the D.5 curve check: numpy and JAX trained for a FIXED number of epochs (no early stopping), same seed, same init,
    same batch order, each framework loading the data through its own code path (numpy: load_many + clean + build;
    jax: iter_records), plus the one-ulp JAX-vs-JAX control. PASS iff the inputs are identical and curve_rule (R1, 19 Oct)
    passes. Writes D5_fixed_epoch_<net>.csv (numpy/jax/control losses,
    rel_gap_train, rel_gap_val, ctrl_gap_train, ctrl_gap_val) and the result into D5_fixed_epoch.json."""
    from .. import models_jax as mj
    from ..models import train as np_train
    from . import datasets, train_estimator as te, train_predictor as tp, train_estimator_jax as tej, train_predictor_jax as tpj
    t0 = time.time(); tr = datasets.clean(datasets.load_many(TR)); va = datasets.clean(datasets.load_many(VA))
    if net == 'est':
        X, Y = te.build(tr, ewom=0.3); Xv, Yv = te.build(va, ewom=0.3)
        Xj, Yj, _, _ = tej.load_xy(TR, None); Xvj, Yvj, _, _ = tej.load_xy(VA, None)
        same = all(np.array_equal(a, b) for a, b in ((X, Xj), (Y, Yj), (Xv, Xvj), (Yv, Yvj)))
        mu, sd = X.mean(0), X.std(0) + 1e-12; spec = mj.arch('estimator')
        nn = mj.numpy_net(spec, seed=seed)                                   # train_estimator.main: init from default_rng(seed)
        _, hn = np_train(nn, (X - mu) / sd, Y, (Xv - mu) / sd, Yv, epochs=epochs, batch=64, lr=2e-3, patience=epochs + 1)   # permutations: default_rng(0)
        pj, info = mj.fit(mj.init(spec, np.random.default_rng(seed)), spec, [((Xj - mu) / sd, Yj)], [((Xvj - mu) / sd, Yvj)], np.random.default_rng(0), 64,
                          epochs=epochs, patience=None)
        _, ic = mj.fit(_ulp(mj.init(spec, np.random.default_rng(seed))), spec, [((Xj - mu) / sd, Yj)], [((Xvj - mu) / sd, Yvj)], np.random.default_rng(0), 64,
                       epochs=epochs, patience=None)                    # control: one ulp on the init, same batch order
    else:
        Xp, Yp = tp.build(tr); Xpv, Ypv = tp.build(va); G, Gv = tp._stack(Xp, Yp), tp._stack(Xpv, Ypv)
        Gj, _, _ = tpj.load_groups(TR, None); Gvj, _, _ = tpj.load_groups(VA, None)
        same = list(G) == list(Gj) and list(Gv) == list(Gvj) and all(np.array_equal(G[n][k], Gj[n][k]) for n in G for k in (0, 1)) and \
               all(np.array_equal(Gv[n][k], Gvj[n][k]) for n in Gv for k in (0, 1))
        spec = mj.arch('small', 10); rn = np.random.default_rng(seed); nn = mj.numpy_net(spec)
        for q, v in zip(nn.params(), mj.init(spec, rn)): q[...] = v           # = train_predictor.main: one Generator, init then permutations
        _, _, hn = tp.fit_loop(nn, G, Gv, rn, epochs=epochs, patience=None, log=False)
        rj = np.random.default_rng(seed); pj, info = mj.fit(mj.init(spec, rj), spec, list(Gj.values()), list(Gvj.values()), rj, 32, epochs=epochs, patience=None)
        rc = np.random.default_rng(seed); _, ic = mj.fit(_ulp(mj.init(spec, rc)), spec, list(Gj.values()), list(Gvj.values()), rc, 32, epochs=epochs, patience=None)
    hj, hc = info['history'], ic['history']; rows = []
    for e, ((a0, a1), (b0, b1), (c0, c1)) in enumerate(zip(hn, hj, hc)):
        rows.append((e, a0, b0, abs(a0 - b0) / max(abs(a0), 1e-300), a1, b1, abs(a1 - b1) / max(abs(a1), 1e-300),
                     c0, abs(c0 - b0) / max(abs(b0), 1e-300), c1, abs(c1 - b1) / max(abs(b1), 1e-300)))
    R = np.array([[r[3], r[6]] for r in rows]) if rows else np.zeros((0, 2))
    cr = curve_rule(hn, hj, hc, epochs=epochs, tol=tol)               # raises if nothing is finite
    finite = bool(len(rows) and np.all(np.isfinite(np.array([r[1:] for r in rows]))))
    res = dict(net=net, epochs=epochs, epochs_compared=len(rows), seed=seed, tol=tol, inputs_identical=bool(same), finite=finite,
               max_rel_train=float(R[:, 0].max()) if len(R) else None, max_rel_val=float(R[:, 1].max()) if len(R) else None,
               curve_rule=cr, rel_by_epoch=[[r[0], r[3], r[6], r[8], r[10]] for r in rows], wall=time.time() - t0,
               passed=bool(same and finite and len(rows) == epochs and cr['passed']))
    csv = _r(f'D5_fixed_epoch_{net}.csv')
    with open(csv, 'w') as fh:
        fh.write('epoch,numpy_train,jax_train,numpy_val,jax_val,ctrl_train,ctrl_val,rel_gap_train,rel_gap_val,ctrl_gap_train,ctrl_gap_val\n')
        for r in rows: fh.write(','.join([str(r[0])] + [f'{r[i]:.17e}' for i in (1, 2, 4, 5, 7, 9, 3, 6, 8, 10)]) + '\n')
    try: allr = _read('D5_fixed_epoch.json')
    except OSError: allr = dict(nets={})
    allr['nets'][net] = res; allr['fingerprint'] = fingerprint(); allr['date'] = time.strftime('%Y-%m-%d %H:%M')
    allr['passed'] = all(allr['nets'].get(k, {}).get('passed') is True for k in ('est', 'pred'))
    _write('D5_fixed_epoch.json', allr)
    print(f"fixed-epoch {net}: {len(rows)} epochs, inputs identical {same}, max rel train {res['max_rel_train']:.1e} val {res['max_rel_val']:.1e}; "
          f"onset {cr.get('onset_epoch')}, max gap/control after onset {cr.get('max_ratio_post_onset')}, final gap {cr.get('final_gap')} "
          f"vs control {cr.get('final_control_gap')} -> {'PASS' if res['passed'] else 'FAIL: ' + cr['why']}  [{csv}]")
    return res

def d5_rule(v, curves_ok):
    """the D.5 rule (Sanaa, 18 Oct evening): PASS iff the fixed-epoch curves match AND the 5-seed early-stopped means satisfy
    |dmean| <= 2 sigma_numpy (with the A1 protections: exact seed sets, finite values). A seed outside
    [min - sigma, max + sigma] is then ACCEPTED and flagged (band_exception). Without matching curves nothing passes."""
    if 'reason' in v: return dict(passed=False, band_exception=False, why=v['reason'])
    if not curves_ok: return dict(passed=False, band_exception=False, why='fixed-epoch curves do not match')
    if not v['mean_within_2sigma']: return dict(passed=False, band_exception=False, why='|mean_jax - mean_numpy| > 2 sigma_numpy')
    return dict(passed=True, band_exception=not v['all_jax_in_band'], why='curves match; mean within 2 sigma' + ('' if v['all_jax_in_band'] else '; a seed outside the band accepted (curves match)'))

def compare():
    out = {}; fp = fingerprint(); prov = []
    try: fe = _read('D5_fixed_epoch.json'); prov += [f'D5_fixed_epoch.json: {x}' for x in fingerprint_diff(fe.get('fingerprint'), fp)]
    except OSError: fe = dict(nets={}); prov.append('no D5_fixed_epoch.json (run fixed-epoch est and pred first)')
    for net in ('est', 'pred'):
        n, j = _read(f'D5_seeds_numpy_{net}.json'), _read(f'D5_seeds_jax_{net}.json')
        for fw, rec in (('numpy', n), ('jax', j)): prov += [f'D5_seeds_{fw}_{net}.json: {x}' for x in fingerprint_diff(rec.get('fingerprint'), fp)]
        if n['data_root'] != j['data_root']: raise SystemExit(f'{net}: numpy and jax runs used different data roots ({n["data_root"]} vs {j["data_root"]})')
        nv = {int(r['seed']): r['value'] for r in n['rows']}; jv = {int(r['seed']): r['value'] for r in j['rows']}
        v = verdict(nv, jv); fn = fe['nets'].get(net, {}); curves = fn.get('passed') is True and fn.get('epochs') == FIXED_EPOCHS and fn.get('tol') == CURVE_TOL and \
            (fn.get('curve_rule') or {}).get('rule') == CURVE_RULE; rule = d5_rule(v, curves)
        out[net] = dict(metric=METRIC[net], numpy=nv, jax=jv, band_verdict=v, curves_match=curves, **rule)
        print(f"{net} ({METRIC[net]}): seed | numpy | jax"); [print(f'  {s} | {nv.get(s, float("nan")):.4f} | {jv.get(s, float("nan")):.4f}') for s in sorted(set(nv) | set(jv))]
        if 'reason' not in v:
            print(f"  mean numpy {v['mean_numpy']:.4f} sigma {v['sigma_numpy']:.4f}  mean jax {v['mean_jax']:.4f}  band [{v['band'][0]:.4f}, {v['band'][1]:.4f}]  all in band {v['all_jax_in_band']}")
        print(f"  curves match {curves} -> {'PASS' if rule['passed'] else 'FAIL'} ({rule['why']})")
    if prov: print('inputs not made by this code/data (rerun to refresh them):', *prov, sep='\n  ')
    res = dict(check='D.5.2 (ruling 19 Oct, R1): fixed-epoch curves match (round-off before onset, <= 10x one-ulp control after) AND 5-seed |dmean| <= 2 sigma_numpy', nets=out, provenance_problems=prov,
               band_exceptions=[k for k, v in out.items() if v['band_exception']], passed=all(v['passed'] for v in out.values()) and not prov,
               fingerprint=fp, date=time.strftime('%Y-%m-%d %H:%M'))
    _write('D5_seedspread.json', res); return res

# ---------------------------------------------------------------- marker
def mark(d53=None):
    from ..validation import leak_audit
    probs = []; fp = fingerprint(); ss = {}
    fe = {}
    for name, what in (('D5_roundtrip.json', 'round-trip'), ('D5_fixed_epoch.json', 'fixed-epoch curve check'), ('D5_seedspread.json', 'D.5.2 rule')):
        try: r = _read(name)
        except OSError: probs.append(f'no {name}'); continue
        if name == 'D5_seedspread.json': ss = r
        if name == 'D5_fixed_epoch.json': fe = r
        if r.get('passed') is not True: probs.append(f'{what} did not pass')
        probs += [f'{name} made by other code/data: {x}' for x in fingerprint_diff(r.get('fingerprint'), fp)]
    d53 = d53 or os.environ.get('D53_RESULT')
    if not d53 or not os.path.exists(d53): probs.append('no D.5.3 regression result (--d53 or $D53_RESULT)')
    else:
        with open(d53) as fh: probs += [] if json.load(fh).get('pass') is True else ['D.5.3 regression did not pass']
    for nm in MODEL_NAMES['legacy']:
        if not os.path.exists(paths.model_path(nm)): probs.append(f'legacy net {nm} missing under {paths.MODELS}')
    if not os.path.isdir(os.path.join(paths.DATA, 'train')): probs.append(f'no train data under {paths.DATA} (on-disk audit would be vacuous)')
    bad = leak_audit.audit(verbose=True) + leak_audit.audit_on_disk(verbose=True)
    if bad: probs.append(f'leak audit: {len(bad)} problems')
    if probs:
        print('NOT ACCEPTED:', *probs, sep='\n  '); sys.exit(1)
    exc = {k: dict(numpy=v['numpy'], jax=v['jax'], band=v['band_verdict'].get('band')) for k, v in ss['nets'].items() if v.get('band_exception')}
    curves = {k: {q: (v.get('curve_rule') or {}).get(q) for q in ('rule', 'onset_epoch', 'max_gap_pre_onset', 'max_ratio_post_onset',
                                                                  'epoch_max_ratio', 'final_gap', 'final_control_gap')}
              for k, v in fe.get('nets', {}).items()}
    return _write(MARKER, dict(accepted=True, rule=ss.get('check'), curves=curves, band_exceptions=exc, fingerprint=fp, models=os.path.abspath(paths.MODELS),
                               model_names=MODEL_NAMES, d53=d53, date=time.strftime('%Y-%m-%d %H:%M')))

def marker_problems():
    """[] iff $HOI_MODELS/D5_ACCEPTED.json says accepted AND was made for this code, these data roots and these legacy counts"""
    f = _p(MARKER)
    try:
        with open(f) as fh: m = json.load(fh)
    except (OSError, ValueError): return [f'no readable marker at {f}']
    probs = [] if m.get('accepted') is True else ['marker does not say accepted']
    if os.path.abspath(m.get('models', '')) != os.path.abspath(paths.MODELS): probs.append(f"marker made for HOI_MODELS {m.get('models')}, now {paths.MODELS}")
    return probs + fingerprint_diff(m.get('fingerprint'))

def check_marker():
    probs = marker_problems()
    print(f'D.5 marker OK: {_p(MARKER)}' if not probs else 'D.5 marker REFUSED:\n  ' + '\n  '.join(probs)); sys.exit(0 if not probs else 1)

def gate(train_csv, val_csv, no_gate=False):
    """startup guard of the JAX trainers (S3 review A3). Ensemble runs need the on-disk audit green and a valid marker.
    --no-gate is allowed only when every train AND val split is legacy_* (acceptance / legacy runs). Returns the manifest record."""
    from . import datasets
    sp = datasets._split_list(train_csv) + datasets._split_list(val_csv); legacy = all(s.startswith('legacy_') for s in sp)
    if no_gate:
        if not legacy: raise SystemExit(f'--no-gate is only allowed for legacy (acceptance) runs; splits {sp}')
        return dict(checked=False, no_gate=True, reason='legacy acceptance run')
    from ..validation import leak_audit
    bad = leak_audit.audit_on_disk(verbose=True)
    if bad: raise SystemExit(f'REFUSED: on-disk leak audit not green ({len(bad)} problems)')
    probs = marker_problems()
    if probs: raise SystemExit('REFUSED: no valid D.5 marker:\n  ' + '\n  '.join(probs) + '\n(legacy acceptance runs: pass --no-gate)')
    return dict(checked=True, no_gate=False, marker=_p(MARKER))

if __name__ == '__main__':
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    cmd = a[0]
    if cmd == 'roundtrip': sys.exit(0 if roundtrip(opt('--file', None), opt('--arch', None))['passed'] else 1)
    elif cmd == 'seeds':
        if '--seeds' in a: raise SystemExit(f'the seed set is pre-registered: {list(SEEDS)}')
        seeds(a[1], a[2], SEEDS, int(opt('--workers', 1)))
    elif cmd == 'compare': sys.exit(0 if compare()['passed'] else 1)
    elif cmd == 'fixed-epoch': sys.exit(0 if fixed_epoch(a[1], int(opt('--epochs', FIXED_EPOCHS)))['passed'] else 1)
    elif cmd == 'mark': mark(opt('--d53', None))
    elif cmd == 'check-marker': check_marker()
    else: raise SystemExit(__doc__)
