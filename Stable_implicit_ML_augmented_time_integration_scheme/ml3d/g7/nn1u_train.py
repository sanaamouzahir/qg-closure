"""ml3d/g7/nn1u_train.py -- the trainer of the 3-D NN1 that predicts the starting iterate u0 itself (Sanaa 30 Oct; plan
experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md sections 9-10; builder ml3d/nn1u.py; data ml3d/g7/nn1u_data.py).

  arms   'A-R', 'A-free', 'I-R', 'I-free' (nn1u.ARMS: output form x input set), each x seeds 0, 1, 2, at the 3-D NN1 recipe
         (nn13_train.RECIPES['n1']: Adam torch semantics, lr 2e-3, wd 1e-6 coupled, 60 epochs, batch 4, StepLR x0.3 every
         epochs // 3, patience 40 on the val functional, best state kept).  No hyper-parameter sweep (Sanaa 30 Oct).
  net    P1 'nn1d7' sep (models3d), cin = nn1u.n_channels(arm) (37 or 42), 4 FiLM constants, FLOAT64 parameters and forward
         (plan 2.6: the absolute form must resolve u* far below float32 round-off; jax x64 required).
  init   form A: the Flax default (LeCun-normal kernels, zero biases; no x 0.01 rule: g = 0 would be the flat mean field);
         form I: the last conv kernel and the FiLM columns feeding it x 0.01, bias 0 (u0 ~ u_n at the start); both as the
         1-D launched code (HOI ml/nn1_1d_hparam_online/nn1_model.init_net).
  loss   per record log(rho^2 + 1e-30), rho = |u0 - u*|_w / |u_R - u*|_w (u_R only the yardstick): rho^2 = sum_f SW_f^2 |g_f -
         y_f|^2 / DEN (nn1u.loss_parts, float64).  Val functional = the mean over the val records.
  gate   check_model (plan 9.5, binding): complete, weights sha, best val finite and below its own init val (NOT rho < 1).
         The zero net's val (form A: u0 = m; form I: u0 = u_n; the 1-D gates 2-3) is written beside it (beats_zero_net),
         a report, not a gate.  Selection (Sanaa 30 Oct): the out-of-loop winner = the
         lowest mean log rho^2 on the COMMON val records of all candidates (= the best val loss when the kept sets agree);
         cost to converge is a reported verdict (nn1u_validate), never a selection rule.
  in loop  stage 'loop': WARM from the winner (lr / 3, epochs / 2, StepLR at the same relative points, the parent's
         normaliser) on base + loop records; the gate: warm best val >= the parent's epoch-0 val on the same val set ->
         a fresh-init model (full recipe, own normaliser) in the same call; train.select_after_fallback; the selected model
         written as the stage model with manifest 'selection'.
  RAM    the kept records of ONE arm are held as float64 arrays preallocated to the drawn count (no list + stack copy, no
         whole-array copy for the digest: the resume digest hashes record ids + file sizes + the builder version).
  python -B -m ml3d.g7.nn1u_train oof --arm A --seeds 0,1,2 --root DATA --models MODELS --select SEL.json  (one build)
  python -B -m ml3d.g7.nn1u_train winner --models MODELS --root DATA --select SEL.json --out WINNER.json
  python -B -m ml3d.g7.nn1u_train loop --after MODEL --root DATA --models MODELS --select SEL.json
  python -B -m ml3d.g7.nn1u_train check <model dir> --stage oof|loop [--after MODEL --root DATA]"""
import hashlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
if SI not in sys.path:
    sys.path.insert(0, SI)

from ml3d import nn1u as N1U  # noqa: E402
from ml3d.g7 import nn1u_data as UD  # noqa: E402
from ml3d.g7 import train as T  # noqa: E402  (torch-Adam step, select_after_fallback; read only)

RECIPE = dict(lr=2e-3, epochs=60, batch=4, patience=40, wd=1e-6, vchunk=4)    # = nn13_train.RECIPES['n1'] (no sweep)
SEEDS = (0, 1, 2)
GAMMA = T.GAMMA
WARM_LR_DIV, WARM_EPOCH_DIV = T.WARM_LR_DIV, T.WARM_EPOCH_DIV
TRUTH_FLOOR = 1e-12                  # |u_R - u*|_w <= 1e-12 (1 + |u*|_w): the denominator is NK noise (plan 2.8; counted)
STAGE_LANES = {'oof': ['base'], 'loop': ['base', 'loop']}
ARCH_KEYS = ('kind', 'arch', 'variant', 'cin', 'cout', 'nconst', 'film_hidden', 'layers', 'macs_per_point', 'macs_film',
             'receptive_field', 'params', 'macs', 'framework', 'dtype')


def model_name(arm, seed, stage='oof'):
    return 'n1u_%s_s%d' % (arm.replace('-', ''), seed) if stage == 'oof' else 'n1u_loop1'


def _sha(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _x64():
    import jax
    if not jax.config.read('jax_enable_x64'):
        jax.config.update('jax_enable_x64', True)


# ------------------------------------------------------------------------------------------------ records -> arrays
def raw_as_fed(arm, r):
    """(x, craw) float64 numpy: nn1u.raw on the record's stored builder inputs, computed with jax.numpy as the scheme does
    (RHEM3U._nn1_start builds on the device arrays): the stored inputs are the scheme's arrays in float64, so the trainer's
    channels equal the fed ones bit for bit (a numpy build differs in the last bits: another reduction order; test (3))"""
    import jax.numpy as jnp
    _x64()
    a = [jnp.asarray(v) if isinstance(v, np.ndarray) else v for v in UD.builder_args(r)]
    x, craw = N1U.raw(arm, *a, xp=jnp)
    return np.asarray(x, np.float64), np.asarray(craw, np.float64)


def record(arm, r):
    """ONE record through the trainer's filters: ('keep', x (cin,...) f64, craw (4,), y (5,...), sw (5,), den, extra) or
    (reason,): 'no_target', 'nonfinite', 'degenerate'.  x = nn1u.raw on the stored builder inputs (the scheme's builder,
    on jax.numpy as at run time: raw_as_fed)."""
    if not int(r.get('has_target', 0)) or 'ustar' not in r:
        return ('no_target',)
    form, _ = N1U.split_arm(arm)
    x, craw = raw_as_fed(arm, r)
    y, sw, den = N1U.loss_parts(form, r['ustar'], r['uR'], r['un'], r['um'], r.get('w'))
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(craw)) and np.all(np.isfinite(y)) and np.all(np.isfinite(sw))):
        return ('nonfinite',)
    if not (den > 0 and math.isfinite(den)):
        return ('degenerate',)
    from ml3d import nn12 as N12
    w = r.get('w')
    eR = float(N12.wnorm(r['uR'] - r['ustar'], w, np))
    floor = eR <= TRUTH_FLOOR * (1.0 + float(N12.wnorm(r['ustar'], w, np)))
    return ('keep', x, craw, y, sw, den, dict(truth_floor=int(floor), uR_err=eR))


def build(arm, root, lanes, split, cells=None):
    """the arrays of one split over the lanes (records in the loaders' order): X (n, cin, N, N, N) f64, Y (n, 5, ...) f64,
    CRAW (n, 4), SW (n, 5), DEN (n,), preallocated to the drawn count and trimmed (one copy in RAM); rows = per-record
    metadata for the tables; ids = (lane, split, case, rung, j) -- the identity used by the resume digest and the winner"""
    dropped, tally, ids, rows = {}, {}, [], []
    cap = 0
    for lane in lanes:
        for _, _, _, m in UD.runs(root, lane, split, cells) or []:
            cap += int(m.get('n_selected', 0))
    X = Y = None
    CR, SW, DEN = [], [], []
    n = 0
    size = 0
    for r in UD.iter_records(root, lanes, split, cells):
        o = record(arm, r)
        k = '%s/%s/%s/%s' % (r['lane'], split, r['case'], r['label'])
        v = tally.setdefault(k, [0, 0])
        v[0] += 1
        if o[0] != 'keep':
            dropped[o[0]] = dropped.get(o[0], 0) + 1
            continue
        v[1] += 1
        _, x, craw, y, sw, den, ex = o
        if X is None:
            X = np.empty((cap,) + x.shape, dtype=np.float64)
            Y = np.empty((cap,) + y.shape, dtype=np.float64)
        X[n], Y[n] = x, y
        CR.append(craw)
        SW.append(sw)
        DEN.append(den)
        ids.append((r['lane'], split, r['case'], r['label'], int(r['j'])))
        rows.append(dict(lane=r['lane'], split=split, case=r['case'], label=r['label'], run_dt=r['run_dt'],
                         third=r.get('third'), t=r.get('t_step'), q_geo=r.get('q_geo'), band=N1U.band_of(r.get('q_geo')),
                         after_fallback=int(r.get('after_fallback', 0)), npass=r.get('npass'), formula_ok=r.get('formula_ok'),
                         truth_floor=ex['truth_floor'], uR_err=ex['uR_err']))
        size += x.nbytes + y.nbytes
        n += 1
    if X is None:
        X = np.zeros((0, N1U.n_channels(arm), 1, 1, 1))
        Y = np.zeros((0, 5, 1, 1, 1))
    return dict(X=X[:n], Y=Y[:n], CRAW=np.array(CR, np.float64).reshape(-1, 4), SW=np.array(SW, np.float64).reshape(-1, 5),
                DEN=np.array(DEN, np.float64), n=n, dropped=dropped, tally=tally, ids=ids, rows=rows, bytes=size)


def own_norm(ds):
    if not ds['n']:
        raise ValueError('empty training set (no normaliser)')
    mu = np.mean(ds['CRAW'], axis=0)
    sd = np.maximum(np.std(ds['CRAW'], axis=0), 1e-12)          # nn12_train.fit_consts
    return [mu.tolist(), sd.tolist()]


def inputs(ds, norm):
    from ml3d import nn12 as N12
    C = np.asarray(N12.standardise(ds['CRAW'], norm, np), np.float64).reshape(-1, 4)
    return (ds['X'], C, ds['Y'], ds['SW'], ds['DEN'])


def per_record_fn(net):
    """f(params, X, C, Y, SW, DEN) -> per-record log(rho^2 + 1e-30) (B,), float64"""
    import jax.numpy as jnp

    def f(p, X, C, Y, SW, DEN):
        g = net.apply_batch(p, X, C)
        e2 = jnp.sum((g - Y) ** 2, axis=(2, 3, 4))
        r2 = jnp.sum(SW ** 2 * e2, axis=1) / DEN
        return jnp.log(r2 + N1U.LOG_EPS)
    return f


def zero_net_val(A):
    """the val functional at g = 0 (form A: u0 = m; form I: u0 = u_n)"""
    X, C, Y, SW, DEN = A
    r2 = np.sum(SW ** 2 * np.sum(Y.reshape(len(Y), 5, -1) ** 2, axis=2), axis=1)
    return float(np.mean(np.log(r2 / DEN + N1U.LOG_EPS)))


# ------------------------------------------------------------------------------------------------ nets
def fresh_net(arm, name, seed):
    """P1 nn1d7 sep, float64; form I: last layer and its FiLM columns x 0.01 (1-D nn1_model.init_net)"""
    import jax
    import jax.numpy as jnp
    from ml3d import models3d as M3
    _x64()
    form, _ = N1U.split_arm(arm)
    net = M3.build('P1', arch='nn1d7', cin=N1U.n_channels(arm), cout=5, variant='sep', nconst=N1U.N_CONST, seed=int(seed),
                   name=name, dtype='float64')
    rule = 'Flax default (models3d.build seed %d), float64' % seed
    if form == 'I':
        P = jax.tree_util.tree_map(lambda a: np.array(a), net.params)
        P = dict(P)
        spec = net.meta['layers']
        li = len(spec) - 1
        for k in list(P.keys()):
            if k == 'conv%d' % li or k.startswith('conv%d_ax' % li):
                P[k] = dict(P[k])
                P[k]['kernel'] = P[k]['kernel'] * 0.01
                if 'bias' in P[k]:
                    P[k]['bias'] = np.zeros_like(P[k]['bias'])
        if 'bias%d' % li in P:
            P['bias%d' % li] = np.zeros_like(P['bias%d' % li])
        off = int(sum(l[1] for l in spec[:-1]))
        f = dict(P['film1'])
        f['kernel'] = f['kernel'].copy()
        f['bias'] = f['bias'].copy()
        f['kernel'][:, off:] *= 0.01
        f['bias'][off:] = 0.0
        P['film1'] = f
        net.params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), P)
        rule += '; form I: last layer and its FiLM columns x 0.01, bias 0 (u0 ~ u_n at the start)'
    return net, dict(init=rule, seed=int(seed))


def save_model(d, net, meta):
    from ml3d import models3d as M3
    M3.save_net(d, net, meta)
    m = M3.load_manifest(d)
    m['weights_sha256'] = _sha(os.path.join(d, M3.WEIGHTS))
    with open(os.path.join(d, 'manifest.json.tmp'), 'w') as fh:
        json.dump(m, fh, indent=1, default=M3._json_default)
    os.replace(os.path.join(d, 'manifest.json.tmp'), os.path.join(d, 'manifest.json'))
    net.meta = m
    return m


# ------------------------------------------------------------------------------------------------ the fit (float64)
def _digest(arm, tr, va, norm):
    h = hashlib.sha256()
    h.update(repr((N1U.VERSION, arm, tr['ids'], va['ids'], tr['X'].shape, va['X'].shape, norm)).encode())
    return h.hexdigest()


def val_loss(jper, Pf, A, vchunk):
    import jax.numpy as jnp
    n = len(A[0])
    tot = 0.0
    for i in range(0, n, vchunk):
        tot += float(np.sum(np.asarray(jper(Pf, *[jnp.asarray(a[i:i + vchunk]) for a in A]), dtype=np.float64)))
    return tot / max(n, 1)


def fit(net, A, Av, epochs, lr, wd, batch, patience, seed, vchunk, digest, log=sys.stdout, state_path=None,
        stop_after=None, parent_sha=None, init_kind=None, on_init=None):
    """nn13_train.fit in float64: torch Adam (train._adam_step; the step scalars in float64), StepLR x0.3 every
    max(epochs // 3, 1) epochs, val after every epoch, improve iff val < best - 1e-12 and finite (L016), patience, best
    state restored; batch order default_rng(seed).permutation per epoch; per-epoch resume state tied to the recipe, the
    data digest, the parent sha and the init kind"""
    import jax
    import jax.numpy as jnp
    _x64()
    if not len(A[0]) or not len(Av[0]):
        raise ValueError('fit: empty training (%d) or validation (%d) set' % (len(A[0]), len(Av[0])))
    leaves, tdef = jax.tree_util.tree_flatten(net.params)
    per = per_record_fn(net)

    def unf(P):
        return jax.tree_util.tree_unflatten(tdef, P)

    def loss_fn(P, *b):
        return jnp.mean(per(unf(P), *b))

    vg = jax.jit(jax.value_and_grad(loss_fn))
    upd = jax.jit(T._adam_step)
    jper = jax.jit(lambda P, *b: per(unf(P), *b))
    Pf = [jnp.asarray(a, jnp.float64) for a in leaves]
    if on_init is not None:
        on_init([np.asarray(a) for a in Pf])
    Mm = [jnp.zeros_like(a) for a in Pf]
    Vv = [jnp.zeros_like(a) for a in Pf]
    t, lr_cur, best, bad, hist, ep0, done = 0, float(lr), (np.inf, -1, None), 0, [], 0, False
    rng = np.random.default_rng(seed)
    step_size = max(int(epochs) // 3, 1)
    cfg = dict(epochs=int(epochs), lr=float(lr), wd=float(wd), batch=int(batch), patience=int(patience), seed=int(seed),
               shapes=[list(np.shape(a)) for a in Pf], data=digest, dtype='float64',
               parent_weights_sha256=None if parent_sha is None else str(parent_sha),
               init_kind=None if init_kind is None else str(init_kind))
    if state_path is not None and os.path.exists(state_path):
        with open(state_path, 'rb') as fh:
            S = pickle.load(fh)
        if S['cfg'] != cfg:
            raise RuntimeError('fit resume: %s was written under another configuration (%s)' % (
                state_path, {k: (S['cfg'].get(k), cfg[k]) for k in cfg if S['cfg'].get(k) != cfg[k]}))
        Pf, Mm, Vv = ([jnp.asarray(a) for a in S[k]] for k in ('P', 'M', 'V'))
        t, lr_cur, bad, hist, ep0, done = S['t'], S['lr'], S['bad'], [tuple(h) for h in S['hist']], S['next_ep'], S['done']
        best = (S['best'][0], S['best'][1], None if S['best'][2] is None else [jnp.asarray(a) for a in S['best'][2]])
        rng.bit_generator.state = S['rng']
        print('  resumed %s at epoch %d (best %s at %d)' % (state_path, ep0, best[0], best[1]), file=log, flush=True)

    def save_state(next_ep, fin):
        if state_path is None:
            return
        S = dict(cfg=cfg, P=[np.asarray(a) for a in Pf], M=[np.asarray(a) for a in Mm], V=[np.asarray(a) for a in Vv], t=t,
                 lr=lr_cur, bad=bad, hist=[list(h) for h in hist], next_ep=next_ep, done=fin,
                 best=(best[0], best[1], None if best[2] is None else [np.asarray(a) for a in best[2]]),
                 rng=rng.bit_generator.state)
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        with open(state_path + '.tmp', 'wb') as fh:
            pickle.dump(S, fh, protocol=4)
        os.replace(state_path + '.tmp', state_path)

    n = len(A[0])
    for ep in range(ep0, int(epochs)):
        if done:
            break
        tl, cnt = 0.0, 0
        t_ep = time.time()
        perm = rng.permutation(n)
        for i in range(0, n, int(batch)):
            idx = np.sort(perm[i:i + int(batch)])        # sorted: contiguous-ish reads of the host arrays (same set)
            loss, gr = vg(Pf, *[jnp.asarray(a[idx]) for a in A])
            t += 1
            ss, b2s = T.adam_scalars(t, lr_cur)
            Pf, Mm, Vv = upd(Pf, Mm, Vv, gr, jnp.float64(ss), jnp.float64(b2s), jnp.float64(wd))
            tl += float(loss) * len(idx)
            cnt += len(idx)
        if (ep + 1) % step_size == 0:
            lr_cur = lr_cur * GAMMA
        vl = val_loss(jper, Pf, Av, int(vchunk))
        hist.append((ep, tl / max(cnt, 1), vl, time.time() - t_ep))
        stop = False
        if math.isfinite(vl) and vl < best[0] - 1e-12:
            best, bad = (vl, ep, [a for a in Pf]), 0
        else:
            bad += 1
            stop = bad >= int(patience)
        save_state(ep + 1, stop or ep + 1 >= int(epochs))
        print('  epoch %4d train %.4e val %.4e (%.0f s)' % (ep, tl / max(cnt, 1), vl, time.time() - t_ep), file=log,
              flush=True)
        if stop:
            break
        if stop_after is not None and ep >= stop_after:
            return None
    if best[2] is None:
        raise RuntimeError('fit: no finite validation loss in %d epochs; nothing to save' % len(hist))
    net.params = unf([jnp.asarray(a) for a in best[2]])
    return best[0], best[1], hist


# ------------------------------------------------------------------------------------------------ parents
def parent_of(after):
    """the warm parent (net, norm, manifest, info): a complete out-of-loop u0-direct model, weights sha checked (L026)"""
    from ml3d import models3d as M3
    if after is None or not os.path.exists(os.path.join(str(after), 'manifest.json')):
        raise SystemExit('REFUSED: the in-loop stage needs its parent model: %s has no manifest' % after)
    m = M3.load_manifest(after)
    got = _sha(os.path.join(after, M3.WEIGHTS))
    if m.get('complete') is not True or m.get('nn1u_stage') != 'oof' or m.get('nn1u_version') != N1U.VERSION:
        raise SystemExit('REFUSED: %s is not a complete out-of-loop u0-direct NN1' % after)
    if m.get('weights_sha256') != got:
        raise SystemExit('REFUSED: %s: weights sha256 %s, its manifest says %s' % (after, got, m.get('weights_sha256')))
    if not m.get('consts'):
        raise SystemExit('REFUSED: %s: no normaliser in its manifest' % after)
    return M3.load_net(after), m['consts'], m, dict(parent=after, parent_name=m.get('name'), weights_sha256=got,
                                                    parent_best_val=m.get('best_val'), arm=m['nn1u_arm'])


def require_lane(root, splits, sha, cells_by_split):
    n = 0
    for sp in splits:
        for case, lab, dd, m in UD.runs(root, 'loop', sp, cells_by_split[sp]) or []:
            if (m.get('net') or {}).get('weights_sha256') != sha:
                raise SystemExit('REFUSED: %s was made with net %s, not %s' % (dd, (m.get('net') or {}).get('weights_sha256'),
                                                                               sha))
            n += 1
    if n == 0:
        raise SystemExit('REFUSED: no in-loop runs under %s' % root)
    return n


# ------------------------------------------------------------------------------------------------ one model
def train_arm(arm, seeds, root, models, select_path, log=sys.stdout, recipe_over=None):
    """the out-of-loop runs of one arm, seed after seed, on ONE build of its arrays (RAM: one arm at a time)"""
    from ml3d import models3d as M3
    todo = [s for s in seeds if not (os.path.exists(os.path.join(models, model_name(arm, s), 'manifest.json')) and
                                     M3.load_manifest(os.path.join(models, model_name(arm, s))).get('complete') is True)]
    data = None
    for s in seeds:
        if s in todo and data is None:
            data = _build_stage(arm, root, select_path, 'oof', log)
        train_net(arm, s, model_name(arm, s), root, models, select_path, log=log, recipe_over=recipe_over, data=data)


def _build_stage(arm, root, select_path, stage, log=sys.stdout):
    t0 = time.time()
    sel = UD.load_selection(select_path)
    cells = {sp: UD.selected_cells(sel, sp) for sp in ('train', 'val')}
    tr = build(arm, root, STAGE_LANES[stage], 'train', cells['train'])
    va = build(arm, root, STAGE_LANES[stage], 'val', cells['val'])
    print('%s %s: built train %d / val %d records (%.1f GB float64 host arrays) in %.0f s; dropped %s / %s' % (
        arm, stage, tr['n'], va['n'], (tr['bytes'] + va['bytes']) / 1e9, time.time() - t0, tr['dropped'], va['dropped']),
        file=log, flush=True)
    return tr, va


def train_net(arm, seed, name, root, models, select_path, stage='oof', init='fresh', after=None, log=sys.stdout,
              stop_after=None, on_init=None, recipe_over=None, data=None):
    from ml3d import models3d as M3
    _x64()
    if stage not in STAGE_LANES or init not in ('warm', 'fresh') or (stage == 'oof' and init != 'fresh'):
        raise ValueError('train_net: stage %r init %r' % (stage, init))
    sel = UD.load_selection(select_path)
    cells = {sp: UD.selected_cells(sel, sp) for sp in ('train', 'val')}
    R = dict(RECIPE, **(recipe_over or {}))
    lanes = STAGE_LANES[stage]
    parent, after_sha = None, None
    if stage == 'loop':
        parent = parent_of(after)
        after_sha = parent[3]['weights_sha256']
        if parent[3]['arm'] != arm:
            raise SystemExit('REFUSED: the in-loop stage trains the parent arm %s, asked %s' % (parent[3]['arm'], arm))
        require_lane(root, ('train', 'val'), after_sha, cells)
    warm = init == 'warm'
    lr_run, ep_run = (float(R['lr']) / WARM_LR_DIV, max(int(R['epochs']) // WARM_EPOCH_DIV, 1)) if warm else \
        (float(R['lr']), int(R['epochs']))
    recipe = dict(arm=arm, stage=stage, init=init, lr=lr_run, epochs=ep_run, step_size=max(ep_run // 3, 1), gamma=GAMMA,
                  patience=R['patience'], batch=R['batch'], weight_decay=R['wd'], seed=int(seed), dtype='float64',
                  rule='warm: lr = lr* / 3, epochs = E* / 2, StepLR x0.3 every epochs // 3' if warm else 'full recipe')
    d = os.path.join(models, name)
    if os.path.exists(os.path.join(d, 'manifest.json')) and M3.load_manifest(d).get('complete') is True:
        mm = M3.load_manifest(d)
        if stage != 'oof' and (mm.get('data') or {}).get('loop_after_weights_sha256') != after_sha:
            raise SystemExit('REFUSED: %s exists but was trained after another parent (move it aside)' % d)
        print('%s: complete model exists; nothing to do' % d, file=log, flush=True)
        return M3.load_net(d), mm
    t0 = time.time()
    tr, va = data if data is not None else _build_stage(arm, root, select_path, stage, log)
    if not tr['n'] or not va['n']:
        raise ValueError('%s: empty train (%d) or val (%d); dropped %s / %s' % (name, tr['n'], va['n'], tr['dropped'],
                                                                              va['dropped']))
    norm_own = own_norm(tr)
    norm = parent[1] if warm else norm_own
    A, Av = inputs(tr, norm), inputs(va, norm)
    if warm:
        net = parent[0]
        net.meta = {k: v for k, v in net.meta.items() if k in ARCH_KEYS}
        initinfo = None
    else:
        net, initinfo = fresh_net(arm, name, seed)
    wst = None
    jper0, Pf0 = _jper(net)                              # the init val (plan 9.5: the gate is best val < its own init val;
    init_val = val_loss(jper0, Pf0, Av, int(R['vchunk']))  # warm: = the parent's epoch-0 val, the in-loop gate reference)
    if warm:
        wst = dict(parent[3], parent_val_epoch0=init_val, parent_val_epoch0_set='+'.join(lanes) + ' val',
                   norm_inloop=norm_own)
    zv = zero_net_val(Av)
    os.makedirs(os.path.join(d, 'state'), exist_ok=True)
    r = fit(net, A, Av, ep_run, lr_run, R['wd'], R['batch'], R['patience'], int(seed), R['vchunk'],
            _digest(arm, tr, va, norm), log, os.path.join(d, 'state', 'fit_state.pkl'), stop_after,
            parent_sha=after_sha, init_kind=init, on_init=on_init)
    if r is None:
        return None, None
    best, ep, hist = r
    meta = dict(nn1u_version=N1U.VERSION, nn1u_arm=arm, nn1u_stage=stage, nn1_form=N1U.split_arm(arm)[0],
                nn1_inputs=N1U.split_arm(arm)[1], init_kind=init, recipe=recipe, best_val=best, best_epoch=ep,
                init_val=init_val, beats_zero_net=bool(best < zv),
                zero_net_val=zv, zero_net_meaning=('u0 = m (g = 0)' if arm.startswith('A') else 'u0 = u_n (g = 0)'),
                history=hist, warm_start=wst, init=initinfo,
                consts=[list(map(float, norm[0])), list(map(float, norm[1]))], channels=N1U.channel_names(arm),
                const_names=N1U.const_names(arm), target=('(u* - m)/sigma' if arm.startswith('A') else '(u* - u_n)/s'),
                output=('u0 = m + sigma g' if arm.startswith('A') else 'u0 = u_n + s g'),
                loss='mean log(rho^2 + 1e-30), rho = |u0 - u*|_w / |u_R - u*|_w',
                data=dict(lanes=lanes, root=root, select=select_path, family_filter=UD.family_filter(sel),
                          n_train=tr['n'], n_val=va['n'],
                          dropped_train=tr['dropped'], dropped_val=va['dropped'], per_run_train=tr['tally'],
                          per_run_val=va['tally'], truth_floor_train=int(sum(x['truth_floor'] for x in tr['rows'])),
                          truth_floor_val=int(sum(x['truth_floor'] for x in va['rows'])),
                          after_fallback_train=int(sum(x['after_fallback'] for x in tr['rows'])),
                          after_fallback_val=int(sum(x['after_fallback'] for x in va['rows'])),
                          val_ids=[list(i) for i in va['ids']], loop=stage != 'oof', loop_after=after,
                          loop_after_weights_sha256=after_sha, norm_source='parent' if warm else 'own'),
                optimizer=dict(name='Adam (torch semantics, ml3d/g7/train._adam_step), float64', lr=lr_run,
                               weight_decay=R['wd'], betas=[T.B1, T.B2], eps=T.EPS),
                schedule=dict(name='StepLR', step_size=max(ep_run // 3, 1), gamma=GAMMA), epochs=ep_run,
                batch=R['batch'], patience=R['patience'], seed=int(seed), date=time.strftime('%Y-%m-%d %H:%M'),
                wall_s=time.time() - t0, complete=True)
    m = save_model(d, net, meta)
    sp_ = os.path.join(d, 'state', 'fit_state.pkl')      # the fit is final: its resume state goes (review D7)
    if os.path.exists(sp_):
        os.remove(sp_)
    try:
        os.rmdir(os.path.join(d, 'state'))
    except OSError:
        pass
    print('%s: best val %.6e at epoch %d (init %.6e, zero net %.6e)%s; saved' % (
        name, best, ep, init_val, zv, '' if wst is None else ', parent at epoch 0 %.6e' % wst['parent_val_epoch0']),
        file=log, flush=True)
    return net, m


def _jper(net):
    import jax
    import jax.numpy as jnp
    leaves, tdef = jax.tree_util.tree_flatten(net.params)
    per = per_record_fn(net)
    return jax.jit(lambda P, *b: per(jax.tree_util.tree_unflatten(tdef, P), *b)), [jnp.asarray(a, jnp.float64)
                                                                                    for a in leaves]


# ------------------------------------------------------------------------------------------------ winner and stage
def winner(models, root, select_path, names=None, log=sys.stdout):
    """the out-of-loop winner: the lowest mean log rho^2 on the COMMON val records of all candidates (Sanaa 30 Oct:
    selection by loss).  Every candidate must pass check_model."""
    from ml3d import models3d as M3
    _x64()
    names = names or [model_name(a, s) for a in N1U.ARMS for s in SEEDS]
    cand = []
    for nm in names:
        d = os.path.join(models, nm)
        ok, why = check_model(d, 'oof')
        if not ok:
            raise SystemExit('REFUSED: candidate %s fails its check (%s)' % (nm, why))
        cand.append((nm, d, M3.load_manifest(d)))
    common = None
    for nm, d, m in cand:
        ids = set(tuple(x) for x in m['data']['val_ids'])
        common = ids if common is None else (common & ids)
    rows = []
    for nm, d, m in cand:
        arm = m['nn1u_arm']
        same = set(tuple(x) for x in m['data']['val_ids']) == common
        v = float(m['best_val'])
        if not same:                                    # recompute on the common set (the kept sets differ by arm filters)
            va = build(arm, root, ['base'], 'val', UD.selected_cells(UD.load_selection(select_path), 'val'))
            keep = [i for i, x in enumerate(va['ids']) if tuple(x) in common]
            net = M3.load_net(d)
            jper, Pf = _jper(net)
            A = inputs(va, m['consts'])
            A = tuple(a[keep] for a in A)
            v = val_loss(jper, Pf, A, RECIPE['vchunk'])
        rows.append(dict(name=nm, arm=arm, seed=m.get('seed'), best_val=float(m['best_val']), common_val=v,
                         same_val_set=same, weights_sha256=m['weights_sha256'], zero_net_val=m.get('zero_net_val')))
    bad = [x for x in rows if not math.isfinite(x['common_val'])]
    rows = sorted([x for x in rows if math.isfinite(x['common_val'])], key=lambda x: (x['common_val'], x['name']))
    if not rows:
        raise SystemExit('REFUSED: no finite candidate')
    w = rows[0]
    best_per_arm = {}
    for x in rows:
        best_per_arm.setdefault(x['arm'], x)
    out = dict(rule='lowest mean log rho^2 on the common val records (Sanaa 30 Oct: selection by loss)',
               n_common_val=len(common), non_finite=[x['name'] for x in bad], winner=w['name'], winner_dir=os.path.join(models, w['name']), arm=w['arm'],
               weights_sha256=w['weights_sha256'], candidates=rows, best_per_arm=best_per_arm,
               family_filter=UD.family_filter(UD.load_selection(select_path)))
    for x in rows:
        print('  %-18s arm %-7s seed %s val %.6e common %.6e%s' % (x['name'], x['arm'], x['seed'], x['best_val'],
                                                                   x['common_val'], '  <- WINNER' if x is w else ''),
              file=log, flush=True)
    return out


def train_stage(root, models, select_path, after, base='n1u_loop1', log=sys.stdout, stop_after_warm=None,
                stop_after_fresh=None, recipe_over=None):
    """the in-loop STAGE: <base>_warm (warm from the winner), the gate (warm best val >= the parent's epoch-0 val on the
    same val set -> <base>_fresh, full recipe, own normaliser, seed 0), train.select_after_fallback, the selected model
    written as <base> with manifest 'selection' (recomputed from the complete sub-models on every call)"""
    from ml3d import models3d as M3
    d = os.path.join(models, base)
    if os.path.exists(os.path.join(d, 'manifest.json')) and not (M3.load_manifest(d).get('selection') or {}).get(
            'selected_weights_sha256'):
        raise SystemExit('REFUSED: %s exists without a stage selection (move it aside)' % d)
    arm = parent_of(after)[3]['arm']
    nw, nf = base + '_warm', base + '_fresh'
    _, wm = train_net(arm, 0, nw, root, models, select_path, 'loop', 'warm', after, log, stop_after_warm,
                      recipe_over=recipe_over)
    if wm is None:
        return None, None
    pv, bv = float(wm['warm_start']['parent_val_epoch0']), float(wm['best_val'])
    if not (math.isfinite(pv) and math.isfinite(bv)):
        raise RuntimeError('train_stage: non-finite warm best val %r / parent val %r' % (bv, pv))
    sel = dict(warm_model=nw, warm_best_val=bv, parent_val_epoch0=pv, warm_weights_sha256=wm['weights_sha256'],
               gate='warm best val >= parent val at epoch 0 (same val set) -> fresh-init fallback (Sanaa 28 Oct)')
    if bv >= pv:
        print('%s: EVENT warm_worse_than_parent: warm %.6e >= parent %.6e -> fresh run %s' % (base, bv, pv, nf), file=log,
              flush=True)
        _, fm = train_net(arm, 0, nf, root, models, select_path, 'loop', 'fresh', after, log, stop_after_fresh,
                          recipe_over=recipe_over)
        if fm is None:
            return None, None
        fbv = float(fm['best_val'])
        which, event, reason = T.select_after_fallback(pv, bv, fbv)
        sel.update(event=event, selected=which, selected_model=(nf if which == 'fresh' else nw), fresh_model=nf,
                   fresh_best_val=fbv, fresh_weights_sha256=fm['weights_sha256'], reason=reason)
        src = nf if which == 'fresh' else nw
    else:
        sel.update(event=None, selected='warm', selected_model=nw, fresh_model=None,
                   reason='warm best val %.6g < parent val %.6g: no fresh run' % (bv, pv))
        src = nw
    sm = M3.load_manifest(os.path.join(models, src))
    sel['selected_weights_sha256'] = sm['weights_sha256']
    if os.path.exists(os.path.join(d, 'manifest.json')) and M3.load_manifest(d).get('complete') is True:
        old = M3.load_manifest(d).get('selection') or {}
        if old.get('selected_weights_sha256') != sel['selected_weights_sha256']:
            raise SystemExit('REFUSED: %s exists with another selection (move it aside)' % d)
        return M3.load_net(d), M3.load_manifest(d)
    net = M3.load_net(os.path.join(models, src))
    meta = {k: v for k, v in sm.items() if k not in ('weights_sha256', 'name')}
    meta['selection'] = sel
    m = save_model(d, net, meta)
    print('%s: selected %s (%s)' % (base, src, sel['reason']), file=log, flush=True)
    return net, m


def check_model(d, stage, after=None, root=None, select_path=None):
    """done only if: complete, loadable, version / stage, weights sha, best val finite and below its own init val
    (plan 9.5), non-empty sets; stage 'loop': parent on disk = the one trained after, the lane
    runs made with it, the stage selection names the weights held"""
    from ml3d import models3d as M3
    if not os.path.exists(os.path.join(d, 'manifest.json')):
        return False, 'no manifest'
    m = M3.load_manifest(d)
    probs = []
    try:
        _x64()
        M3.load_net(d)
    except Exception as e:                               # noqa: BLE001
        return False, 'weights do not load: %s' % e
    if m.get('weights_sha256') != _sha(os.path.join(d, M3.WEIGHTS)):
        probs.append('weights.pkl sha256 does not match the manifest')
    if m.get('complete') is not True:
        probs.append('not complete')
    if m.get('nn1u_version') != N1U.VERSION or m.get('nn1u_stage') != stage or m.get('nn1u_arm') not in N1U.ARMS:
        probs.append('version / stage / arm %r %r %r' % (m.get('nn1u_version'), m.get('nn1u_stage'), m.get('nn1u_arm')))
    if m.get('dtype') != 'float64':
        probs.append('not a float64 net')
    bv, iv = float(m.get('best_val', float('nan'))), float(m.get('init_val', float('nan')))
    if not (math.isfinite(bv) and math.isfinite(iv)):
        probs.append('non-finite best / init val')
    elif not bv < iv:
        probs.append('best val %.4g is not below its init val %.4g' % (bv, iv))
    if not ((m.get('data') or {}).get('n_train') and (m.get('data') or {}).get('n_val')):
        probs.append('empty train / val')
    if stage == 'loop':
        las = (m.get('data') or {}).get('loop_after_weights_sha256')
        if after is None:
            probs.append('an in-loop check needs --after')
        elif _sha(os.path.join(after, M3.WEIGHTS)) != las:
            probs.append('the parent %s is not the one this model was trained after' % after)
        elif root is not None and select_path is not None:
            sel = UD.load_selection(select_path)
            try:
                require_lane(root, ('train', 'val'), las, {sp: UD.selected_cells(sel, sp) for sp in ('train', 'val')})
            except SystemExit as e:
                probs.append(str(e))
        if not (m.get('selection') or {}).get('selected_weights_sha256'):
            probs.append('stage model without its selection')
        elif m['selection']['selected_weights_sha256'] != m.get('weights_sha256'):
            probs.append('the stage selection names other weights')
    return not probs, '; '.join(probs)


def _cli(a):
    import argparse
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('oof', 'winner', 'loop', 'check'))
    ap.add_argument('model', nargs='?')
    ap.add_argument('--arm', choices=N1U.ARMS)
    ap.add_argument('--seeds', default=','.join(str(s) for s in SEEDS))
    ap.add_argument('--root')
    ap.add_argument('--models')
    ap.add_argument('--select')
    ap.add_argument('--after')
    ap.add_argument('--stage', choices=('oof', 'loop'))
    ap.add_argument('--out')
    x = ap.parse_args(a)
    _x64()
    if x.cmd == 'check':
        ok, why = check_model(x.model, x.stage, x.after, x.root, x.select)
        print('check %s: %s' % (x.model, 'ok' if ok else 'FAILED: ' + why), flush=True)
        return 0 if ok else 2
    if x.cmd == 'oof':
        train_arm(x.arm, [int(s) for s in x.seeds.split(',')], x.root, x.models, x.select)
        return 0
    if x.cmd == 'winner':
        w = winner(x.models, x.root, x.select)
        if x.out:
            from ml3d.g7 import data as D
            if os.path.exists(x.out) and D._rjson(x.out).get('weights_sha256') != w['weights_sha256']:
                raise SystemExit('REFUSED: %s names another winner (move it aside)' % x.out)
            D._wjson(x.out, w)
        print('winner %s (arm %s) common val %.6e' % (w['winner'], w['arm'], w['candidates'][0]['common_val']))
        return 0
    train_stage(x.root, x.models, x.select, x.after)
    return 0


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
