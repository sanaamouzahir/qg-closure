"""ml3d/g7/nn13_train.py -- the trainers of the 3-D NN1 (learned starting iterate) and NN3 (learned error estimate) under
the g7 port (spec experiments/S5_3d/spec/NN1_NN3_3d_g7port_spec.md v1; design g7port/NN1_NN3_DESIGN.md section 4).  The
NN2 Job 2 conventions (ml3d/g7/train.py; LOG.md sections 24-30) wherever they apply:

  * ONE input-builder path: NN1 channels = ml3d/nn12.nn1_raw + nn12.standardise on the record's stored builder inputs (the
    function rhem3._nn1_start calls through nn12.nn1_channels); NN3 input = nn13_data.n3_input (the scheme's z formula) on
    the record's features (features3d.est_features, the scheme's call).  Record = fed value = trainer input (tests).
  * the optimizer is torch.optim.Adam in JAX op for op (train._adam_step / adam_scalars, the NN2 port), coupled weight
    decay 1e-6, StepLR x0.3 every epochs // 3 epochs, early stopping (patience) on the validation functional, best state
    kept; per-epoch resume state whose configuration carries the init kind and the parent's weights sha (a state of
    another parent / kind refuses to resume).
  * out of loop first, then in loop: the in-loop stage WARM-STARTS from the out-of-loop best checkpoint (lr / 3, E / 2,
    StepLR at the same relative points), the parent's normaliser; gate: warm best val >= the parent's epoch-0 val on the
    same in-loop val set -> a fresh-init model (full recipe, own normaliser) in the same stage; the selection is
    train.select_after_fallback (fresh if it beats the parent, else the lower of warm / fresh: 'both_worse_than_parent').
    The joint stage (base + joint lane) warm-starts from the in-loop model with lr = the parent's lr / 3 (the 1-D S8 rule).
  * normaliser on exactly the trained population; per run drawn vs trained counts; weights_sha256 in every manifest;
    check_model gate (best val below the zero net's).
NN1  y = (u* - u_R) / s (nn12.nn1_target); per-record loss log(rho^2 + 1e-30), rho = |s (g - y)|_w / |s y|_w
     (nn12_train._per_record_fn 'nn1'); val functional = mean over records (zero net: 0).  Net P1 'nn1d7' sep, 37 channels
     + 4 FiLM constants; init nn12_train.init_net (last layer x 0.01: the start is u_R).  Recipe RECIPES['n1'] (design 4.1).
NN3  y = log10(e_sharp / eb) (eb = est_features' bound; 1-D train.build_n3); loss mse; net MLP 9-16-16-1 tanh, init =
     torch's own draw (init_n3_mlp9_seed0.npz, sha-gated; 1-D train_n3: _seed(0); MLP(9)); (mu, sd) = mean / std + 1e-12 of
     the trained features; recipe = 1-D v3 train_n3 (lr 2e-3, 400 epochs, batch 64, patience 40).
  python -B -m ml3d.g7.nn13_train N1|N3 <name> --root DATA --models MODELS                       (out of loop)
  python -B -m ml3d.g7.nn13_train N1loop|N3loop <name> --root DATA --models MODELS --after OOF   (in-loop stage)
  python -B -m ml3d.g7.nn13_train N1joint|N3joint <name> --root DATA --models MODELS --after LOOP (joint stage)
  python -B -m ml3d.g7.nn13_train check <model dir> --kind n1|n3 --stage oof|loop|joint"""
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

from ml3d.g7 import nn13_data as ND  # noqa: E402
from ml3d.g7 import train as T  # noqa: E402  (the torch-Adam step, select_after_fallback; read only)

RECIPES = {'n1': dict(lr=2e-3, epochs=60, batch=4, patience=40, wd=1e-6, vchunk=4, seed=0),
           'n3': dict(lr=2e-3, epochs=400, batch=64, patience=40, wd=1e-6, vchunk=4096, seed=0)}
WARM_LR_DIV, WARM_EPOCH_DIV = T.WARM_LR_DIV, T.WARM_EPOCH_DIV     # 3, 2 (the NN2 warm-stage convention)
STAGES = ('oof', 'loop', 'joint')
LOOP_LANE = {'n1': 'n1loop', 'n3': 'n3loop'}
INIT_N3 = os.path.join(HERE, 'init_n3_mlp9_seed0.npz')
INIT_N3_SHA = '2d05e8e0a00003e96d25bb2abf24780cac92c2c8e0ebe3a145b5c8c80d651cb8'   # the committed draw (test_nn13 checks it == the 1-D draw)
GAMMA = T.GAMMA
ARCH_KEYS = ('kind', 'arch', 'variant', 'cin', 'cout', 'nconst', 'film_hidden', 'layers', 'macs_per_point', 'macs_film',
             'receptive_field', 'params', 'macs', 'framework')


def lanes_of(kind, stage):
    return {'oof': ['base'], 'loop': ['base', LOOP_LANE[kind]], 'joint': ['base', 'joint']}[stage]


def _sha(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ------------------------------------------------------------------------------------------------ records -> arrays
def n1_record(r):
    """ONE NN1 record through the trainer's filters: ('keep', x32, craw (4,) float64, y32, swn (5,), den) or (reason,):
    'no_target' (has_target 0 / no ustar), 'nonfinite' (non-finite or float32-overflowing channels / target / constants),
    'degenerate' (zero scale).  The channels = nn12.nn1_raw on the stored builder inputs (the scheme's builder)."""
    from ml3d import nn12 as N12
    from ml3d import nn12_train as NT
    if not int(r.get('has_target', 0)) or 'ustar' not in r:
        return ('no_target',)
    x, craw, s = N12.nn1_raw(*ND.n1_builder_inputs(r), xp=np)
    y = N12.nn1_target(r['ustar'], r['uR'], s, np)
    craw = np.asarray(craw, dtype=np.float64)
    x32, y32 = T._cast32(x), T._cast32(y)
    if x32 is None or y32 is None or not np.all(np.isfinite(craw)) or not np.all(np.isfinite(s)):
        return ('nonfinite',)
    wf = np.ones(5) if r.get('w') is None else NT._wfield(r['w'])
    sw = np.asarray(s, dtype=np.float64) * wf
    m = float(np.max(np.abs(sw)))
    if not (m > 0 and math.isfinite(m)):
        return ('degenerate',)
    swn = sw / m
    den = float(np.sum(swn ** 2 * np.sum(np.asarray(y, dtype=np.float64).reshape(5, -1) ** 2, axis=1)))
    if not (den > 0 and math.isfinite(den)):
        return ('degenerate',)
    return ('keep', x32, craw, y32, swn, den)


def n3_record(r):
    """ONE NN3 row: ('keep', feats float64 (9,), y) or (reason,): 'nonpositive' (e_sharp / eb not positive finite: the
    1-D build_n3 skip), 'nonfinite' (features or target)"""
    es, eb = float(r.get('e_sharp', float('nan'))), float(r.get('eb', float('nan')))
    if not (math.isfinite(es) and es > 0 and math.isfinite(eb) and eb > 0):
        return ('nonpositive',)
    f = np.asarray(r['feats'], dtype=np.float64)
    y = float(np.log10(es / eb))
    if not (np.all(np.isfinite(f)) and math.isfinite(y)) or float(np.abs(f).max()) > T._F32 or abs(y) > T._F32:
        return ('nonfinite',)
    return ('keep', f, y)


def _tally(t, r, kept):
    k = '%s/%s/%s/%s' % (r.get('lane'), r.get('split'), r.get('case'), r.get('label'))
    v = t.setdefault(k, [0, 0])
    v[0] += 1
    v[1] += int(kept)


def build(kind, root, lanes, split, cap=None):
    """the arrays of one split over the lanes (records in the loaders' order): dict(arrays, n, dropped, tally, ids, raw)
    NN1: X (n, 37, N, N, N) f32, CRAW (n, 4) f64, Y (n, 5, N, N, N) f32, SW (n, 5) f32, DEN (n,) f32 (preallocated to the
    drawn count, trimmed: one copy in RAM); NN3: F (n, 9) f64, Y (n, 1) f32"""
    dropped, tally, ids = {}, {}, []
    if kind == 'n3':
        F, Y, rows = [], [], []
        for r in ND.iter_n3(root, lanes, split):
            o = n3_record(r)
            _tally(tally, r, o[0] == 'keep')
            if o[0] != 'keep':
                dropped[o[0]] = dropped.get(o[0], 0) + 1
                continue
            F.append(o[1])
            Y.append([o[2]])
            ids.append((r['lane'], r['split'], r['case'], r['label'], r['row']))
            rows.append(dict(lane=r['lane'], split=r['split'], case=r['case'], label=r['label'], run_dt=r['run_dt'],
                             third=r.get('third'), first=r.get('first'), t=r['t']))
        return dict(F=np.array(F, dtype=np.float64).reshape(-1, 9), Y=np.array(Y, dtype=np.float32).reshape(-1, 1),
                    n=len(F), dropped=dropped, tally=tally, ids=ids, rows=rows)
    if cap is None:
        cap = 0
        for lane in lanes:
            for _, _, _, m in ND.runs(root, lane, split) or []:
                cap += int(m.get('n1_n_selected', 0))
    X = Y = None
    CR, SW, DEN, rows = [], [], [], []
    n = 0
    for r in ND.iter_n1(root, lanes, split):
        o = n1_record(r)
        _tally(tally, r, o[0] == 'keep')
        if o[0] != 'keep':
            dropped[o[0]] = dropped.get(o[0], 0) + 1
            continue
        _, x32, craw, y32, swn, den = o
        if X is None:
            X = np.empty((cap,) + x32.shape, dtype=np.float32)
            Y = np.empty((cap,) + y32.shape, dtype=np.float32)
        X[n], Y[n] = x32, y32
        CR.append(craw)
        SW.append(swn)
        DEN.append(den)
        ids.append((r['lane'], r['split'], r['case'], r['label'], r.get('pos')))
        rows.append(dict(lane=r['lane'], split=r['split'], case=r['case'], label=r['label'], run_dt=r['run_dt'],
                         third=r.get('third'), t=r.get('t_step'), q_geo=r.get('q_geo'), npass=r.get('npass'),
                         crate_measured=r.get('crate_measured'), formula_ok=r.get('formula_ok')))
        n += 1
    if X is None:
        X = np.zeros((0, 37, 1, 1, 1), np.float32)
        Y = np.zeros((0, 5, 1, 1, 1), np.float32)
    return dict(X=X[:n], Y=Y[:n], CRAW=np.array(CR, dtype=np.float64).reshape(-1, 4),
                SW=np.array(SW, dtype=np.float32).reshape(-1, 5), DEN=np.array(DEN, dtype=np.float32), n=n,
                dropped=dropped, tally=tally, ids=ids, rows=rows)


def own_norm(kind, ds):
    """the normaliser of exactly the records of ds (the trained population): NN1 consts [mu, sd] of the raw FiLM constants
    (nn12_train.fit_consts: sd floored 1e-12); NN3 (mu, sd + 1e-12) of the features (1-D train_n3)"""
    if not ds['n']:
        raise ValueError('%s: empty training set (no normaliser)' % kind)
    if kind == 'n1':
        from ml3d import nn12_train as NT
        return NT.fit_consts(ds['CRAW'])
    return [ds['F'].mean(0).tolist(), (ds['F'].std(0) + 1e-12).tolist()]


def inputs(kind, ds, norm):
    """the trainer's net inputs of ds under the normaliser: NN1 (X, C f32, Y, SW, DEN); NN3 (Z f32, Y)"""
    if kind == 'n1':
        from ml3d import nn12 as N12
        C = np.asarray(N12.standardise(ds['CRAW'], norm, np), dtype=np.float32).reshape(-1, 4)
        return (ds['X'], C, ds['Y'], ds['SW'], ds['DEN'])
    Z = np.asarray(ND.n3_input(ds['F'], norm[0], norm[1]), dtype=np.float32).reshape(-1, 9)
    return (Z, ds['Y'])


def per_record_fn(kind, net):
    """f(params, *batch) -> per-record loss (B,)"""
    import jax.numpy as jnp
    if kind == 'n1':
        from ml3d import nn12_train as NT
        g = NT._per_record_fn('nn1', net)

        def f1(p, X, C, Y, SW, DEN):
            return g(p, X, C, Y, SW, DEN, None, None)
        return f1

    def f3(p, Z, Y):
        out = net.apply_batch(p, Z).astype(jnp.float32)
        return jnp.sum((out - Y) ** 2, axis=1)
    return f3


def zero_net_val(kind, A):
    """the validation functional at net output 0: NN1 mean log(|s y|^2 / den) (= 0 up to float32 rounding); NN3 mean y^2"""
    if kind == 'n1':
        X, C, Y, SW, DEN = A
        r2 = np.sum(SW.astype(np.float64) ** 2 * np.sum(Y.astype(np.float64).reshape(len(Y), 5, -1) ** 2, axis=2), axis=1)
        return float(np.mean(np.log(r2 / DEN.astype(np.float64) + 1e-30)))
    return float(np.mean(A[1].astype(np.float64) ** 2))


# ------------------------------------------------------------------------------------------------ the fit
def _digest(*sets):
    h = hashlib.sha256()
    for A in sets:
        for x in A:
            x = np.asarray(x)
            h.update(repr((x.shape, str(x.dtype))).encode())
            h.update(memoryview(np.ascontiguousarray(x)).cast('B'))     # no copy of a contiguous array (RAM, review)
    return h.hexdigest()


def val_loss(jper, Pf, A, vchunk):
    import jax.numpy as jnp
    n = len(A[0])
    tot = 0.0
    for i in range(0, n, vchunk):
        tot += float(np.sum(np.asarray(jper(Pf, *[jnp.asarray(a[i:i + vchunk]) for a in A]), dtype=np.float64)))
    return tot / max(n, 1)


def fit(kind, net, A, Av, epochs, lr, wd, batch, patience, seed, vchunk, log=sys.stdout, state_path=None,
        stop_after=None, parent_sha=None, init_kind=None, on_init=None):
    """torch Adam (train._adam_step) on the mean per-record loss; StepLR x0.3 every max(epochs // 3, 1) epochs (stepped
    after the epoch, as train.fit); val after every epoch; improve iff val < best - 1e-12; patience; best state restored.
    Batch order: default_rng(seed).permutation per epoch (train.fit, one group).  Resume: the whole state after every
    epoch; the configuration (recipe, shapes, data digest, parent sha, init kind) must match.  Returns (best, epoch, hist)
    or None when stop_after left early (test hook)."""
    import jax
    import jax.numpy as jnp
    if not len(A[0]) or not len(Av[0]):
        raise ValueError('fit: empty training (%d) or validation (%d) set' % (len(A[0]), len(Av[0])))
    leaves, tdef = jax.tree_util.tree_flatten(net.params)
    per = per_record_fn(kind, net)

    def unf(P):
        return jax.tree_util.tree_unflatten(tdef, P)

    def loss_fn(P, *b):
        return jnp.mean(per(unf(P), *b))

    vg = jax.jit(jax.value_and_grad(loss_fn))
    upd = jax.jit(T._adam_step)
    jper = jax.jit(lambda P, *b: per(unf(P), *b))
    Pf = [jnp.asarray(a, jnp.float32) for a in leaves]
    if on_init is not None:
        on_init([np.asarray(a) for a in Pf])
    Mm = [jnp.zeros_like(a) for a in Pf]
    Vv = [jnp.zeros_like(a) for a in Pf]
    t, lr_cur, best, bad, hist, ep0, done = 0, float(lr), (np.inf, -1, None), 0, [], 0, False
    rng = np.random.default_rng(seed)
    step_size = max(int(epochs) // 3, 1)
    cfg = dict(kind=kind, epochs=int(epochs), lr=float(lr), wd=float(wd), batch=int(batch), patience=int(patience),
               seed=int(seed), shapes=[list(np.shape(a)) for a in Pf], data=_digest(A, Av),
               parent_weights_sha256=None if parent_sha is None else str(parent_sha),
               init_kind=None if init_kind is None else str(init_kind))
    if state_path is not None and os.path.exists(state_path):
        with open(state_path, 'rb') as fh:
            S = pickle.load(fh)
        if S['cfg'] != cfg:
            raise RuntimeError('fit resume: %s was written under another configuration (%s)' % (
                state_path, {k: (S['cfg'].get(k), cfg[k]) for k in cfg if S['cfg'].get(k) != cfg[k] and k != 'data'}))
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
        perm = rng.permutation(n)
        for i in range(0, n, int(batch)):
            idx = perm[i:i + int(batch)]
            loss, gr = vg(Pf, *[jnp.asarray(a[idx]) for a in A])
            t += 1
            ss, b2s = T.adam_scalars(t, lr_cur)
            Pf, Mm, Vv = upd(Pf, Mm, Vv, gr, jnp.float32(ss), jnp.float32(b2s), jnp.float32(wd))
            tl += float(loss) * len(idx)
            cnt += len(idx)
        if (ep + 1) % step_size == 0:
            lr_cur = lr_cur * GAMMA
        vl = val_loss(jper, Pf, Av, int(vchunk))
        hist.append((ep, tl / max(cnt, 1), vl))
        stop = False
        if math.isfinite(vl) and vl < best[0] - 1e-12:   # a non-finite val never becomes the best (L016)
            best, bad = (vl, ep, [a for a in Pf]), 0
        else:
            bad += 1
            stop = bad >= int(patience)
        save_state(ep + 1, stop or ep + 1 >= int(epochs))
        if ep % 10 == 0:
            print('  epoch %4d train %.4e val %.4e' % (ep, tl / max(cnt, 1), vl), file=log, flush=True)
        if stop:
            break
        if stop_after is not None and ep >= stop_after:
            return None
    if best[2] is None:
        raise RuntimeError('fit: no finite validation loss in %d epochs; nothing to save' % len(hist))
    net.params = unf([jnp.asarray(a) for a in best[2]])
    return best[0], best[1], hist


# ------------------------------------------------------------------------------------------------ nets
def fresh_net(kind, name, seed=0):
    """NN1: nn12_train.init_net('nn1', seed) (P1 nn1d7 sep, cin 37, nconst 4; last layer x 0.01).  NN3: the MLP 9-16-16-1
    with torch's own draw (init_n3_mlp9_seed0.npz: torch.manual_seed(0); 1-D models.MLP(9)), kernels = W^T"""
    import jax.numpy as jnp
    from ml3d import models3d as M3
    if kind == 'n1':
        from ml3d import nn12_train as NT
        net = NT.init_net('nn1', seed=seed, name=name)
        return net, dict(init='nn12_train.init_net seed %d (last layer x 0.01)' % seed)
    net = M3.build('N3', cin=9, seed=seed, name=name)
    sha = _sha(INIT_N3)
    if INIT_N3_SHA is not None and sha != INIT_N3_SHA:
        raise SystemExit('REFUSED: %s sha256 %s, expected %s' % (INIT_N3, sha, INIT_N3_SHA))
    z = dict(np.load(INIT_N3, allow_pickle=False))
    P = {}
    for i in range(3):
        k = 'dense%d' % i
        kern = np.asarray(z['W%d' % i], np.float32).T
        if tuple(kern.shape) != tuple(np.shape(net.params[k]['kernel'])):
            raise SystemExit('REFUSED: the N3 init file does not fit the 9-16-16-1 MLP (%s)' % k)
        P[k] = {'kernel': jnp.asarray(kern), 'bias': jnp.asarray(np.asarray(z['b%d' % i], np.float32))}
    net.params = P
    return net, dict(init='torch.manual_seed(%d); 1-D models.MLP(9) (init_n3_mlp9_seed0.npz)' % seed, init_sha256=sha)


def save_model(d, net, meta):
    """models3d.save_net + weights_sha256 in the manifest (every model, L026)"""
    from ml3d import models3d as M3
    M3.save_net(d, net, meta)
    m = M3.load_manifest(d)
    m['weights_sha256'] = _sha(os.path.join(d, M3.WEIGHTS))
    with open(os.path.join(d, 'manifest.json.tmp'), 'w') as fh:
        json.dump(m, fh, indent=1, default=M3._json_default)
    os.replace(os.path.join(d, 'manifest.json.tmp'), os.path.join(d, 'manifest.json'))
    net.meta = m
    return m


def parent_of(after, kind, want_stage):
    """the warm parent: (net, norm, manifest, info); refused unless complete, of this kind and stage, with a matching
    weights_sha256 and its normaliser (no default, L026)"""
    from ml3d import models3d as M3
    if after is None or not os.path.exists(os.path.join(str(after), 'manifest.json')) or \
            not os.path.exists(os.path.join(str(after), M3.WEIGHTS)):
        raise SystemExit('REFUSED: the warm stage needs its parent model: %s has no manifest / weights' % after)
    m = M3.load_manifest(after)
    if m.get('complete') is not True or m.get('nn13_kind') != kind or m.get('nn13_stage') != want_stage:
        raise SystemExit('REFUSED: %s is not a complete %s model of stage %s (kind %r, stage %r)' % (
            after, kind, want_stage, m.get('nn13_kind'), m.get('nn13_stage')))
    got = _sha(os.path.join(after, M3.WEIGHTS))
    if not m.get('weights_sha256') or m['weights_sha256'] != got:
        raise SystemExit('REFUSED: %s: weights sha256 %s, its manifest says %s' % (after, got, m.get('weights_sha256')))
    norm = m.get('consts') if kind == 'n1' else ([m.get('mu'), m.get('sd')] if m.get('mu') is not None else None)
    if not norm or norm[0] is None or norm[1] is None:
        raise SystemExit('REFUSED: %s: no normaliser in its manifest' % after)
    if want_stage == 'loop' and (m.get('selection') or {}).get('selected_weights_sha256') != got:
        raise SystemExit('REFUSED: %s is not the SELECTED in-loop model of its stage' % after)
    return M3.load_net(after), norm, m, dict(parent=after, parent_name=m.get('name'), weights_sha256=got,
                                             parent_best_val=m.get('best_val'), parent_stage=want_stage)


def require_lane(root, lane, splits, kind, sha):
    """every run of the lane (train and val) was made with exactly the parent's weights as net `kind`"""
    n = 0
    for sp in splits:
        for case, lab, dd, m in ND.runs(root, lane, sp) or []:
            got = ((m.get('nets') or {}).get(kind) or {}).get('weights_sha256')
            if got != sha:
                raise SystemExit('REFUSED: %s was made with %s net %s, not %s' % (dd, kind, got, sha))
            n += 1
    if n == 0:
        raise SystemExit('REFUSED: no %s runs under %s' % (lane, root))
    return n


# ------------------------------------------------------------------------------------------------ one training run
def train_net(kind, name, root, models, stage='oof', init='fresh', after=None, log=sys.stdout, stop_after=None,
              on_init=None, recipe_over=None):
    """one model.  stage 'oof' (lanes base; fresh only), 'loop' (base + the kind's loop lane; after = the oof model),
    'joint' (base + joint; after = the loop model).  init 'warm' (loop / joint: from `after`) or 'fresh'."""
    from ml3d import models3d as M3
    if kind not in RECIPES or stage not in STAGES or init not in ('warm', 'fresh') or (stage == 'oof' and init != 'fresh'):
        raise ValueError('train_net: kind %r stage %r init %r' % (kind, stage, init))
    R = dict(RECIPES[kind], **(recipe_over or {}))
    lanes = lanes_of(kind, stage)
    parent = None
    after_sha = None
    if stage != 'oof':
        want = {'loop': 'oof', 'joint': 'loop'}[stage]
        parent = parent_of(after, kind, want)            # refuses before any data is read (also for the fresh fallback:
        after_sha = parent[3]['weights_sha256']          # its records are the lane the parent made)
        require_lane(root, lanes[1], ('train', 'val'), kind, after_sha)
    warm = init == 'warm'
    if warm:
        if stage == 'joint' and (parent[2].get('recipe') or {}).get('lr') is None:     # L026: no silent default
            raise SystemExit('REFUSED: the joint parent %s names no recipe lr' % after)
        lr_star = float(parent[2]['recipe']['lr']) if stage == 'joint' else float(R['lr'])
        lr_run, ep_run = lr_star / WARM_LR_DIV, max(int(R['epochs']) // WARM_EPOCH_DIV, 1)
    else:
        lr_run, ep_run = float(R['lr']), int(R['epochs'])
    recipe = dict(kind=kind, stage=stage, init=init, lr=lr_run, epochs=ep_run, step_size=max(ep_run // 3, 1), gamma=GAMMA,
                  patience=R['patience'], batch=R['batch'], weight_decay=R['wd'], seed=R['seed'],
                  rule=('warm: lr = %s / 3, epochs = E* / 2, StepLR x0.3 every epochs // 3' % (
                      "the parent's lr" if stage == 'joint' else 'lr*') if warm else 'full recipe'))
    d = os.path.join(models, name)
    if os.path.exists(os.path.join(d, 'manifest.json')) and M3.load_manifest(d).get('complete') is True:
        mm = M3.load_manifest(d)
        if stage != 'oof' and (mm.get('data') or {}).get('loop_after_weights_sha256') != after_sha:
            raise SystemExit('REFUSED: %s exists but was trained after another parent (move it aside)' % d)
        print('%s %s: complete model exists (%s); nothing to do' % (kind, name, d), file=log, flush=True)
        return M3.load_net(d), mm
    tr = build(kind, root, lanes, 'train')
    va = build(kind, root, lanes, 'val')
    if not tr['n'] or not va['n']:
        raise ValueError('%s %s: empty train (%d) or val (%d) set; dropped %s / %s' % (kind, name, tr['n'], va['n'],
                                                                                    tr['dropped'], va['dropped']))
    norm_own = own_norm(kind, tr)                        # exactly the trained population (the same ds)
    norm = parent[1] if warm else norm_own
    A, Av = inputs(kind, tr, norm), inputs(kind, va, norm)
    for lab, t_ in (('train', tr['tally']), ('val', va['tally'])):
        for k_ in sorted(t_):
            print('%s %s: %s run %s: %d drawn records read, %d trained' % (kind, name, lab, k_, t_[k_][0], t_[k_][1]),
                  file=log, flush=True)
    if warm:
        net = parent[0]                                  # the parent's architecture keys only (no parent labels leak)
        net.meta = {k: v for k, v in net.meta.items() if k in ARCH_KEYS}
    else:
        net, initinfo = fresh_net(kind, name, R['seed'])
    wst = None
    if warm:
        drift = (np.abs(np.asarray(norm_own[0]) - np.asarray(norm[0])) / np.maximum(np.asarray(norm[1]), 1e-12)).tolist()
        wst = dict(parent[3], norm_inloop_population=norm_own, norm_drift=drift,
                   norm_drift_rule='|mu_inloop - mu_parent| / sd_parent (record only)')
        wst['parent_val_epoch0'] = parent_val0(kind, net, Av, int(R['vchunk']))
        wst['parent_val_epoch0_set'] = '+'.join(lanes) + ' val'
        print('%s %s: warm parent %s: val %.6e at epoch 0 on %s' % (kind, name, after, wst['parent_val_epoch0'],
                                                                     wst['parent_val_epoch0_set']), file=log, flush=True)
    print('%s %s: recipe %s; train %d val %d records' % (kind, name, json.dumps(recipe), tr['n'], va['n']), file=log,
          flush=True)
    os.makedirs(os.path.join(d, 'state'), exist_ok=True)
    r = fit(kind, net, A, Av, ep_run, lr_run, R['wd'], R['batch'], R['patience'], R['seed'], R['vchunk'], log,
            os.path.join(d, 'state', 'fit_state.pkl'), stop_after, parent_sha=after_sha, init_kind=init,
            on_init=on_init)
    if r is None:
        return None, None
    best, ep, hist = r
    zv = zero_net_val(kind, Av)
    meta = dict(nn13_kind=kind, nn13_stage=stage, init_kind=init, recipe=recipe, best_val=best, best_epoch=ep,
                zero_net_val=zv, history=hist, warm_start=wst,
                data=dict(lanes=lanes, root=root, n_train=tr['n'], n_val=va['n'], dropped_train=tr['dropped'],
                          dropped_val=va['dropped'], per_run_train=tr['tally'], per_run_val=va['tally'],
                          loop=stage != 'oof', loop_after=after, loop_after_weights_sha256=after_sha,
                          norm_source='parent' if warm else 'own', norm_population=(None if warm else tr['n']),
                          norm_population_inloop=(tr['n'] if warm else None),
                          n3_per_run=ND.N3_PER_RUN if kind == 'n3' else None,
                          nn1_per_run=ND.NN1_PER_RUN if kind == 'n1' else None),
                optimizer=dict(name='Adam (torch semantics, ml3d/g7/train._adam_step)', lr=lr_run, weight_decay=R['wd'],
                               betas=[T.B1, T.B2], eps=T.EPS),
                schedule=dict(name='StepLR', step_size=max(ep_run // 3, 1), gamma=GAMMA), epochs=ep_run,
                batch=R['batch'], patience=R['patience'], seed=R['seed'], date=time.strftime('%Y-%m-%d %H:%M'),
                complete=True)
    if not warm:
        meta['init'] = initinfo
    if kind == 'n1':
        from ml3d import nn12 as N12
        meta.update(consts=[list(map(float, norm[0])), list(map(float, norm[1]))], channels=list(N12.NN1_CHANNELS),
                    const_names=list(N12.NN1_CONSTS), version=N12.VERSION['NN1'], target='(u* - u_R)/s',
                    loss='mean log(rho^2 + 1e-30), rho = |s(g-y)|_w / |s y|_w')
    else:
        from ml3d import features3d as F3
        meta.update(mu=list(map(float, norm[0])), sd=list(map(float, norm[1])), features=list(F3.N3_FEATURES),
                    features_version=F3.FEATURES_VERSION['N3'], target='log10(e_sharp/e_bound)', loss='mse')
    m = save_model(d, net, meta)
    print('%s %s: best val %.6e at epoch %d (zero net %.6e)%s; saved %s' % (
        kind, name, best, ep, zv, '' if wst is None else ', warm parent %.6e at epoch 0' % wst['parent_val_epoch0'], d),
        file=log, flush=True)
    return net, m


def parent_val0(kind, net, Av, vchunk):
    """the warm parent's own validation functional on the stage's val set before any training (the gate's reference;
    the same val_loss as fit's early stopping)"""
    jper, Pf = _jper(kind, net)
    return val_loss(jper, Pf, Av, vchunk)


def _jper(kind, net):
    import jax
    import jax.numpy as jnp
    leaves, tdef = jax.tree_util.tree_flatten(net.params)
    per = per_record_fn(kind, net)
    return jax.jit(lambda P, *b: per(jax.tree_util.tree_unflatten(tdef, P), *b)), [jnp.asarray(a, jnp.float32)
                                                                                    for a in leaves]


def train_stage(kind, base, root, models, stage, after, log=sys.stdout, stop_after_warm=None, stop_after_fresh=None,
                recipe_over=None):
    """the in-loop / joint STAGE: <base>_warm (warm from `after`), the gate (warm best val >= the parent's epoch-0 val ->
    <base>_fresh in the same call), train.select_after_fallback, the selected model written as <base> with manifest
    'selection' (recomputed from the complete sub-models on every call: deterministic on resume)"""
    from ml3d import models3d as M3
    if stage not in ('loop', 'joint'):
        raise ValueError(stage)
    d = os.path.join(models, base)
    if os.path.exists(os.path.join(d, 'manifest.json')) and not (M3.load_manifest(d).get('selection') or {}).get(
            'selected_weights_sha256'):
        raise SystemExit('REFUSED: %s exists without a stage selection (move it aside)' % d)
    nw, nf = base + '_warm', base + '_fresh'
    _, wm = train_net(kind, nw, root, models, stage, 'warm', after, log, stop_after_warm, recipe_over=recipe_over)
    if wm is None:
        return None, None
    pv, bv = float(wm['warm_start']['parent_val_epoch0']), float(wm['best_val'])
    if not (math.isfinite(pv) and math.isfinite(bv)):
        raise RuntimeError('train_stage %s: non-finite warm best val %r / parent val %r' % (base, bv, pv))
    sel = dict(warm_model=nw, warm_best_val=bv, parent_val_epoch0=pv, warm_weights_sha256=wm['weights_sha256'],
               gate='warm best val >= parent val at epoch 0 (same val set) -> fresh-init fallback (Sanaa 28 Oct)')
    if bv >= pv:
        print('%s %s: EVENT warm_worse_than_parent: warm %.6e >= parent %.6e -> fresh run %s' % (kind, base, bv, pv, nf),
              file=log, flush=True)
        _, fm = train_net(kind, nf, root, models, stage, 'fresh', after, log, stop_after_fresh, recipe_over=recipe_over)
        if fm is None:
            return None, None
        fbv = float(fm['best_val'])
        which, event, reason = T.select_after_fallback(pv, bv, fbv)
        sel.update(event=event, selected=which, selected_model=(nf if which == 'fresh' else nw), fresh_model=nf,
                   fresh_best_val=fbv, fresh_weights_sha256=fm['weights_sha256'], reason=reason)
        if event == 'both_worse_than_parent':
            print('%s %s: EVENT both_worse_than_parent: parent %.6e, warm %.6e, fresh %.6e -> %s' % (
                kind, base, pv, bv, fbv, which), file=log, flush=True)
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
            raise SystemExit('REFUSED: %s exists with another selection (%s) (move it aside)' % (d, old.get('selected_model')))
        return M3.load_net(d), M3.load_manifest(d)
    net = M3.load_net(os.path.join(models, src))
    meta = {k: v for k, v in sm.items() if k not in ('weights_sha256', 'name')}
    meta['selection'] = sel
    m = save_model(d, net, meta)
    print('%s %s: selected %s (%s); written as %s' % (kind, base, src, sel['reason'], d), file=log, flush=True)
    return net, m


def check_model(d, kind, stage, after=None, root=None):
    """a training stage is done only if its model is complete, loadable, of the kind / stage asked, its weights match the
    manifest sha, its best val is finite and below the zero net's, and the train / val sets were not empty; loop / joint:
    a warm model names its parent = the lane's net, a fresh one names the lane's net and has no warm parent"""
    from ml3d import models3d as M3
    if not os.path.exists(os.path.join(d, 'manifest.json')):
        return False, 'no manifest'
    m = M3.load_manifest(d)
    try:
        M3.load_net(d)
    except Exception as e:                               # noqa: BLE001
        return False, 'weights do not load: %s' % e
    probs = []
    if not m.get('weights_sha256') or m['weights_sha256'] != _sha(os.path.join(d, M3.WEIGHTS)):
        probs.append('weights.pkl sha256 does not match the manifest')
    if m.get('complete') is not True:
        probs.append('not complete')
    if m.get('nn13_kind') != kind or m.get('nn13_stage') != stage:
        probs.append('kind / stage %r / %r' % (m.get('nn13_kind'), m.get('nn13_stage')))
    bv, zv = float(m.get('best_val', float('nan'))), float(m.get('zero_net_val', float('nan')))
    if not (math.isfinite(bv) and math.isfinite(zv)):
        probs.append('non-finite best / zero val')
    elif not bv < zv:
        probs.append('best val %.4g is not below the zero net %.4g' % (bv, zv))
    if not ((m.get('data') or {}).get('n_train') and (m.get('data') or {}).get('n_val')):
        probs.append('empty train / val')
    if stage != 'oof':
        ws, las = m.get('warm_start') or {}, (m.get('data') or {}).get('loop_after_weights_sha256')
        if after is None:                                # verified against the parent ON DISK, not the label alone
            probs.append('an in-loop / joint check needs --after (the parent model)')
        else:
            pa = os.path.join(after, M3.WEIGHTS)
            if not os.path.exists(pa) or _sha(pa) != las:
                probs.append('the parent %s is not the one this model was trained after (%s)' % (after, las))
            if root is not None:
                try:
                    require_lane(root, lanes_of(kind, stage)[1], ('train', 'val'), kind, las)
                except SystemExit as e:
                    probs.append(str(e))
        if m.get('init_kind') == 'warm':
            if not ws.get('weights_sha256') or ws.get('weights_sha256') != las:
                probs.append('warm model without its parent sha (or another parent than the lane net)')
        elif m.get('init_kind') == 'fresh':
            if not las or m.get('warm_start'):
                probs.append('fresh model without the lane net sha (or with a warm parent)')
        else:
            probs.append('in-loop model without init_kind')
        if not (m.get('selection') or {}).get('selected_weights_sha256'):
            probs.append('stage model without its selection')
        elif m['selection']['selected_weights_sha256'] != m.get('weights_sha256'):
            probs.append('the stage selection names weights %s, the model holds %s' % (
                m['selection']['selected_weights_sha256'], m.get('weights_sha256')))
    return not probs, '; '.join(probs)


def _cli(a):
    if not a or '--help' in a or '-h' in a:
        print(__doc__)
        return 0
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_deterministic_ops=true')
    kind_, name = a[0], a[1]

    def opt(k, dflt=None):
        return a[a.index(k) + 1] if k in a else dflt
    if kind_ == 'check':
        ok, why = check_model(name, opt('--kind'), opt('--stage'), opt('--after'), opt('--root'))
        print('check %s: %s' % (name, 'ok' if ok else 'FAILED: ' + why), flush=True)
        return 0 if ok else 2
    root, models = opt('--root'), opt('--models')
    if not root or not models:
        raise SystemExit('--root and --models are required')
    table = {'N1': ('n1', 'oof'), 'N3': ('n3', 'oof'), 'N1loop': ('n1', 'loop'), 'N3loop': ('n3', 'loop'),
             'N1joint': ('n1', 'joint'), 'N3joint': ('n3', 'joint')}
    if kind_ not in table:
        raise SystemExit('nn13_train: kind must be one of %s or check, got %r' % (sorted(table), kind_))
    kind, stage = table[kind_]
    if stage == 'oof':
        if opt('--after'):
            raise SystemExit('REFUSED: the out-of-loop model has no parent (--after)')
        train_net(kind, name, root, models, 'oof', 'fresh')
    else:
        train_stage(kind, name, root, models, stage, opt('--after'))
    return 0


if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
