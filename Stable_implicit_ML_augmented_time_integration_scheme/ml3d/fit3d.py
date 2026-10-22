"""ml3d/fit3d.py -- THE training loop of the 3-D nets (JAX + optax), shared by v3 (ml3d/v3/train.py) and v2
(ml3d/v2/train_pred.py, train_est.py).  Port of HOI ml/models_jax.fit (true resume, ResumeMismatch, NonFiniteLoss, atomic
per-epoch state) with the v3 torch fit's per-record weights (train.fit: loss = mean of w (net - y)^2).

  * Adam with COUPLED L2 (torch Adam(weight_decay) and models_jax: g + wd p, then Adam): optax.chain(add_decayed_weights,
    scale_by_adam); the learning rate is applied by hand from an EPOCH schedule (no optax schedule state):
      'step3'    lr x 0.3 every max(epochs // 3, 1) epochs   (v3 torch StepLR, the 1-D v3 trainers)
      'drop80'   lr x 0.3 after epoch index 80               (v2 JAX trainers, models_jax.fit)
      'cosine'   lr0 * 0.5 (1 + cos(pi ep / epochs))
      'constant' lr0
  * every epoch, groups in a fixed order (grouped by spatial shape, as 1-D groups by n); inside a group a numpy
    Generator permutation and consecutive batches (the short last batch is its own step); one Adam state across groups;
  * validation = unweighted mean over val groups of each group's weighted MSE (pooled over the group's elements);
    improvement iff val < best - 1e-12, else bad += 1 and stop at bad >= patience; best params restored;
  * TRUE RESUME (state_path): at the end of every epoch the whole loop state (params, Adam state, epoch, best, patience
    counter, history, the Generator state, finished) is written atomically; resume=True restores it; a resume under another
    config (shapes, batch, epochs, lr0, wd, patience, schedule, data sha256, extra options) raises ResumeMismatch.
  * a non-finite batch or val loss aborts with NonFiniteLoss (no silent NaN epochs).
Determinism: set XLA_FLAGS=--xla_gpu_deterministic_ops=true before jax is imported (deterministic_env(), called by the
trainers' CLIs first thing); float32 forward (the nets), float32 data, float64 loss accumulation on the host."""
import hashlib
import math
import os
import pickle
import time

import numpy as np

SCHEDULES = ('step3', 'drop80', 'cosine', 'constant')


class NonFiniteLoss(RuntimeError):
    pass


class ResumeMismatch(RuntimeError):
    pass


STATE_VERSION = 1


def deterministic_env():
    """XLA deterministic GPU ops (must run before the first jax import; a no-op afterwards, recorded by the caller)"""
    f = os.environ.get('XLA_FLAGS', '')
    if '--xla_gpu_deterministic_ops' not in f:
        os.environ['XLA_FLAGS'] = (f + ' --xla_gpu_deterministic_ops=true').strip()
    return os.environ['XLA_FLAGS']


def resolve_device(device='auto'):
    """'auto' -> the first GPU when jax sees one, else the CPU; 'gpu' without a GPU raises"""
    import jax
    d = (device or 'auto').lower()
    gpus = [x for x in jax.devices() if x.platform == 'gpu']
    if d in ('auto', 'gpu', 'cuda'):
        if gpus:
            return gpus[0]
        if d != 'auto':
            raise RuntimeError('device %r requested but jax sees no GPU' % device)
    return jax.devices('cpu')[0]


def lr_at(schedule, lr0, ep, epochs):
    if schedule == 'step3':
        return lr0 * 0.3 ** (ep // max(epochs // 3, 1))
    if schedule == 'drop80':
        return lr0 * (0.3 if ep > 80 else 1.0)
    if schedule == 'cosine':
        return lr0 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
    if schedule == 'constant':
        return lr0
    raise ValueError('schedule %r: one of %s' % (schedule, SCHEDULES))


def _glen(g):
    """samples in a group: a tuple (X, C, Y, W) of arrays, or a lazy group (ml3d/lazy3d.py: __len__, get, digest)"""
    return len(g) if hasattr(g, 'get') else len(g[0])


def _gbatch(g, idx):
    """(X, C, Y, W) of the samples idx of a group (a lazy group builds them from the records now)"""
    if hasattr(g, 'get'):
        return g.get(idx)
    X, C, Y, W = g
    return X[idx], (None if C is None else C[idx]), Y[idx], W[idx]


def _has_c(g):
    if hasattr(g, 'get'):
        return g.get([0])[1] is not None
    return g[1] is not None


def data_digest(groups):
    """sha256 over shapes and bytes of every array of every group (lazy group: its record-identity digest), in order"""
    h = hashlib.sha256()
    for g in groups:
        if hasattr(g, 'digest'):
            h.update(('lazy:' + g.digest()).encode())
            continue
        for a in g:
            if a is None:
                h.update(b'None')
                continue
            a = np.ascontiguousarray(a)
            h.update(repr((a.shape, str(a.dtype))).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def group_by_shape(X, C, Y, W):
    """lists of samples -> [(X (n, ...), C (n, k) | None, Y (n, ...), W (n,))] grouped by the sample shape, in first-
    appearance order; float32"""
    order, g = [], {}
    for i, x in enumerate(X):
        k = tuple(np.shape(x))
        if k not in g:
            g[k] = []
            order.append(k)
        g[k].append(i)
    out = []
    for k in order:
        idx = g[k]
        out.append((np.stack([X[i] for i in idx]).astype(np.float32),
                    None if C is None else np.stack([C[i] for i in idx]).astype(np.float32),
                    np.stack([Y[i] for i in idx]).astype(np.float32),
                    np.asarray([W[i] for i in idx], dtype=np.float32)))
    return out


def _save_state(path, st):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        pickle.dump(st, fh, protocol=4)
    os.replace(tmp, path)


def load_state(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def fit(net, groups, val_groups, epochs=120, lr=2e-3, wd=1e-6, batch=32, patience=40, schedule='step3', seed=0,
        log=None, device='auto', state_path=None, resume=False, config_extra=None, vchunk=8, stop_after=None):
    """train net.params in place (best params restored); groups / val_groups from group_by_shape.  Returns info dict
    (best_val, best_epoch, epochs_run, history [(epoch, train, val, lr)], steps, resumed_from, segments, device).
    stop_after (test hook): leave the loop after that epoch index as if the job were killed (state written, not finished)."""
    import jax
    import jax.numpy as jnp
    import optax
    if not groups or not sum(_glen(g) for g in groups):
        raise ValueError('fit: empty training set')
    if not val_groups or not sum(_glen(g) for g in val_groups):
        raise ValueError('fit: empty validation set (early stopping needs one)')
    dev = resolve_device(device)
    tx = optax.chain(optax.add_decayed_weights(wd), optax.scale_by_adam())
    has_c = _has_c(groups[0])

    def loss_fn(p, x, c, y, w):
        out = net.apply_batch(p, x, c) if has_c or net.kind != 'N3' else net.apply_batch(p, x)
        e = (out.astype(jnp.float32) - y) ** 2
        return jnp.mean(w.reshape((-1,) + (1,) * (e.ndim - 1)) * e)

    @jax.jit
    def step(p, s, x, c, y, w, lr_):
        l, g = jax.value_and_grad(loss_fn)(p, x, c, y, w)
        u, s = tx.update(g, s, p)
        p = jax.tree_util.tree_map(lambda a, b: a - lr_ * b, p, u)
        return p, s, l

    @jax.jit
    def sse(p, x, c, y, w):
        out = net.apply_batch(p, x, c) if has_c or net.kind != 'N3' else net.apply_batch(p, x)
        e = (out.astype(jnp.float32) - y) ** 2
        return jnp.sum(w.reshape((-1,) + (1,) * (e.ndim - 1)) * e), e.size

    def put(a):
        return None if a is None else jax.device_put(jnp.asarray(a), dev)

    def vloss(p):
        per = []
        for g in val_groups:
            tot, nel = 0.0, 0
            n = _glen(g)
            for i in range(0, n, vchunk):
                X, C, Y, W = _gbatch(g, np.arange(i, min(i + vchunk, n)))
                s_, n_ = sse(p, put(X), put(C), put(Y), put(W))
                tot += float(s_)
                nel += int(n_)
            per.append(tot / max(nel, 1))
        return float(np.mean(per)), per

    rng = np.random.default_rng(seed)
    p = jax.device_put(net.params, dev)
    s = tx.init(p)
    cfg = dict(version=STATE_VERSION, shapes=repr(jax.tree_util.tree_map(lambda a: tuple(a.shape), net.params)),
               batch=int(batch), epochs=int(epochs), lr0=float(lr), wd=float(wd),
               patience=None if patience is None else int(patience), schedule=str(schedule), seed=int(seed),
               data_sha256=data_digest([g for G in (groups, val_groups) for g in G]),
               extra=None if config_extra is None else {str(k): (v if isinstance(v, (str, int, float, bool, type(None)))
                                                                 else repr(v)) for k, v in sorted(config_extra.items())})
    best, best_p, best_ep, bad, hist, t = np.inf, None, -1, 0, [], 0
    ep0, finished, segments = 0, False, []
    if resume and state_path is not None and os.path.exists(state_path):
        S = load_state(state_path)
        diff = {k: (S['config'].get(k), cfg[k]) for k in cfg if S['config'].get(k) != cfg[k]}
        if diff:
            raise ResumeMismatch('%s: the saved config differs from this run: %s' % (state_path, diff))
        p = jax.device_put(S['params'], dev)
        s = jax.device_put(S['opt_state'], dev)
        best, best_ep, bad, hist, t = float(S['best']), int(S['best_epoch']), int(S['bad']), [tuple(h) for h in S['history']], int(S['t'])
        best_p = None if S['best_params'] is None else jax.device_put(S['best_params'], dev)
        rng.bit_generator.state = S['rng_state']
        ep0, finished, segments = int(S['next_epoch']), bool(S['finished']), list(S['segments'])
        if log is not None:
            print('  resumed from %s: next epoch %d, best epoch %d, patience counter %d' % (state_path, ep0, best_ep, bad),
                  file=log, flush=True)
    if state_path is not None:
        segments.append(dict(start_epoch=ep0, job=os.environ.get('SLURM_JOB_ID'), started=time.strftime('%Y-%m-%d %H:%M')))

    def tonp(tree):
        return jax.tree_util.tree_map(lambda a: np.asarray(a), tree)

    def checkpoint(next_ep, fin):
        if state_path is None:
            return
        _save_state(state_path, dict(config=cfg, params=tonp(p), opt_state=tonp(s), t=int(t), next_epoch=int(next_ep),
                                     best=float(best), best_params=None if best_p is None else tonp(best_p),
                                     best_epoch=int(best_ep), bad=int(bad), history=[list(h) for h in hist],
                                     rng_state=rng.bit_generator.state, finished=bool(fin), segments=segments))

    for ep in range(ep0, epochs):
        if finished:
            break
        lr_ = lr_at(schedule, lr, ep, epochs)
        L, sizes = [], []
        for g in groups:
            n = _glen(g)
            perm = rng.permutation(n)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                t += 1
                X, C, Y, W = _gbatch(g, idx)
                p, s, l_ = step(p, s, put(X), put(C), put(Y), put(W), jnp.float32(lr_))
                L.append(l_)
                sizes.append(len(idx))
        La = np.array([float(x) for x in L])
        if not np.all(np.isfinite(La)):
            k = int(np.argmax(~np.isfinite(La)))
            raise NonFiniteLoss('non-finite training loss at epoch %d, batch %d of %d (%r)' % (ep, k, len(La), La[k]))
        tl = float(np.sum(La * np.array(sizes)) / max(np.sum(sizes), 1))
        vl, vg = vloss(p)
        if not np.isfinite(vl):
            raise NonFiniteLoss('non-finite validation loss at epoch %d (per group %s)' % (ep, vg))
        hist.append((ep, tl, vl, lr_))
        if vl < best - 1e-12:
            best, best_p, best_ep, bad = vl, jax.tree_util.tree_map(lambda a: a, p), ep, 0
        else:
            bad += 1
            if patience is not None and bad >= patience:
                checkpoint(ep + 1, True)
                break
        if log is not None and (ep % 10 == 0 or ep == epochs - 1):
            print('  epoch %4d  train %.3e  val %.3e  lr %.2e' % (ep, tl, vl, lr_), file=log, flush=True)
        checkpoint(ep + 1, ep + 1 >= epochs)
        if stop_after is not None and ep >= stop_after:
            break
    if best_p is None:
        raise RuntimeError('fit: no finite validation loss / no epoch run; nothing to save')
    net.params = jax.device_put(best_p, jax.devices('cpu')[0])
    return dict(best_val=float(best), best_epoch=int(best_ep), epochs_run=len(hist), history=[list(h) for h in hist],
                steps=int(t), resumed_from=ep0 if ep0 else None, segments=segments, device=str(dev),
                xla_flags=os.environ.get('XLA_FLAGS', ''))


STATE = os.path.join('state', 'train_state.pkl')        # <model dir>/state/ (removed by models3d.save_net when final)


def resume_setup(d, resume=False, fresh=False):
    """-> (state path, manifest if the run is already complete else None).  Policy of HOI train_estimator_jax.resume_setup:
    a state exists and neither flag -> refused (a resubmission never silently restarts a net); --fresh moves it aside;
    --resume continues it (nothing to do when the state is finished and the manifest complete)."""
    import json
    if resume and fresh:
        raise SystemExit('--resume and --fresh are exclusive')
    st = os.path.join(d, STATE)
    os.makedirs(os.path.dirname(st), exist_ok=True)
    mp = os.path.join(d, 'manifest.json')
    if not os.path.exists(st) and os.path.exists(mp) and not fresh:
        try:
            with open(mp) as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            m = {}
        if m.get('complete') is True:                    # final: the state was removed when the manifest was completed
            if not resume:
                raise SystemExit('REFUSED: %s is a finished model. Pass --resume to skip it, --fresh to retrain.' % d)
            print('resume: %s is already complete; nothing to do' % d, flush=True)
            return st, m
    if os.path.exists(st):
        if fresh:
            aside = st + '.replaced-' + time.strftime('%Y%m%d-%H%M%S')
            os.replace(st, aside)
            print('fresh start: old state moved to', aside, flush=True)
        elif not resume:
            raise SystemExit('REFUSED: %s exists (a run in progress or finished). Pass --resume to continue it, --fresh to '
                             'start over.' % st)
        else:
            try:
                with open(os.path.join(d, 'manifest.json')) as fh:
                    m = json.load(fh)
            except (OSError, ValueError):
                m = {}
            if m.get('complete') is True and load_state(st).get('finished') is True:
                print('resume: %s is already complete; nothing to do' % d, flush=True)
                return st, m
    elif resume:
        print('resume: no state at %s; starting from scratch' % st, flush=True)
    return st, None
