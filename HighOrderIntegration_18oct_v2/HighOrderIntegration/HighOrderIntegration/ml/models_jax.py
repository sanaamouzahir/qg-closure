"""ml/models_jax.py — the JAX twin of ml/models.py (spec D.1): the same nets as pure functions of a parameter LIST.

Contract with the numpy scheme (models.Net.load must read our files with no change):
  * params is the flat list [W1, b1, W2, b2, ...] in layer order (never a dict: tree_flatten would sort the keys);
  * Dense W is (in, out) and z = x @ W + b;  Conv1dP W is (cout, cin, k), periodic, cross-correlation (no kernel flip):
    out[b, j, p] = sum_{i, o} W[j, i, o] x[b, i, (p + (o - r) dil) mod n] + b[j],  r = (k - 1) // 2   (models.py:6-20);
  * hidden layers tanh, last layer identity;
  * the file is pickle({'params': [float64 numpy arrays], 'meta': {...}}) — no jax arrays, so loading needs no jax.
float64 everywhere: x64 is switched on at import (numpy trains in float64)."""
import pickle
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax import lax

# ---- architectures: (kind, cin/nin, cout/nout, k, dil, act). Same layer lists as train_*.py, rhem2.py:59-73, rhem3.py:23-32.
def _conv(cin, cout, k=3, dil=1, act='tanh'): return ('conv', cin, cout, k, dil, act)
def _dense(nin, nout, act='tanh'): return ('dense', nin, nout, 1, 1, act)

def arch(name, cin=10):
    """layer spec of a named net. 'estimator' = MLP 9-16-16-1; the rest are the periodic CNNs by their `arch` meta string."""
    A = {'estimator': [_dense(9, 16), _dense(16, 16), _dense(16, 1, 'none')],
         'tiny2': [_conv(cin, 2), _conv(2, 1, act='none')],
         'tiny': [_conv(cin, 3), _conv(3, 1, act='none')],
         'small': [_conv(cin, 4), _conv(4, 4), _conv(4, 1, act='none')],
         'small3': [_conv(cin, 3), _conv(3, 3), _conv(3, 1, act='none')],
         'mid': [_conv(cin, 4), _conv(4, 1, act='none')],
         'medium': [_conv(cin, 8, 5), _conv(8, 8, 5), _conv(8, 1, 3, act='none')],
         'dilated': [_conv(cin, 4), _conv(4, 4, dil=2), _conv(4, 4, dil=4), _conv(4, 4, dil=8), _conv(4, 1, act='none')],
         'tiny5': [_conv(cin, 2, 5), _conv(2, 1, act='none')],
         'linear': [_conv(cin, 1, 5, act='none')]}
    if name not in A: raise KeyError(f'unknown architecture {name!r}; known: {sorted(A)}')
    return A[name]

def shapes(spec):
    """expected parameter shapes, in file order"""
    out = []
    for kind, a, b, k, dil, act in spec:
        out += [(a, b), (b,)] if kind == 'dense' else [(b, a, k), (b,)]
    return out

def init(spec, rng):
    """numpy-identical init: one numpy Generator, W ~ N(0,1) sqrt(1/fan_in) drawn layer by layer, b = 0 (models.py:14, 32).
    Returns float64 numpy arrays (convert with to_device for jax)."""
    ps = []
    for kind, a, b, k, dil, act in spec:
        if kind == 'dense': ps += [rng.standard_normal((a, b)) * np.sqrt(1.0 / a), np.zeros(b)]
        else: ps += [rng.standard_normal((b, a, k)) * np.sqrt(1.0 / (a * k)), np.zeros(b)]
    return ps

def to_device(params): return [jnp.asarray(p, dtype=jnp.float64) for p in params]
def to_numpy(params): return [np.array(p, dtype=np.float64) for p in params]     # np.array copies off the device

def _conv1dp(x, W, b, k, dil):
    r = (k - 1) // 2
    xp = jnp.pad(x, ((0, 0), (0, 0), (r * dil, r * dil)), mode='wrap')          # periodic, as np.roll in _roll_stack
    z = lax.conv_general_dilated(xp, W, window_strides=(1,), padding='VALID', rhs_dilation=(dil,), dimension_numbers=('NCH', 'OIH', 'NCH'))
    return z + b[None, :, None]

def forward(params, x, spec):
    """x: (B, 9) for the MLP, (B, cin, n) for the CNN (any n >= 2r dil + 1, not only powers of two)."""
    for li, (kind, a, b, k, dil, act) in enumerate(spec):
        W, bb = params[2 * li], params[2 * li + 1]
        x = x @ W + bb if kind == 'dense' else _conv1dp(x, W, bb, k, dil)
        if act == 'tanh': x = jnp.tanh(x)
    return x

def macs(spec):
    """estimator: MACs per inference (models.Net.macs); CNN: MACs per point (macs_per_point)"""
    return int(sum(a * b * (k if kind == 'conv' else 1) for kind, a, b, k, dil, act in spec))

def check_params(params, spec):
    """strict: same count, exact shapes, finite float64 — models.Net.load would broadcast or truncate silently"""
    exp = shapes(spec)
    if len(params) != len(exp): raise ValueError(f'{len(params)} parameter arrays, expected {len(exp)}')
    for i, (p, s) in enumerate(zip(params, exp)):
        p = np.asarray(p)
        if p.shape != s: raise ValueError(f'param {i}: shape {p.shape}, expected {s}')
        if not np.all(np.isfinite(p)): raise ValueError(f'param {i}: non-finite values')

def save(path, params, meta, spec):
    """write the numpy format exactly: pickle of {'params': [np.float64 arrays], 'meta': meta}. meta values that are arrays
    (mu, sd) are stored as float64 numpy arrays too."""
    ps = to_numpy(params); check_params(ps, spec)
    m = {k: (np.array(v, dtype=np.float64) if isinstance(v, (np.ndarray, jax.Array)) else v) for k, v in (meta or {}).items()}
    with open(path, 'wb') as fh: pickle.dump(dict(params=ps, meta=m), fh)

def load(path, spec):
    """read a numpy-format weights file -> (params as numpy float64 list, meta); strict shape check"""
    with open(path, 'rb') as fh: d = pickle.load(fh)
    ps = [np.asarray(q, dtype=np.float64) for q in d['params']]; check_params(ps, spec)
    return ps, d['meta']

def numpy_net(spec, seed=0):
    """the models.Net with the same layer list (used by the round-trip test)"""
    from .models import Net, Dense, Conv1dP
    rng = np.random.default_rng(seed); L = []
    for kind, a, b, k, dil, act in spec:
        L.append(Dense(a, b, rng, act=act) if kind == 'dense' else Conv1dP(a, b, k, rng, act=act, dil=dil))
    return Net(L)

# ---- Adam with COUPLED L2 (models.py:60-70): g <- g + wd p on every array incl. biases; eps outside the sqrt ----
def adam_init(params): return dict(m=[jnp.zeros_like(p) for p in params], v=[jnp.zeros_like(p) for p in params], t=0)

def make_step(spec, b1=0.9, b2=0.999, eps=1e-8, wd=1e-6):
    """jitted (params, m, v, t, lr, xb, yb) -> (params, m, v, loss). loss = mean over ALL elements of the batch output,
    so its gradient is the numpy seed 2 diff / diff.size. t is the step count AFTER increment (numpy: t += 1 first)."""
    def loss_fn(params, xb, yb):
        d = forward(params, xb, spec) - yb
        return jnp.mean(d * d)
    @jax.jit
    def step(params, m, v, t, lr, xb, yb):
        loss, g = jax.value_and_grad(loss_fn)(params, xb, yb)
        new_p, new_m, new_v = [], [], []
        for p, gi, mi, vi in zip(params, g, m, v):
            gi = gi + wd * p
            mi = b1 * mi + (1 - b1) * gi; vi = b2 * vi + (1 - b2) * gi * gi
            mh = mi / (1 - b1 ** t); vh = vi / (1 - b2 ** t)
            new_p.append(p - lr * mh / (jnp.sqrt(vh) + eps)); new_m.append(mi); new_v.append(vi)
        return new_p, new_m, new_v, loss
    return step

def make_sse(spec):
    """jitted sum of squared errors (for exact chunked validation MSE)"""
    @jax.jit
    def sse(params, x, y):
        d = forward(params, x, spec) - y
        return jnp.sum(d * d)
    return sse

def group_mse(params, groups, sse, chunk=512):
    """per-group MSE over all elements, computed in chunks (exact: sum / count)"""
    out = []
    for X, Y in groups:
        s = 0.0
        for i in range(0, len(X), chunk): s += float(sse(params, jnp.asarray(X[i:i + chunk]), jnp.asarray(Y[i:i + chunk])))
        out.append(s / Y.size)
    return out

class NonFiniteLoss(RuntimeError): pass

def fit(params, spec, groups, val_groups, rng, batch, epochs=400, lr=2e-3, wd=1e-6, patience=40, lr_drop_epoch=80, lr_drop=0.3,
        on_improve=None, log=None):
    """the numpy training loop (models.train / train_predictor.main) on jax:
      * every epoch, groups in the given order; inside a group rng.permutation(len) and consecutive batches (the short
        last batch is its own Adam step with its own mean); one Adam state across groups;
      * val = unweighted mean over val groups of each group's MSE (one group = pooled MSE, the estimator case);
      * improvement iff val < best - 1e-12, else bad += 1 and stop at bad >= patience (checked before the lr update);
      * after epoch index lr_drop_epoch, lr *= lr_drop (counted in epochs; Adam's t is not reset); best params restored.
    rng is a numpy Generator (host side, so a same-seed run draws the numpy permutations). Aborts with NonFiniteLoss
    on the first non-finite batch or val loss. Returns (params, info)."""
    step = make_step(spec, wd=wd); sse = make_sse(spec)
    p = to_device(params); st = adam_init(p); m, v, t = st['m'], st['v'], 0
    best, best_p, best_ep, bad, hist = np.inf, None, -1, 0, []
    for ep in range(epochs):
        losses = []; sizes = []
        for gi, (A, B) in enumerate(groups):
            perm = rng.permutation(len(A))
            for i in range(0, len(A), batch):
                idx = perm[i:i + batch]; t += 1
                p, m, v, loss = step(p, m, v, jnp.float64(t), jnp.float64(lr), jnp.asarray(A[idx]), jnp.asarray(B[idx]))
                losses.append(loss); sizes.append(len(idx))
        L = np.array([float(x) for x in losses])
        if not np.all(np.isfinite(L)):
            k = int(np.argmax(~np.isfinite(L)))
            raise NonFiniteLoss(f'non-finite training loss at epoch {ep}, batch {k} of {len(L)} (loss {L[k]}); aborting — check the targets/features of that batch')
        tl = float(np.sum(L * np.array(sizes)) / max(np.sum(sizes), 1))
        vg = group_mse(p, val_groups, sse); vl = float(np.mean(vg))
        if not np.isfinite(vl): raise NonFiniteLoss(f'non-finite validation loss at epoch {ep} (per group {vg}); aborting')
        hist.append((tl, vl))
        if vl < best - 1e-12:
            best, best_p, best_ep, bad = vl, [jnp.array(q) for q in p], ep, 0
            if on_improve: on_improve(to_numpy(best_p), dict(epoch=ep, val=vl, val_groups=vg))
        else:
            bad += 1
            if patience is not None and bad >= patience: break      # patience=None: fixed epoch budget (D.5 curve check)
        if log is not None and (ep % 10 == 0 or ep == epochs - 1): print(f'  epoch {ep:4d}  train {tl:.3e}  val {vl:.3e}', file=log, flush=True)
        if ep == lr_drop_epoch: lr *= lr_drop
    return to_numpy(best_p), dict(best_val=best, best_epoch=best_ep, epochs_run=len(hist), history=hist, steps=t)
