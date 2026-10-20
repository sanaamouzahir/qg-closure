"""ml/models_jax.py — the JAX twin of ml/models.py (spec D.1): the same nets as pure functions of a parameter LIST.

Contract with the numpy scheme (models.Net.load must read our files with no change):
  * params is the flat list [W1, b1, W2, b2, ...] in layer order (never a dict: tree_flatten would sort the keys);
  * Dense W is (in, out) and z = x @ W + b;  Conv1dP W is (cout, cin, k), periodic, cross-correlation (no kernel flip):
    out[b, j, p] = sum_{i, o} W[j, i, o] x[b, i, (p + (o - r) dil) mod n] + b[j],  r = (k - 1) // 2   (models.py:6-20);
  * hidden layers tanh, last layer identity;
  * the file is pickle({'params': [float64 numpy arrays], 'meta': {...}}) — no jax arrays, so loading needs no jax.
float64 everywhere: x64 is switched on at import (numpy trains in float64)."""
import os, time, pickle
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
         'linear': [_conv(cin, 1, 5, act='none')],
         # ML round 2, lane ML-1d (predictor size sweep; used only when --size names them). MACs per point at cin = 10
         # (the ~60 point is the existing 'tiny2', 10->2->1 kernel 3: 60 + 6 = 66):
         's24': [_conv(cin, 2, 1), _conv(2, 1, 3, act='none')],         # 10->2 (k1) ->1 (k3): 20 + 6 = 26
         's8': [_conv(cin, 1, 1, act='none')]}                          # 10->1 (k1), linear pointwise: 10
    if name not in A: raise KeyError(f'unknown architecture {name!r}; known: {sorted(A)}')
    return A[name]

# ---- ML-3 (round 2): the bilinear periodic CNN of the remainder tangent (models.NdotNet). Its spec is a DICT
#      (kind 'bil'); every function below dispatches on it, the tuple-list specs above are untouched. ----
def bil(cin, C=3, ka=1, kb=7, kd=3, a_ch=None, b_ch=None):
    """spec of models.NdotNet: a_ch / b_ch = the input channels of the two factors (default every channel)"""
    A = tuple(range(int(cin))) if a_ch is None else tuple(int(i) for i in a_ch); B = tuple(range(int(cin))) if b_ch is None else tuple(int(i) for i in b_ch)
    return dict(kind='bil', cin=int(cin), C=int(C), ka=int(ka), kb=int(kb), kd=int(kd), a_ch=A, b_ch=B)
def _is_bil(spec): return isinstance(spec, dict) and spec.get('kind') == 'bil'

def shapes(spec):
    """expected parameter shapes, in file order"""
    if _is_bil(spec):
        C = spec['C']; return [(C, len(spec['a_ch']), spec['ka']), (C,), (C, len(spec['b_ch']), spec['kb']), (C,), (1, C, spec['kd'])]
    out = []
    for kind, a, b, k, dil, act in spec:
        out += [(a, b), (b,)] if kind == 'dense' else [(b, a, k), (b,)]
    return out

def init(spec, rng):
    """numpy-identical init: one numpy Generator, W ~ N(0,1) sqrt(1/fan_in) drawn layer by layer, b = 0 (models.py:14, 32).
    Returns float64 numpy arrays (convert with to_device for jax). 'bil': models.NdotNet's init (same draw order)."""
    if _is_bil(spec):
        C, ka, kb, kd = (spec[k] for k in ('C', 'ka', 'kb', 'kd')); na, nb = len(spec['a_ch']), len(spec['b_ch'])
        Wa = rng.standard_normal((C, na, ka)) * np.sqrt(1.0 / (na * ka)); Wb = rng.standard_normal((C, nb, kb)) * np.sqrt(1.0 / (nb * kb))
        return [Wa, np.zeros(C), Wb, np.zeros(C), rng.standard_normal((1, C, kd)) * np.sqrt(1.0 / (C * kd))]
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
    if _is_bil(spec):
        Wa, ba, Wb, bb, Wd = params; z0 = jnp.zeros(Wd.shape[0], dtype=x.dtype)
        A = _conv1dp(x[:, list(spec['a_ch'])], Wa, ba, spec['ka'], 1); B = _conv1dp(x[:, list(spec['b_ch'])], Wb, bb, spec['kb'], 1)
        return _conv1dp(A * B, Wd, z0, spec['kd'], 1)
    for li, (kind, a, b, k, dil, act) in enumerate(spec):
        W, bb = params[2 * li], params[2 * li + 1]
        x = x @ W + bb if kind == 'dense' else _conv1dp(x, W, bb, k, dil)
        if act == 'tanh': x = jnp.tanh(x)
    return x

def macs(spec):
    """estimator: MACs per inference (models.Net.macs); CNN: MACs per point (macs_per_point); 'bil': NdotNet.macs_per_point
    (the convolutions and the C products; the input channels are counted by the scheme, features.ndot_inputs)"""
    if _is_bil(spec): return int(spec['C'] * (len(spec['a_ch']) * spec['ka'] + len(spec['b_ch']) * spec['kb']) + spec['C'] + spec['C'] * spec['kd'])
    return int(sum(a * b * (k if kind == 'conv' else 1) for kind, a, b, k, dil, act in spec))

# Size-sweep arms (ML-1d): arm suffix -> arch, by nominal MACs/pt (measured: 180 / 66 / 26 / 10). s180 is the v2 net
# itself ('small', 10->4->4->1, kernel 3); s60 is the existing 'tiny2'. Only s24 and s8 are new layer stacks.
SIZE_SWEEP = {'s180': 'small', 's60': 'tiny2', 's24': 's24', 's8': 's8'}
# the arch names the scheme's loader (integrators/sanaa/rhem3.py) knows by name; any other arch is built there from
# meta['layers'], which the trainer writes ONLY for these other archs (so a legacy-name weights file is unchanged)
NAMED_IN_SCHEME = ('tiny2', 'tiny', 'small', 'small3', 'mid')

def params_macs(params):
    """MACs per point (CNN) / per inference (MLP) counted from the ACTUAL parameter arrays: one multiply-accumulate per
    weight entry per output point (conv W (cout, cin, k), dense W (in, out)); biases are adds, not MACs."""
    return int(sum(np.asarray(params[i]).size for i in range(0, len(params), 2)))

def measured_macs(params, spec, n=64):
    """MACs per point (CNN) / per inference (MLP) MEASURED on the computation actually executed (R13: n_MAC exact): trace
    forward() on one input of n points and count, in the jaxpr, the multiply-accumulates of every conv_general_dilated
    (prod(out shape) * cin/groups * prod(kernel spatial)) and dot_general (prod(out shape) * contracted size). Divided by
    the n points for a CNN. Any other multiply in the graph is counted too (elementwise mul: prod(out shape)); tanh, add,
    pad are not MACs."""
    from jax import make_jaxpr
    p = to_device(params)
    x = jnp.zeros((1, spec[0][1], n), jnp.float64) if spec[0][0] == 'conv' else jnp.zeros((1, spec[0][1]), jnp.float64)
    jp = make_jaxpr(lambda q, z: forward(q, z, spec))(p, x)
    def count(jaxpr):
        tot = 0
        for e in jaxpr.eqns:
            nm = e.primitive.name; out = int(np.prod(e.outvars[0].aval.shape))
            if nm == 'conv_general_dilated':
                rhs = e.invars[1].aval.shape; dn = e.params['dimension_numbers']
                cin = rhs[dn.rhs_spec[1]]; ks = int(np.prod([rhs[d] for d in dn.rhs_spec[2:]]))
                tot += out * cin * ks                                         # rhs in-feature dim is already cin / groups
            elif nm == 'dot_general':
                (lc, _), _ = e.params['dimension_numbers']; lhs = e.invars[0].aval.shape
                tot += out * int(np.prod([lhs[d] for d in lc]))
            elif nm == 'mul': tot += out
            for v in e.params.values():                                      # nested jaxprs (pjit / custom_jvp)
                if hasattr(v, 'jaxpr') and hasattr(v.jaxpr, 'eqns'): tot += count(v.jaxpr)
                elif hasattr(v, 'eqns'): tot += count(v)
        return tot
    tot = count(jp.jaxpr)
    return int(tot // n) if spec[0][0] == 'conv' else int(tot)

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

def _asym_sq(d, under_weight):
    """ML-2b (19 Oct): weight under_weight on d < 0, 1 elsewhere, times d^2. For the estimator d = net - log10(e_sharp/e_bound)
    = log10(e_hat/e), so d < 0 is an underestimate (e_hat < e)."""
    return jnp.where(d < 0, under_weight, 1.0) * d * d

def _hinge_per_record(out, yb, lam):
    """F3 variant 'hinge' (ML-1b, Sanaa 20 Oct): per record (axis 0) of a predictor batch, yb = (B, 2, n) with yb[:, 0] =
    the v2 target y = (u1 - u_Q)/s_Q and yb[:, 1] = c = s_Q / (0.1 e_prev) (constant along the grid). Since u_ML - u1 =
    s_Q (net - y) exactly, r = ||u_ML - u1||_2 / (0.1 e_prev) = c ||net - y||_2 (plain Euclidean over the grid). Returns
    max(0, r - 1)^2 + lam * mean over the cells of (net - y)^2 (the v2 per-cell MSE term), one value per record. The
    square root is guarded at ||net - y|| = 0 (value 0, gradient 0)."""
    d = out - yb[:, :1]; c = yb[:, 1, 0]
    s = jnp.sum(d * d, axis=(1, 2)); nrm = jnp.where(s > 0, jnp.sqrt(jnp.where(s > 0, s, 1.0)), 0.0)
    return jnp.maximum(0.0, c * nrm - 1.0) ** 2 + lam * jnp.mean(d * d, axis=(1, 2))

def make_step(spec, b1=0.9, b2=0.999, eps=1e-8, wd=1e-6, under_weight=None, hinge_lambda=None):
    """jitted (params, m, v, t, lr, xb, yb) -> (params, m, v, loss). loss = mean over ALL elements of the batch output,
    so its gradient is the numpy seed 2 diff / diff.size. t is the step count AFTER increment (numpy: t += 1 first).
    under_weight None (default): plain MSE, the v2 code path unchanged. A number: the asymmetric squared error _asym_sq.
    hinge_lambda None (default): unchanged. A number (F3 'hinge'): loss = mean over the batch's records of _hinge_per_record."""
    def loss_fn(params, xb, yb):
        d = forward(params, xb, spec) - yb
        return jnp.mean(d * d)
    if under_weight is not None:
        w = float(under_weight)
        def loss_fn(params, xb, yb):          # noqa: F811 (ML-2b option)
            return jnp.mean(_asym_sq(forward(params, xb, spec) - yb, w))
    if hinge_lambda is not None:
        if under_weight is not None: raise ValueError('make_step: under_weight and hinge_lambda are exclusive')
        lam = float(hinge_lambda)
        def loss_fn(params, xb, yb):          # noqa: F811 (F3 'hinge' option)
            return jnp.mean(_hinge_per_record(forward(params, xb, spec), yb, lam))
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

def make_sse(spec, under_weight=None, hinge_lambda=None):
    """jitted sum of squared errors (for exact chunked validation MSE); under_weight as in make_step (the val metric
    then uses the same asymmetric weight as the training loss). hinge_lambda (F3 'hinge'): the SUM over records of
    _hinge_per_record (divide by the record count: group_mse(per_record=True))"""
    @jax.jit
    def sse(params, x, y):
        d = forward(params, x, spec) - y
        return jnp.sum(d * d)
    if under_weight is not None:
        w = float(under_weight)
        @jax.jit
        def sse(params, x, y):                # noqa: F811 (ML-2b option)
            return jnp.sum(_asym_sq(forward(params, x, spec) - y, w))
    if hinge_lambda is not None:
        if under_weight is not None: raise ValueError('make_sse: under_weight and hinge_lambda are exclusive')
        lam = float(hinge_lambda)
        @jax.jit
        def sse(params, x, y):                # noqa: F811 (F3 'hinge' option)
            return jnp.sum(_hinge_per_record(forward(params, x, spec), y, lam))
    return sse

def group_mse(params, groups, sse, chunk=512, per_record=False):
    """per-group MSE over all elements, computed in chunks (exact: sum / count). per_record (F3 'hinge'): sum / number of
    records (the sse is then a sum of per-record losses)"""
    out = []
    for X, Y in groups:
        s = 0.0
        for i in range(0, len(X), chunk): s += float(sse(params, jnp.asarray(X[i:i + chunk]), jnp.asarray(Y[i:i + chunk])))
        out.append(s / (len(Y) if per_record else Y.size))
    return out

class NonFiniteLoss(RuntimeError): pass
class ResumeMismatch(RuntimeError): pass

STATE_VERSION = 1

def data_digest(groups):
    """sha256 over the shapes and float64 bytes of a list of (X, Y) groups, in order: a resumed run must see the same data"""
    import hashlib
    h = hashlib.sha256()
    for X, Y in groups:
        for A in (X, Y):
            a = np.ascontiguousarray(np.asarray(A, dtype=np.float64)); h.update(repr(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def _save_state(path, st):
    """atomic: write <path>.tmp, then os.replace (a kill mid-write leaves the previous epoch's state intact)"""
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh: pickle.dump(st, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)

def load_state(path):
    with open(path, 'rb') as fh: return pickle.load(fh)

def fit(params, spec, groups, val_groups, rng, batch, epochs=400, lr=2e-3, wd=1e-6, patience=40, lr_drop_epoch=80, lr_drop=0.3,
        on_improve=None, log=None, under_weight=None, state_path=None, resume=False, on_epoch=None, data_sha=None, config_extra=None,
        hinge_lambda=None):
    """the numpy training loop (models.train / train_predictor.main) on jax:
      * every epoch, groups in the given order; inside a group rng.permutation(len) and consecutive batches (the short
        last batch is its own Adam step with its own mean); one Adam state across groups;
      * val = unweighted mean over val groups of each group's MSE (one group = pooled MSE, the estimator case);
      * improvement iff val < best - 1e-12, else bad += 1 and stop at bad >= patience (checked before the lr update);
      * after epoch index lr_drop_epoch, lr *= lr_drop (counted in epochs; Adam's t is not reset); best params restored.
    rng is a numpy Generator (host side, so a same-seed run draws the numpy permutations). Aborts with NonFiniteLoss
    on the first non-finite batch or val loss. Returns (params, info).
    TRUE RESUME (state_path given): at the end of EVERY epoch (after the lr update; at an early stop, before it) the whole
    loop state is written atomically to state_path: current params, Adam m, v and t, the current lr, the next epoch
    index, best val / best params / best epoch, the patience counter, the per-epoch history, the numpy Generator state
    (bit_generator.state = the permutation stream) and `finished` (early stop or epoch budget reached).
    resume=True with an existing state restores all of it (the passed params are ignored; the passed Generator is SET to
    the saved state) and continues; the result is bit-identical to an uninterrupted run (tests/test_resume.py). The state
    holds a config (parameter shapes, batch, epochs, lr0, wd, patience, lr-drop rule, sha256 of the train + val data);
    a resume with any other config raises ResumeMismatch. on_epoch(info) is called after each epoch's state is written.
    The config also holds under_weight, the layer spec, and config_extra (a dict of trainer-level options that change
    training: loss name, features, e_prev_est, target, sizes; R20a). Without state_path no state is written and, with
    under_weight None, the loop is that of commit 673d8444 (same arithmetic, same order).
    under_weight (ML-2b; default None = MSE, bit-identical to the v2 path): asymmetric loss for training AND val selection.
    hinge_lambda (F3 'hinge', ML-1b; default None = unchanged): the per-record hinge + lam MSE loss (_hinge_per_record) for
    training AND val selection (val = unweighted mean over val groups of the per-group mean over records); the targets are
    then (N, 2, n) groups (y and c, train_predictor.build variant 'hinge')."""
    hk = {} if hinge_lambda is None else dict(hinge_lambda=hinge_lambda)          # default: exactly the earlier calls
    step = make_step(spec, wd=wd, under_weight=under_weight, **hk); sse = make_sse(spec, under_weight=under_weight, **hk)
    cfg = None
    if state_path is not None:
        cfg = dict(version=STATE_VERSION, shapes=[list(s) for s in shapes(spec)], batch=int(batch), epochs=int(epochs), lr0=float(lr), wd=float(wd),
                   patience=None if patience is None else int(patience), lr_drop_epoch=int(lr_drop_epoch), lr_drop=float(lr_drop),
                   data_sha256=data_sha or data_digest(list(groups) + list(val_groups)),
                   under_weight=None if under_weight is None else float(under_weight), spec=repr(spec),
                   extra=None if config_extra is None else {str(k): (v if isinstance(v, (str, int, float, bool, type(None))) else repr(v))
                                                            for k, v in sorted(config_extra.items())})
        if hinge_lambda is not None: cfg['hinge_lambda'] = float(hinge_lambda)        # only when set: a default state's config is unchanged
    p = to_device(params); st = adam_init(p); m, v, t = st['m'], st['v'], 0
    best, best_p, best_ep, bad, hist = np.inf, None, -1, 0, []
    ep0, finished, segments = 0, False, []
    if resume and state_path is not None and os.path.exists(state_path):
        S = load_state(state_path)
        diff = {k: (S['config'].get(k), cfg[k]) for k in cfg if S['config'].get(k) != cfg[k]}
        if diff: raise ResumeMismatch(f'{state_path}: the saved config differs from this run: {diff}')
        p, m, v, t, lr = to_device(S['params']), to_device(S['m']), to_device(S['v']), int(S['t']), float(S['lr'])
        best, best_ep, bad, hist = float(S['best']), int(S['best_epoch']), int(S['bad']), [tuple(h) for h in S['history']]
        best_p = None if S['best_params'] is None else to_device(S['best_params'])
        rng.bit_generator.state = S['rng_state']; ep0, finished, segments = int(S['next_epoch']), bool(S['finished']), list(S['segments'])
        if log is not None: print(f'  resumed from {state_path}: next epoch {ep0}, best epoch {best_ep}, patience counter {bad}, lr {lr:.3e}, '
                                  f'adam steps {t}, finished {finished}', file=log, flush=True)
    if state_path is not None: segments.append(dict(start_epoch=ep0, job=os.environ.get('SLURM_JOB_ID'), started=time.strftime('%Y-%m-%d %H:%M')))
    def checkpoint(next_ep, fin):
        if state_path is None: return
        _save_state(state_path, dict(config=cfg, params=to_numpy(p), m=to_numpy(m), v=to_numpy(v), t=int(t), lr=float(lr), next_epoch=int(next_ep),
                                     best=float(best), best_params=None if best_p is None else to_numpy(best_p), best_epoch=int(best_ep), bad=int(bad),
                                     history=[list(h) for h in hist], rng_state=rng.bit_generator.state, finished=bool(fin), segments=segments))
    for ep in range(ep0, epochs):
        if finished: break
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
        vg = group_mse(p, val_groups, sse, **({} if hinge_lambda is None else dict(per_record=True))); vl = float(np.mean(vg))
        if not np.isfinite(vl): raise NonFiniteLoss(f'non-finite validation loss at epoch {ep} (per group {vg}); aborting')
        hist.append((tl, vl))
        if vl < best - 1e-12:
            best, best_p, best_ep, bad = vl, [jnp.array(q) for q in p], ep, 0
            if on_improve: on_improve(to_numpy(best_p), dict(epoch=ep, val=vl, val_groups=vg))
        else:
            bad += 1
            if patience is not None and bad >= patience:                 # patience=None: fixed epoch budget (D.5 curve check)
                checkpoint(ep + 1, True)
                if on_epoch: on_epoch(dict(epoch=ep, history=hist, finished=True))
                break
        if log is not None and (ep % 10 == 0 or ep == epochs - 1): print(f'  epoch {ep:4d}  train {tl:.3e}  val {vl:.3e}', file=log, flush=True)
        if ep == lr_drop_epoch: lr *= lr_drop
        checkpoint(ep + 1, ep + 1 >= epochs)
        if on_epoch: on_epoch(dict(epoch=ep, history=hist, finished=ep + 1 >= epochs))
    if best_p is None: raise RuntimeError('fit: no epoch was run and no best params exist (epochs = 0?)')
    return to_numpy(best_p), dict(best_val=best, best_epoch=best_ep, epochs_run=len(hist), history=hist, steps=t, resumed_from=ep0 if ep0 else None,
                                  segments=segments)
