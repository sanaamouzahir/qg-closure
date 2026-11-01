"""ml3d/g7/models.py -- the 3-D N_2 net, port of the 1-D v3 ConvNet (HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/
models.py at the training commit a6643741, lines 18-36; models.py is byte-identical at dae72da6 / e26e4d3e) in JAX.

1-D ConvNet(arch, cin, cout): for (co, dil) in ARCHS[arch]: nn.Conv1d(c, co, 3, padding=dil, dilation=dil,
  padding_mode='circular'); tanh after every layer but the last; PyTorch default init (kaiming_uniform a = sqrt 5 for the
  weight = U(-1/sqrt(fan_in), 1/sqrt(fan_in)); bias U(-1/sqrt(fan_in), 1/sqrt(fan_in)); fan_in = cin x kernel taps);
  float32 parameters and forward, infer(): float64 in -> float32 -> float64 out; macs_per_point = sum cin cout taps.
Kernel forms (`form`):
  'sep'  (RULED, Sanaa 27 Oct, ruling 2: THE production form) each layer = the SUM of three 1-D kernels of width 3, one
         along each axis (dilation dil and circular padding dil along its own axis), one bias: weight (cout, cin, 3 axes,
         3 taps); 9 cin cout MAC per cell (dil2t 23 -> 5: 540); per-axis reach = the 1-D reach (27 cells for dil2t).
         On a field constant in y and z it IS the 1-D dil2t net with kernel K_x + delta_centre (sum K_y + sum K_z), and a
         1-D net is the 'sep' net with K_y = K_z = 0 (test (a), both directions).
  'full' the literal Conv1d -> Conv3d swap (3x3x3 cube, 27 cin cout MAC); kept for reference, not used.
  d = 1  the 1-D net itself (the code path tests (a) and (c) compare with torch).
  Precision: lax.Precision.HIGHEST on every convolution (no TF32: the 1-D trainer switched TF32 off, train.py:50-51).
Init: the 1-D trainer draws torch's default init after torch.manual_seed(0) (train.py:153).  The production shape's
  weights were drawn BY TORCH into a file (TORCH_INIT; sha256 checked at load; equal to a fresh torch draw:
  test_a_torch_init_file): for 'sep' the layer weight (cout, cin, 3, 3) is drawn as torch draws an nn.Conv2d(cin, cout, 3)
  weight and bias (fan_in = 9 cin, the layer's taps), layer by layer after torch.manual_seed(0); for 'full', nn.Conv3d.
  Any other shape falls back to the same rule drawn by numpy default_rng(seed) (tests only).
Files: <dir>/weights.pkl (pickle of numpy float32 arrays, loads without jax) + manifest.json."""
import hashlib
import json
import math
import os
import pickle

import numpy as np

FRAMEWORK = 'jax-g7port'
ARCHS = {'dil2t': [(2, 1), (2, 4), (None, 8)], 'dil4': [(4, 1), (4, 2), (4, 4), (None, 8)], 'tiny': [(3, 1), (None, 1)],
         'small': [(4, 1), (4, 1), (None, 1)]}                     # 1-D models.py:18, verbatim
K = 3                                                               # 1-D kernel size (models.py:25)
FORMS = ('sep', 'full')
DEFAULT_FORM = 'sep'


def layer_spec(arch, cin, cout):
    """[(cin_l, cout_l, dil), ...] exactly as the 1-D constructor walks ARCHS (models.py:22-25)"""
    out, c = [], int(cin)
    for co, dil in ARCHS[arch]:
        co = int(cout) if co is None else int(co)
        out.append((c, co, int(dil)))
        c = co
    return out


def wshape(a, b, d, form):
    """the weight shape of one layer"""
    if d == 1:
        return (b, a, K)
    return (b, a, 3, K) if form == 'sep' else (b, a, K, K, K)


def taps(d, form):
    return K if d == 1 else (3 * K if form == 'sep' else K ** 3)


def init_params(spec, d, seed=0, form=DEFAULT_FORM):
    """PyTorch's default Conv init rule (weight and bias U(-b, b), b = 1/sqrt(cin x taps)), drawn by numpy default_rng"""
    rng = np.random.default_rng(seed)
    P = []
    for a, b_, _ in spec:
        bound = 1.0 / math.sqrt(a * taps(d, form))
        W = rng.uniform(-bound, bound, size=wshape(a, b_, d, form)).astype(np.float32)
        bb = rng.uniform(-bound, bound, size=(b_,)).astype(np.float32)
        P.append((W, bb))
    return P


def _conv(h, W, dil, d, form):
    """one layer's convolution WITHOUT its bias (the 1-D forward's conv, models.py:27-31, in d dimensions)"""
    import jax.numpy as jnp
    from jax import lax
    if d == 1 or form == 'full':
        dn = {1: ('NCH', 'OIH', 'NCH'), 3: ('NCDHW', 'OIDHW', 'NCDHW')}[d]
        hp = jnp.pad(h, [(0, 0), (0, 0)] + [(dil, dil)] * d, mode='wrap')      # padding_mode='circular', padding=dil
        return lax.conv_general_dilated(hp, W, window_strides=(1,) * d, padding='VALID', rhs_dilation=(dil,) * d,
                                        dimension_numbers=dn, precision=lax.Precision.HIGHEST)
    y = 0.0                                              # 'sep': one width-3 kernel per axis, along that axis only
    for ax in range(3):
        pad = [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
        pad[2 + ax] = (dil, dil)
        hp = jnp.pad(h, pad, mode='wrap')
        ks = [1, 1, 1]
        ks[ax] = K
        Wa = W[:, :, ax, :].reshape(W.shape[:2] + tuple(ks))
        rd = [1, 1, 1]
        rd[ax] = dil
        y = y + lax.conv_general_dilated(hp, Wa, window_strides=(1, 1, 1), padding='VALID', rhs_dilation=tuple(rd),
                                         dimension_numbers=('NCDHW', 'OIDHW', 'NCDHW'),
                                         precision=lax.Precision.HIGHEST)
    return y


def forward(P, x, spec, d, form=DEFAULT_FORM, x_extra=None, W_extra=None):
    """x (B, C, *spatial) float32 -> (B, cout, *spatial); the 1-D forward (models.py:27-31) in d dimensions.
    x_extra / W_extra (3-D NN2 retrain, arm B; None = the forward exactly as before): extra input channels and their
    first-layer weights, given APART from the base channels x and the base weights P[0]: layer 0 = conv(x, W0) +
    conv(x_extra, W_extra) + b0, so that with W_extra = 0 the output is bit for bit the base net's (the step-0 assert)"""
    import jax.numpy as jnp
    nl = len(spec)
    h = x
    for i, ((W, b), (_, _, dil)) in enumerate(zip(P, spec)):
        y = _conv(h, W, dil, d, form)
        if i == 0 and x_extra is not None:
            y = y + _conv(x_extra, W_extra, dil, d, form)
        y = y + b.reshape((1, -1) + (1,) * d)
        h = jnp.tanh(y) if i < nl - 1 else y
    return h


class Net:
    """a built / loaded N_2: spec, params (list of (W, b)), meta.  infer(x) is the run-time entry point (1-D models.infer).
    meta 'cin_base' < cin (3-D NN2 retrain, arm B): the first cin_base inputs are the base net's, the rest are extra
    inputs; infer then runs forward with the two groups apart (forward x_extra), so a zero extra block reproduces the
    base net exactly.  Training (train.fit) uses the plain forward over all cin channels (same function, float rounding
    aside)."""

    def __init__(self, spec, params, meta, d=3, form=DEFAULT_FORM):
        self.spec, self.params, self.meta, self.d = [tuple(s) for s in spec], params, meta, int(d)
        self.form = form if self.d == 3 else 'conv1d'
        self.name = meta.get('name', 'N2')
        cb = meta.get('cin_base')
        self.split0 = int(cb) if (cb is not None and int(cb) < int(self.spec[0][0])) else None
        self._jit = None

    def apply_batch(self, params, x):
        return forward(params, x, self.spec, self.d, self.form)

    def _fn(self):
        if self._jit is None:
            import jax
            if self.split0 is None:
                self._jit = jax.jit(lambda p, x: forward(p, x[None], self.spec, self.d, self.form)[0])
            else:
                c0 = self.split0
                sp0 = [(c0,) + tuple(self.spec[0][1:])] + list(self.spec[1:])
                self._jit = jax.jit(lambda p, we, x: forward(p, x[None, :c0], sp0, self.d, self.form,
                                                             x_extra=x[None, c0:], W_extra=we)[0])
        return self._jit

    def infer(self, x):
        """one sample (C, *spatial) -> (cout, *spatial): float32 forward; numpy in -> numpy float64 out, jax in -> jax
        (float64 when x64 is on), as 1-D models.py:34-36 (float32 arithmetic, float64 in and out)"""
        import jax.numpy as jnp
        is_np = isinstance(x, np.ndarray)
        P = getattr(self, '_Pj', None)
        if P is None:
            if self.split0 is None:
                P = self._Pj = [(jnp.asarray(W), jnp.asarray(b)) for W, b in self.params]
            else:                                        # base block of layer 0 and the extra block, apart
                c0 = self.split0
                W0, b0 = self.params[0]
                P = self._Pj = ([(jnp.asarray(np.ascontiguousarray(W0[:, :c0])), jnp.asarray(b0))] +
                                [(jnp.asarray(W), jnp.asarray(b)) for W, b in self.params[1:]],
                                jnp.asarray(np.ascontiguousarray(W0[:, c0:])))
        if self.split0 is None:
            out = self._fn()(P, jnp.asarray(x, jnp.float32))
        else:
            out = self._fn()(P[0], P[1], jnp.asarray(x, jnp.float32))
        if is_np:
            return np.asarray(out, dtype=np.float64)
        return out.astype(jnp.float64) if out.dtype != jnp.float64 else out

    def macs_per_point(self):
        return macs_per_point(self.spec, self.d, self.form)

    def set_params(self, P):
        self.params = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in P]
        if hasattr(self, '_Pj'):
            del self._Pj


def macs_per_point(spec, d=3, form=DEFAULT_FORM):
    """1-D models.py:32: sum in_channels x out_channels x kernel taps"""
    return int(sum(a * b * taps(d, form) for a, b, _ in spec))


def build(kind, arch=None, cin=23, cout=5, d=3, seed=0, name=None, form=DEFAULT_FORM):
    """kind 'N2' -> Net(arch or 'dil2t', cin, cout) (1-D models.build, models.py:53-57)"""
    if kind != 'N2':
        raise ValueError(kind)
    if form not in FORMS:
        raise ValueError(form)
    arch = arch or 'dil2t'
    sp = layer_spec(arch, cin, cout)
    P, how = torch_init(arch, cin, cout, d, seed, form)
    if P is None:
        P, how = init_params(sp, d, seed, form), 'torch default rule, numpy default_rng(%d) (no torch-drawn file)' % seed
    meta = dict(kind='N2', arch=arch, cin=int(cin), cout=int(cout), d=int(d), kernel=K, form=form,
                macs_per_point=macs_per_point(sp, d, form),
                params=int(sum(a * b * taps(d, form) + b for a, b, _ in sp)),
                receptive_field=int(1 + 2 * sum(x for _, _, x in sp)), framework=FRAMEWORK, name=name or 'N2', init=how)
    return Net(sp, P, meta, d, form)


# the production shapes' initial weights drawn BY TORCH, exactly as the 1-D trainer draws them (train.py:153: _seed(0) =
# torch.manual_seed(0), then the layers in order); torch 2.13, CPU generator; written once on the laptop (LOG.md)
# because the ORCD jax env has no torch; equality to a fresh torch draw is test_a_torch_init_file; sha256 checked at load.
#   'sep':  per layer nn.Conv2d(c, co, 3) defaults (weight (co, c, 3, 3) = (axis, tap), fan_in 9 c; bias)
#   'full': per layer nn.Conv3d(c, co, 3, padding=dil, dilation=dil, padding_mode='circular') defaults
TORCH_INIT = {('dil2t', 23, 5, 3, 0, 'full'): ('init_dil2t_c23_o5_d3_seed0.npz',
                                               '78077e3cf04aade3281416692f3282824401f87685486bfc43add7e0cb58a7a4'),
              ('dil2t', 23, 5, 3, 0, 'sep'): ('init_dil2t_sep_c23_o5_seed0.npz',
                                              '4528f34f02c3b93351c68b6987b534b68ff5708237a119b0254c9977e72bb48c')}


def torch_init(arch, cin, cout, d, seed, form=DEFAULT_FORM):
    """(params, provenance) from the torch-drawn init file of this shape, or (None, None)"""
    ent = TORCH_INIT.get((arch, int(cin), int(cout), int(d), int(seed), form))
    if ent is None:
        return None, None
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), ent[0])
    with open(p, 'rb') as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if got != ent[1]:
        raise RuntimeError('%s: sha256 %s, not %s' % (p, got, ent[1]))
    sp = layer_spec(arch, cin, cout)
    with np.load(p) as z:
        P = [(np.asarray(z['W%d' % i], np.float32), np.asarray(z['b%d' % i], np.float32)) for i in range(len(sp))]
    for (W, b), (a, c, _) in zip(P, sp):
        assert W.shape == wshape(a, c, d, form) and b.shape == (c,), (W.shape, b.shape)
    how = 'nn.Conv2d(c, co, 3)' if form == 'sep' else 'nn.Conv3d'
    return P, 'torch.manual_seed(%d) + %s defaults (torch-drawn file %s, sha256 %s)' % (seed, how, ent[0], ent[1][:16])


def save_net(d, net, meta):
    """<d>/weights.pkl + <d>/manifest.json, atomically (1-D models.save_net, models.py:61-65: meta + framework + name)"""
    os.makedirs(d, exist_ok=True)
    m = dict(net.meta)
    m.update(meta)
    m.update(framework=FRAMEWORK, name=os.path.basename(os.path.normpath(d)))
    tmp = os.path.join(d, 'weights.pkl.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump({'params': [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in net.params]}, fh, protocol=4)
    os.replace(tmp, os.path.join(d, 'weights.pkl'))
    with open(os.path.join(d, 'weights.pkl'), 'rb') as fh:     # 28 Oct (warm start): the manifest names its weights' bytes
        m['weights_sha256'] = hashlib.sha256(fh.read()).hexdigest()
    tmp = os.path.join(d, 'manifest.json.tmp')
    with open(tmp, 'w') as fh:
        json.dump(m, fh, indent=1, default=_jd)
    os.replace(tmp, os.path.join(d, 'manifest.json'))
    net.meta = m
    net.name = m['name']
    return d


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_manifest(d):
    with open(os.path.join(d, 'manifest.json')) as fh:
        return json.load(fh)


def is_g7_model(d):
    p = os.path.join(d, 'manifest.json')
    return os.path.exists(p) and load_manifest(d).get('framework') == FRAMEWORK


def load_params(d):
    with open(os.path.join(d, 'weights.pkl'), 'rb') as fh:
        return pickle.load(fh)['params']


def load_net(d):
    """Net from <d> (1-D models.load_net): rebuilds the spec from the manifest, checks shapes and the MAC count"""
    meta = load_manifest(d)
    if meta.get('framework') != FRAMEWORK:
        raise ValueError('%s: framework %r, not %r' % (d, meta.get('framework'), FRAMEWORK))
    sp = layer_spec(meta['arch'], meta['cin'], meta['cout'])
    P = load_params(d)
    dd = int(meta.get('d', 3))
    form = meta.get('form', 'full')
    for (W, b), (a, c, _) in zip(P, sp):
        if tuple(W.shape) != wshape(a, c, dd, form) or tuple(b.shape) != (c,):
            raise ValueError('%s: parameter shapes do not fit the %s stack' % (d, meta['arch']))
    if len(P) != len(sp) or int(meta['macs_per_point']) != macs_per_point(sp, dd, form):
        raise ValueError('%s: layer count / macs_per_point mismatch' % d)
    return Net(sp, [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in P], meta, dd, form)


def extend_inputs(net, n_extra, features_version, name=None):
    """3-D NN2 retrain (arm B): the net `net` with n_extra NEW input channels appended after its own, their first-layer
    weights ZERO (float32 exact zeros), every other weight and bias unchanged; meta cin_base = the old cin, so infer keeps
    the two input groups apart and reproduces `net` bit for bit at step 0 (asserted by the trainer)"""
    if net.d != 3 or net.split0 is not None:
        raise ValueError('extend_inputs: a 3-D net without extra inputs only')
    a0 = int(net.spec[0][0])
    sp = layer_spec(net.meta['arch'], a0 + int(n_extra), net.meta['cout'])
    W0, b0 = net.params[0]
    Wz = np.zeros((W0.shape[0], int(n_extra)) + tuple(W0.shape[2:]), np.float32)
    P = [(np.concatenate([np.asarray(W0, np.float32), Wz], axis=1), np.asarray(b0, np.float32))] + \
        [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in net.params[1:]]
    meta = {k: v for k, v in net.meta.items() if k not in ('weights_sha256',)}
    meta.update(cin=a0 + int(n_extra), cin_base=a0, macs_per_point=macs_per_point(sp, net.d, net.form),
                params=int(sum(a * b * taps(net.d, net.form) + b for a, b, _ in sp)), features_version=features_version,
                name=name or net.meta.get('name', 'N2'))
    return Net(sp, P, meta, net.d, net.form)
