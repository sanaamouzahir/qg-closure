"""ml3d/models3d.py -- the 3-D nets (JAX + Flax linen), their construction, MAC / parameter counts, saving and loading.
3-D port of HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/models.py (torch) and HOI ml/models_jax.py (layer specs, MAC
checks).  Framework: Flax LINEN (flax 0.12.9 on ORCD; linen is the functional API -- params are a plain pytree, so the
weights file is a pickle of numpy arrays that loads without jax, as the 1-D models_jax files) + optax for training.

  N_2  Conv3dNet  periodic (circular) 3-D convolutions, kernel 3, tanh, dilations per architecture, FiLM constants;
                  input x (C, n1, n2, n3) + constants c (4,), output (5, n1, n2, n3)
  P_1  Conv3dNet  the Step-1 predictor: input (32, ...) + c (7,), output (5, ...)
  N_3  MLP        9 -> 16 -> 16 -> 1, tanh
Two convolution variants per layer (decision D5 of the plan: pilot both):
  'full'  one 3x3x3 kernel (dilation d on every axis):                           27 cin cout MAC per cell
  'sep'   axis-separable: the SUM of three 1-D width-3 kernels along x, y, z (dilation d along its own axis), one shared
          bias:                                                                    9 cin cout MAC per cell
Circular padding (index gather, = jnp.pad(mode='wrap') for any width) before a VALID convolution (the box is periodic on all six faces).
FiLM: the constants c go through Dense(nconst -> 8) + tanh + Dense(8 -> sum of every layer's cout); the result is a per-layer,
per-channel bias added after each convolution (once per sample, not per cell; its MACs are reported apart, macs_film).
Architectures (name: [(cout, dilation), ...]; None = the net's cout, last layer linear) -- the 1-D names, same lists:
  dil2t  [(2, 1), (2, 4), (None, 8)]            receptive field 27 cells per axis
  dil4   [(4, 1), (4, 2), (4, 4), (None, 8)]    receptive field 31 per axis; THE 3-D default (= 17 -> 4 -> 4 -> 4 -> 5)
  tiny   [(3, 1), (None, 1)]                    receptive field 5
  small  [(4, 1), (4, 1), (None, 1)]            receptive field 7 (the v2 predictor stack)
Precision: float32 parameters and forward; infer() takes float64 (or float32) inputs, casts to float32, returns float64
(numpy in -> numpy out; jax in -> jax out), as 1-D models.infer.  Option (30 Oct, the u0-direct NN1, plan 2.6): a conv net
built with dtype='float64' has float64 parameters and forward and infer() does not cast to float32 (needs jax x64); the
manifest then carries dtype 'float64'.  The default (no dtype key) is the float32 path, byte-identical to before.
Files (V:/PLAN_3D_SAVE_TREE.md: <pool>/models/nets_20261022/<model name>/): weights.pkl (pickle {'params': numpy pytree})
+ manifest.json (same fields as 1-D + framework 'jax-flax') + state/ (the per-epoch resume state, ml3d/fit3d.py; removed when
the fit is final = a manifest with complete true is written).  A legacy params.pkl is still read.
Every jax / flax import is inside a function: the module imports on a machine without jax (the laptop)."""
import json
import os
import pickle

import numpy as np

FRAMEWORK = 'jax-flax'
ARCHS = {'dil2t': [(2, 1), (2, 4), (None, 8)], 'dil4': [(4, 1), (4, 2), (4, 4), (None, 8)],
         'tiny': [(3, 1), (None, 1)], 'small': [(4, 1), (4, 1), (None, 1)],
         # 26 Oct NN1 (learned start, plan 2.3): width 8, dilations 1, 2, 4, 1 (receptive field 17 per axis = radius 8)
         'nn1d7': [(8, 1), (8, 2), (8, 4), (None, 1)]}
VARIANTS = ('full', 'sep')
TAPS = {'full': 27, 'sep': 9}
FILM_HIDDEN = 8
DEFAULTS = {'N2': dict(arch='dil4', cin=17, cout=5, nconst=4), 'P1': dict(arch='small', cin=32, cout=5, nconst=7),
            'N3': dict(arch='mlp', cin=9, cout=1, nconst=0)}
MLP_HIDDEN = (16, 16)


# ------------------------------------------------------------------------------------------------ specs and counts (numpy)
def layer_spec(arch, cin, cout):
    """[(cin_l, cout_l, dilation), ...]"""
    out, c = [], int(cin)
    for co, dil in ARCHS[arch]:
        co = int(cout) if co is None else int(co)
        out.append((c, co, int(dil)))
        c = co
    return out


def macs_per_point(spec, variant):
    """exact MACs per cell of the convolution layers (FiLM excluded: once per sample)"""
    return int(sum(TAPS[variant] * a * b for a, b, _ in spec))


def macs_film(spec, nconst, hidden=FILM_HIDDEN):
    return int(nconst * hidden + hidden * sum(b for _, b, _ in spec)) if nconst else 0


def n_params(spec, variant, nconst, hidden=FILM_HIDDEN):
    conv = sum(TAPS[variant] * a * b + b for a, b, _ in spec)
    film = (nconst * hidden + hidden + hidden * sum(b for _, b, _ in spec) + sum(b for _, b, _ in spec)) if nconst else 0
    return int(conv + film)


def receptive_field(spec):
    return int(1 + 2 * sum(d for _, _, d in spec))


def mlp_macs(nin=9, hidden=MLP_HIDDEN, nout=1):
    d = (nin,) + tuple(hidden) + (nout,)
    return int(sum(d[i] * d[i + 1] for i in range(len(d) - 1)))


def mlp_params(nin=9, hidden=MLP_HIDDEN, nout=1):
    d = (nin,) + tuple(hidden) + (nout,)
    return int(sum(d[i] * d[i + 1] + d[i + 1] for i in range(len(d) - 1)))


def mac_table(kinds=('N2', 'P1')):
    """rows (kind, arch, variant, cin, cout, nconst, MAC/cell, FiLM MAC/sample, params, receptive field)"""
    rows = []
    for kind in kinds:
        d = DEFAULTS[kind]
        for arch in ARCHS:
            sp = layer_spec(arch, d['cin'], d['cout'])
            for v in VARIANTS:
                rows.append(dict(kind=kind, arch=arch, variant=v, cin=d['cin'], cout=d['cout'], nconst=d['nconst'],
                                 macs_per_point=macs_per_point(sp, v), macs_film=macs_film(sp, d['nconst']),
                                 params=n_params(sp, v, d['nconst']), receptive_field=receptive_field(sp)))
    rows.append(dict(kind='N3', arch='mlp', variant='-', cin=9, cout=1, nconst=0, macs_per_point=mlp_macs(), macs_film=0,
                     params=mlp_params(), receptive_field=None))
    return rows


def print_mac_table(file=None):
    print('%-4s %-6s %-5s %4s %4s %3s %10s %8s %7s %4s' % ('kind', 'arch', 'var', 'cin', 'cout', 'nc', 'MAC/cell',
                                                       'FiLM/smp', 'params', 'RF'), file=file)
    for r in mac_table():
        print('%-4s %-6s %-5s %4d %4d %3d %10d %8d %7d %4s' % (r['kind'], r['arch'], r['variant'], r['cin'], r['cout'],
                                                           r['nconst'], r['macs_per_point'], r['macs_film'], r['params'],
                                                           r['receptive_field']), file=file)


# ------------------------------------------------------------------------------------------------ flax modules (lazy)
_MOD = {}


def _modules():
    """the flax linen classes, defined on first use (flax imported here only)"""
    if _MOD:
        return _MOD
    import jax.numpy as jnp
    import flax.linen as nn

    def wrap(h, axis, d):
        """circular padding by d cells on both sides of `axis` (index gather: correct for any d, also d > size)"""
        n = h.shape[axis]
        idx = jnp.mod(jnp.arange(-d, n + d), n)
        return jnp.take(h, idx, axis=axis)

    class Conv3dNet(nn.Module):
        spec: tuple
        variant: str = 'full'
        nconst: int = 4
        film_hidden: int = FILM_HIDDEN
        dtype: str = 'float32'

        @nn.compact
        def __call__(self, x, c=None):
            dt = jnp.float64 if self.dtype == 'float64' else jnp.float32
            # x (B, C, n1, n2, n3) channel-first -> (B, n1, n2, n3, C)
            h = jnp.transpose(x.astype(dt), (0, 2, 3, 4, 1))
            nl = len(self.spec)
            fb = None
            if self.nconst:
                cc = jnp.asarray(c, dt).reshape((h.shape[0], self.nconst))
                z = jnp.tanh(nn.Dense(self.film_hidden, name='film0', param_dtype=dt)(cc))
                fb = nn.Dense(sum(b for _, b, _ in self.spec), name='film1', param_dtype=dt)(z)
            off = 0
            for i, (a, b, d) in enumerate(self.spec):
                if self.variant == 'full':
                    hp = wrap(wrap(wrap(h, 1, d), 2, d), 3, d)
                    y = nn.Conv(b, (3, 3, 3), kernel_dilation=(d, d, d), padding='VALID', name='conv%d' % i,
                                param_dtype=dt)(hp)
                else:
                    y = 0.0
                    for ax in range(3):
                        ks = [1, 1, 1]
                        ks[ax] = 3
                        kd = [1, 1, 1]
                        kd[ax] = d
                        y = y + nn.Conv(b, tuple(ks), kernel_dilation=tuple(kd), padding='VALID', use_bias=False,
                                        name='conv%d_ax%d' % (i, ax), param_dtype=dt)(wrap(h, 1 + ax, d))
                    y = y + self.param('bias%d' % i, nn.initializers.zeros, (b,), dt)
                if fb is not None:
                    y = y + fb[:, None, None, None, off:off + b]
                off += b
                h = jnp.tanh(y) if i < nl - 1 else y
            return jnp.transpose(h, (0, 4, 1, 2, 3))

    class MLP(nn.Module):
        hidden: tuple = MLP_HIDDEN
        nout: int = 1

        @nn.compact
        def __call__(self, x):
            h = x.astype(jnp.float32)
            for i, k in enumerate(self.hidden):
                h = jnp.tanh(nn.Dense(k, name='dense%d' % i, param_dtype=jnp.float32)(h))
            return nn.Dense(self.nout, name='dense%d' % len(self.hidden), param_dtype=jnp.float32)(h)

    _MOD.update(Conv3dNet=Conv3dNet, MLP=MLP)
    return _MOD


def tree_numpy(params):
    import jax
    return jax.tree_util.tree_map(lambda a: np.asarray(a), params)


def count_params(params):
    import jax
    return int(sum(int(np.prod(np.shape(a))) for a in jax.tree_util.tree_leaves(params)))


def macs_from_params(params, variant):
    """MACs per cell from the conv kernel shapes in the parameter tree (cross-check of macs_per_point; FiLM excluded)"""
    import jax
    tot = 0
    flat = jax.tree_util.tree_flatten_with_path(params)[0]
    for path, a in flat:
        names = [getattr(p, 'key', str(p)) for p in path]
        if any(str(n).startswith('conv') for n in names) and names[-1] == 'kernel':
            tot += int(np.prod(a.shape))          # (k1, k2, k3, cin, cout): taps * cin * cout
    return tot


class Net3D:
    """a built / loaded net: module + params + meta.  infer() is the run-time entry point of the scheme contract."""

    def __init__(self, kind, module, params, meta):
        self.kind, self.module, self.params, self.meta = kind, module, params, meta
        self.name = meta.get('name', kind)
        self._jit = None

    def _fn(self):
        if self._jit is None:
            import jax
            if self.kind == 'N3':
                self._jit = jax.jit(lambda p, f: self.module.apply({'params': p}, f[None, :])[0, 0])
            else:
                self._jit = jax.jit(lambda p, x, c: self.module.apply({'params': p}, x[None], None if c is None else c[None])[0])
        return self._jit

    def apply_batch(self, params, x, c=None):
        """batched forward for training: x (B, C, ...) [+ c (B, nconst)] -> (B, cout, ...) float32 (float64 for a
        dtype='float64' net)"""
        if self.kind == 'N3':
            return self.module.apply({'params': params}, x)
        return self.module.apply({'params': params}, x, c)

    def infer(self, x, c=None):
        """one sample: conv nets x (C, n1, n2, n3) [and c (nconst,)], or x = (x, c); MLP f (nin,) -> float64 scalar array.
        numpy in -> numpy float64 out; jax in -> jax array (float64 when x64 is enabled)."""
        if isinstance(x, tuple):
            x, c = x
        is_np = isinstance(x, np.ndarray)
        import jax.numpy as jnp
        dt = jnp.float64 if self.meta.get('dtype') == 'float64' else jnp.float32
        xin = jnp.asarray(x, dt)
        if self.kind == 'N3':
            out = self._fn()(self.params, xin)
        else:
            out = self._fn()(self.params, xin, None if c is None else jnp.asarray(c, dt))
        if is_np:
            return np.asarray(out, dtype=np.float64)
        return out.astype(jnp.float64) if out.dtype != jnp.float64 else out

    def macs_per_point(self):
        return int(self.meta['macs_per_point']) if self.kind != 'N3' else 0

    def macs(self):
        return int(self.meta.get('macs', 0))


def build(kind, arch=None, cin=None, cout=None, variant='full', nconst=None, seed=0, name=None, dtype='float32'):
    """kind 'N2' | 'P1' -> Conv3dNet; 'N3' -> MLP 9-16-16-1.  Returns Net3D with initial params (jax PRNGKey(seed)).
    dtype 'float64' (conv nets only; jax x64 must be on): float64 parameters and forward, meta['dtype'] = 'float64'."""
    import jax
    import jax.numpy as jnp
    M = _modules()
    d = DEFAULTS[kind]
    cin = d['cin'] if cin is None else int(cin)
    cout = d['cout'] if cout is None else int(cout)
    key = jax.random.PRNGKey(int(seed))
    if kind == 'N3':
        mod = M['MLP'](hidden=MLP_HIDDEN, nout=cout)
        params = mod.init(key, jnp.zeros((1, cin), jnp.float32))['params']
        meta = dict(kind='N3', arch='mlp', cin=cin, cout=cout, macs=mlp_macs(cin, MLP_HIDDEN, cout), name=name or 'N3',
                    framework=FRAMEWORK, params=count_params(params))
        return Net3D('N3', mod, params, meta)
    arch = arch or d['arch']
    nconst = d['nconst'] if nconst is None else int(nconst)
    if variant not in VARIANTS:
        raise ValueError('variant %r: one of %s' % (variant, VARIANTS))
    sp = tuple(layer_spec(arch, cin, cout))
    if dtype not in ('float32', 'float64'):
        raise ValueError('dtype %r: float32 or float64' % dtype)
    if dtype == 'float64':
        import jax as _jax
        if not _jax.config.read('jax_enable_x64'):
            raise RuntimeError("models3d.build dtype='float64' needs jax_enable_x64")
        mod = M['Conv3dNet'](spec=sp, variant=variant, nconst=nconst, dtype='float64')
    else:
        mod = M['Conv3dNet'](spec=sp, variant=variant, nconst=nconst)
    x0 = jnp.zeros((1, cin, 4, 4, 4), jnp.float64 if dtype == 'float64' else jnp.float32)
    c0 = jnp.zeros((1, nconst), x0.dtype) if nconst else None
    params = mod.init(key, x0, c0)['params']
    mpp = macs_per_point(list(sp), variant)
    chk = macs_from_params(params, variant)
    if chk != mpp:
        raise RuntimeError('MAC count mismatch: spec %d, parameter tree %d (%s %s)' % (mpp, chk, arch, variant))
    meta = dict(kind=kind, arch=arch, variant=variant, cin=cin, cout=cout, nconst=nconst, film_hidden=FILM_HIDDEN,
                layers=[list(l) for l in sp], macs_per_point=mpp, macs_film=macs_film(list(sp), nconst),
                receptive_field=receptive_field(list(sp)), params=count_params(params), name=name or kind,
                framework=FRAMEWORK)
    if dtype == 'float64':
        meta['dtype'] = 'float64'
    if meta['params'] != n_params(list(sp), variant, nconst):
        raise RuntimeError('parameter count mismatch: tree %d, formula %d' % (meta['params'], n_params(list(sp), variant, nconst)))
    return Net3D(kind, mod, params, meta)


# ------------------------------------------------------------------------------------------------ files
def _atomic_write(path, data, mode='wb'):
    tmp = path + '.tmp'
    with open(tmp, mode) as fh:
        fh.write(data)
    os.replace(tmp, path)


WEIGHTS = 'weights.pkl'


def save_net(d, net, meta):
    """<d>/weights.pkl + <d>/manifest.json (atomic); meta is merged over net.meta; framework and name are set.  A final
    manifest (complete true) removes the resume state <d>/state/ (the fit is over; a --resume then finds the manifest)"""
    os.makedirs(d, exist_ok=True)
    m = dict(net.meta)
    m.update(meta)
    m.update(framework=FRAMEWORK, name=os.path.basename(os.path.normpath(d)))
    _atomic_write(os.path.join(d, WEIGHTS), pickle.dumps({'params': tree_numpy(net.params)}, protocol=4))
    _atomic_write(os.path.join(d, 'manifest.json'), json.dumps(m, indent=1, default=_json_default), mode='w')
    if m.get('complete') is True:
        sd = os.path.join(d, 'state')
        if os.path.isdir(sd):
            for f in os.listdir(sd):
                if f.startswith('train_state.pkl'):
                    os.remove(os.path.join(sd, f))
            try:
                os.rmdir(sd)
            except OSError:
                pass
    net.meta = m
    net.name = m['name']
    return d


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_manifest(d):
    """numpy-only: the manifest dict"""
    with open(os.path.join(d, 'manifest.json')) as fh:
        return json.load(fh)


def is_3d_model(d):
    p = os.path.join(d, 'manifest.json')
    return os.path.exists(p) and load_manifest(d).get('framework') == FRAMEWORK


def load_net(d):
    """(Net3D) from <d>: rebuilds the module from the manifest, loads the params, checks shapes and the MAC count"""
    import jax
    import jax.numpy as jnp
    meta = load_manifest(d)
    if meta.get('framework') != FRAMEWORK:
        raise ValueError('%s: framework %r, not %r' % (d, meta.get('framework'), FRAMEWORK))
    dt = meta.get('dtype', 'float32')
    net = build(meta['kind'], meta.get('arch') if meta['kind'] != 'N3' else None, meta['cin'], meta.get('cout'),
                meta.get('variant', 'full'), meta.get('nconst'), name=meta.get('name'),
                **({'dtype': dt} if dt != 'float32' else {}))
    wp = os.path.join(d, WEIGHTS)
    with open(wp if os.path.exists(wp) else os.path.join(d, 'params.pkl'), 'rb') as fh:
        P = pickle.load(fh)['params']
    sa = jax.tree_util.tree_map(lambda a: tuple(np.shape(a)), P)
    sb = jax.tree_util.tree_map(lambda a: tuple(np.shape(a)), tree_numpy(net.params))
    if sa != sb:
        raise ValueError('%s: parameter shapes do not fit the %s stack' % (d, meta.get('arch')))
    if meta['kind'] != 'N3' and int(meta['macs_per_point']) != net.meta['macs_per_point']:
        raise ValueError('%s: manifest macs_per_point %s != network %s' % (d, meta['macs_per_point'], net.meta['macs_per_point']))
    net.params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64 if dt == 'float64' else jnp.float32), P)
    net.meta = meta
    net.name = meta.get('name', net.name)
    return net


if __name__ == '__main__':
    print_mac_table()
