"""ml/models.py (was bench1d/ml/nn.py) — tiny numpy neural networks with hand-written backprop (no torch/jax in this workspace).
Periodic 1-D convolutions (translation-equivariant, matching the periodic problems), tanh/identity activations, Adam.
Every model reports its multiply-accumulate count per inference so that its cost can be charged in f-equivalents."""
import numpy as np, pickle, time

def _roll_stack(X, k, dil=1):
    """X: (B, C, n) -> (B, C, k, n) with Xcol[..., o, p] = X[..., p + (o - r) dil] (periodic), r = (k-1)//2."""
    r = (k - 1) // 2
    return np.stack([np.roll(X, (r - o) * dil, axis=2) for o in range(k)], axis=2)

class Conv1dP:
    def __init__(self, cin, cout, k, rng, act='tanh', dil=1):
        self.k, self.cin, self.cout, self.act, self.dil = k, cin, cout, act, dil
        self.W = rng.standard_normal((cout, cin, k)) * np.sqrt(1.0 / (cin * k)); self.b = np.zeros(cout)
        self.params = [self.W, self.b]
    def forward(self, X):
        self.Xcol = _roll_stack(X, self.k, self.dil)             # (B, Cin, k, n)
        Z = np.einsum('jio,bion->bjn', self.W, self.Xcol) + self.b[None, :, None]
        self.Z = Z
        return np.tanh(Z) if self.act == 'tanh' else Z
    def backward(self, dY):
        dZ = dY * (1 - np.tanh(self.Z) ** 2) if self.act == 'tanh' else dY
        self.dW = np.einsum('bjn,bion->jio', dZ, self.Xcol); self.db = dZ.sum(axis=(0, 2))
        dXcol = np.einsum('jio,bjn->bion', self.W, dZ)
        r = (self.k - 1) // 2
        return sum(np.roll(dXcol[:, :, o, :], (o - r) * self.dil, axis=2) for o in range(self.k))
    def grads(self): return [self.dW, self.db]
    def macs_per_point(self): return self.cin * self.cout * self.k

class Dense:
    def __init__(self, nin, nout, rng, act='tanh'):
        self.W = rng.standard_normal((nin, nout)) * np.sqrt(1.0 / nin); self.b = np.zeros(nout); self.act = act; self.params = [self.W, self.b]
    def forward(self, X):
        self.X = X; self.Z = X @ self.W + self.b
        return np.tanh(self.Z) if self.act == 'tanh' else self.Z
    def backward(self, dY):
        dZ = dY * (1 - np.tanh(self.Z) ** 2) if self.act == 'tanh' else dY
        self.dW = self.X.T @ dZ; self.db = dZ.sum(axis=0); return dZ @ self.W.T
    def grads(self): return [self.dW, self.db]
    def macs(self): return self.W.size

class Net:
    def __init__(self, layers): self.layers = layers
    def forward(self, X):
        for l in self.layers: X = l.forward(X)
        return X
    def backward(self, dY):
        for l in reversed(self.layers): dY = l.backward(dY)
        return dY
    def params(self): return [p for l in self.layers for p in l.params]
    def grads(self): return [g for l in self.layers for g in l.grads()]
    def macs_per_point(self): return sum(l.macs_per_point() for l in self.layers if hasattr(l, 'macs_per_point'))
    def macs(self): return sum(l.macs() for l in self.layers if hasattr(l, 'macs'))
    def save(self, path, meta=None): pickle.dump(dict(params=[p.copy() for p in self.params()], meta=meta or {}), open(path, 'wb'))
    def load(self, path):
        d = pickle.load(open(path, 'rb'))
        for p, q in zip(self.params(), d['params']): p[...] = q
        return d['meta']

def _pconv(X, W):
    """periodic cross-correlation, the Conv1dP convention: out[b, j, p] = sum_{i, o} W[j, i, o] X[b, i, p + o - r]
    (one shifted copy per tap, no (B, C, k, n) stack: the scheme calls it at every pass)"""
    k = W.shape[2]; r = (k - 1) // 2; out = None
    for o in range(k):
        t = np.einsum('ji,bin->bjn', W[:, :, o], np.roll(X, r - o, axis=2) if o != r else X)
        out = t if out is None else out + t
    return out

class NdotNet:
    """ML-3 (round 2): the bilinear periodic CNN of the remainder tangent (flux form), translation-equivariant,
        y = Wd * ( (Wa * x[a_ch] + ba) . (Wb * x[b_ch] + bb) )      (* = periodic convolution, . = channel-wise product)
    x: (B, cin, n) input channels (features.ndot_inputs); a_ch / b_ch: the input channels each factor sees (default all);
    C product channels; kernels ka, kb, kd; no output bias. Params in file order [Wa (C, |a_ch|, ka), ba (C,),
    Wb (C, |b_ch|, kb), bb (C,), Wd (1, C, kd)]. With a = (c+, c-, sigma), b = (f), C = 3, ka = 1, kb = 7, kd = 3 the class
    holds the F3, F4, F6 targets EXACTLY (exact_remainder; tests/test_ndot.py) at 42 MACs per point.
    Inference only (training: models_jax spec kind 'bil'); pickle format as Net: {'params': [...], 'meta': {...}}."""
    def __init__(self, cin, C=3, ka=1, kb=7, kd=3, rng=None, a_ch=None, b_ch=None):
        rng = rng if rng is not None else np.random.default_rng(0); self.cin, self.C, self.ka, self.kb, self.kd = cin, C, ka, kb, kd
        self.a_ch = list(range(cin)) if a_ch is None else [int(i) for i in a_ch]; self.b_ch = list(range(cin)) if b_ch is None else [int(i) for i in b_ch]
        na, nb = len(self.a_ch), len(self.b_ch)
        self.Wa = rng.standard_normal((C, na, ka)) * np.sqrt(1.0 / (na * ka)); self.ba = np.zeros(C)
        self.Wb = rng.standard_normal((C, nb, kb)) * np.sqrt(1.0 / (nb * kb)); self.bb = np.zeros(C)
        self.Wd = rng.standard_normal((1, C, kd)) * np.sqrt(1.0 / (C * kd)); self.meta = {}
    def params(self): return [self.Wa, self.ba, self.Wb, self.bb, self.Wd]
    def arch(self): return dict(cin=self.cin, C=self.C, ka=self.ka, kb=self.kb, kd=self.kd, a_ch=list(self.a_ch), b_ch=list(self.b_ch))
    def forward(self, X):
        A = _pconv(X[:, self.a_ch], self.Wa) + self.ba[None, :, None]; Bm = _pconv(X[:, self.b_ch], self.Wb) + self.bb[None, :, None]
        return _pconv(A * Bm, self.Wd)
    def macs_per_point(self): return self.C * (len(self.a_ch) * self.ka + len(self.b_ch) * self.kb) + self.C + self.C * self.kd
    def load(self, path):
        d = pickle.load(open(path, 'rb'))
        if len(d['params']) != 5: raise ValueError(f'{path}: {len(d["params"])} parameter arrays, an NdotNet has 5')
        for p, q in zip(self.params(), d['params']):
            if p.shape != np.shape(q): raise ValueError(f'{path}: parameter shape {np.shape(q)}, expected {p.shape}')
            p[...] = q
        self.meta = d['meta']; return self.meta
    @classmethod
    def from_file(cls, path):
        """the net described by its own meta (arch: cin, C, ka, kb, kd, a_ch, b_ch; channels)"""
        meta = pickle.load(open(path, 'rb'))['meta']; a = meta['arch']
        net = cls(a['cin'], a['C'], a['ka'], a['kb'], a['kd'], a_ch=a.get('a_ch'), b_ch=a.get('b_ch')); net.load(path)
        if len(meta['channels']) != a['cin']: raise ValueError(f'{path}: {len(meta["channels"])} channels for cin = {a["cin"]}')
        return net
    def save(self, path, meta):
        pickle.dump(dict(params=[np.array(p, dtype=np.float64) for p in self.params()], meta=meta), open(path, 'wb'))
    @classmethod
    def exact_remainder(cls, channels=('f', 'c_plus', 'c_minus', 'sigma'), ka=1, kb=7, kd=3, routed=True):
        """the weights that give the remainder tangent (J - L) f / s_out EXACTLY on F3, F4, F6 (features.ndot_inputs scaling):
            y = -[Z_i - Z_{i-1}] + (sigma dx/s_c)(f/s_f),  Z = (c+/s_c) D5(f/s_f) + (c-/s_c) D5'(f/s_f)
        (D5 / D5' the left / right upwind-5 face values, operators.face_upwind5). C = 3 products (2 without 'sigma').
        routed: a sees (c+, c-, sigma), b sees f (else both see every channel). The trainer's 'exact' init and the test oracle."""
        ch = list(channels); C = 3 if 'sigma' in ch else 2
        A = [ch.index(k) for k in ('c_plus', 'c_minus', 'sigma') if k in ch] if routed else list(range(len(ch))); B = [ch.index('f')] if routed else list(range(len(ch)))
        net = cls(len(ch), C=C, ka=ka, kb=kb, kd=kd, a_ch=A, b_ch=B); ra, rb, rd = (ka - 1) // 2, (kb - 1) // 2, (kd - 1) // 2
        if rb < 3 or rd < 1: raise ValueError('exact_remainder needs kb >= 7 and kd >= 3')
        ia = lambda k: A.index(ch.index(k)); jf = B.index(ch.index('f'))
        for P in net.params(): P[...] = 0.0
        net.Wa[0, ia('c_plus'), ra] = 1.0; net.Wa[1, ia('c_minus'), ra] = 1.0
        net.Wb[0, jf, rb - 2:rb + 3] = np.array([2.0, -13.0, 47.0, 27.0, -3.0]) / 60.0      # offsets -2..2 (left)
        net.Wb[1, jf, rb - 1:rb + 4] = np.array([-3.0, 27.0, 47.0, -13.0, 2.0]) / 60.0      # offsets -1..3 (right)
        net.Wd[0, :2, rd - 1] = 1.0; net.Wd[0, :2, rd] = -1.0                               # -(Z_i - Z_{i-1})
        if C == 3: net.Wa[2, ia('sigma'), ra] = 1.0; net.Wb[2, jf, rb] = 1.0; net.Wd[0, 2, rd] = 1.0
        net.meta = dict(arch=net.arch(), channels=ch, macs_per_point=net.macs_per_point(), kind='ndot3', init='exact_remainder')
        return net

class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p = params; self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]; self.t = 0
    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g + self.wd * p
            m[...] = self.b1 * m + (1 - self.b1) * g; v[...] = self.b2 * v + (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t); vh = v / (1 - self.b2 ** self.t)
            p[...] -= self.lr * mh / (np.sqrt(vh) + self.eps)

def train(net, X, Y, Xv, Yv, epochs=200, batch=64, lr=2e-3, wd=1e-6, patience=30, seed=0, log=None, loss='mse'):
    """mini-batch Adam with early stopping on the validation MSE; returns the best validation loss and the history."""
    rng = np.random.default_rng(seed); opt = Adam(net.params(), lr=lr, wd=wd); best = (np.inf, None); hist = []; bad = 0; t0 = time.time()
    n = X.shape[0]
    for ep in range(epochs):
        perm = rng.permutation(n); tl = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]; out = net.forward(X[idx]); diff = out - Y[idx]
            tl += float(np.mean(diff ** 2)) * len(idx); net.backward(2 * diff / diff.size); opt.step(net.grads())
        vl = float(np.mean((net.forward(Xv) - Yv) ** 2)); hist.append((tl / n, vl))
        if vl < best[0] - 1e-12: best = (vl, [p.copy() for p in net.params()]); bad = 0
        else:
            bad += 1
            if bad >= patience: break
        if log and (ep % 10 == 0 or ep == epochs - 1): print(f"  epoch {ep:4d}  train {tl / n:.3e}  val {vl:.3e}  ({time.time() - t0:.0f}s)", file=log, flush=True)
        if ep == 80: opt.lr *= 0.3
    for p, q in zip(net.params(), best[1]): p[...] = q
    return best[0], hist

# ------------------------------------------------------------------ Stage A (20 Oct): architectures by name, and a loader -------
def build_arch(arch, cin, cout=1, rng=None):
    """the named architectures of the Stage A nets (manifest field 'arch'). 'dil4': four periodic convolutions with dilations
    1, 2, 4, 8 (receptive field 31 cells: the slow-mode correction of ML-N is a smoothing operator with a range of ~20 cells);
    'small': the predictor's 3-layer net; both take cout outputs (ML-NP: 2, N^P and h Ndot^P)."""
    rng = rng or np.random.default_rng(0)
    if arch == 'dil4': return Net([Conv1dP(cin, 4, 3, rng, dil=1), Conv1dP(4, 4, 3, rng, dil=2), Conv1dP(4, 4, 3, rng, dil=4), Conv1dP(4, cout, 3, rng, act='none', dil=8)])
    if arch == 'small': return Net([Conv1dP(cin, 4, 3, rng), Conv1dP(4, 4, 3, rng), Conv1dP(4, cout, 3, rng, act='none')])
    raise ValueError(arch)

def load_net(path):
    """(net, meta) from a weights file whose meta carries 'arch', 'cin', 'cout' (Stage A nets)"""
    d = pickle.load(open(path, 'rb')); meta = d['meta']
    net = build_arch(meta['arch'], meta['cin'], meta.get('cout', 1)); net.load(path); return net, meta
