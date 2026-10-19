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
