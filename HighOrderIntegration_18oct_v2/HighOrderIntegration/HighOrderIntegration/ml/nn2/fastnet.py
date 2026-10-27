"""ml/nn2/fastnet.py — the NN2 'dil2t' net (train.make_net: periodic Conv1dP k 3, dilations 1 / 4 / 8, tanh, tanh, linear) in a
BLAS-shaped layout for training (26 Oct, job 1904085 rewrite).

Same parameters, same parameter order (W, b per layer: Net.params()), same periodic cross-correlation convention as ml.models.Conv1dP
(out[b, j, p] = sum_{i, o} W[j, i, o] X[b, i, p + (o - r) dil], r = (k - 1) / 2), so a model trained here is saved / loaded / run by
the scheme exactly as before (train.load_model, rhem3 nn2 branch). What differs is only the arithmetic layout:
  - activations live as (C, B, n) and every layer is ONE gemm  (cout x cin k) @ (cin k x B n)  instead of einsum C loops
    (einsum without optimize does not call BLAS);
  - compute dtype: float32 by default (inputs are O(1) after the per-record scaling of features.py; no cancellation happens inside
    the net: every cancellation-prone difference -- u - u_n, d = G(u) - u, c* = u* - G(u) -- was formed in float64 by sample.py and
    normalised in float64 by shards.py before the float32 cast). Master weights, the Adam state, the loss and the record weights
    stay float64. compute='float64' reproduces ml.models.Conv1dP to round-off (tests: <= 1e-12 relative).
Agreement with Conv1dP is a test (tests/test_nn2_streaming.py), not an assumption."""
import numpy as np

class FastDil2t:
    def __init__(self, params, compute='float32'):
        """params: the list [W1, b1, W2, b2, W3, b3] of train.make_net(...).params() (float64 masters, updated in place by Adam)"""
        self.P = params; self.dt = np.float32 if compute == 'float32' else np.float64
        self.dil = (1, 4, 8); self.act = ('tanh', 'tanh', 'none'); self.k = 3

    @staticmethod
    def _col(X, k, dil):
        """(C, B, n) -> (C k, B, n): tap o is X shifted so that col[i k + o, b, p] = X[i, b, p + (o - r) dil] (np.roll, periodic)"""
        r = (k - 1) // 2; C = X.shape[0]
        out = np.empty((C, k) + X.shape[1:], X.dtype)
        for o in range(k): out[:, o] = np.roll(X, -(o - r) * dil, axis=2)
        return out.reshape((C * k,) + X.shape[1:])

    def forward(self, X):
        """X: (B, Cin, n) any float dtype -> (B, 1, n) in the compute dtype; keeps what backward needs"""
        A = np.ascontiguousarray(np.transpose(X, (1, 0, 2)), dtype=self.dt); self.cache = []
        for li in range(3):
            W, b = self.P[2 * li], self.P[2 * li + 1]; cout, cin, k = W.shape
            col = self._col(A, k, self.dil[li]); Wm = W.reshape(cout, cin * k).astype(self.dt)
            Z = (Wm @ col.reshape(cin * k, -1)).reshape((cout,) + A.shape[1:]); Z += b.astype(self.dt)[:, None, None]
            H = np.tanh(Z) if self.act[li] == 'tanh' else Z
            self.cache.append((col, H, Wm)); A = H
        return np.transpose(A, (1, 0, 2))

    def backward(self, dY):
        """dY: (B, 1, n) -> grads [dW1, db1, dW2, db2, dW3, db3] as float64 (the Adam masters' dtype)"""
        G = np.ascontiguousarray(np.transpose(dY, (1, 0, 2)), dtype=self.dt); grads = [None] * 6
        for li in (2, 1, 0):
            col, H, Wm = self.cache[li]; W = self.P[2 * li]; cout, cin, k = W.shape
            dZ = G * (1 - H * H) if self.act[li] == 'tanh' else G
            dZm = dZ.reshape(cout, -1)
            grads[2 * li] = (dZm @ col.reshape(cin * k, -1).T).astype(np.float64).reshape(W.shape)
            grads[2 * li + 1] = dZm.sum(axis=1, dtype=np.float64)
            if li == 0: break
            dcol = (Wm.T @ dZm).reshape((cin, k) + dZ.shape[1:]); r = (k - 1) // 2; d = self.dil[li]
            G = dcol[:, r].copy()
            for o in range(k):
                if o != r: G += np.roll(dcol[:, o], (o - r) * d, axis=2)
        return grads
