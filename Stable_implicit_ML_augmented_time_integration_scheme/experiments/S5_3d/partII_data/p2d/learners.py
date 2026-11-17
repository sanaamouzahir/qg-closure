"""p2d.learners -- the two CPU-fitted P9 variants (omegaML, kNN), fitted on the SAME records and split as NN2
(il_train.gather: fit / stop sets), and their run-time objects.

omegaML  label   omega* = <u* - u^(k), d_k>_S / |d_k|_S^2 per record (u* - u^(k) = y sd + d_k; the solver's norm
                 weights per case, n2v2_train.solver_weights: the loss-E pins)
         input   the 7 global constants the net sees: the 4 standardised constants of features.pass_channels
                 (channels 19..22) + the 3 il_net extras (channels 23..25), read from il_net.x_of (records) and from
                 features.pass_channels + il_net.extra_fields (run time) -- the same builders as NN2
         model   gradient-boosted trees (sklearn GradientBoostingRegressor, hyper-parameters from the config, seeded)
kNN      input   the 26 NN2 inputs at a grid point (il_net.x_of); output the 5 target channels at that point (the net's
                 target column / target_norm sigma = the unit of the net's output); k, weights (Gaussian, bandwidth =
                 the median distance to the k-th neighbour over a seeded probe of the training points); fitted on
                 n_points points sampled (seeded) from the fit records
         run     KNNNet: a net-like object (infer, meta = the deployed net's manifest with its own name) plugged as the
                 scheme's pass net, so the scheme's own feature build / gate / scale / projection apply unchanged
Both models are pickled with a sha256 file next to them; the run-time loaders refuse a mismatching sha."""
import hashlib
import json
import os
import pickle

import numpy as np


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_model(obj, path, meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(obj, fh, protocol=4)
    os.replace(path + ".tmp", path)
    sha = _sha(path)
    with open(path + ".json", "w") as fh:
        json.dump(dict(meta, sha256=sha), fh, indent=1, default=str)
    return sha


def load_model(path, sha):
    got = _sha(path)
    if got != str(sha).lower():
        from .config import Refused
        raise Refused("model %s: sha256 %s != config pin %s" % (path, got, sha))
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ------------------------------------------------------------------------------------------------ omegaML
def omega_label(e, d, w):
    wb = np.asarray(w, dtype=np.float64).reshape((-1,) + (1,) * (d.ndim - 1)) if w is not None else 1.0
    num = float(np.sum((wb * e) * (wb * d)))
    den = float(np.sum((wb * d) ** 2))
    return num / den if den > 0 else None


def omega_dataset(recs, x_of, w_of_case, ycol, sd_key="sd", d_index=None):
    """(X (n, 7), y (n,)) from records [(path, scalars)]; x_of(z, sc) -> the 26 input channels (il_net.x_of)"""
    X, Y = [], []
    for p, sc in recs:
        with np.load(p, allow_pickle=False) as z:
            zz = {k: z[k] for k in z.files if k != "_scalars"}
        x = np.asarray(x_of(zz, sc), dtype=np.float64)
        g = x[19:26, 0, 0, 0] if x.ndim == 4 else x[19:26]
        sd = np.asarray(zz[sd_key], dtype=np.float64).reshape((-1, 1, 1, 1))
        d = np.asarray(zz["d_k"], dtype=np.float64) if "d_k" in zz else np.asarray(zz["x19"], np.float64)[d_index] * sd
        e = np.asarray(zz[ycol], dtype=np.float64) * sd + d
        om = omega_label(e, d, w_of_case(sc.get("case")))
        if om is None or not np.isfinite(om):
            continue
        X.append(g)
        Y.append(om)
    return np.asarray(X), np.asarray(Y)


def fit_omega(X, Y, params, seed):
    from sklearn.ensemble import GradientBoostingRegressor
    m = GradientBoostingRegressor(random_state=int(seed), **(params or {}))
    m.fit(X, Y)
    return m


def global_constants(mods):
    """run-time builder of the 7 globals for OmegaML.corr: features.pass_channels (the net's own 23-channel build,
    constants at 19..22) + il_net.extra_fields (23..25), at one cell"""
    feat, il_net = mods["features"], mods["il_net"]

    def g(sch, ctx, d, d_prev, u, un, h, q_in):
        net = sch.pass_net
        xp = sch.p.xp
        x, _sc = feat.pass_channels(d, d_prev, u, un, sch.kappa(u), sch.fields.g, h, sch.fields.dx,
                                    consts=net.meta.get("consts"), rate=q_in, xp=xp,
                                    target_norm=net.meta.get("target_norm"))
        c4 = np.asarray(x[19:23, 0, 0, 0], dtype=np.float64)
        spec = net.meta.get("extra_inputs")
        e3 = np.asarray(il_net.extra_fields(il_net.extra_raw(ctx.it, ctx.member, float(getattr(sch, "_il_dt", h)),
                                                             float(h)), spec, (1, 1, 1)), dtype=np.float64)[:, 0, 0, 0]
        return np.concatenate([c4, e3])
    return g


# ------------------------------------------------------------------------------------------------ kNN
def knn_sample(recs, x_of, ycol, sigma, n_points, seed):
    """(X (n, 26), Y (n, 5)) points sampled from the records: the same number per record (rounded up), seeded"""
    rng = np.random.default_rng(int(seed))
    per = int(np.ceil(float(n_points) / max(len(recs), 1)))
    X, Y = [], []
    sig = np.asarray(sigma, dtype=np.float64).reshape((-1, 1))
    for p, sc in recs:
        with np.load(p, allow_pickle=False) as z:
            zz = {k: z[k] for k in z.files if k != "_scalars"}
        x = np.asarray(x_of(zz, sc), dtype=np.float64)
        x = x.reshape((x.shape[0], -1))
        y = np.asarray(zz[ycol], dtype=np.float64)
        y = y.reshape((y.shape[0], -1)) / sig
        idx = rng.choice(x.shape[1], size=min(per, x.shape[1]), replace=False)
        X.append(x[:, idx].T)
        Y.append(y[:, idx].T)
    X, Y = np.concatenate(X), np.concatenate(Y)
    if len(X) > n_points:
        keep = rng.choice(len(X), size=int(n_points), replace=False)
        X, Y = X[keep], Y[keep]
    return X, Y


class KNN:
    def __init__(self, X, Y, k, probe, seed, leaf_size=40):
        from sklearn.neighbors import KDTree
        self.X, self.Y, self.k = np.asarray(X), np.asarray(Y), int(k)
        self.tree = KDTree(self.X, leaf_size=int(leaf_size))
        rng = np.random.default_rng(int(seed))
        pi = rng.choice(len(self.X), size=min(int(probe), len(self.X)), replace=False)
        dist, _ = self.tree.query(self.X[pi], k=self.k + 1)        # +1: the probe point itself is its own neighbour
        self.bw = float(np.median(dist[:, -1]))
        if not self.bw > 0:
            raise ValueError("kNN bandwidth is not > 0")

    def predict(self, Q, chunk=65536):
        out = np.empty((len(Q), self.Y.shape[1]))
        for i in range(0, len(Q), chunk):
            dist, ind = self.tree.query(Q[i:i + chunk], k=self.k)
            wt = np.exp(-0.5 * (dist / self.bw) ** 2)
            s = wt.sum(axis=1, keepdims=True)
            wt = np.where(s > 0, wt / np.where(s > 0, s, 1.0), 1.0 / self.k)
            out[i:i + chunk] = np.einsum("nk,nkc->nc", wt, self.Y[ind])
        return out


class KNNNet:
    """net-like: infer(x (cin, N, N, N)) -> (5, N, N, N) on the scheme's backend; meta = the deployed net's (features,
    consts, target_norm, extra_inputs: the scheme builds the same inputs) with name = the price key's name"""

    def __init__(self, knn, meta):
        self.knn = knn
        self.meta = meta
        self.name = meta["name"]

    def infer(self, x):
        xp = __import__("numpy")
        mod = type(x).__module__
        a = np.asarray(x, dtype=np.float64)
        c = a.shape[0]
        y = self.knn.predict(a.reshape((c, -1)).T).T.reshape((self.knn.Y.shape[1],) + a.shape[1:])
        if mod.startswith("jax"):
            import jax.numpy as jnp
            return jnp.asarray(y)
        return xp.asarray(y)

    @staticmethod
    def load(path, sha, base_net, price_key, projection, nzm):
        knn = load_model(path, sha)
        if not (price_key.startswith("nn[") and price_key.endswith("]")):
            from .config import Refused
            raise Refused("kNN price_key %r: nn[<name>]" % price_key)
        inner = base_net.__dict__.get("inner", base_net)
        meta = dict(inner.meta, name=price_key[3:-1], macs_per_point=0, p2_model="kNN", p2_model_sha256=sha)
        net = KNNNet(knn, meta)
        if projection:
            return nzm.ZeroMeanNet(net)
        return net
