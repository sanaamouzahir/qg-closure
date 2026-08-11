"""
Full-covariance Gaussian mixture (numpy EM) with BIC model selection --
the density model behind the METHOD 3 input-space OOD gate. Deliberately
dependency-free (no sklearn on the clusters; numpy only, f64).

Conventions:
* fit on STANDARDIZED features (the caller owns the scaler; ood_gate.py
  stores it in the gate artifact).
* covariance ridge: reg * trace(S)/d added to every component covariance
  each M-step (keeps Cholesky well-posed; zero-variance axes -- e.g. zeta
  on a constant-inflow-only pool -- are floored, never divided by, the
  CONVENTIONS-12 no-small-over-small rule that broke the Mahalanobis
  instrument in UQ_PLAN_OOD_2026-08-10 R4).
* score(X) = per-row log density (natural log); OOD score = -score.
"""

import numpy as np


class GMM:
    def __init__(self, k, seed=0, reg=1e-6, iters=300, tol=1e-7):
        self.k = int(k)
        self.seed = int(seed)
        self.reg = float(reg)
        self.iters = int(iters)
        self.tol = float(tol)
        self.w = None      # (k,)
        self.mu = None     # (k, d)
        self.cov = None    # (k, d, d)

    # ---- internals ----------------------------------------------------- #
    def _log_comp(self, X):
        """(n, k) log N(x | mu_j, cov_j)."""
        n, d = X.shape
        out = np.empty((n, self.k))
        for j in range(self.k):
            L = np.linalg.cholesky(self.cov[j])
            dif = X - self.mu[j]
            y = np.linalg.solve(L, dif.T)                 # (d, n)
            maha = (y * y).sum(axis=0)
            logdet = 2.0 * np.log(np.diag(L)).sum()
            out[:, j] = -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)
        return out

    def _ridge(self, S):
        d = S.shape[0]
        return S + (self.reg * max(np.trace(S), 1e-12) / d) * np.eye(d)

    # ---- fitting ------------------------------------------------------- #
    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        if n < self.k * (d + 2):
            raise ValueError(f'GMM k={self.k}: only {n} rows for d={d} -- '
                             f'underdetermined')
        rng = np.random.default_rng(self.seed)
        # k-means++-ish init: distinct random rows as means
        idx = rng.choice(n, size=self.k, replace=False)
        self.mu = X[idx].copy()
        S0 = self._ridge(np.cov(X.T) if d > 1 else
                         np.atleast_2d(np.var(X)))
        self.cov = np.stack([S0.copy() for _ in range(self.k)])
        self.w = np.full(self.k, 1.0 / self.k)
        prev = -np.inf
        for it in range(self.iters):
            lc = self._log_comp(X) + np.log(self.w)[None, :]
            m = lc.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(lc - m).sum(axis=1))
            ll = float(lse.mean())
            R = np.exp(lc - lse[:, None])                # responsibilities
            Nj = R.sum(axis=0) + 1e-12
            self.w = Nj / n
            self.mu = (R.T @ X) / Nj[:, None]
            for j in range(self.k):
                dif = X - self.mu[j]
                S = (R[:, j][:, None] * dif).T @ dif / Nj[j]
                self.cov[j] = self._ridge(S)
            if abs(ll - prev) < self.tol * max(abs(ll), 1.0):
                break
            prev = ll
        self.ll_ = ll
        self.n_iter_ = it + 1
        return self

    def n_params(self, d):
        return self.k - 1 + self.k * d + self.k * d * (d + 1) // 2

    def bic(self, X):
        n, d = X.shape
        return float(-2.0 * n * self.score(X).mean()
                     + self.n_params(d) * np.log(n))

    # ---- scoring ------------------------------------------------------- #
    def score(self, X):
        """Per-row log density (n,)."""
        X = np.asarray(X, dtype=np.float64)
        lc = self._log_comp(X) + np.log(self.w)[None, :]
        m = lc.max(axis=1, keepdims=True)
        return m[:, 0] + np.log(np.exp(lc - m).sum(axis=1))

    # ---- (de)serialization -------------------------------------------- #
    def to_arrays(self):
        return {'gmm_k': np.int64(self.k), 'gmm_w': self.w,
                'gmm_mu': self.mu, 'gmm_cov': self.cov,
                'gmm_reg': np.float64(self.reg)}

    @classmethod
    def from_arrays(cls, z):
        g = cls(int(z['gmm_k']), reg=float(z['gmm_reg']))
        g.w = np.asarray(z['gmm_w'], dtype=np.float64)
        g.mu = np.asarray(z['gmm_mu'], dtype=np.float64)
        g.cov = np.asarray(z['gmm_cov'], dtype=np.float64)
        return g


def fit_bic(X, kmax=8, seed=0, reg=1e-6):
    """Fit k = 1..kmax (capped so every component keeps >= d+2 rows) and
    return (best GMM by BIC, per-k BIC table)."""
    n, d = X.shape
    kcap = max(1, min(int(kmax), n // (d + 2)))
    table = []
    best = None
    for k in range(1, kcap + 1):
        g = GMM(k, seed=seed, reg=reg).fit(X)
        b = g.bic(X)
        table.append({'k': k, 'bic': b, 'll_per_row': g.ll_,
                      'n_iter': g.n_iter_})
        if best is None or b < best[0]:
            best = (b, g)
    return best[1], table
