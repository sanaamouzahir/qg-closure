"""features.py — the inputs of the two nets of this generation, built identically at training time and inside the scheme.

  N_2 (step 2, correction net)  pass_channels(...)   9 channels per cell, features_version 'A-N.2'
  N_3 (step 3, estimator net)   est_features(...)    9 scalars per step, features_version 'E-9'

Scales (A-N.2, DECISIONS 2026-10-21):
  s_d = max|dup|                           input scale of the Picard increment channels
  s   = max(q, 1e-3) * s_d                 TARGET scale: the Newton minus Picard correction is (I - Phi')^-1 Phi' dup, of size
                                           q |dup| (Neumann series), so the net's residual noise is proportional to q
  q   = the contraction rate: the secant estimate on this pass, the last measured rate on pass 0 (floor 1e-3 before any)
The constant channels (log10 h, log10 sigma dt, log10 C, log10 q) are standardised by the training mean / std stored in the
net's manifest (`consts` = (mu, sd)); without a manifest they are divided by fixed factors (training-time call before the
consts exist).
"""
import numpy as np
from ...integrators.sanaa.coefficients import two_step, estimator, E_DEG3_RATIONAL
from ...benchmark import ledger as LG

def _V(kind, n, k=1):
    """cost lane: k length-n vector ops kind[n=n] on the active ledger (current component; counting only; convention of
    ml/features._V)"""
    if k and LG.active() is not None: LG.charge(f'{kind}[n={int(n)}]', int(k))

FEATURES_VERSION = {'N2': 'A-N.2', 'N3': 'E-9'}
_E = np.array(E_DEG3_RATIONAL); _EWom = np.array(estimator(E_DEG3_RATIONAL, two_step(E_DEG3_RATIONAL)))
N2_CHANNELS = ['dup/sd', 'dup_prev/sd', '(u-un)/su', 'kappa/max', '|vel|/max', 'log10 h (std)', 'log10 sigma dt (std)', 'log10 C (std)', 'log10 q (std)']
N3_FEATURES = ['log10 e_bound', 'log10 e_spec/e_bound', 'log10 h', 'log10 x_max', 'log10 x_mean', 'log10 |alpha|_2/(sqrt n |alpha|_inf)', 'log10 band0', 'log10 band1', 'log10 band2']

def _pv(c, x): return sum(ci * x ** i for i, ci in enumerate(c))

def velocity_field(eq, t, n):
    """|a(x, t)| at the cell centres for an equation with a prescribed velocity (F6: eq.a_face), else None (Burgers' velocity is the
    state itself and is already an input through u - u_n)."""
    if hasattr(eq, 'a_face'):
        with LG.atomic('a_face'): af = np.asarray(eq.a_face(t))
        if af.size == n: _V('vop', n); _V('axpy', n); _V('scale', n)     # roll, add, 0.5 *
        return 0.5 * (af + np.roll(af, 1)) if af.size == n else None
    return None

def pass_channels(dup, dup_prev, u, un, kappa, vel, h, dx, consts=None, rate=1.0):
    """N_2 inputs: (9, n) array and the target scale s.
    dup: the Picard increment Phi(u^(k)) - u^(k); dup_prev: the previous one (None on the first pass); u: the iterate; un: u_n;
    kappa: the diffusivity at the iterate; vel: |a(x, t_{n+1})| or None; h, dx; consts = (mu, sd) of the four constants; rate = q."""
    n = u.size; sd = max(float(np.abs(dup).max()), 1e-300); su = max(float(np.abs(u - un).max()), 1e-300)
    q = max(float(rate), 1e-3); s = q * sd
    vmax = 0.0 if vel is None else float(np.abs(vel).max())
    v = np.zeros(n) if vel is None else np.abs(vel) / (vmax + 1e-300)
    c = np.array([np.log10(h), np.log10(4.0 * h * kappa.max() / dx ** 2 + 1e-300), np.log10(vmax * h / dx + 1e-12), np.log10(q)])
    c = (c - np.asarray(consts[0])) / np.asarray(consts[1]) if consts is not None else c / np.array([3.0, 5.0, 3.0, 3.0])
    dp = np.zeros(n) if dup_prev is None else dup_prev / sd
    ch = np.stack([dup / sd, dp, (u - un) / su, kappa / (kappa.max() + 1e-300), v, np.full(n, c[0]), np.full(n, c[1]), np.full(n, c[2]), np.full(n, c[3])])
    # sd (abs, max); su (axpy, abs, max); vel (abs, max; v: abs + scale, or zeros); kappa max x2; dp (scale or zeros);
    # channels (1 axpy, 3 scales); 4 fulls; stack of 9
    _V('axpy', n, 2); _V('scale', n, 4 + (0 if vel is None else 1)); _V('vop', n, 4 + (1 if vel is None else 3) + 2 + (0 if dup_prev is not None else 1) + 4 + 9)
    return ch, s

def spectral_estimate(alpha, h, kappa_mean, dx):
    """frozen-coefficient (mean kappa) sharp estimate in Fourier space: h || (EW_omega/E)(h lambda_k) alpha_k ||, with
    lambda_k = -4 kappa_mean/dx^2 sin^2(k dx/2) the eigenvalues of the periodic conduction operator (two FFTs)."""
    n = alpha.size; k = np.arange(n); lam = -4.0 * kappa_mean / dx ** 2 * np.sin(np.pi * k / n) ** 2
    w = _pv(_EWom, h * lam) / _pv(_E, h * lam)
    # cost (coordinator order): fft + ifft = 2 x fft[n]; k, lam (3 scale + sin, square), h lam twice (2 scale), the two
    # polynomials (one vop + one axpy per coefficient), their ratio, w * F, .real, norm
    LG.charge(f'fft[n={n}]', 2); _V('scale', n, 5); _V('vop', n, 3 + len(_EWom) + len(_E) + 3); _V('axpy', n, len(_EWom) + len(_E)); _V('norm', n)
    return h * np.linalg.norm(np.fft.ifft(w * np.fft.fft(alpha)).real)

def est_features(alpha, h, kappa, dx, ewom=None):
    """N_3 inputs: the 9 scalars (N3_FEATURES), the bound e_b = EW_omega(0) h |alpha| and the spectral estimate e_s.
    alpha: the ALPHA3 combination (= h^5 N^(5)/120 on polynomials); ewom: EW_omega(0) of the member (0.3 for rHEM3)."""
    n = alpha.size; eb = (ewom if ewom is not None else _EWom[0]) * h * np.linalg.norm(alpha) + 1e-300
    es = spectral_estimate(alpha, h, float(np.mean(kappa)), dx) + 1e-300
    ah = np.abs(np.fft.rfft(alpha)) ** 2; tot = ah.sum() + 1e-300; m = ah.size
    # cost: rfft[n]; norm(alpha) x2; mean(kappa); |.|^2 + sum + band sums; kappa max, mean; |alpha| max (2)
    LG.charge(f'rfft[n={n}]'); _V('norm', n, 2); _V('vop', n, 7)
    bands = [ah[:m // 8].sum() / tot, ah[m // 8:m // 4].sum() / tot, ah[m // 4:m // 2].sum() / tot]
    xmax = h * 4.0 * kappa.max() / dx ** 2; xmean = h * 4.0 * kappa.mean() / dx ** 2
    f = np.array([np.log10(eb), np.log10(es / eb), np.log10(h), np.log10(xmax + 1e-12), np.log10(xmean + 1e-12),
                  np.log10(np.linalg.norm(alpha) / (np.sqrt(n) * np.abs(alpha).max() + 1e-300) + 1e-12)] + [np.log10(b + 1e-12) for b in bands])
    return f, eb, es
