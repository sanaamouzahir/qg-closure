"""ml/features.py — feature construction shared by training and by the scheme at run time.
NOTE (portability): the current features take the conductivity field kappa = kappa0 u^n; the dimension-agnostic version
(diag L instead of kappa) is the first ML work package of the spec (see specs/). Ported from bench1d/ml/features.py."""
import numpy as np, time
from ..integrators.sanaa.coefficients import two_step, estimator, E_DEG3_RATIONAL

_E = np.array(E_DEG3_RATIONAL); _EWom = np.array(estimator(E_DEG3_RATIONAL, two_step(E_DEG3_RATIONAL)))
def _pv(c, x): return sum(ci * x ** i for i, ci in enumerate(c))

def spectral_estimate(alpha, h, kappa_mean, dx, counters=None):
    """frozen-coefficient (mean kappa) sharp estimate in Fourier space: h * || (EW_omega/E)(h lambda_k) alpha_k ||, with
    lambda_k = -4 kappa_mean/dx^2 sin^2(k dx/2) the eigenvalues of the periodic conduction operator. Two FFTs (~10 n flops)."""
    n = alpha.size; k = np.arange(n); lam = -4.0 * kappa_mean / dx ** 2 * np.sin(np.pi * k / n) ** 2
    x = h * lam; w = _pv(_EWom, x) / _pv(_E, x)
    t0 = time.perf_counter(); ah = np.fft.fft(alpha); iw = np.fft.ifft(w * ah); t1 = time.perf_counter(); out = h * np.linalg.norm(iw.real)
    if counters is not None: counters.nfft += 2; counters.t_fft += t1 - t0     # fft + ifft, length n: counted exactly and timed (R13 follow-up)
    return out

def est_features(alpha, h, kappa, dx, ewom=None, counters=None):
    """9 features for the estimator MLP (all logs base 10 or dimensionless). ewom: the scheme's EW_omega(0) (7/48 for rHEM2, 0.3 for rHEM3)."""
    n = alpha.size; eb = (ewom if ewom is not None else _EWom[0]) * h * np.linalg.norm(alpha) + 1e-300
    es = spectral_estimate(alpha, h, float(np.mean(kappa)), dx, counters=counters) + 1e-300
    t0 = time.perf_counter(); ar = np.fft.rfft(alpha); t1 = time.perf_counter(); ah = np.abs(ar) ** 2; tot = ah.sum() + 1e-300; m = ah.size
    if counters is not None: counters.nrfft += 1; counters.t_fft += t1 - t0    # one real transform, length n: counted and timed
    bands = [ah[:m // 8].sum() / tot, ah[m // 8:m // 4].sum() / tot, ah[m // 4:m // 2].sum() / tot, ah[m // 2:].sum() / tot]
    xmax = h * 4.0 * kappa.max() / dx ** 2; xmean = h * 4.0 * kappa.mean() / dx ** 2
    return np.array([np.log10(eb), np.log10(es / eb), np.log10(h), np.log10(xmax + 1e-12), np.log10(xmean + 1e-12),
                     np.log10(np.linalg.norm(alpha) / (np.sqrt(n) * np.abs(alpha).max() + 1e-300) + 1e-12)] + [np.log10(b + 1e-12) for b in bands[:3]]), eb, es

def pred_channels(un, um, fn, fm, Ndn, h, kappa, dx):
    """7 input channels for the predictor CNN (per-sample scaling s = max |u_n - u_{n-1}|), and the scale."""
    s = max(float(np.abs(un - um).max()), 1e-12); n = un.size
    xmax = h * 4.0 * kappa.max() / dx ** 2
    ch = np.stack([(um - un) / s, h * fn / s, h * fm / s, h * h * Ndn / s, kappa / (kappa.max() + 1e-300),
                   np.full(n, np.log10(h) / 3.0), np.full(n, np.log10(xmax + 1e-12) / 5.0)])
    return ch, s

def hermite_u(un, um, fn, fm, h):
    """cubic Hermite extrapolation of u through (t_{n-1}, u_{n-1}, f_{n-1}), (t_n, u_n, f_n) to t_{n+1}; action-free."""
    return 5 * um - 4 * un + h * (2 * fm + 4 * fn)

def hermite_defect(un, um, fn, fm, upp, h):
    """D = h^2 (p_tt(t_n) - u_tt(t_n)) for the cubic Hermite p: the curvature defect. On smooth solutions
    D = -(h^4/12) u_tttt + O(h^5): the natural O(h^4) scale of the extrapolation error. upp = u_tt(t_n) = J f + f_t (cached)."""
    return 6 * (um - un) + h * (2 * fm + 4 * fn) - h * h * upp

def quartic_u(un, um, fn, fm, upp, h):
    """action-free O(h^5) predictor: the cubic Hermite corrected by its own curvature defect, u_H - 2 D
    (u_{n+1} - u_H = (h^4/6) u_tttt + ... = -2 D + ...)."""
    return hermite_u(un, um, fn, fm, h) - 2.0 * hermite_defect(un, um, fn, fm, upp, h)

def pred_channels2(un, um, fn, fm, upp, Ndn, h, kappa, dx):
    """v2 predictor inputs (10 channels) and the base predictor u_Q with its scale s_E = max |D|.
    The network predicts (u_{n+1} - u_Q)/s_E, which is O(1) uniformly in h (and ~0 on resolved steps)."""
    s = max(float(np.abs(un - um).max()), 1e-300); n = un.size
    D = hermite_defect(un, um, fn, fm, upp, h); sE = max(float(np.abs(D).max()), 1e-300)
    uQ = hermite_u(un, um, fn, fm, h) - 2.0 * D
    xmax = h * 4.0 * kappa.max() / dx ** 2
    ch = np.stack([(um - un) / s, h * fn / s, h * fm / s, h * h * upp / s, h * h * Ndn / s, D / sE, kappa / (kappa.max() + 1e-300),
                   np.full(n, np.log10(h) / 3.0), np.full(n, np.log10(xmax + 1e-12) / 5.0), np.full(n, np.log10(sE / s + 1e-300) / 5.0)])
    return ch, uQ, sE

def load_records(path, umax=50.0, tmax=10.0):
    """load a data pickle; fix kappa = kappa0 u^3 (the record stores u^3), reconstruct u_tt(t_n) = Ndot_n + L f_n when
    the record predates the 'upp' field, and drop records from blown-up runs: |u| > umax, or
    |u_{n+1} - u_n| > tmax * max|u_n - u_{n-1}| (a step that is not a continuation of the history)."""
    import pickle
    from ..equations.conduction import Heater1D, HotSpot1D
    recs = pickle.load(open(path, 'rb')); out = []; probs = {}
    for r in recs:
        r['kappa'] = r.get('kappa0', 1.0) * r['un'] ** 3
        if 'upp' not in r:
            key = (r['kind'], r.get('S'), r.get('A'), r.get('tau'), r.get('width'), r.get('kappa0'))
            if key not in probs:
                kw = {k: r[k] for k in (('S', 'tau', 'width', 'kappa0', 'T') if r['kind'] == 'heater' else ('A', 'width', 'kappa0', 'T'))}
                probs[key] = Heater1D(M=r['un'].size, **kw) if r['kind'] == 'heater' else HotSpot1D(M=r['un'].size, **kw)   # (Burgers records carry 'upp' already)
            L = probs[key].L(r['un']); r['upp'] = r['Ndn0'] + (L @ r['fn'] if isinstance(L, np.ndarray) and L.ndim == 2 else L(r['fn']))
        s = max(float(np.abs(r['un'] - r['um']).max()), 1e-12)
        if not np.all(np.isfinite(r['u1'])) or np.abs(r['u1']).max() > umax or np.abs(r['u1'] - r['un']).max() > tmax * s: continue
        out.append(r)
    print(f"{path}: {len(out)} of {len(recs)} records kept")
    return out

# ---- three-step member (rHEM3): action-free quintic Hermite predictor and its learned residual ----
QUINTIC_W = (10.0, 3.0, 9.0, 18.0, -18.0, 9.0)      # weights on (u_{n-2}, h f_{n-2}, u_{n-1}, h f_{n-1}, u_n, h f_n) -> u(t_{n+1}), exact to degree 5

def quintic_u(uq, um, un, fq, fm, fn, h):
    return QUINTIC_W[0] * uq + QUINTIC_W[1] * h * fq + QUINTIC_W[2] * um + QUINTIC_W[3] * h * fm + QUINTIC_W[4] * un + QUINTIC_W[5] * h * fn

def pred_channels3(uq, um, un, fq, fm, fn, h, kappa, dx):
    """10 channels for the rHEM3 predictor net and the scale s_Q = max|u_Q - u_H| (quintic minus the two-level cubic Hermite:
    O(h^4), the natural scale of the quintic's O(h^6) error up to h^2). Target: (u_{n+1} - u_Q)/s_Q."""
    s = max(float(np.abs(un - um).max()), 1e-300); n = un.size
    uQ = quintic_u(uq, um, un, fq, fm, fn, h); uH = hermite_u(un, um, fn, fm, h); sQ = max(float(np.abs(uQ - uH).max()), 1e-300)
    xmax = h * 4.0 * kappa.max() / dx ** 2
    ch = np.stack([(uq - un) / s, (um - un) / s, h * fq / s, h * fm / s, h * fn / s, (uQ - uH) / sQ, kappa / (kappa.max() + 1e-300),
                   np.full(n, np.log10(h) / 3.0), np.full(n, np.log10(xmax + 1e-12) / 5.0), np.full(n, np.log10(sQ / s + 1e-300) / 5.0)])
    return ch, sQ
