"""ml3d/features3d.py -- the inputs of the 3-D nets, built identically at training time and inside the 3-D scheme
(integrators/scheme/rhem3.py).  3-D port of HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/features.py (N_2, N_3) and of
HOI ml/features.py pred_channels3 / quintic_u / hermite_u (the Step-1 predictor).  ONE code path: the writer, the trainers
and the scheme all call these functions (single source).

State layout: u has shape (5, N, N, N) = (rho, rho u, rho v, rho w, E) (JAX-Fluids order); kappa and speed are (N, N, N).
Every "max |.|" scale of the 1-D code becomes PER FIELD (shape (5,)), taken over the three spatial axes.  Fields that are
identically zero get the 1-D floor 1e-300 (their channels are then 0).

  N_2 (pass-correction net)  pass_scales + pass_channels   17 field channels + 4 constants (FiLM), version 'A-N.2-3d'
  N_3 (estimator net)        est_features                   9 scalars (N3_FEATURES of 1-D),        version 'E-9-3d'
  P_1 (Step-1 predictor)     pred_scales + pred_channels3   32 field channels + 7 constants (FiLM), version 'P3-10-3d'

Definitions carried over from 1-D (same formulas, 3-D generalisation in brackets):
  s_d = max|dup| [per field]; s_u = max|u - u_n| [per field]; q = max(rate, 1e-3); target scale s = q s_d [per field]
  constants  log10 h, log10 sigma dt = log10(h max kappa sum_d 4/dx_d^2) [1-D: 4 h max kappa / dx^2],
             log10 C = log10(h max speed / min_d dx_d + 1e-12) [1-D: |a| h / dx], log10 q;
             standardised by the manifest's consts = (mu, sd), else divided by (3, 5, 3, 3) (as 1-D)
  est: e_bound = ewom h |alpha|_w ; e_spec = h |F^-1[(EW_om/E)(h lambda_k) alpha_k]|_w with the filter on the ENERGY field
       only (L acts through the energy row) and the constant EW_om(0)/E(0) on the other fields;
       lambda_k = -kappa_mean sum_d (4/dx_d^2) sin^2(k_d dx_d / 2); bands = shares of |alpha_k|^2 (weighted, summed over the
       fields) in the spherical shells |k| < m/8, m/8 <= |k| < m/4, m/4 <= |k| < m/2 with m = N_last//2 + 1 (the 1-D rfft size).
  1-D QUIRK KEPT (one-to-one): the 1-D v3 spectral_estimate uses the rHEM2(E3) pair E = [1, -11/16, 5/24, -1/32],
       EW_om = [7/48], while e_bound uses ewom = 0.3 (rHEM3).  poly='as_1d' (default) keeps it; poly='q23' uses the
       rHEM3 pair E = [1, -3/5, 3/20, -1/60], EW_om = [0.3].  A decision for Sanaa (flagged in ml3d/README.md).
Norms: |a|_w = sqrt(sum (w a)^2) with the run's fixed field weights w (prob.w; None = unweighted, the 1-D case).
Counting: these builders charge nothing themselves; the scheme times each whole build and prices it as ONE ledger key
feat[<builder name>] (as the 1-D v3 estimator site does), so nothing is double-priced.
xp: numpy (laptop, writer) or jax.numpy (scheme on the GPU); every function is written with xp operations only, so it is
jit-able with xp = jnp (scalars h, rate, dx are then traced or static floats)."""
import math

import numpy as np

FEATURES_VERSION = {'N2': 'A-N.2-3d', 'N3': 'E-9-3d', 'P1': 'P3-10-3d'}
FIELDS = ('rho', 'rho_u', 'rho_v', 'rho_w', 'E')
ENERGY = 4
N2_CHANNELS = (['dup/sd[%s]' % f for f in FIELDS] + ['dup_prev/sd[%s]' % f for f in FIELDS]
               + ['(u-un)/su[%s]' % f for f in FIELDS] + ['kappa/max', 'speed/max'])
N2_CONSTS = ['log10 h (std)', 'log10 sigma dt (std)', 'log10 C (std)', 'log10 q (std)']
N3_FEATURES = ['log10 e_bound', 'log10 e_spec/e_bound', 'log10 h', 'log10 x_max', 'log10 x_mean',
               'log10 |alpha|_2/(sqrt n |alpha|_inf)', 'log10 band0', 'log10 band1', 'log10 band2']
P1_CHANNELS = (['(uq-un)/s[%s]' % f for f in FIELDS] + ['(um-un)/s[%s]' % f for f in FIELDS]
               + ['h fq/s[%s]' % f for f in FIELDS] + ['h fm/s[%s]' % f for f in FIELDS]
               + ['h fn/s[%s]' % f for f in FIELDS] + ['(uQ-uH)/sQ[%s]' % f for f in FIELDS] + ['kappa/max', 'speed/max'])
P1_CONSTS = ['log10 h / 3', 'log10 x_max / 5'] + ['log10(sQ/s)[%s] / 5' % f for f in FIELDS]
N2_FIXED_DIV = (3.0, 5.0, 3.0, 3.0)        # 1-D pass_channels: constants divided by these without a manifest
FLOOR = 1e-300

# polynomials (ascending powers of x = h lambda)
E3 = (1.0, -11.0 / 16.0, 5.0 / 24.0, -1.0 / 32.0)          # rHEM2(E3) denominator (1-D E_DEG3_RATIONAL)
EWOM3 = (7.0 / 48.0,)                                      # its EW_omega (1-D estimator(E_DEG3_RATIONAL, ...))
EQ23 = (1.0, -3.0 / 5.0, 3.0 / 20.0, -1.0 / 60.0)          # rHEM3 Pade(2,3) denominator (1-D HEM3['E'])
EWOMQ23 = (0.3,)                                           # rHEM3 EW_omega (1-D HEM3['EWom'])
SPEC_POLYS = {'as_1d': (E3, EWOM3), 'q23': (EQ23, EWOMQ23)}
EWOM_RHEM3 = 0.3
QUINTIC_W = (10.0, 3.0, 9.0, 18.0, -18.0, 9.0)             # on (u_{n-2}, h f_{n-2}, u_{n-1}, h f_{n-1}, u_n, h f_n)


def xp_of(a):
    """numpy or jax.numpy, from the array type (no jax import unless the array is a jax array)"""
    m = type(a).__module__
    if m.startswith('jax') or m.startswith('jaxlib'):
        import jax.numpy as jnp
        return jnp
    return np


def _pv(c, x):
    out = 0.0 * x + c[-1]
    for ci in reversed(c[:-1]):
        out = out * x + ci
    return out


def _fmax(a, xp):
    """per-field max |a| over the spatial axes: (5,), floored at 1e-300"""
    return xp.maximum(xp.max(xp.abs(a), axis=(1, 2, 3)), FLOOR)


def _b(s):
    """(5,) -> (5, 1, 1, 1) for broadcasting against a state"""
    return s[:, None, None, None]


def wnorm(a, w=None, xp=np):
    """|a|_w = sqrt(sum (w a)^2) (w None: plain 2-norm, the 1-D norm)"""
    aw = a if w is None else w * a
    return xp.sqrt(xp.sum(aw * aw))


def sigma_sum(dx):
    """sum_d 4 / dx_d^2 (1-D: 4 / dx^2)"""
    return sum(4.0 / float(d) ** 2 for d in dx)


# ------------------------------------------------------------------------------------------------ N_2
def pass_scales(dup, u, un, kappa, speed, h, dx, rate=1.0, xp=None):
    """the full-field scales of one pass (needed again when the net is trained on crops, so the writer stores them):
    sd (5,), su (5,), kmax, vmax, q, craw (4,) = the raw (unstandardised) constants."""
    xp = xp or xp_of(u)
    sd = _fmax(dup, xp)
    su = _fmax(u - un, xp)
    q = max(float(rate), 1e-3) if not hasattr(rate, 'shape') else xp.maximum(rate, 1e-3)
    kmax = xp.max(kappa)
    vmax = 0.0 * kmax if speed is None else xp.max(xp.abs(speed))
    craw = xp.stack([xp.log10(0.0 * kmax + h), xp.log10(h * kmax * sigma_sum(dx) + FLOOR),
                     xp.log10(vmax * h / min(float(d) for d in dx) + 1e-12), xp.log10(0.0 * kmax + q)])
    return dict(sd=sd, su=su, kmax=kmax, vmax=vmax, q=q, craw=craw)


def standardise_consts(craw, consts=None, xp=np):
    """(c - mu) / sd with the manifest's consts, else c / N2_FIXED_DIV (the 1-D rule)"""
    if consts is not None:
        return (craw - xp.asarray(consts[0])) / xp.asarray(consts[1])
    return craw / xp.asarray(N2_FIXED_DIV[:craw.shape[0]])


def pass_channels(dup, dup_prev, u, un, kappa, speed, h, dx, consts=None, rate=1.0, xp=None, scales=None):
    """N_2 inputs (1-D pass_channels, 3-D, per field).
    dup: Picard increment Phi(u^(k)) - u^(k) (5,N,N,N); dup_prev: the previous one (None on pass 0); u: the iterate; un: u_n;
    kappa: the diffusivity field of L at the iterate (N,N,N); speed: |u| + c (N,N,N) or None; h; dx: 3 spacings;
    consts = (mu, sd) of the 4 constants; rate = q.  scales: the full-field scales (pass_scales) when the arrays are crops.
    Returns (x (17, n1, n2, n3), c (4,), s (5,)): channels, standardised constants (the FiLM input), target scale per field."""
    xp = xp or xp_of(u)
    sc = scales if scales is not None else pass_scales(dup, u, un, kappa, speed, h, dx, rate, xp)
    sd, su = xp.asarray(sc['sd']), xp.asarray(sc['su'])
    kmax, vmax = sc['kmax'], sc['vmax']
    s = sc['q'] * sd
    dp = xp.zeros_like(dup) if dup_prev is None else dup_prev / _b(sd)
    v = xp.zeros_like(kappa) if speed is None else xp.abs(speed) / (vmax + FLOOR)
    x = xp.concatenate([dup / _b(sd), dp, (u - un) / _b(su), (kappa / (kmax + FLOOR))[None], v[None]], axis=0)
    c = standardise_consts(xp.asarray(sc['craw']), consts, xp)
    return x, c, s


def n2_target(ustar, u, dup, s, xp=None):
    """y = (u* - u^(k) - dup) / s, s per field (1-D train.build_n2)"""
    xp = xp or xp_of(u)
    return (ustar - u - dup) / _b(xp.asarray(s))


# ------------------------------------------------------------------------------------------------ N_3
def _kgrid(shape, xp=np):
    """integer wavenumbers of an rfftn over the last three axes of an array with spatial shape `shape` (n1, n2, n3):
    k1, k2 full (fftfreq * n), k3 non-negative (rfftfreq * n3); returns (k1, k2, k3) broadcastable arrays"""
    n1, n2, n3 = shape
    k1 = np.fft.fftfreq(n1) * n1
    k2 = np.fft.fftfreq(n2) * n2
    k3 = np.fft.rfftfreq(n3) * n3
    return (xp.asarray(k1)[:, None, None], xp.asarray(k2)[None, :, None], xp.asarray(k3)[None, None, :])


def spectral_estimate(alpha, h, kappa_mean, dx, w=None, poly='as_1d', xp=None):
    """frozen-mean-kappa sharp estimate in Fourier space (1-D spectral_estimate, 3-D): h |F^-1[W(h lambda_k) alpha_k]|_w
    with W = EW_om/E on the energy field (lambda_k of the periodic 3-D conduction operator) and W = EW_om(0)/E(0) on the other
    fields (L acts only through the energy row).  poly: 'as_1d' (E3 pair, the 1-D quirk) or 'q23'."""
    xp = xp or xp_of(alpha)
    E, EW = SPEC_POLYS[poly]
    shp = alpha.shape[1:]
    k1, k2, k3 = _kgrid(shp, xp)
    lam = -kappa_mean * ((4.0 / float(dx[0]) ** 2) * xp.sin(math.pi * k1 / shp[0]) ** 2
                         + (4.0 / float(dx[1]) ** 2) * xp.sin(math.pi * k2 / shp[1]) ** 2
                         + (4.0 / float(dx[2]) ** 2) * xp.sin(math.pi * k3 / shp[2]) ** 2)
    W = _pv(EW, h * lam) / _pv(E, h * lam)
    W0 = EW[0] / E[0]
    aE = xp.fft.irfftn(W * xp.fft.rfftn(alpha[ENERGY], axes=(0, 1, 2)), s=shp, axes=(0, 1, 2))
    filt = xp.concatenate([W0 * alpha[:ENERGY], aE[None], W0 * alpha[ENERGY + 1:]], axis=0)
    return h * wnorm(filt, w, xp)


def band_shares(alpha, w=None, xp=None):
    """shares of |alpha_k|^2 (weighted, summed over the fields) in the three spherical shells (see module doc)"""
    xp = xp or xp_of(alpha)
    aw = alpha if w is None else w * alpha
    shp = alpha.shape[1:]
    P = xp.sum(xp.abs(xp.fft.rfftn(aw, axes=(1, 2, 3))) ** 2, axis=0)
    k1, k2, k3 = _kgrid(shp, xp)
    km = xp.sqrt(k1 ** 2 + k2 ** 2 + k3 ** 2)
    m = shp[2] // 2 + 1
    tot = xp.sum(P) + FLOOR
    b0 = xp.sum(xp.where(km < m // 8, P, 0.0)) / tot
    b1 = xp.sum(xp.where((km >= m // 8) & (km < m // 4), P, 0.0)) / tot
    b2 = xp.sum(xp.where((km >= m // 4) & (km < m // 2), P, 0.0)) / tot
    return b0, b1, b2


def est_features(alpha, h, kappa, dx, w=None, ewom=None, poly='as_1d', xp=None):
    """N_3 inputs (1-D est_features, 3-D): the 9 scalars N3_FEATURES, the bound e_b = ewom h |alpha|_w and the spectral
    estimate e_s.  alpha: the ALPHA3 combination (5, N, N, N); kappa: the diffusivity field (N, N, N); ewom: EW_om(0) of the
    member (the scheme passes 0.3 for rHEM3; None = the 1-D default 7/48)."""
    xp = xp or xp_of(alpha)
    ew = EWOM3[0] if ewom is None else ewom
    na = wnorm(alpha, w, xp)
    eb = ew * h * na + FLOOR
    es = spectral_estimate(alpha, h, xp.mean(kappa), dx, w, poly, xp) + FLOOR
    b0, b1, b2 = band_shares(alpha, w, xp)
    ssum = sigma_sum(dx)
    xmax = h * xp.max(kappa) * ssum
    xmean = h * xp.mean(kappa) * ssum
    aw = alpha if w is None else w * alpha
    n = int(np.prod(alpha.shape))
    flat = na / (math.sqrt(n) * xp.max(xp.abs(aw)) + FLOOR)
    f = xp.stack([xp.log10(eb), xp.log10(es / eb), xp.log10(0.0 * eb + h), xp.log10(xmax + 1e-12), xp.log10(xmean + 1e-12),
                  xp.log10(flat + 1e-12), xp.log10(b0 + 1e-12), xp.log10(b1 + 1e-12), xp.log10(b2 + 1e-12)])
    return f, eb, es


# ------------------------------------------------------------------------------------------------ P_1 (Step-1 predictor)
def quintic_u(uq, um, un, fq, fm, fn, h):
    """action-free quintic Hermite extrapolation through three levels (1-D ml/features.quintic_u)"""
    W = QUINTIC_W
    return W[0] * uq + W[1] * h * fq + W[2] * um + W[3] * h * fm + W[4] * un + W[5] * h * fn


def hermite_u(un, um, fn, fm, h):
    """cubic Hermite extrapolation through two levels (1-D ml/features.hermite_u)"""
    return 5 * um - 4 * un + h * (2 * fm + 4 * fn)


def pred_scales(uq, um, un, fq, fm, fn, h, kappa, speed, dx, xp=None):
    """full-field scales of the predictor inputs: s (5,) = max|u_n - u_{n-1}|, sQ (5,) = max|u_Q - u_H|, kmax, vmax, xmax, and
    uQ (the quintic, also the base the net corrects)"""
    xp = xp or xp_of(un)
    s = _fmax(un - um, xp)
    uQ = quintic_u(uq, um, un, fq, fm, fn, h)
    uH = hermite_u(un, um, fn, fm, h)
    sQ = _fmax(uQ - uH, xp)
    kmax = xp.max(kappa)
    vmax = 0.0 * kmax if speed is None else xp.max(xp.abs(speed))
    return dict(s=s, sQ=sQ, kmax=kmax, vmax=vmax, xmax=h * kmax * sigma_sum(dx), uQ=uQ, uH=uH)


def pred_channels3(uq, um, un, fq, fm, fn, h, kappa, speed, dx, consts=None, xp=None, scales=None):
    """P_1 inputs (1-D pred_channels3, 3-D, per field): returns (x (32, ...), c (7,), sQ (5,)).
    Field channels: (uq-un)/s, (um-un)/s, h fq/s, h fm/s, h fn/s, (uQ-uH)/sQ (5 each), kappa/max, speed/max;
    constants (1-D: constant channels; 3-D: the FiLM input): log10 h / 3, log10(x_max + 1e-12) / 5, log10(sQ/s) / 5 per field
    (the 1-D fixed divisors); consts = (mu, sd) from a manifest re-standardises them (None: the fixed divisors only, as 1-D).
    Inference: u_P = u_Q + sQ * net (the scheme); target (train): (u_{n+1} - u_Q) / sQ."""
    xp = xp or xp_of(un)
    sc = scales if scales is not None else pred_scales(uq, um, un, fq, fm, fn, h, kappa, speed, dx, xp)
    s, sQ = xp.asarray(sc['s']), xp.asarray(sc['sQ'])
    uQ = sc['uQ'] if 'uQ' in sc else quintic_u(uq, um, un, fq, fm, fn, h)
    uH = sc['uH'] if 'uH' in sc else hermite_u(un, um, fn, fm, h)
    bs, bq = _b(s), _b(sQ)
    v = xp.zeros_like(kappa) if speed is None else xp.abs(speed) / (sc['vmax'] + FLOOR)
    x = xp.concatenate([(uq - un) / bs, (um - un) / bs, h * fq / bs, h * fm / bs, h * fn / bs, (uQ - uH) / bq,
                        (kappa / (sc['kmax'] + FLOOR))[None], v[None]], axis=0)
    c = xp.concatenate([xp.stack([xp.log10(0.0 * sc['kmax'] + h) / 3.0, xp.log10(sc['xmax'] + 1e-12) / 5.0]),
                        xp.log10(sQ / s + FLOOR) / 5.0])
    if consts is not None:
        c = (c - xp.asarray(consts[0])) / xp.asarray(consts[1])
    return x, c, sQ


def p1_target(u1, uQ, sQ, xp=None):
    xp = xp or xp_of(u1)
    return (u1 - uQ) / _b(xp.asarray(sQ))
