"""ml3d/nn1u.py -- THE one input / output / target / loss builder of the 3-D NN1 that predicts the starting iterate u0 ITSELF
(Sanaa 30 Oct; plan experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md section 9; the 1-D counterpart, launched by Sanaa:
HOI ml/nn1_1d_hparam_online/nn1_features.py -- the same definition, per field).  Shared by the data writer
(ml3d/g7/nn1u_data.py), the trainer (ml3d/g7/nn1u_train.py) and the scheme start (ml3d/g7/nn1u_scheme.py): a record, the
value fed at run time and the trainer input are bit-identical (tests).

State u (5, N, N, N) = (rho, rho u, rho v, rho w, E); per-field scalars below are (5,) vectors; xp = numpy or jax.numpy.

Output forms (both are "the net predicts the starting point"; NO predictor field is added to the net output):
  form 'A' (absolute):  u0_f = m_f + sigma_f g_f       m_f = mean_cells u_n[f]
                        sigma0_f = max(RMS_cells(u_n[f] - m_f), 1e-3 |m_f|)
                        sigma_f  = max(sigma0_f, 1e-3 max_f'(w_f' sigma0_f') / w_f, 1e-30)   (the 3-D cross-field floor:
                        a field at rest, e.g. momentum of a heater, has m = 0 and RMS = 0; plan 2.1, declared vs 1-D)
  form 'I' (increment): u0 = u_n + s g                 s = nn12.nn1_scale(u_n, u_{n-1}, w) (the 3-D NN1 scale, per field)
  target y = (u* - m) / sigma  |  (u* - u_n) / s
Input sets (1-D names 'C' and '3D'; every channel / s per field unless stated):
  'R'    (the current 3-D set, needs u_R = one E^-1 action): nn12.nn1_raw exactly (37 channels: (u_R - u_n), (u_Q - u_R),
         (u_n - u_{n-1}), (u_{n-1} - u_{n-2}), h f_n, h (f_n - f_{n-1}), h (f_{n-1} - f_{n-2}), conduction number, acoustic
         number) + its 4 constants (log10 CFL_max, log10 x_max, log10 |u_Q - u_R|_w / |u_n - u_{n-1}|_w, crate_p)
  'free' (no E^-1 action; the 1-D set 'C' per field): (u_Q - u_n), (u_Q - u_H), then the same 25 history channels and the
         2 coefficient channels (37 channels); constants as 'R' with log10(|u_Q - u_H|_w / |u_n - u_{n-1}|_w + 1e-12).
         u_H = features3d.hermite_u (the scheme's own retry start), u_Q = the scheme's quintic (rhem3 kernel 'quintic').
  form 'A' adds 5 channels (u_n - m) / sigma (the absolute state: without it the net cannot emit a level): 42 channels.
  Declared vs plan 9.3: the 'free' set is the 1-D 'C' set per field (u_Q - u_n AND u_Q - u_H, 37 channels), not the
  32-channel proposal of plan 9.3; the brief binds the form to the launched 1-D definition.
Loss / metric (both forms): rho = |u0 - u*|_w / |u_R - u*|_w; per record log(rho^2 + 1e-30); u_R is only the yardstick.
  In the trainer: rho^2 = sum_f SW_f^2 |g_f - y_f|^2 / DEN, SW = scale * w_f / max_f(scale * w_f), DEN = sum_f
  (w_f / max_f(scale * w_f))^2 |u_R - u* |_f^2 (float64; scale-free; ratios exact)."""
import math

import numpy as np

from .features3d import xp_of, sigma_sum, hermite_u
from . import nn12 as N12

VERSION = 'nn1u-20261030'
FORMS = ('A', 'I')
INSETS = ('R', 'free')
ARMS = tuple('%s-%s' % (f, i) for f in FORMS for i in INSETS)       # 'A-R', 'A-free', 'I-R', 'I-free'
FIELDS = N12.FIELDS
SIGMA_REL_FLOOR = 1e-3
LOG_EPS = 1e-30
N_CONST = 4
Q_BANDS = ((0.0, 0.4), (0.4, 1.0), (1.0, math.inf))                  # Sanaa 30 Oct (q = the stored per-step q_geo)
_FREE_FIRST = (['(uQ-un)/s[%s]' % f for f in FIELDS] + ['(uQ-uH)/s[%s]' % f for f in FIELDS])
_HIST = list(N12.NN1_CHANNELS[10:])                                    # the 25 history + 2 coefficient channels
_ABS = ['(un-m)/sigma[%s]' % f for f in FIELDS]


def split_arm(arm):
    f, _, i = str(arm).partition('-')
    if f not in FORMS or i not in INSETS:
        raise ValueError('arm %r: one of %s' % (arm, ARMS))
    return f, i


def needs_uR(arm):
    """True when the run-time inputs need the rational predictor (one E^-1 action every step): input set 'R'"""
    return split_arm(arm)[1] == 'R'


def channel_names(arm):
    form, ins = split_arm(arm)
    ch = (list(N12.NN1_CHANNELS) if ins == 'R' else _FREE_FIRST + _HIST)
    return ch + (_ABS if form == 'A' else [])


def const_names(arm):
    ins = split_arm(arm)[1]
    return list(N12.NN1_CONSTS) if ins == 'R' else ['log10 CFL_max', 'log10 x_max', 'log10 |uQ-uH|_w/|un-um|_w',
                                                     'crate_p']


def n_channels(arm):
    return len(channel_names(arm))


def band_of(q):
    """the q band index of a step's q_geo; None / non-finite -> 0 (the lowest band, counted by the callers; ruling 30 Oct)"""
    if q is None:
        return 0
    q = float(q)
    if not math.isfinite(q):
        return 0
    for i, (a, b) in enumerate(Q_BANDS):
        if a <= q < b:
            return i
    return len(Q_BANDS) - 1


def band_name(i):
    a, b = Q_BANDS[i]
    return 'q[%g,%s)' % (a, 'inf' if math.isinf(b) else '%g' % b)


# ------------------------------------------------------------------------------------------------ units
def _b(s):
    return s[:, None, None, None]


def abs_units(un, w, xp=None):
    """(m (5,), sigma (5,)) of form A (plan 2.1 with the cross-field floor)"""
    xp = xp or xp_of(un)
    m = xp.mean(un, axis=(1, 2, 3))
    rms = xp.sqrt(xp.mean((un - _b(m)) ** 2, axis=(1, 2, 3)))
    s0 = xp.maximum(rms, SIGMA_REL_FLOOR * xp.abs(m))
    wf = N12.wfield(w, un.shape, xp)
    big = xp.max(wf * s0)
    return m, xp.maximum(xp.maximum(s0, SIGMA_REL_FLOOR * big / xp.maximum(wf, 1e-300)), 1e-30)


def units(form, un, um, w, xp=None):
    """(base, scale): A -> (m broadcast (5,1,1,1), sigma (5,)); I -> (u_n, s (5,)).  The ONE output formula's units."""
    xp = xp or xp_of(un)
    if form == 'A':
        m, sig = abs_units(un, w, xp)
        return _b(m), sig
    if form == 'I':
        return un, N12.nn1_scale(un, um, w, xp)
    raise ValueError(form)


def start(form, g, un, um, w, xp=None):
    """u0 = base + scale g: THE output formula (scheme, metrics, tests).  No predictor field enters."""
    xp = xp or xp_of(un)
    base, sc = units(form, un, um, w, xp)
    return base + _b(sc) * g


def target(form, ustar, un, um, w, xp=None):
    xp = xp or xp_of(un)
    base, sc = units(form, un, um, w, xp)
    return (ustar - base) / _b(sc)


# ------------------------------------------------------------------------------------------------ inputs
def raw(arm, uR, uQ, uq, um, un, fq, fm, fn, h, kappa, speed, dx, w, crate_p, xp=None):
    """(x (cin, N, N, N), craw (4,)): the unstandardised inputs.  uR is used ONLY by input set 'R' (None is refused there,
    ignored in 'free': the free builder never touches it -- test: no E^-1 call)."""
    form, ins = split_arm(arm)
    xp = xp or xp_of(un)
    if ins == 'R':
        if uR is None:
            raise ValueError("input set 'R' needs u_R")
        x, craw, _ = N12.nn1_raw(uR, uQ, uq, um, un, fq, fm, fn, h, kappa, speed, dx, w, crate_p, xp)
    else:
        s = N12.nn1_scale(un, um, w, xp)
        sb = _b(s)
        h = float(h)
        dmin = min(float(d) for d in dx)
        ss = sigma_sum(dx)
        uH = hermite_u(un, um, fn, fm, h)
        parts = [(uQ - un) / sb, (uQ - uH) / sb, (un - um) / sb, (um - uq) / sb, h * fn / sb, h * (fn - fm) / sb,
                 h * (fm - fq) / sb]
        cond = xp.log10(h * kappa * ss + 1e-12) / 5.0
        acou = h * speed / dmin
        x = xp.concatenate(parts + [cond[None], acou[None]], axis=0)
        cfl = h * xp.max(speed) / dmin
        xmax = h * xp.max(kappa) * ss
        rq = N12.wnorm(uQ - uH, w, xp) / xp.maximum(N12.wnorm(un - um, w, xp), 1e-300)
        craw = xp.stack([xp.log10(cfl + 1e-12), xp.log10(xmax + 1e-12), xp.log10(rq + 1e-12), xp.asarray(float(crate_p))])
    if form == 'A':
        m, sig = abs_units(un, w, xp)
        x = xp.concatenate([x, (un - _b(m)) / _b(sig)], axis=0)
    return x, craw


def channels(arm, uR, uQ, uq, um, un, fq, fm, fn, h, kappa, speed, dx, w, crate_p, consts=None, xp=None):
    """run time / data writer: (x, c standardised)"""
    xp = xp or xp_of(un)
    x, craw = raw(arm, uR, uQ, uq, um, un, fq, fm, fn, h, kappa, speed, dx, w, crate_p, xp)
    return x, N12.standardise(craw, consts, xp)


# ------------------------------------------------------------------------------------------------ loss / metric
def wfield_const(w, nf=5):
    """w (5,1,1,1) | (5,) | per-field-constant full field -> (5,) float64 (nn12_train._wfield, numpy only)"""
    w = np.asarray(w, np.float64)
    if w.size == nf:
        return w.reshape(nf)
    w2 = w.reshape(nf, -1)
    if np.any(np.ptp(w2, axis=1) != 0):
        raise ValueError('w is not constant per field (shape %s)' % (w.shape,))
    return w2[:, 0].copy()


def loss_parts(form, ustar, uR, un, um, w):
    """numpy float64, one record: (y (5,N,N,N), SW (5,), DEN) with rho^2(g) = sum_f SW_f^2 |g_f - y_f|^2 / DEN exactly equal
    to |u0(g) - u*|_w^2 / |u_R - u*|_w^2 (w constant per field: the trainer's restriction, nn12_train._wfield)"""
    y = np.asarray(target(form, ustar, un, um, w, np), dtype=np.float64)
    _, sc = units(form, un, um, w, np)
    wf = np.ones(5) if w is None else wfield_const(w)
    sw = np.asarray(sc, np.float64) * wf
    mx = float(np.max(np.abs(sw)))
    eR = (np.asarray(uR, np.float64) - np.asarray(ustar, np.float64)).reshape(5, -1)
    den = float(np.sum((wf / mx) ** 2 * np.sum(eR ** 2, axis=1))) if mx > 0 and math.isfinite(mx) else float('nan')
    return y, sw / mx, den


def rho(u0, ustar, uR, w=None, xp=None):
    """|u0 - u*|_w / |u_R - u*|_w; NaN when the denominator is not positive finite (L016: never a silent 0 or inf)"""
    xp = xp or xp_of(u0)
    den = float(N12.wnorm(uR - ustar, w, xp))
    num = float(N12.wnorm(u0 - ustar, w, xp))
    if not (math.isfinite(den) and den > 0 and math.isfinite(num)):
        return float('nan')
    return num / den


def log_rho2(r):
    return math.log(r * r + LOG_EPS) if math.isfinite(r) else float('nan')
