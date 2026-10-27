"""ml3d/nn12.py -- the inputs, scales, targets and loss weights of the two 3-D nets of the 26 Oct job (orders
ORDERS_3D_NN1_NN2_JOB_20261026; plans PLAN_3D_NN1_20261026 / PLAN_3D_NN2_20261026).  ONE code path: the data writer, the
trainer and the scheme (integrators/scheme/rhem3.py, rules 'g7') all call these functions.

State layout u (5, N, N, N) = (rho, rho u, rho v, rho w, E).  xp = numpy or jax.numpy (from the array type).

NN1 (learned starting iterate, Step 1): u^0 = u_R + s * g(x, c)
  u_R = the rational predictor (one E^-1 action, the base scheme's own start), u_Q = the quintic (free).
  s (5,) = per-field RMS of (u_n - u_{n-1}) over the cells, floored at 1e-3 x the largest weighted field scale / the
           field's weight (so a field at rest, e.g. momentum of a heater, cannot blow its targets up), and at 1e-30.
  37 channels, each / s per field unless stated:
     (u_R - u_n), (u_Q - u_R), (u_n - u_{n-1}), (u_{n-1} - u_{n-2}), h f_n, h (f_n - f_{n-1}), h (f_{n-1} - f_{n-2})  (35)
     log10(h kappa sum_d 4/dx_d^2 + 1e-12) / 5  (local conduction number)                                          (1)
     h (|v| + c) / min dx  (local acoustic number)                                                                    (1)
  4 constants (FiLM): log10 CFL_max, log10 x_max, log10(|u_Q - u_R|_w / |u_n - u_{n-1}|_w), crate_p; standardised by
     the manifest's consts (mu, sd).  Excluded (plan section 2.2): Ndot / Jf / f_t (higher derivatives: their content is in
     u_R), absolute states, position, raw dt, older history; the viscous number (the case context does not expose mu; the
     viscosity is constant per case and acts through f, i.e. through the f-history channels).
  target y = (u* - u_R) / s (float64);  loss = mean log(rho^2), rho = |u^0 - u*|_w / |u_R - u*|_w (the scheme norm).

NN2 (pass correction, Step 2): c_k = s * net(x, c),  D_k = d_k + c_k
  s (5,) = max(q, 1e-3) max|d_k| per field (q = the CAPPED Phi-secant, as 1-D).
  19 channels: d_k / max|d_k| (5), d_{k-1} / max|d_k| (5; 0 on pass 0), (u_k - u_n) / max|u_k - u_n| (5),
     kappa / max kappa (1; kappa = kappa(T) / (rho c_v), the diffusivity that sets L), a_i / a_max, a_i = |v_i| + c,
     i = x, y, z (3; the largest Euler-flux eigenvalue per direction).
  5 constants: log10 h, log10 sigma (h max kappa sum_d 4/dx_d^2), log10 C (h max_cells sum_i a_i / dx_i), log10 q (the
     UNCAPPED secant, floored at 1e-3; declared change vs 1-D, plan 2.3), log10 N.  Standardised by the manifest consts.
     The viscous number of the plan is dropped (mu not exposed by the case context; stated).
  targets: exact  y = (u* - u_k - d_k) / s  = c* / s (the Newton-type correction: d + c* = (I - A)^-1 d linearised)
           ablation y = (x_N - d_k) / s,  x_N = (I - Phi'(u_k))^-1 d_k by GMRES (the linearised Newton increment)
  loss (plan 2.6): per record, the shell-weighted error  sum_s w_s |eta_s|_W^2 / sum_s w_s |c*_s|_W^2 , eta = s (net - y),
     8 radial shells of |k| (3-D FFT), g_s = |c*_s|_W / |e_s|_W (the pass amplification of shell s, e = u - u*), w_s =
     1 / (1 - min(g_s, 0.98)), g_s = 0 where |e_s| <= 1e-3 max_s |e_s|; record weight max(q, 1e-2).
"""
import math

import numpy as np

from .features3d import xp_of, FLOOR, sigma_sum

VERSION = {'NN1': 'nn1-37c4-20261026', 'NN2': 'nn2-19c5-20261026'}
FIELDS = ('rho', 'rho_u', 'rho_v', 'rho_w', 'E')
NN1_CHANNELS = (['(uR-un)/s[%s]' % f for f in FIELDS] + ['(uQ-uR)/s[%s]' % f for f in FIELDS]
                + ['(un-um)/s[%s]' % f for f in FIELDS] + ['(um-uq)/s[%s]' % f for f in FIELDS]
                + ['h fn/s[%s]' % f for f in FIELDS] + ['h(fn-fm)/s[%s]' % f for f in FIELDS]
                + ['h(fm-fq)/s[%s]' % f for f in FIELDS] + ['log10 conduction number / 5', 'acoustic number'])
NN1_CONSTS = ['log10 CFL_max', 'log10 x_max', 'log10 |uQ-uR|_w/|un-um|_w', 'crate_p']
NN2_CHANNELS = (['d/sd[%s]' % f for f in FIELDS] + ['d_prev/sd[%s]' % f for f in FIELDS]
                + ['(u-un)/su[%s]' % f for f in FIELDS] + ['kappa/max', 'a_x/a_max', 'a_y/a_max', 'a_z/a_max'])
NN2_CONSTS = ['log10 h', 'log10 sigma', 'log10 C', 'log10 q (uncapped)', 'log10 N']
NSHELL = 8
GCAP = 0.98
SCALE_FLOOR_REL = 1e-3


def _b(s):
    return s[:, None, None, None]


def wfield(w, shape, xp):
    """the norm weight per field (5,): RMS of w over the cells (w None: ones)"""
    if w is None:
        return xp.ones((shape[0],))
    wb = xp.broadcast_to(xp.asarray(w), shape)
    return xp.sqrt(xp.mean(wb * wb, axis=(1, 2, 3)))


def wnorm(a, w=None, xp=None):
    xp = xp or xp_of(a)
    aw = a if w is None else w * a
    return xp.sqrt(xp.sum(aw * aw))


def standardise(craw, consts, xp):
    craw = xp.asarray(craw)
    if consts is None:
        return craw
    mu, sd = xp.asarray(consts[0]), xp.asarray(consts[1])
    return (craw - mu) / xp.maximum(sd, 1e-12)


# ------------------------------------------------------------------------------------------------ NN1
def nn1_scale(un, um, w, xp=None):
    xp = xp or xp_of(un)
    s = xp.sqrt(xp.mean((un - um) ** 2, axis=(1, 2, 3)))
    wf = wfield(w, un.shape, xp)
    big = xp.max(wf * s)
    return xp.maximum(xp.maximum(s, SCALE_FLOOR_REL * big / xp.maximum(wf, 1e-300)), 1e-30)


def nn1_raw(uR, uQ, uq, um, un, fq, fm, fn, h, kappa, speed, dx, w, crate_p, xp=None):
    """(x (37, N, N, N), craw (4,), s (5,)): the unstandardised NN1 inputs"""
    xp = xp or xp_of(un)
    s = nn1_scale(un, um, w, xp)
    sb = _b(s)
    h = float(h)
    dmin = min(float(d) for d in dx)
    ss = sigma_sum(dx)
    parts = [(uR - un) / sb, (uQ - uR) / sb, (un - um) / sb, (um - uq) / sb, h * fn / sb, h * (fn - fm) / sb,
             h * (fm - fq) / sb]
    cond = xp.log10(h * kappa * ss + 1e-12) / 5.0
    acou = h * speed / dmin
    x = xp.concatenate(parts + [cond[None], acou[None]], axis=0)
    cfl = h * xp.max(speed) / dmin
    xmax = h * xp.max(kappa) * ss
    rq = wnorm(uQ - uR, w, xp) / xp.maximum(wnorm(un - um, w, xp), 1e-300)
    craw = xp.stack([xp.log10(cfl + 1e-12), xp.log10(xmax + 1e-12), xp.log10(rq + 1e-12),
                     xp.asarray(float(crate_p))])
    return x, craw, s


def nn1_channels(uR, uQ, uq, um, un, fq, fm, fn, h, kappa, speed, dx, w, crate_p=1.0, consts=None, xp=None):
    """run time / data writer: (x, c standardised, s)"""
    xp = xp or xp_of(un)
    x, craw, s = nn1_raw(uR, uQ, uq, um, un, fq, fm, fn, h, kappa, speed, dx, w, crate_p, xp)
    return x, standardise(craw, consts, xp), s


def nn1_target(ustar, uR, s, xp=None):
    xp = xp or xp_of(ustar)
    return (ustar - uR) / _b(s)


# ------------------------------------------------------------------------------------------------ NN2
def axis_speeds(u, gamma, xp=None):
    """(3, N, N, N): a_i = |v_i| + c, c = sqrt(gamma p / rho)"""
    xp = xp or xp_of(u)
    rho = u[0]
    v = u[1:4] / rho
    p = (gamma - 1.0) * (u[4] - 0.5 * rho * xp.sum(v * v, axis=0))
    c = xp.sqrt(xp.maximum(gamma * p / rho, 0.0))
    return xp.abs(v) + c


def nn2_raw(d, d_prev, u, un, kappa, gamma, h, dx, q_in, xp=None):
    """(x (19, ...), craw (5,), s (5,)) unstandardised; q_in = the secant fed to the net (uncapped), s uses min(1, q_in)"""
    xp = xp or xp_of(u)
    sd = xp.maximum(xp.max(xp.abs(d), axis=(1, 2, 3)), FLOOR)
    du = u - un
    su = xp.maximum(xp.max(xp.abs(du), axis=(1, 2, 3)), FLOOR)
    a = axis_speeds(u, gamma, xp)
    amax = xp.maximum(xp.max(a), FLOOR)
    kmax = xp.maximum(xp.max(kappa), FLOOR)
    dp = xp.zeros_like(d) if d_prev is None else d_prev
    x = xp.concatenate([d / _b(sd), dp / _b(sd), du / _b(su), (kappa / kmax)[None], a / amax], axis=0)
    h = float(h)
    q = max(float(q_in), 1e-3)
    qc = min(1.0, q)
    s = qc * sd
    sig = h * kmax * sigma_sum(dx)
    C = h * xp.max(sum(a[i] / float(dx[i]) for i in range(3)))
    N = float(u.shape[-1])
    craw = xp.stack([xp.asarray(math.log10(h)), xp.log10(sig + 1e-300), xp.log10(C + 1e-300),
                     xp.asarray(math.log10(q)), xp.asarray(math.log10(N))])
    return x, craw, s


def nn2_channels(d, d_prev, u, un, kappa, gamma, h, dx, q_in, consts=None, xp=None):
    xp = xp or xp_of(u)
    x, craw, s = nn2_raw(d, d_prev, u, un, kappa, gamma, h, dx, q_in, xp)
    return x, standardise(craw, consts, xp), s


def nn2_target(c, s, xp=None):
    xp = xp or xp_of(c)
    return c / _b(s)


# ------------------------------------------------------------------------------------------------ spectral shells
_SHELL = {}


def shell_index(N):
    """(N, N, N//2+1) int shell of each rfftn mode, and the Parseval multiplicity (1 or 2) of each mode"""
    if N not in _SHELL:
        k = np.fft.fftfreq(N) * N
        kz = np.fft.rfftfreq(N) * N
        KX, KY, KZ = np.meshgrid(k, k, kz, indexing='ij')
        kr = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
        kmax = math.sqrt(3.0) * (N / 2.0)
        sh = np.minimum(NSHELL - 1, np.floor(NSHELL * kr / (kmax + 1e-9))).astype(np.int32)
        mult = np.full(KZ.shape, 2.0)
        mult[..., 0] = 1.0
        if N % 2 == 0:
            mult[..., -1] = 1.0
        _SHELL[N] = (sh, mult)
    return _SHELL[N]


def shell_energy(a, w=None, xp=None):
    """(NSHELL,) sum over fields of |FFT(w a)|^2 per radial shell (Parseval-weighted)"""
    xp = xp or xp_of(a)
    N = int(a.shape[-1])
    sh, mult = shell_index(N)
    aw = a if w is None else xp.broadcast_to(xp.asarray(w), a.shape) * a
    F = xp.fft.rfftn(aw, axes=(1, 2, 3))
    P = xp.sum(xp.abs(F) ** 2, axis=0) * xp.asarray(mult)
    return xp.stack([xp.sum(xp.where(xp.asarray(sh) == s_, P, 0.0)) for s_ in range(NSHELL)])


def shell_weights(e, cstar, w=None):
    """numpy, per record: (w_s (8,), g_s (8,), Ee (8,), Ec (8,)); w_s = 1 / (1 - min(g_s, 0.98))"""
    Ee = np.asarray(shell_energy(np.asarray(e), None if w is None else np.asarray(w), np))
    Ec = np.asarray(shell_energy(np.asarray(cstar), None if w is None else np.asarray(w), np))
    ok = Ee > 1e-6 * max(float(Ee.max()), 1e-300)
    g = np.where(ok, np.sqrt(Ec / np.maximum(Ee, 1e-300)), 0.0)
    ws = 1.0 / (1.0 - np.minimum(g, GCAP))
    return ws, g, Ee, Ec


def eps_amp2(eta, ws, den, w=None, xp=None):
    """the record's shell-weighted error ratio sum_s w_s |eta_s|^2 / den (den = sum_s w_s |c*_s|^2)"""
    xp = xp or xp_of(eta)
    E = shell_energy(eta, w, xp)
    return xp.sum(xp.asarray(ws) * E) / den


def arith_price(meta, n_cells, b_axpy):
    """the 1-D arithmetic rule: (MAC + tanh per cell) x N^3 x b_axpy (b_axpy = seconds per axpy point)"""
    lay = meta.get('layers') or []
    ntanh = sum(int(l[1]) for l in lay[:-1]) if lay else 0
    return (int(meta.get('macs_per_point', 0)) + ntanh) * int(n_cells) * float(b_axpy)
