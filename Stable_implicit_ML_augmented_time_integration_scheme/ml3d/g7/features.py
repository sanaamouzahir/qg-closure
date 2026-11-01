"""ml3d/g7/features.py -- the inputs of the 3-D N_2 (pass-correction net), EXACT port of the 1-D v3 features
(HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/features.py at the training commit a6643741, function pass_channels,
lines 32-44; the later commits dae72da6 / e26e4d3e only add ledger charges, no numerics -- `git diff a6643741 e26e4d3e`).
Spec: experiments/S5_3d/spec/NN2_3d_g7port_spec.md (v3) and Sanaa's rulings of 27 Oct (PLAN.md).  Built identically at training time (ml3d/g7/train.py) and inside
the 3-D scheme (integrators/scheme/rhem3.py, rules '1d', a pass net whose manifest says features_version FEATURES_VERSION).

1-D (one field, n cells): 9 channels  dup/sd, dup_prev/sd, (u-un)/su, kappa/max, |vel|/max, 4 constant channels
  sd = max|dup|, su = max|u - u_n|, q = max(rate, 1e-3), TARGET scale s = q sd
  constants log10 h, log10(4 h max kappa / dx^2 + 1e-300), log10(vmax h / dx + 1e-12), log10 q, standardised by the
  manifest consts (mu, sd), else divided by (3, 5, 3, 3)
3-D port (5 conserved fields, N^3 cells):
  DIMENSIONAL CHANGE (declared): every field channel and every scale exists once PER FIELD (5 fields: rho, rho u, rho v,
     rho w, E), the max taken over the three axes; the 4 constants are the same 4, still broadcast as constant channels;
     4 h max kappa / dx^2 becomes sum_d 4 h max kappa / dx_d^2 (the 3-D Laplacian bound; equal to the 1-D term when the
     two other spacings are infinite -- test (b) checks it bit for bit).
  RULED (velocity, spec 2.): the 1-D |vel| channel becomes three channels a_i = |v_i| + c, c = sqrt(gamma p / rho)
     (i = x, y, z), each normalised as 1-D normalises |vel|: a_i / (max a_i + 1e-300); the Courant constant uses
     h max_cells sum_i a_i / dx_i (the 3-D CFL; equal to vmax h / dx when only the x-axis has a finite spacing).
  -> 23 channels = 5 + 5 + 5 + 1 + 3 + 4, in that order (N2_CHANNELS).
xp: numpy (training, records) or jax.numpy (the scheme on the GPU), from the array type."""
import numpy as np

FEATURES_VERSION = 'A-N.2-g7port-3d'
FIELDS = ('rho', 'rho_u', 'rho_v', 'rho_w', 'E')
N2_CHANNELS = (['dup/sd[%s]' % f for f in FIELDS] + ['dup_prev/sd[%s]' % f for f in FIELDS]
               + ['(u-un)/su[%s]' % f for f in FIELDS] + ['kappa/max']
               + ['a_%s/max' % a for a in 'xyz'] + ['log10 h (std)', 'log10 sigma dt (std)', 'log10 C (std)',
                                                    'log10 q (std)'])
NCONST = 4
FIXED_DIV = (3.0, 5.0, 3.0, 3.0)        # 1-D features.py:41 (no manifest yet)
AX = (1, 2, 3)


def xp_of(a):
    m = type(a).__module__
    if m.startswith('jax') or m.startswith('jaxlib'):
        import jax.numpy as jnp
        return jnp
    return np


def _b(s):
    """(5,) -> (5, 1, 1, 1)"""
    return s[:, None, None, None]


def axis_speeds(u, gamma, xp=None):
    """RULED velocity channel: (3, N, N, N) a_i = |v_i| + c, c = sqrt(gamma p / rho) (the largest Euler-flux eigenvalue
    along axis i); the same formula as ml3d/nn12.axis_speeds"""
    xp = xp or xp_of(u)
    rho = u[0]
    v = u[1:4] / rho
    p = (gamma - 1.0) * (u[4] - 0.5 * rho * xp.sum(v * v, axis=0))
    c = xp.sqrt(xp.maximum(gamma * p / rho, 0.0))
    return xp.abs(v) + c


def raw_consts(h, kmax, vel, dx, q, xp=np):
    """the 4 unstandardised constants (1-D features.py:40 and train.py:80, the same formula in both places there):
    log10 h, log10(sum_d 4 h kmax / dx_d^2 + 1e-300), log10(h max_cells sum_i a_i / dx_i + 1e-12), log10 q.
    The sums are written term by term so that infinite y, z spacings add exact zeros (the 1-D reduction of test (b))."""
    sig = 0.0
    for d in dx:
        sig = sig + 4.0 * h * kmax / float(d) ** 2
    cfl = 0.0
    for i, d in enumerate(dx):
        cfl = cfl + vel[i] * h / float(d)
    C = xp.max(cfl)
    return xp.stack([xp.asarray(np.log10(h)), xp.log10(sig + 1e-300), xp.log10(C + 1e-12), xp.asarray(np.log10(q))])   # np.log10 as 1-D


def pass_channels(dup, dup_prev, u, un, kappa, gamma, h, dx, consts=None, rate=1.0, xp=None):
    """N_2 inputs: (23, N, N, N) array and the target scale s (5,).
    dup: the Picard increment Phi(u^(k)) - u^(k) (5, N, N, N); dup_prev: the previous one (None on the first pass); u: the
    iterate; un: u_n; kappa: the diffusivity of L at the iterate (N, N, N); gamma: the gas's ratio of specific heats (the
    acoustic speed of the velocity channel); h; dx: the 3 spacings; consts = (mu, sd) of the four constants; rate = q."""
    xp = xp or xp_of(u)
    sd = xp.maximum(xp.max(xp.abs(dup), axis=AX), 1e-300)
    su = xp.maximum(xp.max(xp.abs(u - un), axis=AX), 1e-300)
    q = max(float(rate), 1e-3)
    s = q * sd
    vel = axis_speeds(u, gamma, xp)
    vmax = xp.max(xp.abs(vel), axis=AX)
    v = xp.abs(vel) / _b(vmax + 1e-300)
    kmax = xp.max(kappa)
    c = raw_consts(float(h), kmax, vel, dx, q, xp)
    c = (c - xp.asarray(consts[0])) / xp.asarray(consts[1]) if consts is not None else c / xp.asarray(FIXED_DIV)
    dp = xp.zeros_like(dup) if dup_prev is None else dup_prev / _b(sd)
    one = xp.ones(u.shape[1:], dtype=u.dtype)
    ch = xp.concatenate([dup / _b(sd), dp, (u - un) / _b(su), (kappa / (kmax + 1e-300))[None], v,
                         xp.stack([one * c[0], one * c[1], one * c[2], one * c[3]])], axis=0)
    return ch, s


def target(ustar, u, dup, s, xp=None):
    """1-D train.py:68: y = (u* - u^(k) - dup) / s, per field"""
    xp = xp or xp_of(u)
    return (ustar - u - dup) / _b(xp.asarray(s))


# ------------------------------------------------------------------------------------------------ arm B inputs (n2rt)
# 3-D NN2 retrain (spec experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1, item 4, arm B): the 23 channels above, then 12
# NEW channels (the supervisor's three named inputs; their exact form is the coder's, LOG of nn2_retrain_3d, decision D2):
#   D_prev/sd[f]       the previous APPLIED update D_(k-1) = d_(k-1) + c_(k-1), divided by the same per-field sd as dup
#                      (0 at pass 0, as dup_prev; 0 where it is not known, see D_known)
#   D_prev known       1 where D_(k-1) is known exactly (pass 0: no previous update, defined 0; a no-net run: D = d; a new
#                      record: stored by the recorder); 0 only for the earlier in-loop records whose previous net
#                      correction was not stored (their D_prev channel is 0, never a stand-in value: L010).  1 at run time.
#   ratio[f] (std)     log10(sd_f / su_f) = log10(max|d_k| / max|u_k - u_n|) per field: the scale information the per-field
#                      normalisation removes, standardised by the (mu, sd) of the trained population (manifest aux_consts)
#   pass k / 20        the progress channel (20 = the deepest pass the new data records), clipped at 1 (passes 21-59)
# The 23 channels are built by pass_channels unchanged (the extended net's first 23 inputs are the parent's inputs).
FEATURES_VERSION_X = 'A-N.2-g7port-3d+x1'
X_CHANNELS = (['D_prev/sd[%s]' % f for f in FIELDS] + ['D_prev known'] + ['log10(sd/su)[%s] (std)' % f for f in FIELDS]
              + ['pass k / %d' % 20])
N2X_CHANNELS = N2_CHANNELS + X_CHANNELS
NX = len(X_CHANNELS)                    # 12
PROGRESS_K = 20.0


def raw_ratios(dup, u, un, xp=None):
    """(5,) log10(max|dup| / max|u - u_n|) per field, both floored at 1e-300 (the floors of pass_channels)"""
    xp = xp or xp_of(u)
    sd = xp.maximum(xp.max(xp.abs(dup), axis=AX), 1e-300)
    su = xp.maximum(xp.max(xp.abs(u - un), axis=AX), 1e-300)
    return xp.log10(sd) - xp.log10(su)


def extra_channels(dup, D_prev, D_known, u, un, k, aux=None, xp=None):
    """the 12 arm-B channels (12, N, N, N).  D_prev: D_(k-1) or None (pass 0, or unknown); D_known: bool; k: the pass index;
    aux = (mu, sd) of the 5 raw ratios (None: raw values / 3, tests only)"""
    xp = xp or xp_of(u)
    sd = xp.maximum(xp.max(xp.abs(dup), axis=AX), 1e-300)
    known = bool(D_known)
    Dp = xp.zeros_like(dup) if (D_prev is None or not known) else D_prev / _b(sd)
    one = xp.ones(u.shape[1:], dtype=u.dtype)
    r = raw_ratios(dup, u, un, xp)
    r = (r - xp.asarray(aux[0])) / xp.asarray(aux[1]) if aux is not None else r / 3.0
    return xp.concatenate([Dp, (one * (1.0 if known else 0.0))[None], _b(r) * one[None],
                           (one * min(float(k) / PROGRESS_K, 1.0))[None]], axis=0)     # clipped at 1: k > 20 is untrained


def pass_channels_x(dup, dup_prev, u, un, kappa, gamma, h, dx, consts=None, rate=1.0, D_prev=None, D_known=True, k=0,
                    aux=None, xp=None):
    """arm B inputs: (35, N, N, N) = pass_channels (23, unchanged) + extra_channels (12); and the target scale s (5,)"""
    xp = xp or xp_of(u)
    ch, s = pass_channels(dup, dup_prev, u, un, kappa, gamma, h, dx, consts=consts, rate=rate, xp=xp)
    return xp.concatenate([ch, extra_channels(dup, D_prev, D_known, u, un, k, aux, xp)], axis=0), s
