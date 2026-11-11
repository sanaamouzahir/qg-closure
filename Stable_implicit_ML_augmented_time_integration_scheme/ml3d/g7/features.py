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
import math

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


def pass_channels(dup, dup_prev, u, un, kappa, gamma, h, dx, consts=None, rate=1.0, xp=None, target_norm=None,
                  extra=None, k=None, piece=None, dt=None):
    """N_2 inputs: (23, N, N, N) array and the target scale s (5,).
    dup: the Picard increment Phi(u^(k)) - u^(k) (5, N, N, N); dup_prev: the previous one (None on the first pass); u: the
    iterate; un: u_n; kappa: the diffusivity of L at the iterate (N, N, N); gamma: the gas's ratio of specific heats (the
    acoustic speed of the velocity channel); h; dx: the 3 spacings; consts = (mu, sd) of the four constants; rate = q."""
    xp = xp or xp_of(u)
    sd = xp.maximum(xp.max(xp.abs(dup), axis=AX), 1e-300)
    su = xp.maximum(xp.max(xp.abs(u - un), axis=AX), 1e-300)
    q = max(float(rate), 1e-3)
    s = q * sd
    if target_norm is not None:                  # NN2 training v2 (additive; None = the line above, bit for bit)
        s = target_scale(target_norm, sd, xp)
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
    if extra is not None:                        # NN2 input ablation (11 Nov; additive: extra None = the line above, bit
        ev = extra_values(extra, k, piece, h, dt, sd, xp)            # for bit): constant channels appended after the 23
        ch = xp.concatenate([ch, ev.astype(u.dtype)[:, None, None, None] * one[None]], axis=0)
    return ch, s


TARGET_NORM_RULES = ('dmax',)


def target_scale(target_norm, sd, xp=None):
    """NN2 training v2 (spec NN2_RETRAIN_V2p1 item 1; additive, used only when a manifest carries 'target_norm'): the
    q-free target scale s = sigma * max|dup| per field.  target_norm = {'rule': 'dmax', 'sigma': [5 floats]} (sigma =
    the per-field rms of (u* - u_k - d_k) / max|d_k| over the TRAINING records, fitted once by the trainer; the net's
    output y is in units of s, so c_k = s * y at run time).  sd = the per-field max|dup| (pass_channels' own sd)."""
    xp = xp or xp_of(sd)
    if not isinstance(target_norm, dict) or target_norm.get('rule') not in TARGET_NORM_RULES:
        raise ValueError('target_norm %r: a dict with rule in %s' % (target_norm, TARGET_NORM_RULES))
    sig = xp.asarray(np.asarray(target_norm['sigma'], dtype=np.float64))
    if sig.shape != (len(FIELDS),):
        raise ValueError('target_norm sigma: %d per-field values, got shape %s' % (len(FIELDS), sig.shape))
    return sig.astype(sd.dtype) * sd


def target(ustar, u, dup, s, xp=None):
    """1-D train.py:68: y = (u* - u^(k) - dup) / s, per field"""
    xp = xp or xp_of(u)
    return (ustar - u - dup) / _b(xp.asarray(s))


# ------------------------------------------------------------------------------------------------ extra inputs (11 Nov)
# NN2 input ablation (default OFF; spec: the net harms half-step pieces, never full steps, concentrated at pass 3).
# Three independent switches, each a block of CONSTANT channels appended AFTER the 23 (channels 0..22 never move):
#   k_mode 'logk'   1 channel   log2(k + 1) / 2                          (k = the pass index the record / run time has)
#   k_mode 'onehot' 4 channels  [k <= 2, k == 3, k == 4, k >= 5] as 0/1
#   piece           2 channels  [1 if a fallback piece else 0, log2(h / dt)] (dt = the macro step; 0 on a full step)
#   dscale          5 channels  log10(max(max|d_f| / max_f' max|d_f'|, 1e-12)) / 3, f = rho, rho u, rho v, rho w, E
# Fixed scalings (no fitted mu / sd: a constant switch over the fit set would otherwise divide by ~1e-12).  ONE builder:
# extra_values serves the trainer (from a record's scalars + sd, n2v2_data.extra_of) and run time (pass_channels(...,
# extra=spec, k=, piece=, dt=)).  A net's manifest carries EXTRA_KEY = the spec and cin = 23 + n_extra; extra_from_meta
# refuses any mismatch (spec not canonical, cin, channel names).
EXTRA_VERSION = 'nn2-extra-inputs-v1'
EXTRA_KEY = 'extra_inputs'
EXTRA_K_MODES = ('logk', 'onehot')
K_ONEHOT = ((0, 2), (3, 3), (4, 4), (5, None))      # inclusive bounds; None = open
DSCALE_FLOOR = 1e-12
FULLSTEP_LOG2_TOL = 1e-9


def _k_names(mode):
    if mode == 'logk':
        return ['log2(k+1)/2']
    return ['k in [%d, %s]' % (a, 'inf' if b is None else b) for a, b in K_ONEHOT]


def extra_spec(k_mode=None, piece=False, dscale=False):
    """the canonical extra-input spec, or None when every switch is off (= the 23-channel net, bit for bit)"""
    if k_mode in ('', 'none', 'off'):
        k_mode = None
    if k_mode is not None and k_mode not in EXTRA_K_MODES:
        raise ValueError('extra inputs: k_mode %r, one of None / %s' % (k_mode, EXTRA_K_MODES))
    if not isinstance(piece, bool) or not isinstance(dscale, bool):
        raise ValueError('extra inputs: piece / dscale are bools, got %r / %r' % (piece, dscale))
    if k_mode is None and not piece and not dscale:
        return None
    names = []
    if k_mode is not None:
        names += _k_names(k_mode)
    if piece:
        names += ['piece flag', 'log2(h/dt)']
    if dscale:
        names += ['log10(max|d|/max_f max|d|)/3[%s]' % f for f in FIELDS]
    tag = 'k=%s|piece=%d|dscale=%d' % (k_mode or 'off', int(piece), int(dscale))
    return dict(version=EXTRA_VERSION, k_mode=k_mode, piece=piece, dscale=dscale, channels=names, n_extra=len(names),
                tag=tag)


def extra_check(spec):
    """a spec read back (a manifest): must equal extra_spec of its own switches, key for key; returns it"""
    if not isinstance(spec, dict) or spec.get('version') != EXTRA_VERSION:
        raise ValueError('extra inputs: spec %r is not a %s spec' % (spec, EXTRA_VERSION))
    want = extra_spec(spec.get('k_mode'), spec.get('piece'), spec.get('dscale'))
    got = {k_: (list(v) if isinstance(v, (list, tuple)) else v) for k_, v in spec.items()}
    if want is None or got != want:
        raise ValueError('extra inputs: spec %r differs from the canonical %r' % (spec, want))
    return want


def extra_from_meta(meta):
    """the spec a net was trained with (None = the 23-channel net); refuses (ValueError) a manifest whose spec, cin or
    channel list do not agree.  The run time and the scorer call this before building any input."""
    sp = meta.get(EXTRA_KEY)
    cin = meta.get('cin')
    base = len(N2_CHANNELS)
    if sp is None:
        if cin is not None and int(cin) != base:
            raise ValueError('net manifest: cin %s but no %s (a 23-channel builder cannot feed it)' % (cin, EXTRA_KEY))
        return None
    spec = extra_check(sp)
    if cin is None or int(cin) != base + spec['n_extra']:
        raise ValueError('net manifest: cin %s != %d + n_extra %d (%s)' % (cin, base, spec['n_extra'], spec['tag']))
    ch = meta.get('channels')
    if ch is not None and list(ch) != list(N2_CHANNELS) + spec['channels']:
        raise ValueError('net manifest: channels %s != the 23 + %s' % (list(ch)[base:], spec['channels']))
    return spec


def extra_values(spec, k, piece, h, dt, sd, xp=None):
    """the (n_extra,) constant values of one pass (float64; xp from sd).  k: the pass index; piece: True on a fallback
    piece, False on a full step; h: the step size of the map being iterated; dt: the macro step (a full step has
    h == dt: refused otherwise, and a piece needs h < dt); sd: the per-field max|d_k| (pass_channels' own sd)."""
    xp = xp or xp_of(sd)
    spec = extra_check(spec)
    out = []
    if spec['k_mode'] is not None:
        if k is None or int(k) != k or int(k) < 0:
            raise ValueError('extra inputs %s: k = %r (a pass index >= 0 is required)' % (spec['tag'], k))
        k = int(k)
        if spec['k_mode'] == 'logk':
            out.append(np.asarray([np.log2(k + 1.0) / 2.0]))
        else:
            out.append(np.asarray([1.0 if (k >= a and (b is None or k <= b)) else 0.0 for a, b in K_ONEHOT]))
    if spec['piece']:
        if piece is None or dt is None:
            raise ValueError('extra inputs %s: piece = %r, dt = %r (both required)' % (spec['tag'], piece, dt))
        r = float(h) / float(dt)
        if not (math.isfinite(r) and r > 0):
            raise ValueError('extra inputs %s: h / dt = %r' % (spec['tag'], r))
        lr = float(np.log2(r))
        if not bool(piece) and abs(lr) > FULLSTEP_LOG2_TOL:
            raise ValueError('extra inputs %s: a full step with h / dt = %r (h %r, dt %r)' % (spec['tag'], r, h, dt))
        if bool(piece) and not r < 1.0:
            raise ValueError('extra inputs %s: a piece with h / dt = %r >= 1' % (spec['tag'], r))
        out.append(np.asarray([1.0 if piece else 0.0, lr if piece else 0.0]))
    parts = [xp.asarray(o, dtype=np.float64) for o in out]
    if spec['dscale']:
        s = xp.asarray(sd).astype(np.float64)
        if s.shape != (len(FIELDS),):
            raise ValueError('extra inputs %s: sd shape %s' % (spec['tag'], s.shape))
        parts.append(xp.log10(xp.maximum(s / xp.max(s), DSCALE_FLOOR)) / 3.0)
    return xp.concatenate(parts)
