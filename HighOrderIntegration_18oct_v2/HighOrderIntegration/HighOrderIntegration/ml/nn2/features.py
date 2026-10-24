"""ml/nn2/features.py — the NN2 input/target contract shared by the three training variants AND by the scheme at run time
(rhem3's nn2 branch calls runtime_channels below: one source, L009).

Design A (fixed map): the correction is a function of the point only, c = c(u, d(u); equation, h).
    channels (per cell):  d/s | (u - u_n)/m | kappa/kappa_max | |a|/a_max | log10 h | log10(4 h kappa_max/dx^2) | log10 C
    (+ 2 global channels when global_ch: mean(d)/s and mean(u - u_n)/m broadcast to every cell)
Design B (quasi-Newton): A + D_{k-1}/s | (d - d_{k-1} + D_{k-1})/s | has_history (0/1); zeros and flag 0 on a first pass.

Scale:  s = max_i |d_i|  (no rate, no q: the scale must not depend on the path).
Target: y = c*/s with c* = u* - G_hat(u).
Loss:   epsilon^2 per record, epsilon = ||c - c*|| / ||c*|| (weighted MSE, w_r = 1 / sum_i y*_{r,i}^2, train.py).

VELOCITY CHANNEL (|a| and the Courant number): ONE function, `velocity(eq, u, t, convention)`, used by sample.py, inloop.py and
the scheme. Conventions (VELOCITY_CONVENTIONS):
  'transport_speed' (DEFAULT — Sanaa 24 Oct): the true transport speed f'(u) of the equation: Burgers F3/F4 u; the transport
      families (Buckley-Leverett, traffic LWR, cubic flux: equations/reaction_transport._Transport) g phi'(u) from their own
      dphi; F6 the prescribed a(x, t) (a_face averaged to the centres); F5 its diagnostic expansion velocity (ml.features.
      convection_speed); pure conduction / reaction families 0.
  'prescribed_only': a_face where the equation has one (F6), zeros otherwise (the convention of the v3 N_2 features).
Every record set stores its convention (meta + record_fields 'velocity_convention'); train.py refuses mixed sets and writes it into
the model manifest; the scheme reads it from the manifest (KeyError = a model without one: refused)."""
import numpy as np

A_CHANNELS = ('d/s', '(u-un)/m', 'kappa/kmax', '|a|/amax', 'log10 h', 'log10 diffusion number', 'log10 Courant')
B_EXTRA = ('D_prev/s', 'secant/s', 'has_history')
GLOBAL_EXTRA = ('mean d/s', 'mean (u-un)/m')
_EPS = 1e-300
VELOCITY_CONVENTIONS = ('transport_speed', 'prescribed_only')
VELOCITY_DEFAULT = 'transport_speed'          # Sanaa 24 Oct (memory hoi-adopted-conventions-20261024)
_ZERO_FAMILIES = ('F0', 'F1', 'F2', 'F7', 'F9')   # pure conduction / reaction families: no transport

def check_convention(convention):
    if convention not in VELOCITY_CONVENTIONS: raise ValueError(f'velocity_convention={convention!r}: one of {VELOCITY_CONVENTIONS}')
    return convention

def _prescribed(eq, t, n):
    from ..features import _velocity_field                     # production's prescribed-velocity helper (rhem3 v2 path)
    v = _velocity_field(eq, t, n)
    return np.zeros(n) if v is None else np.asarray(v, float)

def velocity(eq, u, t, convention):
    """the velocity field of the |a| / Courant channels at the cell centres (len u.size) under `convention` (no silent fallback:
    a family the convention does not cover raises)"""
    check_convention(convention); u = np.asarray(u, float); n = u.size
    if convention == 'prescribed_only': return _prescribed(eq, t, n)
    from ...equations.reaction_transport import _Transport
    if isinstance(eq, _Transport):
        g = np.asarray(eq.g_face(), float)
        gc = g if g.ndim == 0 else 0.5 * (g + np.roll(g, 1))         # face values averaged to the centres
        return np.asarray(gc * eq.dphi(u), float) * np.ones(n)
    fam = getattr(eq, 'family', None)
    if fam in ('F3', 'F4', 'F5', 'F6'):
        from ..features import convection_speed                    # production: F3/F4 |u|, F6 |a|, F5 expansion velocity
        return np.asarray(convection_speed(eq, u, t), float)
    if fam in _ZERO_FAMILIES or not (hasattr(eq, 'flux_div') or hasattr(eq, 'a_face')): return np.zeros(n)
    raise ValueError(f'velocity: family {fam!r} ({type(eq).__name__}) has transport but no transport_speed rule')

def scale(d): return max(float(np.abs(d).max()), 1e-300)

def channels_A(u, d, un, kappa, a, h, dx, global_ch=False):
    n = u.size; s = scale(d); m = max(float(np.abs(u - un).max()), 1e-300)
    kmax = float(kappa.max()) + _EPS; amax = float(np.abs(a).max())
    C = h * amax / dx
    ch = [d / s, (u - un) / m, kappa / kmax, (np.abs(a) / amax if amax > 0 else np.zeros(n)),
          np.full(n, np.log10(h)), np.full(n, np.log10(4.0 * h * kmax / dx ** 2 + 1e-12)), np.full(n, np.log10(C + 1e-12))]
    if global_ch: ch += [np.full(n, float(np.mean(d)) / s), np.full(n, float(np.mean(u - un)) / m)]
    return np.stack(ch), s

def channels_B(u, d, un, kappa, a, h, dx, D_prev=None, d_prev=None, global_ch=False):
    ch, s = channels_A(u, d, un, kappa, a, h, dx, global_ch)
    n = u.size
    if D_prev is None: extra = [np.zeros(n), np.zeros(n), np.zeros(n)]
    else: extra = [D_prev / s, (d - d_prev + D_prev) / s, np.ones(n)]
    return np.concatenate([ch, np.stack(extra)]), s

def n_channels(design, global_ch=False):
    return len(A_CHANNELS) + (len(B_EXTRA) if design == 'B' else 0) + (len(GLOBAL_EXTRA) if global_ch else 0)

def channel_names(design, global_ch=False):
    return list(A_CHANNELS) + (list(B_EXTRA) if design == 'B' else []) + (list(GLOBAL_EXTRA) if global_ch else [])

def build(rec, design, global_ch=False):
    """(channels, s, y*) for one record of sample.py / inloop.py (fields u, d, un, kappa, a, h, dx, cstar [, D_prev, d_prev])"""
    if design == 'A': ch, s = channels_A(rec['u'], rec['d'], rec['un'], rec['kappa'], rec['a'], float(rec['h']), float(rec['dx']), global_ch)
    else:
        hh = int(rec.get('has_history', 0))
        ch, s = channels_B(rec['u'], rec['d'], rec['un'], rec['kappa'], rec['a'], float(rec['h']), float(rec['dx']),
                           rec.get('D_prev') if hh else None, rec.get('d_prev') if hh else None, global_ch)
    return ch, s, rec['cstar'] / s

def runtime_channels(meta, eq, u, d, un, kappa, t1, h, dx, D_prev=None, d_prev=None):
    """the scheme's call (rhem3 nn2 branch, inside Integrator._feat): channels and s for the model's design / global_ch /
    velocity_convention read from its manifest meta (KeyError on a missing key: never a default at run time)"""
    a = velocity(eq, u, t1, meta['velocity_convention'])
    if meta['design'] == 'A': return channels_A(u, d, un, kappa, a, h, dx, bool(meta['global_ch']))
    return channels_B(u, d, un, kappa, a, h, dx, D_prev, d_prev, bool(meta['global_ch']))

Q_BANDS = ((0.0, 0.1), (0.1, 0.4), (0.4, 0.7), (0.7, 1.01))
def q_band(q):
    for i, (lo, hi) in enumerate(Q_BANDS):
        if lo <= q < hi: return i
    return len(Q_BANDS) - 1
