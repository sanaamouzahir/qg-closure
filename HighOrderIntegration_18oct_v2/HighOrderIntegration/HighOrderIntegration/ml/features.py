"""ml/features.py — feature construction shared by training and by the scheme at run time.
NOTE (portability): the current features take the conductivity field kappa = kappa0 u^n; the dimension-agnostic version
(diag L instead of kappa) is the first ML work package of the spec (see specs/). Ported from bench1d/ml/features.py."""
import numpy as np, time
from ..integrators.sanaa.coefficients import two_step, estimator, E_DEG3_RATIONAL
from ..benchmark import ledger as LG

def _V(kind, n, k=1):
    """cost lane: k length-n vector ops kind[n=n] on the active ledger (current component: 'feat' inside Integrator._feat);
    counting only. Convention (Ledger API v1.1): binary vector +/- = axpy, unfolded scalar * vector = scale, norm, any other
    elementwise op / reduction / copy / one n-chunk of a stack = vop; a length-(n/2+1) spectral op counts 1/2."""
    if k and LG.active() is not None: LG.charge(f'{kind}[n={int(n)}]', int(k))

_E = np.array(E_DEG3_RATIONAL); _EWom = np.array(estimator(E_DEG3_RATIONAL, two_step(E_DEG3_RATIONAL)))
def _pv(c, x): return sum(ci * x ** i for i, ci in enumerate(c))

def spectral_estimate(alpha, h, kappa_mean, dx, counters=None):
    """frozen-coefficient (mean kappa) sharp estimate in Fourier space: h * || (EW_omega/E)(h lambda_k) alpha_k ||, with
    lambda_k = -4 kappa_mean/dx^2 sin^2(k dx/2) the eigenvalues of the periodic conduction operator. Two FFTs (~10 n flops)."""
    n = alpha.size; k = np.arange(n); lam = -4.0 * kappa_mean / dx ** 2 * np.sin(np.pi * k / n) ** 2
    x = h * lam; w = _pv(_EWom, x) / _pv(_E, x)
    t0 = time.perf_counter(); ah = np.fft.fft(alpha); iw = np.fft.ifft(w * ah); t1 = time.perf_counter(); out = h * np.linalg.norm(iw.real)
    # cost: fft + ifft; k, lam (3 scale + sin, square), x (scale), the two polynomials (x^i + c_i x^i: one vop + one axpy per
    # coefficient), their ratio, w * ah, .real, norm
    LG.charge(f'fft[n={n}]', 2); _V('scale', n, 4); _V('vop', n, 3 + len(_EWom) + len(_E) + 3); _V('axpy', n, len(_EWom) + len(_E)); _V('norm', n)
    if counters is not None: counters.nfft += 2; counters.t_fft += t1 - t0     # fft + ifft, length n: counted exactly and timed (R13 follow-up)
    return out

def est_features(alpha, h, kappa, dx, ewom=None, counters=None):
    """9 features for the estimator MLP (all logs base 10 or dimensionless). ewom: the scheme's EW_omega(0) (7/48 for rHEM2, 0.3 for rHEM3)."""
    n = alpha.size; eb = (ewom if ewom is not None else _EWom[0]) * h * np.linalg.norm(alpha) + 1e-300
    es = spectral_estimate(alpha, h, float(np.mean(kappa)), dx, counters=counters) + 1e-300
    t0 = time.perf_counter(); ar = np.fft.rfft(alpha); t1 = time.perf_counter(); ah = np.abs(ar) ** 2; tot = ah.sum() + 1e-300; m = ah.size
    # cost: rfft; norm(alpha) x2; mean(kappa); |ar|^2 + sum + band sums (2 half-length = 1 vop, sums 1); kappa max, mean; |alpha| max (2)
    LG.charge(f'rfft[n={n}]'); _V('norm', n, 2); _V('vop', n, 7)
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
    _V('axpy', n, 2); _V('scale', n, 8); _V('vop', n, 4 + 2 + 7)      # s (axpy, abs, max); channels; 2 fulls; stack of 7
    return ch, s

def hermite_u(un, um, fn, fm, h):
    """cubic Hermite extrapolation of u through (t_{n-1}, u_{n-1}, f_{n-1}), (t_n, u_n, f_n) to t_{n+1}; action-free."""
    _V('axpy', un.size, 3); _V('scale', un.size, 2)
    return 5 * um - 4 * un + h * (2 * fm + 4 * fn)

def hermite_defect(un, um, fn, fm, upp, h):
    """D = h^2 (p_tt(t_n) - u_tt(t_n)) for the cubic Hermite p: the curvature defect. On smooth solutions
    D = -(h^4/12) u_tttt + O(h^5): the natural O(h^4) scale of the extrapolation error. upp = u_tt(t_n) = J f + f_t (cached)."""
    _V('axpy', un.size, 4); _V('scale', un.size)
    return 6 * (um - un) + h * (2 * fm + 4 * fn) - h * h * upp

def quartic_u(un, um, fn, fm, upp, h):
    """action-free O(h^5) predictor: the cubic Hermite corrected by its own curvature defect, u_H - 2 D
    (u_{n+1} - u_H = (h^4/6) u_tttt + ... = -2 D + ...)."""
    _V('axpy', un.size)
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
    # s (axpy, abs, max); sE (abs, max); uQ (axpy; hermite_u, hermite_defect charge themselves); channels (1 axpy, 11 scales); kappa max x2; 3 fulls; stack of 10
    _V('axpy', n, 3); _V('scale', n, 11); _V('vop', n, 2 + 2 + 2 + 3 + 10)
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
    _V('axpy', un.size, 5); _V('scale', un.size)
    return QUINTIC_W[0] * uq + QUINTIC_W[1] * h * fq + QUINTIC_W[2] * um + QUINTIC_W[3] * h * fm + QUINTIC_W[4] * un + QUINTIC_W[5] * h * fn

def pred_channels3(uq, um, un, fq, fm, fn, h, kappa, dx):
    """10 channels for the rHEM3 predictor net and the scale s_Q = max|u_Q - u_H| (quintic minus the two-level cubic Hermite:
    O(h^4), the natural scale of the quintic's O(h^6) error up to h^2). Target: (u_{n+1} - u_Q)/s_Q."""
    s = max(float(np.abs(un - um).max()), 1e-300); n = un.size
    uQ = quintic_u(uq, um, un, fq, fm, fn, h); uH = hermite_u(un, um, fn, fm, h); sQ = max(float(np.abs(uQ - uH).max()), 1e-300)
    xmax = h * 4.0 * kappa.max() / dx ** 2
    ch = np.stack([(uq - un) / s, (um - un) / s, h * fq / s, h * fm / s, h * fn / s, (uQ - uH) / sQ, kappa / (kappa.max() + 1e-300),
                   np.full(n, np.log10(h) / 3.0), np.full(n, np.log10(xmax + 1e-12) / 5.0), np.full(n, np.log10(sQ / s + 1e-300) / 5.0)])
    # s (axpy, abs, max); sQ (axpy, abs, max); channels (3 axpy, 10 scales); kappa max x2; 3 fulls; stack of 10
    _V('axpy', n, 5); _V('scale', n, 10); _V('vop', n, 2 + 2 + 2 + 3 + 10)
    return ch, sQ

# ---- regime features (ML round 2, lane ML-1c, arm SANAA5-ML-reg; OFF by default) ----
# Three extra channels for the rHEM3 predictor: the local step numbers C(x) = |a(x)| h / dx (a = the convection speed of the
# family; 0 on F1/F2) and D(x) = kappa(u_n) h / dx^2, and the lagged estimate log10(e_prev / ||u_n||) (a constant channel).
# Transform log10(1 + .) on C and D (both span decades, C = 0 on the conduction families), then (z - mu) / sd with mu, sd
# fitted on the TRAIN split only and stored in the net's meta (reg_mu, reg_sd) and manifest. A non-finite raw value (e_prev
# unknown: first record of a run, or after a redone step) maps to 0 = the train mean. ONE code path for records and run time:
# pred_inputs3 is called by the trainer (record_inputs3), by evaluate/aposteriori and by rhem3.py (the live state); a model
# without meta['features'] == 'reg' gets exactly pred_channels3 (bit-identical to v2).
# e_prev of a record: the predecessor rule is predmetric.annotate (ONE derivation); the channel's VALUE is the estimate the
# arm's stop rule really uses: meta['e_prev_est'] = an estimator model name (the ML-2 estimate of the predecessor record,
# ml_estimate, the arithmetic of rhem3.py) or 'exact' (the predecessor's stored e_sharp).
REG_FEATURES = 'reg'
REG_NAMES = ('log10(1+C)', 'log10(1+D)', 'log10(e_prev/|u_n|)')
REG_SD_FLOOR = 1e-6          # a channel constant on train (e.g. C = 0 on an F1-only net) is centred, never blown up by 1/sd
CONVECTIVE = ('F3', 'F4', 'F5', 'F6')
CONDUCTIVE = ('F0', 'F1', 'F2')

def convection_speed(eq, u, t):
    """the convection speed field at the cell centres of the state u at time t (len u.size): F3/F4 Burgers flux u^2/2 -> u;
    F6 the prescribed a(x,t) (face values averaged to the centres); F5 the diagnostic expansion velocity (faces averaged to
    centres; p0 slot 0; eq.velocity evaluates the conduction term: at run time it is inside the measured feature build,
    Integrator._feat); F0-F2 (pure conduction) 0. Any other family raises (no silent 0)."""
    fam = getattr(eq, 'family', None); u = np.asarray(u)
    if fam in ('F3', 'F4'): _V('vop', u.size); return np.abs(u)
    if fam == 'F6':
        with LG.atomic('a_face'): a = eq.a_face(t)
        _V('vop', u.size, 2); _V('axpy', u.size); _V('scale', u.size); return np.abs(0.5 * (a + np.roll(a, 1)))   # roll, abs
    if fam == 'F5':
        with LG.atomic('cond'): a = eq.velocity(u, t)
        _V('vop', u.size, 3); _V('axpy', u.size); _V('scale', u.size); return np.concatenate([np.abs(0.5 * (a + np.roll(a, 1))), [0.0]])   # roll, abs, concatenate
    if fam in CONDUCTIVE: _V('vop', u.size); return np.zeros(u.size)
    raise ValueError(f'convection_speed: family {fam!r} has no declared convection speed (ML-1c regime features)')

def load_estimator(name):
    """the ML-2 estimator net + meta exactly as rhem3.py builds it (MLP 9-16-16-1, numpy)"""
    from .models import Dense, Net
    from ..paths import model_path
    rng = np.random.default_rng(0); net = Net([Dense(9, 16, rng), Dense(16, 16, rng), Dense(16, 1, rng, act='none')])
    meta = net.load(model_path(name)); return net, meta

def ml_estimate(est, alpha, h, kappa, dx, ewom):
    """the learned estimate of one step, the arithmetic of rhem3.py (est='ml'): e_bound * 10^min(0, net(normalised features))"""
    net, meta = est; feats, eb, es = est_features(alpha, h, kappa, dx, ewom=ewom)
    return float(eb * 10 ** min(0.0, net.forward(((feats - meta['mu']) / meta['sd'])[None, :])[0, 0]))

def reg_raw(un, kappa, speed, e_prev, h, dx):
    """(3, n) raw regime channels (before the train normalisation); e_prev None / NaN / <= 0 -> NaN channel"""
    n = un.size; ep = np.nan if e_prev is None else float(e_prev)
    lE = np.log10(ep / max(float(np.linalg.norm(un)), 1e-300)) if (np.isfinite(ep) and ep > 0) else np.nan
    _V('norm', n); _V('scale', n, 4); _V('vop', n, 6 + 1 + 3)     # norm(un); per regime field abs, 1+, log10 (x2); full; stack of 3
    return np.stack([np.log10(1.0 + np.abs(speed) * h / dx), np.log10(1.0 + np.abs(kappa) * h / dx ** 2), np.full(n, lE)])

def reg_normalise(raw, mu, sd):
    """(raw - mu) / sd per channel; non-finite -> 0 (the train mean). mu = None: raw returned unchanged (fitting pass)."""
    if mu is None: return raw
    z = (raw - np.asarray(mu, dtype=float)[:, None]) / np.asarray(sd, dtype=float)[:, None]
    _V('vop', raw.shape[-1], 4 * raw.shape[0])                  # per channel: - mu, / sd, isfinite, where
    return np.where(np.isfinite(z), z, 0.0)

def fit_reg_norm(raws):
    """mu, sd per regime channel over every finite point of the given (3, n) raw arrays (the TRAIN split only); sd floored"""
    mu, sd = [], []
    for c in range(len(REG_NAMES)):
        v = np.concatenate([np.asarray(r[c]).ravel() for r in raws]); v = v[np.isfinite(v)]
        mu.append(float(v.mean()) if v.size else 0.0); sd.append(max(float(v.std()), REG_SD_FLOOR) if v.size else 1.0)
    return np.array(mu), np.array(sd)

def pred_inputs3(uq, um, un, fq, fm, fn, h, kappa, dx, meta=None, speed=None, e_prev=None):
    """THE predictor inputs of the rHEM3 net, shared by records (trainer, evaluate, aposteriori) and the scheme at run time.
    meta: the net's meta; meta['features'] == 'reg' appends the 3 regime channels (speed = convection_speed(...), e_prev =
    the lagged estimate), normalised by meta['reg_mu'], meta['reg_sd'] (None while fitting: raw channels). Any other meta
    (v2, legacy): exactly pred_channels3. At run time rhem3 wraps the whole build in Integrator._feat (nfeat, t_feat -> w_feat; R13).
    Returns (channels, s_Q) — the caller then selects meta['channels']."""
    ch, sQ = pred_channels3(uq, um, un, fq, fm, fn, h, kappa, dx)
    if meta is None or meta.get('features') != REG_FEATURES: return ch, sQ
    raw = reg_raw(un, kappa, speed if speed is not None else np.zeros(un.size), e_prev, h, dx)
    out = np.concatenate([ch, reg_normalise(raw, meta.get('reg_mu'), meta.get('reg_sd'))]), sQ
    _V('vop', un.size, ch.shape[0] + raw.shape[0])            # concatenate: one n-chunk per channel
    return out

_EQ_CACHE = {}
def _record_equation(kind, kwargs):
    """the equation of a run (family + the setting kwargs of its meta.json), cached: built once per setting"""
    import json
    key = (kind, json.dumps(kwargs, sort_keys=True, default=str))
    if key not in _EQ_CACHE:
        from .training.splits import make_equation
        if len(_EQ_CACHE) > 256: _EQ_CACHE.clear()
        _EQ_CACHE[key] = make_equation(kind, dict(kwargs))
    return _EQ_CACHE[key]

def record_inputs3(r, meta=None, eq=None):
    """pred_inputs3 on a record: speed from the record's equation (eq, or rebuilt from r['_kwargs'] + r['kind']) at the
    record's (u_n, t_n), e_prev = r['e_prev_in'] (datasets.iter_records(e_prev_source=...)). Only the reg path needs eq."""
    reg = meta is not None and meta.get('features') == REG_FEATURES; speed = None
    if reg:
        if eq is None: eq = _record_equation(str(r['kind']), r['_kwargs'])
        speed = convection_speed(eq, r['un'], float(r['t']))
    return pred_inputs3(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h']), r['kappa'], float(r['dx']), meta=meta, speed=speed,
                        e_prev=r.get('e_prev_in', np.nan) if reg else None)

# ---- ML-3 (round 2): the remainder's tangent (J - L) f in Ndot = (J - L) f + f_t (rhem3.py G), net 'ndot3_<tag>' ----
# With L = J_cond(u) at the iterate (L_at='iterate'), (J - L) f is the tangent of the REMAINDER of f in the direction f:
#   F1/F2  0 identically (the source does not depend on u)                       -> mode 'zero': no net, no tangent
#   F3     -[c (D5 f)]_x,  c = D5 u the upwind-5 face velocity (Burgers flux u^2/2)   -> bilinear in (c, f): the net class is exact
#   F4     F3 + sigma f, sigma = r R'(u) the pointwise reaction tangent (an input channel, ~6 MACs/pt)  -> exact as well
#   F6     -[a+ (D5 f) + a- (D5' f)]_x, a = A sin(x) e^{-nu t} the prescribed face velocity -> bilinear in (a+-, f): exact
#   F5     global coupling (p0, diagnostic velocity): not stencil-local          -> mode 'exact' (excluded)
# default channels: what the exact form needs (f, c+-, sigma); 'u' and 'kappa' are available for ablations
NDOT_CHANNELS = ('f', 'c_plus', 'c_minus', 'sigma')
# 3 products: c+ D5 f, c- D5' f (flux, divergence form), sigma f (pointwise); factor a sees (c+, c-, sigma), b sees f: 42 MACs/pt
NDOT_ARCH = dict(C=3, ka=1, kb=7, kd=3, a=('c_plus', 'c_minus', 'sigma'), b=('f',))
def ndot_mode(p, L_at='iterate'):
    """'zero' (F1/F2 with the exact L at the iterate), 'net' (F3, F4, F6 with the exact L at the iterate AND conv='upw5'),
    else 'exact' (F5: global coupling; conv != 'upw5', e.g. T4 cen4; an inexact L; L not at the iterate). The single source
    is integrators/sanaa/remainder.ndot_mode ('stencil' there = 'net' here)."""
    from ..integrators.sanaa.remainder import ndot_mode as _m
    m = _m(p, L_at); return 'net' if m == 'stencil' else m

def advecting_face_velocity(p, u, t):
    """(c at the faces i + 1/2, MACs per point, upwind split): the velocity that carries the remainder's flux. Burgers
    families (F3, F4): c = the face reconstruction of u (the flux u^2/2 has tangent c * (D f)); the Burgers stencil is
    left-biased at EVERY face (operators.burgers_flux_div, direction None), so no sign split (c+ = c, c- = 0), also where an
    iterate makes c < 0. F6: the prescribed a(x, t), upwinded by its sign (split). Else 0."""
    from ..equations.burgers import BurgersConduction1D
    from ..equations.advection import Advection1D
    from ..equations import operators as op
    if isinstance(p, Advection1D):
        with LG.atomic('a_face'): a = p.a_face(t)
        _V('vop', u.size); return np.real(a), 1.0, True          # sin(x_f) is a fixed field: one multiply by e^{-nu t}
    if isinstance(p, BurgersConduction1D):
        # face_upwind5 (left-biased): 4 rolls (vop), 4 axpy + 1 scale (the 5 weighted taps), / 60 (scale); face_central4: 3 rolls, 3 axpy, 2 scale
        if p.conv == 'upw5': _V('vop', u.size, 4); _V('axpy', u.size, 4); _V('scale', u.size, 2)
        else: _V('vop', u.size, 3); _V('axpy', u.size, 3); _V('scale', u.size, 2)
        return ((op.face_upwind5(u), 5.0) if p.conv == 'upw5' else (op.face_central4(u), 4.0)) + (False,)
    _V('vop', u.size); return np.zeros_like(u), 0.0, True

def pointwise_source_tangent(p, u):
    """(sigma(u), MACs per point): the derivative of the remainder's pointwise source, F4 r d/du[(u - 1)(u - a)(2 - u)]; else 0"""
    from ..equations.burgers import BistableBurgers1D
    if isinstance(p, BistableBurgers1D):
        _V('vop', u.size, 7); _V('axpy', u.size, 2); _V('scale', u.size)   # 4 scalar shifts + 3 products; 2 adds; r *
        a = p.a; return p.r * ((u - a) * (2.0 - u) + (u - 1.0) * (2.0 - u) - (u - 1.0) * (u - a)), 6.0
    _V('vop', u.size); return np.zeros_like(u), 0.0

def ndot_inputs(p, u, f, t, kappa, channels=NDOT_CHANNELS):
    """input channels (len(channels), n) of the ndot net, the output scale s_out and the input MACs per point.
    Scales (per field, max norms): s_u, s_f, s_c; target y = (J - L) f / s_out with s_out = s_f s_c / dx (dimensionless and
    O(1): the flux tangent is c (D f) / dx). MACs per point: c (5 for Burgers, 1 for F6), kappa (1, if used), one multiply
    per scaled channel, one for s_out * y; sigma (6 on F4). sigma enters as sigma dx / s_c, so (sigma dx / s_c)(f / s_f) =
    sigma f / s_out."""
    dx = float(getattr(p, 'dx', 1.0)); c, cm, split = advecting_face_velocity(p, u, t)
    su = max(float(np.abs(u).max()), 1e-300); sf = max(float(np.abs(f).max()), 1e-300); sc = max(float(np.abs(c).max()), 1e-300)
    kmax = max(float(np.abs(kappa).max()), 1e-300)
    sig, sm = pointwise_source_tangent(p, u) if 'sigma' in channels else (None, 0.0)
    src = {'u': lambda: u / su, 'f': lambda: f / sf, 'kappa': lambda: kappa / kmax, 'c_plus': lambda: (np.maximum(c, 0.0) if split else c) / sc, 'c_minus': lambda: (np.minimum(c, 0.0) if split else 0.0 * c) / sc,
           'sigma': lambda: sig * (dx / sc)}
    x = np.stack([src[k]() for k in channels])
    n_ = np.size(u); _V('vop', n_, 2 * 4 + 2 * len(channels) + (1 if split else 0))   # max|.| of u, f, c, kappa (abs, max); per channel: its op + one stack chunk; split: max/min
    _V('scale', n_, len(channels))
    macs = cm + sm + (1.0 if 'kappa' in channels else 0.0) + len(channels) + 1.0
    return x, sf * sc / dx, macs

def ndot_target(rec):
    """the ML-3 net target of one pass record: the remainder tangent (J - L) f = Jf - Lf (f_t stays exact; G's full
    Ndot = Jf + ft - Lf, rhem3.py G)"""
    return rec['Jf'] - rec['Lf']

# ------------------------------------------------------------------ Stage A nets (20 Oct): ML-NP (step 1) and ML-N (step 2a) ----------
def _velocity_field(eq, t, n):
    """the advective velocity of the family at time t, cell-centred, or None (conduction families; Burgers: the state itself is
    the velocity and is already an input through (u - u_n))"""
    if hasattr(eq, 'a_face'):
        with LG.atomic('a_face'): af = np.asarray(eq.a_face(t))
        if af.size == n: _V('vop', n); _V('axpy', n); _V('scale', n)     # roll, add, 0.5 *
        return 0.5 * (af + np.roll(af, 1)) if af.size == n else None
    return None

def np_channels(Nq, Nm, Nn, hNdn, kappa, vel, h, dx, consts=None):
    """ML-NP inputs (8 channels), the two cubic extrapolations of the rational predictor and their scale.
    N^P_cubic = -1/2 Nq + 3 Nm - 3/2 Nn + 3 hNdn   (cubic through N_{n-2}, N_{n-1}, N_n, Ndot_n: coefficients.PRED3_N)
    N^P_quad  = Nq - 3 Nm + 3 Nn                    (quadratic through the three N levels, exact to degree 2)
    s_N = max|N^P_cubic - N^P_quad|, the third-derivative scale of N: the cubic's own O(h^4) remainder up to one power of h.
    Channels: the three N levels and hNdn relative to Nn in units of s_N, the cubic/quadratic difference in units of s_N,
    kappa/kappa_max, |vel|/max|vel| (zeros without a prescribed velocity), two constants log10 h and log10(4 h kappa_max/dx^2)
    standardised by consts = (mu, sd) when given (FEATURES_v3 rule), else divided by 3 and 5."""
    n = Nn.size
    NPc = -0.5 * Nq + 3.0 * Nm - 1.5 * Nn + 3.0 * hNdn; NPq = Nq - 3.0 * Nm + 3.0 * Nn
    hNdPc = -1.25 * Nq + 7.0 * Nm - 5.75 * Nn + 5.5 * hNdn
    sN = max(float(np.abs(NPc - NPq).max()), 1e-300)
    v = np.zeros(n) if vel is None else np.abs(vel) / (np.abs(vel).max() + 1e-300)
    c = np.array([np.log10(h), np.log10(4.0 * h * kappa.max() / dx ** 2 + 1e-300)])
    c = (c - consts[0]) / consts[1] if consts is not None else c / np.array([3.0, 5.0])
    ch = np.stack([(Nq - Nn) / sN, (Nm - Nn) / sN, hNdn / sN, (NPc - NPq) / sN, kappa / (kappa.max() + 1e-300), v, np.full(n, c[0]), np.full(n, c[1])])
    # NPc (3 axpy + scale), NPq (2 + scale), hNdPc (3 + scale); sN (axpy, abs, max); v (abs, max, abs + scale, or zeros);
    # kappa max x2; channels (3 axpy, 5 scales); 2 fulls; stack of 8
    _V('axpy', n, 12); _V('scale', n, 8 + (0 if vel is None else 1)); _V('vop', n, 2 + (1 if vel is None else 3) + 2 + 2 + 8)
    return ch, NPc, hNdPc, sN

def pass_channels(dup, dup_prev, u, un, kappa, vel, h, dx, consts=None):
    """ML-N inputs (8 channels) and the scale s = max|dup| of the Picard increment.
    Channels: dup/s, dup_prev/s (zeros on the first pass), (u - u_n)/s_u with s_u = max|u - u_n|, kappa/kappa_max,
    |vel|/max|vel|, three constants log10 h, log10(4 h kappa_max/dx^2), log10 C with C = max|vel| h/dx (the convective number;
    -12 without a prescribed velocity); standardised by consts when given."""
    n = u.size; s = max(float(np.abs(dup).max()), 1e-300); su = max(float(np.abs(u - un).max()), 1e-300)
    vmax = 0.0 if vel is None else float(np.abs(vel).max())
    v = np.zeros(n) if vel is None else np.abs(vel) / (vmax + 1e-300)
    c = np.array([np.log10(h), np.log10(4.0 * h * kappa.max() / dx ** 2 + 1e-300), np.log10(vmax * h / dx + 1e-12)])
    c = (c - consts[0]) / consts[1] if consts is not None else c / np.array([3.0, 5.0, 3.0])
    dp = np.zeros(n) if dup_prev is None else dup_prev / s
    ch = np.stack([dup / s, dp, (u - un) / su, kappa / (kappa.max() + 1e-300), v, np.full(n, c[0]), np.full(n, c[1]), np.full(n, c[2])])
    # s (abs, max); su (axpy, abs, max); vel (abs, max; v: abs + scale, or zeros); kappa max x2; dp (scale or zeros);
    # channels (1 axpy, 3 scales); 3 fulls; stack of 8
    _V('axpy', n, 2); _V('scale', n, 4 + (0 if vel is None else 1)); _V('vop', n, 4 + (1 if vel is None else 3) + 2 + (0 if dup_prev is not None else 1) + 3 + 8)
    return ch, s
