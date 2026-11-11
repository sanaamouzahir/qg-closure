"""equations/operators.py — the spatial stencils shared by every 1-D family (periodic, cell-centred, M cells on [0, 2pi)).
All operators are complex-step safe in the state (no abs/max/min on u; upwind directions use the real part of a
prescribed or diagnostic velocity only). Variants are equation PARAMETERS (they appear in the run label):
  diffusion : 'diff2' (2nd-order conservative flux)  | 'diff4' (4th-order conservative flux and divergence)
  convection: 'upw5'  (5th-order upwind-biased face reconstruction) | 'cen4' (4th-order central face + 6th-order dissipation)
  kappa face: 'arith' (arithmetic mean of the cell conductivities, the original harness) | 'harm' (harmonic mean)
  L variant : 'exact' (Jacobian of the diffusion term incl. d kappa / du) | 'frozen' (kappa frozen: the linear operator
              v -> (kappa(u) v_x)_x, what a 3-D code forms) | 'lagged' (the exact L of the previous call: a stale operator)
"""
import numpy as np

def roll(u, k): return np.roll(u, -k)          # roll(u, k)[i] = u[i + k] (periodic)

# ---------------- transport law ----------------
def kappa_of(u, kappa0, n):
    """kappa(u) = kappa0 u^n (n = 0: constant; n = 3: the radiative-like stress test)."""
    return kappa0 * (u ** n if n != 0 else np.ones_like(u))

def dkappa_of(u, kappa0, n):
    return kappa0 * n * u ** (n - 1) if n != 0 else np.zeros_like(u)

def face_kappa(kc, mode='arith'):
    """conductivity at i + 1/2 from the cell values"""
    kp = roll(kc, 1)
    if mode == 'arith': return 0.5 * (kc + kp)
    if mode == 'harm': return 2.0 * kc * kp / (kc + kp)
    raise ValueError(mode)

# ---------------- diffusion ----------------
def gradient_face(u, dx, order=2):
    """u_x at i + 1/2"""
    if order == 2: return (roll(u, 1) - u) / dx
    if order == 4: return (-roll(u, 2) + 27 * roll(u, 1) - 27 * u + roll(u, -1)) / (24 * dx)
    raise ValueError(order)

def divergence_face(F, dx, order=2):
    """(d/dx) of a face quantity F_{i+1/2} at the cell centre i"""
    if order == 2: return (F - roll(F, -1)) / dx
    if order == 4: return (-roll(F, 1) + 27 * F - 27 * roll(F, -1) + roll(F, -2)) / (24 * dx)
    raise ValueError(order)

def diffusion(u, kappa_cells, dx, order=2, kmode='arith'):
    """(kappa u_x)_x in conservative form"""
    return divergence_face(face_kappa(kappa_cells, kmode) * gradient_face(u, dx, order), dx, order)

# ---------------- convection ----------------
def face_upwind5(q, direction=None):
    """5th-order upwind-biased reconstruction of q at i + 1/2. direction: None = left-biased everywhere (q > 0 flows to
    the right, the Burgers convention), or an array of +1 / -1 per face (prescribed or diagnostic velocity sign)."""
    left = (2 * roll(q, -2) - 13 * roll(q, -1) + 47 * q + 27 * roll(q, 1) - 3 * roll(q, 2)) / 60.0
    if direction is None: return left
    right = (2 * roll(q, 3) - 13 * roll(q, 2) + 47 * roll(q, 1) + 27 * q - 3 * roll(q, -1)) / 60.0
    return np.where(direction >= 0, left, right)

def face_central4(q):
    return (-roll(q, -1) + 7 * q + 7 * roll(q, 1) - roll(q, 2)) / 12.0

def dissipation6(q, dx, scale, c6=1.0 / 64):
    """6th-order artificial dissipation for the central scheme, as a RIGHT-HAND-SIDE term: + c6 * scale / dx * delta^6 q
    (delta^6 q ~ dx^6 q_xxxxxx and (ik)^6 = -k^6, so the term damps every mode; scale = a velocity). The flux-divergence
    functions below SUBTRACT it, since they return the convective term that the right-hand side subtracts."""
    d6 = roll(q, -3) - 6 * roll(q, -2) + 15 * roll(q, -1) - 20 * q + 15 * roll(q, 1) - 6 * roll(q, 2) + roll(q, 3)
    return c6 * scale / dx * d6

def burgers_flux_div(u, dx, scheme='upw5', uscale=None):
    """(u^2/2)_x for u > 0 (left-biased stencil)"""
    if scheme == 'upw5': uf = face_upwind5(u)
    elif scheme == 'cen4': uf = face_central4(u)
    else: raise ValueError(scheme)
    out = (0.5 * uf ** 2 - 0.5 * roll(uf, -1) ** 2) / dx
    if scheme == 'cen4': out = out - dissipation6(u, dx, uscale)
    return out

def advective_flux_div(q, a_face, dx, scheme='upw5'):
    """(a q)_x for a prescribed or diagnostic face velocity a_face (real part decides the upwind direction)"""
    if scheme == 'upw5': qf = face_upwind5(q, np.sign(np.real(a_face)))
    elif scheme == 'cen4': qf = face_central4(q)
    else: raise ValueError(scheme)
    F = a_face * qf; out = (F - roll(F, -1)) / dx
    if scheme == 'cen4': out = out - dissipation6(q, dx, float(np.max(np.abs(np.real(a_face)))))
    return out

# ---------------- Jacobians by complex-step colouring ----------------
def comb_period(n, bw):
    """the number of tangent evaluations banded_jacobian needs: the smallest period p >= 2 bw + 1 that divides n (periodic wrap);
    p = 2 bw + 1 exactly when 2 bw + 1 divides n, else the next divisor (n a power of two, bw = 1: p = 4; bw = 3: p = 8)"""
    if bw < 0 or 2 * bw + 1 > n: raise ValueError(f'comb_period: stencil width 2 bw + 1 = {2 * bw + 1} exceeds n = {n} (bw = {bw}); use the dense Jacobian')
    return next(q for q in range(2 * bw + 1, n + 1) if n % q == 0)      # q = n always qualifies, so next() cannot be exhausted

# ---------------- L-form switch (10 Nov 2026, cost items 1 + 2 of herm_1d_g7_cost_optimizations_20261110.md) ----------------
# HOI_LFORM (read once at import; set_lform_mode() changes it in-process, for A/B tests and A/B pricing):
#   'legacy'   the pre-10-Nov code: banded_jacobian scatters the comb columns with a Python double loop; L(u) of the diffusive
#              families is probed (complex step, comb_period(n, bw) tangents)
#   'vec'      item 1 only: the same probes, the scatter vectorised (numpy fancy indexing). BIT-IDENTICAL to 'legacy' (same
#              tangents in the same order, same entries, same corner insertion order)
#   'analytic' items 1 + 2 (default): 'vec', and the conduction Jacobian of every Diffusive1D family (F1-F4, F6-F11) and the F5
#              conduction block written in closed form (diffusion_jacobian_diags below), no tangent at all. Equal to the probed
#              L to round-off (tests/test_lform_speed.py: max |L_new - L_probe| / max |L_probe| <= 1e-12)
# The switch is SHARED: every scheme that forms L (Integrator._L -> problem.L) or a banded Jacobian (Integrator._jac ->
# banded_jacobian) runs the same path; no scheme-specific shortcut. Cost keys unchanged (L_form[bw=B], jac_assemble[bw=B]);
# only their measured prices move.
import os as _os
LFORM_MODES = ('legacy', 'vec', 'analytic')
LFORM_MODE = _os.environ.get('HOI_LFORM', 'analytic') or 'analytic'
if LFORM_MODE not in LFORM_MODES: raise ValueError(f'HOI_LFORM={LFORM_MODE!r}: one of {LFORM_MODES}')

def set_lform_mode(mode):
    """set the L-form path in-process; returns the previous mode"""
    global LFORM_MODE
    if mode not in LFORM_MODES: raise ValueError(f'lform mode {mode!r}: one of {LFORM_MODES}')
    old = LFORM_MODE; LFORM_MODE = mode; return old

def lform_mode(): return LFORM_MODE

def _wrap_columns(n, bw, p):
    """the columns j that own a periodic-wrap (corner) entry, in the legacy insertion order (r = j mod p ascending, then j)"""
    js = set(range(min(bw, n))) | set(range(max(n - bw, 0), n))
    return sorted(js, key=lambda j: (j % p, j))

def banded_jacobian(jvp, n, bw, dtype=float, dense=False):
    """the periodic banded operator (half-bandwidth bw) of a stencil, from 2 bw + 1 tangent evaluations (comb vectors
    e_r + e_{r+p} + ..., p = 2 bw + 1): exact to round-off for any stencil, no analytic derivatives. Returns a
    BandedOperator (v5: O(n) storage and matvec; dense=True gives the old dense n x n array).
    The scatter is vectorised unless LFORM_MODE == 'legacy' (the old double loop, kept for A/B): same tangents in the same
    order, same entries, same corner insertion order -> bit-identical operators."""
    if LFORM_MODE == 'legacy': return _banded_jacobian_loop(jvp, n, bw, dtype=dtype, dense=dense)
    from .banded_operator import BandedOperator
    p = comb_period(n, bw)
    diags = {d: np.zeros(n, dtype=dtype) for d in range(-bw, bw + 1)}; corners = {}
    wrapj = _wrap_columns(n, bw, p)
    for r in range(p):
        e = np.zeros(n); e[r::p] = 1.0; col = jvp(e)
        js = np.arange(r, n, p)
        for k in range(-bw, bw + 1):
            i = js + k                                        # entry (i, j) on diagonal offset d = j - i = -k
            i = i[(i >= 0) & (i < n)]
            diags[-k][i] = col[i]
        for j in wrapj:                                       # periodic wrap: explicit corner entries, legacy order
            if j % p != r: continue
            for k in range(-bw, bw + 1):
                i = j + k
                if not (0 <= i < n): corners[(i % n, j)] = col[i % n]
    A = BandedOperator(n, diags, corners, dtype=dtype)
    return A.toarray() if dense else A

# ---------------- analytic Jacobian of the conservative diffusion (item 2) ----------------
# cond_i = (1/dx) sum_c w_c F_{i+c},  F_m = kf_m g_m,  g_m = (1/dx) sum_s v_s u_{m+s},  kf_m = face_kappa(kappa(u))_m depends on
# u_m (dkf/du_m = a_m) and u_{m+1} (b_m). Chain rule: dF_m/du_{m+t} = kf_m v_t / dx + [t = 0] a_m g_m + [t = 1] b_m g_m, and
# J[i, i + d] = (1/dx) sum_c w_c dF_{i+c}/du_{i+d}. Exact (no truncation): the same discrete operator the probe differentiates.
_GRAD_W = {2: {1: 1.0, 0: -1.0}, 4: {2: -1.0 / 24, 1: 27.0 / 24, 0: -27.0 / 24, -1: 1.0 / 24}}     # gradient_face: u_{m+s}
_DIV_W = {2: {0: 1.0, -1: -1.0}, 4: {1: -1.0 / 24, 0: 27.0 / 24, -1: -27.0 / 24, -2: 1.0 / 24}}   # divergence_face: F_{i+c}

def diffusion_jacobian_diags(u, kc, dkc, dx, order=2, kmode='arith'):
    """the periodic diagonals {d: D_d} of d/du diffusion(u, kappa(u), dx, order, kmode), D_d[i] = J[i, (i + d) mod n];
    kc = kappa(u), dkc = kappa'(u) (zeros: the 'frozen' operator v -> (kappa(u) v_x)_x)"""
    kp = roll(kc, 1); dkp = roll(dkc, 1)
    kf = face_kappa(kc, kmode)
    if kmode == 'arith': a, b = 0.5 * dkc, 0.5 * dkp
    elif kmode == 'harm':
        s2 = (kc + kp) ** 2; a, b = 2.0 * kp * kp / s2 * dkc, 2.0 * kc * kc / s2 * dkp
    else: raise ValueError(kmode)
    g = gradient_face(u, dx, order)
    G = {t: kf * (v / dx) for t, v in _GRAD_W[order].items()}
    G[0] = G[0] + a * g; G[1] = G[1] + b * g
    D = {}
    for c, w in _DIV_W[order].items():
        for t, Gt in G.items():
            d = t + c; term = (w / dx) * roll(Gt, c)          # roll(Gt, c)[i] = Gt[i + c]
            D[d] = D[d] + term if d in D else term
    return D

def periodic_banded(D, n, dtype=float):
    """BandedOperator from periodic diagonals {d: D_d}; corner entries in the legacy banded_jacobian insertion order"""
    from .banded_operator import BandedOperator
    bw = max(abs(d) for d in D); p = comb_period(n, bw)
    full = {d: (D[d] if d in D else np.zeros(n)) for d in range(-bw, bw + 1)}
    corners = {}
    for j in _wrap_columns(n, bw, p):
        for k in range(-bw, bw + 1):
            i = j + k
            if not (0 <= i < n): corners[(i % n, j)] = full[-k][i % n]
    return BandedOperator(n, full, corners, dtype=dtype)

def _banded_jacobian_loop(jvp, n, bw, dtype=float, dense=False):
    """the pre-10-Nov assembly (Python double loop), verbatim; selected by LFORM_MODE == 'legacy'"""
    from .banded_operator import BandedOperator
    p = comb_period(n, bw)
    diags = {d: np.zeros(n, dtype=dtype) for d in range(-bw, bw + 1)}; corners = {}
    for r in range(p):
        e = np.zeros(n); e[r::p] = 1.0; col = jvp(e)
        for j in range(r, n, p):
            for k in range(-bw, bw + 1):
                i = j + k                                     # entry (i, j) = A[i, i + (j - i)]: diagonal offset d = j - i = -k
                if 0 <= i < n: diags[-k][i] = col[i]
                else: corners[(i % n, j)] = col[i % n]        # periodic wrap: an explicit corner entry
    A = BandedOperator(n, diags, corners, dtype=dtype)
    return A.toarray() if dense else A

def jvp_complex(fun, u, v, h=1e-30):
    return np.imag(fun(u.astype(complex) + 1j * h * v)) / h
