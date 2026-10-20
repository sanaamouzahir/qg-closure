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

def banded_jacobian(jvp, n, bw, dtype=float, dense=False):
    """the periodic banded operator (half-bandwidth bw) of a stencil, from 2 bw + 1 tangent evaluations (comb vectors
    e_r + e_{r+p} + ..., p = 2 bw + 1): exact to round-off for any stencil, no analytic derivatives. Returns a
    BandedOperator (v5: O(n) storage and matvec; dense=True gives the old dense n x n array)."""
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
