"""X4 numerics lane: exact-arithmetic core (Opus lead, 2026-10-15). Independent rewrite, no import of the downloaded inputs.

Everything here is over the rationals (fractions.Fraction). A float64 coefficient is converted with Fraction(float), which
is EXACT (a float is a dyadic rational), so "exact" below means exact for the given float64 E.

Step equations (h = 1, t_n = 0, scalar linear part x = h*lambda, N = u' - x u, Ndot = u'' - x u'):
  two-step rHEM2 :  E u(1) - EW1 N(1) - EWd Nd(1) = P u(0) + EW0 N(0) + EWm N(-1)
  one-step rHEM1 :  E u(1) - EW1 N(1) - EWd1 Nd(1) = P u(0) + EW0 N(0) + EWd0 Nd(0)
Strict accuracy = the identity holds as a polynomial identity in x for u = t^k, k = 0..3.
Order 4 at x = 0 = the x^0 coefficient of the k = 4 identity vanishes.
"""
from fractions import Fraction as Fr
import hashlib
import json
import math
import os
import datetime

TWO_STEP_BLOCKS = ("P", "W1", "W0", "Wm", "Wd")       # data: u(0) | N(1) | N(0) | N(-1) | Nd(1)
ONE_STEP_BLOCKS = ("P", "W1", "W0", "Wd0", "Wd1")     # data: u(0) | N(1) | N(0) | Nd(0) | Nd(1)


# ------------------------------------------------------------------------------------------------ polynomials (ascending)
def pmul(a, b):
    out = [Fr(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def padd(*ps):
    n = max(len(p) for p in ps)
    return [sum((p[i] if i < len(p) else Fr(0)) for p in ps) for i in range(n)]


def pscale(a, s):
    return [s * v for v in a]


def trim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def to_fr(c):
    return [Fr(v) if not isinstance(v, Fr) else v for v in c]


def spow(s, k):
    """s**k with the convention 0**0 = 1 (exact)."""
    return Fr(1) if k == 0 else Fr(s) ** k


# u, N, Nd of u = t^k at node s, as polynomials in x (ascending)
def u_k(k, s):
    return [spow(s, k)]


def N_k(k, s):
    return [Fr(k) * spow(s, k - 1) if k >= 1 else Fr(0), -spow(s, k)]


def Nd_k(k, s):
    return [Fr(k * (k - 1)) * spow(s, k - 2) if k >= 2 else Fr(0), -(Fr(k) * spow(s, k - 1) if k >= 1 else Fr(0))]


# ------------------------------------------------------------------------------------------------ linear systems
def _data_two_step(k):
    return [u_k(k, 0), N_k(k, 1), N_k(k, 0), N_k(k, -1), Nd_k(k, 1)]


def _data_one_step(k):
    return [u_k(k, 0), N_k(k, 1), N_k(k, 0), Nd_k(k, 0), Nd_k(k, 1)]


def build(E, degs, kind="two", order4=True, rows_deg=8):
    """Rows of the exact system A z = b. Unknown z = concatenated ascending coefficient blocks with sizes degs+1.
    Identity for each k: E*u_k(1) - sum_b block_b * data_b(k) = 0  (signs: all numerator blocks enter with -)."""
    E = to_fr(E)
    data = _data_two_step if kind == "two" else _data_one_step
    sizes = [d + 1 for d in degs]
    off = [0]
    for s in sizes:
        off.append(off[-1] + s)
    nz = off[-1]
    A, b = [], []
    ks = list(range(4)) + ([4] if order4 else [])
    for k in ks:
        D = data(k)
        Eu = pmul(E, u_k(k, 1))
        nrows = rows_deg if k < 4 else 1                 # k = 4: only the x^0 coefficient
        for r in range(nrows):
            row = [Fr(0)] * nz
            for blk in range(5):
                mult = D[blk]
                for i in range(sizes[blk]):
                    j = r - i
                    if 0 <= j < len(mult):
                        row[off[blk] + i] -= mult[j]
            A.append(row)
            b.append(-(Eu[r] if r < len(Eu) else Fr(0)))
    return A, b, sizes, off


def rref_solve(A, b):
    """Exact Gauss-Jordan. Returns (rank_A, rank_Ab, solution or None (if not unique / inconsistent), nullity)."""
    m, n = len(A), len(A[0])
    M = [list(A[i]) + [b[i]] for i in range(m)]
    piv_cols = []
    r = 0
    for c in range(n):
        p = None
        for i in range(r, m):
            if M[i][c] != 0:
                p = i
                break
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        pv = M[r][c]
        M[r] = [v / pv for v in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[r])]
        piv_cols.append(c)
        r += 1
        if r == m:
            break
    rank_A = r
    inconsistent = any(all(v == 0 for v in M[i][:n]) and M[i][n] != 0 for i in range(m))
    rank_Ab = rank_A + (1 if inconsistent else 0)
    sol = None
    if not inconsistent and rank_A == n:
        sol = [Fr(0)] * n
        for i, c in enumerate(piv_cols):
            sol[c] = M[i][n]
    # least-squares distance of b from range(A) is reported separately (float) by the callers when inconsistent
    return rank_A, rank_Ab, sol, n - rank_A


def split(z, sizes, names):
    out, o = {}, 0
    for nm, s in zip(names, sizes):
        out[nm] = list(z[o:o + s])
        o += s
    return out


def residual(A, b, z):
    """Exact residual A z - b for an (exactly converted) coefficient vector z."""
    return [sum(a * v for a, v in zip(row, z)) - bb for row, bb in zip(A, b)]


def pack(S, sizes, names):
    z = []
    for nm, s in zip(names, sizes):
        c = to_fr(S[nm])
        c = c + [Fr(0)] * (s - len(c))
        if len(c) > s:
            assert all(v == 0 for v in c[s:]), (nm, c[s:])
            c = c[:s]
        z += c
    return z


# ------------------------------------------------------------------------------------------------ Hermite bases (exact)
def solve4(conds):
    """conds: 4 linear functionals on cubic coefficients a0..a3 (rows). Returns 4 basis cubics (ascending)."""
    A = [list(map(Fr, r)) for r in conds]
    basis = []
    for j in range(4):
        rhs = [Fr(int(i == j)) for i in range(4)]
        rk, _, sol, _ = rref_solve(A, rhs)
        assert rk == 4
        basis.append(sol)
    return basis


def hermite_two_step(w=Fr(1)):
    """p(-w) = N_{n-1}, p(0) = N_n, p(1) = N_{n+1}, p'(1) = h Ndot_{n+1}. Order: l_m1, l_0, l_1, l_d."""
    w = Fr(w)
    return solve4([[1, -w, w * w, -w ** 3], [1, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]])


def hermite_one_step():
    """p(0) = N0, p'(0) = h Nd0, p(1) = N1, p'(1) = h Nd1. Order: l_N0, l_Nd0, l_N1, l_Nd1."""
    return solve4([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]])


def pder(c, m=1):
    c = list(c)
    for _ in range(m):
        c = [k * c[k] for k in range(1, len(c))] or [Fr(0)]
    return c


def pval(c, x):
    r = 0
    for v in reversed(c):
        r = r * x + v
    return r


def integral01(c):
    return sum(Fr(v) / (k + 1) for k, v in enumerate(c))


# ------------------------------------------------------------------------------------------------ provenance
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def fr_str(v, digits=30):
    """Decimal string of a Fraction to `digits` significant digits (via mpmath)."""
    import mpmath as mp
    with mp.workdps(digits + 10):
        return mp.nstr(mp.mpf(v.numerator) / mp.mpf(v.denominator), digits)


def write_coef_json(path, payload, script_path, extra_inputs=None):
    meta = {"version": payload.pop("version"),
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "generating_script": os.path.relpath(script_path, os.path.dirname(path)).replace("\\", "/"),
            "generating_script_sha256": sha256_file(script_path),
            "core_module_sha256": sha256_file(os.path.abspath(__file__)),
            "inputs_sha256": extra_inputs or {}}
    meta.update(payload)
    with open(path, "w") as f:
        json.dump(meta, f, indent=1)
    return path


HERE = os.path.dirname(os.path.abspath(__file__))
NUM = os.path.dirname(HERE)
X4 = os.path.dirname(NUM)
EXP = os.path.dirname(X4)
PFLOOR = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")
PERUN = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_run.json")
INPUTS = os.path.join(X4, "inputs", "novelty")


def locked_set():
    with open(PFLOOR) as f:
        return json.load(f)
