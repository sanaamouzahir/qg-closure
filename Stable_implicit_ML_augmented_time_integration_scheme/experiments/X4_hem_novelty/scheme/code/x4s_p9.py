"""X4 scheme lane, P9 (plan v2 Part II): the factored chord preconditioner, as a runner switch '+p9pc' (OFF by default;
imported only when the token is present) and a laptop prototype on a linear acoustic + heat model.

The chord operator (item 3 off, exact tangents) is  A = E(X) - Z EW_{n+1}(X) - Z^2 EW_d(X),  X = dt L,  Z = dt (J_A - L).
At X = 0 it is the scalar quadratic 1 - (29/48) Z + (1/8) Z^2 = (1 - a Z)(1 - conj(a) Z),
    a + conj(a) = 29/48, a conj(a) = 1/8  ->  a = 29/96 + i sqrt(1/8 - (29/96)^2) = 0.302083 + 0.183703 i
(the root check is done in roots_check() below, L003).  Partial fractions with b = conj(a):
    [(1 - a Z)(1 - b Z)]^{-1} = [a (1 - a Z)^{-1} - b (1 - b Z)^{-1}] / (a - b),
so for a REAL right side r:  Q r = Im(a c) / Im(a),  c = (I - a Z)^{-1} r   -- ONE complex shifted solve.
Preconditioner (right, inside GCRO, which is flexible: it stores Z_j = M v_j):  M v = Q(Mheat v), Mheat = the
production heat-block E(X)^{-1} (unchanged).  The complex solve is GMRES(m) with zero start, m = P9_M inner iterations
(default 10) or relative residual P9_TOL (default 1e-2), unpreconditioned; each inner iteration applies J_A to the real
and imaginary parts (2 exact tangents) and L twice.  A preconditioner only: the Newton equation, the stop rule and
the accepted solution's tolerance are unchanged; iteration counts change.  Its tangents are counted apart
(rec['p9']['n_tan']) so the E36 f-law of the outer solve keeps its meaning; the cost columns add them.
    python x4s_p9.py      -> laptop prototype + root check -> ../checks/p9_proto.json
"""
import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
P9 = {"m": 10, "tol": 1e-2}


def roots_check():
    """Roots of 1 - (29/48) z + (1/8) z^2 as (1 - a z)(1 - b z): a, b = roots of t^2 - (29/48) t + 1/8."""
    s, p = 29.0 / 48.0, 1.0 / 8.0
    disc = s * s - 4 * p
    a = complex(s / 2, math.sqrt(-disc) / 2)
    b = a.conjugate()
    zs = [0.3, -2.0 + 1.0j, 5.0j, -40.0 + 3.0j]
    worst = max(abs((1 - a * z) * (1 - b * z) - (1 - s * z + p * z * z)) / max(1.0, abs(z) ** 2) for z in zs)
    pf = max(abs((a / (1 - a * z) - b / (1 - b * z)) / (a - b) - 1 / ((1 - a * z) * (1 - b * z))) for z in zs)
    return {"alpha": [a.real, a.imag], "claimed": [0.3021, 0.1836], "abs_dev_from_claim": [abs(a.real - 0.3021),
                                                                                         abs(a.imag - 0.1836)],
            "factorisation_max_rel": worst, "partial_fraction_max_abs": pf,
            "pass": bool(worst < 1e-14 and pf < 1e-12 and abs(a.real - 0.3021) < 5e-5 and abs(a.imag - 0.1836) < 5e-4)}


ALPHA = complex(29.0 / 96.0, math.sqrt(1.0 / 8.0 - (29.0 / 96.0) ** 2))


# ------------------------------------------------------------------------------------------------ runner class
def p9_cls(base, F, cx, m=None, tol=None):
    """Step class with M = Q o Mheat in GCRO (see the module docstring).  F = e15 module (F.R = e10_reuse)."""
    import numpy as np
    jnp = F.R.jnp if hasattr(F.R, "jnp") else __import__("jax.numpy", fromlist=["x"])
    jC = cx.ops._jC
    m = int(m or P9["m"])
    tol = float(tol or P9["tol"])
    a = ALPHA

    class P9Step(base):
        def _p9_B(self, c):
            """(I - a dt (J_A - L)) c for complex c (J_A, L applied to Re and Im)."""
            pt = self.Au if hasattr(type(self), "n_clear") else self.un
            cr, ci = jnp.real(c), jnp.imag(c)
            Jr, Ji = jC(pt, cr), jC(pt, ci)
            Lr, Li = self.L(cr), self.L(ci)
            self._p9["n_tan"] += 2
            self._p9["n_L"] += 2
            return c - (a * self.dt) * ((Jr - Lr) + 1j * (Ji - Li))

        def _p9_Q(self, r):
            """Q r = Im(a c)/Im(a), (I - a Z) c = r by GMRES(m), zero start (complex Arnoldi, MGS)."""
            t1 = time.perf_counter()
            r = r.astype(jnp.complex128)
            beta = float(jnp.sqrt(jnp.sum(jnp.abs(r) ** 2)))
            if not (beta > 0 and math.isfinite(beta)):
                return jnp.real(r)
            V = [r / beta]
            H = np.zeros((m + 1, m), dtype=complex)
            k = 0
            for j in range(m):
                w = self._p9_B(V[j])
                for i in range(j + 1):
                    hij = complex(jnp.vdot(V[i], w))
                    H[i, j] = hij
                    w = w - hij * V[i]
                hn = float(jnp.sqrt(jnp.sum(jnp.abs(w) ** 2)))
                H[j + 1, j] = hn
                k = j + 1
                e1 = np.zeros(k + 1, dtype=complex)
                e1[0] = beta
                y, *_ = np.linalg.lstsq(H[:k + 1, :k], e1, rcond=None)
                est = float(np.linalg.norm(e1 - H[:k + 1, :k] @ y))
                if hn == 0.0 or not math.isfinite(hn) or est <= tol * beta:
                    break
                V.append(w / hn)
            e1 = np.zeros(k + 1, dtype=complex)
            e1[0] = beta
            y, *_ = np.linalg.lstsq(H[:k + 1, :k], e1, rcond=None)
            c = sum(complex(y[i]) * V[i] for i in range(k))
            self._p9["inner_its"].append(k)
            self._p9["inner_rel"].append(float(np.linalg.norm(e1 - H[:k + 1, :k] @ y)) / beta)
            self._p9["wall_s"] += time.perf_counter() - t1
            return jnp.imag(a * c) / a.imag

        def run(self, mem=None):
            me = self
            self._p9 = {"n_tan": 0, "n_L": 0, "inner_its": [], "inner_rel": [], "wall_s": 0.0, "m": m, "tol": tol}
            R = F.R
            base0 = R.GCRO

            class GCROP9(base0):
                def __init__(self, As, Ms, *aa, **kk):
                    def Ms2(vs):
                        zs = Ms(vs)                                  # scaled heat-block preconditioned vector
                        w_ = me.norm.w
                        return me._p9_Q(zs / w_) * w_
                    base0.__init__(self, As, Ms2, *aa, **kk)
            R.GCRO = GCROP9
            try:
                return super().run(mem)
            finally:
                R.GCRO = base0

        @property
        def p9_record(self):
            d = dict(getattr(self, "_p9", {}))
            its = d.get("inner_its") or []
            d["n_inner_solves"] = len(its)
            d["inner_its_total"] = int(sum(its))
            return d
    P9Step.__name__ = "P9Step_" + base.__name__
    return P9Step


# ------------------------------------------------------------------------------------------------ laptop prototype
def proto():
    """Linear 1-D model (periodic, n cells): state (rho', m', E') with acoustics in J_A - L (centred, c = 1) and heat
    diffusion in L on the energy row.  A = E(X) - Z W1(X) - Z^2 Wd(X) (pe_pfloor), dense.  FGMRES (flexible, right
    preconditioned, restart 10, cap 100 new vectors, tol 3e-3 = S family tau_in) on random right sides;
    M0 = E(X)^{-1} (heat block, exact) vs M9 = Q o E(X)^{-1}, Q by GMRES(m) on (I - a Z) (m = 5, 10, 20) and exact.
    Reported per acoustic CFL nu = c dt/dx: outer vectors and tangent-equivalent products (outer 2 per vector, inner 2
    per inner iteration)."""
    import numpy as np
    import sys
    sys.path.insert(0, HERE)
    import x4s_switch as X
    d = json.load(open(os.path.join(X.EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")))
    pv = lambda c, M: sum(ci * np.linalg.matrix_power(M, i) for i, ci in enumerate(c))
    n = 64
    dx = 1.0 / n
    I1 = np.eye(n)
    Dc = (np.roll(I1, -1, 1) - np.roll(I1, 1, 1)) / (2 * dx)      # centred d/dx
    Lap = (np.roll(I1, -1, 1) - 2 * I1 + np.roll(I1, 1, 1)) / dx ** 2
    Zb = np.zeros((n, n))
    # linear acoustics about rho = 1, u = 0, p = 1, gamma = 1.4: rho' = -m_x, m' = -p_x, E' = -(gamma/(gamma-1)) m_x
    g = 1.4
    Jac = np.block([[Zb, -Dc, Zb], [Zb, Zb, -(g - 1) * Dc], [Zb, -g / (g - 1) * Dc, Zb]])
    cs = math.sqrt(g)
    rng = np.random.default_rng(9)
    rows = []
    for kap, nu in [(k_, n_) for k_ in (0.0, 2e-4, 2e-3) for n_ in (10.0, 50.0, 100.0, 120.0, 150.0, 200.0)]:
        dt = nu * dx / cs                                  # kap: heat; x_max = dt kap 4/dx^2
        Lm = np.block([[Zb, Zb, Zb], [Zb, Zb, Zb], [Zb, Zb, kap * Lap]])
        Xm, Zm = dt * Lm, dt * Jac                         # Z = dt (J_A - L): acoustics only here
        A = pv(d["E"], Xm) - Zm @ pv(d["Wnp1"], Xm) - Zm @ Zm @ pv(d["Wd"], Xm)
        Ei = np.linalg.inv(pv(d["E"], Xm))
        Bm = np.eye(3 * n) - ALPHA * Zm
        Bi = np.linalg.inv(Bm)

        def Q_exact(r):
            return np.imag(ALPHA * (Bi @ r)) / ALPHA.imag

        def Q_gmres(r, m):
            beta = np.linalg.norm(r)
            V = [r / beta + 0j]
            H = np.zeros((m + 1, m), dtype=complex)
            k = 0
            for j in range(m):
                w = Bm @ V[j]
                for i in range(j + 1):
                    H[i, j] = np.vdot(V[i], w)
                    w = w - H[i, j] * V[i]
                H[j + 1, j] = np.linalg.norm(w)
                k = j + 1
                e1 = np.zeros(k + 1, dtype=complex)
                e1[0] = beta
                y = np.linalg.lstsq(H[:k + 1, :k], e1, rcond=None)[0]
                if np.linalg.norm(e1 - H[:k + 1, :k] @ y) <= 1e-2 * beta:
                    break
                V.append(w / H[j + 1, j])
            e1 = np.zeros(k + 1, dtype=complex)
            e1[0] = beta
            y = np.linalg.lstsq(H[:k + 1, :k], e1, rcond=None)[0]
            c = sum(y[i] * V[i] for i in range(k))
            return np.imag(ALPHA * c) / ALPHA.imag, k

        def fgmres(M, b, tol=3e-3, restart=10, cap=100):
            x = np.zeros_like(b)
            r = b.copy()
            bn = np.linalg.norm(b)
            new, inner = 0, 0
            while new < cap:
                beta = np.linalg.norm(r)
                if beta <= tol * bn:
                    break
                V, Zs = [r / beta], []
                H = np.zeros((restart + 1, restart))
                k = 0
                for j in range(restart):
                    z, ki = M(V[j])
                    inner += ki
                    Zs.append(z)
                    w = A @ z
                    new += 1
                    for i in range(j + 1):
                        H[i, j] = V[i] @ w
                        w = w - H[i, j] * V[i]
                    H[j + 1, j] = np.linalg.norm(w)
                    k = j + 1
                    e1 = np.zeros(k + 1)
                    e1[0] = beta
                    y = np.linalg.lstsq(H[:k + 1, :k], e1, rcond=None)[0]
                    if np.linalg.norm(e1 - H[:k + 1, :k] @ y) <= tol * bn or new >= cap:
                        break
                    V.append(w / H[j + 1, j])
                e1 = np.zeros(k + 1)
                e1[0] = beta
                y = np.linalg.lstsq(H[:k + 1, :k], e1, rcond=None)[0]
                x = x + sum(y[i] * Zs[i] for i in range(k))
                r = b - A @ x
            return x, new, inner, float(np.linalg.norm(b - A @ x) / bn)

        arms = {"heat_only": lambda v: (Ei @ v, 0), "p9_exact": lambda v: (Q_exact(Ei @ v), 0),
                "p9_exact_heat_last": lambda v: (Ei @ Q_exact(v), 0)}
        for mi in (5, 10, 20):
            arms["p9_gmres%d" % mi] = (lambda v, mi=mi: Q_gmres(Ei @ v, mi))
        res = {}
        for name, M in arms.items():
            news, inns, rels = [], [], []
            for t in range(3):
                b = rng.standard_normal(3 * n)
                x, new, inner, rel = fgmres(M, b)
                news.append(new)
                inns.append(inner)
                rels.append(rel)
            res[name] = {"outer_vectors": float(np.mean(news)), "inner_its": float(np.mean(inns)),
                         "tangent_products": float(2 * np.mean(news) + 2 * np.mean(inns)),
                         "final_rel_max": float(max(rels))}
        ev = np.linalg.eigvals(Zm)
        rows.append({"kappa": kap, "x_max": dt * kap * 4 / dx ** 2, "acoustic_cfl": nu, "max_abs_eig_Z": float(np.max(np.abs(ev))),
                     "cond_A": float(np.linalg.cond(A)), "cond_I_minus_aZ": float(np.linalg.cond(Bm)), "arms": res})
        print("P9 proto kap %.0e x_max %7.1f nu=%5.0f |Z|max %6.1f cond A %.2e cond(I-aZ) %.2e  " % (
            kap, rows[-1]["x_max"], nu, rows[-1]["max_abs_eig_Z"], rows[-1]["cond_A"], rows[-1]["cond_I_minus_aZ"]) +
            "  ".join("%s: outer %.1f tan %.0f rel %.1e" % (k, v["outer_vectors"], v["tangent_products"],
                                                           v["final_rel_max"]) for k, v in res.items()), flush=True)
    return rows


def main():
    out = {"roots": roots_check()}
    print("P9 roots", json.dumps(out["roots"]))
    out["proto"] = proto()
    os.makedirs(os.path.join(HERE, "..", "checks"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "..", "checks", "p9_proto.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
