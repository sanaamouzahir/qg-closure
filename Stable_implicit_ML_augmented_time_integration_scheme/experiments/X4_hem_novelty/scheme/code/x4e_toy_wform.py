"""Laptop check of the +wform measurement (x4s_eform._measure) on a toy 5-field problem, JAX CPU x64 (WSL u1wsl).

Toy: 5 x n^3 periodic field, n = 6.  Exact heat-like operator L (energy row output only): L v = K(v4 / D) + b * (v0 + v1),
K = variable-coefficient 7-point flux Laplacian; rows 0-3 of L v are zero (the production structure).  The 'frozen'
factor solve of the borrowed preconditioner (mh._solve) ignores the coupling b and perturbs kappa by 20 % (so GMRES must
correct an inexact preconditioner, as the production frozen-kappa factor vs the exact JVP).  Weights = pe_pfloor.
G is formed by the PRODUCTION e8_formulas (F8 - Lhs8, Horner) with random u, N, Ndot, u_n, N_n, N_{n-1}.
Independent reference (L008): G_W_ref = -E(X)^-1 G by the product of the five dense factor solves (I - X/p_j)^-1,
X the DENSE matrix of dt L (each factor well conditioned; E(X) itself is not: cond ~1e13 at |x| 2600).  Checks:
  (a) |G_W(_measure) - G_W_ref| / |G_W_ref| <= 1e-9   (b) identity_rel <= 1e-9   (c) solve_rel_max <= 1e-10
  (d) the borrowed instance's counters and tau are restored.  dt is set so that |x|_max ~ 2600.
    python x4e_toy_wform.py   -> ../eform/toy_wform.json
"""
import json
import os
import sys
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(EXP, "E8_implicit_slope_first_march", "code"))
import x4s_eform as X  # noqa: E402

SETF = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")
n = 6
rng = np.random.default_rng(11)
kap = [np.exp(0.5 * rng.standard_normal((n, n, n))) for _ in range(3)]
D = 1.0 + 0.3 * rng.random((n, n, n))
bcoup = 0.7 * rng.standard_normal((n, n, n))


def K(y, kf):
    acc = 0.0
    for a in range(3):
        fl = kf[a] * (jnp.roll(y, -1, a) - y)
        acc = acc + (fl - jnp.roll(fl, 1, a))
    return acc


def Lexact(v):
    return jnp.zeros_like(v).at[4].set(K(v[4] / D, kap) + bcoup * (v[0] + v[1]))


class Lop:
    def __init__(self, ops, un, mode):
        self.un, self.n = un, 0

    def __call__(self, v):
        self.n += 1
        return Lexact(v)


def main():
    d = json.load(open(SETF))
    import e8_weights as W8
    W8.ECO, W8.PCO = tuple(d["E"]), tuple(d["P"])
    W8.WNP1, W8.WN, W8.WNM1, W8.WD = tuple(d["Wnp1"]), tuple(d["Wn"]), tuple(d["Wnm1"]), tuple(d["Wd"])
    import e8_formulas as FM
    assert FM.W is W8
    # dt from the dense spectrum: |x|max = 2600
    N5 = 5 * n ** 3
    I = np.eye(N5)
    Lm = np.stack([np.asarray(Lexact(jnp.asarray(I[:, k].reshape(5, n, n, n)))).ravel() for k in range(N5)], axis=1)
    lam = np.max(np.abs(np.linalg.eigvals(Lm)))
    dt = 2600.0 / lam
    Xm = dt * Lm
    Em = sum(c * np.linalg.matrix_power(Xm, k) for k, c in enumerate(d["E"]))      # only for cond(E(X))
    poles = [complex(a, b) for a, b in d["poles"]]
    nums = {"P": d["P"], "W0": d["Wn"], "Wm1": d["Wnm1"], "W1": d["Wnp1"], "Wd": d["Wd"]}
    X.WF.update(on=True, E=[float(x) for x in d["E"]], nums=nums, poles=poles, cs=X.residues(nums, poles))
    kfz = [1.2 * k for k in kap]                                   # 'frozen' kappa (20 % off), coupling ignored

    class MH:
        tau = 1e-3
        n_real = n_cplx = real_its = cplx_its = n_Lx = 0

        def __init__(self):
            self.fr, self.fp = [], []
            for p in poles:
                c = np.asarray([1.0 + 0j, -1.0 / p])
                if p.imag == 0:
                    self.fr.append((c.real, None, 1.0 / p.real))
                elif p.imag > 0:
                    self.fp.append((c, None, 1.0 / p, None, None, None, None))

        def _solve(self, z, c, dS, rec):
            s = -c[1]
            Km = np.stack([np.asarray(K(jnp.asarray(e.reshape(n, n, n)), kfz)).ravel()
                           for e in np.eye(n ** 3)], axis=1)
            A = np.diag(D.ravel()) - s * dt * Km                   # S y = D y - s dt K y,  w = D y
            y = np.linalg.solve(A.astype(complex), np.asarray(z[4]).ravel().astype(complex))
            self.n_real += 1
            self.real_its += 7
            w4 = jnp.asarray((D.ravel() * y).reshape(n, n, n))
            if not jnp.iscomplexobj(z):
                w4 = jnp.real(w4)
            return z.at[4].set(w4)
    mh = MH()
    X.WF["cap"] = {"mh": mh}
    R31 = types.SimpleNamespace(F=types.SimpleNamespace(R=types.SimpleNamespace(Lop=Lop)))
    sh = (5, n, n, n)
    un, un1, fn, fn1, u = (jnp.asarray(rng.standard_normal(sh)) for _ in range(5))
    Nu, Ndu = jnp.asarray(rng.standard_normal(sh)), jnp.asarray(rng.standard_normal(sh))
    L = Lop(None, un, "exact")
    Nn, Nn1 = fn - L(un), fn1 - L(un1)
    Fv = FM.F8(L, dt, un, Nn, Nn1)
    G = Fv - FM.Lhs8(L, dt, u, Nu, Ndu)
    w = jnp.asarray(1.0 / (np.max(np.abs(np.asarray(un).reshape(5, -1)), axis=1) * np.sqrt(5.0 * n ** 3))).reshape(
        5, 1, 1, 1)
    nrm = lambda a: float(jnp.sqrt(jnp.sum((a * w) ** 2)))                # noqa: E731
    nrm.w = w
    st = types.SimpleNamespace(norm=nrm, dt=dt, L=L, ops=None, un=un, h={"un": un, "un1": un1, "fn": fn, "fn1": fn1})
    before = (mh.tau, mh.n_real, mh.real_its)
    rec = X._measure(R31, st, u, Fv, (G, {"N": Nu, "Nd": Ndu}))
    after = (mh.tau, mh.n_real, mh.real_its)
    z = np.asarray(G).ravel().astype(complex)                     # reference: -E^-1 G by the PRODUCT of dense factor
    for p in poles:                                                # solves (each well conditioned), not by PF
        z = np.linalg.solve(np.eye(N5) - Xm / p, z)
    GWref = -z.real.reshape(sh)
    out_imag = float(np.max(np.abs(z.imag)) / np.max(np.abs(z.real)))
    out = {"x_max": 2600.0, "cond_E_dense": float(np.linalg.cond(Em)), "record": {k: v for k, v in rec.items()
                                                                                   if k != "solves"},
           "solves": rec["solves"], "restored": before == after, "ref_imag_over_real": out_imag}
    gw_ref = nrm(jnp.asarray(GWref))
    out["G_W_ref"] = gw_ref
    out["G_W_rel_diff_of_norms"] = abs(rec["G_W"] - gw_ref) / gw_ref
    # full-vector comparison: same computation as _measure, returned through a capture of u - acc
    cap = {}
    orig = X._horner

    def hcap(Lx, dtx, cs, v):
        cap["GW"] = v
        return orig(Lx, dtx, cs, v)
    X._horner = hcap
    X._measure(R31, st, u, Fv, (G, {"N": Nu, "Nd": Ndu}))
    X._horner = orig
    out["G_W_rel_err_vector"] = nrm(cap["GW"] - jnp.asarray(GWref)) / gw_ref
    ok = (out["G_W_rel_err_vector"] <= 1e-9 and rec["identity_rel"] <= 1e-9 and rec["solve_rel_max"] <= 1e-10
          and out["restored"])
    out["pass"] = bool(ok)
    json.dump(out, open(os.path.join(HERE, "..", "eform", "toy_wform.json"), "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("cond_E_dense", "G_W_rel_err_vector", "G_W_rel_diff_of_norms", "restored",
                                          "pass")}), {k: rec[k] for k in ("G_E", "G_W", "identity_rel",
                                                                           "solve_rel_max")})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
