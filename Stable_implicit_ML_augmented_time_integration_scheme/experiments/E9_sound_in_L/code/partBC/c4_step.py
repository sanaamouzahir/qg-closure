"""E9 C4: 1D prototype of the implicit-slope step with sound in L (numpy, CPU).

Mirrors e8_step.Step8 (which imports jax and cannot be imported on the laptop):
  L = L_tot = L_ac (+ heat; kappa = 0 in every C4 test, so L_heat = 0), rebuilt every step at u_n (lac1d.Acoustic)
  algebra IMPORTED from the production e8_formulas: F8, Lhs8, NNd, A8 (numpy-compatible, unchanged)
  N(u) = f(u) - L u, Ndot(u) = (f(u + e f(u)) - f(u))/e - L f(u), e = 1e-7 (1 + |u|_2)/|f(u)|_2   (slope = FD, c = 1e-7)
  A v  = E v - dt EW_{n+1}(J_n v - L v) - dt^2 EW_d (J_n - L) J_n v, J_n by FD at u_n (two FD products), f_n reused
  chord u^0 = u^P, A d = Gc(u^k) by FGMRES(10) right-preconditioned with
        M^-1 = five factor solves of (I - gamma dt L_tot) (C3 elimination + Jacobi-CG, tau_cg),   u^{k+1} = u^k + d
  predictor (I - (2/3) dt L_tot) u^P = (2/3)(2 u_n - u_{n-1}/2 + dt (2 N_n - N_{n-1})), FGMRES(10) to tau_P,
        preconditioned by the C3 elimination solve of (I - (2/3) dt L_tot) to tau_cg_pred
  stop S0: |G| <= max(1e-6 |G0|, 10 floor) (S0Rule mirrored verbatim), caps 10 passes / 100 inner iterations
  norm: the production Norm (per-field max of u_n, RMS); FGMRES runs in those scaled variables (as production)
Settings = e8_paths.NEW: tau_P 1e-3, tau_cg_pred 1e-3, tau_in 1e-3, inner_cap 100, outer_cap 10, restart 10, tau_cg 1e-3."""
import numpy as np

import bc_common as B
import euler1d as EU
import lac1d as LA

FM = B.FM
EPS_C = 1e-7
STALL_RATIO = 0.9
CFG = {"tau_P": 1e-3, "tau_cg_pred": 1e-3, "tau_in": 1e-3, "inner_cap": 100, "outer_cap": 10, "restart": 10,
       "tau_cg": 1e-3}


class S0Rule:                       # verbatim logic of e8_step.S0Rule
    def __init__(self, g0, rel=1e-6, fac=10.0):
        self.g0, self.rel, self.fac = float(g0), rel, fac
        self.hist = [float(g0)]
        self.floor = None

    def update(self, g):
        prev = self.hist[-1]
        self.hist.append(float(g))
        if self.floor is None and np.isfinite(g) and np.isfinite(prev) and g >= STALL_RATIO * prev:
            self.floor = float(min(x for x in self.hist if np.isfinite(x)))
        if not np.isfinite(g):
            return False, None
        if g <= self.rel * self.g0:
            return True, "S0_rel1e-6"
        if self.floor is not None and g <= self.fac * self.floor:
            return True, "S0_10x_floor"
        return False, None


def fgmres(apply, precond, b, restart, tol, maxiter):
    """numpy port of e4_krylov.fgmres (Saad Alg. 9.6, MGS, right-preconditioned, x0 = 0, true residual each cycle)."""
    m = restart
    bn = np.linalg.norm(b)
    x = np.zeros_like(b)
    if bn == 0:
        return x, {"its": 0, "status": "ok", "true": 0.0}
    r, beta = b.copy(), bn
    its, status = 0, None
    while True:
        V = [r / beta]
        Z = []
        H = np.zeros((m + 1, m))
        g = np.zeros(m + 1); g[0] = beta
        cs = np.zeros(m); sn = np.zeros(m)
        k = 0
        stop = None
        for j in range(m):
            if its >= maxiter:
                stop = "not_converged"
                break
            z = precond(V[j]); Z.append(z)
            w = apply(z)
            for i in range(j + 1):
                H[i, j] = np.vdot(V[i], w); w = w - H[i, j] * V[i]
            H[j + 1, j] = np.linalg.norm(w)
            its += 1
            if not np.all(np.isfinite(H[:j + 2, j])):
                stop = "nonfinite"
                break
            V.append(w / H[j + 1, j] if H[j + 1, j] > 0 else w)
            for i in range(j):
                t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            rr = np.hypot(H[j, j], H[j + 1, j])
            cs[j], sn[j] = H[j, j] / rr, H[j + 1, j] / rr
            H[j, j], H[j + 1, j] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]; g[j] = cs[j] * g[j]
            k = j + 1
            if abs(g[j + 1]) / bn <= tol:
                break
        if stop == "nonfinite":
            status = "nonfinite"; break
        if k > 0:
            y = np.linalg.solve(np.triu(H[:k, :k]), g[:k])
            x = x + sum(y[i] * Z[i] for i in range(k))
        r = b - apply(x)
        beta = np.linalg.norm(r)
        if not np.isfinite(beta):
            status = "nonfinite"; break
        if beta / bn <= tol:
            status = "ok"; break
        if stop is not None or its >= maxiter:
            status = "not_converged"; break
    return x, {"its": its, "status": status, "true": float(beta / bn)}


class Norm:
    def __init__(self, un, mfloor=None):
        s = np.max(np.abs(un), axis=1)
        if mfloor is not None:            # DIAGNOSTIC variant only: momentum scale floored at rho c (not production)
            s[1] = max(s[1], mfloor)
        s = np.where(s == 0.0, 1.0, s)
        self.w = (1.0 / (s * np.sqrt(un.shape[0] * un.shape[1])))[:, None]

    def __call__(self, x):
        return float(np.linalg.norm(x * self.w))


class Step1D:
    def __init__(self, un, un1, fn, fn1, dt, dx, cfg=CFG, heat=None, recon=None, mfloor=None):
        self.recon = EU.weno5z_left if recon is None else recon
        self.un, self.un1, self.fn, self.fn1 = un, un1, fn, fn1
        self.dt, self.dx, self.c = float(dt), dx, dict(cfg)
        rho, u, p = EU.prim(un)
        self.ac = LA.Acoustic(LA.Background(rho, u, p, dx), heat)
        self.L = self.ac.L
        self.norm = Norm(un, mfloor)
        self.nf = 0
        self.unl2 = float(np.linalg.norm(un))
        self.cg_log = []

    def f(self, u):
        self.nf += 1
        return EU.f_euler(u, self.dx, self.recon)

    def jfd_n(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        e = EPS_C * (1.0 + self.unl2) / nv
        return (self.f(self.un + e * v) - self.fn) / e

    def A(self, v):
        Jv = self.jfd_n(v)
        return FM.A8(self.L, self.dt, v, Jv, self.jfd_n(Jv))

    def Geval(self, u, F):
        fu = self.f(u)
        nfu = np.linalg.norm(fu)
        e = EPS_C * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
        Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else np.zeros_like(fu)
        N, Nd = FM.NNd(self.L, u, fu, Jfu)
        return F - FM.Lhs8(self.L, self.dt, u, N, Nd), fu

    def Minv(self, v):
        z = v
        rec = []
        for _ in range(5):
            z, info = self.ac.factor_solve(z, B.GAMMA_W * self.dt, tol=self.c["tau_cg"])
            rec.append(info["cg_its"])
        self.cg_log.append(rec)
        return z

    def predictor(self, Nn, Nn1):
        dt, w = self.dt, self.norm.w
        b = (2.0 / 3.0) * (2.0 * self.un - 0.5 * self.un1 + dt * (2.0 * Nn - Nn1))
        g = (2.0 / 3.0) * dt
        cg = []

        def P(y):
            z, info = self.ac.factor_solve(y / w, g, tol=self.c["tau_cg_pred"])
            cg.append(info["cg_its"])
            return z * w
        x, rec = fgmres(lambda y: (y / w - g * self.L(y / w)) * w, P, b * w, 10, self.c["tau_P"], 100)
        return x / w, {"fgmres_its": rec["its"], "status": rec["status"], "pc_cg_its": cg}

    def run(self):
        c, dt, L, nrm, w = self.c, self.dt, self.L, self.norm, self.norm.w
        Nn, Nn1 = self.fn - L(self.un), self.fn1 - L(self.un1)
        uP, pinfo = self.predictor(Nn, Nn1)
        F = FM.F8(L, dt, self.un, Nn, Nn1)
        u = uP
        Gk, fu = self.Geval(u, F)
        g0 = nrm(Gk)
        s0 = S0Rule(g0)
        outer = []
        status, fired = "not_converged", "cap_hit"
        for k in range(c["outer_cap"]):
            ncg0 = len(self.cg_log)
            xs, rec = fgmres(lambda x: self.A(x / w) * w, lambda y: self.Minv(y / w) * w, Gk * w, c["restart"],
                             c["tau_in"], c["inner_cap"])
            u = u + xs / w
            Gk, fu = self.Geval(u, F)
            g1 = nrm(Gk)
            st, kind = s0.update(g1)
            outer.append({"k": k + 1, "fgmres_its": rec["its"], "fgmres_status": rec["status"], "G_over_G0": g1 / g0,
                          "cg_its_per_factor": [x for r in self.cg_log[ncg0:] for x in r]})
            if not np.all(np.isfinite(u)) or not np.isfinite(g1):
                status, fired = "nonfinite", "nonfinite"
                break
            if st:
                status, fired = "ok", kind
                break
        inner_hit = any(o["fgmres_its"] >= c["inner_cap"] and o["fgmres_status"] != "ok" for o in outer)
        capped = inner_hit or (fired == "cap_hit")
        allcg = [x for r in self.cg_log for x in r]
        return u, fu, {"status": status, "stop": fired, "passes": len(outer), "outer": outer, "G0": g0,
                       "inner_its_per_pass": [o["fgmres_its"] for o in outer], "capped": capped,
                       "pred": pinfo, "n_f": self.nf, "cg_its_mean_per_factor": float(np.mean(allcg)) if allcg else 0,
                       "n_factor_solves": len(allcg) + len(pinfo["pc_cg_its"]),
                       "cg_its_total": int(sum(allcg) + sum(pinfo["pc_cg_its"]))}
