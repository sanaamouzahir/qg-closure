"""X4 E-form vs W-form audit (Sanaa 2026-10-15 ~18:30), task 2(b) laptop part: the heat block of the real strong-heater
state H1_128 (E35 cost_step_count_run_stats/states/H1_128, t = 1.1000020 = the E31 t0 of OURS|H1_128), 128^3, float64,
numpy (WSL ~/venvs/u1wsl; jax not needed).

MODEL (declared, one restriction): the heat block alone, N = 0.  Energy row w, X w = dt L_EE w, L_EE w = K4(w / D) =
the production frozen-kappa operator e6_core ScalarAny.Lk through the X3 numpy twin (x3_heatpc.K4, checked against the
production source text in X3 check_item1 U2), kappa faces at u_n.  Locked weights pe_pfloor read from the set JSON.
Step:  E(X) u = P(X) u_n   (E-form, as e8_formulas.Lhs8 / F8: Horner, never divided by E)
       u = (P/E)(X) u_n    (W-form; for N = 0 the W-form residual G_W = u - (P/E) u_n = u - u* exactly).
Norm: the energy-row part of the production Norm (e8_scheme.Norm): |v| = ||v||_2 / (max|u_n,E| sqrt(5 N_cell)).
Per M in {450, 1000, 2600} (dt = M h_RK3, h_RK3 = 2.802058165838502e-06):
  1. |x|_max = dt lam_max(L_EE) (power iteration, 60 its; Rayleigh quotient of the last iterate).
  2. u* by the W-form partial fractions  u* = sum_j c_j (I - X/p_j)^-1 u_n  (c_j residues of P/E; conjugate pair ->
     2 Re), each shifted solve by MG-preconditioned GMRES to 1e-12 (true residual); INDEPENDENT check (L008): u* by the
     production product form E^-1 (P(X) u_n) (real factor, then each pair by 2 Re[A (I - X/p)^-1 z], A = 1/(1 - p/p*),
     o1_gpu.make_mheat_r2) -- two different code paths must agree.
  3. Horner rounding of the E-form residual: G_E(v) = E(X) v - P(X) u_n evaluated in float64 (production order) and in
     long double (80-bit, eps 1.1e-19) at v = u*; delta = fl64 - ld.  Reported: |E(X) u*|, |delta| (= the floor the
     stop rule can see at the exact solution), |E^-1 delta| (= what that floor is in the W-form / in the solution).
  4. Emulated production solve, E-form: predictor u^P from (I - X) u^P = u_n (Jacobi-PCG 1e-3; stand-in for SBDF2),
     outer passes of right-preconditioned FGMRES(10) on A = E(X) (Horner), tau_in 3e-2 (heater), cap 100, M = the
     production product-form E^-1 with Jacobi-PCG/COCG at tau 1e-3 per factor; after each pass the true G_E (Horner)
     and the true W residual |u - u*|.  10 passes regardless; the pass where the guard |G_E| <= 1e-3 |G_E0| would
     stop is marked.
    python x4_eform_state.py [M ...]   -> ../eform/state_H1_128.json (rewritten after every M)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
X3D = os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc")
sys.path.insert(0, X3D)
import check_item1 as CK  # noqa: E402  (load_state: the H1_128 state, kappa faces by the production source text)
import x3_heatpc as X3  # noqa: E402  (K4 / S4_np / jacobi_diag_np / pcg_np / mg_vcycle_np twins)

SETF = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")
OUT = os.path.join(HERE, "..", "eform", "state_H1_%s%s.json" % (os.environ.get("X4_GRID", "128"), "_dts" + os.environ["X4_DTSCALE"] if os.environ.get("X4_DTSCALE") else ""))
H = CK.H_RK3
LD = np.longdouble


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def poly(c, x):
    return sum(ci * x ** k for k, ci in enumerate(c))


def gmres(Aop, Mop, b, tol, maxit=400, m=30):
    """Right-preconditioned restarted GMRES (complex-capable), stop on the TRUE residual |b - A x| <= tol |b|."""
    bn = np.linalg.norm(b)
    x = np.zeros_like(b)
    its = 0
    while its < maxit:
        r = b - Aop(x)
        rn = np.linalg.norm(r)
        if rn <= tol * bn:
            return x, its, rn / bn
        V = [r / rn]
        Z = []
        Hm = np.zeros((m + 1, m), dtype=complex)
        g = np.zeros(m + 1, dtype=complex)
        g[0] = rn
        k = 0
        for k in range(m):
            z = Mop(V[k])
            Z.append(z)
            w = Aop(z)
            for i in range(k + 1):
                Hm[i, k] = np.vdot(V[i], w)
                w = w - Hm[i, k] * V[i]
            Hm[k + 1, k] = np.linalg.norm(w)
            its += 1
            y, *_ = np.linalg.lstsq(Hm[:k + 2, :k + 1], g[:k + 2], rcond=None)
            res = np.linalg.norm(g[:k + 2] - Hm[:k + 2, :k + 1] @ y)
            if Hm[k + 1, k] == 0 or res <= 0.3 * tol * bn or its >= maxit:
                break
            V.append(w / Hm[k + 1, k])
        dx = sum(yi * zi for yi, zi in zip(y, Z))
        x = x + (dx.real if not np.iscomplexobj(b) else dx)
    r = b - Aop(x)
    return x, its, np.linalg.norm(r) / bn


class Heat:
    def __init__(self, grid=128):
        u, T, kf, D, dx, ns, info = CK.load_state(grid)
        self.info = info
        self.un = u[4].copy()
        self.kf, self.D, self.dx = kf, D, dx
        self.kfL = tuple(k.astype(LD) for k in kf)
        self.DL = D.astype(LD)
        self.dxL = tuple(LD(d) for d in dx)
        self.ncell = int(np.prod(D.shape))
        self.scale = float(np.max(np.abs(u[4])))
        self.nL = 0
        d = json.load(open(SETF))
        self.E, self.P = [float(v) for v in d["E"]], [float(v) for v in d["P"]]
        self.poles = [complex(a, b) for a, b in d["poles"]]
        self.real_poles = [p.real for p in self.poles if p.imag == 0.0]
        self.up_poles = [p for p in self.poles if p.imag > 0.0]

    def nrm(self, v):
        return float(np.linalg.norm(v)) / (self.scale * math.sqrt(5.0 * self.ncell))

    def L(self, w):                       # L_EE w = K4(w / D)  (e6_core._poly_B: dt K(Pm, acc / D))
        self.nL += 1
        return X3.K4(np, self.kf, self.dx, w / self.D)

    def L_ld(self, w):
        return X3.K4(np, self.kfL, self.dxL, w / self.DL)

    def horner(self, c, v, dt, ld=False):
        """e8_formulas.horner order: acc = c_deg v; acc = c_k v + dt L(acc)."""
        Lop = self.L_ld if ld else self.L
        dtv = LD(dt) if ld else dt
        cc = [LD(x) for x in c] if ld else c
        acc = cc[-1] * v
        for k in range(len(c) - 2, -1, -1):
            acc = cc[k] * v + dtv * Lop(acc)
        return acc

    # ---- shifted factor (I - X/p) w = b  <=>  S4(c0 = 1, c1dt = -dt/p) y = b, w = D y
    def fac_solve(self, p, dt, b, tol, kind):
        c1dt = -dt / p
        S = lambda y: X3.S4_np(self.kf, self.D, self.dx, 1.0, c1dt, y)          # noqa: E731
        if kind == "tight":
            Mg, levs, st = X3.mg_vcycle_np(self.kf, self.D, self.dx, 1.0, c1dt, fine_op="S2")
            y, its, rel = gmres(S, Mg, b, tol, m=12)
        else:                                                                   # production: Jacobi (CO)CG
            dS = X3.jacobi_diag_np(self.kf, self.D, self.dx, 1.0, c1dt)
            y, its, rel, _ = X3.pcg_np(S, lambda r: r / dS, b, np.zeros_like(b), tol, 3000)
        self.nL += its + 1
        return self.D * y, its, rel

    def Einv_prod(self, z, dt, tol, kind, rec=None):
        """Production product form (o1_gpu.make_mheat_r2, form 'pf', factor-only): real factor, then each conjugate
        pair by 2 Re[A (I - X/p)^-1 z], A = 1/(1 - p/p*)."""
        for r in self.real_poles:
            z, its, rel = self.fac_solve(r, dt, z, tol, kind)
            if rec is not None:
                rec.append(its)
        for p in self.up_poles:
            A = 1.0 / (1.0 - p / np.conj(p))
            y, its, rel = self.fac_solve(p, dt, z.astype(complex), tol, kind)
            z = 2.0 * np.real(A * y)
            if rec is not None:
                rec.append(its)
        return z

    def ratio_pf(self, num, v, dt, tol):
        """W-form: (num/E)(X) v = sum_j c_j (I - X/p_j)^-1 v, c_j = num(p_j) / prod_{i!=j}(1 - p_j/p_i)."""
        out = np.zeros_like(v)
        for p in self.real_poles + self.up_poles:
            c = poly(num, p) / np.prod([1.0 - p / q for q in self.poles if q != p])
            y, its, rel = self.fac_solve(p, dt, v.astype(complex) if p.imag else v, tol, "tight")
            out = out + (c * y).real * (1.0 if p.imag == 0 else 2.0)
        return out

    def lam_max(self, its=60):
        rng = np.random.default_rng(3)
        v = rng.standard_normal(self.un.shape)
        v /= np.linalg.norm(v)
        lam = 0.0
        for _ in range(its):
            w = self.L(v)
            lam = float(np.vdot(v, w))
            v = w / np.linalg.norm(w)
        return lam


def run_M(hb, M):
    scale = float(os.environ.get("X4_DTSCALE", "1"))   # coarse-grid runs: dt x (128/grid)^2 keeps the 128^3 x-range
    dt = M * H * scale
    row = {"M": M, "dt": dt, "dt_scale": scale}
    t0 = time.perf_counter()
    lam = hb.lam_max()
    row["lam_max_L"] = lam
    row["x_max"] = dt * lam
    row["absE_at_xmax"] = abs(poly(hb.E, dt * lam))
    log("M=%d |x|max=%.1f |E(xmax)|=%.2e" % (M, abs(dt * lam), row["absE_at_xmax"]))
    un = hb.un
    # 2. u* two independent ways
    us = hb.ratio_pf(hb.P, un, dt, 1e-12)
    Fh = hb.horner(hb.P, un, dt)
    us2 = hb.Einv_prod(Fh, dt, 1e-12, "tight")
    row["ustar_pf_vs_prod_rel"] = hb.nrm(us - us2) / hb.nrm(us)
    row["ustar_norm"] = hb.nrm(us)
    row["un_norm"] = hb.nrm(un)
    log("  u* PF vs product form rel %.2e" % row["ustar_pf_vs_prod_rel"])
    # 3. Horner rounding of G_E at u*
    G64 = hb.horner(hb.E, us, dt) - Fh
    usL = us.astype(LD)
    GL = hb.horner(hb.E, usL, dt, ld=True) - hb.horner(hb.P, un.astype(LD), dt, ld=True)
    delta = (G64.astype(LD) - GL).astype(np.float64)
    EuL = hb.horner(hb.E, usL, dt, ld=True).astype(np.float64)
    row["norm_E_ustar"] = hb.nrm(EuL)
    row["G_E64_at_ustar"] = hb.nrm(G64)
    row["G_Eld_at_ustar"] = hb.nrm(GL.astype(np.float64))
    row["delta_horner"] = hb.nrm(delta)
    row["eps_times_norm_E_ustar"] = float(np.finfo(np.float64).eps) * row["norm_E_ustar"]
    Einv_delta = hb.Einv_prod(delta, dt, 1e-10, "tight")
    row["Einv_delta"] = hb.nrm(Einv_delta)
    row["Einv_delta_over_ustar"] = row["Einv_delta"] / row["ustar_norm"]
    log("  |E u*|=%.2e  |G_E64(u*)|=%.2e  |G_Eld(u*)|=%.2e  |delta|=%.2e  |E^-1 delta|=%.2e"
        % (row["norm_E_ustar"], row["G_E64_at_ustar"], row["G_Eld_at_ustar"], row["delta_horner"], row["Einv_delta"]))
    del G64, GL, delta, EuL, usL, Einv_delta
    # 4. emulated production solve (E-form, right-preconditioned FGMRES(10), M = product form at tau 1e-3)
    dS1 = X3.jacobi_diag_np(hb.kf, hb.D, hb.dx, 1.0, -dt)
    S1 = lambda y: X3.S4_np(hb.kf, hb.D, hb.dx, 1.0, -dt, y)                      # noqa: E731
    y, its_p, _, _ = X3.pcg_np(S1, lambda r: r / dS1, un, np.zeros_like(un), 1e-3, 3000)
    u = hb.D * y
    A = lambda z: hb.horner(hb.E, z, dt)                                            # noqa: E731
    cg = []
    pck = os.environ.get("X4_PCKIND", "prod")       # 'prod' = Jacobi (CO)CG 1e-3 (production kernel); 'tight' = MG-GMRES 1e-3
    Mop = lambda z: hb.Einv_prod(z, dt, 1e-3, pck, cg)                              # noqa: E731
    G = Fh - A(u)
    g0 = hb.nrm(G)
    passes = [{"pass": 0, "G_E": g0, "G_W_true": hb.nrm(u - us)}]
    guard_pass = None
    for k in range(1, int(os.environ.get("X4_PASSES", "10")) + 1):
        d, its, rel = gmres(A, Mop, G, 3e-2, maxit=100, m=10)
        u = u + d
        G = Fh - A(u)
        ge, gw = hb.nrm(G), hb.nrm(u - us)
        passes.append({"pass": k, "G_E": ge, "G_E_over_G0": ge / g0, "G_W_true": gw, "G_W_over_ustar": gw /
                       row["ustar_norm"], "gmres_its": its, "d_norm": hb.nrm(d)})
        if guard_pass is None and ge <= 1e-3 * g0:
            guard_pass = k
        log("  pass %d |G_E|=%.3e (/G0 %.2e) |u-u*|=%.3e its=%d |d|=%.2e" % (k, ge, ge / g0, gw, its, hb.nrm(d)))
    row["emulated_solve"] = {"factor_solver": pck, "predictor": "implicit Euler (I - X) u^P = u_n, Jacobi-PCG 1e-3 (%d its)" % its_p,
                             "G_E0": g0, "passes": passes, "guard_1e-3_stops_at_pass": guard_pass,
                             "factor_cg_its_total": int(sum(cg)), "factor_solves": len(cg)}
    gp = passes[guard_pass] if guard_pass else None
    if gp is not None:
        row["at_guard_stop"] = {"G_E": gp["G_E"], "G_W_true": gp["G_W_true"], "G_W_over_ustar": gp["G_W_over_ustar"]}
    row["wall_s"] = time.perf_counter() - t0
    return row


def main():
    Ms = [int(a) for a in sys.argv[1:]] or [450, 1000, 2600]
    grid = int(os.environ.get("X4_GRID", "128"))
    hb = Heat(grid)
    out = {"state": hb.info, "model": "heat block only (N = 0), frozen-kappa L_EE at u_n, pe_pfloor", "rows": []}
    if os.path.exists(OUT):
        try:
            prev = json.load(open(OUT))
            out["rows"] = [r for r in prev.get("rows", []) if r["M"] not in Ms]
        except Exception:                                                       # noqa: BLE001
            pass
    for M in Ms:
        out["rows"].append(run_M(hb, M))
        out["rows"].sort(key=lambda r: r["M"])
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(out, open(OUT + ".tmp", "w"), indent=1, default=float)
        os.replace(OUT + ".tmp", OUT)
    log("done")


if __name__ == "__main__":
    main()
