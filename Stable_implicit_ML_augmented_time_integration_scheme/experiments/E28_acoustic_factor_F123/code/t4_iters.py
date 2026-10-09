"""E28 T4 tasks 2 and 3: the complex-shifted scalar solves of mu(B)^-1 in isolation, on real 1D states.

Operators: code/t6_f2_elim.py (T6 stream, the single source of the L_ac definition): F1 = heat-consistent at rest,
F2 = Doppler-aware (Galilean boost of the at-rest matrix to the local velocity; its shifted solve eliminates to a
scalar equation on the momentum with ONE nested advection-shift inverse P^-1 per S application).  F2 == F1 exactly at
u = 0, so F2 is run on the moving states only.  Shifts r1, r2 = ws.mu_roots (option B: 2.416667 +- 1.469599 i).
Each row = ONE shifted solve (B - r I) x = q: S m = rhs, then back-substitution.

States (E13 PART_E 1D setup, N = 128, dx = 1/128, gamma 5/3, R 0.6; T1 library e28_precond.build_state, plus E13's
heater): wave_rest_h30 ('uniform'), heater (E13 'heater': T contrast 500x, kap0 0.216), spot_rest_h30,
spot_m03_h30 (heated moving spot), wave_m03_h30, wave_m07_h30 (flowing wave).  u_n = the T1 start pair's u_n at that
dt (SSP-RK3 from U0, linear-weight f).
CFL = (c + |u|) dt / dx, in {0.5, 1, 2, 3, 4, 6, 8, 12, 16}.  dt = CFL dx / max(c + |u|).
Blend w in {0, 0.25, 0.5, 0.75, 0.97, 1, 'hc'} ('hc' = cellwise s/(1+s), s = dt |diag L_EE|; = 0 without heat).
Right-hand sides q: 'random' (3-field standard normal, seed by cell), 'G0' (H^-1 G0: the first vector the F1/F2
product hands to mu^-1 in an isolated inner solve: T1 Step28.first_residual, then the heat-only factor; physical
variables).
Scalar methods: 'gmres' = right-preconditioned restarted GMRES(30) with the Z vectors stored (flexible; T6 _gmres),
'cocg' = conjugate-orthogonal CG (bilinear form; valid only for complex-symmetric S: F1 on uniform coefficients;
breakdown -> its < 0, recorded).  maxit 2000 S-matvecs.
Conditioners (task 3): 'none'; 'jacobi' (diagonal of S, T6 jacobi_diag; exact for F1, omits the P^-1 terms for F2);
'fft' (circulant inverse of S built at the MEAN coefficients: cell-mean of the 3x3 Ahat, applied by FFT; exact
inverse for uniform coefficients); 'rsLU' (real-shifted surrogate S(|r|) (same elimination with the real shift |r|)
inverted exactly by sparse/dense LU: the ideal real-shifted conditioner, labelled reference); 'rsK' (the same
surrogate solved inexactly by real Krylov to rel. 1e-1: Jacobi-PCG for F1, GMRES(30) for F2; real matvecs counted
separately as 'n_Sr'; variable -> outer scalar GMRES is flexible).
Usage: python t4_iters.py --task iters|cond [--states a,b] [--tag X]  -> results/T4/<task>_<tag>.jsonl (resumable)"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e28_precond as P1  # noqa: E402  (T1 library, read-only)
import t6_f2_elim as T6  # noqa: E402  (T6 library, read-only)

EH, LA, PB = P1.EH, P1.LA, P1.PB
RES = os.path.join(E28, "results", "T4")
os.makedirs(RES, exist_ok=True)
CFLS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16)
WS_LIST = (0.0, 0.25, 0.5, 0.75, 0.97, 1.0, "hc")
STATES = ("wave_rest_h30", "heater", "spot_rest_h30", "spot_m03_h30", "wave_m03_h30", "wave_m07_h30")
MAXIT = 2000


def get_state(name):
    if name == "heater":
        P = PB.build("heater", 128)
        st = dict(P)
        st.update(name="heater", desc="E13 heater: T = 1e-3 + 0.5 exp(-((x-0.5)/0.08)^2), p = 6e-4, u = 0, kap0 0.216",
                  mach=0.0, moving=False, tau_in=3e-2, heat_ratio=None)
        return st
    return P1.build_state(name, 128)


class Cell:
    """u_n, the heat-only step pieces and the G0 vector at (state, CFL)."""
    _cache = {}

    def __init__(self, sname, cfl, ws):
        st = get_state(sname)
        self.st, self.cfl = st, cfl
        self.dt = P1.dt_of_cfl(st, cfl)
        self.dx, self.kap0 = st["dx"], st["kap0"]
        un1, un, _ = P1.start_pair(st, self.dt)
        self.un = un
        fn, fn1 = P1.f_lin(un, self.dx, self.kap0), P1.f_lin(un1, self.dx, self.kap0)
        self.step = P1.Step28(un, un1, fn, fn1, self.dt, self.dx, self.kap0, ws)
        G0, _, _ = self.step.first_residual()
        H = self.step.make_prec("H")
        self.q_G0 = H.apply(G0)
        self.G0_finite = bool(np.all(np.isfinite(self.q_G0)))
        if not self.G0_finite:
            # classified non-finite: the step's predictor state has negative pressure (heater at CFL >= 1, see LOG);
            # substitute right side 'dtf' = H^-1 (dt f(u_n)) (physically shaped, finite), labelled as such
            self.q_G0 = H.apply(self.dt * fn)
        rng = np.random.default_rng(zlib.crc32(("%s|%g" % (sname, cfl)).encode()))
        self.q_rand = rng.standard_normal((3, un.shape[1]))


def mean_co(co):
    """A copy of the coefficient object with every cell's Ahat replaced by the cell-mean Ahat (constant coefficients)."""
    import copy
    cm = copy.copy(co)
    cm.A = np.broadcast_to(co.A.mean(axis=0), co.A.shape).copy()
    cm.a22_zero = bool(np.all(cm.A[:, 2, 2] == 0.0))
    cm._P = {}
    return cm


class Conditioners:
    def __init__(self, co, r):
        self.co, self.r = co, complex(r)
        self.n_Sr = 0
        self._fft = None
        self._rs = None
        self._rslu = None
        self.setup_s = {}

    def jacobi(self, sh):
        dg = sh.jacobi_diag()
        return lambda v: v / dg

    def fft(self):
        if self._fft is None:
            t0 = time.perf_counter()
            cm = mean_co(self.co)
            shm = T6._Shift(cm, self.r)
            e0 = np.zeros(self.co.N, complex); e0[0] = 1.0
            col = shm.S(e0)                                   # first column of the circulant S
            lam = np.fft.fft(col)
            self._fft = lam
            self.setup_s["fft"] = time.perf_counter() - t0
            self.fft_minabs = float(np.min(np.abs(lam)))
        lam = self._fft
        return lambda v: np.fft.ifft(np.fft.fft(v) / lam)

    def _rs_shift(self):
        if self._rs is None:
            self._rs = T6._Shift(self.co, abs(self.r))
        return self._rs

    def rsLU(self):
        if self._rslu is None:
            t0 = time.perf_counter()
            Sm = self._rs_shift().Smat()
            Sm = Sm.real.copy() if not sp.issparse(Sm) else sp.csc_matrix(np.ascontiguousarray(Sm.toarray().real))
            self._rslu = spla.splu(sp.csc_matrix(Sm)) if sp.issparse(Sm) else None
            self._rsdense = None if sp.issparse(Sm) else np.linalg.inv(Sm)
            self.setup_s["rsLU"] = time.perf_counter() - t0
        if self._rslu is not None:
            lu = self._rslu
            return lambda v: lu.solve(v.real.copy()) + 1j * lu.solve(v.imag.copy())
        Mi = self._rsdense
        return lambda v: Mi @ v

    def rsK(self, tol=1e-1):
        rs = self._rs_shift()
        co = self.co

        def Sr(x):
            self.n_Sr += 1
            return np.real(rs.S(x.astype(complex)))
        if co.a22_zero:                                       # F1: Jacobi-PCG on the real SPD-like surrogate
            dg = np.real(rs.jacobi_diag())

            def pcg(b):
                x = np.zeros_like(b); r = b.copy(); z = r / dg; p = z.copy(); rz = r @ z
                bn = np.linalg.norm(b); k = 0
                while np.linalg.norm(r) > tol * bn and k < 500:
                    q = Sr(p); k += 1
                    al = rz / (p @ q)
                    x = x + al * p; r = r - al * q; z = r / dg; rz2 = r @ z
                    p = z + (rz2 / rz) * p; rz = rz2
                return x
            return lambda v: pcg(v.real) + 1j * pcg(v.imag)

        def gm(b):
            x, _, _ = T6._gmres(Sr, b, tol, None, 30, 500)
            return np.real(x)
        return lambda v: gm(v.real) + 1j * gm(v.imag)


def one_solve(co, r, q, method, cond_name, tol):
    """ONE shifted solve (B - r I) x = q; returns record (its, matvecs, n_P, real matvecs, wall, true residual)."""
    sh = T6._Shift(co, r)
    cd = Conditioners(co, r)
    t0 = time.perf_counter()
    C = None
    if cond_name == "jacobi":
        C = cd.jacobi(sh)
    elif cond_name == "fft":
        C = cd.fft()
    elif cond_name == "rsLU":
        C = cd.rsLU()
    elif cond_name == "rsK":
        C = cd.rsK()
    t_setup = time.perf_counter() - t0
    qc = np.asarray(q, complex)
    t1 = time.perf_counter()
    b = sh.rhs(qc)
    if method == "cocg":
        m, its, rel = T6._cocg(sh.S, b, tol, C, MAXIT)
    else:
        m, its, rel = T6._gmres(sh.S, b, tol, C, 30, MAXIT)
    x = sh.back(qc, m)
    wall = time.perf_counter() - t1
    nS_solver, nP = sh.n_S, sh.n_P
    Bx = T6.B_matvec(co, x)
    true = float(np.linalg.norm(Bx - r * x - qc) / np.linalg.norm(qc))
    return {"its": int(its), "breakdown": bool(its < 0), "nS": int(nS_solver), "nP": int(nP), "nSr": int(cd.n_Sr),
            "rel_scalar": float(rel), "true_rel": true, "finite": bool(np.all(np.isfinite(x))),
            "wall": wall, "setup": t_setup, "fft_minabs": getattr(cd, "fft_minabs", None)}


def load_done(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=("iters", "cond"))
    ap.add_argument("--states", default=",".join(STATES))
    ap.add_argument("--tag", default="a")
    ap.add_argument("--cfls", default=",".join(str(c) for c in CFLS))
    a = ap.parse_args()
    ws = P1.get_ws()
    out = os.path.join(RES, "%s_%s.jsonl" % (a.task, a.tag))
    done = load_done(out)
    fh = open(out, "a")
    for sname in a.states.split(","):
        for cfl in [float(c) for c in a.cfls.split(",")]:
            cell = None
            st = get_state(sname)
            forms = ("F1", "F2") if st["mach"] > 0 else ("F1",)
            wlist = WS_LIST if a.task == "iters" else ("hc",)
            for form in forms:
                for wv in wlist:
                    if a.task == "iters":
                        combos = [(m, "jacobi", tol) for m in ("gmres", "cocg") for tol in (1e-3,)]
                        if wv == "hc":
                            combos += [("gmres", "jacobi", 1e-6), ("cocg", "jacobi", 1e-6)]
                    else:
                        combos = ([("gmres", c, 1e-3) for c in ("none", "jacobi", "fft", "rsLU", "rsK")]
                                  + [("cocg", c, 1e-3) for c in ("none", "jacobi", "fft")])
                    for rname0 in ("G0", "random"):
                        for (meth, cn, tol) in combos:
                            rname = rname0
                            if rname0 == "G0" and sname == "heater":
                                if cell is None:
                                    cell = Cell(sname, cfl, ws)
                                if not cell.G0_finite:
                                    rname = "dtf"      # G0 non-finite (predictor p < 0): substitute, labelled
                            key = "|".join(str(x) for x in (sname, cfl, form, wv, rname, meth, cn, tol))
                            if key in done:
                                continue
                            if cell is None:
                                cell = Cell(sname, cfl, ws)
                            w = None if wv == "hc" else wv
                            co = T6.build_lac(cell.un, cell.dt, cell.dx, form, ws, kap0=cell.kap0, w=w)
                            q = cell.q_G0 if rname in ("G0", "dtf") else cell.q_rand
                            recs = []
                            for ir, r in enumerate(ws.mu_roots):
                                rec = one_solve(co, r, q, meth, cn, tol)
                                rec["shift"] = ir + 1
                                recs.append(rec)
                            row = {"key": key, "weights": ws.name, "state": sname, "cfl": cfl, "form": form,
                                   "w": wv, "w_mean": float(np.mean(co.w)), "w_min": float(np.min(co.w)),
                                   "w_max": float(np.max(co.w)), "rhs": rname, "method": meth, "cond": cn, "tol": tol,
                                   "dt": cell.dt, "dt_over_hrk3": cell.dt / st["h_rk3"], "dx": cell.dx,
                                   "shifts": recs}
                            fh.write(json.dumps(row) + "\n"); fh.flush()
                            print("%s  its %s  true %.1e/%.1e" % (key, [x["its"] for x in recs], recs[0]["true_rel"],
                                                                 recs[1]["true_rel"]), flush=True)
    fh.close()


if __name__ == "__main__":
    main()
