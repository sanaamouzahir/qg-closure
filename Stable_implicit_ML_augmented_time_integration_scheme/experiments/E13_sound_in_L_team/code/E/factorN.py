"""E13 PART_E Q4: coupled elimination factors for the sound-in-L step with stiff heat (kappa' ALWAYS included).

Factor equation (I - g (L_ac + L_heat)) z = r, L_ac = lac1d at-rest operator (velocity dropped), L_heat = EXACT heat
Jacobian at the state U where L is built (E row only):
    (L_heat v)_E = dH(dT(v)),  dT(v) = a_rho v_rho + a_m v_m + a_E v_E   (exact, from E = rho c_v T + m^2/2rho)
        a_E = 1/(rho c_v),  a_m = -(m/rho)/(rho c_v),  a_rho = (m/rho)^2/(2 rho c_v) - T/rho
    dH(t) = Df[ kf * grad4(t) + c * If(t) ],  c = kappa'(T_f) grad4(T)   (the kappa' part)
Rows rho and m of the factor are explicit in z_E (as in lac1d):  z_m = r_m - g(gam-1) D z_E,  z_rho = r_rho - g D z_m.
Substituting them into the E row gives the EXACT scalar Schur complement (no approximation):
    Sx e = e - g^2 (gam-1) D(h D e) - g dH( a_rho g^2(gam-1) D D e - a_m g(gam-1) D e + a_E e )
    rhs  = r_E - g D(h r_m) + g dH( a_rho (r_rho - g D r_m) + a_m r_m )
lac1d 'sym' drops two things in this equation: the coupling terms (a_rho, a_m, i.e. the g^3 cross term
-g^3(gam-1) K a_rho D D, fourth order, and the third-order a_m term) and kappa' (c).
At rest on a uniform state its symbol is 1 + g^2 (gam-1) h k^2 + g kappa k^2/(rho c_v) + g^3 (gam-1) kappa T k^4 / rho:
the dropped cross term is positive and dominates when both the acoustic and heat parts are large.

Scalar solvers of Sx e = rhs (each one is a factor solve; five per M^-1 as production):
  'sxn' nested : FGMRES(10) on Sx to tol, right-preconditioned by the lac1d 'sym' Jacobi-CG solve of S at tol (equal
                 spectrum to the 3-field arm Sx, which runs FGMRES on I - g L preconditioned by the whole elimination;
                 the scalar form saves the 3-field vectors, the elimination's back substitution and 2 of 3 D6 per iteration)
  'sxh' symmetric part : ONE Jacobi-CG solve with H = (Sx + Sx^T)/2 (Hermitian part, coupling and kappa' inside in
                 symmetric form), exact rhs; no outer Krylov.  Jacobi diagonal of Sx by probing (32 colours, counted).
  'sxj' flat   : GMRES(20) on Sx with the same Jacobi diagonal (no inner CG).
Counters added to StepE.cnt: 'Sx' (one Sx or Sx^T matvec), 'probe' (Sx matvecs used to build the diagonal),
'elim_cpl' (rhs + back substitution of one coupled factor solve: 4 D6 + one dH)."""
import numpy as np

import stepE as SE

EH, LA, CS = SE.EH, SE.LA, SE.CS
GAM = EH.GAM
NCOL = 32


def _Df(fl, dx):
    return (fl - np.roll(fl, 1)) / dx


def _DfT(y, dx):
    return (y - np.roll(y, -1)) / dx


def _g4T(y, dx):
    # transpose of grad4: grad4(v)_i = (v_{i-1} - 27 v_i + 27 v_{i+1} - v_{i+2})/(24 dx)
    return (np.roll(y, -1) - 27.0 * y + 27.0 * np.roll(y, 1) - np.roll(y, 2)) / (24.0 * dx)


def _IfT(y):
    # transpose of face_T: face_T(T)_i = (-T_{i-1} + 9 T_i + 9 T_{i+1} - T_{i+2})/16
    return (-np.roll(y, -1) + 9.0 * y + 9.0 * np.roll(y, 1) - np.roll(y, 2)) / 16.0


class Coupled:
    def __init__(self, step):
        s = self.s = step
        hj = s.hj
        U = hj.U
        rho, m, E = U
        T = hj.T
        self.aE = 1.0 / (rho * EH.CV)
        self.am = -(m / rho) / (rho * EH.CV)
        self.arho = 0.5 * (m / rho) ** 2 / (rho * EH.CV) - T / rho
        self.c = hj.dkf * hj.gT
        self.kf = hj.kf
        self.h = s.ac.bg.h
        self.dx = s.dx
        self.diag = {}
        for k in ("Sx", "probe"):
            s.cnt.setdefault(k, 0)

    def D(self, v):
        return LA.D6(v, self.dx)

    def dH(self, t):
        return _Df(self.kf * EH.grad4(t, self.dx) + self.c * EH.face_T(t), self.dx)

    def dHT(self, y):
        z = _DfT(y, self.dx)
        return _g4T(self.kf * z, self.dx) + _IfT(self.c * z)

    def Sx(self, e, g):
        self.s.cnt["Sx"] += 1
        De = self.D(e)
        a = (GAM - 1.0)
        t = self.arho * (g * g * a) * self.D(De) - self.am * (g * a) * De + self.aE * e
        return e - g * g * a * self.D(self.h * De) - g * self.dH(t)

    def SxT(self, y, g):
        self.s.cnt["Sx"] += 1
        a = (GAM - 1.0)
        w = self.dHT(y)
        dtT = (g * g * a) * self.D(self.D(self.arho * w)) + (g * a) * self.D(self.am * w) + self.aE * w
        return y - g * g * a * self.D(self.h * self.D(y)) - g * dtT

    def H(self, e, g):
        return 0.5 * (self.Sx(e, g) + self.SxT(e, g))

    def rhs(self, r, g):
        rm = r[1]
        rr = r[0] - g * self.D(rm)
        return r[2] - g * self.D(self.h * rm) + g * self.dH(self.arho * rr + self.am * rm)

    def back(self, r, e, g):
        zm = r[1] - g * (GAM - 1.0) * self.D(e)
        zr = r[0] - g * self.D(zm)
        return np.stack([zr, zm, e])

    def jdiag(self, g):
        key = float(g)
        if key not in self.diag:
            N = self.h.size
            d = np.zeros(N)
            for col in range(NCOL):
                e = np.zeros(N); e[col::NCOL] = 1.0
                self.s.cnt["probe"] += 1
                y = self.Sx(e, g)
                self.s.cnt["Sx"] -= 1
                d[col::NCOL] = y[col::NCOL]
            assert np.all(d > 0), "Jacobi diagonal of Sx not positive"
            self.diag[key] = d
        return self.diag[key]

    # ---------------------------------------------------------------- factor solves
    def solve(self, r, g, tol, mode, maxit=300):
        s = self.s
        b = self.rhs(r, g)
        if mode == "sxn":
            e, rec = CS.fgmres(lambda x: self.Sx(x, g), lambda q: self._cg_sym(q, g, tol), b, 10, tol, maxit)
            s.fx_its.append(rec["its"])
        elif mode == "sxj":
            d = self.jdiag(g)
            e, rec = CS.fgmres(lambda x: self.Sx(x, g), lambda q: q / d, b, 20, tol, maxit)
            s.fx_its.append(rec["its"])
        elif mode == "sxh":
            e = self._cg_H(b, g, tol)
        else:
            raise ValueError(mode)
        return self.back(r, e, g)

    def _cg_sym(self, q, g, tol):
        s = self.s
        x, its, _, _ = s.ac.cg(q, g, tol)
        s.cnt["Sel"] += its
        s.cg_its.append(its)
        return x

    def _cg_H(self, b, g, tol, maxit=3000):
        s = self.s
        d = self.jdiag(g)
        x = np.zeros_like(b); r = b.copy(); z = r / d; p = z.copy(); rz = r @ z; bn = np.linalg.norm(b); k = 0
        while k < maxit and np.linalg.norm(r) > tol * bn and np.isfinite(rz):
            q = self.H(p, g)
            pq = p @ q
            if pq <= 0:
                s.cnt.setdefault("H_negcurv", 0)
                s.cnt["H_negcurv"] += 1
                break
            al = rz / pq
            x = x + al * p; r = r - al * q; z = r / d; rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2; k += 1
        s.cg_its.append(k)
        return x


class StepEn(SE.StepE):
    """StepE with three extra M options: 'elim_sxn', 'elim_sxh', 'elim_sxj' (five coupled-elimination factor solves)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for kk in ("Sx", "probe", "elim_cpl"):
            self.cnt.setdefault(kk, 0)
        if self.c["M"].startswith("elim_sx") and self.c["M"] != "elim_x":
            self.cp = Coupled(self)

    def Minv(self, v):
        mode = self.c["M"]
        if not (mode.startswith("elim_sx") and mode != "elim_x"):
            return super().Minv(v)
        g = SE.B.GAMMA_W * self.dt
        z = v
        for _ in range(5):
            self.cnt["elim_cpl"] += 1
            z = self.cp.solve(z, g, self.c["tau_cg"], mode[5:])
        return z
