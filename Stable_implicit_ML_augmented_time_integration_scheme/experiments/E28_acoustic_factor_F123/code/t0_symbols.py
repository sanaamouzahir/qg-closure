"""E28 T0: symbol reconciliation (no marches).  ONE shared definition set (DEFAULT below); every other definition is
a single, named swap from it (the reconciliation ladder).

DEFAULT definition set (stated at the top of results/T0/T0_tables.md):
  gas      : the 1D mirror's gamma = 5/3, R = 0.6 (c_v = 0.9); uniform background rho = 1, p = 0.6 (T = 1, c = 1),
             velocity u = Mach * c.
  CFL      : acoustic CFL = (c + |u|) dt / dx.
  J        : linear-weight (optimal WENO weights 1/10, 6/10, 3/10 = upwind-5) characteristic reconstruction + HLLC,
             linearised at the uniform state: J(theta) = -(i s6(theta)/dx) A(u) - (d6(theta)/dx) |A(u)|,
             s6 = (45 sin t - 9 sin 2t + sin 3t)/30, d6 = (2/15)(1 - cos t)^3, A(u) = Euler flux Jacobian at the local
             velocity (Doppler), |A| = R |Lambda| R^-1 (Roe-matrix dissipation; at a uniform state HLLC linearises to
             it).  Cross-checked against FD columns of the real 1D f (E13 euler1dh.f_euler with linear5_left).
  heat     : the code's stencil (E13 euler1dh.Lk / HeatJac): 4th-order face gradient grad4, CENTRAL4 face kappa, FV
             difference; symbol G(t) = -(sin(t/2)/6)(27 sin(t/2) - sin(3t/2)) (diag -27/12, grid scale -14/3);
             L_heat acts on T = (E - m^2/(2 rho))/(rho c_v): energy row = kappa G/dx^2 [u^2/(2 rho c_v) - T/rho,
             -u/(rho c_v), 1/(rho c_v)] (rho- and m-coupling in; kappa' = 0 at uniform T).
             r_h := |lambda_heat|max dx / c, |lambda_heat|max = max_t |L_EE(t)| = kappa (14/3)/(dx^2 rho c_v).
  chord    : production A8 with the WeightSet: A = E(X) - dt W1(X) J - dt^2 Wd(X) J (J + L), X = dt L.
  w        : s = dt |diag L_EE| = dt kappa (27/12)/(dx^2 rho c_v), w = s/(1+s).
  forms    : heat-only M = E(X);  F1 M = E(X) mu(B1);  F2 M = E(X) mu(B2);  F3 M = A_lin = E(X) - W1(X) B - Wd(X) B (X+B)
             with B = the ADIABATIC (w = 0) operator at rest ('F3/F1') or boosted to u ('F3/F2' = central-6 Euler
             Jacobian): heat enters A_lin through X already (T0 finding: the heat-consistent B inside A_lin is worse);  B = dt L_ac, L_ac = -(i s6/dx) Ahat (D6 symbol), Ahat from
             t6_f2_elim.ahat_cells ('F1' at rest, 'F2' Galilean-boosted to u).  M^-1 = mu^-1 E^-1 for products.
  number   : min over theta in (0, pi] (1024 points) of min Re eig(M^-1 A); also max |eig| and spread = max|eig|/min|eig|.
Usage: python t0_symbols.py -> results/T0/T0_tables.json + T0_tables.md (+ dense check, ladder)."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
import t6_f2_elim as T6  # noqa: E402
import e28_weights as WTS  # noqa: E402

EH, LA = T6.EH, T6.LA
E28 = os.path.dirname(HERE)
RES = os.path.join(E28, "results", "T0")
NT = 1024
DXS = 1.0 / 64          # dx (symbols scale out; kept equal to E18's N = 64)

DEFAULT = dict(gamma=EH.GAM, R=EH.RGAS, cfl="c+u", heat="code", coupling=True, wmeas="diag", diss=True,
               dop_kind="F2", heat_lin="true", kscale=1.0, f3_B="ad")
# swaps used by the reconciliation ladder (each a single named change from DEFAULT):
#   gamma 1.4          : air instead of the mirror's 5/3
#   cfl 'c'            : dt = CFL dx / c (c alone)
#   wmeas 'grid'       : s = dt |lambda_heat|max (grid-scale eigenvalue, = 56/27 x diagonal for the code stencil)
#   kscale k           : heat k times stiffer than r_h says (r_h normalisation)
#   heat_lin 'rest'    : heat Jacobian linearised as if u = 0 (T-perturbation without the kinetic-energy terms), in A AND M
#   f3_B 'hc'          : F3's B built with the heat-consistent w instead of the adiabatic (w = 0) operator
#   diss False         : no upwind-5 dissipation in J (central-6 only)


def s6(t):
    return (45 * np.sin(t) - 9 * np.sin(2 * t) + np.sin(3 * t)) / 30.0


def d6(t):
    return (2.0 / 15.0) * (1 - np.cos(t)) ** 3


def Gheat(t, kind):
    if kind == "code":
        return -(np.sin(t / 2) / 6.0) * (27 * np.sin(t / 2) - np.sin(1.5 * t))
    if kind == "o2":
        return -4 * np.sin(t / 2) ** 2
    if kind == "spectral":
        return -t * t
    raise ValueError(kind)


GDIAG = {"code": 27.0 / 12.0, "o2": 2.0, "spectral": np.pi ** 2 / 3.0}
GMAX = {"code": 14.0 / 3.0, "o2": 4.0, "spectral": np.pi ** 2}


def euler_A(u, gam, rho=1.0, p=0.6):
    return T6.euler_flux_jac(rho, u, p, gam)


def absA(A):
    lam, R = np.linalg.eig(A)
    return np.real(R @ np.diag(np.abs(lam)) @ np.linalg.inv(R))


def pv(cs, X):
    I = np.broadcast_to(np.eye(3), X.shape)
    acc = cs[-1] * I
    for c in cs[-2::-1]:
        acc = acc @ X + c * I
    return acc


class Sym:
    """Constant-coefficient symbols for one (Mach, r_h) under a definition set d (DEFAULT + swaps)."""

    def __init__(self, mach, r_h, d=None, ws=None):
        self.d = dict(DEFAULT, **(d or {}))
        d = self.d
        self.ws = ws or WTS.WeightSet.from_env()
        self.gam, self.R = d["gamma"], d["R"]
        self.cv = self.R / (self.gam - 1)
        self.rho, self.p = 1.0, 0.6
        self.T = self.p / (self.rho * self.R)
        self.c = np.sqrt(self.gam * self.p / self.rho)
        self.mach, self.r_h = mach, r_h
        self.u = mach * self.c
        self.A = euler_A(self.u, self.gam, self.rho, self.p)
        self.aA = absA(self.A)
        lam_max = d["kscale"] * r_h * self.c / DXS
        self.kappa = lam_max * DXS ** 2 * self.rho * self.cv / GMAX[d["heat"]]
        self.lam_max = lam_max

    def dt_of(self, cfl):
        sp = self.c + (abs(self.u) if self.d["cfl"] == "c+u" else 0.0)
        return cfl * DXS / sp

    def J(self, th):
        S = -(1j * s6(th) / DXS)[:, None, None] * self.A[None]
        if self.d["diss"]:
            S = S - (d6(th) / DXS)[:, None, None] * self.aA[None]
        return S

    def L(self, th):
        K = th.size
        S = np.zeros((K, 3, 3), complex)
        if self.r_h == 0:
            return S
        g = self.kappa * Gheat(th, self.d["heat"]) / DXS ** 2
        rc = self.rho * self.cv
        uM = self.u if self.d["heat_lin"] == "true" else 0.0
        if self.d["coupling"]:
            S[:, 2, 0] = g * (uM ** 2 / (2 * rc) - self.T / self.rho)
            S[:, 2, 1] = g * (-uM / rc)
        S[:, 2, 2] = g / rc
        return S

    def w(self, dt):
        m = self.d["wmeas"]
        if self.r_h == 0:
            return 0.0
        if m == "iso":
            return 1.0
        if m == "ad":
            return 0.0
        lam_d = self.kappa * GDIAG[self.d["heat"]] / (DXS ** 2 * self.rho * self.cv)
        s = dt * (lam_d if m == "diag" else self.lam_max)
        return s / (1 + s)

    def Ahat(self, dt, kind, w=None):
        w = self.w(dt) if w is None else w
        r, u, p = np.array([self.rho]), np.array([self.u]), np.array([self.p])
        if kind == "E18dop":                       # E18 sym_candA 'dop': (1-w) A_euler + w A_iso, iso energy row e+cT2
            cT2, e = self.p / self.rho, self.p / ((self.gam - 1) * self.rho)
            uu = self.u
            A_iso = np.array([[0, 1, 0], [-uu * uu + cT2, 2 * uu, 0], [-uu ** 3, e + 1.5 * uu * uu + cT2, 0]], float)
            return (1 - w) * self.A + w * A_iso
        return T6.ahat_cells(r, u, p, np.array([w]), kind, gam=self.gam)[0]

    def ops(self, th, dt, kind, w=None):
        Jt, Lt = self.J(th), self.L(th)
        X = dt * Lt
        ws = self.ws
        E, W1, Wd = pv(ws.E, X), pv(ws.Wnp1, X), pv(ws.Wd, X)
        A = E - dt * W1 @ Jt - dt * dt * Wd @ Jt @ (Jt + Lt)
        Bm = dt * (-(1j * s6(th) / DXS)[:, None, None] * self.Ahat(dt, kind, w)[None])
        I = np.broadcast_to(np.eye(3), Bm.shape)
        mu = I - ws.a1 * Bm + ws.a2 * Bm @ Bm
        Alin = E - W1 @ Bm - Wd @ Bm @ (X + Bm)
        return A, E, mu, Alin

    def eigs(self, cfl, form, th=None):
        """form in heat | F1 | F2 | F3/F1 | F3/F2 | ad (adiabatic product, w = 0) | iso (w = 1 product) |
        E18dop (E18's Doppler product)."""
        th = np.linspace(0, np.pi, NT + 1)[1:] if th is None else th
        dt = self.dt_of(cfl)
        kind = {"heat": "F1", "F1": "F1", "F2": self.d["dop_kind"], "F3/F1": "F1", "F3/F2": self.d["dop_kind"],
                "ad": "F1", "iso": "F1", "E18dop": "E18dop", "ad/F2": "F2"}[form]
        w = 0.0 if form in ("ad", "ad/F2") else (1.0 if form == "iso" else None)
        if form.startswith("F3") and self.d["f3_B"] == "ad":
            w = 0.0
        A, E, mu, Alin = self.ops(th, dt, kind, w)
        if form == "heat":
            P = np.linalg.solve(E, A)
        elif form.startswith("F3"):
            P = np.linalg.solve(Alin, A)
        else:
            P = np.linalg.solve(mu, np.linalg.solve(E, A))
        return np.linalg.eigvals(P), th

    def number(self, cfl, form):
        ev, th = self.eigs(cfl, form)
        re = ev.real.min(axis=1)
        k = int(np.argmin(re))
        mag = np.abs(ev)
        return {"minre": float(re[k]), "theta_min": float(th[k]), "maxabs": float(mag.max()),
                "spread": float(mag.max() / max(mag.min(), 1e-300)), "w": float(self.w(self.dt_of(cfl))),
                "x_heat": float(self.dt_of(cfl) * self.lam_max)}


# ---------------------------------------------------------------------------------------------- checks
def check_J_fd(mach, gam_default=True):
    """FD columns of the real 1D f (linear5 + HLLC) at the uniform state vs the analytic symbol (N = 64)."""
    N = 64
    st = Sym(mach, 0)
    U = EH.cons(np.ones(N), st.u * np.ones(N), 0.6 * np.ones(N))
    n = U.size
    Jm = np.zeros((n, n))
    eps = 1e-6
    for j in range(n):
        dv = np.zeros(n); dv[j] = eps
        dv = dv.reshape(U.shape)
        Jm[:, j] = ((EH.f_euler(U + dv, DXS, EH.linear5_left) - EH.f_euler(U - dv, DXS, EH.linear5_left)) / (2 * eps)).ravel()
    th = 2 * np.pi * np.arange(1, N // 2 + 1) / N
    off = (np.arange(N) + N // 2) % N - N // 2
    ph = np.exp(1j * th[:, None] * off[None, :])
    S = np.zeros((th.size, 3, 3), complex)
    for a in range(3):
        for b in range(3):
            S[:, a, b] = ph @ Jm[a * N, b * N:(b + 1) * N]
    Ja = st.J(th)
    return float(np.max(np.abs(S - Ja)) / np.max(np.abs(Ja)))


def check_heat_fd(mach, r_h=30.0):
    """Code heat Jacobian (E13 HeatJac, dense columns) at the uniform state vs the analytic symbol (N = 64)."""
    N = 64
    st = Sym(mach, r_h)
    U = EH.cons(np.ones(N), st.u * np.ones(N), 0.6 * np.ones(N))
    kap0 = st.kappa / st.T ** 3
    hj = EH.HeatJac(U, DXS, kap0)
    n = U.size
    Hm = np.zeros((n, n))
    for j in range(n):
        dv = np.zeros(n); dv[j] = 1.0
        Hm[:, j] = hj.apply(dv.reshape(U.shape)).ravel()
    th = 2 * np.pi * np.arange(1, N // 2 + 1) / N
    off = (np.arange(N) + N // 2) % N - N // 2
    ph = np.exp(1j * th[:, None] * off[None, :])
    S = np.zeros((th.size, 3, 3), complex)
    for a in range(3):
        for b in range(3):
            S[:, a, b] = ph @ Hm[a * N, b * N:(b + 1) * N]
    La = st.L(th)
    return float(np.max(np.abs(S - La)) / np.max(np.abs(La)))


# ---------------------------------------------------------------------------------------------- tables
MACHS = (0.0, 0.3, 0.7)
RHS = (0, 30, 1000)
CFLS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16)
FORMS = ("heat", "F1", "F2", "F3/F1", "F3/F2")


def fmt(v):
    if v is None or not np.isfinite(v):
        return "nan"
    a = abs(v)
    if a >= 100:
        return "%.0f" % v
    if a >= 10:
        return "%.1f" % v
    return "%.2f" % v


def grid(d=None, machs=MACHS, rhs=RHS, cfls=CFLS, forms=FORMS):
    out = {}
    for m in machs:
        for r in rhs:
            st = Sym(m, r, d)
            for c in cfls:
                for f in forms:
                    out["%g|%g|%g|%s" % (m, r, c, f)] = st.number(c, f)
    return out


def md_grid(g, title, machs=MACHS, rhs=RHS, cfls=CFLS, forms=FORMS, key="minre"):
    md = ["## " + title, ""]
    for m in machs:
        md += ["### Mach %g  (cell = %s)" % (m, " / ".join(forms)), "",
               "| r_h \\ CFL | " + " | ".join("%g" % c for c in cfls) + " |", "|---|" + "---|" * len(cfls)]
        for r in rhs:
            md.append("| %g | " % r + " | ".join(" / ".join(fmt(g["%g|%g|%g|%s" % (m, r, c, f)][key]) for f in forms)
                                                 for c in cfls) + " |")
        md.append("")
    return md


# ---------------------------------------------------------------------------------------------- reconciliation
SANAA_T1 = {  # spec/E18_spec.md table 1 (gas at rest): (CFL) -> {col: [r_h 0, 30, 1000]}
    1: {"heat": [0.81, 0.85, 0.85], "ad": [1.00, 0.39, 0.03], "F1": [1.00, 0.96, 0.95], "F3/F1": [1.00, 0.96, 0.95]},
    2: {"heat": [0.07, 0.24, 0.25], "ad": [1.00, 0.17, 0.01], "F1": [1.00, 0.91, 0.90], "F3/F1": [1.00, 0.93, 0.92]},
    4: {"heat": [-3.20, -2.52, -2.52], "ad": [1.00, -3.16, -326], "F1": [1.00, 0.72, 0.69], "F3/F1": [1.00, 0.88, 0.87]},
    8: {"heat": [-17.0, -14.3, -14.3], "ad": [0.92, -71.4, -2589], "F1": [0.92, 0.58, 0.57], "F3/F1": [0.92, 0.83, 0.82]}}
SANAA_T2 = {  # table 2 (Mach 0.3, operators at rest); 'F2' given at r_h = 0 only
    1: {"heat": [0.65, 0.74, 0.75], "F1": [0.92, 0.95, 0.95], "F3/F1": [0.92, 0.97, 0.97], "F2": [1.00]},
    2: {"heat": [-0.66, -0.27, -0.26], "F1": [0.72, 0.85, 0.84], "F3/F1": [0.72, 0.88, 0.88], "F2": [1.00]},
    4: {"heat": [-6.33, -4.74, -4.73], "F1": [0.57, 0.56, 0.56], "F3/F1": [0.57, 0.61, 0.61], "F2": [1.00]},
    8: {"heat": [-29.9, -23.6, -23.6], "F1": [-0.85, 0.44, 0.44], "F3/F1": [-0.85, 0.40, 0.40], "F2": [0.45]}}
E18_SET = dict(f3_B="hc")                                   # E18 sym_candA = DEFAULT except F3's B (hc)
# single swaps, in the order of the cumulative path E18 -> Sanaa
SWAPS_T1 = [("gamma 5/3 -> 1.4", dict(gamma=1.4)), ("w from diagonal -> grid-scale eigenvalue", dict(wmeas="grid")),
            ("heat 1.69x stiffer than r_h (normalisation)", dict(kscale=1.69)),
            ("F3's B heat-consistent -> adiabatic", dict(f3_B="ad"))]
SWAPS_T2 = [("CFL (c+|u|) -> c alone", dict(cfl="c")), ("heat Jacobian true -> linearised at rest", dict(heat_lin="rest"))] \
    + SWAPS_T1


def ladder(mach, sanaa, swaps, forms, rhs=(0, 30, 1000)):
    """For each (CFL, form): Sanaa / E18 set / each single swap from the E18 set / cumulative path -> Sanaa set."""
    rows = []
    base = dict(E18_SET)
    cum = [dict(base)]
    for _, sw in swaps:
        cum.append(dict(cum[-1], **sw))
    for c in sorted(sanaa):
        for f in forms:
            if f not in sanaa[c]:
                continue
            rr = rhs[:len(sanaa[c][f])]
            rec = {"cfl": c, "form": f, "sanaa": sanaa[c][f],
                   "E18": [Sym(mach, r, base).number(c, f)["minre"] for r in rr],
                   "single": [[Sym(mach, r, dict(base, **sw)).number(c, f)["minre"] for r in rr] for _, sw in swaps],
                   "cum": [[Sym(mach, r, cs).number(c, f)["minre"] for r in rr] for cs in cum[1:]],
                   "E28": [Sym(mach, r).number(c, f)["minre"] for r in rr]}
            if f == "F1" and mach > 0:
                rec["E28_F2"] = [Sym(mach, r).number(c, "F2")["minre"] for r in rr]
            rows.append(rec)
    return rows, cum


def md_ladder(rows, swaps, title):
    def j(v):
        return " / ".join(fmt(x) for x in v)
    md = ["## " + title, "",
          "Cell = r_h 0 / 30 / 1000. 'E18 set' = this code with E18's definitions (reproduces E18 report tables 1.1/1.2 "
          "digit for digit). Single = ONE swap from the E18 set; cum 1..k = swaps 1..k applied together (the last "
          "cumulative column is the reconstructed Sanaa set). E28 = the surviving definition set.", "",
          "Swaps: " + "; ".join("(%d) %s" % (i + 1, n) for i, (n, _) in enumerate(swaps)), "",
          "| CFL | form | Sanaa | E18 set | " + " | ".join("single (%d)" % (i + 1) for i in range(len(swaps)))
          + " | " + " | ".join("cum 1..%d" % (i + 1) for i in range(len(swaps))) + " | E28 surviving |",
          "|---|---|---|---|" + "---|" * (2 * len(swaps)) + "---|"]
    for r in rows:
        e28 = j(r["E28"]) + (("; F2: " + j(r["E28_F2"])) if "E28_F2" in r else "")
        md.append("| %g | %s | %s | %s | %s | %s | %s |" % (r["cfl"], r["form"], j(r["sanaa"]), j(r["E18"]),
                                                          " | ".join(j(v) for v in r["single"]),
                                                          " | ".join(j(v) for v in r["cum"]), e28))
    md.append("")
    return md


# ---------------------------------------------------------------------------------------------- dense check
def dense_check(N=64, cfls=(1, 4, 8, 16), forms=FORMS):
    ws = WTS.WeightSet.from_env()
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    out = []
    ph = np.cos(2 * np.pi * 2 * x)
    cases = [("uniform rest", 0.0, 0.0), ("wave 1e-2 rest", 0.0, 1e-2), ("wave 1e-2 Mach 0.3", 0.3, 1e-2),
             ("wave 1e-2 Mach 0.7", 0.7, 1e-2)]
    for name, mach, amp in cases:
        U = EH.cons(1 + amp * ph, mach + amp * ph, 0.6 + amp * ph)
        n = U.size
        Jm = np.zeros((n, n))
        for j in range(n):
            dv = np.zeros(n); dv[j] = 1e-6
            dv = dv.reshape(U.shape)
            Jm[:, j] = ((EH.f_euler(U + dv, dx, EH.linear5_left) - EH.f_euler(U - dv, dx, EH.linear5_left)) / 2e-6).ravel()
        rho, u, p = EH.prim(U)
        smax = float(np.max(np.abs(u) + np.sqrt(EH.GAM * p / rho)))
        for r_h in (0, 30):
            stm = Sym(mach, r_h)
            kap0 = stm.kappa / stm.T ** 3 if r_h else 0.0
            Hm = np.zeros((n, n))
            if r_h:
                hj = EH.HeatJac(U, dx, kap0)
                for j in range(n):
                    dv = np.zeros(n); dv[j] = 1.0
                    Hm[:, j] = hj.apply(dv.reshape(U.shape)).ravel()
            I = np.eye(n)
            for cfl in cfls:
                dt = cfl * dx / smax
                X = dt * Hm
                E, W1, Wd = (WTS.polymat_asc(cs, X, I) for cs in (ws.E, ws.Wnp1, ws.Wd))
                A = E - dt * W1 @ Jm - dt * dt * Wd @ Jm @ (Jm + Hm)
                cfl_sym = dt * (stm.c + abs(stm.u)) / dx
                bins = 2 * np.pi * np.arange(0, N // 2 + 1) / N
                bins[0] = 1e-12
                for f in forms:
                    if f == "heat":
                        P = np.linalg.solve(E, A)
                    else:
                        kind = "F1" if f in ("F1", "F3/F1") else "F2"
                        w = 0.0 if f.startswith("F3") else None
                        co = T6.build_lac(U, dt, dx, kind, ws, kap0=kap0, w=w)
                        Bd = T6.B_sparse(co).toarray()
                        if f.startswith("F3"):
                            P = np.linalg.solve(E - W1 @ Bd - Wd @ Bd @ (X + Bd), A)
                        else:
                            mu = I - ws.a1 * Bd + ws.a2 * Bd @ Bd
                            P = np.linalg.solve(mu, np.linalg.solve(E, A))
                    ev = np.linalg.eigvals(P)
                    evs, _ = stm.eigs(cfl_sym, f, bins)
                    evf, _ = stm.eigs(cfl_sym, f)
                    out.append({"state": name, "mach": mach, "r_h": r_h, "cfl": cfl, "form": f,
                                "dense_minre": float(ev.real.min()), "dense_n_neg": int(np.sum(ev.real < 0)),
                                "dense_maxabs": float(np.abs(ev).max()),
                                "sym_bins_minre": float(evs.real.min()), "sym_fine_minre": float(evf.real.min()),
                                "sym_bins_maxabs": float(np.abs(evs).max())})
        print("dense", name, "done", flush=True)
    return out


def md_dense(rows):
    md = ["## Dense check: eigenvalues of M^-1 A (3N x 3N, N = 64) on real 1D states vs the symbol", "",
          "Dense J = central-FD columns of the real 1D f (E13 euler1dh.f_euler, linear-weight reconstruction + HLLC); "
          "dense heat = E13 HeatJac columns (exact); B from t6_f2_elim (cellwise w from the code stencil diagonal); "
          "chord and forms exactly as the symbol definitions. States: uniform at rest (identity check: dense = symbol "
          "on the N = 64 bins), smooth wave rho = 1 + a cos, u = Mach + a cos, p = 0.6 + a cos (a = 1e-2, "
          "2 wavelengths) at Mach 0, 0.3, 0.7; r_h 0 and 30; dt = CFL dx / max(c + |u|). Symbol at the mean state at "
          "the same dt (N = 64 bins incl. theta -> 0, and the fine grid).", "",
          "| state | r_h | CFL | form | dense min Re (n<0) | symbol bins | symbol fine | dense max abs / symbol |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| %s | %g | %g | %s | %s (%d) | %s | %s | %s / %s |" % (
            r["state"], r["r_h"], r["cfl"], r["form"], fmt(r["dense_minre"]), r["dense_n_neg"], fmt(r["sym_bins_minre"]),
            fmt(r["sym_fine_minre"]), fmt(r["dense_maxabs"]), fmt(r["sym_bins_maxabs"])))
    md.append("")
    return md


def main():
    t0 = time.perf_counter()
    os.makedirs(RES, exist_ok=True)
    ws = WTS.WeightSet.from_env()
    out = {"doc": __doc__, "weights": ws.name, "default": {k: v for k, v in DEFAULT.items()}}
    chk = {"J_fd_vs_analytic": {str(m): check_J_fd(m) for m in MACHS},
           "heat_fd_vs_analytic": {str(m): check_heat_fd(m) for m in MACHS}}
    out["checks"] = chk
    print("checks", chk, flush=True)
    g = grid()
    gc = grid(dict(cfl="c"))
    out["surviving"], out["c_alone"] = g, gc
    print("grids done %.1f s" % (time.perf_counter() - t0), flush=True)
    l1, _ = ladder(0.0, SANAA_T1, SWAPS_T1, ("heat", "ad", "F1", "F3/F1"))
    l2, _ = ladder(0.3, SANAA_T2, SWAPS_T2, ("heat", "F1", "F3/F1", "F2"))
    out["ladder_T1"], out["ladder_T2"] = l1, l2
    cap = {}
    for setname, d in (("E18", E18_SET), ("E28", {})):
        for r in (0, 30, 1000):
            st = Sym(0.0, r, d)
            cap["%s|%g" % (setname, r)] = {str(c): st.number(c, "F1")["minre"] for c in (6, 8, 10, 12, 14, 16)}
    out["rest_cap"] = cap
    dc = dense_check()
    out["dense"] = dc
    json.dump(out, open(os.path.join(RES, "T0_tables.json"), "w"), indent=1)
    md = ["# E28 T0 tables (code/t0_symbols.py) - weight set %s" % ws.name, "",
          "## Shared definition set (the surviving one)", "", "```",
          __doc__.split("DEFAULT definition set")[1].split("Usage:")[0].strip(), "```", "",
          "Checks: analytic J vs FD columns of the real 1D f: %s; analytic heat symbol vs E13 HeatJac columns: %s." % (
              ", ".join("Mach %s %.1e" % (k, v) for k, v in chk["J_fd_vs_analytic"].items()),
              ", ".join("Mach %s %.1e" % (k, v) for k, v in chk["heat_fd_vs_analytic"].items())), ""]
    md += md_grid(g, "SURVIVING TABLE: min over theta of min Re eig(M^-1 A); CFL = (c+|u|) dt/dx")
    md += md_grid(g, "Surviving set, max |eig(M^-1 A)|", key="maxabs")
    md += md_grid(g, "Surviving set, spread = max|eig| / min|eig|", key="spread")
    md += md_grid(gc, "Secondary (labelled): same definitions but CFL = c dt/dx (c alone)")
    md += md_ladder(l1, SWAPS_T1, "Reconciliation ladder, Sanaa's table 1 (gas at rest)")
    md += md_ladder(l2, SWAPS_T2, "Reconciliation ladder, Sanaa's table 2 (Mach 0.3); E28 F1 rows also give E28 F2")
    md += ["## At-rest cap: F1 (heat-consistent product) at rest, CFL 6-16", "",
           "| set | r_h | " + " | ".join("CFL %g" % c for c in (6, 8, 10, 12, 14, 16)) + " |", "|---|---|" + "---|" * 6]
    for k_, v in cap.items():
        sn, r = k_.split("|")
        md.append("| %s | %s | " % (sn, r) + " | ".join(fmt(v[str(c)]) for c in (6, 8, 10, 12, 14, 16)) + " |")
    md.append("")
    md += md_dense(dc)
    open(os.path.join(RES, "T0_tables.md"), "w", encoding="utf-8").write("\n".join(md))
    print("done %.1f s" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
