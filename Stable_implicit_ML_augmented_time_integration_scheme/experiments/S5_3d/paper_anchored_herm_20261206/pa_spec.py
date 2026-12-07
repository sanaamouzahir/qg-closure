"""pa_spec.py -- the PAPER-ANCHORED HERM cases of CASE_SPEC v4 (Downloads/HERM_paper_anchored_cases_20261206, 6 Dec 2026)
WITH Sanaa's rulings on top (C grid 256 x 512; 3-D <= 128^3: A 64^3, B 128^3; every case to t = 8; HERM locked exit rule
ON on the 4 finest rungs + one fine reference per case; one-change rule).  PURE PYTHON (no jax / numpy at import).

Families (anchor = the published setup unchanged; variant = anchor + ONE change: the conduction term; steam V1/V2 = TWO
changes, declared: conduction law AND viscosity raised to Pr 0.95):
  A  Johnsen et al. 2010 JCP 229:1213 sec. 3.1 (eqs. 5a-5e): 3-D Euler TGV, gamma 5/3, [0, 2 pi)^3, rho 1,
     p = 100 + ([cos 2z + 2][cos 2x + cos 2y] - 2)/16, 64^3.   T0 = 100.
  B  San & Maulik 2018 NPG 25:457: 3-D Euler KH, gamma 7/5, [-0.5, 0.5]^3, rho 2 / 1, u -/+0.5, v = 0.01 sin 4 pi x,
     w = 0.01 sin 4 pi z, p 2.5, 128^3.   T0 = 2.5.
  C  Lecoanet et al. 2016 MNRAS 455:4274 sec. 3.2 (drho/rho0 = 1): 2-D slab 256 x 512 (x 5 periodic, state uniform),
     nu = chi = nu_dye = 2e-5 (mu = nu rho, K = chi rho), dye carried.   T0 = 10.
Laws: P  K = chi rho (family C only; Lecoanet's own term)     C  K = kappa0      R  K = kappa0 (T/T0)^3
      V  K = kappa0 (T/T0)^1.4 with mu = nu rho, nu = Pr kappa0 (gamma - 1)/(gamma rho0), Pr 0.95, rho0 = 1 (steam).
Strength: D = dt_c x rho(L_heat) at u(0) (spec 1.6), dt_c = the COARSEST rung of the case's ladder; the coefficient below
is the spec-1.6 starting estimate at dt_c; the smoke MEASURES rho(L_heat) with the solver's own exact heat Jacobian and
rescales the coefficient (D is linear in it), then re-measures; the run reads the rescaled value (RUN/scaled.json).
Ladder = the 4 FINEST rungs of the existing conventions, as acoustic CFL max(c+|u|)(u0) dt / dx_min:
  3-D TGV  cs16/sweep10 TGV ladder N 260 520 1040 1470 over the parent window 0.8160 (s0 1.575, dx 1/64) -> 82.3 / N
  3-D KH   cs16/sweep10 KH ladder  N 320 640 1280 1810 over the parent window 0.767 (s0 2.5, dx 1/64)   -> 122.7 / N
  2-D      the 2-D lane's ladder 0.65 0.5 0.35 0.25 0.18 -> the 4 finest (= d1_case.CFL_LADDER)
dt = DT_OUT / ceil(DT_OUT s0 / (dx_min CFL)), DT_OUT 0.1, so every save time (multiples of 0.1 and 3.5) is on the grid."""
import math

T_END = 8.0
DT_OUT = 0.1
PR_STEAM = 0.95
CFL = {"A": tuple(round(82.3 / n, 4) for n in (260, 520, 1040, 1470)),
       "B": tuple(round(122.7 / n, 4) for n in (320, 640, 1280, 1810)),
       "C": (0.5, 0.35, 0.25, 0.18)}
CFL_WHY = {"A": "4 finest of the cs16/sweep10 3-D TGV ladder (N 260/520/1040/1470 of 22, parent window 0.816, s0 1.575)",
           "B": "4 finest of the cs16/sweep10 3-D KH ladder (N 320/640/1280/1810 of 19, parent window 0.767, s0 2.5)",
           "C": "4 finest of the 2-D lane's acoustic-CFL ladder (0.65, 0.5, 0.35, 0.25, 0.18) = d1_case.CFL_LADDER"}
# field states saved ONLY at these times (order 6 Dec): IC, 2, 4, 6, 8 + each paper's own times <= 8
T_SAVE = {"A": (0.0, 2.0, 3.5, 4.0, 5.0, 6.0, 8.0),       # Johnsen Table 3: enstrophy t 3.5, kinetic energy t 5
          "B": (0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 8.0),       # San & Maulik: snapshots / statistics at t 1 and 5
          "C": (0.0, 2.0, 4.0, 6.0, 8.0)}                 # Lecoanet Fig. 8: t 2, 4, 6, 8
T_EARLY = {"A": 3.5, "B": 4.0, "C": 4.0}                  # spec 7: the early error time
FAM = {
    "A": dict(dim=3, N=64, shape=(64, 64, 64), lo=0.0, hi=2.0 * math.pi, gamma=5.0 / 3.0, T0=100.0, rho_min=1.0,
              s0=1.0 + math.sqrt(5.0 / 3.0 * (100.0 + 0.25)), nu_anchor=0.0,
              paper="Johnsen et al. 2010, J. Comput. Phys. 229:1213, sec. 3.1 (eqs. 5a-5e)"),
    "B": dict(dim=3, N=128, shape=(128, 128, 128), lo=-0.5, hi=0.5, gamma=1.4, T0=2.5, rho_min=1.0,
              s0=0.5 + math.sqrt(1.4 * 2.5), nu_anchor=0.0,
              paper="San & Maulik 2018, Nonlin. Processes Geophys. 25:457, alpha 0.5"),
    "C": dict(dim=2, N=256, shape=(256, 512, 5), gamma=5.0 / 3.0, T0=10.0, rho_min=1.0,
              s0=1.0 + math.sqrt(5.0 / 3.0 * 10.0), nu_anchor=2e-5,
              paper="Lecoanet et al. 2016, MNRAS 455:4274, sec. 3.2 (drho/rho0 = 1, Fig. 8)"),
}
# (case, family, law, D target, role); A0 / B0 = the anchors as published (explicit reference scheme only)
CASES = (
    ("A0", "A", None, 0.0, "anchor (explicit reference scheme)"),
    ("A1", "A", "R", 0.01, "HERM base case, little conduction"),
    ("A2", "A", "R", 2.0, "stiff"), ("A3", "A", "R", 10.0, "stiff"), ("A4", "A", "R", 50.0, "stiff"),
    ("A5", "A", "C", 10.0, "law contrast"),
    ("B0", "B", None, 0.0, "anchor (explicit reference scheme)"),
    ("B1", "B", "R", 0.01, "HERM base case, little conduction"),
    ("B2", "B", "R", 2.0, "stiff"), ("B3", "B", "R", 10.0, "stiff"), ("B4", "B", "R", 50.0, "stiff"),
    ("B5", "B", "C", 2.0, "law contrast"), ("B6", "B", "C", 10.0, "law contrast"),
    ("C0", "C", "P", None, "anchor as published (chi = 2e-5) AND HERM base case"),
    ("C1", "C", "P", 2.0, "stiff"), ("C2", "C", "P", 10.0, "stiff"),
    ("C3", "C", "R", 2.0, "stiff"), ("C4", "C", "R", 10.0, "stiff"), ("C5", "C", "R", 50.0, "stiff"),
    ("V1", "C", "V", 2.0, "steam: kappa0 (T/T0)^1.4 + nu raised to Pr 0.95 (TWO changes, declared)"),
    ("V2", "B", "V", 2.0, "steam: kappa0 (T/T0)^1.4 + nu raised to Pr 0.95 (TWO changes, declared)"),
)
LAW_N = {"C": 0.0, "R": 3.0, "V": 1.4}
HERM_CASES = tuple(c[0] for c in CASES if c[0] not in ("A0", "B0"))
ORDER_2D = ("C0", "C1", "C2", "C3", "C4", "C5", "V1")      # C0 FIRST (Sanaa: the most important case)
ORDER_3D = ("A0", "A1", "A2", "A3", "A4", "A5", "B0", "B1", "B2", "B3", "B4", "B5", "B6", "V2")


def case(cid):
    for c in CASES:
        if c[0] == cid:
            f = FAM[c[1]]
            return dict(id=c[0], fam=c[1], law=c[2], D=c[3], role=c[4], **f)
    raise KeyError(cid)


def dx_min(fam):
    f = FAM[fam]
    if f["dim"] == 3:
        return (f["hi"] - f["lo"]) / f["N"]
    return 1.0 / f["N"]


def rungs(fam, s0=None, dxm=None):
    """[(CFL, dt, n_per_out, n_steps)] coarse -> fine at s0 (the measured max(c+|u|)(u0) when given)"""
    s0 = FAM[fam]["s0"] if s0 is None else s0
    dxm = dx_min(fam) if dxm is None else dxm
    out = []
    for c in CFL[fam]:
        n_out = int(math.ceil(DT_OUT * s0 / (dxm * c)))
        dt = DT_OUT / n_out
        out.append((c, dt, n_out, int(round(T_END / dt))))
    return out


def coef_estimate(cid, dt_c=None):
    """spec 1.6 starting estimate at dt_c: coefficient = D rho_min dx^2 / (4 d (gamma - 1) dt_c) (kappa0, or chi for P;
    C0 = 2e-5 exactly, the paper)"""
    c = case(cid)
    if c["law"] is None:
        return 0.0
    if cid == "C0":
        return 2e-5
    dt_c = rungs(c["fam"])[0][1] if dt_c is None else dt_c
    dxm = dx_min(c["fam"])
    return c["D"] * c["rho_min"] * dxm * dxm / (4.0 * c["dim"] * (c["gamma"] - 1.0) * dt_c)


def nu_of(cid, coef):
    """viscosity nu (mu = nu rho): the anchor's, or for steam Pr kappa0 (gamma - 1)/(gamma rho0), rho0 = 1"""
    c = case(cid)
    if c["law"] == "V":
        return PR_STEAM * coef * (c["gamma"] - 1.0) / c["gamma"]
    return c["nu_anchor"]


def k_law_str(cid, coef):
    """K(T, rho) as a python lambda string (jnp): the conduction of the case"""
    c = case(cid)
    if c["law"] is None:
        return "lambda T, rho: 0.0*T"
    if c["law"] == "P":
        return "lambda T, rho: %r*rho" % float(coef)
    n = LAW_N[c["law"]]
    if n == 0.0:
        return "lambda T, rho: %r + 0.0*T" % float(coef)
    return "lambda T, rho: %r*(T/%r)**%r" % (float(coef), float(c["T0"]), float(n))


def ic_strings(cid):
    """the JAX-Fluids initial condition (lambda x, y, z strings), the paper's formulas"""
    f = case(cid)["fam"]
    if f == "A":
        return {"rho": "lambda x,y,z: 1.0 + 0.0*x",
                "u": "lambda x,y,z: jnp.sin(x)*jnp.cos(y)*jnp.cos(z)",
                "v": "lambda x,y,z: -jnp.cos(x)*jnp.sin(y)*jnp.cos(z)",
                "w": "lambda x,y,z: 0.0*x",
                "p": "lambda x,y,z: 100.0 + ((jnp.cos(2.0*z) + 2.0)*(jnp.cos(2.0*x) + jnp.cos(2.0*y)) - 2.0)/16.0"}
    if f == "B":
        return {"rho": "lambda x,y,z: jnp.where(jnp.abs(y) < 0.25, 2.0, 1.0)",
                "u": "lambda x,y,z: jnp.where(jnp.abs(y) < 0.25, -0.5, 0.5)",
                "v": "lambda x,y,z: 0.01*jnp.sin(4.0*jnp.pi*x)",
                "w": "lambda x,y,z: 0.01*jnp.sin(4.0*jnp.pi*z)",
                "p": "lambda x,y,z: 2.5 + 0.0*x"}
    a = 0.05
    th = "(jnp.tanh((y - 0.5)/%r) - jnp.tanh((y - 1.5)/%r))" % (a, a)
    return {"rho": "lambda x, y, z: 1.0 + 1.0*(0.5*%s)" % th,
            "u": "lambda x, y, z: 1.0*(%s - 1.0)" % th,
            "v": "lambda x, y, z: 0.01*jnp.sin(2.0*jnp.pi*x)*(jnp.exp(-(y - 0.5)**2/0.2**2) + jnp.exp(-(y - 1.5)**2/0.2**2))",
            "w": "lambda x, y, z: 0.0*x", "p": "lambda x, y, z: 10.0 + 0.0*x"}


def ic_numpy(np, cid, X, Y, Z):
    """the paper's initial primitives typed independently (numpy) at cell centres: rho, u, v, w, p"""
    f = case(cid)["fam"]
    if f == "A":
        return dict(rho=1.0 + 0 * X, u=np.sin(X) * np.cos(Y) * np.cos(Z), v=-np.cos(X) * np.sin(Y) * np.cos(Z),
                    w=0 * X, p=100.0 + ((np.cos(2 * Z) + 2) * (np.cos(2 * X) + np.cos(2 * Y)) - 2) / 16.0)
    if f == "B":
        inside = np.abs(Y) < 0.25
        return dict(rho=np.where(inside, 2.0, 1.0), u=np.where(inside, -0.5, 0.5), v=0.01 * np.sin(4 * np.pi * X),
                    w=0.01 * np.sin(4 * np.pi * Z), p=2.5 + 0 * X)
    sh = np.tanh((Y - 0.5) / 0.05) - np.tanh((Y - 1.5) / 0.05)
    return dict(rho=1.0 + 0.5 * sh, u=sh - 1.0,
                v=0.01 * np.sin(2 * np.pi * X) * (np.exp(-(Y - 0.5) ** 2 / 0.04) + np.exp(-(Y - 1.5) ** 2 / 0.04)),
                w=0 * X, p=10.0 + 0 * X)


def case_json(cid, coef=None, n_scale=1):
    """the JAX-Fluids case of cid (n_scale < 1: laptop tests at a coarser grid only).  Transport: CUSTOM lambdas of T
    (JAX-Fluids reads T only); the actual mu = nu rho_f and K = K(T_f, rho_f) are installed by pa_ctx's transport
    patch (the lk_patch pattern), so the lambdas here are placeholders recorded for provenance"""
    c = case(cid)
    coef = coef_estimate(cid) if coef is None else coef
    sh = tuple(max(4, int(round(s * n_scale))) if (c["dim"] == 3 or i < 2) else s for i, s in enumerate(c["shape"]))
    if c["dim"] == 3:
        dom = {ax: {"cells": sh[i], "range": [c["lo"], c["hi"]]} for i, ax in enumerate("xyz")}
    else:
        n = sh[0]
        dom = {"x": {"cells": n, "range": [0.0, 1.0]}, "y": {"cells": 2 * n, "range": [0.0, 2.0]},
               "z": {"cells": 5, "range": [0.0, 20.0 / n]}}          # lk_phys: 5 cells, dz = 4 dx
    dom["decomposition"] = {"split_x": 1, "split_y": 1, "split_z": 1}
    nu = nu_of(cid, coef)
    return {
        "general": {"case_name": "PA_%s" % cid, "end_time": T_END, "save_path": "./results_pa", "save_dt": T_END},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": dom,
        "boundary_conditions": {k: {"type": "PERIODIC"} for k in ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": ic_strings(cid),
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": c["gamma"], "specific_gas_constant": 1.0},
            "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": "lambda T: %r + 0.0*T" % float(nu)},
                          "bulk_viscosity": 0.0,
                          "thermal_conductivity": {"model": "CUSTOM", "value": "lambda T: 0.0*T + 1.0"}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
        "pa": dict(case=cid, family=c["fam"], law=c["law"], D_target=c["D"], coef=coef, nu=nu,
                   K=k_law_str(cid, coef), mu="nu rho_f, nu = %r" % nu, paper=c["paper"], role=c["role"],
                   T0=c["T0"], grid=list(sh)),
    }
