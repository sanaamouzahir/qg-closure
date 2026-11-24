"""lk_phys.py -- the Lecoanet et al. 2016 Kelvin-Helmholtz case (MNRAS 455:4274, arXiv:1509.03630) as a JAX-Fluids case
on a thin periodic slab.  Pure python (no jax, no numpy at import): safe on the login node and in the laptop tests.

Paper (quoted from the arXiv TeX source kelvin.tex, section 2.1; its x / z are our x / y; our z is the thin slab axis):
  Eq. 1   d_t rho + div(rho u) = 0;  d_t(rho u) + div(P I + rho u u) = -div(Pi);
          d_t E + div[(E + P) u] = div(chi rho grad T) - div(u . Pi);   P = rho T, gamma = 5/3
  Eq. 2   Pi = -nu rho (grad u + (grad u)^T - 2/3 I div u)            ("We assume both nu and chi are constant")
  Eq. 3-4 d_t(rho c) + div(rho c u) = -div(Q_dye),  Q_dye = -rho nu_dye grad c
  Eq. 5   S = int rho s dV,  s = -c ln c
  Eq. 8   rho = 1 + (drho/rho0) (1/2)[tanh((z - z1)/a) - tanh((z - z2)/a)]
          u_x = u_flow [tanh((z - z1)/a) - tanh((z - z2)/a) - 1]
          u_z = A sin(2 pi x) [exp(-(z - z1)^2 / sigma^2) + exp(-(z - z2)^2 / sigma^2)]
          P = P0;   c = (1/2)[tanh((z - z2)/a) - tanh((z - z1)/a) + 2]
          a = 0.05, sigma = 0.2, u_flow = 1, P0 = 10, A = 0.01, z1 = 0.5, z2 = 1.5, x in [0, 1), z in [0, 2), periodic
  Eq. 9   nu = chi = nu_dye = L du / Re,  du = 2 u_flow, L = 1  ->  Re = 1e5: 2e-5
  "we set the thermal diffusivity chi constant; consequently, the thermal conductivity K ~ rho"
Here: R = 1 (P = rho T), mu = nu rho and K = chi rho EXACTLY (runtime patch lk_patch.install_transport; the JSON
transport entries are placeholders the patch replaces).  Uniform-density case only (drho = 0, ruling).
Slab: Nx = N, Ny = 2N, Nz = 5, dx = dy = 1/N, dz = 4 dx (Lz = 20/N); Nz = 5, not 4: JAX-Fluids refuses fewer cells than
halo cells on an axis (read_domain.py:320, halo_cells 5 in the KH numerical setup, kept verbatim).  The state is uniform
in z, so the z direction adds
(1/dz^2) / (1/dx^2) = 1/16 = 6.25 % of the x conduction stiffness (3.03 % of the x + y + z total), identically for every
method (one RHS, one heat operator).
"""
import copy
import math

PAPER = dict(arxiv="1509.03630", doi="10.1093/mnras/stv2564", journal="MNRAS 455, 4274 (2016)",
             a=0.05, sigma=0.2, u_flow=1.0, P0=10.0, A=0.01, z1=0.5, z2=1.5, gamma=5.0 / 3.0, R=1.0, Lx=1.0, Ly=2.0,
             drho=0.0, Re=1.0e5)
NU = 1.0 * 2.0 * PAPER["u_flow"] / PAPER["Re"]           # Eq. 9: L du / Re = 2e-5
CHI_PAPER = NU
NU_DYE = NU
NZ = 5                                                     # >= halo_cells (5); see the header
DZ_FAC = 4
SOUND = math.sqrt(PAPER["gamma"] * PAPER["P0"] / 1.0)      # c0 = sqrt(gamma P0 / rho0) = 4.0825
SPEED = PAPER["u_flow"] + SOUND                            # |u| + c for the cell Peclet number
# conduction sweep (part B, run only after V passes): one chi set for every grid
CHIS = (2.0e-5, 1.0e-4, 4.0e-4, 2.0e-3, 1.0e-2, 4.0e-2)
GRIDS_SWEEP = (128, 256, 512)
GRIDS_V = (256, 512)                                       # ruling 23 Nov evening: validate at 512 only
T_END_V = {256: 8.0, 512: 8.0}
T_END_HERM_V = 4.0
T_OUT = (2.0, 4.0, 6.0, 8.0)                              # the Zenodo reference times

# Zenodo 5803759 (Re 1e5, drho 0, Dedalus 2048 x 4096): file -> md5 (from the record's metadata, 23 Nov)
ZENODO = "https://zenodo.org/api/records/5803759/files/%s/content"
REF_FILES = {"5_2048_1_2.h5": "dbf3049e5cb9212cca873c66ccfb576a", "5_2048_1_4.h5": "c8673489df4f00da8d5ebb2934d5c494",
             "5_2048_1_6.h5": "5ccb78fe1b98b9c1ddd1911208f14d2c", "5_2048_1_8.h5": "04ae3d414f935bc0dd03e38e19a53c7f"}
REF_SIZE = 1511380032

# the paper's Fig. 3 (diff_1e5_1, L2 of the dye error vs D2048, drho 0, Re 1e5), digitised from the vector PDF of the
# arXiv source (axes: t 0..10 on [39.566, 237.036] pt, log10 decades 13.2 pt from 1e-8 at 121.21 pt)
FIG3 = {"A1024": {2: 1.86e-4, 4: 2.07e-3, 6: 2.99e-3, 8: 2.51e-3},
        "A2048": {2: 8.55e-5, 4: 4.30e-4, 6: 3.88e-4, 8: 3.24e-4},
        "D512": {2: 7.51e-7, 4: 4.00e-6, 6: 1.90e-6, 8: 6.59e-7},
        "D1024": {2: 8.51e-8, 4: 4.47e-7, 6: 2.19e-7, 8: 7.65e-8}}

# pass criteria of phase V, FIXED before any run (Sanaa's binding order of 23 Nov; the rulings file)
# P1 bar at 512 (Sanaa's ruling 2, 23 Nov evening): no Athena 512 is published, so the bar is Athena 1024's error ONE
# DOUBLING COARSER at Athena's own observed rate at the same t: bar(t) = A1024(t) x [A1024(t) / A2048(t)] = A1024^2 / A2048
P1_BAR = {t: FIG3["A1024"][t] ** 2 / FIG3["A2048"][t] for t in (2, 4, 6)}
P1_DERIVATION = {t: "%.3e x (%.3e / %.3e) = %.3e" % (FIG3["A1024"][t], FIG3["A1024"][t], FIG3["A2048"][t], P1_BAR[t])
                 for t in (2, 4, 6)}

PASS = dict(
    P1=dict(what="dye L2 error e(ours 512x1024, D2048) = [int (c - c_D2048)^2 dV]^(1/2) over the whole domain (the "
                 "paper's Fig. 3 norm)", times=(2.0, 4.0, 6.0), grid=512,
            rule="<= bar(t) = A1024(t) x A1024(t) / A2048(t) (Fig. 3 digitised): " +
                 "; ".join("t %d: %s" % (t, P1_DERIVATION[t]) for t in (2, 4, 6)),
            bar=P1_BAR, derivation=P1_DERIVATION,
            why="no published Athena 512: Athena 1024's error moved one doubling coarser at the paper's own observed "
                "1024 -> 2048 rate; context reported next to it: Dedalus 512 (spectral) and Athena 1024 at the same t"),
    P2=dict(what="the same dye error at 256 and 512", times=(2.0, 4.0), rule="e(256) / e(512) >= 4",
            why="better than second-order convergence (the paper's Appendix B assumption (ii); its own ratios are 5-8 "
                "for Athena and >= 8 for Dedalus)"),
    P3=dict(what="volume-integrated dye entropy S = int rho (-c ln c) dV (Eq. 5)", times=(2.0, 4.0, 6.0), grid=512,
            rule="|S_ours - S_D2048| <= 0.01 S_D2048 (S_D2048 from the Zenodo fields on their own grid)",
            why="the paper's Fig. 4: A1024, A2048, D1024, D2048 indistinguishable (< the 0.003 line width on a 0.35 "
                "axis, ~1 %)"),
    P4=dict(what="reflect-and-shift symmetry error |q(x, y) - S q(x + 1/2, 2 - y)| / |q| (u_y odd, rest even)",
            rule="REPORT ONLY", why="the paper's fidelity check (sec 2.2)"),
    H=dict(what="locked HERM, no dye, 256 and 512 to t = 4: (a) at the RK3 step -- DATA ONLY (fallback counts, passes, "
                "cost; the acoustic-limit behaviour); (b) at h_RK3 / 4 (the reference step) -- GATED",
           grids=(256, 512), times=(2.0, 4.0),
           rule="(b): for u and v, e(HERM_b, RK3) <= 0.1 e(RK3, D2048) and |e(HERM_b, D2048) - e(RK3, D2048)| <= "
                "0.01 e(RK3, D2048), RK3 = our RK3 run at the RK3 step on the same grid; a (b) run that falls back on "
                "most steps is REPORTED as a finding and does not by itself fail V",
           why="the time-integration error must be negligible against the spatial error the paper comparison "
               "measures (the time-integration comparison itself is always against our own temporal reference)"))


def dx_of(N):
    return (PAPER["Lx"] / N, PAPER["Ly"] / (2 * N), DZ_FAC * PAPER["Lx"] / N)


def shape_of(N):
    return (int(N), 2 * int(N), NZ)


def z_stiffness():
    d = dx_of(64)
    ix, iy, iz = 1 / d[0] ** 2, 1 / d[1] ** 2, 1 / d[2] ** 2
    return dict(z_over_x=iz / ix, z_share_of_total=iz / (ix + iy + iz))


def peclet(N, chi):
    """cell Peclet number (|u| + c) dx / chi"""
    return SPEED * dx_of(N)[0] / chi


def prandtl(chi):
    return NU / chi


def chi_table():
    return [dict(chi=c, Pr=prandtl(c), **{"Pe_%d" % n: peclet(n, c) for n in GRIDS_SWEEP}) for c in CHIS]


def label(N, chi):
    """LKH_<N>_c<chi>; the grid is N x 2N x 5"""
    return "LKH_%d_c%s" % (int(N), ("%.0e" % chi).replace("-0", "m").replace("+0", "p").replace("-", "m"))


def _f(x):
    return repr(float(x))


def ic_strings(p=PAPER):
    """JAX-Fluids initial-condition lambdas (x, y, z) of Eq. 8 (paper z -> our y)"""
    a, s, z1, z2 = _f(p["a"]), _f(p["sigma"]), _f(p["z1"]), _f(p["z2"])
    sh = "(0.5*(jnp.tanh((y - %s)/%s) - jnp.tanh((y - %s)/%s)))" % (z1, a, z2, a)
    rho = "lambda x, y, z: 1.0 + %s*%s" % (_f(p["drho"]), sh)
    u = "lambda x, y, z: %s*(jnp.tanh((y - %s)/%s) - jnp.tanh((y - %s)/%s) - 1.0)" % (_f(p["u_flow"]), z1, a, z2, a)
    v = ("lambda x, y, z: %s*jnp.sin(2.0*jnp.pi*x)*(jnp.exp(-(y - %s)**2/%s**2) + jnp.exp(-(y - %s)**2/%s**2))"
         % (_f(p["A"]), z1, s, z2, s))
    return dict(rho=rho, u=u, v=v, w=0.0, p=float(p["P0"]))


def dye_ic(np, y, p=PAPER):
    """c of Eq. 8 at the cell-centre y (paper z)"""
    return 0.5 * (np.tanh((y - p["z2"]) / p["a"]) - np.tanh((y - p["z1"]) / p["a"]) + 2.0)


def case_json(N, chi, end_time=8.0):
    nx, ny, nz = shape_of(N)
    dx = dx_of(N)
    return {
        "general": {"case_name": label(N, chi), "end_time": float(end_time), "save_path": "./results_lk",
                    "save_dt": 1.0},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {"x": {"cells": nx, "range": [0.0, PAPER["Lx"]]},
                   "y": {"cells": ny, "range": [0.0, PAPER["Ly"]]},
                   "z": {"cells": nz, "range": [0.0, nz * dx[2]]},
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        "boundary_conditions": {k: {"type": "PERIODIC"} for k in ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": ic_strings(),
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": PAPER["gamma"],
                                  "specific_gas_constant": PAPER["R"]},
            "transport": {
                # PLACEHOLDERS: lk_patch.install_transport replaces mu and K by nu rho_face and chi rho_face
                "dynamic_viscosity": {"model": "CUSTOM", "value": "lambda T: %r + 0.0*T" % NU},
                "bulk_viscosity": 0.0,
                "thermal_conductivity": {"model": "CUSTOM", "value": "lambda T: %r + 0.0*T" % float(chi)}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
        "lk": dict(N=int(N), chi=float(chi), nu=NU, nu_dye=NU_DYE, transport="mu = nu rho, K = chi rho (lk_patch)",
                   paper=PAPER)}


def strip_lk(case):
    """the case dict JAX-Fluids reads (our 'lk' block removed)"""
    c = copy.deepcopy(case)
    c.pop("lk", None)
    return c
