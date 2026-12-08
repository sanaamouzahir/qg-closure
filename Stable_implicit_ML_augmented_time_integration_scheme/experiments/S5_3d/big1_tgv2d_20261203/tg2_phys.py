"""tg2_phys.py -- the 2-D Taylor-Green vortex (big training stage 1, TO_LANE_BIG_TRAINING_STAGE1_20261203 sections 5, 6.3)
on the 2-D chain's thin periodic slab (lecoanet_kh2d: N x N x 5 here, dz = 4 dx, state uniform in z, rho w = 0).
Pure python at import (no jax, no numpy): safe on the login node and in the laptop tests.

PHYSICS = the 3-D TGV training cases' (cs16 TGV k-twins of TGVL_64; cs_case.FLOWS['TGV'], parent setup file
experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/case_TGV_k2_64.json):
  gas        ideal, gamma = 5/3, R = 0.6 (c_v = 0.9, c_p = 1.5; c^2 = T at Tbar = 1)
  viscosity  mu = 1e-6, constant (JAX-Fluids CUSTOM value, unpatched)
  conduction K = kappa0 T^3 (JAX-Fluids CUSTOM 'lambda T: kappa0 * T**3', unpatched), kappa0 FIXED per case (the cs16
             twin rule: only the conductivity coefficient of the parent changes)
  window     developed start t0 = 1.2 (RK3 spin-up from u(0), cs_case.spinup_adaptive under the 2-D chain), window
             T_phys = 2000 x 4.0801502738578e-4 = 0.81603 (cs_case.FLOWS['TGV'] win x h_parent: TGVL's window), so
             t0 -> 2.01603 (spec v1 section 4: 'TGV 1.20 -> 2.016'); W = round(T_phys / h_RK3) (ljc.window_rule)
  ladder     the census rungs = the 3-D TGV ladder N = 123 130 138 147 156 165 175 184 200 220 (spec v1 section 5:
             ratio ~1.07, centred where HERM struggles) + the eval rungs 260 520 (bn_config_v2.json 'ladders' /
             'eval_extra_rungs' TGV); N steps over the window, so the SAME N = the same physical dt ~ T_phys / N as 3-D
INITIAL CONDITION (2-D): the 3-D P3 TGV (P3 README 'Initial condition', P3_DESIGN sec. 1) restricted to 2-D:
  u = V0 sin(2 pi x) cos(2 pi y),  v = -V0 cos(2 pi x) sin(2 pi y),  w = 0,  V0 = 0.35
  p = p0 + (rho0 V0^2 / 4) (cos 4 pi x + cos 4 pi y),   p0 = rho0 R Tbar = 0.6, rho0 = 1, Tbar = 1
  T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y),  rho = p / (R T)
  Source: the 2-D Taylor-Green vortex (Taylor & Green 1937, Proc. R. Soc. A 158:499; the 2-D incompressible exact
  solution): its pressure p0 + (rho0 V0^2 / 4)(cos 2kx + cos 2ky), k = 2 pi, is the exact balance of the 2-D velocity
  field (grad p = -rho0 (u . grad) u, verified in test_tg2).  The 3-D case's z-factor (cos 4 pi z + 2) / 16 and the
  cos(2 pi z) factors of u, v, T are dropped (z = 0 of the 3-D field has p amplitude 3/16 instead of 1/4 and is not a
  2-D balance: declared choice).  The temperature perturbation 0.5 cos 2 pi x cos 2 pi y is the 3-D one at z = 0.
Domain: [0, 1)^2 periodic (the 3-D unit box's x, y), slab z = 5 cells of dz = 4 dx (the 2-D chain's rule: JAX-Fluids
refuses fewer cells than halo cells, lk_phys header).
Labels: TG2k<kappa0 with p for the point>_<N> (trailing _<N>: cost3d.grid_of's parse = the x cells), e.g. TG2k0p2_64.
Flow name 'TG2' (new: never 'TGV', whose 3-D registry entries stay untouched)."""
import copy
import math

FLOW = "TG2"
GAMMA = 5.0 / 3.0
R = 0.6
CV = R / (GAMMA - 1.0)
CP = GAMMA * CV
MU = 1.0e-6
V0 = 0.35
RHO0 = 1.0
TBAR = 1.0
TAMP = 0.5
P0 = RHO0 * R * TBAR
L = 1.0
NZ = 5
DZ_FAC = 4
N_GRID = 64
KAPPAS_TRAIN = (0.2, 0.317, 0.8)            # order 5.1, d = 2 (0.317 here is a NEW 2-D case; the 3-D one stays sealed)
KAPPAS_VAL = (0.252, 0.4)                   # order 5.2, d = 2 (selection only, never trained on)
KAPPAS = KAPPAS_TRAIN + KAPPAS_VAL
T0 = 1.2                                    # cs_case.FLOWS['TGV']['t0']
WIN, H_PARENT = 2000, 4.0801502738578e-04   # cs_case.FLOWS['TGV'] win / h_parent (TGVL's window)
T_PHYS = WIN * H_PARENT
LADDER = (123, 130, 138, 147, 156, 165, 175, 184, 200, 220)   # bn_config_v2.json ladders.TGV
EVAL_RUNGS = (260, 520)                                        # bn_config_v2.json eval_extra_rungs.TGV
CENSUS_RUNGS = LADDER + EVAL_RUNGS
END_TIME = 4.5                              # the parent case JSON's end_time (JAX-Fluids field only; not the window)
LAW = "mu = 1e-6 constant, K = kappa0 T^3 (the case JSON's CUSTOM functions, JAX-Fluids unpatched: the 3-D TGV law)"
SOURCES = dict(
    physics="experiments/P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/"
            "case_TGV_k2_64.json + README.md (IC); cs16/cs_case.py FLOWS['TGV'] (t0, window, kappa0 twins)",
    ladder="experiments/spec/HERMES_benign_training_spec_v1_20261118.md section 5; nn2_inloop1/benign_v1/"
           "bn_config_v2.json ladders / eval_extra_rungs (TGV)",
    ic_2d="Taylor & Green 1937 (Proc. R. Soc. A 158:499), the 2-D TGV exact pressure; temperature = the 3-D one at z 0",
    slab="lecoanet_kh2d/lk_phys.py header (thin periodic slab, Nz 5, dz = 4 dx)")


def kappa_tag(k):
    return repr(float(k)).replace(".", "p")


def label(N, k):
    """TG2k<kappa0>_<N>"""
    return "%sk%s_%d" % (FLOW, kappa_tag(k), int(N))


def phys_label(N, k):
    """the 'lk_phys label' recorded beside the chain label (lk_phys.label's role)"""
    return "TG2_%d_k%s" % (int(N), kappa_tag(k))


def dx_of(N):
    return (L / N, L / N, DZ_FAC * L / N)


def shape_of(N):
    return (int(N), int(N), NZ)


def cells_of_N(N):
    return int(N) * int(N) * NZ


def split_of(k):
    k = float(k)
    if k in KAPPAS_TRAIN:
        return "FIT"
    if k in KAPPAS_VAL:
        return "SELECT"
    raise KeyError("tg2: kappa0 %r is not one of %s" % (k, KAPPAS))


def _f(x):
    return repr(float(x))


def ic_strings():
    """JAX-Fluids initial-condition lambdas (x, y, z) of the 2-D TGV (header)"""
    p = "(%s + (%s*%s**2/4.0)*(jnp.cos(4.0*jnp.pi*x) + jnp.cos(4.0*jnp.pi*y)))" % (_f(P0), _f(RHO0), _f(V0))
    T = "(%s*(1.0 + %s*jnp.cos(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)))" % (_f(TBAR), _f(TAMP))
    return dict(rho="lambda x, y, z: %s/(%s*%s)" % (p, _f(R), T),
                u="lambda x, y, z: %s*jnp.sin(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)" % _f(V0),
                v="lambda x, y, z: -%s*jnp.cos(2.0*jnp.pi*x)*jnp.sin(2.0*jnp.pi*y)" % _f(V0),
                w=0.0,
                p="lambda x, y, z: %s" % p)


def ic_numpy(np, x, y):
    """(rho, u, v, w, p) of the header formulas at points (x, y) -- the independent numpy evaluation"""
    p = P0 + (RHO0 * V0 ** 2 / 4.0) * (np.cos(4 * np.pi * x) + np.cos(4 * np.pi * y))
    T = TBAR * (1.0 + TAMP * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y))
    u = V0 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
    v = -V0 * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)
    return p / (R * T), u, v, 0.0 * x, p


def conductivity_string(k):
    return "lambda T: %s * T**3" % _f(k)


def case_json(N, k, end_time=END_TIME):
    """the JAX-Fluids case of one 2-D TGV slab (the 3-D parent's blocks; domain / IC / conductivity coefficient differ)"""
    nx, ny, nz = shape_of(N)
    dx = dx_of(N)
    return {
        "general": {"case_name": "tg2_TGV2D_k%s_%d" % (kappa_tag(k), int(N)), "end_time": float(end_time),
                    "save_path": "./results_tg2", "save_dt": 0.15},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {"x": {"cells": nx, "range": [0.0, L]},
                   "y": {"cells": ny, "range": [0.0, L]},
                   "z": {"cells": nz, "range": [0.0, nz * dx[2]]},
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        "boundary_conditions": {s: {"type": "PERIODIC"} for s in ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": ic_strings(),
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAMMA, "specific_gas_constant": R},
            "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": MU},
                          "bulk_viscosity": 0.0,
                          "thermal_conductivity": {"model": "CUSTOM", "value": conductivity_string(k)}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
        "lk": dict(N=int(N), chi=float(k), kappa0=float(k), mu=MU, law=LAW, flow=FLOW, tg2=True,
                   ic="2-D TGV (tg2_phys header)", sources=SOURCES)}


def strip_lk(case):
    c = copy.deepcopy(case)
    c.pop("lk", None)
    return c


def kappa_cv_max(T_max, rho_min, k):
    """max K / (rho c_v) estimate = kappa0 T^3 / (rho c_v)"""
    return float(k) * float(T_max) ** 3 / (float(rho_min) * CV)


def start_numbers(N=N_GRID, k=0.2):
    """u(0) numbers for the record (pure python): T range, max Mach, heat number per dt"""
    T_hi, T_lo = TBAR * (1 + TAMP), TBAR * (1 - TAMP)
    c_lo = math.sqrt(GAMMA * R * T_lo)
    d = dx_of(N)
    s = sum(1.0 / x ** 2 for x in d)
    return dict(T_min=T_lo, T_max=T_hi, mach_max=V0 / c_lo, kappa_cv_max_u0=kappa_cv_max(T_hi, 1.0, k), sigma_inv_dx2=s)
