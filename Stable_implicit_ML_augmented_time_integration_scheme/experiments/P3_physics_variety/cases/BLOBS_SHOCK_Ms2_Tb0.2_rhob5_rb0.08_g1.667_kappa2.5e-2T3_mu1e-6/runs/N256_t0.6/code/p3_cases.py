"""P3 physics-variety cases: the SINGLE source of every case's initial condition and run parameters (P3_DESIGN.md).

Pure python + numpy (no jax): safe on the login node.  Every consumer (build_case, preflight, run_pilot,
diagnostics, compare_grid, READMEs) takes the IC, geometry, t_end, save_dt, slice plane and lane id from here.

Two INDEPENDENT implementations of each IC (L008):
  * JAX-Fluids lambda strings (only `jnp`, one expression of x, y, z; evaluated by JAX-Fluids' setup_reader
    with eval(); its assert requires co_varnames == ('x','y','z'), so no local variables / comprehensions);
  * ic_numpy(family, X, Y, Z): the same formulas written separately in numpy (never by eval of the strings).
  preflight.py compares JAX-Fluids' initialised primitives against ic_numpy at the cell centres.

Keys: family in FAMILIES (TGV, SLAB_iso, SLAB_pres, KH, BLOBS) and try index i = 1, 2, 3 (the kappa0 try).
Lane ids (P3_DESIGN sec. 5): TGV_k<i>, SLABi_k<i>, SLABp_k<i>, KH_k<i>, BLOB_k<i>.
Common: gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), mu = 1e-6, kappa = "lambda T: <kappa0> * T**3" (kappa0 literal as
in P3_DESIGN sec. 1; parsed by kappa_law.py).
"""
import math

import numpy as np

GAMMA = 1.6666666666666667
R_GAS = 0.6
MU = 1.0e-6
CV = R_GAS / (GAMMA - 1.0)       # 0.9
CP = GAMMA * CV                  # 1.5
GRIDS = (32, 64, 128)
KAPPA_EXP = 3

# ============================================================================ parameters (P3_DESIGN sec. 1)
TGV = {"V0": 0.35, "p0": 0.6, "rho0": 1.0, "Tbar": 1.0, "dT": 0.5}
SLAB = {"Ts": 1.0, "T0": 1.0e-3, "xc": 0.5, "w": 0.05, "delta": 0.0078125}          # delta = 1/128
SLAB_ISO_P0 = 0.0006                                                                 # R rho0 T0 = 0.6*1*1e-3
KH = {"dU": 1.0, "Th": 4.0, "Tc": 1.0, "a": 0.03, "y1": 0.25, "y2": 0.75, "p0": 0.6, "A": 0.01, "sigma": 0.05,
      "kx": 2, "kz_amp": 0.25}
_MS, _RHO1, _P1 = 2.0, 1.0, 0.6
_C1 = math.sqrt(GAMMA * _P1 / _RHO1)                                                # 1.0
_P2 = _P1 * (2.0 * GAMMA * _MS**2 - (GAMMA - 1.0)) / (GAMMA + 1.0)
_RHO2 = _RHO1 * (GAMMA + 1.0) * _MS**2 / ((GAMMA - 1.0) * _MS**2 + 2.0)
_U2 = _MS * _C1 * (1.0 - _RHO1 / _RHO2)
BLOBS = {"Ms": _MS, "rho1": _RHO1, "p1": _P1, "rho2": _RHO2, "p2": _P2, "u2": _U2, "x_slab": [0.1, 0.3],
         "ds": 0.00390625, "Tb": 5.0, "rb": 0.08, "db": 0.0078125,                   # ds = 1/256, db = 1/128
         "centres": [[0.45, 0.50, 0.50], [0.62, 0.30, 0.35], [0.62, 0.70, 0.65]]}
# cold dense clouds (P3_DESIGN sec. 7, coordinator ruling 2026-09-26): same slab/centres/rb/db, Tb = 0.2 isobaric
BLOBS_COLD = {**BLOBS, "Tb": 0.2, "rhob": _P1 / (R_GAS * 0.2)}                        # rho_b = 5
assert abs(BLOBS_COLD["rhob"] - 5.0) < 1e-14
# design values (P3_DESIGN 1.4) pinned against the formulas above
assert abs(_C1 - 1.0) < 1e-15 and abs(_P2 - 2.85) < 1e-14 and abs(_RHO2 - 16.0 / 7.0) < 1e-14
assert abs(_U2 - 1.125) < 1e-14 and abs(_P2 / (_RHO2 * R_GAS) - 2.078125) < 1e-13


def _r(v):
    """float literal for a lambda string (repr round-trips exactly)."""
    return repr(float(v))


# ============================================================================ JAX-Fluids lambda strings
def _lam(expr):
    return "lambda x, y, z: " + expr


def _tgv_strings():
    q = TGV
    V0, p0, rho0, Tb, dT = (_r(q[k]) for k in ("V0", "p0", "rho0", "Tbar", "dT"))
    P = (f"({p0} + ({rho0}*{V0}**2/16.0)*(jnp.cos(4.0*jnp.pi*x) + jnp.cos(4.0*jnp.pi*y))"
         f"*(jnp.cos(4.0*jnp.pi*z) + 2.0))")
    T = f"({Tb}*(1.0 + {dT}*jnp.cos(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)))"
    return {"rho": _lam(f"{P}/({_r(R_GAS)}*{T})"),
            "u": _lam(f"{V0}*jnp.sin(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)"),
            "v": _lam(f"-{V0}*jnp.cos(2.0*jnp.pi*x)*jnp.sin(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)"),
            "w": 0.0, "p": _lam(P)}


def _slab_T_expr():
    q = SLAB
    x1, x2 = _r(q["xc"] - q["w"]), _r(q["xc"] + q["w"])          # 0.45, 0.55
    d = _r(q["delta"])
    S = f"(0.5*(jnp.tanh((x - {x1})/{d}) - jnp.tanh((x - {x2})/{d})))"
    return f"({_r(q['T0'])} + ({_r(q['Ts'])} - {_r(q['T0'])})*{S})"


def _slab_iso_strings():
    T = _slab_T_expr()
    return {"rho": _lam(f"{_r(SLAB_ISO_P0)}/({_r(R_GAS)}*{T})"), "u": 0.0, "v": 0.0, "w": 0.0,
            "p": SLAB_ISO_P0}


def _slab_pres_strings():
    T = _slab_T_expr()
    return {"rho": 1.0, "u": 0.0, "v": 0.0, "w": 0.0, "p": _lam(f"{_r(R_GAS)}*{T}")}


def _kh_strings():
    q = KH
    a, y1, y2 = _r(q["a"]), _r(q["y1"]), _r(q["y2"])
    S = f"(0.5*(jnp.tanh((y - {y1})/{a}) - jnp.tanh((y - {y2})/{a})))"
    T = f"({_r(q['Tc'])} + ({_r(q['Th'])} - {_r(q['Tc'])})*{S})"
    sg = _r(q["sigma"])
    kx2pi = _r(2.0 * q["kx"])                                           # sin(2 pi kx x) = sin(4 pi x)
    V = (f"{_r(q['A'])}*jnp.sin({kx2pi}*jnp.pi*x)*(1.0 + {_r(q['kz_amp'])}*jnp.cos(2.0*jnp.pi*z))"
         f"*(jnp.exp(-(y - {y1})**2/(2.0*{sg}**2)) + jnp.exp(-(y - {y2})**2/(2.0*{sg}**2)))")
    return {"rho": _lam(f"{_r(q['p0'])}/({_r(R_GAS)}*{T})"), "u": _lam(f"{_r(q['dU'])}*({S} - 0.5)"),
            "v": _lam(V), "w": 0.0, "p": q["p0"]}


def _blobs_strings(q=None):
    q = BLOBS if q is None else q
    ds, db, rb = _r(q["ds"]), _r(q["db"]), _r(q["rb"])
    xa, xb = (_r(v) for v in q["x_slab"])
    H = f"(0.5*(jnp.tanh((x - {xa})/{ds}) - jnp.tanh((x - {xb})/{ds})))"
    bs = []
    for cx, cy, cz in q["centres"]:
        dist = f"jnp.sqrt((x - {_r(cx)})**2 + (y - {_r(cy)})**2 + (z - {_r(cz)})**2)"
        bs.append(f"0.5*(1.0 - jnp.tanh(({dist} - {rb})/{db}))")
    Tamb = f"(1.0 + ({_r(q['Tb'])} - 1.0)*({' + '.join(bs)}))"
    rho_amb = f"({_r(q['p1'])}/({_r(R_GAS)}*{Tamb}))"
    return {"rho": _lam(f"{H}*{_r(q['rho2'])} + (1.0 - {H})*{rho_amb}"),
            "u": _lam(f"{H}*{_r(q['u2'])}"), "v": 0.0, "w": 0.0,
            "p": _lam(f"{H}*{_r(q['p2'])} + (1.0 - {H})*{_r(q['p1'])}")}


# ============================================================================ numpy implementation (independent)
def _tanh_step(s, width):
    return np.tanh(s / width)


def ic_numpy(family, X, Y, Z):
    """dict rho, u, v, w, p, T on the given coordinate arrays (formulas of P3_DESIGN sec. 1, written in numpy)."""
    X, Y, Z = (np.asarray(a, dtype=np.float64) for a in (X, Y, Z))
    zero = np.zeros(np.broadcast(X, Y, Z).shape)
    tp = 2.0 * np.pi
    if family == "TGV":
        q = TGV
        u = q["V0"] * np.sin(tp * X) * np.cos(tp * Y) * np.cos(tp * Z)
        v = -q["V0"] * np.cos(tp * X) * np.sin(tp * Y) * np.cos(tp * Z)
        p = q["p0"] + q["rho0"] * q["V0"] ** 2 / 16.0 * (np.cos(2 * tp * X) + np.cos(2 * tp * Y)) * (np.cos(2 * tp * Z) + 2.0)
        T = q["Tbar"] * (1.0 + q["dT"] * np.cos(tp * X) * np.cos(tp * Y) * np.cos(tp * Z))
        rho = p / (R_GAS * T)
        return {"rho": rho, "u": u, "v": v, "w": zero, "p": p, "T": T}
    if family in ("SLAB_iso", "SLAB_pres"):
        q = SLAB
        S = 0.5 * (_tanh_step(X - (q["xc"] - q["w"]), q["delta"]) - _tanh_step(X - (q["xc"] + q["w"]), q["delta"]))
        T = q["T0"] + (q["Ts"] - q["T0"]) * S + zero
        if family == "SLAB_iso":
            p = SLAB_ISO_P0 + zero
            rho = p / (R_GAS * T)
        else:
            rho = 1.0 + zero
            p = R_GAS * T
        return {"rho": rho, "u": zero.copy(), "v": zero.copy(), "w": zero.copy(), "p": p, "T": T}
    if family == "KH":
        q = KH
        s = 0.5 * (_tanh_step(Y - q["y1"], q["a"]) - _tanh_step(Y - q["y2"], q["a"])) + zero
        u = q["dU"] * (s - 0.5)
        T = q["Tc"] + (q["Th"] - q["Tc"]) * s
        p = q["p0"] + zero
        rho = p / (R_GAS * T)
        g = (np.exp(-(Y - q["y1"]) ** 2 / (2 * q["sigma"] ** 2)) + np.exp(-(Y - q["y2"]) ** 2 / (2 * q["sigma"] ** 2)))
        v = q["A"] * np.sin(tp * q["kx"] * X) * (1.0 + q["kz_amp"] * np.cos(tp * Z)) * g
        return {"rho": rho, "u": u, "v": v + zero, "w": zero.copy(), "p": p, "T": T}
    if family in ("BLOBS", "BLOBS_cold"):
        q = BLOBS if family == "BLOBS" else BLOBS_COLD
        H = 0.5 * (_tanh_step(X - q["x_slab"][0], q["ds"]) - _tanh_step(X - q["x_slab"][1], q["ds"])) + zero
        bsum = zero.copy()
        for c in q["centres"]:
            dist = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2)
            bsum = bsum + 0.5 * (1.0 - _tanh_step(dist - q["rb"], q["db"]))
        Tamb = 1.0 + (q["Tb"] - 1.0) * bsum
        rho_amb = q["p1"] / (R_GAS * Tamb)
        rho = H * q["rho2"] + (1.0 - H) * rho_amb
        p = H * q["p2"] + (1.0 - H) * q["p1"]
        u = H * q["u2"]
        return {"rho": rho, "u": u, "v": zero.copy(), "w": zero.copy(), "p": p, "T": p / (rho * R_GAS)}
    raise KeyError(family)


# ============================================================================ families / tries
FAMILIES = {
    "TGV": dict(lane="TGV", name="TGV_M0.35_dT0.5_g1.667_kappa{k}T3_mu1e-6", kappa0=("0.025", "0.05", "0.1"),
                t_end=4.5, save_dt=0.15, slice_z=0.5, geometry="periodic_3d", T0_ref=TGV["Tbar"],
                strings=_tgv_strings, ic={"kind": "tgv", **TGV},
                horizon="9.9 t_c, t_c = L/V0 = 1/(2 pi 0.35) = 0.4547 (covers the TGV dissipation peak t/t_c ~ 9)"),
    "SLAB_iso": dict(lane="SLABi", name="SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa{k}T3_mu1e-6",
                     kappa0=("6e-5", "2e-4", "6e-4"), t_end=1.0, save_dt=0.04, slice_z=0.5, geometry="planar_x",
                     T0_ref=SLAB["T0"], strings=_slab_iso_strings,
                     ic={"kind": "slab", "variant": "isobaric", **SLAB, "p0": SLAB_ISO_P0},
                     horizon="t = 1.0: planar-blast estimate puts the two shocks' meeting at x = 0 near t ~ 1.1"),
    "SLAB_pres": dict(lane="SLABp", name="SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa{k}T3_mu1e-6",
                      kappa0=("0.216", "0.648", "1.944"), t_end=1.0, save_dt=0.04, slice_z=0.5, geometry="planar_x",
                      T0_ref=SLAB["T0"], strings=_slab_pres_strings,
                      ic={"kind": "slab", "variant": "pressurized", **SLAB, "rho": 1.0},
                      horizon="t = 1.0: planar-blast estimate puts the two shocks' meeting at x = 0 near t ~ 1.1"),
    "KH": dict(lane="KH", name="KH_dU1_Th4_Tc1_a0.03_g1.667_kappa{k}T3_mu1e-6", kappa0=("1e-3", "3e-3", "9e-3"),
               t_end=2.0, save_dt=0.05, slice_z=0.5, geometry="shear_y", T0_ref=KH["Tc"], strings=_kh_strings,
               ic={"kind": "kh", **KH}, horizon="2 crossing times L/dU = 1 (linear growth rate ~5 for k = 4 pi)"),
    "BLOBS": dict(lane="BLOB", name="BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa{k}T3_mu1e-6",
                  kappa0=("1.2e-2", "3.6e-2", "1.0e-1"), t_end=1.0, save_dt=0.025, slice_z=0.5, geometry="planar_x",
                  T0_ref=1.0, strings=_blobs_strings, ic={"kind": "shock_blobs", **BLOBS},
                  horizon="2 domain crossings 1/W = 0.5 (W = Ms c1 = 2)"),
    "BLOBS_cold": dict(lane="BLOBc", name="BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa{k}T3_mu1e-6",
                       kappa0=("2.5e-2", "5.0e-2", "1.0e-1"), t_end=1.0, save_dt=0.025, slice_z=0.5,
                       geometry="planar_x", T0_ref=1.0, strings=lambda: _blobs_strings(BLOBS_COLD),
                       ic={"kind": "shock_blobs", **BLOBS_COLD},
                       horizon="2 domain crossings 1/W = 0.5 (W = Ms c1 = 2); shock reaches cloud 1 (x = 0.37) at t = 0.035"),
}
# diagnostic constants per family (P3_DESIGN sec. 4)
DIAG = {"TGV": {}, "SLAB_iso": {"T_front": 100.0 * SLAB["T0"]}, "SLAB_pres": {"T_front": 100.0 * SLAB["T0"]},
        "KH": {"dU": KH["dU"], "Tc": KH["Tc"], "Th": KH["Th"]},
        "BLOBS": {"T_hot": 3.0, "t_wrap": 0.35},
        "BLOBS_cold": {"T_cold": 0.6, "t_wrap": 0.35}}


# approved horizons for the production grids (coordinator, 2026-09-26): SLAB_pres 32^3 scans showed the two shocks
# meeting at x = 0 at t = 0.76-0.80 -> t_end = 0.72 at 64^3/128^3.  The run folder name N<N>_t<t_end> carries it.
T_END_PRODUCTION = {"SLAB_pres": 0.72}
# per-grid horizons (coordinator, 2026-09-26, Sanaa "run 256"): BLOBc_k1 at 256^3 to t = 0.6 only (full cloud
# evaporation at t = 0.475 / 0.50 on 64^3 / 128^3; the grid test compares 128 vs 256 on t <= 0.6).
T_END_GRID = {("BLOBS_cold", 256): 0.6}


def lane_id(family, i):
    return f"{FAMILIES[family]['lane']}_k{i}"


def case_name(family, i):
    f = FAMILIES[family]
    return f["name"].format(k=f["kappa0"][i - 1])


def t_end_for(family, N):
    """t_end of the run at grid N: the design value, or the approved production horizon for N >= 64."""
    if (family, N) in T_END_GRID:
        return T_END_GRID[(family, N)]
    if N >= 64 and family in T_END_PRODUCTION:
        return T_END_PRODUCTION[family]
    return FAMILIES[family]["t_end"]


def run_name(family, N):
    return f"N{N}_t{t_end_for(family, N)!r}"


def t_end_from_run_folder(run_root):
    """t_end parsed from a run folder name N<N>_t<t_end>; None if the name does not match."""
    import os
    import re
    m = re.fullmatch(r"N(\d+)_t([0-9.]+)", os.path.basename(os.path.normpath(run_root)))
    return float(m.group(2)) if m else None


def kappa_law_string(family, i):
    return f"lambda T: {FAMILIES[family]['kappa0'][i - 1]} * T**{KAPPA_EXP}"


def all_cases():
    return [(fam, i) for fam in FAMILIES for i in (1, 2, 3)]


def by_lane(lane):
    """(family, i) from a lane id such as TGV_k2 (optionally suffixed _32/_128)."""
    for fam, i in all_cases():
        if lane == lane_id(fam, i) or lane.startswith(lane_id(fam, i) + "_"):
            return fam, i
    raise KeyError(f"unknown P3 lane {lane!r}")


def by_case_name(name):
    for fam, i in all_cases():
        if case_name(fam, i) == name:
            return fam, i
    raise KeyError(f"unknown P3 case name {name!r}")


def spec(family, i, t_end=None):
    """Everything a consumer needs about one try (plain python types); t_end overrides the design horizon."""
    f = FAMILIES[family]
    return {"family": family, "try": i, "lane": lane_id(family, i), "case": case_name(family, i),
            "kappa0_literal": f["kappa0"][i - 1], "kappa0": float(f["kappa0"][i - 1]),
            "kappa": kappa_law_string(family, i), "t_end": f["t_end"] if t_end is None else float(t_end), "save_dt": f["save_dt"],
            "slice_z": f["slice_z"], "geometry": f["geometry"], "T0_ref": f["T0_ref"],
            "ic": dict(f["ic"]), "ic_strings": f["strings"](), "diag": dict(DIAG[family]),
            "horizon": f["horizon"]}


# ============================================================================ helpers used by several consumers
def cell_centres(N):
    return (np.arange(N, dtype=np.float64) + 0.5) / N


def ic_on_grid(family, N):
    x = cell_centres(N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return ic_numpy(family, X, Y, Z)


def dt_limits(f, N, kappa0, cfl=0.5, kappa_exp=KAPPA_EXP):
    """P2 sec.-6 formula (== JAX-Fluids time_step_size.py at 819edcd), CFL included, on fields f (dict)."""
    dx = 1.0 / N
    c = np.sqrt(GAMMA * f["p"] / f["rho"])
    kap = kappa0 * f["T"] ** kappa_exp
    lim = {"acoustic": cfl * dx / np.max(np.abs(f["u"]) + np.abs(f["v"]) + np.abs(f["w"]) + 3.0 * c),
           "viscous": cfl * (3.0 / 14.0) * dx ** 2 / np.max(MU / f["rho"]),
           "heat_cp": cfl * 0.1 * dx ** 2 / np.max(kap / (f["rho"] * CP)),
           "heat_cv": cfl * 0.1 * dx ** 2 / np.max(kap / (f["rho"] * CV))}
    lim = {k: float(v) for k, v in lim.items()}
    b = min(("acoustic", "viscous", "heat_cp"), key=lambda k: lim[k])
    lim["binding"] = b
    lim["dt"] = lim[b]
    return lim


def stiffness_ratio(f, N, kappa0, kappa_exp=KAPPA_EXP):
    """ratio_cv_over_ac_3vmag = (12 max alpha_cv/dx^2) / (3 max(|v|+c)/dx) (P2 diagnostics definition)."""
    dx = 1.0 / N
    c = np.sqrt(GAMMA * f["p"] / f["rho"])
    vm = np.sqrt(f["u"] ** 2 + f["v"] ** 2 + f["w"] ** 2)
    a_cv = kappa0 * f["T"] ** kappa_exp / (f["rho"] * CV)
    return float((12.0 * a_cv.max() / dx ** 2) / (3.0 * (vm + c).max() / dx))


def max_mach(f):
    c = np.sqrt(GAMMA * f["p"] / f["rho"])
    return float(np.max(np.sqrt(f["u"] ** 2 + f["v"] ** 2 + f["w"] ** 2) / c))


# ============================================================================ human-readable IC formulas (README / plot footers)
IC_TEXT = {
    "TGV": ["u = V0 sin(2 pi x) cos(2 pi y) cos(2 pi z),  v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z),  w = 0,  V0 = 0.35",
            "p = p0 + (rho0 V0^2/16) (cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2),  p0 = rho0 R Tbar = 0.6,  rho0 = 1,  Tbar = 1",
            "T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y cos 2 pi z),  rho = p/(R T)"],
    "SLAB_iso": ["S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128",
                 "T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3",
                 "isobaric: p = p0 = R rho0 T0 = 6e-4 uniform,  rho = p0/(R T),  v = 0"],
    "SLAB_pres": ["S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],  delta = 1/128",
                  "T = T0 + (Ts - T0) S(x),  Ts = 1,  T0 = 1e-3",
                  "pressurized: rho = 1 uniform,  p = R T,  v = 0"],
    "KH": ["s(y) = 0.5 [tanh((y - 0.25)/a) - tanh((y - 0.75)/a)],  a = 0.03",
           "u = dU (s - 1/2),  dU = 1;  T = Tc + (Th - Tc) s,  Tc = 1,  Th = 4;  p = p0 = 0.6;  rho = p0/(R T)",
           "v = A sin(4 pi x) (1 + 0.25 cos 2 pi z) [exp(-(y-0.25)^2/(2 sigma^2)) + exp(-(y-0.75)^2/(2 sigma^2))],"
           "  A = 0.01,  sigma = 0.05;  w = 0"],
    "BLOBS": ["ambient rho1 = 1, p1 = 0.6 (T = 1, c1 = 1); Mach-2 Rankine-Hugoniot state p2 = 2.85, rho2 = 16/7, u2 = 1.125"
              " (T2 = 2.078125, shock speed W = 2)",
              "H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)],  ds = 1/256",
              "b_k = 0.5 [1 - tanh((|x - x_k| - rb)/db)],  rb = 0.08,  db = 1/128,  Tb = 5,"
              "  x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65)",
              "T_amb = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)",
              "rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0"],
    "BLOBS_cold": ["ambient rho1 = 1, p1 = 0.6 (T = 1, c1 = 1); Mach-2 Rankine-Hugoniot state p2 = 2.85, rho2 = 16/7, u2 = 1.125"
                   " (T2 = 2.078125, shock speed W = 2)",
                   "H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)],  ds = 1/256",
                   "b_k = 0.5 [1 - tanh((|x - x_k| - rb)/db)],  rb = 0.08,  db = 1/128,  Tb = 0.2 (cold dense clouds, rho_b = 5),"
                   "  x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65)",
                   "T_amb = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)  (clouds isobaric with the ambient)",
                   "rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0"],
}
COMMON_TEXT = ("periodic unit box [0,1]^3; gamma = 5/3, R = 0.6 (= 1/gamma, c^2 = T), c_v = 0.9, c_p = 1.5; "
               "mu = 1e-6 (constant); kappa = kappa0 T^3")
