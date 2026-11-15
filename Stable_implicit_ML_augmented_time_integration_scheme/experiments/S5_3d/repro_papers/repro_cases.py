"""repro_cases.py -- the run table, case files and output schedules of the paper-reproduction campaign
(spec experiments/spec/REPRO_3D_PengYang2018_SanMaulik2018_spec_v1.md, v1 15 Nov 2026).  Pure Python, no jax.

TGV = Peng & Yang (2018) PRF 3, 014601 (arXiv:1711.08971); KH = San & Maulik (2018) NPG 25, 457.
Numerics = the truth runs' numerical_setup.json (P3 TGV_k2 setup, JAX-Fluids 819edcd) byte for byte, except:
  KS*: is_viscous_flux / is_heat_flux false (Euler, spec 4.1); KS6: CFL 0.25; TP7: fixed_timestep 5.0e-4.
"""
import copy
import json
import math

TWO_PI = 2.0 * math.pi
GAMMA = 1.4

# the truth numerical setup (P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/
# numerical_setup.json, sha256 recorded by repro_run at build); copied here verbatim so the job reads no other tree
TRUTH_NUMERICAL_SETUP = {
    "conservatives": {
        "halo_cells": 5,
        "time_integration": {"integrator": "RK3", "CFL": 0.5},
        "convective_fluxes": {
            "convective_solver": "GODUNOV",
            "godunov": {"riemann_solver": "HLLC", "signal_speed": "EINFELDT",
                        "reconstruction_stencil": "WENO5-Z", "reconstruction_variable": "CHAR-PRIMITIVE"}},
        "dissipative_fluxes": {"reconstruction_stencil": "CENTRAL4", "derivative_stencil_center": "CENTRAL4",
                               "derivative_stencil_face": "CENTRAL4"},
        "positivity": {"flux_limiter": "NASA", "flux_partition": "UNIFORM", "is_interpolation_limiter": True,
                       "limit_velocity": False}},
    "active_physics": {"is_convective_flux": True, "is_viscous_flux": True, "is_heat_flux": True,
                       "is_volume_force": False},
    "precision": {"is_double_precision_compute": True, "is_double_precision_output": True},
    "output": {"is_xdmf": False, "derivative_stencil": "CENTRAL4",
               "logging": {"is_positivity": True, "is_only_last_stage": False}},
}
TRUTH_NUMERICAL_SETUP_SHA256 = None   # filled by test_repro against the repo file (sha of the canonical json dump)

# ------------------------------------------------------------------------------------------------ run table (spec 3.3, 4.2)
RUNS = {
    "TP1": dict(case="TGV", Ma=0.5, N=256),
    "TP2": dict(case="TGV", Ma=1.0, N=256),
    "TP3": dict(case="TGV", Ma=1.5, N=256),
    "TP4": dict(case="TGV", Ma=2.0, N=256),
    "TP5": dict(case="TGV", Ma=2.0, N=128),
    "TP6": dict(case="TGV", Ma=2.0, N=64),
    "TP7": dict(case="TGV", Ma=2.0, N=128, fixed_dt=5.0e-4),
    "TP8": dict(case="TGV", Ma=0.5, N=128, p_reading="rhoU2"),
    "TP9": dict(case="TGV", Ma=0.5, N=128),
    "TP10": dict(case="TGV", Ma=0.5, N=64),
    "KS1": dict(case="KH", alpha=0.5, N=256),
    "KS2": dict(case="KH", alpha=1.0, N=256),
    "KS3": dict(case="KH", alpha=0.25, N=256),
    "KS4": dict(case="KH", alpha=0.5, N=128),
    "KS5": dict(case="KH", alpha=0.5, N=64),
    "KS6": dict(case="KH", alpha=0.5, N=128, CFL=0.25),
}
JOB_A = ("TP1", "TP2", "TP3", "TP4", "KS1", "KS2", "KS3")                       # 256^3 (Sanaa's amendment 15 Nov)
JOB_B = ("TP5", "TP6", "TP7", "TP8", "TP9", "TP10", "KS4", "KS5", "KS6")         # 64^3 + 128^3
SNAP64_RUNS = ("TP4", "TP5", "TP6", "TP7", "TP1", "TP9", "TP10", "KS1", "KS4", "KS5", "KS6")   # spec 6.4
SF_RUNS = ("KS1", "KS2", "KS3")                                                  # spec 6.7

T_END = {"TGV": 10.0, "KH": 5.0}
SNAP_M = 64                         # snap64 block size target (min(64, N) in tests at N < 64)
DT_OUT = 0.01                       # scalars every 0.01 (spec 6.1, 6.5); every listed time is on this grid


def run_spec(rid):
    r = dict(RUNS[rid])
    r["id"] = rid
    r.setdefault("fixed_dt", None)
    r.setdefault("CFL", 0.5)
    r.setdefault("p_reading", "rhoRT")
    r["t_end"] = T_END[r["case"]]
    return r


def R_gas(Ma):
    """R = 1/(gamma Ma^2) (spec 3.2)"""
    return 1.0 / (GAMMA * Ma ** 2)


# ------------------------------------------------------------------------------------------------ case files
def _domain(N, lo, hi):
    ax = {"cells": int(N), "range": [lo, hi]}
    return {"x": dict(ax), "y": dict(ax), "z": dict(ax), "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}}


_PERIODIC = {f: {"type": "PERIODIC"} for f in ("east", "west", "north", "south", "top", "bottom")}


def mu_lambda_str():
    return "lambda T: (1.0/400.0)*1.40417*T**1.5/(T+0.40417)"


def kappa_lambda_str(Ma):
    return "lambda T: (1.0/400.0)*1.40417*T**1.5/(T+0.40417)/(0.4*%r**2)/0.7" % float(Ma)


def tgv_case(rid, save_path):
    r = run_spec(rid)
    Ma, N = float(r["Ma"]), int(r["N"])
    pert = "(1.0/16.0)*(jnp.cos(2*x)+jnp.cos(2*y))*(jnp.cos(2*z)+2.0)"
    if r["p_reading"] == "rhoRT":            # primary: their Eq. 17 in rho_inf R T_inf units (spec 3.2 table)
        p = "lambda x,y,z: (1.0 + %s)/(1.4*%r**2)" % (pert, Ma)
        rho = "lambda x,y,z: 1.0 + %s" % pert
    else:                                     # TP8: the (1/16) perturbation in rho_inf U^2 units; rho = gamma Ma^2 p (T = 1)
        p = "lambda x,y,z: 1.0/(1.4*%r**2) + %s" % (Ma, pert)
        rho = "lambda x,y,z: 1.4*%r**2*(1.0/(1.4*%r**2) + %s)" % (Ma, Ma, pert)
    return {
        "general": {"case_name": "repro_%s" % rid, "end_time": r["t_end"], "save_path": save_path, "save_dt": 1.0e3},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": _domain(N, 0.0, TWO_PI),
        "boundary_conditions": copy.deepcopy(_PERIODIC),
        "initial_condition": {
            "rho": rho,
            "u": "lambda x,y,z: jnp.sin(x)*jnp.cos(y)*jnp.cos(z)",
            "v": "lambda x,y,z: -jnp.cos(x)*jnp.sin(y)*jnp.cos(z)",
            "w": "lambda x,y,z: 0.0*x",
            "p": p},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAMMA, "specific_gas_constant": R_gas(Ma)},
            "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": mu_lambda_str()},
                          "bulk_viscosity": 0.0,
                          "thermal_conductivity": {"model": "CUSTOM", "value": kappa_lambda_str(Ma)}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
    }


def kh_case(rid, save_path):
    r = run_spec(rid)
    a, N = float(r["alpha"]), int(r["N"])
    return {
        "general": {"case_name": "repro_%s" % rid, "end_time": r["t_end"], "save_path": save_path, "save_dt": 1.0e3},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": _domain(N, -0.5, 0.5),
        "boundary_conditions": copy.deepcopy(_PERIODIC),
        "initial_condition": {
            "rho": "lambda x,y,z: jnp.where(jnp.abs(y) < 0.25, 2.0, 1.0)",
            "u": "lambda x,y,z: jnp.where(jnp.abs(y) < 0.25, -%r, %r)" % (a, a),
            "v": "lambda x,y,z: 0.01*jnp.sin(4.0*jnp.pi*x)",
            "w": "lambda x,y,z: 0.01*jnp.sin(4.0*jnp.pi*z)",
            "p": "lambda x,y,z: 2.5 + 0.0*x"},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAMMA, "specific_gas_constant": 1.0},
            "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": 0.0}, "bulk_viscosity": 0.0,
                          "thermal_conductivity": {"model": "CUSTOM", "value": 0.0}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
    }


def case_json(rid, save_path):
    return tgv_case(rid, save_path) if RUNS[rid]["case"] == "TGV" else kh_case(rid, save_path)


def numerical_setup(rid):
    r = run_spec(rid)
    d = copy.deepcopy(TRUTH_NUMERICAL_SETUP)
    ti = d["conservatives"]["time_integration"]
    if r["case"] == "KH":
        d["active_physics"]["is_viscous_flux"] = False
        d["active_physics"]["is_heat_flux"] = False
    if r["CFL"] != 0.5:
        ti["CFL"] = float(r["CFL"])
    if r["fixed_dt"] is not None:
        ti["fixed_timestep"] = float(r["fixed_dt"])
    return d


def numerics_diff(rid):
    """the keys that differ from the truth numerical setup (for the LOG / run_info)"""
    a, b = TRUTH_NUMERICAL_SETUP, numerical_setup(rid)
    out = []

    def walk(x, y, path):
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                out.append("%s/%s: %r -> %r" % (path, k, x.get(k), y.get(k)))
            elif isinstance(x[k], dict):
                walk(x[k], y[k], path + "/" + k)
            elif x[k] != y[k]:
                out.append("%s/%s: %r -> %r" % (path, k, x[k], y[k]))
    walk(a, b, "")
    return out


# ------------------------------------------------------------------------------------------------ output schedule
def tkey(t):
    """t2p2 for 2.2, t5p0 for 5.0, t10p0 for 10 (spec 6 conventions)"""
    s = ("%.2f" % t).rstrip("0")
    if s.endswith("."):
        s += "0"
    return "t" + s.replace(".", "p")


def kidx(t):
    """index on the 0.01 output grid"""
    return int(round(t / DT_OUT))


def schedule(rid):
    """{k: set of event names} for k = 0 .. K on the 0.01 grid; every event of spec 6 for this run"""
    r = run_spec(rid)
    K = kidx(r["t_end"])
    ev = {k: {"scalars"} for k in range(K + 1)}

    def add(ts, name):
        for t in ts:
            if kidx(t) <= K:                 # (shortened t_end in tests)
                ev[kidx(t)].add(name)
    halves = [0.5 * i for i in range(int(round(2 * r["t_end"])) + 1)]
    add(halves, "spectra")
    if r["case"] == "TGV":
        add([3.0], "plane_fig12")
        add([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "plane_fig6")
        add([0.0, 1.0, 2.0, 3.0, 4.0], "plane_xpi")
        add([2.2, 2.5], "line_fig7")
        if rid in SNAP64_RUNS:
            add([float(i) for i in range(11)], "snap64")
    else:
        add(halves, "kh_fields")
        add([5.0], "spectra_transverse")
        if rid in SF_RUNS:
            add([5.0], "sf")
        if rid in SNAP64_RUNS:
            add(halves, "snap64")
    return ev


def plan():
    out = {}
    for rid in RUNS:
        s = schedule(rid)
        counts = {}
        for names in s.values():
            for n in names:
                counts[n] = counts.get(n, 0) + 1
        out[rid] = dict(run_spec(rid), events=counts, numerics_diff=numerics_diff(rid))
    return out


if __name__ == "__main__":
    print(json.dumps(plan(), indent=1))
