"""tgvh_cases.py -- run table, case files and schedules of the high-Re TGV campaign
(spec experiments/spec/REPRO_3D_TGV_highRe_DFGY2007_spec.md, v1 16 Nov 2026, sha256 167b11ee...).  Pure Python.

Goffrey et al. 2017 (A&A 600, A7) section 5 / Drikakis et al. 2007 (DFGY2007): inviscid compressible TGV, ILES,
box [0, 2 pi)^3, rho0 = 1, u0 = 1, p = p0 + (1/16) rho0 u0^2 (2 + cos 2z)(cos 2x + cos 2y), p0 = rho0 u0^2/(gamma Ms^2).
Numerics = the truth numerical setup (repro_cases.TRUTH_NUMERICAL_SETUP) with viscous / heat flux off; TH5, TH6 CFL 0.25.
"""
import copy
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)
import repro_cases as RC          # noqa: E402  (truth numerical setup, tkey; read only)

GAMMA = 1.4                        # spec value (Goffrey section 5 does not state gamma for the TGV)
RHO0, U0 = 1.0, 1.0
T_END = 20.0
DT_OUT = 0.01
SNAP_M = 64

RUNS = {
    "TH1": dict(Ms=0.28, N=256, CFL=0.5),
    "TH2": dict(Ms=0.28, N=128, CFL=0.5),
    "TH3": dict(Ms=0.28, N=64, CFL=0.5),
    "TH4": dict(Ms=0.35, N=256, CFL=0.5),
    "TH5": dict(Ms=0.28, N=256, CFL=0.25),
    "TH6": dict(Ms=0.28, N=128, CFL=0.25),
}
JOB_A = ("TH5", "TH1", "TH4")              # 256^3, one per H200 (spec 1.3)
JOB_B = ("TH6", "TH2", "TH3")              # 128^3 / 64^3 on one L40S
PLANE_RUNS = ("TH1", "TH2", "TH3", "TH4")
PLANE_TIMES = (0.0, 2.0, 4.0, 6.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0)
SNAP_TIMES = tuple(float(2 * i) for i in range(11))
SPEC_TIMES = tuple(float(i) for i in range(21))     # includes 9.0 and 10.0 (spec 4.2)


def p0_of(Ms):
    """p0 = rho0 u0^2 / (gamma Ms^2) (spec 2; Ms with the uniform c0 = sqrt(gamma p0/rho0))"""
    return RHO0 * U0 ** 2 / (GAMMA * Ms ** 2)


def run_spec(rid):
    r = dict(RUNS[rid])
    r["id"] = rid
    r["case"] = "TGVH"
    r["t_end"] = T_END
    r["p0"] = p0_of(r["Ms"])
    return r


def case_json(rid, save_path):
    r = run_spec(rid)
    N, p0 = int(r["N"]), r["p0"]
    ax = {"cells": N, "range": [0.0, 2.0 * math.pi]}
    pert = "(1.0/16.0)*%r*%r**2*(2.0+jnp.cos(2*z))*(jnp.cos(2*x)+jnp.cos(2*y))" % (RHO0, U0)
    return {
        "general": {"case_name": "tgvh_%s" % rid, "end_time": T_END, "save_path": save_path, "save_dt": 1.0e3},
        "restart": {"is_restart": False, "file_path": ""},
        "domain": {"x": dict(ax), "y": dict(ax), "z": dict(ax),
                   "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
        "boundary_conditions": {f: {"type": "PERIODIC"} for f in ("east", "west", "north", "south", "top", "bottom")},
        "initial_condition": {
            "rho": "lambda x,y,z: %r + 0.0*x" % RHO0,
            "u": "lambda x,y,z: %r*jnp.sin(x)*jnp.cos(y)*jnp.cos(z)" % U0,
            "v": "lambda x,y,z: -%r*jnp.cos(x)*jnp.sin(y)*jnp.cos(z)" % U0,
            "w": "lambda x,y,z: 0.0*x",
            "p": "lambda x,y,z: %r + %s" % (p0, pert)},
        "material_properties": {
            "equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAMMA, "specific_gas_constant": 1.0},
            "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": 0.0}, "bulk_viscosity": 0.0,
                          "thermal_conductivity": {"model": "CUSTOM", "value": 0.0}}},
        "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                             "velocity_reference": 1.0, "temperature_reference": 1.0},
        "output": {"primitives": ["density", "velocity", "pressure", "temperature"]},
    }


def numerical_setup(rid):
    d = copy.deepcopy(RC.TRUTH_NUMERICAL_SETUP)
    d["active_physics"]["is_viscous_flux"] = False
    d["active_physics"]["is_heat_flux"] = False
    if RUNS[rid]["CFL"] != 0.5:
        d["conservatives"]["time_integration"]["CFL"] = float(RUNS[rid]["CFL"])
    return d


def numerics_diff(rid):
    a, b = RC.TRUTH_NUMERICAL_SETUP, numerical_setup(rid)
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


tkey = RC.tkey


def kidx(t):
    return int(round(t / DT_OUT))


def schedule(rid, t_end=None):
    T = T_END if t_end is None else t_end
    K = kidx(T)
    ev = {k: {"scalars"} for k in range(K + 1)}

    def add(ts, name):
        for t in ts:
            if kidx(t) <= K:
                ev[kidx(t)].add(name)
    add(SPEC_TIMES, "spectra")
    add(SNAP_TIMES, "snap64")
    if rid in PLANE_RUNS:
        add(PLANE_TIMES, "planes")
    return ev
