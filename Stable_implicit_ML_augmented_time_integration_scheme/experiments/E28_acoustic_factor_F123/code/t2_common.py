"""E28 T2/T3 shared definitions: ladder, arms, cell timing, result paths.

Cell = one (state, arm, acoustic CFL): u_{-1} = U0 at t = 0, u_0 = SSP-RK3 (linear-weight f) over dt in substeps
<= h_RK3/2 (E13/E18 rk3_sub start, e28_precond.start_pair; the SAME start for every arm), then 30 steps of the
scheme -> end time T = 31 dt (E26 hot-bump convention "1 RK3 start + 30 steps").  Checkpoints after steps 10, 20, 30
(t = 11, 21, 31 dt).  dt = CFL dx / max(c + |u|) at U0 (acoustic CFL convention, COMMON_RULES 7).
Every checkpoint time is an integer multiple of t_unit = 0.25 dx / max(c+|u|) (the CFL-0.25 step), so ONE reference
run and ONE RK3-own-step run per state serve every cell.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
RES = os.path.join(E28, "results", "T2")
RES3 = os.path.join(E28, "results", "T3")
REFD = os.path.join(RES, "ref")
COMPD = os.path.join(RES, "comp")
LOGD = os.path.join(RES, "logs")
for _d in (RES, RES3, REFD, COMPD, LOGD):
    os.makedirs(_d, exist_ok=True)

LADDER = (0.25, 0.5, 1, 2, 4, 8, 16, 32)
N_STEPS = 30
CHECK_STEPS = (10, 20, 30)            # scheme steps after the start; time = (1 + step) dt
CFL_UNIT = 0.25


def mult_of(cfl, step):
    """checkpoint time in units of t_unit."""
    q = cfl / CFL_UNIT
    assert abs(q - round(q)) < 1e-12
    return int(round(q)) * (1 + step)


def all_mults():
    return sorted({mult_of(c, s) for c in LADDER for s in CHECK_STEPS})


def t_unit(st):
    return CFL_UNIT * st["dx"] / st["smax"]


# Arms: name -> (form, opts).  Parent = H; F1/F2/F3 each one change from H (F3 one change from its base); controls one
# change from F1 (ad: w = 0; iso: w = 1; rev: mu^-1 first) and, on moving states, from F2 (dop_ad / dop_iso).
ARMS = {
    "H": ("H", {}),
    "F1": ("F1", {"ac": "hc"}),
    "F2": ("F2", {"ac": "dop"}),
    "F3k2F1": ("F3", {"k": 2, "base": "F1", "ac": "hc"}),
    "F3k2F2": ("F3", {"k": 2, "base": "F2", "ac": "dop"}),
    "F1ad": ("F1", {"ac": "ad"}),
    "F1iso": ("F1", {"ac": "iso"}),
    "F1rev": ("F1", {"ac": "hc", "order": "rev"}),
    "F3k1F1": ("F3", {"k": 1, "base": "F1", "ac": "hc"}),
    "F3k3F1": ("F3", {"k": 3, "base": "F1", "ac": "hc"}),
    "F3k1F2": ("F3", {"k": 1, "base": "F2", "ac": "dop"}),
    "F3k3F2": ("F3", {"k": 3, "base": "F2", "ac": "dop"}),
    "F2ad": ("F2", {"ac": "dop_ad"}),
    "F3adk2F1": ("F3", {"k": 2, "base": "F1", "ac": "hc", "alin_ac": "ad"}),
    "Hcg10": ("H", {"tau_cg": 1e-10}),
    "F1S6": ("F1", {"ac": "hc", "tau_S": 1e-6}),
    "F2S6": ("F2", {"ac": "dop", "tau_S": 1e-6}),
    "F3adk2F1S6": ("F3", {"k": 2, "base": "F1", "ac": "hc", "alin_ac": "ad", "tau_S": 1e-6}),
    "F3adk2F2S6": ("F3", {"k": 2, "base": "F2", "ac": "dop", "alin_ac": "dop_ad", "tau_S": 1e-6}),
    "F3adk2F1cg10": ("F3", {"k": 2, "base": "F1", "ac": "hc", "alin_ac": "ad", "tau_cg": 1e-10, "tau_S": 1e-6}),
    "F3adk2F2": ("F3", {"k": 2, "base": "F2", "ac": "dop", "alin_ac": "dop_ad"}),
    "F3adk1F1": ("F3", {"k": 1, "base": "F1", "ac": "hc", "alin_ac": "ad"}),
    "F3adk3F1": ("F3", {"k": 3, "base": "F1", "ac": "hc", "alin_ac": "ad"}),
    "F2iso": ("F2", {"ac": "dop_iso"}),
}
ARM_PARENT = {"H": None, "F1": "H", "F2": "H", "F3k2F1": "F1", "F3k2F2": "F2", "F1ad": "F1", "F1iso": "F1",
              "F1rev": "F1", "F3k1F1": "F1", "F3k3F1": "F1", "F3k1F2": "F2", "F3k3F2": "F2", "F2ad": "F2", "F2iso": "F2",
              "F3adk2F1": "F1", "F3adk2F2": "F2", "Hcg10": "H", "F3adk2F1cg10": "F3adk2F1S6", "F1S6": "F1", "F2S6": "F2",
              "F3adk2F1S6": "F3adk2F1", "F3adk2F2S6": "F3adk2F2", "F3adk1F1": "F1", "F3adk3F1": "F1"}
ARM_CHANGE = {"H": "parent: heat-only kappa' 6c preconditioner", "F1": "+ mu(B)^-1 after H, L_ac heat-consistent at rest",
              "F2": "+ mu(B)^-1 after H, L_ac Doppler-aware", "F3k2F1": "k = 2 inner GMRES on A_lin, preconditioned by F1",
              "F3k2F2": "k = 2 inner GMRES on A_lin, preconditioned by F2", "F1ad": "F1 with pure adiabatic L_ac (w = 0)",
              "F1iso": "F1 with pure isothermal L_ac (w = 1)", "F1rev": "F1 with the reversed order (mu^-1 first)",
              "F3k1F1": "F3 with k = 1 (F1 base)", "F3k3F1": "F3 with k = 3 (F1 base)", "F3k1F2": "F3 with k = 1 (F2 base)",
              "F3k3F2": "F3 with k = 3 (F2 base)", "F2ad": "F2 with pure adiabatic closure (w = 0)",
              "F2iso": "F2 with pure isothermal closure (w = 1)",
              "F3adk2F1": "SPEC F3 (amendment 2026-10-09): k = 2 inner GMRES on A_lin with the ADIABATIC B, F1 inner precond",
              "F3adk2F2": "SPEC F3: k = 2 inner GMRES on A_lin with the adiabatic Doppler B, F2 inner precond",
              "F1S6": "one change: shifted-solve scalar tolerance tau_S 1e-6 (library default 1e-3)",
              "F2S6": "one change: tau_S 1e-6", "F3adk2F1S6": "one change: tau_S 1e-6", "F3adk2F2S6": "one change: tau_S 1e-6",
              "Hcg10": "T3 one change: H with the heat-factor CG tolerance 1e-10 (production 1e-3)",
              "F3adk2F1cg10": "T3 one change from F3adk2F1S6: heat-factor CG tolerance 1e-10",
              "F3adk1F1": "SPEC F3 with k = 1 (F1)", "F3adk3F1": "SPEC F3 with k = 3 (F1)"}
MAIN_ARMS = ("H", "F1", "F2", "F3adk2F1", "F3adk2F2", "F3k2F1", "F3k2F2", "F1ad", "F1iso", "F1rev")
EXTRA_ARMS = ("F1S6", "F2S6", "F3adk2F1S6", "F3adk2F2S6", "Hcg10", "F3adk2F1cg10", "F3adk1F1", "F3adk3F1", "F3k1F1", "F3k3F1", "F3k1F2", "F3k3F2", "F2ad", "F2iso")


def ws_dir(ws_name):
    d = os.path.join(RES, "march_%s" % ws_name)
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------- Sod (T3 no-harm check)
SOD_DOC = ("periodic double Sod shock tube on the E13 1D mirror (gamma = 5/3, R = 0.6, N = 128, dx = 1/128): "
           "rho = 1, p = 1 for 0.25 <= x < 0.75, rho = 0.125, p = 0.1 elsewhere, u = 0 (two Riemann problems; "
           "periodic BCs as the rest of the mirror); linear-weight f, no limiter, no positivity clipping; tau_in 3e-3 "
           "(production flow-case value: a shock problem is a flow case); heat ratio %g")


def build_state(name, N=128):
    """T1 states via e28_precond.build_state; 'sod_h0' / 'sod_h30' built here with the same keys."""
    import numpy as np
    import e28_precond as P
    if not name.startswith("sod"):
        return P.build_state(name, N)
    ratio = float(name.split("_h")[1])
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    ins = (x >= 0.25) & (x < 0.75)
    U = P.EH.cons(np.where(ins, 1.0, 0.125), 0.0 * x, np.where(ins, 1.0, 0.1))
    kap0 = P._kap0_for_ratio(U, dx, ratio)
    h_ac, h_heat, h_rk3, lm = P.PB.steps(U, dx, kap0)
    return {"name": name, "desc": SOD_DOC % ratio, "N": N, "dx": dx, "U0": U, "kap0": kap0, "heat_ratio": ratio,
            "mach": 0.0, "moving": False, "smax": P.PB.smax(U), "h_ac": h_ac, "h_heat": h_heat, "h_rk3": h_rk3,
            "lambda_heat_max": lm, "tau_in": 3e-3}
