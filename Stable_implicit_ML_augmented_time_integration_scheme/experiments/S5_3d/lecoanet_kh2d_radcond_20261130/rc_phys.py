"""rc_phys.py -- the Lecoanet 2016 KH slab with RADIATIVE CONDUCTION, CONSTANT OPACITY (Sanaa, change order 30 Nov 2026):
    K(T, rho) = lambda T^3 / rho        (K = 16 sigma T^3 / (3 kappa_op rho), Gastine & Dintrans 2008, A&A 484, eq. 23)
    lambda in LAMS = (0.01, 0.02, 0.03, 0.04, 0.05)
Everything else is lk_phys's case UNCHANGED: Eq. 8 initial state with drho = 0 (uniform density, the ruling of 23 Nov),
mu = nu rho with nu = 2e-5, P = rho T (R = 1), gamma 5/3, E = P / (gamma - 1) + rho |u|^2 / 2, the slab N x 2N x 5 with
dz = 4 dx, periodic, t0 = 2, T_window = 1.  The passive dye is carried by the validation runs only (lk_dye, ruling 3); the
sweep's runs never carried it (unchanged).  Pure python at import (no jax / numpy).

Where K enters (read from the code, 30 Nov):
  RHS (every method)  JAX-Fluids SourceTermSolver.compute_heat_flux_xi: q_xi = -K dT/dxi at each cell face, T_f = the
                      CENTRAL4 face temperature (clamped to eps where <= 0), dT/dxi the 4th-order face derivative; the
                      material's conductivity function is swapped for the call by K = lambda T_f^3 / rho_f with rho_f the
                      CENTRAL4 face density of the SAME call (rc_patch; lk_patch's K = chi rho_f pattern).  The energy
                      equation: d_t E + div[(E + P) u] = div(K grad T) - div(u . Pi) (Lecoanet Eq. 1).
  HERM's implicit L   rhs/jaxfluids_heat.L3D(prob, uP): apply = ops._jG(uP, .) = jax.jvp of the JAX-Fluids heat-only
                      residual (term set G) at uP -- with K(T, rho) it carries the dK/dT and dK/drho terms itself.  rhem3
                      builds a new L3D at every formula-step iterate (L_refresh 'iterate', locked) and at a piece's pass 0 /
                      slow passes: K is evaluated at the iterate with the locked rules unchanged.  The MG preconditioner
                      uses the frozen-coefficient Picard row Lk(lambda T_f^3 / rho_f at uP, .) (rc_patch.RScalar)."""
import copy
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import lk_phys as PH  # noqa: E402

STOCK_CASE_JSON = getattr(PH, "_stock_case_json", PH.case_json)   # lk_phys.case_json as on disk (rc_chain re-points PH.case_json)
PH._stock_case_json = STOCK_CASE_JSON

LAMS = (0.01, 0.02, 0.03, 0.04, 0.05)
GRIDS = (64, 128, 256, 512)
GAMMA, R = PH.PAPER["gamma"], PH.PAPER["R"]
CV = R / (GAMMA - 1.0)
CP = GAMMA * CV
T0 = PH.PAPER["P0"] / (1.0 * R)                  # 10: the paper's start, rho0 = 1, P0 = 10, uniform (drho = 0)
RHO0 = 1.0
LAW = "K = lambda T^3 / rho (radiative conduction, constant opacity)"
PLACEHOLDER = "lambda T: %r * T ** 3 + 0.0 * T"  # the case JSON's CUSTOM entry (rho_f supplied by rc_patch, like lk_patch)

# HERM rungs from the acoustic CFL: the rate fit of 30 Nov (lecoanet_2d_herm_diagnostics_20261130/rate_vs_cfl_fit.csv,
# herm_lock6, full steps, deciding pass, vs acoustic CFL): log10 q = 0.12816 + 1.3724 log10 CFL, scatter 0.113 dex,
# chi 4e-2 offset +0.040 dex; q = 1 at CFL 0.776 (256^2) / 0.757 (512^2)
RATE_FIT = dict(a=0.12816, b=1.3724, scatter_dex=0.11292, stiff_offset_dex=0.040297,
                source="rate_vs_cfl_fit.csv row 1 (herm_lock6, full steps, deciding pass, acoustic CFL)")
CFL_TARGETS = (0.65, 0.5, 0.35, 0.25)
CFL_CAP = 0.70
CFL_RULE = ("HERM full-step dt from the acoustic CFL at the case's own start state (t0; ljc._numbers acfl_per_dt = "
            "max(c + |u|) / min dx by ctx16.smax_fn): N = ceil(T_window acfl_per_dt / CFL_k), CFL_k in %s; predicted "
            "rate at the largest rung 10^0.128 x 0.65^1.372 = 0.74 (0.82 with the stiff offset); 0.70 would give 0.82 / "
            "0.90 (crossing q = 1 at 0.76-0.79)" % (CFL_TARGETS,))


def lam_tag(lam):
    return ("%.0e" % float(lam)).replace("-0", "m").replace("+0", "p").replace("-", "m")


def label(N, lam):
    """LKHr<lambda>_<N> (trailing _<N>: cost3d.grid_of's parse = the x cells)"""
    return "LKHr%s_%d" % (lam_tag(lam), int(N))


def K_of(T, rho, lam):
    return float(lam) * float(T) ** 3 / float(rho)


def alpha_of(T, rho, lam):
    """thermal diffusivity K / (rho c_p)"""
    return K_of(T, rho, lam) / (float(rho) * CP)


def kappa_cv(T, rho, lam):
    """K / (rho c_v): the pipeline's heat-number diffusivity (ljc.heat_number r_cv)"""
    return K_of(T, rho, lam) / (float(rho) * CV)


def prandtl(T, rho, lam, nu=PH.NU):
    return CP * float(rho) * float(nu) / K_of(T, rho, lam)


def case_json(N, lam, end_time=8.0):
    """lk_phys.case_json(N, lam) with ONLY the conductivity entry changed (placeholder; rc_patch applies K(T, rho))"""
    c = copy.deepcopy(STOCK_CASE_JSON(N, lam, end_time))
    c["general"]["case_name"] = "LKR_%d_l%s" % (int(N), lam_tag(lam))
    c["material_properties"]["transport"]["thermal_conductivity"] = {"model": "CUSTOM",
                                                                     "value": PLACEHOLDER % float(lam)}
    c["lk"] = dict(c["lk"], chi=float(lam), lam=float(lam), law=LAW,
                   transport="mu = nu rho (as lk_patch), K = lambda T_f^3 / rho_f (rc_patch)")
    return c


def herm_rungs(T_window, acfl_per_dt, targets=CFL_TARGETS):
    """[(N, dt, acoustic CFL)] largest dt first: N = ceil(T acfl_per_dt / CFL_k)"""
    out = []
    for c in targets:
        n = int(math.ceil(float(T_window) * float(acfl_per_dt) / float(c)))
        dt = float(T_window) / n
        out.append((n, dt, float(acfl_per_dt) * dt))
    return out


RATE_GUARD_CFL = 0.18      # ruling 8: the rung the rate guard adds (rc_job.smoke) = rc_legs' leg A_guard (remark c, 005)


def guard_rung(T_window, acfl_per_dt):
    """(N, dt, acoustic CFL) of the CFL RATE_GUARD_CFL rung.  ONE formula for both users: rc_job's rate guard adds this
    rung to HERM's ladder; rc_legs builds the reference leg A_guard at this N.  So after a guard rewrite HERM's finest N
    is a leg of the reference by construction (TO_LANE_2D_005 remark c: leg A = the ARK4 arm at HERM's finest N)."""
    return herm_rungs(T_window, acfl_per_dt, (RATE_GUARD_CFL,))[0]


def q_pred(cfl, offset_dex=0.0):
    return 10.0 ** (RATE_FIT["a"] + offset_dex) * float(cfl) ** RATE_FIT["b"]


def sigma_inv_dx2(N):
    return sum(1.0 / d ** 2 for d in PH.dx_of(N))
