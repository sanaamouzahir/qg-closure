"""d1_case.py -- the Lecoanet et al. 2016 Kelvin-Helmholtz DENSITY-CONTRAST case (drho / rho0 = 1, the case of their
Fig. 8, Re 1e5) as a NEW case beside the uniform-density one (lecoanet_kh2d/lk_phys.py, unchanged).  ADDITIVE: lk_phys
is imported, never edited; the one difference (drho 0 -> 1) is applied IN MEMORY in the run's own process by install().
Pure python at import (no jax, no numpy): safe on the login node.

Paper (arXiv 1509.03630, kelvin.tex section 2.1, eq. ICs; sha256 of the e-print tarball cc0fbdb8...):
  rho = 1 + (drho/rho0) (1/2)[tanh((z - z1)/a) - tanh((z - z2)/a)],  drho/rho0 = 1 (section 3.2, Fig. 8)
  u_x, u_z, P = P0, c: exactly as the drho = 0 case (lk_phys.PAPER), a 0.05, sigma 0.2, A 0.01, u_flow 1, P0 10,
  z1 0.5, z2 1.5, x in [0, 1), z in [0, 2), periodic; nu = chi = nu_dye = 2 / Re = 2e-5 (Re 1e5); P = rho T, gamma 5/3;
  K = chi rho (chi constant).  The paper states NO time step: Athena CFL safety 0.8 (adaptive), Dedalus RK443 with a
  total CFL safety 0.6 on the flow velocity only (sound implicit).
Ours (declared): the slab N x 2N x 5 of lk_phys (third axis periodic, state uniform in it), N = 512; the sweep's f
(lk_ctx.make_ctx flux 'smooth': sfc smooth Rusanov, d = 0.1 x mean sound speed at u(0) -- with drho 1 the mean sound
speed is lower than at drho 0, so d differs from V_4's 0.408; the rule is the same); HERM locked (exit rule ON) at the
2-D lane's acoustic-CFL convention (CFL_LADDER below); the dye integrated beside HERM (d1_run.py header)."""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LK = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
if LK not in sys.path:
    sys.path.insert(0, LK)
import lk_phys as PH  # noqa: E402



def _test(name, cast, default):
    """laptop-test switches (D1_TEST_N, D1_TEST_TEND, D1_TEST_DTOUT): refused inside a Slurm job"""
    v = os.environ.get(name)
    if v and os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("d1_case: %s is a laptop-test switch; refused inside Slurm" % name)
    return cast(v) if v else default


DRHO = 1.0
N_RUN = 512
N = _test("D1_TEST_N", int, N_RUN)
CHI = PH.CHI_PAPER                       # 2e-5 = nu = nu_dye (Eq. 9)
T_END = _test("D1_TEST_TEND", float, 8.0)
_tt = lambda v: tuple(float(x) for x in v.split(","))                 # noqa: E731
T_SNAP = _test("D1_TEST_TSNAP", _tt, (0.0, 2.0, 4.0, 6.0, 8.0))       # the paper's Fig. 8 rows + the initial state
T_STATE = _test("D1_TEST_TSTATE", _tt, (2.0, 4.0, 6.0, 8.0))          # full augmented states kept
DT_OUT = _test("D1_TEST_DTOUT", float, 0.1)   # diagnostics + checkpoint grid (the snapshot times lie on it)
# HERM's dt: the 2-D lane's convention -- acoustic CFL rungs max(c + |u|)(u0) dt / dx, the coarsest rung that passes
# the smoke rate guard (TO_LANE_2D_001 ruling 8 + the radcond fix: the guard fires when the median full-step rate at the
# deciding pass is > 0.9 OR full steps accepted / attempted < 0.5).  0.5 = the 64^2 sweep's top working rung (0.65 was
# guard-dropped there); 0.35 = its cheapest rung; 0.18 = the guard's replacement rung.
CFL_LADDER = (0.5, 0.35, 0.25, 0.18)
GUARD_RATE, GUARD_ACC = 0.9, 0.5
LABEL = "LKH_%d_c2em5_drho1" % N_RUN
CASE_FILE = os.path.join(HERE, "case_%s.json" % LABEL)


def paper_d1():
    return dict(PH.PAPER, drho=DRHO)


def install():
    """drho 0 -> 1 in lk_phys.PAPER, in THIS process only (lk_phys.case_json / ic_strings' default argument /
    lk_ctx.ic_check all read that dict object).  Refuses any other starting value."""
    if PH.PAPER["drho"] not in (0.0, DRHO):
        raise RuntimeError("d1_case: lk_phys.PAPER['drho'] = %r (expected 0 or 1)" % PH.PAPER["drho"])
    PH.PAPER["drho"] = DRHO
    return dict(PH.PAPER)


def case_json(n=N_RUN, end_time=8.0):
    """the JAX-Fluids case of the density-contrast run (the dict lk_ctx.make_ctx builds after install(), plus the
    'lk' block that records drho 1); does NOT touch lk_phys.PAPER"""
    c = PH.case_json(n, CHI, end_time)
    c["initial_condition"] = PH.ic_strings(paper_d1())
    c["general"]["case_name"] = LABEL if n == N_RUN else "LKH_%d_c2em5_drho1" % int(n)
    c["lk"]["paper"] = paper_d1()
    c["lk"]["drho"] = DRHO
    c["lk"]["case"] = "Lecoanet et al. 2016 Fig. 8: drho/rho0 = 1, Re 1e5"
    return c


def strip(c):
    return PH.strip_lk(c)


def ic_independent(np, x, y):
    """the paper's ICs typed here independently of lk_phys (a check of the built state): rho, u_x, u_z, P, c at the
    cell centres (x, y) = (paper x, paper z)"""
    a, s, z1, z2, A, P0 = 0.05, 0.2, 0.5, 1.5, 0.01, 10.0
    th = np.tanh((y - z1) / a) - np.tanh((y - z2) / a)
    return dict(rho=1.0 + 1.0 * 0.5 * th, vx=1.0 * (th - 1.0),
                vy=A * np.sin(2.0 * np.pi * x) * (np.exp(-(y - z1) ** 2 / s ** 2) + np.exp(-(y - z2) ** 2 / s ** 2)),
                p=P0 + 0.0 * x, c=0.5 * (np.tanh((y - z2) / a) - np.tanh((y - z1) / a) + 2.0))


def table():
    """paper vs ours, every item (written into the run's setup record and the lane report)"""
    P = paper_d1()
    return [
        ("equations", "compressible Navier-Stokes, P = rho T, gamma 5/3, Pi = -nu rho(grad u + grad u^T - 2/3 I div u), "
                      "heat flux div(chi rho grad T); dye d_t(rho c) + div(rho c u) = div(rho nu_dye grad c)",
         "the same (JAX-Fluids; mu = nu rho, K = chi rho exactly by lk_patch; bulk viscosity 0); dye: lk_dye (upwind-5 "
         "+ central-4 diffusion, conservative)", "yes"),
        ("domain", "x in [0, 1), z in [0, 2)", "x in [0, 1), y in [0, 2) + a periodic third axis of 5 cells (dz = 4 dx), "
                                               "state uniform in it", "differs (declared; physics identical)"),
        ("boundaries", "periodic", "periodic on all faces", "yes"),
        ("drho/rho0", "1", repr(P["drho"]), "yes"),
        ("rho", "1 + (1/2)[tanh((z-z1)/a) - tanh((z-z2)/a)]", "same", "yes"),
        ("u_x", "u_flow[tanh((z-z1)/a) - tanh((z-z2)/a) - 1]", "same", "yes"),
        ("u_z", "A sin(2 pi x)[exp(-(z-z1)^2/sigma^2) + exp(-(z-z2)^2/sigma^2)]", "same", "yes"),
        ("P", "P0", "same", "yes"),
        ("c", "(1/2)[tanh((z-z2)/a) - tanh((z-z1)/a) + 2]", "same", "yes"),
        ("a, sigma, A", "0.05, 0.2, 0.01", "%r, %r, %r" % (P["a"], P["sigma"], P["A"]), "yes"),
        ("z1, z2, u_flow, P0", "0.5, 1.5, 1, 10", "%r, %r, %r, %r" % (P["z1"], P["z2"], P["u_flow"], P["P0"]), "yes"),
        ("Re; nu = chi = nu_dye", "1e5; 2 / Re = 2e-5", "%r; %r = %r = %r" % (P["Re"], PH.NU, CHI, PH.NU_DYE), "yes"),
        ("Pr", "1 (nu = chi)", "1", "yes"),
        ("Mach", "~0.25 (u_flow 1, c0 = sqrt(gamma P0 / rho) = 4.08 at rho 1; 2.89 at rho 2)", "the same state", "yes"),
        ("grid", "Athena 1024..16384, Dedalus 2048..4096 (N x 2N)", "512 x 1024 (x 5)", "differs (coarser than every "
                                                                                       "paper run)"),
        ("end time; snapshots", "t = 8; Fig. 8 rows t = 2, 4, 6, 8", "t = 8; t = 0, 2, 4, 6, 8 + end state", "yes"),
        ("time step", "none stated: Athena CFL 0.8 adaptive; Dedalus RK443 CFL 0.6 (flow velocity only)",
         "HERM locked, exit rule ON, constant dt = 0.1 / ceil(0.1 max(c+|u|)(u0) / (dx CFL)), CFL = the coarsest of "
         "0.5 / 0.35 / 0.25 / 0.18 passing the smoke rate guard",
         "differs (no paper dt to copy; our convention)"),
        ("spatial scheme", "Athena: 3rd-order recon, HLLC, CTU; Dedalus: spectral 3/2", "finite volume upwind-5, smooth "
                                                                                       "Rusanov flux, central-4 viscous",
         "different code (expected)"),
    ]
