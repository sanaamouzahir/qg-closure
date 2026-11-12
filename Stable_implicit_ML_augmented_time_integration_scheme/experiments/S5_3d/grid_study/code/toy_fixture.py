"""toy_fixture.py -- the ONE toy fixture of the grid-study tests (laptop, CPU jax, no JAX-Fluids, no GPU).

It drives the REAL grid_study.run() (schedule, diagnostics, spectra, checkpoint / resume, guard, every file written) with
a fake operator in place of build(): f(u) = NU * (2nd-order periodic Laplacian of every conserved variable) (conservative:
mean f = 0 for every variable), L = 0 (ARK3 then reduces to its explicit tableau; every shifted solve returns its
right-hand side and records one labelled solve: vcycles 1, rel_true 0.0, nB 1).  The state is a smooth compressible
Taylor-Green-like field with positive density and pressure (toy_state).

Interfaces for the tests (test_run_toy.py, test_post_toy.py):
  toy_state(N, seed=0)               -> np (5, N, N, N) conserved state, GAS = (gamma, R)
  install(gs, short=True)            -> patches gs.build with the fake operator; short=True also shortens the case
                                        windows (t0, T) so a full run is a few steps per grid (nested schedule kept)
  run_one(gs, out, case, N, dtx=1.0, max_steps=None, nan_at=None, retry_guard=False) -> exit code of gs.run
  make_tree(root, case="TGV", grids=(32, 64, 128), half=(32, 64), gs=None) -> complete run tree root/<case>_N<N>_dtx<f>/
                                        with every file a production run writes (dt runs for every grid, dt/2 for half)
  make_stored_start(path, N=64, seed=1) -> writes a (5, N, N, N) float64 .npy like the stored 64^3 study starts

Names the run now writes (11 Nov late fixes), for postprocess:
  scalars.json rows: + mom_mean_x, mom_mean_y, mom_mean_z, dmass_dt (A1), enstrophy_spectral (B8/B7)
  spectra.npz: + E_p, E_entropy, E_Etot, E_mom, E_u_sol, E_u_dil (shell), meta_mode_count (per shell, sums to N^3),
               KH: E1x_slab_{u,v,w,T}_{y025,y075}, meta_kh_slab_rows (2, 2) [j0, j1), meta_kh_slab_bounds_target (2, 2)
               [y_lo, y_hi], meta_kh_slab_bounds_covered (2, 2)
  run_info.json: + gas [gamma, R], provenance {...}
  result.json: + ledger {counts {'comp|key': n}, totals_by_key, form, not_applicable}, n_segments, segments [...],
               wall_s_this_segment (wall_s is now cumulative)
  solves.json: {columns, note, rows: [{step, stage, kind, iterations, rel_true, nB}]}
  guard_stopped.json (only after a guard stop)
Shared routines (import from grid_study, never copy): shell_grid(xp, N), shell_spectra(xp, u, g, R, grid) (dict of the
SHELL_KEYS arrays + 0-d enstrophy_spectral), mode_count(xp, grid), restrict(u, m), kh_slab_rows(N), SHELL_KEYS.
"""
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

GAS = (5.0 / 3.0, 1.0)
NU = 0.01
SHORT = {"TGV": (0.05, 0.1), "TGC": (0.05, 0.1), "KH": (0.05, 0.1)}     # (t0, T) of the shortened toy windows


def toy_state(N, seed=0):
    """smooth compressible field on the N^3 cell centres: TG velocity + low-mode perturbations, WITH a dilatational part"""
    g, R = GAS
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    tp = 2.0 * np.pi
    rs = np.random.RandomState(seed)
    ph = rs.uniform(0, tp, 6)
    rho = 1.0 + 0.1 * np.sin(tp * X + ph[0]) * np.cos(tp * Y + ph[1]) + 0.05 * np.cos(2 * tp * Z + ph[2])
    vx = np.sin(tp * X) * np.cos(tp * Y) * np.cos(tp * Z) + 0.1 * np.sin(2 * tp * Y + ph[3]) + 0.02 + 0.05 * np.sin(tp * X + ph[0])
    vy = -np.cos(tp * X) * np.sin(tp * Y) * np.cos(tp * Z) + 0.1 * np.sin(tp * X + 2 * tp * Z + ph[4]) + 0.03 * np.cos(3 * tp * Y)
    vz = 0.05 * np.sin(tp * X + ph[5]) * np.sin(tp * Y) - 0.01
    p = 1.0 + 0.1 * np.cos(tp * (X + Y + Z))
    E = p / (g - 1.0) + 0.5 * rho * (vx * vx + vy * vy + vz * vz)
    return np.stack([rho, rho * vx, rho * vy, rho * vz, E]).astype(np.float64)


class _L:
    def __init__(self, prob):
        self.p = prob

    def apply(self, v):
        return 0.0 * v

    def solve(self, g, v, h):
        self.p.solves.append({"g": "r", "vcycles": 1, "rel_true": 0.0, "nB": 1, "fixed": False, "wall_s": 0.0})
        return v, 1


class FakeProb:
    def __init__(self, N):
        import jax
        import jax.numpy as jnp
        dx = 1.0 / N
        g = GAS[0]

        def f(u):
            lap = sum(jnp.roll(u, -1, axis=a) - 2.0 * u + jnp.roll(u, 1, axis=a) for a in (1, 2, 3)) / dx ** 2
            return NU * lap

        def adm(u):
            rho = u[0]
            p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
            return jnp.all(jnp.isfinite(u)) & jnp.all(rho > 0.0) & jnp.all(p > 0.0)
        self._f, self._adm = jax.jit(f), jax.jit(adm)
        self.solves = []

    def f(self, u, t):
        return self._f(u)

    def Lmake(self, u):
        return _L(self)

    def take(self):
        s, self.solves = self.solves, []
        return s


def _case_json(case):
    k0 = {"TGV": 0.05, "TGC": 1.242, "KH": 3e-3}[case]
    return {"material_properties": {"transport": {"dynamic_viscosity": {"value": 1e-6},
                                                  "thermal_conductivity": {"value": "lambda T: %r * T**3" % k0}}}}


def install(gs, short=True):
    """patch gs.build with the fake operator (and shorten the case windows)"""
    import jax.numpy as jnp

    def fake_build(case, N, work):
        S = types.SimpleNamespace(u=jnp.asarray(toy_state(N)), case=_case_json(case), h_rk3=1e-3)
        cx = types.SimpleNamespace(gas=GAS, S=S, norm_weights=None)
        info = dict(case=case, words="TOY " + case, N=N, mu=_case_json(case)["material_properties"]["transport"][
            "dynamic_viscosity"], d=gs.D_RECORD[case], flux="toy (fake operator)", source_case="toy")
        return cx, FakeProb(N), info
    gs.build = fake_build
    if short:
        for c, (t0, T) in SHORT.items():
            gs.CASES[c] = dict(gs.CASES[c], t0=t0, T=T)
    return gs


def load_gs():
    import jax
    jax.config.update("jax_enable_x64", True)
    import grid_study as gs
    return gs


def run_one(gs, out, case, N, dtx=1.0, max_steps=None, nan_at=None, retry_guard=False):
    a = types.SimpleNamespace(out=out, case=case, N=N, dt_factor=dtx, max_steps=max_steps, nan_at=nan_at,
                              retry_guard=retry_guard)
    return gs.run(a)


def make_tree(root, case="TGV", grids=(32, 64, 128), half=(32, 64), gs=None):
    """a complete run tree (every file a production run writes) on the shortened toy windows"""
    gs = gs or install(load_gs())
    for N in grids:
        assert run_one(gs, root, case, N) == 0
    for N in half:
        assert run_one(gs, root, case, N, dtx=0.5) == 0
    return root


def make_stored_start(path, N=64, seed=1):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(path, toy_state(N, seed))
    return path
