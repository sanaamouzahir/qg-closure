"""toy_fixture.py -- the ONE toy fixture of the grid-study tests (laptop, CPU jax, no JAX-Fluids, no GPU).

It drives the REAL grid_study.run() (schedule, diagnostics, spectra, checkpoint / resume, guard, every file written) with
a fake operator in place of build(): f(u) = nu(N) * (2nd-order periodic Laplacian of every conserved variable) (conservative:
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
  Truth runs (TRUTH_RUNS_SPEC.md): GAS_TRUTH = (5/3, 0.6) (spec section A);
  toy_tg_state(N, gas=GAS_TRUTH, broken=0.0) -> TG-like state, C5 mirror symmetries exact on the grid (cell i <-> N-1-i):
                                        u odd in x, v odd in y, w odd in z, rho/p/T even under each flip; broken > 0 breaks all
  toy_kh_state(N, gas=GAS_TRUTH, broken=0.0, dU=1, delta=0.03, Tc=1, Th=4) -> double shear layer (y = 0.25, 0.75), uniform p,
                                        C6 symmetries exact (N % 4 == 0): (a) x+1/2; (b) (x+1/4, 1-y) with v -> -v; (c) z -> 1-z
                                        with w -> -w; seeded v mode kx = 2; broken > 0 adds a kx = 1 subharmonic + asymmetry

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


def nu(N):
    """the fake diffusivity at N: NU x min(1, 32/N), so NU dt/dx^2 stays ~0.085 on every grid (dt ~ dx; NU fixed was
    unstable at 128^3: 0.35)"""
    return NU * min(1.0, 32.0 / N)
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


# ---- truth-runs toys (TRUTH_RUNS_SPEC.md): exact discrete symmetries on the N^3 cell centres; GAS_TRUTH = spec section A
GAS_TRUTH = (5.0 / 3.0, 0.6)


def _cons(rho, vx, vy, vz, p, g):
    E = p / (g - 1.0) + 0.5 * rho * (vx * vx + vy * vy + vz * vz)
    return np.stack([rho, rho * vx, rho * vy, rho * vz, E]).astype(np.float64)


def _grid(N):
    x = (np.arange(N) + 0.5) / N
    return np.meshgrid(x, x, x, indexing="ij")


def toy_tg_state(N, gas=GAS_TRUTH, broken=0.0):
    """Taylor-Green-like state with the C5 mirror symmetries EXACT on the grid (cell i <-> N-1-i): u odd under x -> 1-x,
    v odd under y -> 1-y, w odd under z -> 1-z; rho, p, T even under each flip.  It has a dilatational part, a (1,1,1)
    mode in T, rho and p, and a w component.  broken > 0 adds a term that breaks every mirror symmetry (amplitude broken)."""
    g, R = gas
    X, Y, Z = _grid(N)
    tp = 2.0 * np.pi
    c = lambda a: np.cos(tp * a)                                                  # noqa: E731
    s = lambda a: np.sin(tp * a)                                                  # noqa: E731
    vx = 0.35 * s(X) * c(Y) * c(Z) + 0.05 * s(2 * X) * c(Y)
    vy = -0.35 * c(X) * s(Y) * c(Z) + 0.03 * s(Y) * c(2 * Z)
    vz = 0.04 * s(Z) * c(X) * c(2 * Y)
    T = 1.0 + 0.3 * c(X) * c(Y) * c(Z) + 0.05 * c(2 * X)
    rho = 1.0 + 0.2 * c(X) * c(Y) * c(Z) + 0.05 * c(2 * Y) * c(Z)
    if broken:
        vx = vx + broken * c(X + 0.1) * s(Y + 0.2)
        vy = vy + broken * c(Y + 0.3)
        vz = vz + broken * c(Z + 0.15)
        rho = rho + broken * s(X + Y + Z)
        T = T + broken * s(X + 2 * Z)
    return _cons(rho, vx, vy, vz, rho * R * T, g)


def toy_kh_state(N, gas=GAS_TRUTH, broken=0.0, dU=1.0, delta=0.03, Tc=1.0, Th=4.0):
    """double shear layer at y = 0.25 and 0.75 (hot band in the middle, uniform p) with the C6 symmetries EXACT on the
    grid (N divisible by 4): (a) x -> x + 1/2 unchanged; (b) (x, y) -> (x + 1/4, 1 - y) with v -> -v; (c) z -> 1 - z with
    w -> -w.  Seeded v mode kx = 2, a 3-D w mode.  broken > 0 adds a kx = 1 subharmonic and asymmetric terms."""
    g, R = gas
    X, Y, Z = _grid(N)
    tp = 2.0 * np.pi
    band = 0.5 * (np.tanh((Y - 0.25) / delta) - np.tanh((Y - 0.75) / delta))   # 1 in the middle band, 0 outside
    vx = dU * (band - 0.5)
    ge = np.exp(-((Y - 0.25) / 0.05) ** 2) + np.exp(-((Y - 0.75) / 0.05) ** 2)   # even under y -> 1 - y
    go = np.exp(-((Y - 0.25) / 0.05) ** 2) - np.exp(-((Y - 0.75) / 0.05) ** 2)   # odd
    vy = 0.01 * np.sin(2 * tp * X) * ge
    vz = 0.005 * np.sin(tp * Z) * np.cos(2 * tp * X) * go
    T = Tc + (Th - Tc) * band
    p = np.ones_like(T)
    if broken:
        vy = vy + broken * np.sin(tp * X) * ge
        vz = vz + broken * np.cos(tp * Z) * ge
        T = T + broken * np.cos(tp * X) * go
    return _cons(p / (R * T), vx, vy, vz, p, g)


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
        nu_N = nu(N)

        def f(u):
            lap = sum(jnp.roll(u, -1, axis=a) - 2.0 * u + jnp.roll(u, 1, axis=a) for a in (1, 2, 3)) / dx ** 2
            return nu_N * lap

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
