"""E31 cloud spatial-resolution check (CDX, Sanaa 2026-10-14 "go"): the 128^3 cloud state at the 64^3 cloud's time.

ONE change against BLOBcm_64 = the grid.  BLOBcm_64 is the E4 L4 state 'BLOBcm' at 64^3 (e4_select_outputs.py, rule
'mmax' = the P3 output with the largest max_mach, chosen PER GRID): the P3 run N64_t1.0 output
data_0.1500371586.h5, t0 = 0.15003715857914204 (the save_dt = 0.025 output 'nominal 0.150'; JAX-Fluids writes at the
first step past the output time).  The E4 state 'BLOBcm' at 128^3 is NOT the same time: the per-grid rule picked
t = 0.275011468034616 there.  So the 128^3 state here is a NEW state id, 'BLOBcm64t' ('BLOBcm at the 64^3 selection
time'): the P3 run N128_t1.0 output nearest t = 0.15003715857914204 = data_0.1500170203.h5 (the same nominal output,
t = 0.1500170202785043; steps.csv row 4621, dt_next = h_RK3 = 3.3456310450888039e-05, heat_cp binding).
Built by E4's own builder (e4_states.build: JAX-Fluids restart path + E2's verification checks), see cdx_prep_state.py.

This module is pure python (no jax): constants + the in-memory registry patch of the E8 e6_state module (the State
class the runner's / lane DS's contexts load) so that ('BLOBcm64t', 128) resolves to the E31 pool folder below.
"""
import os

STATE = "BLOBcm64t"
GRID = 128
PREP_ROOT = "/orcd/pool/005/sanaamz/E31/states/prep"
STATE_DIR = os.path.join(PREP_ROOT, "%s_%d" % (STATE, GRID))
T_TARGET = 0.15003715857914204           # BLOBcm_64's t0 (E4 BLOBcm_64 state.json t; P3 64^3 output 0.150)
T0_128 = 0.1500170202785043              # P3 N128_t1.0 output data_0.1500170203.h5 (steps.csv row 4621, t)
H_128 = 3.3456310450888039e-05           # same row, dt_next (heat_cp) = the builder's h_RK3
T0_64, H_64 = 0.15003715857914204, 0.0001473334741341253
K64 = 400
# same window in physical time: the 64^3 window ends at T0_64 + 400 H_64 = 0.2089705..; K128 = round((that - T0_128)
# / H_128) = 1762 units (end 0.2089670.., 3.5e-6 = 0.10 units before the 64^3 end; start 2.0e-5 = 0.60 units earlier,
# the two P3 runs' own output times)
K128 = int(round((T0_64 + K64 * H_64 - T0_128) / H_128))
assert K128 == 1762, K128


def register_e6(ST):
    """Registry entry + state_dir redirect for ('BLOBcm64t', 128) in the E8 e6_state module (idempotent).  Every other
    state resolves exactly as before (the original function is called)."""
    ST.STATES.setdefault(STATE, {"source": "e4", "limiters": "on", "heater": False})
    if not getattr(ST.state_dir, "_cdx", False):
        orig = ST.state_dir

        def state_dir(state, grid):
            if state == STATE:
                return os.path.join(PREP_ROOT, "%s_%d" % (state, int(grid)))
            return orig(state, grid)
        state_dir._cdx = True
        state_dir._orig = orig
        ST.state_dir = state_dir
    assert ST.state_files(STATE, GRID)["u"] == os.path.join(STATE_DIR, "output", "state.npy"), ST.state_files(STATE, GRID)
    return ST.state_files(STATE, GRID)


def restrict2(u):
    """Conservative 2x2x2 average of a (5, 2n, 2n, 2n) array of conserved variables -> (5, n, n, n) (cell volumes
    equal, so the average of the 8 children is the conservative restriction)."""
    import numpy as np
    v, a, b, c = u.shape
    assert a % 2 == 0 and b % 2 == 0 and c % 2 == 0, u.shape
    return u.reshape(v, a // 2, 2, b // 2, 2, c // 2, 2).mean(axis=(2, 4, 6), dtype=np.float64)


def totals(u, dx):
    """P3 diagnostics.py conventions: mass = sum(rho) dx^3, E_total = sum(E) dx^3 (also the momenta)."""
    import numpy as np
    vol = float(dx) ** 3
    return {"mass": float(np.sum(u[0]) * vol), "momx": float(np.sum(u[1]) * vol), "momy": float(np.sum(u[2]) * vol),
            "momz": float(np.sum(u[3]) * vol), "E_total": float(np.sum(u[4]) * vol)}


VARS = ("rho", "rho_u", "rho_v", "rho_w", "E")


def rel_l2_per_var(a, b):
    """|a_i - b_i|_2 / |b_i|_2 per conserved variable (b = the 64^3 field); momenta whose |b_i| is 0 get None."""
    import numpy as np
    out = {}
    for i, n in enumerate(VARS):
        nb = float(np.linalg.norm(b[i]))
        out[n] = float(np.linalg.norm(a[i] - b[i]) / nb) if nb > 0 else None
    return out
