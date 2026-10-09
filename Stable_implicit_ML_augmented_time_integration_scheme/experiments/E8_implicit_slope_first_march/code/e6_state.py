"""E8 copy (sha in PROVENANCE): + WAVE/COND synthetic states (source e8). E5 state registry and State class (D11).  Copy of KB kb_common.State (sha in PROVENANCE) with E5's own registry, so
the E4 L4 states BLOBcr / TGVr and the E2 state B1 at both grids resolve without editing KB (read-only input, D8).
Imports jax via e5_core's import chain -> Slurm jobs only.

Registry: source e2 = E2 states folder, e4 = E4 states folder (POOL symlink there); both READ-ONLY.
  BLOBcr = E4 L4 'r' output of BLOBc_k1 (rmin: lowest stiffness ratio for t > 0, E4 COORDINATOR_DECISIONS 6 and
           e4_select_outputs.py) -- the same selection rule as KHr / TGVr (D11 point 2).
"""
import json
import os

import e8_paths as P
import kb_common as E                  # read-only import (x64 first); helpers only
import jax.numpy as jnp
import numpy as np

STATES = {
    "H1": {"source": "e2", "limiters": "on", "heater": True},
    "Q1a": {"source": "e4", "limiters": "on", "heater": True},
    "B2": {"source": "e2", "limiters": "on", "heater": False},
    "B1": {"source": "e2", "limiters": "on", "heater": False},
    "KHr": {"source": "e4", "limiters": "on", "heater": False},
    "BLOBcr": {"source": "e4", "limiters": "on", "heater": False},
    "TGVr": {"source": "e4", "limiters": "on", "heater": False},
    "KHm": {"source": "e4", "limiters": "on", "heater": False},
    "BLOBcm": {"source": "e4", "limiters": "on", "heater": False},
    "TGVm": {"source": "e4", "limiters": "on", "heater": False},
    "T1": {"source": "e2", "limiters": "none", "heater": False},
    # E8 synthetic states (built by e8_worker.run_SYNTH into results/states; limiters from the base state's lane)
    "WAVE": {"source": "e8", "limiters": "on", "heater": False},
    "COND": {"source": "e8", "limiters": "on", "heater": False},
}


def state_dir(state, grid):
    src = STATES[state]["source"]
    base = {"e2": os.path.join(P.E2_ROOT, "states"), "e4": os.path.join(P.E4_ROOT, "states"),
            "e8": getattr(P, "E8_STATES", None)}[src]                       # E8: synthetic states
    return os.path.join(base, "%s_%d" % (state, grid))


def state_files(state, grid):
    d = state_dir(state, grid)
    return {"dir": d, "u": os.path.join(d, "output", "state.npy"), "f_ref": os.path.join(d, "output", "f_C_lane.npy"),
            "meta": os.path.join(d, "output", "state.json"), "case": os.path.join(d, "setup", "case.json"),
            "case_restart": os.path.join(d, "setup", "case_restart.json"),
            "num": os.path.join(d, "setup", "numerical_setup.json")}


class State:
    """A saved state: u, meta, case, lane numerics.  verified=True required unless allow_unverified (TGVr_128, which
    E5's own VSTEP verification gates, D10/D11)."""

    def __init__(self, state, grid, verify_sha=True, allow_unverified=False):
        self.state, self.grid = state, int(grid)
        self.info = STATES[state]
        self.files = state_files(state, grid)
        self.meta = json.load(open(self.files["meta"]))
        self.builder_verified = self.meta.get("verified") is True
        if not self.builder_verified:
            assert allow_unverified, "state %s_%d not verified by its builder" % (state, grid)
        if verify_sha:
            s = E.sha256_file(self.files["u"])
            assert s == self.meta["u_sha256"], ("state.npy sha mismatch", s, self.meta["u_sha256"])
        u = np.load(self.files["u"])
        assert u.dtype == np.float64 and u.shape == (5, grid, grid, grid), (u.dtype, u.shape)
        self.u = jnp.asarray(u)
        self.case = json.load(open(self.files["case"]))
        self.num = json.load(open(self.files["num"]))
        self.t = float(self.meta["t"])
        self.h_rk3 = float(self.meta["h_RK3"])
        lim = self.meta.get("lane_limiters")
        self.lane_limiters = self.info["limiters"]
        if lim is not None:
            assert str(lim).startswith(self.lane_limiters), ("limiter registry vs state.json", lim, self.lane_limiters)
        self.has_heater = bool(self.info["heater"])

    def residual(self, term_set, stable_tangent):
        from e2_wrapper import build_residual, TERM_SETS
        heater = self.has_heater and term_set == "C"
        st = bool(stable_tangent and TERM_SETS[term_set][0])
        return build_residual(self.case, self.num, term_set, self.lane_limiters, heater, self.t, self.h_rk3,
                              stable_tangent=st)

    def check_f_ref(self, fu):
        ref = np.load(self.files["f_ref"])
        a = np.asarray(fu, dtype=np.float64)
        return float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-300))
