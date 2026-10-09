"""KB shared helpers.  Imports jax (x64 first) -> Slurm jobs only, never the ORCD login node.

Reuse (read-only imports, sha256 recorded per worker in results/env_records/<gid>.json and in PROVENANCE.txt):
  E2 e2_common.py  -- timing helpers, status classification, memory, env info, random vectors, ONE linearization
                      recipe (linearize_op / jvp_op), L40S assert
  E2 e2_wrapper.py -- the residual (E1 residual + heater + term sets + stable-tangent WENO5-Z)
  E2 e2_krylov.py  -- our GMRES (MGS)                 E4 e4_krylov.py -- our BiCGStab
The State class is a copy of E4's (e4_common.State) resolving E2 and E4 states through kb_paths.state_files.
"""
import hashlib
import json
import os
import sys

from kb_paths import E1_CODE, E2_CODE, E4_CODE, STATES, state_files

sys.path.insert(0, E1_CODE)          # read-only
sys.path.insert(0, E2_CODE)          # read-only
sys.path.append(E4_CODE)             # read-only, appended: only e4_krylov is imported from here

import numpy as np  # noqa: E402
import e2_common as _E2  # noqa: E402  (enables jax_enable_x64 before any array is built)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

assert jax.config.read("jax_enable_x64")

from e2_common import (GB, classify, short_error, free_memory, finite, peak_bytes, bytes_in_use,  # noqa: E402,F401
                       mem_analysis, time_jitted, time_callable, env_info, assert_l40s, sha256_file, random_unit,
                       linearize_op, jvp_op)

REUSED = {"E2": (E2_CODE, ["e2_common.py", "e2_krylov.py", "e2_wrapper.py", "e2_weno_tangent.py", "e2_paths.py",
                           "m_linalg.py"]),
          "E4": (E4_CODE, ["e4_krylov.py"]),
          "E1": (E1_CODE, ["e1_wrapper.py"])}


def reused_shas():
    out = {}
    for tag, (d, files) in REUSED.items():
        for f in files:
            try:
                out["%s/%s" % (tag, f)] = hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()
            except Exception as e:
                out["%s/%s" % (tag, f)] = "unreadable: %s" % e
    return out


class State:
    """A saved, verified state: u (device array), meta (state.json), case, lane num.  Same checks as E2/E4."""

    def __init__(self, state: str, grid: int, verify_sha: bool = True):
        self.state, self.grid = state, int(grid)
        self.info = STATES[state]
        self.files = state_files(state, grid)
        self.meta = json.load(open(self.files["meta"]))
        assert self.meta.get("verified") is True, "state %s_%d not verified by its builder" % (state, grid)
        if verify_sha:
            s = sha256_file(self.files["u"])
            assert s == self.meta["u_sha256"], ("state.npy sha mismatch", s, self.meta["u_sha256"])
        u = np.load(self.files["u"])
        assert u.dtype == np.float64 and u.shape == (5, grid, grid, grid), (u.dtype, u.shape)
        self.u = jnp.asarray(u)
        self.case = json.load(open(self.files["case"]))
        self.num = json.load(open(self.files["num"]))
        self.t = float(self.meta["t"])
        self.h_rk3 = float(self.meta["h_RK3"])
        self.lane_limiters = self.info["limiters"]
        self.has_heater = bool(self.info["heater"])

    def residual(self, term_set: str, stable_tangent: bool):
        """E2 residual at this state's (t, h_RK3): lane limiters, heater iff (heater state and set C)."""
        from e2_wrapper import build_residual, TERM_SETS
        heater = self.has_heater and term_set == "C"
        st = bool(stable_tangent and TERM_SETS[term_set][0])
        return build_residual(self.case, self.num, term_set, self.lane_limiters, heater, self.t, self.h_rk3,
                              stable_tangent=st)

    def check_f_ref(self, fu) -> float:
        ref = np.load(self.files["f_ref"])
        a = np.asarray(fu, dtype=np.float64)
        return float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-300))
