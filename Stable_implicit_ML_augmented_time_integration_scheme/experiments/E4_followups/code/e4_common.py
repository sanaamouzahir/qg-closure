"""E4 shared helpers.  Imports jax (x64 first) -> Slurm jobs only, never the ORCD login node.

Reuse (decision 1): the E2 timing protocol, status classification, memory, env info, random vectors and the ONE
linearization recipe are imported READ-ONLY from experiments/cost_step_count_run_stats/code/e2_common.py
(sha 1795083a...); the residual (E1 residual + heater + term sets + stable-tangent WENO5-Z) from e2_wrapper.py
(sha a4a8f469...).  Only the State class is E4's own: it resolves E2 states (read-only, E2 states folder) and
E4-built states (states/ -> POOL) through e4_paths.state_files.
"""
import hashlib
import json
import os
import sys

from e4_paths import E2_CODE, E1_CODE, all_states, state_files, accepted_states, state_id

sys.path.insert(0, E1_CODE)          # read-only
sys.path.insert(0, E2_CODE)          # read-only

import numpy as np  # noqa: E402
import e2_common as _E2  # noqa: E402  (enables jax_enable_x64 before any array is built)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

assert jax.config.read("jax_enable_x64")

from e2_common import (GB, NTIMED, classify, short_error, free_memory, finite, peak_bytes, bytes_in_use,  # noqa
                       mem_analysis, time_jitted, time_callable, env_info, assert_l40s, sha256_file, random_unit,
                       linearize_op, jvp_op)

STABLE_TANGENT = False     # process flag (e4_worker sets it from the group's params)

REUSED_FILES = ["e2_common.py", "e2_krylov.py", "e2_wrapper.py", "e2_weno_tangent.py", "m_linalg.py", "e2_states.py"]


def reused_shas():
    """sha256 of every E2 file this process imports or E4 copied from (provenance; L017)."""
    out = {}
    for f in REUSED_FILES:
        p = os.path.join(E2_CODE, f)
        try:
            out["E2/" + f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        except Exception as e:
            out["E2/" + f] = "unreadable: %s" % e
    for f in ("e1_wrapper.py", "e1_ad.py"):
        p = os.path.join(E1_CODE, f)
        try:
            out["E1/" + f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        except Exception as e:
            out["E1/" + f] = "unreadable: %s" % e
    return out


class State:
    """A saved, verified state: u (device array), meta (state.json), case, lane num.  Same checks as E2's State."""

    def __init__(self, state: str, grid: int, verify_sha: bool = True):
        self.state, self.grid = state, int(grid)
        self.info = all_states()[state]
        self.files = state_files(state, grid)
        self.meta = json.load(open(self.files["meta"]))
        self.accepted_reason = accepted_states().get(state_id(state, grid))
        assert self.meta.get("verified") is True or self.accepted_reason,             "state %s_%d not verified by the state builder (and not in setup/ACCEPTED_STATES.json)" % (state, grid)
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

    def residual(self, term_set: str, limiters: str = None, heater: bool = None, stable_tangent: bool = None):
        from e2_wrapper import build_residual, TERM_SETS
        limiters = self.lane_limiters if limiters is None else limiters
        if heater is None:
            heater = self.has_heater and term_set == "C"
        if stable_tangent is None:
            stable_tangent = STABLE_TANGENT and TERM_SETS[term_set][0]
        return build_residual(self.case, self.num, term_set, limiters, heater, self.t, self.h_rk3,
                              stable_tangent=stable_tangent)

    def check_f_ref(self, R, fu) -> float:
        ref = np.load(self.files["f_ref"])
        a = np.asarray(fu, dtype=np.float64)
        return float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-300))


def formula_rates(S):
    q = S.meta.get("quantities", {})
    ld, la = q.get("lambda_diff"), q.get("lambda_ac")
    return (None if ld is None else float(ld)), (None if la is None else float(la))
