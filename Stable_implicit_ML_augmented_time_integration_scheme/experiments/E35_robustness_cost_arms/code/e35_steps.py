"""E35 section 1.1: the saved steps (pure python registry; no jax).

Every case: the FIRST FAILING STEP of its Stage-0 ceiling cell (E31 v2.3 entries, local synced copies under
E31_lock_scheme/results/<lane>/entries) and two ACCEPTED control steps of the same cell (one early, one late):
  >= 2 accepted dt steps before the failure : early = the first dt step (j = 2), late = the last one (j_fail - 1);
  exactly 1 accepted dt step                : early = ramp step 1, late = that dt step;
  none (failure at j = 2)                   : early = ramp step 1, late = the last ramp step (declared: these cells have
                                              no other accepted step; ramp steps are accepted steps of the same cell).
Source 'rerun': the Stage-0 cell re-run on the laptop CPU up to the failing step (spec 1.1: "the rerun is the Stage-0 cell
up to that step"), the inputs of the three steps dumped by e35_save.py.  Source 'l1': the L1 weak-heater histories
(already saved: hist_Q1a_128_x20_j122 / x10_j198, O2-31 configuration = the configuration they were recorded in), replayed
through L1's own harness (l1_rep.job_rep) with the E35 switches installed around it.

mem_gb: estimated peak resident memory of one replay on the laptop (64^3 vector 10.5 MB, 128^3 84 MB; GCRO kept space
up to 200 pairs at 64^3 / 59 pairs at 128^3 when the inner cap is hit at every pass, + ~1.2 GB for JAX / compile).
"""

# id: case, M, window mode, reconstruction, the GPU Stage-0 entry, recorded failure (j, clause), family, source, note
STEPS = {
    "TGVL64_x120": dict(case="TGVL_64", M=120, mode="ext", recon="linear", eid="OURS|TGVL_64|x120|ext", j_fail=2,
                        clause="cap_hit", fam="S", source="rerun", mem_gb=5.5, note="pass cap"),
    "TGVm64_x150": dict(case="TGVm_64", M=150, mode="ext", recon="linear", eid="OURS|TGVm_64|x150|ext", j_fail=8,
                        clause="FAIL_floor_gt_1e-3", fam="S", source="rerun", mem_gb=5.5, note="floor"),
    "KHr64_x100": dict(case="KHr_64", M=100, mode="base", recon="linear", eid="OURS|KHr_64|x100|base", j_fail=2,
                       clause="cap_hit", fam="S", source="rerun", mem_gb=5.5, note="pass cap (linear)"),
    "KHm64_x200": dict(case="KHm_64", M=200, mode="base", recon="linear", eid="OURS|KHm_64|x200|base", j_fail=2,
                       clause="FAIL_floor_gt_1e-3", fam="S", source="rerun", mem_gb=5.5, note="floor (linear)"),
    "SLAB64_x32": dict(case="SLABprm_64", M=32, mode="base", recon="linear", eid="OURS|SLABprm_64|x32|base", j_fail=4,
                       clause="nonfinite", fam="S", source="rerun", mem_gb=2.0, note="non-finite"),
    "BLOB64_x75": dict(case="BLOBcm_64", M=75, mode="base", recon="linear", eid="OURS|BLOBcm_64|x75|base", j_fail=2,
                       clause="nonfinite_before_solve", fam="K", source="rerun", mem_gb=2.0, note="non-finite (linear)"),
    "B264_x1": dict(case="B2_64", M=1, mode="base", recon="linear", eid="OURS|B2_64|x1|base", j_fail=12,
                    clause="FAIL_floor_gt_1e-3", fam="K", source="rerun", mem_gb=2.0, note="limiter cycle (linear)",
                    limiter=True),
    "B264_x1_wz": dict(case="B2_64", M=1, mode="base", recon="weno5z", eid="OURS|B2_64|x1|base+weno5z", j_fail=201,
                       clause="FAIL_floor_gt_1e-3", fam="K", source="rerun", mem_gb=2.0,
                       note="WENO floor; spec 'first step at 1x (WENO5-Z)' read as the first FAILING step at 1x"),
    "HOT64_x2450": dict(case="HOT_64", M=2450, mode="base", recon="linear", eid="OURS|HOT_64|x2450|base", j_fail=3,
                        clause="cap_hit", fam="H", source="rerun", mem_gb=2.0, note="pass cap (dt_cond units)"),
    "Q1a128_x675": dict(case="Q1a_128", M=675, mode="ext", recon="linear", eid="OURS|Q1a_128|x675|ext", j_fail=2,
                        clause="cap_hit", fam="H", source="rerun", mem_gb=4.5, note="pass cap"),
    "H1128_x2600": dict(case="H1_128", M=2600, mode="ext", recon="linear", eid="OURS|H1_128|x2600|ext", j_fail=3,
                        clause="FAIL_floor_gt_1e-3", fam="H", source="rerun", mem_gb=6.0, note="floor"),
    "TGVL128_x245": dict(case="TGVL_128", M=245, mode="ext", recon="linear", eid="OURS|TGVL_128|x245|ext", j_fail=2,
                         clause="cap_hit", fam="S", source="rerun", mem_gb=12.0, laptop=False,
                         note="pass cap; 128^3 S family: kept space ~10 GB -> cluster single-step job (spec 1.1)"),
    "KHr64_x10_wz": dict(case="KHr_64", M=10, mode="base", recon="weno5z", eid="OURS|KHr_64|x10|base+weno5z",
                         j_fail=1, ramp_fail=1, clause="FAIL_floor_gt_1e-3", fam="S", source="rerun", mem_gb=5.5,
                         note="the KH WENO5-Z 10x step of R11 (spec 1.3; fails at ramp step 1, no accepted step: no "
                              "controls)"),
    "L1_x20_j122": dict(case="Q1a_128", M=20, mode="base", recon="linear", eid=None, j_fail=122,
                        clause="FAIL_floor (O2-31)", fam="H", source="l1", l1_replay="x20", mem_gb=4.5, limiter=True,
                        note="weak heater 20x limiter cycle, L1 history (O2-31 configuration)"),
    "L1_x10_j198": dict(case="Q1a_128", M=10, mode="base", recon="linear", eid=None, j_fail=198,
                        clause="FAIL_floor (O2-31)", fam="H", source="l1", l1_replay="x10", mem_gb=4.5, limiter=True,
                        note="weak heater 10x limiter cycle, L1 history (O2-31 configuration)"),
}
SLOTS = ("fail", "ctl_early", "ctl_late")

# Arms per step (spec 1.3 / 1.4 rows).  Every robustness arm also runs on the two controls of the same cell.
ROBUST_ALL = ("R1", "R2", "R3", "R5", "R6", "R9", "R9d")


def arms_for(step_id):
    s = STEPS[step_id]
    fam = s["fam"]
    arms = ["base"] + list(ROBUST_ALL)
    if fam in ("S", "H"):
        arms.append("R4")
    if fam == "H" and s["source"] != "l1":
        arms += ["R7", "R8"]
    if s["case"] == "HOT_64":
        arms = [a for a in arms if a not in ("R3", "R8")]   # hot bump u0 = u_n (E16 arm ii): no predictor -> = base
    if fam == "K" or step_id == "KHr64_x10_wz":
        arms.append("R11")
    if s.get("limiter"):
        arms += ["R10_d001", "R10_d002", "R10_rh"]
    return arms


def slots_for(step_id):
    return ("fail",) if STEPS[step_id].get("ramp_fail") == 1 else SLOTS


def nint_of(R31, s):
    """Intervals of the cell's march (the runner's own window rule); the rerun stops at the failure anyway."""
    kind = s["eid"].split("|")[0] if s.get("eid") else "OURS"
    return R31.n_intervals(s["case"], s["M"], kind, s["mode"])


def choose_controls(accepted):
    """accepted: list of (slot_key, is_ramp, index) in march order of every ACCEPTED step before the failure.
    Returns {'ctl_early': key, 'ctl_late': key} by the rule of the module docstring."""
    dts = [a for a in accepted if not a[1]]
    ramps = [a for a in accepted if a[1]]
    out = {}
    if len(dts) >= 2:
        out = {"ctl_early": dts[0][0], "ctl_late": dts[-1][0]}
    elif len(dts) == 1:
        out = {"ctl_early": ramps[0][0] if ramps else None, "ctl_late": dts[0][0]}
    elif len(ramps) >= 2:
        out = {"ctl_early": ramps[0][0], "ctl_late": ramps[-1][0]}
    elif len(ramps) == 1:
        out = {"ctl_early": ramps[0][0], "ctl_late": None}
    return out


# ------------------------------------------------------------------------------------------------ short marches (1.5)
MARCH_CASES = ("TGVL_64", "TGVm_64", "KHm_64", "BLOBcm_64")
MARCH_MS = (5, 10, 20, 40)
MARCH_NINT = 10            # ramp interval + 9 steps at dt (capped by the case's base window)


def march_nint(R31, case, M, nint=None):
    full = R31.n_intervals(case, M, "OURS", "base")
    return min(full, int(nint or MARCH_NINT))
