"""E35 launch plan (pure python): writes code/queue_E35.txt (one item per line: '<est_gb> <tag> <python args>') and
results/plan/fetch_list.txt (the read-only ORCD data the Sonnet launcher fetches before the queue starts).

Order (spec 1.1 -> 1.3 -> 1.4 -> 1.5 -> 1.6; every replay set starts with its base replays):
  A  saves: CPU reruns of the Stage-0 ceiling cells to their failing steps (64^3 first, the 200-step blast WENO5-Z and
     the 128^3 cells last)
  B  base replays of every saved step (fail, ctl_early, ctl_late) - read before any arm
  C  robustness arms R1-R9, R11 on every step where the arm is a change (e35_steps.arms_for), fail slot then controls
  D  class C: R10 (delta 0.01 / 0.02, exact tangent) + R10_rh control on the limiter steps; the one-step RK3 jobs
  E  cost marches: base, then M1, M5, M2 (m 5 / 20), M3, M4, M6; M7 with its own pe_run base
  F  M8 design (numpy, no jax), M9 1D (numpy), the M8 1D order check if a stable degree-4 set exists
  G  tables
Usage: python e35_plan.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e35_steps as ST      # noqa: E402

E35 = os.path.dirname(HERE)
SAVE_ORDER = ("KHr64_x100", "KHm64_x200", "TGVL64_x120", "BLOB64_x75", "SLAB64_x32", "KHr64_x10_wz", "TGVm64_x150",
              "B264_x1", "HOT64_x2450", "Q1a128_x675", "H1128_x2600", "B264_x1_wz")
MARCH_ARMS_ORDER = ("base", "M1", "M5", "M2_m5", "M2_m20", "M3", "M4", "M6")
MARCH_GB = {"TGVL_64": 2.5, "TGVm_64": 3.5, "KHm_64": 3.5, "BLOBcm_64": 2.5}

FETCH = """# E35 data to fetch from ORCD (READ-ONLY copies; nothing on ORCD is changed).  <orcd path> -> <laptop path>
# Use the existing fetch route (L1 code/l1_fetch.sh pattern; one ssh call per batch; ORCD access rule: <= 1 call / 30 min).
# Paths relative to the ORCD repo root (~/Stable_implicit_ML_augmented_time_integration_scheme) unless absolute.
# 1. initial states (whole folders: output/state.npy, output/f_C_lane.npy, output/state.json, setup/*.json)
experiments/E4_followups/states/KHr_64          -> experiments/E35_robustness_cost_arms/data/exp/E4_followups/states/KHr_64
experiments/E4_followups/states/KHm_64          -> experiments/E35_robustness_cost_arms/data/exp/E4_followups/states/KHm_64
experiments/E4_followups/states/SLABprm_64      -> experiments/E35_robustness_cost_arms/data/exp/E4_followups/states/SLABprm_64
experiments/E4_followups/states/BLOBcm_64       -> experiments/E35_robustness_cost_arms/data/exp/E4_followups/states/BLOBcm_64
experiments/cost_step_count_run_stats/states/H1_128 -> experiments/E35_robustness_cost_arms/data/exp/cost_step_count_run_stats/states/H1_128
experiments/E11_overnight_autonomy/results/trackD/states/HOTCOND_64 -> experiments/E35_robustness_cost_arms/data/exp/trackD_states/HOTCOND_64
# (already on the laptop, read in place: TGVm_64, TGVr_64 (X1 data/exp); Q1a_128, B2_64 (L1 data/exp); the L1 weak-heater
#  histories hist_Q1a_128_x20_j122 / x10_j198 (L1 data/pool); the hard RK3 states rk3_x20_base / rk3_x10_base (L1 scratch))
# 2. references for the short cost marches' end errors (E31 RK3 h/4 states, same f: linear upwind-5); file h4_%06d.npy
/orcd/pool/005/sanaamz/E31/DS/ref/TGV64/h4_000050.npy      -> experiments/E35_robustness_cost_arms/data/ref/TGV64/
/orcd/pool/005/sanaamz/E31/DS/ref/TGV64/h4_000100.npy      -> experiments/E35_robustness_cost_arms/data/ref/TGV64/
/orcd/pool/005/sanaamz/E31/DS/ref/TGVm_64/h4_000100.npy    -> experiments/E35_robustness_cost_arms/data/ref/TGVm_64/
/orcd/pool/005/sanaamz/E31/DS/ref/TGVm_64/h4_000200.npy    -> experiments/E35_robustness_cost_arms/data/ref/TGVm_64/
/orcd/pool/005/sanaamz/E31/DS/ref/KHm_64/h4_000050.npy     -> experiments/E35_robustness_cost_arms/data/ref/KHm_64/
/orcd/pool/005/sanaamz/E31/DS/ref/KHm_64/h4_000100.npy     -> experiments/E35_robustness_cost_arms/data/ref/KHm_64/
/orcd/pool/005/sanaamz/E31/DS/ref/KHm_64/h4_000200.npy     -> experiments/E35_robustness_cost_arms/data/ref/KHm_64/
/orcd/pool/005/sanaamz/E31/DS/ref/KHm_64/h4_000400.npy     -> experiments/E35_robustness_cost_arms/data/ref/KHm_64/
/orcd/pool/005/sanaamz/E31/K/ref/BLOBcm_64_lin/h4_000050.npy  -> experiments/E35_robustness_cost_arms/data/ref/BLOBcm_64_lin/
/orcd/pool/005/sanaamz/E31/K/ref/BLOBcm_64_lin/h4_000100.npy  -> experiments/E35_robustness_cost_arms/data/ref/BLOBcm_64_lin/
/orcd/pool/005/sanaamz/E31/K/ref/BLOBcm_64_lin/h4_000200.npy  -> experiments/E35_robustness_cost_arms/data/ref/BLOBcm_64_lin/
/orcd/pool/005/sanaamz/E31/K/ref/BLOBcm_64_lin/h4_000400.npy  -> experiments/E35_robustness_cost_arms/data/ref/BLOBcm_64_lin/
# (TGV64 h4_000200, TGVm_64 h4_000050 / h4_000400 are already in X1 data/ref and are read there.)
# No E31 Stage-0 state copy is needed: the saved steps come from CPU reruns of the cells (spec 1.1); the GPU records the
# reruns are compared with are the local synced entries under E31_lock_scheme/results/<lane>/entries.
"""


HELD_E36 = ("_R6", "_M1", "_R9", "_R9d", "_R10")    # E36 v1 sec. 5.4 (coordinator 2026-10-13 14:05); + m9 / R10 rk3 below


def is_held(tag):
    return (not tag.startswith("chk_")) and (any(tag.endswith(h) or (h + "_") in tag for h in HELD_E36)
                                             or tag.startswith(("m9", "rk3")))


def py(args):
    return "e35_%s" % args


def main():
    items = []
    ck = "../results/checks/id/"
    for cell, args in (("TGVm_64_x10", "TGVm_64 10 2"), ("B2_64_x5", "B2_64 5 3")):    # real-state identity (gate)
        for k, arm in (("a", "base"), ("b", "base"), ("o", "off_all")):
            items.append((2.0, "chk_id_%s_%s" % (cell, k), "e35_checks.py --idrun %s %s %s%s_%s.json" % (
                args, arm, ck, cell, k)))
    items.append((0.5, "chk_identity_eval", "e35_checks.py --eval identity"))
    items.append((2.0, "chk_save_B264_x1", "e35_save.py B264_x1"))
    for slot, arm in (("fail", "base"), ("ctl_early", "base"), ("ctl_late", "base"), ("fail", "off_all"),
                      ("fail", "R2"), ("fail", "R10_d001")):
        items.append((2.0, "chk_rep_B264_x1_%s_%s" % (slot, arm), "e35_replay.py rep B264_x1 %s %s" % (slot, arm)))
    for arm in ("base", "R10_d001"):
        items.append((2.0, "chk_rk3_B264_x1_%s" % arm, "e35_replay.py rk3 B264_x1 %s" % arm))
    items.append((0.5, "chk_e2e_eval", "e35_checks.py --eval e2e"))
    for sid in SAVE_ORDER:
        if sid == "B264_x1":
            continue                                  # saved by the gate item chk_save_B264_x1
        s = ST.STEPS[sid]
        items.append((s["mem_gb"], "save_" + sid, "e35_save.py %s" % sid))
    for sid in SAVE_ORDER:
        s = ST.STEPS[sid]
        for slot in ST.slots_for(sid):
            if sid == "B264_x1":
                continue                              # base replays done by the gate items chk_rep_B264_x1_*
            items.append((s["mem_gb"], "rep_%s_%s_base" % (sid, slot), "e35_replay.py rep %s %s base" % (sid, slot)))
    for sid in ("L1_x20_j122", "L1_x10_j198"):
        items.append((ST.STEPS[sid]["mem_gb"], "rep_%s_fail_base" % sid, "e35_replay.py rep %s fail base" % sid))
    rob = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R9d", "R11")
    for arm in rob:
        for sid in SAVE_ORDER + ("L1_x20_j122", "L1_x10_j198"):
            if arm not in ST.arms_for(sid):
                continue
            s = ST.STEPS[sid]
            mem = s["mem_gb"] * (1.6 if arm == "R1" else 1.0)
            for slot in ST.slots_for(sid) if s["source"] == "rerun" else ("fail",):
                items.append((mem, "rep_%s_%s_%s" % (sid, slot, arm), "e35_replay.py rep %s %s %s" % (sid, slot, arm)))
    for sid in ("B264_x1", "L1_x20_j122", "L1_x10_j198"):
        s = ST.STEPS[sid]
        for arm in ("R10_rh", "R10_d001", "R10_d002"):
            items.append((s["mem_gb"], "rep_%s_fail_%s" % (sid, arm), "e35_replay.py rep %s fail %s" % (sid, arm)))
        for arm in ("base", "R10_d001", "R10_d002"):
            items.append((s["mem_gb"], "rk3_%s_%s" % (sid, arm), "e35_replay.py rk3 %s %s" % (sid, arm)))
    for arm in MARCH_ARMS_ORDER:
        for case in ST.MARCH_CASES:
            if arm == "M3" and case not in ("TGVL_64", "TGVm_64", "KHm_64", "BLOBcm_64"):
                continue
            for M in ST.MARCH_MS:
                items.append((MARCH_GB[case], "march_%s_x%d_%s" % (case, M, arm), "e35_march.py %s %d %s" % (case, M, arm)))
    for case in ST.MARCH_CASES:
        for M in ST.MARCH_MS:
            items.append((MARCH_GB[case], "march_%s_x%d_base_perun" % (case, M),
                          "e35_march.py %s %d base --set pe_run" % (case, M)))
            items.append((MARCH_GB[case], "march_%s_x%d_M7" % (case, M), "e35_march.py %s %d M7" % (case, M)))
    items.append((1.0, "m8_design", "e35_m8_design.py"))
    items.append((1.0, "m9_pe_pfloor", "e35_m9_1d.py --set pe_pfloor"))
    items.append((0.5, "tables", "e35_tables.py"))
    q = os.path.join(HERE, "queue_E35.txt")
    with open(q, "w", newline="\n") as fh:
        fh.write("# E35 laptop queue (e35_plan.py).  Columns: est. peak RAM [GB] | tag | args of the u1venv python, run from "
                 "experiments/E35_robustness_cost_arms/code\n")
        fh.write("# Gate (e35_queue.sh): start an item only with no L1 / L-A / X1 python process AND free RAM >= max(1.5, "
                 "est); yield (kill own PIDs, item stays queued) if one appears or free RAM < 0.75 GB.\n")
        fh.write("# The M8 1D order check is added by hand only if results/m8/m8_design.json has a stable set:\n")
        fh.write("#   1.0 m8_1d e35_m9_1d.py --setfile ../results/m8/sets/pe4_<layout>.json --arms os1e-7\n")
        held = [it for it in items if is_held(it[1])]
        for mem, tag, cmd in items:
            if not is_held(tag):
                fh.write("%.1f %s %s\n" % (max(1.5, mem), tag, cmd))
        fh.write("# ---- HELD for E36 (SPEC_INDEX v4 / E36 v1 sec. 5.4: R6, M1, M9, R9, R10 wait for E36's verdict "
                 "table).\n# Un-comment only on Sanaa's ruling after E36; the queue skips commented lines.\n")
        for mem, tag, cmd in held:
            fh.write("#HELD_E36 %.1f %s %s\n" % (max(1.5, mem), tag, cmd))
    os.makedirs(os.path.join(E35, "results", "plan"), exist_ok=True)
    open(os.path.join(E35, "results", "plan", "fetch_list.txt"), "w", newline="\n").write(FETCH)
    print("queue_E35.txt: %d items; fetch_list.txt written" % len(items))


if __name__ == "__main__":
    main()
