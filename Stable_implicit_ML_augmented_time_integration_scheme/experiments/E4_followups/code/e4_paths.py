"""E4 paths and the state registry.  Pure python (no jax): safe on the ORCD login node.

Layout (COORDINATOR_DECISIONS.md item 1), E4 root = experiments/E4_followups/:
  spec/ code/ setup/ states/ (-> POOL /orcd/pool/005/sanaamz/E4/states) results/{L1..L7}/ logs/{progress.log,
  status.json, slurm/} report/
E2 (experiments/cost_step_count_run_stats/) and E3 (experiments/E3_step_size_resolution/) are READ-ONLY inputs:
their code is imported read-only (sys.path) or copied into code/ with the source sha recorded in PROVENANCE.txt.
Archived run folders (P2, P3) are READ-ONLY.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))                 # .../E4_followups/code
E4 = os.path.dirname(HERE)                                        # .../E4_followups
EXPERIMENTS = os.path.dirname(E4)                                 # .../experiments
ROOT = os.path.dirname(EXPERIMENTS)                               # project root (env/, JAXFLUIDS/)
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")
E2_ROOT = os.path.join(EXPERIMENTS, "cost_step_count_run_stats")
E2_CODE = os.path.join(E2_ROOT, "code")
E2_STATES = os.path.join(E2_ROOT, "states")
E2_ENTRIES = os.path.join(E2_ROOT, "results", "entries")
E3_ROOT = os.path.join(EXPERIMENTS, "E3_step_size_resolution")
E3_CODE = os.path.join(E3_ROOT, "code")
P2_CASES = os.path.join(EXPERIMENTS, "P2_point_explosion", "cases")
P3_CASES = os.path.join(EXPERIMENTS, "P3_physics_variety", "cases")
POOL = "/orcd/pool/005/sanaamz/E4"

SETUP_DIR = os.path.join(E4, "setup")
STATES_DIR = os.path.join(E4, "states")                          # symlink to POOL/states (created by e4_setup.py)
# E4_RESULTS_DIR (env) redirects the results store (staging tests: results_staging); relative to the E4 root
RESULTS_NAME = os.environ.get("E4_RESULTS_DIR", "results")
RESULTS_DIR = os.path.join(E4, RESULTS_NAME)
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")
ENV_DIR = os.path.join(RESULTS_DIR, "env_records")
LOGS_DIR = os.path.join(E4, "logs")
SLURM_LOGS = os.path.join(LOGS_DIR, "slurm")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if RESULTS_NAME == "results" else "progress_%s.log" % RESULTS_NAME)
STATUS_FILE = os.path.join(LOGS_DIR, "status.json" if RESULTS_NAME == "results" else "status_%s.json" % RESULTS_NAME)
REPORT_DIR = os.path.join(E4, "report")
L4_OUTPUTS_JSON = os.path.join(SETUP_DIR, "L4_outputs.json")      # written by e4_select_outputs.py (recorded choice)
# coordinator-accepted states whose builder verification failed on a documented check: {"<S>_<N>": "reason"}
ACCEPTED_STATES_JSON = os.path.join(SETUP_DIR, "ACCEPTED_STATES.json")


def accepted_states():
    try:
        return dict(json.load(open(ACCEPTED_STATES_JSON)))
    except Exception:
        return {}

LAUNCHES = ("L1", "L2", "L3", "L4", "L5", "L6", "L7")
GRIDS = (64, 128)
H_MULTS = (1, 2, 5, 10, 20)

CASE_Q10 = "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2"
CASE_Q1 = "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3"
P_Q1 = 1.6458342e-3            # Q1 tables/summary.json P_discrete = 0.0016458342393279926

# P3 lanes of L4 (decision 6): lane -> (case folder, run folder pattern)
P3_LANES = {
    "TGV": ("TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "N%d_t4.5", "TGV_k2"),
    "KH": ("KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6", "N%d_t2.0", "KH_k2"),
    "SLABp": ("SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa0.648T3_mu1e-6", "N%d_t0.72", "SLABp_k2"),
    "BLOBc": ("BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6", "N%d_t1.0", "BLOBc_k1"),
}
P3_ORDER = ("TGV", "KH", "SLABp", "BLOBc")


def p3_run(lane, N):
    c, r, _ = P3_LANES[lane]
    return os.path.join(P3_CASES, c, "runs", r % N)


def q1_run(N):
    return os.path.join(P2_CASES, CASE_Q1, "runs", "N%d_t1.2" % N)


# ---------------------------------------------------------------------------------------------------------
# state registry
#   source "e2":      the E2 state (read-only, experiments/cost_step_count_run_stats/states/<S>_<N>)
#   source "archive": built by e4_states.py from the archived output h5 at t_target[N] (per grid), JAX-Fluids'
#                     own restart path, E2's verification checks
# ---------------------------------------------------------------------------------------------------------
E2_STATES_USED = {
    "H1": {"source": "e2", "lane": "Q10", "limiters": "on", "heater": True},
    "H2": {"source": "e2", "lane": "Q10", "limiters": "on", "heater": True},
    "B1": {"source": "e2", "lane": "C3", "limiters": "on", "heater": False},
    "B2": {"source": "e2", "lane": "C3", "limiters": "on", "heater": False},
}


def _l4_states():
    """L4 states from setup/L4_outputs.json (e4_select_outputs.py).  One state per DISTINCT output per lane: the
    min-ratio output is <lane>r, the max-Mach output <lane>m; if both roles select the same output on BOTH grids
    the state is <lane>rm (one state carrying both roles, recorded in the json)."""
    out = {}
    try:
        sel = json.load(open(L4_OUTPUTS_JSON))
    except Exception:
        return out
    for lane in P3_ORDER:
        L = sel["lanes"][lane]
        for sid, roles in L["states"].items():
            out[sid] = {"source": "archive", "lane": lane, "lane_stem": P3_LANES[lane][2], "limiters": "on",
                        "heater": False, "roles": roles,
                        "t_target": {int(n): float(L["grids"][str(n)]["t_%s" % ("rmin" if "rmin" in roles else "mmax")])
                                     for n in GRIDS},
                        "run": {int(n): p3_run(lane, int(n)) for n in GRIDS}, "family": "P3"}
    return out


L7_STATES = {
    "Q1a": {"source": "archive", "lane": "Q1", "lane_stem": "Q1", "limiters": "on", "heater": True, "P_expected": P_Q1,
            "t_target": {64: 0.6, 128: 0.6}, "run": {64: q1_run(64), 128: q1_run(128)}, "family": "P2"},
    "Q1b": {"source": "archive", "lane": "Q1", "lane_stem": "Q1", "limiters": "on", "heater": True, "P_expected": P_Q1,
            "t_target": {64: 1.1, 128: 1.1}, "run": {64: q1_run(64), 128: q1_run(128)}, "family": "P2"},
}


def all_states():
    d = dict(E2_STATES_USED)
    d.update(_l4_states())
    d.update(L7_STATES)
    return d


def l4_state_order():
    return list(_l4_states().keys())


def state_id(state, grid):
    return "%s_%d" % (state, grid)


def state_dir(state, grid):
    info = all_states()[state]
    base = E2_STATES if info["source"] == "e2" else STATES_DIR
    return os.path.join(base, state_id(state, grid))


def state_files(state, grid):
    """Same file layout as E2 (e2_paths.state_files)."""
    d = state_dir(state, grid)
    return {"dir": d,
            "u": os.path.join(d, "output", "state.npy"),
            "f_ref": os.path.join(d, "output", "f_C_lane.npy"),
            "meta": os.path.join(d, "output", "state.json"),
            "case": os.path.join(d, "setup", "case.json"),
            "num": os.path.join(d, "setup", "numerical_setup.json")}


def e2_entry_path(entry_id):
    """Read-only path of an E2 entry json (for the copied comparison counts)."""
    import re
    safe = re.sub(r"[^A-Za-z0-9._=+-]", "_", entry_id.replace("|", "__"))
    return os.path.join(E2_ENTRIES, safe + ".json")
