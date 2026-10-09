"""KB paths and the state registry.  Pure python (no jax): safe on the ORCD login node.

Layout, KB root = experiments/krylov_builtin_vs_own/:
  spec/ code/ results/ (-> POOL /orcd/pool/005/sanaamz/KB/results) logs/{progress.log, status.json, slurm/} report/
E2 (experiments/cost_step_count_run_stats/) and E4 (experiments/E4_followups/) are READ-ONLY inputs: code imported
read-only via sys.path (E2 code/, E4 code/ for e4_krylov and e4_paths only), states read from their folders.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))                 # .../krylov_builtin_vs_own/code
KB = os.path.dirname(HERE)                                        # .../krylov_builtin_vs_own
EXPERIMENTS = os.path.dirname(KB)                                 # .../experiments
ROOT = os.path.dirname(EXPERIMENTS)                               # project root (env/, JAXFLUIDS/)
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")
E2_ROOT = os.path.join(EXPERIMENTS, "cost_step_count_run_stats")
E2_CODE = os.path.join(E2_ROOT, "code")
E2_STATES = os.path.join(E2_ROOT, "states")
E2_ENTRIES = os.path.join(E2_ROOT, "results", "entries")
E4_ROOT = os.path.join(EXPERIMENTS, "E4_followups")
E4_CODE = os.path.join(E4_ROOT, "code")
E4_STATES = os.path.join(E4_ROOT, "states")
E4_RESULTS = os.path.join(E4_ROOT, "results")
POOL = "/orcd/pool/005/sanaamz/KB"

RESULTS_NAME = os.environ.get("KB_RESULTS_DIR", "results")
RESULTS_DIR = os.path.join(KB, RESULTS_NAME)
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")
ENV_DIR = os.path.join(RESULTS_DIR, "env_records")
LOGS_DIR = os.path.join(KB, "logs")
SLURM_LOGS = os.path.join(LOGS_DIR, "slurm")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if RESULTS_NAME == "results" else "progress_%s.log" % RESULTS_NAME)
STATUS_FILE = os.path.join(LOGS_DIR, "status.json" if RESULTS_NAME == "results" else "status_%s.json" % RESULTS_NAME)
REPORT_DIR = os.path.join(KB, "report")

GRIDS = (64, 128)

# state registry: source e2 = E2 states folder (read-only), e4 = E4 states folder (read-only, POOL symlink there)
STATES = {
    "H1": {"source": "e2", "limiters": "on", "heater": True, "desc": "E2 H1, heater Q10, t = 1.1"},
    "Q1a": {"source": "e4", "limiters": "on", "heater": True, "desc": "E4 L7 Q1a, heater Q1, t ~ 0.6"},
    "B2": {"source": "e2", "limiters": "on", "heater": False, "desc": "E2 B2, baseline blast, t = 0.5"},
    "B1": {"source": "e2", "limiters": "on", "heater": False, "desc": "E2 B1, baseline blast, t = 0.02 (T-arm stage "
                                                                     "rows only: E2 M7 comparison)"},
    "KHr": {"source": "e4", "limiters": "on", "heater": False, "desc": "E4 L4 KHr, KH_k2 min-ratio output"},
    "T1": {"source": "e2", "limiters": "none", "heater": False, "desc": "E2 T1, E1 HIT (WENO5-Z/HLLC), 10 RK3 steps"},
}
STATE_ORDER = ("H1", "Q1a", "B2", "KHr", "T1", "B1")


def state_id(state, grid):
    return "%s_%d" % (state, grid)


def state_dir(state, grid):
    base = E2_STATES if STATES[state]["source"] == "e2" else E4_STATES
    return os.path.join(base, state_id(state, grid))


def state_files(state, grid):
    """Same file layout as E2 (e2_paths.state_files) / E4 (e4_paths.state_files)."""
    d = state_dir(state, grid)
    return {"dir": d,
            "u": os.path.join(d, "output", "state.npy"),
            "f_ref": os.path.join(d, "output", "f_C_lane.npy"),
            "meta": os.path.join(d, "output", "state.json"),
            "case": os.path.join(d, "setup", "case.json"),
            "num": os.path.join(d, "setup", "numerical_setup.json")}


def _safe(entry_id):
    import re
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", entry_id.replace("|", "__"))


def e2_entry_path(entry_id):
    return os.path.join(E2_ENTRIES, _safe(entry_id) + ".json")


def e4_entry_path(entry_id):
    return os.path.join(E4_RESULTS, entry_id.split("|")[0], "entries", _safe(entry_id) + ".json")
