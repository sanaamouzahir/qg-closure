"""E2 paths and the state registry.  Pure python (no jax): safe on the ORCD login node.

Layout (COORDINATOR_DECISIONS.md item 12), E2 root = experiments/cost_step_count_run_stats/:
  spec/  code/  setup/  states/<state>_<N>/{setup,output,tables,logs}
  results/{results.csv, results.json, eigs.json, checks.json, env.json, entries/, attempts/, claims/}
  logs/{progress.log, slurm/}  report/
Archived run folders under experiments/P1_*/ P2_*/ E1_*/ are READ-ONLY inputs.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))                 # .../cost_step_count_run_stats/code
E2 = os.path.dirname(HERE)                                        # .../cost_step_count_run_stats
EXPERIMENTS = os.path.dirname(E2)                                 # .../experiments
ROOT = os.path.dirname(EXPERIMENTS)                               # project root (holds env/, JAXFLUIDS/)
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")
E1_SETUP = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "setup")
P2_CASES = os.path.join(EXPERIMENTS, "P2_point_explosion", "cases")

STATES_DIR = os.path.join(E2, "states")
# E2_RESULTS_DIR (env) redirects the whole results store, e.g. results_pilot/ for the pilot (never mixed
# into results/).  Relative values are taken relative to the E2 root.
RESULTS_DIR = os.path.join(E2, os.environ.get("E2_RESULTS_DIR", "results"))
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")                # one json per finished entry (canonical store)
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")              # per-group attempt counters (driver)
CLAIMS_DIR = os.path.join(RESULTS_DIR, "claims")                  # per-group claim files (driver)
LOGS_DIR = os.path.join(E2, "logs")
SLURM_LOGS = os.path.join(LOGS_DIR, "slurm")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if os.environ.get("E2_RESULTS_DIR", "results") == "results"
                            else "progress_%s.log" % os.path.basename(os.environ["E2_RESULTS_DIR"]))
RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")
REPORT_DIR = os.path.join(E2, "report")

GRIDS = (64, 128)
TIMING_GRID = 128

CASE_Q10 = "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2"    # decision 1 (heater lane)
CASE_C3 = "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3"                      # decision 2 (baseline, lane C3_mu1em6)
RUNS = {
    ("Q10", 64): os.path.join(P2_CASES, CASE_Q10, "runs", "N64_t1.2"),
    ("Q10", 128): os.path.join(P2_CASES, CASE_Q10, "runs", "N128_t1.1"),
    ("C3", 64): os.path.join(P2_CASES, CASE_C3, "runs", "N64_t1.2"),
    ("C3", 128): os.path.join(P2_CASES, CASE_C3, "runs", "N128_t1.2"),
}

# State registry.  source:
#   archive  -- the archived output h5 nearest t_target, loaded through JAX-Fluids' own restart path
#   rerun    -- rerun from the IC with the run's own code + setup, end_time = save_dt = t_target (decision 2)
#   e1       -- E1's state-building path: HIT case + TGV ("weno") numerics, 10 RK3 steps (decision 3)
# limiters: lane setting ("on" = NASA flux + interpolation limiter; "none" = the lane has no positivity block)
# heater: the lane has the steady Gaussian total-energy source (decision 5)
STATES = {
    "H1": {"lane": "Q10", "source": "archive", "t_target": 1.1, "limiters": "on", "heater": True},
    "H2": {"lane": "Q10", "source": "archive", "t_target": 0.55, "limiters": "on", "heater": True},
    "B1": {"lane": "C3", "source": "rerun", "t_target": 0.02, "limiters": "on", "heater": False},
    "B2": {"lane": "C3", "source": "archive", "t_target": 0.5, "limiters": "on", "heater": False},
    "T1": {"lane": "E1_HIT_weno", "source": "e1", "t_target": None, "nsteps": 10, "limiters": "none",
           "heater": False},
}
STATE_ORDER = ("H1", "H2", "B1", "B2", "T1")


def state_id(state, grid):
    return "%s_%d" % (state, grid)


def state_dir(state, grid):
    return os.path.join(STATES_DIR, state_id(state, grid))


def state_files(state, grid):
    """Files the state builder writes and every measurement reads (see states/<id>/output/)."""
    d = state_dir(state, grid)
    return {"dir": d,
            "u": os.path.join(d, "output", "state.npy"),            # conservatives (5,N,N,N) float64, interior
            "f_ref": os.path.join(d, "output", "f_C_lane.npy"),     # f on set C, lane limiters (+ heater for H)
            "meta": os.path.join(d, "output", "state.json"),        # t, h_RK3, Section-3 quantities, checks
            "case": os.path.join(d, "setup", "case.json"),          # non-restart case (IC path) used by workers
            "num": os.path.join(d, "setup", "numerical_setup.json")}  # lane numerical setup (term set C)
