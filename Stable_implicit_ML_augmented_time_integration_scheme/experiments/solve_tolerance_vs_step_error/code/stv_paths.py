"""STV paths, state list, plan.  Pure python (no jax): safe on the ORCD login node.

Layout, STV root = experiments/solve_tolerance_vs_step_error/:
  spec/ code/ results/ (-> POOL /orcd/pool/005/sanaamz/STV/results on ORCD) logs/ report/
READ-ONLY inputs: KB code (krylov_builtin_vs_own/code: m_tarm, kb_common, m_kb, kb_paths), E2 code + states, E4 states
+ L6 entries, E3 results/runs.  KB's kb_paths resolves the E2/E4 state folders; nothing is written there.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))                 # .../solve_tolerance_vs_step_error/code
STV = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(STV)
ROOT = os.path.dirname(EXPERIMENTS)
KB_CODE = os.path.join(EXPERIMENTS, "krylov_builtin_vs_own", "code")
E1_CODE = os.path.join(EXPERIMENTS, "E1_ad_rung_cost", "code")
E2_CODE = os.path.join(EXPERIMENTS, "cost_step_count_run_stats", "code")
E3_ROOT = os.path.join(EXPERIMENTS, "E3_step_size_resolution")
E3_CODE = os.path.join(E3_ROOT, "code")
E4_ROOT = os.path.join(EXPERIMENTS, "E4_followups")
E4_CODE = os.path.join(E4_ROOT, "code")
E4_L6_ENTRIES = os.path.join(E4_ROOT, "results", "L6", "entries")
POOL = "/orcd/pool/005/sanaamz/STV"

RESULTS_NAME = os.environ.get("STV_RESULTS_NAME", "results")     # "results_smoke" for the smoke job
RESULTS_DIR = os.path.join(STV, RESULTS_NAME)
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
ATTEMPTS_DIR = os.path.join(RESULTS_DIR, "attempts")
REFS_DIR = os.path.join(POOL, "refs" if RESULTS_NAME == "results" else "refs_" + RESULTS_NAME)   # POOL only
LOGS_DIR = os.path.join(STV, "logs")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log" if RESULTS_NAME == "results" else "progress_%s.log" % RESULTS_NAME)
REPORT_DIR = os.path.join(STV, "report")

STATES = ("H1", "Q1a", "B2", "KHr")
GRIDS = (64, 128)
H_MULTS = (5, 20)
TOLS = (1e-4, 1e-6, 1e-8, 1e-10)
TOL_REF = 1e-13
METHODS = ("picard_cg", "picard_cg_jacobi", "newton5")   # picard_cg_jacobi: Addendum 1


def gid(state, grid):
    return "%s_%d" % (state, grid)


def plan():
    """[(group id, params, [entry dicts])] in run order (64^3 first, then 128^3)."""
    out = []
    for grid in GRIDS:
        for s in STATES:
            g = gid(s, grid)
            ents = [{"entry_id": "%s|tf" % g, "kind": "tf"}]
            for m in H_MULTS:
                for meth in METHODS:
                    ents.append({"entry_id": "%s|ref|%s|x%d" % (g, meth, m), "kind": "ref", "method": meth,
                                 "h_mult": m, "tol": TOL_REF})
            for m in H_MULTS:
                for meth in METHODS:
                    for tol in TOLS:
                        ents.append({"entry_id": "%s|solve|%s|x%d|%.0e" % (g, meth, m, tol), "kind": "solve",
                                     "method": meth, "h_mult": m, "tol": tol})
            out.append((g, {"state": s, "grid": grid}, ents))
    return out


def safe_name(entry_id):
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", entry_id.replace("|", "__"))


def entry_path(entry_id):
    return os.path.join(ENTRIES_DIR, safe_name(entry_id) + ".json")


def ref_path(g, meth, m):
    return os.path.join(REFS_DIR, "%s_%s_x%d.npy" % (g, meth, m))
