"""E5d paths.  Pure python.  E5d runs under E5's chains (D14): plan groups in E5's e5_paths.plan(), entries in
E5d/results (-> POOL /orcd/pool/005/sanaamz/E5d/results on ORCD)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E5D = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E5D)
E5_CODE = os.path.join(EXPERIMENTS, "E5_scheme_cost", "code")
E5B_CODE = os.path.join(EXPERIMENTS, "E5b_adi_beam_warming", "code")
E5C_CODE = os.path.join(EXPERIMENTS, "E5c_solver_savings", "code")
E5E_CODE = os.path.join(EXPERIMENTS, "E5e_new_scheme_remaining", "code")
RESULTS_DIR = os.path.join(E5D, "results")
REPORT_DIR = os.path.join(E5D, "report")
FIG_DIR = os.path.join(E5D, "report", "figs")
