"""E5b paths.  Pure python.  E5b runs under E5's chains (D12): its plan groups live in E5's e5_paths.plan(), its entries
in E5b/results (-> POOL /orcd/pool/005/sanaamz/E5b/results on ORCD)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))                  # .../E5b_adi_beam_warming/code
E5B = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(E5B)
E5_CODE = os.path.join(EXPERIMENTS, "E5_scheme_cost", "code")
RESULTS_DIR = os.path.join(E5B, "results")
ENTRIES_DIR = os.path.join(RESULTS_DIR, "entries")
HIST_DIR = os.path.join(RESULTS_DIR, "histories")
REPORT_DIR = os.path.join(E5B, "report")
POOL = "/orcd/pool/005/sanaamz/E5b"
