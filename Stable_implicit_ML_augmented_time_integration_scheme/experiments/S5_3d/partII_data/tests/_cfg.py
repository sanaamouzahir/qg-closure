"""test helpers: the example config with the paths pointed at this worktree and the laptop records (read only)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(PKG)))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
EXAMPLE = os.path.join(PKG, "config", "example_round5_wp16.yaml")
LAPTOP = os.environ.get("P2D_LAPTOP_RECORDS", os.path.join(os.path.expanduser("~"), "Downloads", "ORCD runs"))
WP16 = os.path.join(LAPTOP, "work_precision_KH_TGV_20261116", "run_1")
R5 = os.path.join(LAPTOP, "inloop_round5_20261116")
R2 = os.path.join(LAPTOP, "inloop_round2_20261114")


def have_laptop():
    return os.path.isdir(WP16)


def cfg(tmp, extra=()):
    from p2d import config as C
    t = os.path.join(WP16, "tables")
    sets = ["code.tree_root=%s" % SI, "code.python=%s" % sys.executable, "campaign.results_root=%s" % tmp,
            "campaign.date=20261117",
            "cases.0.price_table.main_json=%s" % os.path.join(t, "KHr_64__main.json"),
            "cases.0.price_table.rungs_json=%s" % os.path.join(t, "KHr_64__rungs.json"),
            "cases.0.price_table.agree_json=%s" % os.path.join(t, "agree.json"),
            "cases.1.price_table.main_json=%s" % os.path.join(t, "TGVL_64__main.json"),
            "cases.1.price_table.rungs_json=%s" % os.path.join(t, "TGVL_64__rungs.json"),
            "cases.1.price_table.agree_json=%s" % os.path.join(t, "agree.json"),
            "converters.wp16.root=%s" % WP16,
            "converters.wp16.runs_all_csv=%s" % os.path.join(WP16, "report", "runs_all.csv")]
    return C.load(EXAMPLE, sets + list(extra))
