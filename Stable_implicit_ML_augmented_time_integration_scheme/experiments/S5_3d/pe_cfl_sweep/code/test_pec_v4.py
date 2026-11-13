"""test_pec_v4.py -- the three v4 q columns on hand-built g10p-format attempts (no jax)."""
import csv
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pec as P  # noqa: E402
import pec_report_v4 as V4  # noqa: E402
import test_pec_v3 as T3  # noqa: E402

R = []


def ok(name, cond):
    R.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def att(ds, rates, nu=1.0):
    """passes k = 0.. with |d_k| = ds[k], D = d, D_over_nu = d / nu, clean_rate = rates[k - 1] (k >= 1)"""
    ps = []
    for k, d in enumerate(ds):
        p = dict(k=k, d=d, D=d, D_over_nu=d / nu)
        if k >= 1:
            p["clean_rate"] = rates[k - 1]
        ps.append(p)
    return dict(attempt="main", passes=ps)


def main():
    # attempt A: contracts then diverges (rejected): rates 0.6, 0.5, 1.2; updates far above the floor
    A = att([1e-6, 6e-7, 3e-7, 3.6e-7], [0.6, 0.5, 1.2])
    # attempt B: floor-level updates: rates 0.3, 0.9 with |d_1| = 1e-10 nu (below 3e-9 nu -> its k = 2 rate excluded)
    B = att([3e-10, 1e-10, 9e-11], [0.3, 0.9])
    row = dict(steps_detail=[dict(i=0, attempts=[A], pieces=[]), dict(i=1, attempts=[B], pieces=[])])
    x = V4.extra_q(row)
    ok("q_last: the last pass of each attempt (1.2, 0.9) -> median 1.05 (%s)" % x["q_last_median"],
       abs(x["q_last_median"] - 1.05) < 1e-12 and x["q_last_n"] == 2)
    ok("q_attmax: largest per attempt (1.2, 0.9) -> max 1.2, fraction > 1 = 0.5",
       x["q_attmax_max"] == 1.2 and x["q_attmax_frac_gt1"] == 0.5)
    ok("q_ge2_abovefloor: A's k = 2, 3 kept (|d_1|, |d_2| >> 3e-9 nu), B's k = 2 excluded (|d_1| = 1e-10 nu): "
       "n 2, excluded 1, median 0.85 (%s)" % x["q_ge2_abovefloor_median"],
       x["q_ge2_abovefloor_n"] == 2 and x["q_ge2_excluded_near_floor"] == 1
       and abs(x["q_ge2_abovefloor_median"] - 0.85) < 1e-12)
    ok("threshold stated: 3e-09 x nu in its own column and in the rule text",
       x["q_ge2_floor_threshold_over_nu"] == 3e-9 and "3e-09" in x["q_columns_rule_v4"])
    d = tempfile.mkdtemp(prefix="pec_v4_")
    try:
        good = T3.g10p_row(0, [[0.3, 0.2, 0.25]] * 6, set())
        T3.setup_tree(d, [good])
        rc = V4.main(["--out", d + "/out", "--case-root", d + "/cases", "--price-root", d + "/prices"])
        cells = list(csv.DictReader(open(os.path.join(d, "out", "tables_v4", "cells_all_columns.csv"))))
        md = open(os.path.join(d, "out", "tables_v4", "cells_TGV.md")).read()
        ok("end to end: tables_v4 written, v3 columns kept (q_map, verdicts), v4 columns present, md tables extended",
           rc == 0 and len(cells) == 1 and cells[0]["q_map"] and "q_last_median" in cells[0]
           and "q_ge2_abovefloor_median" in cells[0] and "stopping / rejecting pass" in md)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    n = sum(1 for _, v in R if v)
    print("== test_pec_v4 %d/%d" % (n, len(R)), flush=True)
    return 0 if n == len(R) else 1


if __name__ == "__main__":
    sys.exit(main())
