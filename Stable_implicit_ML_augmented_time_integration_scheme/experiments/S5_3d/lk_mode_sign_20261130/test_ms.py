"""test_ms.py -- tiny CPU tests (numpy only, no JAX, no solver): the mode statistics and the identity check.
    python -B test_ms.py"""
import csv
import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ms_ident as MI  # noqa: E402
import ms_run as MR  # noqa: E402


def t_alternating_and_monotone():
    rng = np.random.default_rng(0)
    w = np.array([1.0, 2.0, 0.5, 1.0, 3.0]).reshape(5, 1, 1, 1)
    dp = rng.standard_normal((5, 4, 8, 5))
    for lam in (-2.5, 1.7):
        dk = lam * dp
        r = MR.derived(*MR.mode_stats(dk, dp, w * w, np))
        assert abs(r["lam"] - lam) < 1e-12 and abs(r["cos_S"] - math.copysign(1.0, lam)) < 1e-12, r
        assert abs(r["q_ours"] - abs(lam)) < 1e-12
        for f in MR.FIELDS:
            assert abs(r["lam_" + f] - lam) < 1e-12
        assert abs(sum(r["share_" + f] for f in MR.FIELDS) - 1.0) < 1e-12
    # S inner product = sum_f w_f^2 sum_i a b
    dk = rng.standard_normal(dp.shape)
    r = MR.derived(*MR.mode_stats(dk, dp, w * w, np))
    assert abs(r["ip_S"] - float(np.sum(w * w * dk * dp))) < 1e-10
    # one field carries the mode
    dk = np.zeros_like(dp)
    dk[4] = -3.0 * dp[4]
    r = MR.derived(*MR.mode_stats(dk, dp, w * w, np))
    assert abs(r["share_E"] - 1.0) < 1e-12 and abs(r["lam_E"] + 3.0) < 1e-12 and r["lam_rho"] == 0.0
    print("ok mode stats")


def _csv(p, cols, rows):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _run(d, nsteps, val=1.0, wall=0.1, extra_col=False):
    os.makedirs(os.path.join(d, "hl_records"))
    cols = ["step", "k", "d", "wall_pass_s", "rec_s"] + (["new"] if extra_col else [])
    for f in MI.FILES:
        rows = [dict(step=s, k=k, d=repr(val * (s + k)), wall_pass_s=wall, rec_s=wall, **({"new": 1} if extra_col else {}))
                for s in range(nsteps) for k in range(3)]
        _csv(os.path.join(d, f), cols, rows)
    json.dump(dict(steps={str(s): {"f": s} for s in range(nsteps)}), open(os.path.join(d, "hl_records",
                                                                                       "ledger_by_step.json"), "w"))


def t_ident():
    with tempfile.TemporaryDirectory() as t:
        st, a, b, c = (os.path.join(t, x) for x in ("st", "a", "b", "c"))
        _run(st, 10)
        _run(a, 4, wall=9.9)                    # timing differs only -> identical
        assert MI.check(a, st, 4)[1] == 0
        _run(b, 4, val=1.0 + 1e-15)             # one ulp-level change -> different
        assert MI.check(b, st, 4)[1] == 5
        _run(c, 4, extra_col=True)              # a column present in one file only -> different
        assert MI.check(c, st, 4)[1] == 5
    print("ok identity check")


if __name__ == "__main__":
    t_alternating_and_monotone()
    t_ident()
    print("ALL OK")
