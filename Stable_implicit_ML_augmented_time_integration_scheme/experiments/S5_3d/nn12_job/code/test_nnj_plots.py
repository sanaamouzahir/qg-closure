"""laptop test of nnj_plots.py: fabricate a tiny OUT tree (2 cases, 3 arms, 3 dt, a few steps with passes, one manifest,
one a-priori json, one a-priori-phi json, one unstable rung, one empty case), run the module, check the PNGs.

    python -B test_nnj_plots.py
"""
import glob
import json
import os
import subprocess
import sys
import tempfile

CODE = os.path.dirname(os.path.abspath(__file__))


def wj(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(obj, fh)


def fabricate(root):
    out, models = os.path.join(root, "OUT"), os.path.join(root, "MODELS")
    h = 4e-4
    for case in ("KHr_64", "TGVL_64"):
        for ai, arm in enumerate(("base", "nn2", "rk3")):
            for M in (2.0, 4.0, 8.0):
                dt = M * h
                steps = []
                if arm != "rk3":
                    for i in range(3):
                        passes = [{"k": k, "q_phi": 0.3 + 0.02 * k, "q_D": 0.2 + 0.05 * k + 0.01 * M, "d": 1e-6, "c": 1e-7,
                                   "D": 1e-6, "net_on": arm == "nn2", "rate_tested": 0.3, "reject": False,
                                   "stop": k == 4} for k in range(0, 5)]
                        steps.append({"t": i * dt, "dt": dt, "kind": "three_step", "npass": 4,
                                      "attempts": [{"attempt": 0, "reason": None, "passes": passes}]})
                unstable = (case == "TGVL_64" and arm == "base" and M == 8.0)
                row = {"case": case, "arm": arm, "M": M, "dt": dt, "status": "failed" if unstable else "ok",
                       "stable": not unstable, "err_T": None if unstable else 1e-3 * M ** 3 / (ai + 1),
                       "Cmeas": 1000.0 / M * (ai + 1), "C_arith": 900.0 / M, "wall_s": 10.0 / M + ai,
                       "passes_per_step": [4, 4, 5] if arm != "rk3" else [], "nsubfb": int(M > 4),
                       "counters": {"n_retry": 0}, "steps_log": steps}
                wj(os.path.join(out, "json", "cells", arm, "%s_M%s.json" % (case, ("%.4g" % M).replace(".", "p"))), row)
    wj(os.path.join(models, "nn2_inloop", "manifest.json"),
       {"name": "nn2_inloop", "target": "exact", "loss": "weighted relative L2", "best_val": 0.1, "best_step": 200,
        "steps_run": 300, "history": [[s, 1.0 / (1 + s), (0.8 / (1 + s)) if s % 100 == 0 else None, 1e-3]
                                      for s in range(0, 301, 20)]})
    wj(os.path.join(models, "nn1", "manifest.json"), {"name": "nn1", "target": "(u* - u_R)/s", "history": []})
    wj(os.path.join(out, "json", "apriori", "apriori_nn1.json"),
       {"kind": "nn1", "cells": [{"model": "nn1", "split": sp, "case": c, "dt_dir": "x", "dt": M * h, "n": 5,
                                  "rho_median": 0.3 + 0.01 * M, "a_median": 0.9}
                                 for sp in ("val", "test") for c in ("KHr_64", "H1_64") for M in (2.0, 4.0, 8.0)]})
    wj(os.path.join(out, "json", "apriori", "apriori_nn2.json"),
       {"kind": "nn2", "cells": [{"model": "nn2_inloop", "split": "val", "case": c, "dt_dir": "x", "dt": M * h, "n": 5,
                                  "eps_median": 0.2 + 0.01 * M} for c in ("KHr_64", "TGVL_64") for M in (2.0, 4.0, 8.0)]})
    wj(os.path.join(out, "json", "apriori_phi", "apriori_phi_KHr_64.json"),
       {"rows": [{"net": "nn1", "case": "KHr_64", "dt": M * h, "rho": 0.3, "first_pass_ratio": 0.5} for M in (2.0, 4.0)] +
        [{"net": "nn2_inloop", "case": "KHr_64", "dt": M * h, "eps": 0.2, "post_pass_residual_ratio": 0.6}
         for M in (2.0, 4.0)]})
    return out, models


def run(out, models):
    r = subprocess.run([sys.executable, "-B", os.path.join(CODE, "nnj_plots.py"), "--out", out, "--models", models],
                       capture_output=True, text=True, timeout=110)
    print(r.stdout[-3000:])
    print(r.stderr[-3000:])
    assert r.returncode == 0, "nnj_plots exited %d" % r.returncode
    return r.stdout


def main():
    with tempfile.TemporaryDirectory() as td:
        out, models = fabricate(td)
        so = run(out, models)
        pngs = glob.glob(os.path.join(out, "png", "**", "*.png"), recursive=True)
        assert pngs, "no PNG written"
        for what in ("error_vs_cost", "error_vs_wall", "passes_per_step", "substep_fallbacks", "qD_by_pass", "training",
                     "apriori", "apriori_phi"):
            assert glob.glob(os.path.join(out, "png", what, "*", "*.png")), "no PNG for %s" % what
        for d, subs, files in os.walk(os.path.join(out, "png")):
            if not subs:
                assert files, "empty PNG folder %s" % d
                assert all(f.endswith(".png") for f in files), "non-PNG file in %s" % d
        caps = glob.glob(os.path.join(out, "md", "captions", "*.md"))
        assert len(caps) == len(pngs), "captions %d != PNGs %d" % (len(caps), len(pngs))
        assert "skip case H1_64" in so and "skip training" in so      # missing case and empty history are skipped, not raised
        # empty OUT: must not raise
        empty = os.path.join(td, "EMPTY")
        os.makedirs(empty)
        run(empty, os.path.join(td, "NOPE"))
        assert not os.path.exists(os.path.join(empty, "png")), "empty run created PNG folders"
        print("PASS: %d PNGs, %d captions" % (len(pngs), len(caps)))


if __name__ == "__main__":
    main()
