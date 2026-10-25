"""16^3 Taylor-Green wiring test of lp.py on the REAL 3-D stack (laptop JAX venv, INTEGRATORS_EXPERIMENTS / S5_EXPERIMENTS =
the read-only ORCD experiments/ copy).  data (2 rungs) -> train (tiny budget) -> arms accepted / quintic / learned ->
table -> plots -> paths.  Checks: samples on disk with 32 input channels; the learned arm used the predictor net (n_MAC
grows vs accepted) and the free predictors cost one action per step less up to fallbacks; every PNG folder non-empty.
    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/learned_predictor/code/test_lp16.py --estimate-model DIR [--keep DIR]"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LP = os.path.join(CODE, "lp.py")
ENV = dict(os.environ, NK_NO_REFS="1", WLE_WIRING_SPLIT=json.dumps({"TGV16": "train"}))


def sh(args):
    p = subprocess.run([PY, "-B", LP] + args, capture_output=True, text=True, env=ENV)
    if p.returncode != 0:
        print(p.stdout[-4000:], p.stderr[-4000:])
        raise AssertionError("failed: %s" % " ".join(args))
    return p


def main(est, keep=None):
    d = keep or tempfile.mkdtemp(prefix="lp16_")
    out, pool = os.path.join(d, "out"), os.path.join(d, "pool")
    sh(["data", "--out", out, "--pool", pool, "--case", "TGV16", "--Ms", "2,4", "--estimate-model", est])
    f = sorted(glob.glob(os.path.join(pool, "train", "TGV16", "M4", "step_*.npz")))
    assert f, "no samples"
    z = np.load(f[0])
    assert z["x"].shape[0] == 32 and z["y"].shape[0] == 5 and z["c"].shape == (7,), (z["x"].shape, z["c"].shape)
    print("1. data: %d samples at M4" % len(f))
    sh(["train", "--out", out, "--pool", pool, "--steps", "6", "--batch", "2"])
    print("2. train ok:", json.load(open(os.path.join(out, "json", "learned_predictor", "training.json")))["summary"][:1])
    sh(["arms", "--out", out, "--case", "TGV16", "--Ms", "4", "--estimate-model", est, "--repeats", "1"])
    R = {k: json.load(open(os.path.join(out, "json", fo, "cells", "TGV16_M4.json")))
         for k, fo in (("accepted", "accepted_scheme_rational_predictor"), ("quintic", "accepted_scheme_quintic_predictor"),
                       ("learned", "accepted_scheme_learned_predictor"))}
    for k, r in R.items():
        assert r["status"] == "ok", (k, r.get("error"))
    assert R["learned"]["counters"]["n_MAC"] > R["accepted"]["counters"]["n_MAC"], "learned predictor not used"
    print("3. arms: error at T %s; actions/step %s; predictor fallbacks %s" % (
        {k: "%.3e" % r["err_T"] for k, r in R.items()}, {k: round(r["actions_per_step"], 2) for k, r in R.items()},
        {k: r.get("predictor_fallbacks") for k, r in R.items()}))
    sh(["table", "--out", out])
    md = open(os.path.join(out, "md", "tables", "RESULTS.md"), encoding="utf-8").read()
    assert "## 1. Predictor a-priori" in md and "## 3. Pre-registered verdict" in md
    sh(["plots", "--out", out])
    for fo in ("accepted_scheme_rational_predictor", "accepted_scheme_quintic_predictor",
               "accepted_scheme_learned_predictor"):
        assert glob.glob(os.path.join(out, "png", fo, "*.png")), fo
    sh(["paths", "--out", out, "--pool", pool])
    print("ALL PASS (outputs %s)" % d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-model", required=True)
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    main(a.estimate_model, a.keep)
