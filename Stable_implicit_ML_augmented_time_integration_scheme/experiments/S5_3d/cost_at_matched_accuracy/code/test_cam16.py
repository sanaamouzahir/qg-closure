"""16^3 Taylor-Green wiring test of cam.py on the REAL 3-D stack (laptop JAX venv; INTEGRATORS_EXPERIMENTS / S5_EXPERIMENTS =
the read-only ORCD experiments/ copy).  Needs a learned estimate: --estimate-model DIR (e.g. the one test_wle16 trained).
One `case` process runs production / best (warm + learned estimate) / RK3 / ARK3 cells for TGV16; then table, plots,
paths.  Checks: every cell ok with an error at T; the best arm used the net (n_MAC > 0); a re-run skips; table section 2
present; one PNG.
    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/cost_at_matched_accuracy/code/test_cam16.py --estimate-model DIR"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

CODE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CAM = os.path.join(CODE, "cam.py")
ENV = dict(os.environ, NK_NO_REFS="1", WLE_WIRING_SPLIT=json.dumps({"TGV16": "train"}))


def sh(args):
    p = subprocess.run([PY, "-B", CAM] + args, capture_output=True, text=True, env=ENV)
    if p.returncode != 0:
        print(p.stdout[-4000:], p.stderr[-4000:])
        raise AssertionError("failed: %s" % " ".join(args))
    return p


def main(est, keep=None):
    out = os.path.join(keep or tempfile.mkdtemp(prefix="cam16_"), "out")
    plan = "production:2,4;best:2,4;rk3:1,2;ark3:4"
    sh(["case", "--out", out, "--case", "TGV16", "--plan", plan, "--repeats", "1", "--estimate-model", est])
    for f, ms in (("three_step_scheme_production", ("2", "4")), ("best_ml_augmented_three_step_scheme", ("2", "4")),
                  ("rk3_comparator", ("1", "2")), ("ark3_comparator", ("4",))):
        for m in ms:
            d = json.load(open(os.path.join(out, "json", f, "cells", "TGV16_M%s.json" % m)))
            assert d["status"].startswith("ok") and d.get("err_T"), (f, m, d.get("status"), d.get("error"))
            if f.startswith("best"):
                assert d["counters"]["n_MAC"] > 0, "best arm did not use the learned estimate"
    p = sh(["case", "--out", out, "--case", "TGV16", "--plan", plan, "--repeats", "1", "--estimate-model", est])
    assert p.stdout.count("SKIP") == 7, p.stdout[-2000:]
    sh(["table", "--out", out])
    md = open(os.path.join(out, "md", "tables", "RESULTS.md"), encoding="utf-8").read()
    assert "## 2. Cost to reach the error of RK3" in md and "| TGV16 |" in md
    sh(["plots", "--out", out])
    assert glob.glob(os.path.join(out, "png", "cost_against_accuracy_all_methods", "*.png"))
    sh(["paths", "--out", out])
    print(md[md.index("## 2."):][:1500])
    print("ALL PASS (outputs %s)" % out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-model", required=True)
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    main(a.estimate_model, a.keep)
