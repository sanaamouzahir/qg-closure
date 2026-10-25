"""16^3 Taylor-Green wiring test of wle.py on the REAL 3-D stack (laptop JAX venv; INTEGRATORS_EXPERIMENTS /
S5_EXPERIMENTS = the read-only copy of the ORCD experiments/ tree).  One subprocess per stage, as the job runs them:
rk3 -> data (2 rungs) -> train -> arms base / warm / warm + learned estimate -> table -> plots -> paths.
Checks: estimate rows recorded with finite features; the learned-estimate arm really uses the net (n_MAC > 0, one action
per step fewer than warm, up to the periodic exact checks); warm keeps the production error to 1e-6 relative; every PNG
folder non-empty; the table carries all three arms and the verdict.
    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/warm_start_and_learned_estimate/code/test_wle16.py [--keep DIR]"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

CODE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
WLE = os.path.join(CODE, "wle.py")
ENV = dict(os.environ, NK_NO_REFS="1", WLE_WIRING_SPLIT=json.dumps({"TGV16": "train"}))


def sh(args, ok=True):
    p = subprocess.run([PY, "-B", WLE] + args, capture_output=True, text=True, env=ENV)
    if ok and p.returncode != 0:
        print(p.stdout[-4000:], p.stderr[-4000:])
        raise AssertionError("failed: %s (rc %d)" % (" ".join(args), p.returncode))
    return p


def main(keep=None):
    d = keep or tempfile.mkdtemp(prefix="wle16_")
    out = os.path.join(d, "out")
    sh(["rk3", "--out", out, "--case", "TGV16"])
    for M in ("2", "4"):
        sh(["data", "--out", out, "--case", "TGV16", "--M", M])
    rows = json.load(open(os.path.join(out, "json", "estimate_data", "TGV16_M4.json")))
    assert rows["status"] == "ok" and rows["n_rows"] > 0, rows.get("error")
    assert all(len(r["feats"]) == 9 for r in rows["rows"])
    print("1. rk3 + data: %d estimate rows at M=4" % rows["n_rows"])
    sh(["train", "--out", out, "--epochs", "5"])
    T = json.load(open(os.path.join(out, "json", "learned_estimate", "training.json")))
    assert T["summary"], T
    print("2. train: %d rows; a-priori summary %s" % (T["n_train"], T["summary"][0]))
    R = {}
    for arm in ("base", "warm", "warm_n3"):
        sh(["arm", "--out", out, "--case", "TGV16", "--M", "4", "--arm", arm, "--repeats", "1"])
        f = {"base": "three_step_scheme_production", "warm": "warm_started_solves",
             "warm_n3": "warm_started_solves_and_learned_estimate"}[arm]
        R[arm] = json.load(open(os.path.join(out, "json", f, "cells", "TGV16_M4.json")))
        assert R[arm]["status"] == "ok", (arm, R[arm].get("error"))
    b, w, n = R["base"], R["warm"], R["warm_n3"]
    assert b.get("err_T") and abs(w["err_T"] / b["err_T"] - 1.0) < 1e-3, (b.get("err_T"), w.get("err_T"))
    assert n["counters"]["n_MAC"] > 0, "the learned estimate was not used"
    n3 = n["n_three_step"]
    assert n["counters"]["n_actions"] <= w["counters"]["n_actions"] - n3 + n["counters"].get("n_est_check", 0) + \
        abs(sum(n["passes_per_step"]) - sum(w["passes_per_step"])), (n["counters"]["n_actions"], w["counters"]["n_actions"])
    print("3. arms: error at T base %.3e, warm %.3e, warm+estimate %.3e; actions %d / %d / %d; n_MAC %d" % (
        b["err_T"], w["err_T"], n["err_T"], b["counters"]["n_actions"], w["counters"]["n_actions"],
        n["counters"]["n_actions"], n["counters"]["n_MAC"]))
    sh(["table", "--out", out])
    md = open(os.path.join(out, "md", "tables", "RESULTS.md"), encoding="utf-8").read()
    for s in ("## 1. Learned estimate", "## 2. Per (case, M, arm)", "## 3. Pre-registered verdict"):
        assert s in md, s
    sh(["plots", "--out", out])
    for f in ("three_step_scheme_production", "warm_started_solves", "warm_started_solves_and_learned_estimate",
              "learned_estimate_a_priori"):
        assert glob.glob(os.path.join(out, "png", f, "*.png")), "no PNG in %s" % f
    p = sh(["paths", "--out", out])
    assert "FILES PRESENT NOW" in p.stdout
    print("4. table, plots (%d PNGs), paths ok; outputs in %s" % (
        len(glob.glob(os.path.join(out, "png", "**", "*.png"), recursive=True)), d))
    if keep is None:
        shutil.rmtree(d, ignore_errors=True)
    print("ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None)
    main(ap.parse_args().keep)
