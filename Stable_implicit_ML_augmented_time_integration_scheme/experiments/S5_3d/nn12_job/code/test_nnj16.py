"""16^3 Taylor-Green wiring test of the NN1 + NN2 job on the REAL 3-D stack (laptop JAX venv; S5_EXPERIMENTS /
INTEGRATORS_EXPERIMENTS = a read-only copy of the ORCD experiments/ tree).  Every stage of nnj.slurm in its order, tiny:
data (2 rungs x 2 anchors) -> NN1 / NN2 (exact, Newton) training (few steps) -> in-loop records -> NN2 in-loop retrain ->
a-priori (trainer + one-Phi checks) -> eval (every arm, one rung, + RK3) -> table.  Checks: records on disk with the
right channel counts; nets complete; every arm's cell written, the net arms called their nets (n_NN > 0), the base arm
did not; the g7 counters present; table written.
    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/nn12_job/code/test_nnj16.py [--keep DIR]"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
PY = sys.executable
WIR = {"split": {"TGV16": "train"}, "data_cfl": [0.3, 0.8], "anchors": {"train": 2}, "inloop_cfl": [0.5],
       "inloop_steps": 3, "eval_m": {"TGV16": [4]}, "cend": {"TGV16": 24}, "rk3_m": {"TGV16": [1]}, "ark3_m": {"TGV16": []}}
ENV = dict(os.environ, NNJ_WIRING=json.dumps(WIR), S5_SOLVE_TOL="1e-12")


def sh(args, script="nnj.py", ok=(0,)):
    t = time.time()
    p = subprocess.run([PY, "-B", os.path.join(CODE, script) if not os.path.isabs(script) else script] + args,
                       capture_output=True, text=True, env=ENV, cwd=CODE)
    tail = "\n".join(l for l in p.stdout.splitlines() if "Warning" not in l)[-3000:]
    print("== %s %s -> %d (%.0f s)\n%s" % (script, " ".join(args[:2]), p.returncode, time.time() - t, tail[-1500:]), flush=True)
    if p.returncode not in ok:
        print(p.stderr[-4000:])
        raise AssertionError("failed: %s %s" % (script, args))
    return p


def main(keep=None):
    d = keep or tempfile.mkdtemp(prefix="nnj16_")
    out, pool = os.path.join(d, "out"), os.path.join(d, "pool")
    models = os.path.join(pool, "models")
    tr = os.path.join(SI, "ml3d", "nn12_train.py")
    sh(["data", "--out", out, "--pool", pool, "--case", "TGV16"])
    f1 = sorted(glob.glob(os.path.join(pool, "nn1", "train", "TGV16", "*", "s_*.npz")))
    f2 = sorted(glob.glob(os.path.join(pool, "nn2", "train", "TGV16", "*", "r_*.npz")))
    assert f1 and f2, "no samples / records"
    z1, z2 = np.load(f1[0]), np.load(f2[0])
    assert z1["x"].shape[0] == 37 and z1["craw"].shape == (4,) and z1["y"].shape[0] == 5, z1["x"].shape
    assert z2["x"].shape[0] == 19 and z2["craw"].shape == (5,) and z2["ws"].shape == (8,), z2["x"].shape
    assert any("y_newton" in np.load(f).files for f in f2), "no Newton-increment target written"
    print("1. data: %d NN1 samples, %d NN2 records" % (len(f1), len(f2)))
    # the trainer needs a val split: reuse the train records as val (wiring only)
    for kind in ("nn1", "nn2"):
        src = os.path.join(pool, kind, "train")
        dst = os.path.join(pool, kind, "val")
        if not os.path.exists(dst):
            import shutil
            shutil.copytree(src, dst)
    sh(["nn1", "--root", pool, "--out", os.path.join(models, "nn1"), "--steps", "6"], script=tr)
    sh(["nn2", "--root", pool, "--out", os.path.join(models, "nn2_offline_exact"), "--target", "exact", "--steps", "6"], script=tr)
    sh(["nn2", "--root", pool, "--out", os.path.join(models, "nn2_offline_newton"), "--target", "newton", "--steps", "6"], script=tr)
    for n in ("nn1", "nn2_offline_exact", "nn2_offline_newton"):
        assert json.load(open(os.path.join(models, n, "manifest.json"))).get("complete"), n
    print("2. offline nets complete")
    sh(["inloop", "--out", out, "--pool", pool, "--models", models, "--case", "TGV16"])
    fi = glob.glob(os.path.join(pool, "nn2", "inloop", "TGV16", "*", "r_*.npz"))
    assert fi, "no in-loop records"
    sh(["nn2", "--root", pool, "--out", os.path.join(models, "nn2_inloop"), "--target", "exact", "--train-splits",
        "train,inloop", "--init", os.path.join(models, "nn2_offline_exact"), "--steps", "6"], script=tr)
    print("3. in-loop: %d records, retrain complete" % len(fi))
    os.makedirs(os.path.join(out, "json", "apriori"), exist_ok=True)
    sh(["apriori", "--root", pool, "--model", os.path.join(models, "nn1"), "--kind", "nn1", "--splits", "val", "--out",
        os.path.join(out, "json", "apriori", "nn1.json")], script=tr)
    sh(["apriori", "--root", pool, "--model", os.path.join(models, "nn2_inloop"), "--kind", "nn2", "--splits", "val", "--out",
        os.path.join(out, "json", "apriori", "nn2_inloop.json")], script=tr)
    print("4. a-priori tables written")
    sh(["prices", "--out", out, "--models", models, "--case", "TGV16"], ok=(0, 1))
    sh(["eval", "--out", out, "--pool", pool, "--models", models, "--case", "TGV16", "--repeats", "1"])
    rows = {}
    for p in glob.glob(os.path.join(out, "json", "cells", "*", "TGV16_*.json")):
        r = json.load(open(p))
        rows[r["arm"]] = r
    for arm in ("base", "nn1", "nn2", "nn1nn2", "nn2newton", "nn2offline", "rk3"):
        assert arm in rows, ("missing cell", arm, sorted(rows))
        assert str(rows[arm].get("status", "")).startswith("ok"), (arm, rows[arm].get("status"), rows[arm].get("error"))
    assert rows["base"]["counters"]["n_NN"] == 0
    for arm in ("nn1", "nn2", "nn1nn2"):
        print("   %s: n_NN %s, n_net_pass %s, gate off %s, phi-first %s, err %s, passes %s" % (
            arm, rows[arm]["counters"]["n_NN"], rows[arm]["counters"]["n_net_pass"], rows[arm]["counters"]["n_gate_off"],
            rows[arm]["counters"]["n_phi_first"], rows[arm].get("err_T"), rows[arm].get("passes_per_step")))
        assert rows[arm]["counters"]["n_NN"] > 0, arm
    print("   base: err %s passes %s" % (rows["base"].get("err_T"), rows["base"].get("passes_per_step")))
    st = rows["base"]["steps_log"][0]
    assert st["attempts"] and "q_D" in st["attempts"][0]["passes"][-1], st
    print("5. eval: every arm ran; net arms called their nets")
    sh(["--out", out, "--models", models], script="nnj_table.py")
    assert os.path.exists(os.path.join(out, "md", "tables", "RESULTS.md"))
    print("6. table written:", os.path.join(out, "md", "tables", "RESULTS.md"))
    print("ALL PASS (%s)" % d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    main(a.keep)
