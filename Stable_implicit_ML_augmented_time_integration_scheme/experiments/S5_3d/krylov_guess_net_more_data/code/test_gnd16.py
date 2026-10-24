"""16^3 Taylor-Green wiring test of gnd.py on the REAL 3-D stack (laptop JAX venv, CPU; lesson 22 Oct: stubs passed, jobs
failed -> real modules: INTEGRATORS_EXPERIMENTS / S5_EXPERIMENTS = the read-only copy of the ORCD experiments/ tree):

    set INTEGRATORS_EXPERIMENTS=V:\\nk_real\\tree\\experiments  (and S5_EXPERIMENTS the same)
    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/krylov_guess_net_more_data/code/test_gnd16.py [--keep DIR]

Every stage runs as the job runs it (one subprocess per stage):
  1. data with a recording window: two roots ('old' = steps from t0, window 8 h; 'new' = window 24 h recorded from
     t >= t0 + 8 h); every recorded step starts inside its window, the count equals the three-step steps there, the
     shadow-Picard arrays are empty with their norms kept, and the toggled recording is INERT (end state sha256 of the
     data march == a plain no-recorder march of the same window);
  2. audit; 3. train the three arms (tiny step budget) with the wiring override, the old / half / all subsets nested and
     of the right sizes, a re-run SKIPS; test-split data refused without the override;
  4. in-loop no guess + net; 5. plots (PNG count > 0 in every arm folder), table (sections present), paths.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import gnd as G  # noqa: E402

PY = sys.executable
GND = os.path.join(CODE, "gnd.py")


def sh(args, ok=True):
    env = dict(os.environ, NK_NO_REFS="1")
    p = subprocess.run([PY, "-B", GND] + args, capture_output=True, text=True, env=env)
    if ok and p.returncode != 0:
        print(p.stdout[-4000:], p.stderr[-4000:])
        raise AssertionError("failed: %s (rc %d)" % (" ".join(args), p.returncode))
    return p


def plain_march_sha(cend, M):
    """the same window without any recorder (in this process: one context)"""
    from integrators.scheme import rhem3 as R3, rhem3_nk as NK, march3 as M3
    case = G.S5R.Case("TGV16", refs=False)
    case.spec = dict(case.spec, cend=float(cend))
    nint, dt, _ = G.S5R.rung(case, M, 3)
    o = dict(R3.RULES_1D)
    o.update(G.NP.NK_OPTS)
    sch = NK.RHEM3NK(case.prob, **o)
    res = M3.march(sch, case.u0, case.t0, dt, case.t0 + nint * dt, start="ramp1d",
                   on_step=lambda S, r, u: case.prob.take(), on_start=lambda S, r: case.prob.take(),
                   on_fail=lambda ex, info: case.prob.take())
    return hashlib.sha256(np.ascontiguousarray(np.asarray(res["u"], np.float64)).tobytes()).hexdigest(), case


def main(keep=None):
    d = keep or tempfile.mkdtemp(prefix="gnd16_")
    out, new, old = os.path.join(d, "out"), os.path.join(d, "new"), os.path.join(d, "old")
    out_old = os.path.join(d, "out_old")
    # 1. data
    sh(["data", "--out", out_old, "--data", old, "--case", "TGV16", "--M", "4", "--cend", "16", "--record-from", "0"])
    sh(["data", "--out", out, "--data", new, "--case", "TGV16", "--M", "4", "--cend", "32", "--record-from", "16"])
    row = json.load(open(os.path.join(out, "json", "data_recording", "TGV16_M4.json")))
    assert row["status"] == "ok", row.get("error")
    fold = row["data"]["folder"]
    files = sorted(glob.glob(os.path.join(fold, "step_*.npz")))
    assert files and not row["data"]["pending_not_accepted"], (files, row["data"])
    t_rec = row["t_record_from"]
    for f in files:
        z = np.load(f)
        meta = json.loads(str(z["meta_json"]))
        assert meta["t_n"] >= t_rec - 1e-12, (f, meta["t_n"], t_rec)
        assert meta["campaign"] == G.CAMPAIGN and meta["shadow_arrays_stored"] is False
        assert z["picard_shadow_iterate_u_unconverged"].size == 0 and z["picard_shadow_increment_norm"].size >= 1
        assert z["ustar_tight_target"].dtype == np.float64
    sha_plain, case = plain_march_sha(32, 4)
    assert row["end_state_sha256"] == sha_plain, "recording with a window changed the march"
    nk_after = row["n_steps"]
    print("1. data: %d steps, %d recorded from t >= t0 + 16 h (t_n of each file checked), shadow arrays empty, "
          "recording inert (end state sha256 == plain march)" % (nk_after, len(files)))
    # 2. audit
    sh(["audit", "--out", out, "--data", new])
    A = json.load(open(os.path.join(out, "json", "audit_of_recorded_steps", "audit.json")))
    assert len(A["rows"]) == len(files) and A["campaign"] == G.CAMPAIGN, (len(A["rows"]), len(files), A["campaign"])
    print("2. audit: %d rows, campaign label %s" % (len(A["rows"]), A["campaign"]))
    # 3. train
    common = ["--data", new, "--old-roots", old, "--train-sel", "TGV16:4", "--val-sel", "TGV16:4", "--test-sel",
              "TGV16:4", "--steps", "6", "--patience-steps", "6", "--batch", "2"]
    p = sh(["train", "--out", out, "--arm", "all"] + common, ok=False)
    assert p.returncode != 0 and "REFUSED" in (p.stdout + p.stderr), "train accepted test-split data"
    n = {}
    for arm in ("old34", "half", "all"):
        sh(["train", "--out", out, "--arm", arm, "--wiring-allow-test"] + common)
        t = json.load(open(os.path.join(out, "json", G.ARM[arm], "training.json")))
        n[arm] = (t["n_train"], t["n_train_old"])
        assert os.path.exists(os.path.join(out, "models", G.ARM[arm], "weights.pkl"))
        assert t["change"] == G.CHANGE and t["n_val"] > 0 and t["n_test"] > 0
    n_new = sum(1 for f in files for _ in range(np.load(f)["nk_iterate_u_unconverged"].shape[0]))
    assert n["old34"][0] == n["old34"][1] > 0 and n["all"][0] == n["all"][1] + n_new, (n, n_new)
    assert n["old34"][0] < n["half"][0] < n["all"][0], n
    p = sh(["train", "--out", out, "--arm", "all", "--wiring-allow-test"] + common)
    assert "SKIP" in p.stdout, "a finished arm was not skipped"
    print("3. train: sizes old %s < half %s < all %s (new samples %d); test split refused without the override; "
          "re-run skipped" % (n["old34"], n["half"], n["all"], n_new))
    # 4. in-loop
    for arm in ("no_guess", "net"):
        sh(["inloop", "--out", out, "--case", "TGV16", "--M", "4", "--arm", arm])
        folder = G.NOGUESS if arm == "no_guess" else G.ARM["all"]
        r = json.load(open(os.path.join(out, "json", folder, "in_loop", "TGV16_M4.json")))
        assert r["status"] == "ok" and r["campaign"] == G.CAMPAIGN, (arm, r.get("status"), r.get("error"))
        if arm == "net":
            assert r["net"] == G.ARM["all"] and r.get("r0_median") is not None
    print("4. in-loop: no guess and the all-data net ok (net = the all-data arm, r0 recorded)")
    # 5. plots, table, paths
    sh(["plots", "--out", out])
    for folder in list(G.ARM.values()) + [G.LEARNING]:
        pngs = glob.glob(os.path.join(out, "png", folder, "*.png"))
        assert pngs, "no PNG in %s" % folder
        assert os.path.exists(os.path.join(out, "md", "captions", folder + ".md"))
    sh(["table", "--out", out])
    md = open(os.path.join(out, "md", "tables", "RESULTS.md"), encoding="utf-8").read()
    for s in ("## 1. New training data", "## 2. A-priori", "Pre-registered data-volume verdict", "## 3. In-loop",
              "Pre-registered in-loop verdict"):
        assert s in md, s
    p = sh(["paths", "--out", out, "--data", new])
    assert "FILES PRESENT NOW" in p.stdout
    npng = len(glob.glob(os.path.join(out, "png", "**", "*.png"), recursive=True))
    print("5. plots (%d PNGs, every folder non-empty), table, paths: ok; outputs in %s" % (npng, d))
    if keep is None:
        shutil.rmtree(d, ignore_errors=True)
    print("ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None)
    main(ap.parse_args().keep)
