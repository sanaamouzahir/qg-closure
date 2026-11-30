"""test_j4_prof.py -- laptop test of the card profile add-on (TO_LANE_024 section 3), CPU, a tiny grid (16^3):
 (1) importing j4_prof imports neither jax nor any solver module
 (2) the whole profile runs (every configuration in its own process), writes the JSON with every row: task P's call at
     batch 1 and 5; A-T0 and B (stored W x) at batch 1 and 5, B with W x computed at batch 5, items (i) (ii) (iii) (iv)
     (iv'); float32 everywhere, no float64 value in the trainer's step, one compilation per function, no solver module
     imported in any process; the ratios are formed
 (3) a finished profile is not repeated (a later segment of the job)
 (4) out of time: the configurations that cannot start are skipped and named, the JSON is still written, exit 0
 (5) the slurm line: one line, before j4_sc.py all, under timeout 600, its failure ignored
    python -B test_j4_prof.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_prof as PF  # noqa: E402


def run(out, *extra):
    cmd = [sys.executable, "-B", os.path.join(CODE, "j4_prof.py"), "--out", out, "--n", "16", "--reps", "5", "--warm", "2",
           "--item-budget", "2"] + list(extra)
    return subprocess.call(cmd, env=dict(os.environ, JAX_PLATFORMS="cpu"))


def main():
    assert "jax" not in sys.modules and PF.solver_modules() == [], PF.solver_modules()
    print("ok (1) import j4_prof: no jax, no solver module (%d modules checked by name)" % len(PF.SOLVER))
    root = tempfile.mkdtemp(prefix="j4prof_test_")
    try:
        out = os.path.join(root, "done", "prof_card.json")
        assert run(out) == 0
        r = json.load(open(out))
        assert r["complete"] and r["finished"] and not r["skipped"] and not r["failed"] and r["grid"] == 16
        keys = [c[0] for c in PF.CONFIGS]
        assert [c["config"] for c in r["configs"]] == keys and len(keys) == 7
        by = {(x["config"], x["item"]): x for x in r["rows"]}
        assert len(by) == len(r["rows"]) == 2 + 5 * 5
        for key, name, B, wx in PF.CONFIGS:
            for it in (("i",) if name is None else PF.ITEMS):
                x = by[(key, it)]
                assert x["median_s"] > 0 and x["batch"] == B and x["n"] >= 5 and x["warm"] == 2
                assert abs(x["per_record_ms"] - 1e3 * x["median_s"] / B) < 1e-9 and "peak_device_bytes" in x
        for c in r["configs"]:
            assert c["done"] and c["solver_modules_imported"] == [] and c["x64"] is True and c["grid"] == 16
            if c["training"] != "task P":
                d = c["dtypes"]
                assert d["params"] == ["float32"] and set(d["host_batch"].values()) == {"float32"}
                assert set(d["device_batch"].values()) == {"float32"} and d["float64_values_in_step_fn"] == 0
                assert c["jit_cache_entries"] == dict(i=1, ii=1, iii=1, step_fn=1), c["jit_cache_entries"]
                assert c["stored_wx"] == (c["config"].startswith("B_s0_wx")) and len(c["trainer_closures_sha256"]) == 64
                assert c["net"] == ("N2" if c["training"] == "A-T0" else "LIN+N2")
        assert by[("P_b1", "i")]["timed_by"] == "j4_taskp.med" and by[("P_b1", "i")]["dtypes"]["x"] == "float32"
        assert len(r["ratios"]) == 5
        for o in r["ratios"]:
            assert o["iii_over_i"] > 0 and o["iv_over_i"] > 0 and o["i_per_record_over_taskP_one_state"] > 0
            assert o["i_over_taskP_same_batch"] > 0
        assert r["solver_modules_imported_parent"] == [] and not [f for f in os.listdir(os.path.dirname(out)) if "part_" in f]
        a5 = [o for o in r["ratios"] if o["config"] == "A-T0_b5"][0]
        print("ok (2) the profile ran on CPU at 16^3: %d rows (task P at batch 1 and 5; A-T0, B stored W x at batch 1 and 5, "
              "B with W x computed at batch 5: (i) (ii) (iii) (iv) (iv')), float32 everywhere, 0 float64 values in step_fn, "
              "one compilation per function, no solver module in any process; A-T0 batch 5 here: (iii)/(i) %.2f, "
              "(iv)/(i) %.2f" % (len(r["rows"]), a5["iii_over_i"], a5["iv_over_i"]))
        m0 = os.path.getmtime(out)
        assert run(out) == 0 and os.path.getmtime(out) == m0
        print("ok (3) a finished profile is not repeated")
        out2 = os.path.join(root, "done2", "prof_card.json")
        assert run(out2, "--deadline", "1") == 0
        r2 = json.load(open(out2))
        assert r2["finished"] and not r2["complete"] and not r2["rows"] and [s["config"] for s in r2["skipped"]] == keys
        print("ok (4) out of time: the 7 configurations are skipped and named, the JSON is written, exit 0")
        sl = open(os.path.join(CODE, "j4_sc.slurm")).read().splitlines()
        ln = [i for i, x in enumerate(sl) if "j4_prof.py" in x]
        al = [i for i, x in enumerate(sl) if "j4_sc.py all" in x and not x.startswith("#")]
        assert len(ln) == 1 and len(al) == 1 and ln[0] < al[0]
        x = sl[ln[0]]
        assert x.startswith("timeout -k 15 600 $PY -B $T/j4_prof.py --out $H/done/prof_card.json ") and "|| echo" in x
        assert "exit" not in x and not x.rstrip().endswith(chr(92))
        print("ok (5) the slurm line: one line before `j4_sc.py all`, timeout 600 s, failure logged and ignored")
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
