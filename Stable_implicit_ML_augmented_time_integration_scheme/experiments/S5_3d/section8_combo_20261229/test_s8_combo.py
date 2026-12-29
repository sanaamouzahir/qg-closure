"""test_s8_combo.py -- unit tests of the combo driver (s8_combo.py) on a fake entry: list parsing, AFTER, GATE (a failed
gate skips its dependants), give-up after 2 failures, resume (done tasks skipped), price tasks' start / end folders,
PCOPY, the budget append, the switch (off = refused), the grid list generator (GRID_ON) and its size.  CPU only, no JAX.
    python -B test_s8_combo.py"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = r'''import json, os, sys
a = sys.argv[1:]
cmd = a[0]
kv = dict(zip(a[1::2], a[2::2]))
out = kv.get("--out")
os.makedirs(out, exist_ok=True)
cnt = os.path.join(out, "calls.txt")
n = (int(open(cnt).read()) if os.path.exists(cnt) else 0) + 1
open(cnt, "w").write(str(n))
if cmd == "ok":
    json.dump({"ok": True, "env_fp": os.environ.get("S8_PRICE_FPAIR"), "frac": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
               "omp": os.environ.get("OMP_NUM_THREADS"), "x": os.environ.get("XTEST")}, open(os.path.join(out, kv.get("--file", "end.json")), "w"))
elif cmd == "gatefail":
    json.dump({"ok": False}, open(os.path.join(out, "test.json"), "w"))
elif cmd == "crash":
    sys.exit(3)
elif cmd == "ladder":
    os.makedirs(os.path.join(out, "ladders"), exist_ok=True)
    json.dump({"rungs": [{"courant": 0.32, "budget_rejections": 2}, {"courant": 0.64, "budget_rejections": 0}]},
              open(os.path.join(out, "ladders", kv["--name"] + ".json"), "w"))
'''


def run(root, code, *args, on=True):
    env = dict(os.environ, S5_CODE_ROOT=code, S8_COMBO="on" if on else "off", S8_DEADLINE="0")
    env.pop("SLURM_JOB_ID", None)
    return subprocess.run([sys.executable, "-B", os.path.join(HERE, "s8_combo.py")] + list(args) + ["--root", root],
                          env=env, capture_output=True, text=True)


def test_driver_full():
    with tempfile.TemporaryDirectory() as td:
        code, root = os.path.join(td, "code"), os.path.join(td, "root")
        os.makedirs(code)
        os.makedirs(os.path.join(root, "tasks"))
        with open(os.path.join(code, "fake.py"), "w") as fh:
            fh.write(FAKE)
        L = ["#@ ROOT camp", "#@ ENV S8_PRICE_FPAIR=1 XTEST={ROOT}/x",
             "pr OUT=prices DONE=p.json PHASE=price PCOPY=plan.json EST=1 fake.py ok --out {OUT} --file p.json",
             "g_ok OUT=tests/a DONE=test.json PHASE=alone GATE=1 EST=1 fake.py ok --out {OUT} --file test.json",
             "g_bad OUT=tests/b DONE=test.json PHASE=alone GATE=1 EST=1 fake.py gatefail --out {OUT}",
             "t1 OUT=r/t1 AFTER=g_ok EST=1 fake.py ok --out {OUT}",
             "t2 OUT=r/t2 AFTER=g_bad EST=1 fake.py ok --out {OUT}",
             "t3 OUT=r/t3 AFTER=t2 EST=1 fake.py ok --out {OUT}",
             "t4 OUT=r/t4 EST=1 fake.py crash --out {OUT}",
             "t5 OUT=r/t5 AFTER=t4 EST=1 fake.py ok --out {OUT}",
             "lad OUT=ladders DONE=Lx.json EST=10 fake.py ladder --name Lx --budget 19 --rungs B12 --out {ROOT}"]
        with open(os.path.join(root, "tasks", "tasks_20_camp.txt"), "w") as fh:
            fh.write("\n".join(L) + "\n")
        os.makedirs(os.path.join(root, "camp"))
        with open(os.path.join(root, "camp", "plan.json"), "w") as fh:
            fh.write("{}")
        r = run(root, code, "pool", on=False)
        assert r.returncode != 0 and "refused" in (r.stdout + r.stderr), r.stdout + r.stderr
        r = run(root, code, "price0", "--set", "start")
        assert r.returncode == 0, (r.stdout, r.stderr)
        c = os.path.join(root, "camp")
        p = json.load(open(os.path.join(c, "prices", "p.json")))
        assert p["env_fp"] == "1" and p["omp"] == "1" and p["frac"] == "0.500" and p["x"] == c + "/x", p
        r = run(root, code, "pool", "--width", "2")
        assert r.returncode == 4, (r.returncode, r.stdout, r.stderr)   # t4 crashed once: left
        assert os.path.isfile(os.path.join(c, "r", "t1", "end.json"))
        assert not os.path.exists(os.path.join(c, "r", "t2")) and not os.path.exists(os.path.join(c, "r", "t3"))
        e = json.load(open(os.path.join(c, "r", "t1", "end.json")))
        assert e["frac"] == "0.040", e
        assert os.path.isfile(os.path.join(c, "r", "t1", "combo_stamp.json"))
        s = json.load(open(os.path.join(c, "r", "t1", "combo_stamp.json")))
        assert s["wall_shared"] == 1
        r = run(root, code, "pool", "--width", "2")                    # 2nd failure of t4: given up, t5 dep-skipped
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert open(os.path.join(c, "r", "t4", "calls.txt")).read() == "2"
        assert not os.path.exists(os.path.join(c, "r", "t5"))
        d = [json.load(open(os.path.join(root, "done", f))) for f in sorted(os.listdir(os.path.join(root, "done")))
             if f.startswith("pool_")][-1]
        assert d["given_up"] == ["camp:t4"] and set(d["dep_skipped"]) >= {"camp:t2", "camp:t3", "camp:t5"}, d
        n1 = open(os.path.join(c, "r", "t1", "calls.txt")).read()
        run(root, code, "pool", "--width", "2")                         # resume: done tasks skipped
        assert open(os.path.join(c, "r", "t1", "calls.txt")).read() == n1
        r = run(root, code, "price0", "--set", "end")
        assert r.returncode == 0, (r.stdout, r.stderr)
        pe = os.path.join(root, "prices_end", "camp")
        assert os.path.isfile(os.path.join(pe, "prices", "p.json")) and os.path.isfile(os.path.join(pe, "plan.json"))
        assert open(os.path.join(c, "prices", "calls.txt")).read() == "1"
        assert not os.path.exists(os.path.join(pe, "tests"))           # alone tasks are start-only
        r = run(root, code, "budget")
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert not os.path.exists(os.path.join(root, "tasks", "tasks_95_budget.txt"))       # no grid-ladder task here
        r = run(root, code, "count")
        assert r.returncode == 0 and int(r.stdout.strip()) >= 5, r.stdout
    print("ok test_driver_full (price start/end + PCOPY, gate skip, give-up, dep skip, resume, stamps, budget, count)")


def test_budget_grid():
    with tempfile.TemporaryDirectory() as td:
        code, root = os.path.join(td, "code"), os.path.join(td, "root")
        os.makedirs(code)
        os.makedirs(os.path.join(root, "tasks"))
        with open(os.path.join(code, "fake.py"), "w") as fh:
            fh.write(FAKE.replace('elif cmd == "ladder":', 'elif cmd in ("ladder", "grid-ladder"):'))
        L = ["#@ ROOT g", "#@ ENV S8_CHEAP=on",
             "G1_K2_x OUT=ladders DONE=G1_K2_x.json EST=100 fake.py grid-ladder --name G1_K2_x --case K2 --budget 19 "
             "--rungs B12 --out {ROOT}"]
        with open(os.path.join(root, "tasks", "tasks_20_gridK2K1.txt"), "w") as fh:
            fh.write("\n".join(L) + "\n")
        assert run(root, code, "pool", "--width", "1").returncode == 0
        assert run(root, code, "budget").returncode == 0
        b = open(os.path.join(root, "tasks", "tasks_95_budget.txt")).read().splitlines()
        lines = [x for x in b if x and not x.startswith("#")]
        assert len(lines) == 2 and all("grid-run" in x and "--rungs C0.32" in x for x in lines), b
        assert run(root, code, "budget").returncode == 0
        assert open(os.path.join(root, "tasks", "tasks_95_budget.txt")).read().splitlines() == b        # idempotent
        assert any("--budget 40" in x for x in lines) and any("--budget 80" in x for x in lines)
        assert "#@ ROOT" in b[1] and "#@ ENV S8_CHEAP=on" in b[2], b
    print("ok test_budget_grid (B = 40 / 80 reruns of the rung with a budget rejection only)")


def test_grid_lists():
    sys.path.insert(0, HERE)
    import s8_combo_grid as GR
    with tempfile.TemporaryDirectory() as td:
        os.environ["S8_COMBO_DROP_D"] = "0.01"
        GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"))
        fs = sorted(os.listdir(os.path.join(td, "tasks")))
        assert fs == ["tasks_70_phaseB.txt"], fs                     # no GRID_ON: grid lists not written
        pb = open(os.path.join(td, "tasks", "tasks_70_phaseB.txt")).read()
        assert "D0.01" not in pb and "--D 0.01" not in pb
        assert "B1_R2_" not in pb and "B1_R3a_" not in pb and "B1_R3b_D2_C0.16" in pb and "B2_R3a_D2_M0.05" in pb
        with open(os.path.join(td, "GRID_ON"), "w") as fh:
            fh.write("20 30\n")
        GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"))
        fs = sorted(os.listdir(os.path.join(td, "tasks")))
        assert fs == ["tasks_15_gridprep.txt", "tasks_20_gridK2K1.txt", "tasks_30_gridK4K3.txt", "tasks_70_phaseB.txt"], fs
        g = open(os.path.join(td, "tasks", "tasks_20_gridK2K1.txt")).read().splitlines()
        lad = [x for x in g if x and not x.startswith("#")]
        assert len(lad) == 2 * 2 * (5 * 3 + 6), len(lad)              # K2, K1 x Lref, LD x (5 members x rules + comparators)
        assert lad[0].split()[0].startswith("G1_K2_HERM31_Lref_RL")
        assert "AFTER=gridprep:test_spec;gridprep:test_partA;gridprep:test_rl_coef" in lad[0]
    G = GR.grid()
    cnt = {}
    for x in G:
        cnt[x["block"]] = cnt.get(x["block"], 0) + 1
    assert cnt == {"G1": 120, "G2": 48, "G3": 120, "G4": 60, "G5": 57, "G6": 5}, cnt
    assert not any(x["block"] == "G5" and x["scheme"] == "HERM31" and x["rules"] == "RL" and x["case"] != "K4" for x in G)
    assert not any(x["scheme"] == "ETDRK4" and x["lin"] in ("Llock", "Lfrozen") for x in G)
    assert GR.rungs("K4", "S3") == GR.rungs("K2", "S3")
    assert [c for c, _ in GR.rungs("K3", "B12")] == [0.16, 0.32, 0.45]
    print("ok test_grid_lists (GRID_ON gating, Phase B leftovers, D = 0.01 dropped, block counts, exclusions, rungs)")


if __name__ == "__main__":
    test_driver_full()
    test_budget_grid()
    test_grid_lists()
    print("test_s8_combo: all ok")
