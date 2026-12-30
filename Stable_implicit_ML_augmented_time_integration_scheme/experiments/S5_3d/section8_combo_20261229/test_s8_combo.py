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
        GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"), provided=set())
        fs = sorted(os.listdir(os.path.join(td, "tasks")))
        assert fs == ["tasks_70_phaseB.txt"], fs                     # no GRID_ON: grid lists not written
        pb = open(os.path.join(td, "tasks", "tasks_70_phaseB.txt")).read()
        assert "D0.01" not in pb and "--D 0.01" not in pb
        assert "B1_R2_" not in pb and "B1_R3a_" not in pb and "B1_R3b_D2_C0.16" in pb and "B2_R3a_D2_M0.05" in pb
        with open(os.path.join(td, "GRID_ON"), "w") as fh:
            fh.write("20 30\n")
        GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"), provided=set())
        fs = sorted(os.listdir(os.path.join(td, "tasks")))
        assert fs == ["tasks_15_gridprep.txt", "tasks_20_gridK2K1.txt", "tasks_30_gridK4K3.txt", "tasks_70_phaseB.txt"], fs
        g = open(os.path.join(td, "tasks", "tasks_20_gridK2K1.txt")).read().splitlines()
        lad = [x for x in g if x and not x.startswith("#")]
        assert len(lad) == 2 * 2 * (5 * 3 + 6), len(lad)              # K2, K1 x Lref, LD x (5 members x rules + comparators)
        assert lad[0].split()[0].startswith("G1_K2_HERM31_Lref_RL")
        assert "AFTER=gridprep:test_spec;gridprep:test_partA;gridprep:test_rl_coef" in lad[0]
    import s8_combo as SC                                           # merged tree: the lanes' lists in the code folder
    with tempfile.TemporaryDirectory() as td:
        GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"))
        assert not any(t["nn"] <= 60 for t in SC.load_all(td))      # no GRID_ON: no grid task at all (code lists gated)
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "GRID_ON"), "w") as fh:
            fh.write("15 20 30 40 50 60\n")
        GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"))
        fs = sorted(os.listdir(os.path.join(td, "tasks")))
        assert fs == ["tasks_15_gridprep.txt", "tasks_70_phaseB.txt"], fs
        gp = [x.split()[0] for x in open(os.path.join(td, "tasks", "tasks_15_gridprep.txt")) if x.strip() and x[0] != "#"]
        assert gp == ["case_K4", "ref_K4_h", "ref_K4_h2"], gp       # price + gates come from the lanes' herm-tests list
        ts = SC.load_all(td)                                         # every AFTER resolves, no duplicate id
        k4 = [t for t in ts if t["nn"] in (30, 40, 50, 60) and "--case" in t["args"] and
              t["args"][t["args"].index("--case") + 1] == "K4"]
        assert k4 and all("gridprep:case_K4" in t["after"] for t in k4), len(k4)
        roots = set(os.path.normpath(t["croot"]) for t in ts if 15 <= t["nn"] <= 60)
        assert roots == {os.path.normpath(os.path.join(td, "grid"))}, roots   # one grid root: cases, refs, tests shared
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


def test_work_tables():
    """SPEC_5 1: C(eps) = cheapest ok run with err <= eps among FINITE C (L016), ratios to the best on the same linear
    part and overall, every run kept, HERM no-fallback Courant; C_combo from recost.csv only"""
    import csv
    sys.path.insert(0, HERE)
    import s8_combo_work as W
    with tempfile.TemporaryDirectory() as td:
        sc = os.path.join(td, "S3", "report", "runs.csv")
        os.makedirs(os.path.dirname(sc))
        cols = ("id", "D", "part", "method", "courant", "courant_actual", "N", "dt", "status", "err_l2", "C", "C_start",
                "mean_iter_per_step", "q_full_median", "q_full_max", "steps_halved", "full_steps_kept")
        R = [("h0", 2, "lambda0+mu", "HERM31", 0.6, 0.6, 10, 0.1, "ok", 5e-8, 100, 1, 8, 0.7, 1.2, 9, 0),
             ("h1", 2, "lambda0+mu", "HERM31", 0.3, 0.3, 20, 0.05, "ok", 5e-9, 150, 1, 4, 0.4, 0.5, 0, 20),
             ("h2", 2, "lambda0+mu", "HERM31", 0.15, 0.15, 40, 0.025, "ok", 5e-11, 260, 1, 2, 0.2, 0.3, 0, 40),
             ("s0", 2, "lambda0+mu", "SBDF4", 0.3, 0.3, 20, 0.05, "ok", 2e-9, 50, 1, "", "", "", "", ""),
             ("s1", 2, "lambda0+mu", "SBDF4", 0.15, 0.15, 40, 0.025, "ok", 1e-11, "nan", 1, "", "", "", "", ""),
             ("a0", 2, "lambda0", "ARK4", 0.3, 0.3, 20, 0.05, "ok", 3e-9, 25, 1, "", "", "", "", ""),
             ("x0", 2, "lambda0", "ARK5", 0.3, 0.3, 20, 0.05, "not_run_failed_verification", "", "", "", "", "", "", "",
              "")]
        with open(sc, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(R)
        rp = os.path.join(td, "recost.csv")
        with open(rp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(("block", "path", "C_runner", "C_combo", "unpriced"))
            for r in R:
                w.writerow(("S3", "%s#%s" % (sc, r[0]), r[10], r[10], ""))
        W.build(td, stages=[("3", sc)], recost=rp, dest=os.path.join(td, "work"))
        M = {(m["lin"], m["scheme"], float(m["eps"])): m for m in csv.DictReader(open(os.path.join(td, "work",
                                                                                                    "work_matched.csv")))}
        h8 = M[("Llock", "HERM31", 1e-8)]
        assert float(h8["C"]) == 150 and h8["how"] == "cheapest_below", h8
        assert abs(float(h8["ratio_same_lin"]) - 3.0) < 1e-12 and h8["best_same_lin"].startswith("SBDF4"), h8
        assert abs(float(h8["ratio_all"]) - 6.0) < 1e-12 and "ARK4" in h8["best_all"], h8
        lo = 150 * (0.5 * 100 / 150 * 2) ** 0      # C_loglog between (5e-9, 150) and (5e-8, 100) at 1e-8
        assert abs(float(h8["C_loglog"]) - 150 * (100 / 150) ** (math_log(2) / math_log(10))) < 1e-9 * lo, h8
        s10 = M[("Llock", "SBDF4", 1e-10)]
        assert s10["C"] == "" and "not f-paired" in s10["why"], s10           # the only run below 1e-10 has C = nan
        assert M[("Llock_l0", "ARK5", 1e-6)]["C"] == "" and "not_run_failed_verification" in \
            M[("Llock_l0", "ARK5", 1e-6)]["why"]
        H = list(csv.DictReader(open(os.path.join(td, "work", "work_herm.csv"))))
        assert len(H) == 1 and float(H[0]["courant_max_no_fallback"]) == 0.3 and \
            float(H[0]["courant_min_with_fallback"]) == 0.6, H
        runs = list(csv.DictReader(open(os.path.join(td, "work", "work_runs.csv"))))
        assert len(runs) == len(R)                                            # every run kept, losers included
    print("ok test_work_tables (cheapest-below C, finite-only, ratios same-L / overall, log-log, HERM limits)")


def test_qfix_measure():
    """s8_qfix.measure on an affine map Phi(u) = A u + b with a known spectral radius: q_pow -> rho (0.6 and 1.3, a
    rotation pair so the dominant mode is oscillatory); q_spec -> rho while above the floor; base = fixed point for
    rho < 1, the fallback for rho > 1"""
    import numpy as np
    sys.path.insert(0, HERE)
    import s8_qfix as Q
    rng = np.random.default_rng(3)
    n = 40
    for rho in (0.6, 1.3):
        Qm, _ = np.linalg.qr(rng.standard_normal((n, n)))
        D = np.diag(np.r_[np.zeros(2), 0.3 * rng.random(n - 2)])
        D[0, 0], D[0, 1], D[1, 0], D[1, 1] = 0.0, rho, -rho, 0.0     # eigenvalues +- i rho
        A = Qm @ D @ Qm.T
        b = rng.standard_normal(n)
        ufix = np.linalg.solve(np.eye(n) - A, b)
        Phi = lambda u, A=A, b=b: A @ u + b                           # noqa: E731
        res = Q.measure(Phi, ufix + 1e-3, lambda v: float(np.linalg.norm(v)), lambda: ufix.copy())
        assert abs(res["q_pow"] - rho) < 1e-6 * rho, (rho, res["q_pow"])
        if rho < 1:
            assert res["base"] == "fixed_point" and abs(res["step_q_median"] - rho) < 0.2, res["step_q_median"]
            assert res["n_floor_last30"] > 0 and res["roundoff_flag"]  # 1e-6 x 0.6^60: the literal ratios reach round-off
        else:
            assert res["base"] == "fallback"
            assert abs(res["q_spec"] - rho) < 1e-6 * rho, res["q_spec"]
            assert res["n_plateau_last30"] == 0 and not res["roundoff_flag"]   # a growing mode: never a plateau
    for rho in (0.6, 0.97):                                           # a noisy map: plateau above the eps floor
        Qm, _ = np.linalg.qr(rng.standard_normal((n, n)))
        D = np.diag(np.r_[np.zeros(2), 0.3 * rng.random(n - 2)])
        D[0, 0], D[0, 1], D[1, 0], D[1, 1] = 0.0, rho, -rho, 0.0
        A = Qm @ D @ Qm.T
        b = rng.standard_normal(n)
        ufix = np.linalg.solve(np.eye(n) - A, b)
        nz = np.random.default_rng(11)
        Phi = lambda u, A=A, b=b, nz=nz: A @ u + b + 1e-11 * nz.standard_normal(n)   # noqa: E731
        res = Q.measure(Phi, ufix + 1e-3, lambda v: float(np.linalg.norm(v)), lambda: ufix.copy())
        assert abs(res["q_pow"] - rho) < 1e-2, (rho, res["q_pow"])
        if rho == 0.6:                                                # 1e-6 |u| x 0.6^k hits 1e-11 noise by k ~ 15
            assert res["n_floor_last30"] == 0 and res["n_plateau_last30"] == 30, res["n_plateau_last30"]
            assert res["q_spec_clean"] is None and res["roundoff_flag"] and abs(res["q_spec"] - 1) < 0.05
        else:                                                         # a real slow rate near 1: never a plateau
            assert res["n_plateau_last30"] == 0 and abs(res["q_spec"] - rho) < 0.02, res["q_spec"]
    print("ok test_qfix_measure (q_pow = rho to 1e-6 for rho 0.6 and 1.3; floor flagged; fallback base above 1; "
          "noise plateau flagged at rho 0.6, not at the real slow rate 0.97)")


def test_g7_lists_recost_work():
    """SPEC_8 1 (G7, group 65): the code list is read only when 65 is in GRID_ON; its runs (lin Llock_l0) are re-priced
    with the Stage 3 L_lambda0 set; the work table puts them beside the Stage 3 L_lambda0 comparators under Llock_l0"""
    import csv
    import json
    sys.path.insert(0, HERE)
    import s8_combo as SC
    import s8_combo_grid as GR
    import s8_combo_work as W
    wl = lambda td: GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"))    # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        wl(td)
        assert not any(t["nn"] == 65 for t in SC.load_all(td))      # no GRID_ON: group 65 off
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "GRID_ON"), "w") as fh:
            fh.write("15 20 30 40 50 60\n")
        wl(td)
        assert not any(t["nn"] == 65 for t in SC.load_all(td))      # every other group on: 65 still off
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "GRID_ON"), "w") as fh:
            fh.write("15 20 30 40 50 60 65\n")
        wl(td)
        g7 = [t for t in SC.load_all(td) if t["nn"] == 65]
        lad = [t for t in g7 if "grid-ladder" in t["args"]]
        assert len(lad) == 36 and len(g7) == 36, (len(lad), len(g7))       # 30 Dec: the gates are group 66
        assert all(set(t["after"]) >= {"g7gates:test_g7_pf", "g7gates:test_g7_a4"} for t in lad)
        assert all(t["args"][t["args"].index("--lin") + 1] == "Llock_l0" for t in lad)
    with tempfile.TemporaryDirectory() as td:
        og = os.path.join(td, "grid")
        rd = os.path.join(og, "runs", "G7_K2_HERM44_Llock_l0_RL_t3em10_C0.028")
        os.makedirs(rd)
        os.makedirs(os.path.join(og, "ladders"))
        json.dump(dict(status="ok", lin="Llock_l0", case="K2", scheme="HERM44", rules="RL", courant=0.028, N=639,
                       dt=0.01, eps_T=5e-9, ledger={"pass|f": 10, "pass|solve_r": 5}, counters=dict(fell_back=0)),
                  open(os.path.join(rd, "end.json"), "w"))
        json.dump(dict(name="G7_K2_HERM44_Llock_l0_RL_t3em10", case="K2", scheme="HERM44", lin="Llock_l0", rules="RL"),
                  open(os.path.join(og, "ladders", "G7_K2_HERM44_Llock_l0_RL_t3em10.json"), "w"))
        os.makedirs(os.path.join(td, "prices"))
        json.dump({"sets": {"reprice:S3_L0_D10": {"prices_shared_cf": {"f": 1.0, "solve_r": 2.0}},
                            "reprice:S3_L0mu_D10": {"prices_shared_cf": {"f": 1.0, "solve_r": 4.0}}}},
                  open(os.path.join(td, "prices", "combo_prices.json"), "w"))
        sc = os.path.join(td, "S3", "report", "runs.csv")
        os.makedirs(os.path.dirname(sc))
        cols = ("id", "D", "part", "method", "courant", "courant_actual", "N", "dt", "status", "err_l2", "C", "C_start",
                "counts_json")
        cj = json.dumps({"pass|f": 10})
        R = [("%s%d" % (m, i), 10, "lambda0", m, c, c, 20, 0.05, "ok", e, 0, 1, cj)
             for i, (m, c, e) in enumerate((("SBDF4", 0.3, 5e-9), ("SBDF5", 0.3, 4e-9), ("AdamsPade5_i", 0.3, 3e-9),
                                            ("ARK4", 0.3, 6e-9)))]
        with open(sc, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(R)
        env0 = {k: os.environ.get(k) for k in ("OUTG", "OUTB", "S8_COMBO_STAGE_CSV")}
        os.environ.update(OUTG=og, OUTB=os.path.join(td, "nob"), S8_COMBO_STAGE_CSV="3=%s" % sc)
        try:
            class A:
                root = td
            SC.cmd_recost(A())
        finally:
            for k, v in env0.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        rc = list(csv.DictReader(open(os.path.join(td, "recost", "recost.csv"))))
        g = [r for r in rc if r["block"] == "grid"]
        assert len(g) == 1 and abs(float(g[0]["C_combo"]) - 20.0) < 1e-12, g      # L_lambda0 set (L0mu would give 30)
        assert sum(r["block"] == "S3" for r in rc) == 4
        W.build(td, grid=og, stages=[("3", sc)], recost=os.path.join(td, "recost", "recost.csv"),
                dest=os.path.join(td, "work"))
        M = [m for m in csv.DictReader(open(os.path.join(td, "work", "work_matched.csv")))
             if m["lin"] == "Llock_l0" and float(m["eps"]) == 1e-8 and m["case"] == "K2"]
        sch = sorted(m["scheme"] for m in M)
        assert sch == ["ARK4", "AdamsPade5_i", "HERM44", "SBDF4", "SBDF5"], sch
        h = [m for m in M if m["scheme"] == "HERM44"][0]
        assert abs(float(h["C"]) - 20.0) < 1e-12 and abs(float(h["ratio_same_lin"]) - 2.0) < 1e-12, h
    print("ok test_g7_lists_recost_work (group 65 gated by GRID_ON, Llock_l0 re-priced on the Stage 3 L_lambda0 set, "
          "beside the Stage 3 L_lambda0 comparators)")


G66 = ("g7gates:test_g7_pf", "g7gates:test_g7_a4", "g7gates:test_g7_lref_a3", "g7gates:test_g7_locked_pair",
       "g7gates:test_g7_h31_preoff")


def test_orcdtests_groups():
    """30 Dec (laptop tests -> cluster): groups 66 (G7 gates) and 67 (q measurement).  (1) the real code lists: OFF by
    default and with the current GRID_ON (15 20 30 40 50 60); 66 loads with 65 (else the 65 AFTERs would stop the
    segment) or alone; every 65 ladder is AFTER all five 66 gates; 67 loads only when listed and has no AFTER on 65 / 66
    (K4 points after gridprep:case_K4 only); the committed 67 list = the generator; (2) the driver on a fake entry with the
    real dependency structure: one failed 66 gate -> every 65 ladder dep-skipped (recorded), 67 runs; a 66 gate that
    crashes twice -> given up -> ladders skipped; all gates ok -> the ladders run"""
    sys.path.insert(0, HERE)
    import s8_combo as SC
    import s8_combo_grid as GR
    import s8_qfix as Q
    wl = lambda td: GR.write_lists(td, os.path.join(td, "grid"), os.path.join(td, "phaseB"))    # noqa: E731

    def load(on):
        with tempfile.TemporaryDirectory() as td:
            if on is not None:
                with open(os.path.join(td, "GRID_ON"), "w") as fh:
                    fh.write(on + "\n")
            wl(td)
            return SC.load_all(td)
    for on in (None, "15 20 30 40 50 60"):
        assert not [t for t in load(on) if t["nn"] in (65, 66, 67)], on          # default: 65 / 66 / 67 OFF
    ts = load("15 20 30 40 50 60 66")
    assert sorted(t["id"] for t in ts if t["nn"] == 66) == sorted(G66) and not [t for t in ts if t["nn"] in (65, 67)]
    ts = load("15 20 30 40 50 60 65")
    by = {t["id"]: t for t in ts}
    assert all(g in by and by[g]["gate"] and by[g]["done_rel"] == ["test.json"] for g in G66)
    lad = [t for t in ts if t["nn"] == 65]
    assert len(lad) == 36 and all(set(t["after"]) == set(G66) for t in lad)
    assert not [t for t in ts if t["nn"] == 67]
    assert {by[g]["phase"] for g in G66} == {"alone", "pool"}
    h = by["g7gates:test_g7_h31_preoff"]
    assert h["args"][h["args"].index("--before-tree") + 1].endswith("s5_trees/9d3b20cd/"
                                                                     "Stable_implicit_ML_augmented_time_integration_scheme")
    assert all(by[g]["croot"].endswith(os.sep + "grid") or by[g]["croot"].endswith("/grid") for g in G66)
    ts = load("15 20 30 40 50 60 67")
    q = [t for t in ts if t["nn"] == 67]
    ids = set(t["id"] for t in ts)
    assert len(q) == 38 and not [t for t in ts if t["nn"] in (65, 66)]
    assert all(not t["gate"] and set(t["after"]) <= {"gridprep:case_K4"} and set(t["after"]) <= ids for t in q)
    assert all(("--case K4" in " ".join(t["args"])) == bool(t["after"]) for t in q)
    names = [t["name"] for t in q]
    assert sum(n.startswith("qfix_K4_") for n in names) == 2 and sum(n.startswith("qfix_K3_") for n in names) == 16
    assert sum(n.startswith("qfix_K1_") for n in names) == 16 and sum(n.startswith("qfix_KH_") for n in names) == 3
    assert names.count("qfix_overlap_K4_LD_HERM31_C0.61") == 1 and "qfix_K4_LD_HERM62_C1.02" in names
    assert "qfix_K4_Lref_HERM31_C1.28" in names and len(Q.LAPTOP_DONE) == 14
    assert not [n for n in names if n[len("qfix_"):] in Q.LAPTOP_DONE]        # the 14 laptop points are not redone
    kh = [t for t in q if "KH" in t["name"]]
    assert all("--kh-n" in t["args"] and t["args"][t["args"].index("--kh-n") + 1] == "256" for t in kh)
    assert sorted(float(t["args"][t["args"].index("--courant") + 1]) for t in kh) == [0.47, 0.61, 0.70]
    assert all(t["croot"].endswith("qfix") for t in q)
    with open(os.path.join(HERE, "tasks", "tasks_67_qfix.txt")) as fh:
        assert fh.read() == "\n".join(Q.orcd_list()) + "\n"                  # the committed list = the generator
    assert abs(Q.orcd_est("K4", "LD", "HERM31", 0.47) - (90 + 0.32 * (20 + 121))) < 1e-9     # N = 39
    # (2) the dependency rule on the driver, fake entry, the real structure (5 gates -> ladders; qfix independent)
    for case in ("one_gate_fails", "gate_crashes", "all_ok"):
        with tempfile.TemporaryDirectory() as td:
            code, root = os.path.join(td, "code"), os.path.join(td, "root")
            os.makedirs(code)
            os.makedirs(os.path.join(root, "tasks"))
            with open(os.path.join(code, "fake.py"), "w") as fh:
                fh.write(FAKE)
            g = ["#@ ROOT grid"]
            for gid in G66:
                n = gid.split(":")[1]
                cmd = "ok --out {OUT} --file test.json"
                if n == "test_g7_locked_pair" and case == "one_gate_fails":
                    cmd = "gatefail --out {OUT}"
                if n == "test_g7_h31_preoff" and case == "gate_crashes":
                    cmd = "crash --out {OUT}"
                g.append("%s OUT=tests/%s DONE=test.json GATE=1 EST=1 fake.py %s" % (n, n, cmd))
            lad = ["#@ ROOT grid"] + ["L%d OUT=ladders DONE=L%d.json AFTER=%s EST=1 fake.py ok --out {ROOT}/ladders --file "
                                      "L%d.json" % (i, i, ";".join(G66), i) for i in range(3)]
            qf = ["#@ ROOT qfix", "q1 OUT=q1 DONE=qfix.json EST=1 fake.py ok --out {OUT} --file qfix.json"]
            for nm, L in (("tasks_65_gridG7.txt", lad), ("tasks_66_g7gates.txt", g), ("tasks_67_qfix.txt", qf)):
                with open(os.path.join(root, "tasks", nm), "w") as fh:
                    fh.write("\n".join(L) + "\n")
            for _ in range(3):
                r = run(root, code, "pool", "--width", "3")
            d = [json.load(open(os.path.join(root, "done", f))) for f in sorted(os.listdir(os.path.join(root, "done")))
                 if f.startswith("pool_")][-1]
            lads = [os.path.isfile(os.path.join(root, "grid", "ladders", "L%d.json" % i)) for i in range(3)]
            assert os.path.isfile(os.path.join(root, "qfix", "q1", "qfix.json")), case          # 67 independent
            if case == "all_ok":
                assert all(lads) and not d["dep_skipped"] and r.returncode == 0, (case, d)
            else:
                assert not any(lads), (case, lads)
                assert set(d["dep_skipped"]) == {"gridG7:L%d" % i for i in range(3)}, (case, d)
                bad = "g7gates:test_g7_locked_pair" if case == "one_gate_fails" else "g7gates:test_g7_h31_preoff"
                assert all(bad in v for v in d["dep_skipped"].values()), d
                assert d["given_up"] == ([bad] if case == "gate_crashes" else []), d
    print("ok test_orcdtests_groups (65 / 66 / 67 OFF by default; 66 with 65; every G7 ladder AFTER the 5 gates; a failed "
          "or given-up gate skips the ladders; 67 (38 points) independent; committed lists = generators)")


def test_preflight():
    """lockfix 29 Dec: the import preflight finds a missing module imported INSIDE a function (the mpmath class), keeps
    try/except ImportError and '# preflight: laptop-only' imports non-fatal, resolves tree modules; the real code list
    passes here"""
    sys.path.insert(0, HERE)
    import s8_combo_preflight as P
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "pkg"))
        with open(os.path.join(td, "pkg", "localmod.py"), "w") as fh:
            fh.write("X = 1\n")
        with open(os.path.join(td, "pkg", "a.py"), "w") as fh:
            fh.write("import os\nimport localmod\n\ndef f():\n    import no_such_module_zz\n\n"
                     "try:\n    import no_such_opt_zz\nexcept ImportError:\n    pass\n\n"
                     "def g():\n    import no_such_laptop_zz  # preflight: laptop-only\n")
        with open(os.path.join(td, "list.txt"), "w") as fh:
            fh.write("# list\npkg/a.py\n")
        r = P.check(td, os.path.join(td, "list.txt"))
        assert not r["ok"] and [m["module"] for m in r["missing"]] == ["no_such_module_zz"], r["missing"]
        assert sorted(m["module"] for m in r["optional_missing"]) == ["no_such_laptop_zz", "no_such_opt_zz"]
    code = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    r = P.check(code, os.path.join(HERE, "s8_combo_code_files.txt"))
    import importlib.util
    if importlib.util.find_spec("jax") is not None:                  # the job's kind of python: everything resolves
        assert r["ok"], r["missing"]
    else:                                                             # a python without jax: only the jax family misses
        assert {m["module"] for m in r["missing"]} <= {"jax", "jaxlib", "jaxfluids"}, r["missing"]
    print("ok test_preflight (nested import caught, optional / laptop-only kept non-fatal, code list resolves)")


PF_WARN_EXPECTED = {"e6_core", "e6_scheme", "e17_gpu", "e2_wrapper", "x3_heatpc"}


def _pf_run(td, rootd, env):
    """the artifact's own preflight, in a child python run like the job's (script dir on sys.path, no -I)"""
    kc = os.path.join(td, "experiments", "S5_3d", "section8_combo_20261229")
    p = subprocess.run([sys.executable, "-B", "-E", "-s", os.path.join(kc, "s8_combo_preflight.py"), "--root", rootd,
                        "--code", td], cwd=td, env=env, capture_output=True, text=True)
    js = [f for f in os.listdir(os.path.join(rootd, "log")) if f.startswith("preflight_")]
    with open(os.path.join(rootd, "log", js[0])) as fh:
        r = json.load(fh)
    return p, r


def deploy_payload(code, rev):
    """deploy.sh's payload at rev (its step 1): every file tracked under integrators ml3d experiments/S5_3d (no
    __pycache__) + the single files of experiments/S5_3d/deploy_extra.txt; paths relative to the scheme root"""
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev, "--", "integrators", "ml3d", "experiments/S5_3d"],
                         cwd=code, check=True, capture_output=True, text=True).stdout.split("\n")
    out = [f for f in out if f and "/__pycache__/" not in f]
    ex = subprocess.run(["git", "show", "%s:./experiments/S5_3d/deploy_extra.txt" % rev], cwd=code, check=True,
                        capture_output=True, text=True).stdout
    for ln in ex.splitlines():
        ln = ln.split("#")[0].strip()
        if ln and ln not in out:
            out.append(ln)
    return out


def test_preflight_deployed_artifact():
    """30 Dec preflight-fix (L011: a gate is tested against the PRODUCTION artifact, never the full checkout).  The
    artifact = deploy.sh's payload at the tree commit (S8_PF_REV, default HEAD): its .py files (the only files the
    preflight's tree_modules reads) + every code-list file + the list, by git archive of that commit.  NOTE: the code
    list alone is NOT the deployed set (deploy.sh ships all of integrators ml3d experiments/S5_3d + deploy_extra.txt;
    lk_phys, section9, integrators/, ml3d/ are imported at module scope or as packages and are not in the list).
    Asserts: every code-list file is in the payload, the 5 names of job 35176223 segment 1 are not; the artifact's
    preflight passes (on a python without jax only the jax family misses); those 5 are WARN, function scope, and found
    in the INTEGRATORS_EXPERIMENTS overlay; an injected function-level missing third-party import is FATAL; an injected
    module-scope import of a missing repo-local module is FATAL; no manifest = the 5 FATAL again; the shipped repo
    manifest equals git ls-tree of the commit"""
    import importlib.util
    rev = os.environ.get("S8_PF_REV", "HEAD")
    code = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    lst_rel = "experiments/S5_3d/section8_combo_20261229/s8_combo_code_files.txt"
    lst = subprocess.run(["git", "show", "%s:./%s" % (rev, lst_rel)], cwd=code, check=True, capture_output=True,
                         text=True).stdout
    files = [ln.strip() for ln in lst.splitlines() if ln.strip() and not ln.startswith("#")]
    pay = deploy_payload(code, rev)
    assert set(files) <= set(pay), set(files) - set(pay)
    assert not [f for f in pay if os.path.basename(f)[:-3] in PF_WARN_EXPECTED and f.endswith(".py")]
    art = sorted(set([f for f in pay if f.endswith(".py")] + files + [lst_rel]))
    pre = subprocess.run(["git", "rev-parse", "--show-prefix"], cwd=code, check=True, capture_output=True,
                         text=True).stdout.strip()
    blobs = subprocess.run(["git", "cat-file", "--batch"], cwd=code, check=True, capture_output=True,
                           input="".join("%s:%s%s\n" % (rev, pre, f) for f in art).encode()).stdout
    ls = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev, "--", "."], cwd=code, check=True,
                        capture_output=True, text=True).stdout.split()
    jax_ok = importlib.util.find_spec("jax") is not None
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "S5_CODE_ROOT")}
    env["INTEGRATORS_EXPERIMENTS"] = os.path.join(code, "experiments")      # the overlay role: the full checkout's
    with tempfile.TemporaryDirectory() as td:
        k = 0
        for f in art:                                    # the committed bytes of each artifact file (git cat-file)
            nl = blobs.index(b"\n", k)
            hdr = blobs[k:nl].split()
            assert hdr[1] == b"blob", (f, hdr)
            n = int(hdr[2])
            os.makedirs(os.path.dirname(os.path.join(td, f)), exist_ok=True)
            with open(os.path.join(td, f), "wb") as fh:
                fh.write(blobs[nl + 1:nl + 1 + n])
            k = nl + 1 + n + 1
        assert k == len(blobs)
        got = sorted(os.path.relpath(os.path.join(d, f), td).replace(os.sep, "/")
                     for d, _, fs in os.walk(td) for f in fs)
        assert got == art, set(got) ^ set(art)                                # exactly the artifact
        with open(os.path.join(td, "experiments/S5_3d/section8_combo_20261229/s8_combo_repo_modules.txt")) as fh:
            man = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
        assert man == sorted(f for f in ls if f.endswith(".py")), "repo manifest stale: --write-repo-modules"

        def run(tag):
            rootd = os.path.join(td + "_" + tag)
            os.makedirs(rootd)
            try:
                return _pf_run(td, rootd, env)
            finally:
                import shutil
                shutil.rmtree(rootd, ignore_errors=True)
        p, r = run("base")
        jaxfam = {"jax", "jaxlib", "jaxfluids"}
        if jax_ok:
            assert p.returncode == 0 and r["ok"], (p.stdout, r["missing"])
        else:
            assert {m["module"] for m in r["missing"]} <= jaxfam, r["missing"]
        assert {m["module"] for m in r["warn"]} == PF_WARN_EXPECTED, r["warn"]
        assert all(m["scope"] == "function" and m["overlay"] for m in r["warn"]), r["warn"]
        assert r["repo_manifest"] and r["repo_manifest"] > 1000
        n_warn = len(r["warn"])
        # injection 1: a function-level missing THIRD-PARTY import (the mpmath class) -> FATAL
        f1 = os.path.join(td, "experiments/S5_3d/lecoanet_kh2d/lk_mg.py")
        src1 = open(f1, encoding="utf-8").read()
        with open(f1, "w", encoding="utf-8") as fh:
            fh.write(src1 + "\n\ndef _injected():\n    import no_such_thirdparty_zz\n")
        p, r = run("inj1")
        bad = [m for m in r["missing"] if m["module"] not in jaxfam]
        assert p.returncode == 1 and not r["ok"], p.stdout
        assert [(m["module"], m["scope"]) for m in bad] == [("no_such_thirdparty_zz", "function")], bad
        assert "third-party" in bad[0]["why"]
        with open(f1, "w", encoding="utf-8") as fh:
            fh.write(src1)
        # injection 2: a MODULE-SCOPE import of a missing repo-local module -> FATAL (module scope always executes)
        f2 = os.path.join(td, "experiments/S5_3d/code/ctx16.py")
        src2 = open(f2, encoding="utf-8").read()
        with open(f2, "w", encoding="utf-8") as fh:
            fh.write("import e6_scheme\n" + src2)
        p, r = run("inj2")
        bad = [m for m in r["missing"] if m["module"] not in jaxfam]
        assert p.returncode == 1 and not r["ok"], p.stdout
        assert [(m["module"], m["scope"], m["line"]) for m in bad] == [("e6_scheme", "module", 1)], bad
        assert "module scope" in bad[0]["why"] and len(r["warn"]) == n_warn      # function-level ones stay WARN
        with open(f2, "w", encoding="utf-8") as fh:
            fh.write(src2)
        # no manifest -> fail-safe: the 5 repo-local names are FATAL again (29 Dec behaviour)
        os.remove(os.path.join(td, "experiments/S5_3d/section8_combo_20261229/s8_combo_repo_modules.txt"))
        p, r = run("noman")
        assert {m["module"] for m in r["missing"]} - jaxfam == PF_WARN_EXPECTED and not r["warn"], r["missing"]
    print("ok test_preflight_deployed_artifact (rev %s: deploy payload, %d files in the artifact, %d code-list; %d "
          "repo-local WARN found in the overlay; third-party in a function FATAL; module-scope repo-local FATAL; no "
          "manifest = all FATAL)" % (rev, len(art), len(files), n_warn))


def test_paper_tables():
    """SPEC_12 2: the paper's d = 2 tables from the same stage records (s8_combo_paper): halving limits (never-run rows
    left out), 'no run' cells, work at 1e-8 only by s8_combo_work's log-log rule inside a measured range, ratio to the
    cheapest of the level; the work/ outputs of s8_combo_work are not touched"""
    import csv
    sys.path.insert(0, HERE)
    import s8_combo_paper as P
    with tempfile.TemporaryDirectory() as td:
        sc = os.path.join(td, "S3", "report", "runs.csv")
        os.makedirs(os.path.dirname(sc))
        cols = ("id", "D", "part", "method", "courant", "courant_actual", "N", "dt", "status", "err_l2", "C", "C_start",
                "mean_iter_per_step", "q_full_median", "q_full_max", "steps_halved", "full_steps_kept", "dt_rho_Lmu_t0")
        R = [("h0", 2, "lambda0+mu", "HERM31", 0.6, 0.6, 10, 0.1, "ok", 5e-8, 100, 1, 8, 0.7, 1.2, 9, 0, 2 * 0.6 / 0.3165),
             ("h1", 2, "lambda0+mu", "HERM31", 0.3, 0.3, 20, 0.05, "ok", 5e-9, 150, 1, 4, 0.4, 0.5, 0, 20, 2 * 0.3 / 0.3165),
             ("h2", 2, "lambda0+mu", "HERM31", 0.15, 0.15, 40, 0.025, "ok", 5e-11, 260, 1, 2, 0.2, 0.3, 0, 40, ""),
             ("h3", 2, "lambda0+mu", "HERM31", 0.9, 0.9, 6, 0.2, "not_run_N_below_8", "", "", "", "", "", "", "", "", ""),
             ("s0", 2, "lambda0+mu", "SBDF4", 0.3, 0.3, 20, 0.05, "ok", 2e-9, 50, 1, "", "", "", "", "", ""),
             ("s1", 2, "lambda0+mu", "SBDF4", 0.15, 0.15, 40, 0.025, "ok", 1e-11, 90, 1, "", "", "", "", "", ""),
             ("l0", 2, "lambda0", "HERM31", 0.15, 0.15, 40, 0.025, "ok", 1e-9, 300, 1, 2, 0.2, 0.3, 3, 37, ""),
             ("e0", 2, "lambda0", "ETDRK4", 0.3, 0.3, 20, 0.05, "ok", 3e-9, 25, 1, "", "", "", "", "", "")]
        with open(sc, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(R)
        rp = os.path.join(td, "recost.csv")
        with open(rp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(("block", "path", "C_runner", "C_combo", "unpriced"))
            for r in R:
                w.writerow(("S3", "%s#%s" % (sc, r[0]), r[10], r[10], ""))
        info = P.build(td, stages=[("3", sc)], recost=rp, dest=os.path.join(td, "paper"))
        assert not os.path.exists(os.path.join(td, "work"))                     # s8_combo_work's folder untouched
        assert info["left_out"] == {"scheme ETDRK4 not in the paper": 1}, info["left_out"]
        assert info["checks"]["dt_rho_Lmu_identity_max_rel"] < 1e-12, info["checks"]
        L = {(x["table"], x["member"], x["lin"], x["case"]): x for x in
             csv.DictReader(open(os.path.join(td, "paper", "limits_paper_d2.csv")))}
        x = L[("b", "HERM31", "Llock", "K1")]
        assert (float(x["observed_max_without_halving"]), float(x["observed_min_with_halving"])) == (0.3, 0.6), x
        assert x["n_runs"] == "3" and x["consistent"] == "yes" and abs(float(x["boundary"]) - 0.62657) < 1e-5, x
        a = L[("a", "HERM31", "Llock_l0", "K1")]
        assert a["observed_max_without_halving"].startswith("none") and abs(float(a["observed_min_with_halving"]) -
                                                                             2 * 0.15 / 0.3165) < 1e-5, a
        assert L[("b", "HERM44", "Lfrozen", "K2")]["observed_min_with_halving"] == "no run"
        for x in L.values():                                                  # never a numeric boundary on L_ref
            if x["lin"] == "Lref":
                assert x["boundary"] == P.BOUNDARY_NA, x
                try:
                    float(x["boundary"])
                    raise AssertionError("numeric boundary on Lref: %r" % x)
                except ValueError:
                    pass
        Wk = {(x["lin"], x["scheme"], x["case"]): x for x in csv.DictReader(open(os.path.join(td, "paper",
                                                                                              "work_paper_d2.csv")))}
        h = Wk[("Llock", "HERM31", "K1")]
        c = 150 * (100 / 150) ** (math_log(2) / math_log(10))                # log-log between (5e-9, 150) and (5e-8, 100)
        assert abs(float(h["work"]) - c) < 1e-9 * c and h["role"] == "supplement", h
        s = Wk[("Llock", "SBDF4", "K1")]
        assert s["work"] == "out of range" and s["ratio_case"] == "", s       # both SBDF4 runs below 1e-8
        assert abs(float(h["ratio_case"]) - 1.0) < 1e-12 and Wk[("Lref", "ARK5", "K2")]["work"] == "no run"
        F = list(csv.DictReader(open(os.path.join(td, "paper", "fig_ladders_d2_D10.csv"))))
        assert all(f["status"] == "no run" for f in F) and len(F) == 4 * 10, len(F)   # no D = 10 run in this fixture
    print("ok test_paper_tables (limits, no run, work at 1e-8 inside the measured range, ratio to the cheapest)")


def test_work_groups_split_by_tolerance():
    """fix 29 Dec: a G3 tolerance ladder (3e-9) is its own work_matched group, never pooled with the 3e-10 ladder of the
    same member / rule set; the tolerance comes from the ladder file, else the _t<a>em<bb> name suffix"""
    sys.path.insert(0, HERE)
    import s8_combo_work as W
    assert W.ladder_tol("G3_K2_HERM44_Lref_R1_t3em09", {}) == (3e-9, "name_suffix")
    assert W.ladder_tol("G3_K2_HERM44_Lref_R1_t3em09", {"tol": 3e-9}) == (3e-9, "ladder_file")
    assert W.ladder_tol("G1_K2_HERM44_Lref_R1", None) == (None, "default")       # no record: never a silent 3e-10

    def row(tol, C, err, cou, src="ladder_file"):
        return dict(d=2, case="K2", D=10.0, lin="Lref", scheme="HERM44", rules="R1", tol=tol, tol_source=src,
                    source="grid", status="ok", err=err, C_combo=C, courant=cou, N=10)
    R = [row(3e-10, 200.0, 5e-9, 0.6), row(3e-10, 300.0, 5e-11, 0.3), row(3e-9, 50.0, 9e-9, 0.6),
         row(None, 40.0, 8e-9, 0.6, "default")]
    M = [m for m in W.matched(R) if m["eps"] == 1e-8]
    by = {m["tol"]: m for m in M}
    assert len(M) == 3 and by[3e-10]["C"] == 200.0 and by[3e-9]["C"] == 50.0, M   # pooled, 3e-10 would read 50 / 40
    assert by[None]["tol_source"] == "default" and by[None]["C"] == 40.0          # its own, flagged group
    import s8_combo_paper as P                     # the paper tables never use it: the cell says so instead
    u = dict(row(None, 40.0, 8e-9, 0.6, "default"), rules="R2", run="x_C0.6", halved_steps=0, dt_rho_Lmu=1.0)
    L = [x for x in P.limits([], [u]) if (x["member"], x["lin"], x["case"]) == ("HERM44", "Lref", "K2")]
    assert len(L) == 1 and L[0]["observed_min_with_halving"] == P.TOL_UNKNOWN and L[0]["rules"] == "R2", L
    Wk = [x for x in P.work([], [u]) if (x["scheme"], x["lin"], x["case"]) == ("HERM44", "Lref", "K2")]
    assert len(Wk) == 1 and Wk[0]["work"] == P.TOL_UNKNOWN, Wk
    print("ok test_work_groups_split_by_tolerance")


def test_paper_boundaries_match_member_limits():
    """the |Phi'| = 1 boundaries of s8_combo_paper = member_limits.json (laptop only: skipped where the file is absent)"""
    sys.path.insert(0, HERE)
    import hashlib
    import s8_combo_paper as P
    p = "C:/Users/mouza/Downloads/HERM_partII_member_limits_20261229/member_limits.json"
    if not os.path.isfile(p):
        print("skip test_paper_boundaries_match_member_limits (no member_limits.json here)")
        return
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == P.LIMITS_SHA256
    j = json.load(open(p))
    for x in j["rows"]:
        if x["alpha_mode"] == "soft" and x["U_over_s0"] == 0.072 and x["population"].startswith("d2_64"):
            assert P.BOUNDARY_COURANT[x["member"]] == x["C_star"], x
    for m in P.MEMBERS:
        assert P.BOUNDARY_REAL_AXIS[m] == j["checks"]["axis_limits|%s" % m]["real_axis"], m
    for m in P.MEMBERS:                                   # the z_L = 0 boundary never stands on L_ref (acoustics in L)
        for tab in ("a", "b"):
            assert P.boundary(tab, m, "Lref") == P.BOUNDARY_NA
            assert isinstance(P.boundary(tab, m, "Llock"), float)
    print("ok test_paper_boundaries_match_member_limits")


def math_log(x):
    import math
    return math.log(x)


if __name__ == "__main__":
    test_qfix_measure()
    test_work_tables()
    test_paper_tables()
    test_paper_boundaries_match_member_limits()
    test_work_groups_split_by_tolerance()
    test_driver_full()
    test_budget_grid()
    test_grid_lists()
    test_g7_lists_recost_work()
    test_orcdtests_groups()
    test_preflight()
    test_preflight_deployed_artifact()
    print("test_s8_combo: all ok")
