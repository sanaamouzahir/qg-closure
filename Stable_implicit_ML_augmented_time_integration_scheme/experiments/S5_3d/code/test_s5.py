"""Laptop checks of the S5 driver's pure-python parts (no jax): the observed-order rule and the table writer on synthetic
rows, the case table (rungs, windows and reference points consistent), and the slurm files (bash -n, sha lines stamped).

    python -B experiments/S5_3d/code/test_s5.py
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s5_run as S  # noqa: E402


def test_orders():
    rows = [{"M": 10, "c_T": 200, "errors": {100: 3.2e-6, 200: 6.4e-6}}, {"M": 5, "c_T": 200, "errors": {50: 1e-7, 100: 1e-7, 200: 2e-7}},
            {"M": 3, "c_T": 198, "errors": {198: 1e-8}}]
    S.orders(rows)
    o = rows[1]["order_vs_prev"]
    assert o["c"] == 200 and abs(o["p"] - 5.0) < 1e-12, o
    assert "order_vs_prev" not in rows[2], "no order between rungs ending at different times"
    print("order rule ok: p =", o["p"])


def test_table():
    d = tempfile.mkdtemp()
    try:
        res = {"case": "X", "scheme": "rhem3", "rows": [
            {"case": "X", "scheme": "rhem3", "M": 10, "dt": 1e-3, "Nt": 20, "acoustic_cfl_u0": 0.4, "err_T": 1e-6,
             "f_count": 123, "passes_per_step": [2, 3], "newton_fallbacks": 0, "halvings": 0,
             "rho_pred_range": [0.1, 0.2], "wall_s": 3.0, "compile_s": 9.0, "status": "ok",
             "e_ref_T": {"e_h4_vs_h8": 1e-9}, "c_T": 200, "errors": {"200": 3.2e-5}},
            {"case": "X", "scheme": "rhem3", "M": 5, "c_T": 200, "errors": {"200": 1e-6}, "err_T": 1e-6, "status": "ok"}]}
        json.dump(res, open(os.path.join(d, "X__rhem3.json"), "w"))
        json.dump({"case": "Y", "scheme": "rhem3", "rows": [], "status": "error:RuntimeError", "error": "boom"},
                  open(os.path.join(d, "Y__rhem3.json"), "w"))

        class A:
            out = d
        S.table(A)
        t = open(os.path.join(d, "S5_TABLE.md"), encoding="utf-8").read()
        assert "| X | rhem3 | 10 |" in t and "5.00" in t and "error:RuntimeError" in t, t
        print("table ok")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_case_table():
    """every rung pair: second = first / 2; the window an integer number of intervals of the larger rung; the
    end time a reference point (DH entries list theirs; DS refs hold every unit)"""
    exp = os.environ.get("INTEGRATORS_EXPERIMENTS",
                         r"C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments")
    ent = {"H1_64": ("DH", "REF__H1_64"), "Q1a_64": ("DH", "REF__Q1a_64"), "HOT_64": ("DH", "REF__HOT_64"),
           "TGVL_64": ("DS", "REF__TGV64"), "KHr_64": ("DS", "REF__KHr_64"), "SLABprm_64": ("DS", "REF__SLABprm_64")}
    for c, sp in S.CASES.items():
        if not sp["M"]:                                    # 128^3 twins: price tables only
            continue
        M1, M2 = sp["M"]
        assert abs(M1 / M2 - 2.0) < 1e-12, (c, sp)
        n = sp["cend"] / M1
        assert abs(n - round(n)) < 1e-9 and n >= 4, (c, n)
        if c in ent:
            p = os.path.join(exp, "E31_lock_scheme", "results", ent[c][0], "entries", ent[c][1] + ".json")
            if not os.path.exists(p):
                print("SKIP reference points of", c)
                continue
            pts = set(int(x) for x in json.load(open(p))["row"]["points"])
            grid = [int(round(k * M1)) for k in range(1, int(round(n)) + 1) if abs(k * M1 - round(k * M1)) < 1e-9]
            have = [g for g in grid if g in pts]
            assert sp["cend"] in pts, (c, "end time not a reference point")
            assert len(have) >= 2, (c, have)
            print("%s: rungs %s, end %d, reference points on the coarse rung's grid %s" % (c, sp["M"], sp["cend"], have))


def test_slurm():
    d = os.path.dirname(HERE)
    for s in ("s5_rhem3.slurm", "s5_comparators.slurm", "s5_cost.slurm"):
        p = os.path.join(d, s)
        txt = open(p, encoding="utf-8").read()
        assert "\r" not in txt, s
        assert txt.count("\nchk $D/") >= 10, ("sha lines not stamped (run code/stamp.py)", s)
        bash = shutil.which("bash")
        if bash:
            r = subprocess.run([bash, "-n", p], capture_output=True, text=True)
            assert r.returncode == 0, (s, r.stderr)
        print("slurm ok:", s)


if __name__ == "__main__":
    test_orders()
    test_table()
    test_case_table()
    test_slurm()
    print("ALL PASS")
