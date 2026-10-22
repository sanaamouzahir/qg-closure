"""integrators/tools/cost3d.py: the price-coverage preflight refuses an unpriced key, informational keys are never priced,
Cmeas / coverage arithmetic, per-GPU table lookup, grid from the case label.  Pure python (no jax).

    python -B -I integrators/tests/test_cost3d.py
"""
import csv
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.dirname(os.path.dirname(HERE))
if SIROOT not in sys.path:
    sys.path.insert(0, SIROOT)
from integrators.tools import cost3d as CO  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402


def _table(d, case, N, gpu, prices):
    p = LG.price_table_path(d, case, N, gpu)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "median_s", "gpu"])
        for k, v in prices.items():
            w.writerow([k, repr(v), gpu])
    return p


def test_coverage_and_price():
    row = {"ledger_by_comp": {"main": {"f": 10}, "einv": {"solve_r": 4, "solve_c": 4, "vcycle_r": 30},
                              "pass": {"axpy[n=20480]": 7}}, "wall_s": 0.5}
    pr = {"f": 0.01, "solve_r": 0.02, "solve_c": 0.04}
    assert CO.missing_prices(CO.counts_of(row), pr) == ["axpy[n=20480]"]
    try:
        CO.cost_row(row, pr)
        raise AssertionError("an unpriced key was accepted")
    except CO.PriceCoverageError as ex:
        assert "axpy[n=20480]" in str(ex)
    pr["axpy[n=20480]"] = 0.001
    c = CO.cost_row(row, pr)
    want = (10 * 0.01 + 4 * 0.02 + 4 * 0.04 + 7 * 0.001) / 0.01
    assert abs(c["Cmeas"] - want) < 1e-12 and abs(c["coverage"] - want * 0.01 / 0.5) < 1e-12, c
    assert c["n_vcycle_r"] == 30 and c["f_count"] == 10
    flat = {"ledger": {"f": 72, "axpy[n=20480]": 144}}
    assert CO.counts_of(flat) == {("main", "f"): 72, ("main", "axpy[n=20480]"): 144}
    print("coverage preflight + Cmeas ok: Cmeas %.2f, coverage %.3f" % (c["Cmeas"], c["coverage"]))


def test_solves_priced_per_iteration():
    """the solve keys: overhead per solve + measured GMRES iterations x per-iteration price + set-ups; the V-cycle count is
    informational (never priced: no double pricing); no iteration rescaling exists"""
    row = {"ledger_by_comp": {"einv": {"solve_r": 10, "gmres_it_r": 120, "vcycle_r": 120, "solve_setup_r": 2,
                                       "solve_c": 10, "gmres_it_c": 60, "vcycle_c": 60, "solve_setup_c": 2},
                              "main": {"f": 5}}, "wall_s": 1.0}
    pr = {"f": 0.01, "solve_r": 0.002, "gmres_it_r": 0.004, "solve_setup_r": 0.05,
          "solve_c": 0.003, "gmres_it_c": 0.008, "solve_setup_c": 0.06}
    c = CO.cost_row(row, pr)
    want = (5 * 0.01 + 10 * 0.002 + 120 * 0.004 + 2 * 0.05 + 10 * 0.003 + 60 * 0.008 + 2 * 0.06) / 0.01
    assert abs(c["Cmeas"] - want) < 1e-9, (c["Cmeas"], want)
    assert c["n_vcycle_r"] == 120 and "vcycle_r" not in pr
    del pr["gmres_it_r"]
    try:
        CO.cost_row(row, pr)
        raise AssertionError("an unpriced GMRES-iteration key was accepted")
    except CO.PriceCoverageError as ex:
        assert "gmres_it_r" in str(ex)
    assert not hasattr(CO, "iteration_scaled") and not hasattr(CO, "solve_its_of")
    print("solves priced per iteration ok: Cmeas %.1f" % c["Cmeas"])


def test_start_cost_apart_and_included():
    """the start (ledger component 'start') is INCLUDED in Cmeas / T_model / f and also reported apart (C_start, T_start,
    f_start), as the 1-D cost_start"""
    row = {"ledger_by_comp": {"start": {"f": 20, "solve_r": 6, "gmres_it_r": 30, "solve_setup_r": 1},
                              "einv": {"solve_r": 10, "gmres_it_r": 50, "solve_setup_r": 1}, "main": {"f": 40}},
           "wall_s": 1.0}
    pr = {"f": 0.01, "solve_r": 0.002, "gmres_it_r": 0.004, "solve_setup_r": 0.05}
    c = CO.cost_row(row, pr)
    t_start = 20 * 0.01 + 6 * 0.002 + 30 * 0.004 + 0.05
    t_all = t_start + 10 * 0.002 + 50 * 0.004 + 0.05 + 40 * 0.01
    assert abs(c["T_start"] - t_start) < 1e-12 and abs(c["C_start"] - t_start / 0.01) < 1e-9, c
    assert abs(c["T_model"] - t_all) < 1e-12 and abs(c["Cmeas"] - t_all / 0.01) < 1e-9, c
    assert c["f_start"] == 20 and c["f_count"] == 60, c
    print("start cost: included (Cmeas %.1f) and apart (C_start %.1f, f_start %d)" % (c["Cmeas"], c["C_start"],
                                                                                       c["f_start"]))


def test_find_table():
    d = tempfile.mkdtemp()
    try:
        _table(d, "TGVL_64", 64, "gpu:NVIDIA L40S", {"f": 1.0})
        _table(d, "TGVL_64", 64, "gpu:NVIDIA H100", {"f": 0.5})
        p = CO.find_table(d, "TGVL_64", 64, "NVIDIA L40S")
        assert "L40S" in p, p
        try:
            CO.find_table(d, "TGVL_64", 64, None)
            raise AssertionError("two GPU models accepted without a device kind")
        except FileNotFoundError:
            pass
        try:
            CO.find_table(d, "TGVL_64", 128, "NVIDIA L40S")
            raise AssertionError("missing table accepted")
        except FileNotFoundError:
            pass
        print("price table lookup per GPU model ok")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_grid():
    assert CO.grid_of("TGVL_64") == 64 and CO.grid_of("HOT_128") == 128 and CO.grid_of("TGV16") == 16
    print("grid from case label ok")


if __name__ == "__main__":
    test_coverage_and_price()
    test_solves_priced_per_iteration()
    test_start_cost_apart_and_included()
    test_find_table()
    test_grid()
    print("ALL PASS")
