"""test_s8_stage3.py -- pure-python / numpy checks of the Stage 3 bookkeeping (no jax; the job's CPU pre-flight and the
laptop).  The numerical pieces run in the WSL CPU smoke of the real entry point (s8_stage3.py pool at S8_TEST_NSCALE).
Checks: (1) the plan: D = 2, 10, 50 only, rungs = Stage 2's, 180 rows / 130 runs per part, ARK5 rows not run, the
20-step rule, lambda0 = 7.08, task rows cover every run row exactly once; (2) resume: new_attempt never reuses a folder,
finished / task_done read end.json only, a wall-limit attempt leaves the run unfinished; (3) pricing: aliases f_fd -> f,
fdnorm -> norm, start excluded, INFO keys skipped, an unpriced key gives C None, C equals ledger3d.price_run;
(4) slopes (window, >= 3 points, HERM recomputed-step runs left out), limits, matched ratios and comparator_cheaper on
synthetic rows; (5) checks(): group counts and math.isfinite on errors / C."""
import json
import math
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s8_stage3 as S  # noqa: E402
import s8_st3_post as P  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


COEF = {"2:%g" % D: dict(mu=mu) for D, mu in ((0.01, 0.003961803433981585), (2.0, 0.7923606867963169),
                                              (10.0, 3.9618034339815846), (50.0, 19.80901716990792))}
CAL = dict(s0=13.907513936006573, dx=0.09817477042468103)
STAGE2_N = {2.0: [149, 199, 283, 407, 566, 813, 1132, 1597, 2235, 3193], 10.0: [30, 40, 57, 82, 114, 163, 227, 320, 447, 639],
            50.0: [6, 8, 12, 17, 23, 33, 46, 64, 90, 128]}


def t_plan():
    for part in S.PARTS:
        p = S.build_plan(COEF, CAL, part)
        check("(1) %s: 180 rows, 130 runs, 84 tasks" % part, p["n_rows"] == 180 and p["n_run"] == 130 and p["n_tasks"] == 84,
              (p["n_rows"], p["n_run"], p["n_tasks"]))
        check("(1) %s: cases D = 2, 10, 50" % part, sorted(float(k) for k in p["cases"]) == [2.0, 10.0, 50.0])
        check("(1) %s: rungs = Stage 2 report" % part,
              all([r["N"] for r in p["cases"]["%g" % D]["rungs"]] == STAGE2_N[D] for D in STAGE2_N))
        check("(1) %s: lambda0 7.08 everywhere" % part, all(c["lambda0"] == 7.08 for c in p["cases"].values()))
        a5 = [r for r in p["rows"] if r["method"] == "ARK5"]
        check("(1) %s: ARK5 rows all not_run_failed_verification" % part,
              len(a5) == 30 and all(r["plan_status"] == "not_run_failed_verification" for r in a5))
        n20 = [r for r in p["rows"] if r["plan_status"] == "not_run_N_below_20"]
        check("(1) %s: 20-step rule rows (4 rungs x 5 methods, D = 50)" % part,
              len(n20) == 20 and all(r["D"] == 50.0 and r["N"] < 20 for r in n20))
        cov = [x for t in p["tasks"] for x in t["rows"]]
        runs = sorted(r["id"] for r in p["rows"] if r["plan_status"] == "run")
        check("(1) %s: tasks cover every run row once" % part, sorted(cov) == runs and len(cov) == len(set(cov)))
        check("(1) %s: dt N = t_f" % part, all(abs(r["dt"] * r["N"] - r["t_f"]) < 1e-12 * r["t_f"] for r in p["rows"]))
        check("(1) %s: t_f = min(8, 1/(2 nu))" % part,
              all(abs(c["t_f"] - min(8.0, 1.0 / (2 * c["mu"]))) < 1e-15 for c in p["cases"].values()))


def t_resume():
    tmp = tempfile.mkdtemp(prefix="s8t3_")
    try:
        p = S.build_plan(COEF, CAL, "lambda0")
        rid = p["rows"][0]["id"]
        d1, k1 = S.new_attempt(tmp, rid)
        d2, k2 = S.new_attempt(tmp, rid)
        check("(2) attempts a1, a2 distinct", (k1, k2) == (1, 2) and d1 != d2 and os.path.isdir(d1) and os.path.isdir(d2))
        check("(2) not finished before end.json", not S.finished(tmp, rid))
        S.finish(tmp, rid, 2, dict(status="ok"))
        e = S.rjson(os.path.join(tmp, "runs", rid, "end.json"))
        check("(2) finished after end.json; attempt recorded", S.finished(tmp, rid) and e["attempt_dir"] == "a2")
        t = [x for x in p["tasks"] if rid in x["rows"]][0]
        check("(2) task_done only when all its rows are finished", S.task_done(tmp, t) == all(
            S.finished(tmp, x) for x in t["rows"]))
        check("(2) wall_limit is not terminal", "wall_limit" not in S.TERMINAL and "crash" not in S.TERMINAL)
    finally:
        shutil.rmtree(tmp)


def t_price():
    prices = {"f": 1e-3, "L_apply": 2e-3, "solve_r": 1e-3, "gmres_it_r": 4e-3, "norm[n=10]": 1e-5, "axpy[n=10]": 1e-5}
    led = {"main|f": 10, "pass|f_fd": 5, "main|fdnorm[n=10]": 4, "einv|solve_r": 3, "einv|gmres_it_r": 30,
           "einv|vcycle_r": 30, "start|f": 100, "main|axpy[n=10]": 7}
    main, start = P.split_counts(led)
    C, miss = P.price(main, prices)
    want = (15 * 1e-3 + 4 * 1e-5 + 3 * 1e-3 + 30 * 4e-3 + 7 * 1e-5) / 1e-3
    check("(3) C by hand (aliases, start out, INFO out)", miss == [] and abs(C - want) < 1e-12 * want, (C, want))
    check("(3) C = ledger3d.price_run", abs(P.price_check(main, prices) - C) < 1e-12 * C)
    Cs, _ = P.price(start, prices)
    check("(3) C_start", abs(Cs - 100.0) < 1e-12)
    m2 = dict(main)
    m2[("main", "hv")] = 1
    C2, miss2 = P.price(m2, prices)
    check("(3) unpriced key -> C None", C2 is None and miss2 == ["hv"])


def _row(D, part, m, i, dt, err, C, st="ok", halved=0, plan="run"):
    return dict(id=S.row_id(D, part, m, i), D=D, part=part, method=m, rung=i, courant=0.6 / (1.4 ** i), N=int(1 / dt), dt=dt,
                plan_status=plan, status=st, err_l2=err, err_linf=err, C=C, steps_halved=halved,
                dt_rho_Lmu_t0=10 * dt, C_rel_diff=0.0)


def t_tables():
    rows = []
    for i in range(10):
        dt = 0.01 / (1.4 ** i)
        rows.append(_row(2.0, "lambda0", "HERM31", i, dt, 1.0e6 * dt ** 5, 100.0 / dt, halved=(1 if i < 3 else 0)))
        rows.append(_row(2.0, "lambda0", "SBDF4", i, dt, 50.0 * dt ** 4, 30.0 / dt))
        rows.append(_row(2.0, "lambda0", "ARK5", i, dt, None, None, st="not_run_failed_verification",
                         plan="not_run_failed_verification"))
    sl = {s["method"]: s for s in P.slope_rows(rows)}
    h = sl["HERM31"]
    check("(4) HERM slope 5 without the 3 halved runs", h["slope"] is not None and abs(h["slope"] - 5) < 1e-9 and
          h["n_left_out_recomputed"] == 3, (h["slope"], h["n_points"]))
    pts = [r for r in rows if r["method"] == "SBDF4" and 1e-11 < r["err_l2"] < 1e-2]
    check("(4) SBDF4 slope 4 over the window", abs(sl["SBDF4"]["slope"] - 4) < 1e-9 and sl["SBDF4"]["n_points"] == len(pts))
    check("(4) ARK5: no slope", sl["ARK5"]["slope"] is None)
    lim = P.limits_rows(rows)[0]
    check("(4) limits: largest Courant without halving = rung 3, smallest with = rung 2",
          abs(lim["courant_max_no_halving"] - 0.6 / 1.4 ** 3) < 1e-12 and abs(lim["courant_min_with_halving"] - 0.6 / 1.4 ** 2) < 1e-12)
    mt = [m for m in P.matched_rows(rows) if m["target"] == 1e-8]
    hb = min((r for r in rows if r["method"] == "HERM31" and r["err_l2"] <= 1e-8), key=lambda r: r["C"])
    sb = min((r for r in rows if r["method"] == "SBDF4" and r["err_l2"] <= 1e-8), key=lambda r: r["C"])
    m4 = [m for m in mt if m["method"] == "SBDF4"][0]
    check("(4) matched ratio at 1e-8", abs(m4["ratio_to_herm"] - sb["C"] / hb["C"]) < 1e-12 and
          m4["comparator_cheaper"] == (sb["C"] < hb["C"]), (m4["ratio_to_herm"],))
    chk = P.checks(rows)
    check("(5) checks: group count 10 OK, all finite", chk["ok"], chk["fails"])
    bad = [dict(r) for r in rows]
    bad[0]["err_l2"] = float("nan")
    bad[1]["C"] = float("inf")
    chk2 = P.checks(bad)
    check("(5) checks catch nan error and inf C (isfinite)", not chk2["ok"] and len(chk2["fails"]) == 2, chk2["fails"])
    chk3 = P.checks(rows[:-1])
    check("(5) checks catch a group count != 10", not chk3["ok"])


def main():
    t_plan()
    t_resume()
    t_price()
    t_tables()
    print("test_s8_stage3: %s" % ("ALL OK" if not FAILS else "FAILED %s" % FAILS), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
