"""test_s8_arms.py -- pure-python checks of the arm bookkeeping (no jax; the job's CPU pre-flight and the laptop).  The
numerical checks (switch off = Stage 3 bitwise, cache on: difference + set-up counts, tol / budget arms live) run in the
WSL CPU smoke test_s8_arms_smoke.py on the real modules.
Checks: (1) arms: names, one change each (the bundle declared), parts, production list; (2) filter_plan: every arm keeps
only HERM rows (26 per part; the c arms the 4 Stage 3 budget-rejection rows), tasks = the kept rows exactly once, no
reference / comparator task, the other run rows 'not_run_arm', rows otherwise equal Stage 3's; (3) the run count
(268); (4) the ledger helper _info counts like Ledger.info (component, inside atomic); (5) the price OUT and unit
folder names; (6) Stage 3's module state is not changed by importing s8_arms."""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s8_stage3 as S  # noqa: E402

B0, F0, H0 = S.build_plan, S.finish, S.herm_build
import s8_arms as A  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


COEF = {"2:%g" % D: dict(mu=mu) for D, mu in ((0.01, 0.003961803433981585), (2.0, 0.7923606867963169),
                                              (10.0, 3.9618034339815846), (50.0, 19.80901716990792))}
CAL = dict(s0=13.907513936006573, dx=0.09817477042468103)


def t_import():
    check("import leaves s8_stage3 unpatched", S.build_plan is B0 and S.finish is F0 and S.herm_build is H0)


def t_arms():
    s = A.ARMS
    check("production arms", A.PRODUCTION == ("a_cache", "b_tol3e-9", "b_tol3e-8", "b_tol3e-7", "c_B40", "c_B80",
                                              "ab_cache_tol3e-9", "ab_cache_tol3e-8", "ab_cache_tol3e-7"), A.PRODUCTION)
    for k, v in s.items():
        n = int(bool(v["cache"])) + int(v["tol"] is not None) + int(v["budget"] is not None)
        want = 0 if k == "off" else (2 if v["bundle"] else 1)
        check("arm %s: %d change(s)" % (k, want), n == want, n)
    check("off arm all switches off, not production", not s["off"]["production"] and not s["off"]["cache"])
    check("cache arms only L_lambda0 + L_mu", all(v["parts"] == ("lambda0+mu",) for v in s.values() if v["cache"]))
    check("tolerances", sorted(v["tol"] for v in s.values() if v["tol"] and not v["bundle"]) == [3e-9, 3e-8, 3e-7])
    check("budgets", sorted(v["budget"] for v in s.values() if v["budget"]) == [40, 80])
    check("budget rows", A.BUDGET_ROWS == {"lambda0": ((2.0, 4), (10.0, 8)), "lambda0+mu": ((2.0, 0), (10.0, 0))})


def t_filter():
    tot = 0
    for part in S.PARTS:
        p = S.build_plan(COEF, CAL, part)
        for arm in A.PRODUCTION + ("off",):
            if part not in A.ARMS[arm]["parts"]:
                continue
            f = A.filter_plan(p, arm)
            run = [r for r in f["rows"] if r["plan_status"] == "run"]
            want = 26 if A.ARMS[arm]["rows"] == "all" else 2
            check("%s %s: %d HERM rows" % (arm, part, want), len(run) == want and all(r["method"] == "HERM31" for r in run),
                  len(run))
            ids = [x for t in f["tasks"] for x in t["rows"]]
            check("%s %s: tasks cover the kept rows once" % (arm, part), sorted(ids) == sorted(r["id"] for r in run))
            check("%s %s: only herm tasks" % (arm, part), all(t["kind"] == "herm" for t in f["tasks"]))
            st3 = {r["id"]: r for r in p["rows"]}
            same = all({k: v for k, v in r.items() if k != "plan_status"} ==
                       {k: v for k, v in st3[r["id"]].items() if k != "plan_status"} for r in f["rows"])
            moved = all(r["plan_status"] == st3[r["id"]]["plan_status"] or
                        (st3[r["id"]]["plan_status"] == "run" and r["plan_status"] == "not_run_arm") for r in f["rows"])
            check("%s %s: rows = Stage 3's, only run -> not_run_arm" % (arm, part), same and moved)
            check("%s %s: plan json-serialisable, arm recorded" % (arm, part), json.loads(json.dumps(f))["arm"]["name"] == arm)
            if arm != "off":
                tot += len(run)
            if A.ARMS[arm]["rows"] != "all":
                got = sorted((r["D"], r["rung"]) for r in run)
                check("%s %s: the budget-rejection rows" % (arm, part), got == sorted(A.BUDGET_ROWS[part]), got)
    check("run count 268", tot == 268, tot)


def t_ledger():
    from integrators.tools import ledger3d as LG
    led = LG.Ledger()
    with led.component("einv"):
        with led.atomic("solve_r"):
            A._info(led, "s8_setup_sym")
            led.info("solve_setup_r", 1)
    c = led.counts
    check("_info inside atomic, component einv", c.get(("einv", "s8_setup_sym")) == 1 and c.get(("einv", "solve_setup_r")) == 1
          and c.get(("einv", "solve_r")) == 1, c)


def t_names():
    check("unit dir", os.path.basename(A.unit_dir("/x", "b_tol3e-9", "lambda0+mu")) == "b_tol3e-9_L0mu")
    check("price dir", os.path.basename(A.price_dir("/x", "lambda0")) == "price_L0")
    check("in_arm", A.in_arm(A.ARMS["c_B40"], "lambda0", 10.0, 8) and not A.in_arm(A.ARMS["c_B40"], "lambda0", 10.0, 7))


def main():
    t_import()
    t_arms()
    t_filter()
    t_names()
    si = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    if si not in sys.path:
        sys.path.insert(0, si)
    t_ledger()
    print("test_s8_arms: %s" % ("ALL OK" if not FAILS else "FAILS %s" % FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
