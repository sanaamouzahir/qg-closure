"""test_s8_stage4.py -- pure-python / numpy checks of the Stage 4 (d = 3) bookkeeping (no jax): the plan (D = 0.01, 2, 10,
50; rungs = Stage 2's d = 3 report; lambda0 = 4.72; Enright only in the lambda0+mu plan; ARK5 / 20-step rows; every run
row in exactly one task; long tasks), the task sets (price / long / short / pace rungs) and the residual record of
rejected full steps (ResHook on a fake scheme: pass-0 share, exact residual through cold solves, solve records moved out
of prob.solves, shares sum to 1, the Stage 3 update share unchanged)."""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s8_stage4 as S4  # noqa: E402
import s8_stage3 as S3  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


COEF = {"3:%g" % D: dict(mu=mu) for D, mu in ((0.01, 0.0027714134152803565), (2.0, 0.5542826830560712),
                                              (10.0, 2.7714134152803562), (50.0, 13.857067076401782))}
CAL = dict(s0=13.898266870496183, dx=0.09817477042468103)          # Stage 2 calib 3:R
N3 = {0.01: [1888, 2517, 3579, 5148, 7168, 10296, 14336, 20224, 28314, 40448],
      2.0: [142, 190, 269, 387, 539, 774, 1078, 1521, 2129, 3041], 10.0: [29, 38, 54, 78, 108, 155, 216, 305, 426, 609],
      50.0: [6, 8, 11, 16, 22, 31, 44, 61, 86, 122]}


def t_plan():
    want = {"lambda0": (240, 180), "lambda0+mu": (280, 216)}
    for part in S3.PARTS:
        p = S3.build_plan(COEF, CAL, part)
        check("(1) %s rows / runs" % part, (p["n_rows"], p["n_run"]) == want[part], (p["n_rows"], p["n_run"]))
        check("(1) %s rungs = Stage 2 d = 3" % part,
              all([r["N"] for r in p["cases"]["%g" % D]["rungs"]] == N3[D] for D in N3))
        check("(1) %s lambda0 4.72, t_f = min(8, 1/(3 nu))" % part, all(
            c["lambda0"] == 4.72 and abs(c["t_f"] - min(8.0, 1.0 / (3 * c["mu"]))) < 1e-15 for c in p["cases"].values()))
        lad = [t for t in p["tasks"] if t["kind"] == "lad"]
        check("(1) %s ladder tasks: 4 D x %d kinds + 8 refs" % (part, 4 if part == "lambda0+mu" else 3),
              len(lad) == 4 * (4 if part == "lambda0+mu" else 3) and len(p["tasks"]) == len(lad) + 8, len(lad))
        check("(1) %s ladders run coarsest rung first" % part, all(t["rungs"] == sorted(t["rungs"]) for t in lad))
        os.environ["S8_PACE_STEPS"] = "200"
        try:
            pp = S3.build_plan(COEF, CAL, part)
        finally:
            del os.environ["S8_PACE_STEPS"]
        n_enr = sum(1 for t in pp["tasks"] if t["kind"] == "enr")
        check("(1) %s pace plan: per-rung tasks, Enright %d" % (part, n_enr), n_enr == (36 if part == "lambda0+mu" else 0))
        a5 = [r for r in p["rows"] if r["method"] == "ARK5"]
        check("(1) %s ARK5 rows dropped" % part, len(a5) == 40 and all(r["plan_status"] == "not_run_failed_verification" for r in a5))
        nm = 6 if part == "lambda0+mu" else 5
        n20 = [r for r in p["rows"] if r["plan_status"] == "not_run_N_below_20"]
        check("(1) %s 20-step rows = 4 x %d" % (part, nm), len(n20) == 4 * nm and all(r["D"] == 50.0 for r in n20), len(n20))
        cov = [x for t in p["tasks"] for x in t["rows"]]
        runs = sorted(r["id"] for r in p["rows"] if r["plan_status"] == "run")
        check("(1) %s every run row in one task" % part, sorted(cov) == runs and len(cov) == len(set(cov)))
        lg = [t for t in p["tasks"] if t["long"]]
        check("(1) %s long tasks: ladders whose largest rung exceeds S8_LONG_S" % part,
              all(t["kind"] == "lad" and t["fit_s"] > S4.LONG_S for t in lg) and all(t["fit_s"] <= S4.LONG_S for t in p["tasks"] if t["kind"] == "lad" and not t["long"]), [t["task"] for t in lg])


def t_sets():
    tmp = tempfile.mkdtemp(prefix="s8t4_")
    old = dict(os.environ)
    try:
        os.environ["S8_PART"] = "lambda0+mu"
        p = S3.build_plan(COEF, CAL, "lambda0+mu")
        S3.wjson(os.path.join(tmp, "plan.json"), p)
        for ts in ("all", "long", "short", "price"):
            os.environ["S8_TASKSET"] = ts
            ids = S4._taskset_only(tmp).split(";")
            pr = [x for x in ids if x.startswith("price:")]
            rest = [x for x in ids if not x.startswith("price:")]
            nl = sum(1 for t in p["tasks"] if t["long"])
            DL = set(t["D"] for t in p["tasks"] if t["kind"] != "ref" and t["long"])
            DS = set(t["D"] for t in p["tasks"] if t["kind"] != "ref" and not t["long"])
            rl = sum(1 for t in p["tasks"] if t["kind"] == "ref" and t["D"] in DL)
            rs = sum(1 for t in p["tasks"] if t["kind"] == "ref" and t["D"] in DS)
            ns = sum(1 for t in p["tasks"] if t["kind"] != "ref" and not t["long"])
            want = dict(all=len(p["tasks"]), long=nl + rl, short=ns + rs, price=0)[ts]
            if ts == "long":
                check("(2) long: the refs of the long D's go with their ladders", all(
                    ("ref:%g:h" % D) in ids and ("ref:%g:h2" % D) in ids for D in DL), sorted(DL))
            check("(2) taskset %s: %d tasks + 4 prices" % (ts, want), len(rest) == want and len(pr) == 4, (len(rest), len(pr)))
        os.environ["S8_TASKSET"] = "all"
        os.environ["S8_PACE_STEPS"] = "200"
        S3.wjson(os.path.join(tmp, "plan.json"), S3.build_plan(COEF, CAL, "lambda0+mu"))
        os.environ["S8_PACE_RUNGS"] = "0.01:0;50:9"
        ids = S4._taskset_only(tmp).split(";")
        check("(2) pace rungs: 4 tasks per (D, rung) + 2 prices",
              sorted(ids) == sorted(["herm:0.01:0", "ark4:0.01:0", "ms:0.01:0", "enr:0.01:0", "herm:50:9", "ark4:50:9",
                                     "ms:50:9", "enr:50:9", "price:0.01", "price:50"]), ids)
    finally:
        os.environ.clear()
        os.environ.update(old)
        shutil.rmtree(tmp)


class _L:
    def __init__(self, solves):
        self.solves = solves

    def solve(self, g, v, dt):                             # (I - g dt A) w = v with A = -1: w = v / (1 + g dt)
        self.solves.append(dict(vcycles=3, rel_true=1e-15))
        return v / (1.0 + g * dt), 3


class _Sch:
    def __init__(self):
        self.prob_raw = type("P", (), {})()
        self.prob_raw.solves = [dict(vcycles=0, rel_true=1e-10)]
        self.L = _L(self.prob_raw.solves)
        self._kern = {"polecomb": lambda w1, w2, c1, c2: c1 * w1 + 2.0 * np.real(c2 * w2)}


def t_hook():
    from integrators.scheme import rhem3 as R3       # noqa: F401  (pole constants only; pure python at import?)
    sch = _Sch()
    S4._SCH["sch"] = sch
    w = np.array([0.0125, 0.013, 0.013, 0.0125, 8.3e-5]).reshape(5, 1, 1)
    h = S4.ResHook(np, w, None)
    u = np.ones((5, 4, 4)) * np.array([1.0, 0.3, 0.3, 0.0, 150.0]).reshape(5, 1, 1)
    d0 = np.ones((5, 4, 4)) * 1e-7
    d1 = d0.copy() * 0.1
    d1[4] = 0.0
    v = u * 1.01
    h(dict(ev="begin", kind="full", h=1e-3, t1=1e-3))
    S4._CAP.update(v=v, dt=1e-3)
    h(dict(ev="pass", kind="full", k=0, u=u, d=d0, nd=1e-7, q=None))
    h(dict(ev="pass", kind="full", k=1, u=u, d=d1, nd=1e-8, q=0.1))
    h(dict(ev="end", kind="full", ok=False, reason="rate_gt1"))
    row = h.rows[-1]
    check("(3) Stage 3 update share kept (E = 0 at the last pass)", row["share_E"] == 0.0 and abs(
        row["share_rho"] + row["share_mom"] - 1) < 1e-12)
    p0 = row["pass0_update"]
    check("(3) pass-0 share recorded, sums to 1, E > 0", p0["share_E"] > 0 and abs(p0["share_sum"] - 1) < 1e-12)
    ex = row["exact_residual_last_pass"]
    y = sch._kern["polecomb"](v / (1 + R3.G1 * 1e-3), v / (1 + R3.G2 * 1e-3), R3.C1, R3.C2)
    R = u - y
    w2 = w * w
    s = [float(np.sum(w2[i] * R[i] ** 2) * 16) for i in range(5)]
    check("(3) exact residual share by hand", abs(ex["share_E"] - s[4] / sum(s)) < 1e-12 and abs(ex["share_sum"] - 1) < 1e-12,
          (ex["share_E"], s[4] / sum(s)))
    check("(3) the record's 2 solves moved out of prob.solves", len(sch.prob_raw.solves) == 1 and len(ex["solves"]) == 2)


def t_ladder():
    L = dict(target=1e-11, done=[], stop=None)
    S4._ladder_step(L, 0, 1e-6, "ok", False)
    check("(4) rung 0: no stop", L["stop"] is None)
    S4._ladder_step(L, 1, 4e-7, "ok", False)
    check("(4) factor 2.5 gain: no stop", L["stop"] is None)
    S4._ladder_step(L, 2, 3e-7, "ok", False)
    check("(4) gain 1.33 < 2: stop no_factor2_gain", L["stop"] and L["stop"]["reason"] == "no_factor2_gain")
    L = dict(target=1e-11, done=[], stop=None)
    S4._ladder_step(L, 0, 5e-12, "ok", False)
    check("(4) eps < target: stop target_reached", L["stop"]["reason"] == "target_reached")
    L = dict(target=2e-10, done=[], stop=None)
    S4._ladder_step(L, 0, 1e-9, "ok", False)
    S4._ladder_step(L, 1, 1.5e-10, "ok", False)
    check("(4) target = reference floor when larger", L["stop"]["reason"] == "target_reached")
    L = dict(target=1e-11, done=[], stop=None)
    S4._ladder_step(L, 0, None, "inadmissible", False)
    S4._ladder_step(L, 1, None, "nonfinite", False)
    check("(4) failed / inadmissible rungs before the first eps: no stop", L["stop"] is None)
    S4._ladder_step(L, 2, 1e-6, "ok", False)
    S4._ladder_step(L, 3, None, "nonfinite", False)
    check("(4) failed rung after a measured eps stops the ladder", L["stop"]["reason"] == "rung_failed")
    L = dict(target=1e-11, done=[], stop=None)
    S4._ladder_step(L, 0, None, "nonfinite", False)
    S4._ladder_step(L, 1, None, "nonfinite", True)
    check("(4) every rung failed: stop at the finest", L["stop"]["reason"] == "rung_failed" and L["stop"]["rung"] == 1)
    L = dict(target=1e-11, done=[], stop=None)
    S4._ladder_step(L, 0, 1e-6, "ok", False)
    S4._ladder_step(L, 1, 1e-7, "ok", True)
    check("(4) finest rung reached", L["stop"]["reason"] == "finest_rung_reached")
    tmp = tempfile.mkdtemp(prefix="s8t4l_")
    try:
        t = dict(kind="lad", rows=["a_r0", "a_r1", "a_r2"])
        os.makedirs(os.path.join(tmp, "runs", "a_r0"))
        S3.wjson(os.path.join(tmp, "runs", "a_r0", "end.json"), dict(status="ok"))
        check("(4) ladder task not done with open rungs", not S3.task_done(tmp, t))
        S3.wjson(os.path.join(tmp, "ladders", "L.json"), dict(skipped=["a_r1", "a_r2"]))
        check("(4) ladder task done when the rest is skipped (resume: stopped ladder stays stopped)", S3.task_done(tmp, t))
    finally:
        shutil.rmtree(tmp)


def t_pace_guard():
    old = dict(os.environ)
    try:
        os.environ["S8_PACE_STEPS"] = "200"
        root = "/orcd/scratch/orcd/010/sanaamz/section8_stage4_20261228"
        ok = [root + "/pace_1_pace/run_L0", root + "/pace_1_pace/run_L0mu"]   # the job's exact layout (OUTB/run_*)
        check("(5) pace guard accepts the job layout OUTB/run_L0[mu]", all(S4._pace(x) == 200 for x in ok))
        bad = 0
        for x in (root + "/run_1_short/run_L0", root + "/run_1_long/run_L0mu"):
            try:
                S4._pace(x)
            except SystemExit:
                bad += 1
        check("(5) pace guard refuses production OUTs", bad == 2)
        del os.environ["S8_PACE_STEPS"]
        check("(5) no pace steps: 0 anywhere", S4._pace(root + "/run_1_short/run_L0") == 0)
    finally:
        os.environ.clear()
        os.environ.update(old)


def t_est_json():
    import json as _j
    tmp = tempfile.mkdtemp(prefix="s8t4e_")
    old = dict(os.environ)
    try:
        f = os.path.join(tmp, "est.json")
        _j.dump({"HERM31|lambda0+mu": 0.2, "HERM31|lambda0+mu|0.01|0": 0.9, "SBDF4|lambda0+mu|0.01|0": 0.1,
                 "ref": 0.04, "_note": "x"}, open(f, "w"))
        os.environ["S8_EST_JSON"] = f
        e = S4._est_table()
        check("(6) per-rung key wins, method|part key elsewhere", S4._est(e, "HERM31", "lambda0+mu", 0.01, 0) == 0.9
              and S4._est(e, "HERM31", "lambda0+mu", 0.01, 5) == 0.2 and S4._est(e, "HERM31", "lambda0+mu", 2, 0) == 0.2)
        check("(6) ms = sum of its per-rung methods when present", abs(S4._est(e, "ms", "lambda0+mu", 0.01, 0) - 0.1) < 1e-15
              and S4._est(e, "ms", "lambda0+mu", 2, 3) == S4.EST3[("ms", "lambda0+mu")])
        check("(6) ref seconds per step from the file", S4.REF_S_PER_STEP == 0.04)
        p = S3.build_plan(COEF, CAL, "lambda0+mu")
        lh = [t for t in p["tasks"] if t["task"] == "lad:herm:0.01"][0]
        check("(6) ladder rung 0 estimate uses the per-rung key", abs(lh["rung_est_s"][0] - (S3.EST_START_S + lh_N(p) * 0.9)) < 1e-6)
    finally:
        os.environ.clear()
        os.environ.update(old)
        S4.REF_S_PER_STEP = 0.03
        S4._est_table()


def t_long_d():
    old = dict(os.environ)
    try:
        os.environ["S8_LONG_D"] = "0.01"
        p = S3.build_plan(COEF, CAL, "lambda0+mu")
        lg = [t for t in p["tasks"] if t["long"]]
        check("(7) S8_LONG_D 0.01: exactly the D = 0.01 ladders are long", len(lg) == 4 and all(t["D"] == 0.01 and t["kind"] == "lad" for t in lg),
              [t["task"] for t in lg])
    finally:
        os.environ.clear()
        os.environ.update(old)


def lh_N(p):
    return [r for r in p["cases"]["0.01"]["rungs"] if r["status"] == "run"][0]["N"]


def main():
    t_long_d()
    t_est_json()
    t_pace_guard()
    t_plan()
    t_ladder()
    t_sets()
    t_hook()
    print("test_s8_stage4: %s" % ("ALL OK" if not FAILS else "FAILED %s" % FAILS), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
