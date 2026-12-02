"""test_rc_guard.py -- laptop test of the two design changes exposed by smoke 31262213 (FROM_LANE_2D_017 / 018):
 (b) remark b of TO_LANE_2D_005: the rate guard also fires when full_accepted / full_attempts < 0.5 for ANY lambda, and
     records which condition fired per lambda (rc_job.rate_guard_decide)
 (c) remark c: leg A = the ARK4 arm at HERM's finest N, by construction, after any guard rewrite: rc_legs builds a leg
     A_guard at the guard's CFL 0.18 rung (rc_phys.guard_rung, the formula the guard uses), the guard rewrite adds ARK3 /
     ARK4 tasks at the new N (rc_job.guard_rewrite), and rc_job.leg_a_check STOPs when leg A's N != HERM's finest N.
Numbers from smoke 31262213 (SMOKE.md section 2): 0.65 rung N 547, every lambda 1 of 10 full steps accepted, median rates
0.838 / 0.881 / 0.859 / 0.869 / 0.951; HERM's ladder 547 / 711 / 1015 / 1421, guard rung 1973 (T_window 1, acfl_per_dt
355.1 reproduces all five N).  A fake RUN holds only the reference records; no jax, no march.  Every check must FAIL on
dd3e0452 except config_same (a sanity check: no rate_guard_decide / guard_rewrite / leg_a_check / leg_list there).
    <wsl python> -B test_rc_guard.py        (env as test_rc_expected.py: PYTHONPATH, JAX_PLATFORMS=cpu, S5_CODE_ROOT)"""
import copy
import json
import os
import shutil
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "lecoanet_kh2d"))
RES = {}
TW, ACFL = 1.0, 355.1
LADDER = [547, 711, 1015, 1421]
GUARD_N = 1973
SMOKE = {0.01: (0.838, 1, 10), 0.02: (0.881, 1, 10), 0.03: (0.859, 1, 10), 0.04: (0.869, 1, 10), 0.05: (0.951, 1, 10)}


def check(name, fn):
    try:
        ok, info = fn()
    except Exception as ex:
        ok, info = False, dict(error="%s: %s" % (type(ex).__name__, ex), tail=traceback.format_exc().splitlines()[-3:])
    RES[name] = bool(ok)
    print("  %-17s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def J():
    import rc_job
    return rc_job


def lab(lam):
    import rc_phys as RP
    return RP.label(64, lam)


def herm_res(table):
    return {lab(l): dict(ok=True, N=547, rate_full_median=q, full_accepted=a, full_attempts=n)
            for l, (q, a, n) in table.items()}


def plan_cases(lams):
    return {lab(l): dict(chi=l, lam=l, N=64) for l in lams}


# ------------------------------------------------------------------------------------------------ (b) rate guard
def t_accept_lam01():
    """smoke 31262213, lambda 0.01 alone: rate 0.838 < 0.9 but 1 / 10 accepted -> must fire, by 'accept'"""
    r = J().rate_guard_decide(plan_cases([0.01]), herm_res({0.01: SMOKE[0.01]}))
    v = r["per_lambda"][lab(0.01)]
    ok = r["fired"] and r["fired_by"] == ["accept"] and v["accept_fired"] and not v["rate_fired"] and v["accept_frac"] == 0.1
    return ok, dict(fired=r["fired"], fired_by=r["fired_by"], lam01=v["fired_by"], frac=v["accept_frac"])


def t_smoke_all():
    """all five lambda of smoke 31262213: accept fires for every lambda, rate only for lambda 0.05 (0.951)"""
    r = J().rate_guard_decide(plan_cases(SMOKE), herm_res(SMOKE))
    per = {v["lam"]: v["fired_by"] for v in r["per_lambda"].values()}
    want = {0.01: ["accept"], 0.02: ["accept"], 0.03: ["accept"], 0.04: ["accept"], 0.05: ["rate", "accept"]}
    ok = (r["fired"] and r["fired_by"] == ["accept", "rate"] and per == want and
          sorted(r["measured_on"]) == sorted([lab(0.01), lab(0.05)]) and r["threshold"] == 0.9 and
          r["accept_threshold"] == 0.5)
    return ok, dict(fired_by=r["fired_by"], per=per)


def t_no_fire():
    """rates <= 0.9 and >= half accepted (5 / 10 is not < 0.5) -> no fire; a rate > 0.9 on an unmeasured lambda (0.02) does
    not fire either (the rate condition stays as ruled: lambda 0.01 / 0.05)"""
    tab = {0.01: (0.70, 8, 10), 0.02: (0.95, 5, 10), 0.05: (0.90, 6, 10)}
    r = J().rate_guard_decide(plan_cases(tab), herm_res(tab))
    tab2 = {0.01: (0.70, 8, 10), 0.05: (0.93, 7, 10)}
    r2 = J().rate_guard_decide(plan_cases(tab2), herm_res(tab2))
    ok = (not r["fired"] and r["fired_by"] == [] and r2["fired"] and r2["fired_by"] == ["rate"] and
          r2["per_lambda"][lab(0.05)]["fired_by"] == ["rate"])
    return ok, dict(no_fire=r["fired_by"], rate_only=r2["fired_by"])


# ------------------------------------------------------------------------------------------------ (c) leg A
def fake_plan(lams=(0.01, 0.05)):
    import rc_phys as RP
    rj = J()
    rows = [dict(N=n, dt=dt, acoustic_cfl=cf, heat_r_cv=0.01, q_pred=RP.q_pred(cf)) for (n, dt, cf) in
            RP.herm_rungs(TW, ACFL)]
    assert [r["N"] for r in rows] == LADDER, [r["N"] for r in rows]
    plan = dict(cases={}, tasks=[], herm=dict(ladder={}, tasks=[]), herm_extra=dict(tasks=[]))
    for l in lams:
        c = lab(l)
        plan["cases"][c] = dict(chi=l, lam=l, N=64, T_window=TW, acfl_per_dt=ACFL, kappa_sigma=0.5,
                                herm=copy.deepcopy(rows))
        plan["herm"]["ladder"][c] = list(LADDER)
        rj.ark_at_herm(plan["tasks"], c, rows, "warm")
    return plan


def fake_run(plan, with_guard_leg):
    import rc_legs as RL
    rj = J()
    run = tempfile.mkdtemp(prefix="rcguard_")
    for c in plan["cases"]:
        legs = RL.leg_list(LADDER[-1], GUARD_N if with_guard_leg else LADDER[-1], 64)
        p, _ = rj.ref_record(run, c)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            json.dump(dict(case=c, rc_legs={k: dict(n=n, dt=TW / n) for k, n in legs}), fh)
    return run


def t_legs_list():
    """rc_legs builds A at HERM's finest planned N and A_guard at the guard's rung, with the guard's own formula"""
    import rc_legs as RL
    import rc_phys as RP
    su = dict(acfl_per_dt=ACFL)
    N, Ng = RL.herm_n_min(su, TW), RL.guard_n(su, TW)
    legs = dict(RL.leg_list(N, Ng, 64))
    legs256 = dict(RL.leg_list(N, Ng, 256))
    ok = (N == 1421 and Ng == GUARD_N == RP.guard_rung(TW, ACFL)[0] and
          legs == dict(A=1421, B=2842, C=5684, A_guard=GUARD_N) and "C" not in legs256 and legs256["A_guard"] == GUARD_N
          and J().RATE_GUARD_CFL == RP.RATE_GUARD_CFL == 0.18)
    return ok, dict(N=N, Ng=Ng, legs64=legs, legs256=legs256)


def t_legA_guarded():
    """guard fired: ladder -> 711 / 1015 / 1421 / 1973, ARK3 + ARK4 tasks added at 1973, leg A = A_guard at 1973"""
    rj = J()
    plan = fake_plan()
    run = fake_run(plan, True)
    try:
        pre = rj.leg_a_check(run, plan, guard_ready=True)
        added = rj.guard_rewrite(plan, "warm")
        post = rj.leg_a_check(run, plan)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    c = lab(0.01)
    ok = (all(v["leg"] == "A" and v["leg_N"] == 1421 and v["guard_N"] == GUARD_N for v in pre.values()) and
          plan["herm"]["ladder"][c] == [711, 1015, 1421, GUARD_N] and
          added[c] == ["ark3_warm__%s__N%05d" % (c, GUARD_N), "ark4_warm__%s__N%05d" % (c, GUARD_N)] and
          all(v["leg"] == "A_guard" and v["leg_N"] == v["herm_finest_N"] == GUARD_N and v["ark4_task"] for v in
              post.values()) and
          len(plan["herm"]["tasks"]) == 8 and len(plan["herm_extra"]["tasks"]) == 8)
    return ok, dict(pre=pre[c]["leg"], ladder=plan["herm"]["ladder"][c], added=added[c], post=(post[c]["leg"],
                                                                                               post[c]["leg_N"]))


def t_legA_old_record():
    """a record without A_guard (as built on 9b61757d / dd3e0452: legs A, B, C only): the plan step STOPs before the smoke,
    and after a guard rewrite the check STOPs naming N 1973 (fail loudly, no fallback)"""
    rj = J()
    plan = fake_plan()
    run = fake_run(plan, False)
    e1 = e2 = None
    try:
        rj.leg_a_check(run, plan)                      # unguarded ladder: leg A 1421 == finest 1421 -> fine
        try:
            rj.leg_a_check(run, plan, guard_ready=True)
        except rj.LegAError as ex:
            e1 = str(ex)
        rj.guard_rewrite(plan, "warm")
        try:
            rj.leg_a_check(run, plan)
        except rj.LegAError as ex:
            e2 = str(ex)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = bool(e1 and "rate guard's rung N 1973" in e1 and e2 and "HERM's finest N 1973" in e2)
    return ok, dict(plan_stop=(e1 or "")[:110], smoke_stop=(e2 or "")[:110])


def t_legA_no_ark4():
    """a guarded ladder whose ARK4 arm stops below HERM's finest N (the 31262213 plan: ARK4 to 1421, HERM to 1973) -> STOP"""
    rj = J()
    plan = fake_plan()
    run = fake_run(plan, True)
    err = None
    try:
        rj.guard_rewrite(plan, "warm")
        plan["tasks"] = [t for t in plan["tasks"] if not (t["scheme"] == "ark4" and t["N"] == GUARD_N)]
        try:
            rj.leg_a_check(run, plan)
        except rj.LegAError as ex:
            err = str(ex)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = bool(err and "no ARK4 rung task at HERM's finest N 1973" in err)
    return ok, dict(stop=(err or "")[:110])


def t_config_same():
    """rc_config.json unchanged (its sha256 is in the launch line): build_config() text == the committed file"""
    rj = J()
    txt = rj.LJ.config_text(rj.build_config())
    same = open(rj.CONFIG, newline="").read() == txt
    return same, dict(same=same)


def main():
    for n, f in (("accept_lam01", t_accept_lam01), ("smoke_all", t_smoke_all), ("no_fire", t_no_fire),
                 ("legs_list", t_legs_list), ("legA_guarded", t_legA_guarded), ("legA_old_record", t_legA_old_record),
                 ("legA_no_ark4", t_legA_no_ark4), ("config_same", t_config_same)):
        check(n, f)
    bad = [k for k, v in RES.items() if not v]
    print("test_rc_guard: %d checks, %d failed %s" % (len(RES), len(bad), bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
