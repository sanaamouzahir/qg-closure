"""test_rc_guard.py -- laptop test of the rate guard (remark b of TO_LANE_2D_005) and of leg A = the ARK4 arm at HERM's
finest N (remark c), with the leg check fed ONLY by artifacts the production code writes (FROM_LANE_2D_020):
  * job 31349861 stopped in the plan phase: rc_job.leg_a_check read rec['rc_legs'] from the reference record, but the
    record writer (smooth_flux_cmp/code/sfc.py, ref(): rec = dict(...)) keeps only named keys and never writes rc_legs or
    leg_A_guard.  The old version of this file built a fake record WITH rc_legs, so it could never see that.
  * here no record and no checkpoint is written by hand:
      - the reference record is the REAL record job 31349861 wrote (testdata/ref_record_LKHr1em2_64_job31349861.json,
        sha256 b2ceab49..., = SHA256_orcd.txt of that job); writer_keys proves its key set == the keys of sfc.py's
        rec = dict(...) (parsed from the production source), and that neither holds rc_legs / leg_A_guard;
      - the setup record is the REAL setup.json of job 31262213 (testdata/setup_LKHr1em2_64_job31262213.json, sha256
        5e2e9764..., = SHA256_ORCD_full of that job; h_RK3 / window / start sha equal to 31349861's);
      - the leg checkpoints are written by the PRODUCTION reference build, rc_legs.install_ref's build() -> rc_ckpt.march
        -> rc_ckpt.save (real keys, real folders RUN/rc_ref/<case>/<scheme>_<leg>), with the record's window and h_RK3;
        only the time stepper is a toy (u + dt sin u, numpy) in place of ARK4 (no JAX-Fluids problem on a laptop);
      - for guard_diff's consistency check the record's br-derived keys are set exactly as sfc.ref maps them
        (self_convergence = br['self_convergence'], diff_h2_vs_h4 = br['diff_coarse'], ...), from that real build.
  On 2b55b685, legA_real / legA_missing / legA_incomplete fail because leg_a_check finds 'legs none' in the record (the
  field read the writer never emits) -- the bug of job 31349861; guard_diff / deliver_row fail there because the
  functions do not exist.
    <wsl python> -B test_rc_guard.py        (env as test_rc_expected.py: PYTHONPATH, JAX_PLATFORMS=cpu, S5_CODE_ROOT)"""
import ast
import copy
import json
import os
import shutil
import sys
import tempfile
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "lecoanet_kh2d"))
S5 = os.path.dirname(HERE)
TD = os.path.join(HERE, "testdata")
REC_FIX = os.path.join(TD, "ref_record_LKHr1em2_64_job31349861.json")
SETUP_FIX = os.path.join(TD, "setup_LKHr1em2_64_job31262213.json")
SFC = os.path.join(S5, "smooth_flux_cmp", "code", "sfc.py")
RES = {}
TW, ACFL = 1.0, 355.1
LADDER = [547, 711, 1015, 1421]
GUARD_N = 1973
SMOKE = {0.01: (0.838, 1, 10), 0.02: (0.881, 1, 10), 0.03: (0.859, 1, 10), 0.04: (0.869, 1, 10), 0.05: (0.951, 1, 10)}
CASE = "LKHr1em2_64"


def check(name, fn):
    try:
        ok, info = fn()
    except Exception as ex:
        ok, info = False, dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]),
                               tail=traceback.format_exc().splitlines()[-3:])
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


# ------------------------------------------------------------------------------------------------ the real writers
def sfc_rec_keys():
    """the keyword names of rec = dict(...) in sfc.py's ref(): the record writer's key set, parsed from the source"""
    tree = ast.parse(open(SFC, encoding="utf-8").read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ref"][0]
    for n in ast.walk(fn):
        if (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and
                n.targets[0].id == "rec" and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "dict"):
            return sorted(k.arg for k in n.value.keywords)
    raise AssertionError("no rec = dict(...) in sfc.ref")


def t_writer_keys():
    """the real record (job 31349861) has exactly the keys sfc.ref writes; neither holds rc_legs / leg_A_guard"""
    keys = sfc_rec_keys()
    fx = sorted(json.load(open(REC_FIX)))
    ok = keys == fx and not ({"rc_legs", "leg_A_guard", "rk3_h4_cross_check"} & set(keys))
    return ok, dict(n_keys=len(keys), same=keys == fx, rc_legs_in_writer="rc_legs" in keys)


class _Prob(object):
    def norm(self, u):
        import numpy as np
        return float(np.linalg.norm(u))

    def admissible(self, u):
        return True


class _Toy(object):
    """stands in for ARK4 / ARK3 warm inside the production build: u' = sin u, forward Euler (numpy)"""
    def __init__(self, p):
        self.p, self.c, self._ws = p, dict(n_steps=0), {}

    def step(self, u, t, h):
        import numpy as np
        self.c["n_steps"] += 1
        return u + h * np.sin(u)


def real_run(stop_after=None, record_from_build=False, lam=0.01):
    """a RUN whose reference legs are written by the production build (rc_legs.install_ref -> rc_ckpt), with the real
    setup.json and the real reference record of job 31349861.  record_from_build: the record's br-derived keys set the
    way sfc.ref sets them from that build's output (for guard_diff's consistency check).  -> (run, br, error)"""
    import numpy as np
    import rc_legs as RL
    rj = J()
    c = lab(lam)
    assert c == CASE, c
    run = tempfile.mkdtemp(prefix="rcguard_")
    os.makedirs(os.path.join(run, "cases", c))
    shutil.copyfile(SETUP_FIX, os.path.join(run, "cases", c, "setup.json"))
    rp, _ = rj.ref_record(run, c)
    os.makedirs(os.path.dirname(rp))
    rec = json.load(open(REC_FIX))
    W, h = int(rec["window"]), float(rec["h_rk3"])
    sys.path.insert(0, os.path.join(S5, "fullT_group_meeting_plots_3d", "code"))
    import ft3d as FT
    sys.path.pop(0)

    class _Ref(Exception):
        pass
    L = types.SimpleNamespace(build_reference_ckpt=None, S=types.SimpleNamespace(Refused=_Ref))
    keep = dict(a4=RL.ark4_warm, a3=RL.ark3_warm, env={k: os.environ.get(k) for k in
                                                     ("LK_TASK", "LTJ_CASE_ROOT", "RC_REF_NO_RK3", "RC_REF_STOP_AFTER")})
    store = {}
    br, err = None, None
    try:
        RL.ark4_warm = RL.ark3_warm = _Toy
        RL.CAP["prob"] = _Prob()
        os.environ.update(LK_TASK="ref:" + c, LTJ_CASE_ROOT=os.path.join(run, "cases"), RC_REF_NO_RK3="1")
        os.environ.pop("RC_REF_STOP_AFTER", None)
        if stop_after:
            os.environ["RC_REF_STOP_AFTER"] = str(int(stop_after))
        build = RL.install_ref(L)
        u0 = np.linspace(0.1, 3.0, 5 * 8 * 16).reshape(5, 8, 16, 1)
        try:
            br = build(None, u0, h, W, [W], lambda cc, uu: store.__setitem__(cc, np.array(uu)),
                       lambda cc: store[cc], lambda u4, uo: dict(rel_l2=FT.rel_l2(u4, uo), scheme_norm=FT.rel_l2(u4, uo)),
                       lambda x: bool(np.all(np.isfinite(x))))
        except _Ref as ex:
            err = str(ex)
    finally:
        RL.ark4_warm, RL.ark3_warm = keep["a4"], keep["a3"]
        RL.CAP.pop("prob", None)
        for k, v in keep["env"].items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if record_from_build and br is not None:            # sfc.ref's own mapping of the build output br into rec
        own = {str(cc): dict(br["diff_fine"][str(cc)], part="extension") for cc in [W]}
        rec.update(wall_h4_s=br["wall_ref_s"], wall_h8_s=br["wall_fine_s"], wall_h2_s=br["wall_coarse_s"],
                   self_convergence=br["self_convergence"], order_h2_h4_h8=br["order"],
                   diff_h2_vs_h4=br["diff_coarse"], own_error_h4_vs_h8=own, own_error_at_T=own[str(W)])
    with open(rp, "w") as fh:
        json.dump(rec, fh)
    return run, br, err


def ckpt_plan():
    """the plan of the fixture case: HERM's ladder from the real setup.json (T_window, acfl_per_dt), ARK3 / ARK4 tasks at
    HERM's N (ruling 7)"""
    import rc_phys as RP
    rj = J()
    su = json.load(open(SETUP_FIX))
    tw, acfl = float(su["window_rule"]["T_window"]), float(su["acfl_per_dt"])
    rows = [dict(N=n, dt=dt, acoustic_cfl=cf, heat_r_cv=0.01, q_pred=RP.q_pred(cf)) for (n, dt, cf) in
            RP.herm_rungs(tw, acfl)]
    plan = dict(cases={CASE: dict(chi=0.01, lam=0.01, N=64, T_window=tw, acfl_per_dt=acfl, kappa_sigma=0.5,
                                  herm=copy.deepcopy(rows))},
                tasks=[], herm=dict(ladder={CASE: [r["N"] for r in rows]}, tasks=[]), herm_extra=dict(tasks=[]))
    rj.ark_at_herm(plan["tasks"], CASE, rows, "warm")
    return plan


def _stop(fn):
    try:
        fn()
    except J().LegAError as ex:
        return str(ex)
    return None


def t_legA_real():
    """legs written by the production build, the real record (no rc_legs in it): the plan check passes (leg A 1421, a leg
    at the guard's rung 1973); after the guard rewrite leg A = A_guard at 1973 with an ARK4 task there.  2b55b685: STOP
    'legs none' (it reads rec['rc_legs'])"""
    rj = J()
    run, br, err = real_run()
    try:
        plan = ckpt_plan()
        pre = rj.leg_a_check(run, plan, guard_ready=True)
        rj.guard_rewrite(plan, "warm")
        post = rj.leg_a_check(run, plan)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    p, q = pre[CASE], post[CASE]
    ok = (err is None and max(plan["herm"]["ladder"][CASE]) == GUARD_N and
          p["leg"] == "A" and p["leg_N"] == 1421 and p["guard_N"] == GUARD_N and
          p["ref_legs"] == dict(A=1421, B=2842, C=5684, A_guard=GUARD_N) and
          q["leg"] == "A_guard" and q["leg_N"] == q["herm_finest_N"] == GUARD_N and q["ark4_task"] and
          sorted(br["rc_legs"]) == sorted(p["ref_legs"]))
    return ok, dict(pre=(p["leg"], p["leg_N"], p.get("guard_N")), post=(q["leg"], q["leg_N"]), legs=p["ref_legs"])


def t_legA_missing():
    """the A_guard checkpoint removed (as a RUN built before 2b55b685 would be): the plan check STOPs naming the missing
    checkpoint (fail loudly, no fallback)"""
    rj = J()
    run, _br, _e = real_run()
    try:
        shutil.rmtree(os.path.join(run, "rc_ref", CASE, "ark4_A_guard"))
        e1 = _stop(lambda: rj.leg_a_check(run, ckpt_plan(), guard_ready=True))
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = bool(e1 and "leg A_guard (n 1973): checkpoint missing" in e1)
    return ok, dict(stop=(e1 or "")[:160])


def t_legA_incomplete():
    """the build interrupted at step 100 (RC_REF_STOP_AFTER, rc_ckpt status 'stopped'; the build refuses): the
    checkpoints exist but are not final -> the check STOPs 'INCOMPLETE', never reads n from an unfinished leg"""
    rj = J()
    run, _br, err = real_run(stop_after=100)
    try:
        e1 = _stop(lambda: rj.leg_a_check(run, ckpt_plan(), guard_ready=True))
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = bool(err and e1 and "checkpoint INCOMPLETE (k 100 of n 1421" in e1)
    return ok, dict(build=(err or "")[:80], stop=(e1 or "")[:160])


def t_legA_no_ark4():
    """a guarded ladder whose ARK4 arm stops below HERM's finest N (the 31262213 plan: ARK4 to 1421, HERM to 1973) -> STOP"""
    rj = J()
    run, _br, _e = real_run()
    try:
        plan = ckpt_plan()
        rj.guard_rewrite(plan, "warm")
        plan["tasks"] = [t for t in plan["tasks"] if not (t["scheme"] == "ark4" and t["N"] == GUARD_N)]
        err = _stop(lambda: rj.leg_a_check(run, plan))
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = bool(err and "no ARK4 rung task at HERM's finest N 1973" in err)
    return ok, dict(stop=(err or "")[:110])


def t_guard_diff():
    """|A_guard - B| at T restored from the two checkpoints == the number the production build computed in memory
    (br['leg_A_guard']['diff_vs_B_at_T'], the one the record dropped); |A - B| from the checkpoints == the record's"""
    rj = J()
    run, br, _e = real_run(record_from_build=True)
    try:
        g = rj.guard_diff(run, CASE)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    want = br["leg_A_guard"]["diff_vs_B_at_T"]["rel_l2"]
    ok = (g["consistent"] and g["A_guard"]["n"] == GUARD_N and g["A_guard"]["diff_vs_B_at_T_rel_l2"] == want and
          g["A_vs_B_rel_l2_ckpt"] == br["self_convergence"]["h2_vs_h4_at_T"]["rel_l2"] and want > 0)
    return ok, dict(A_guard_vs_B=g["A_guard"]["diff_vs_B_at_T_rel_l2"], build=want, consistent=g["consistent"])


def t_guard_diff_mismatch():
    """the real record of job 31349861 next to checkpoints that are NOT its arrays (the toy legs): |A - B| differs from
    the record's -> LegAError (a contradiction stops, never a reported number)"""
    rj = J()
    run, _br, _e = real_run()
    try:
        err = _stop(lambda: rj.guard_diff(run, CASE))
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = bool(err and "the checkpoints are not the record's arrays" in err)
    return ok, dict(stop=(err or "")[:120])


def t_deliver_row():
    """deliver's reference_legs.csv row: legs from the checkpoints (never empty); a missing checkpoint -> legs_error"""
    rj = J()
    run, _br, _e = real_run()
    try:
        r1 = rj.reference_legs_row(run, CASE)
        shutil.rmtree(os.path.join(run, "rc_ref", CASE, "ark4_B"))
        r2 = rj.reference_legs_row(run, CASE)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    ok = (json.loads(r1["legs"]) == dict(A=1421, A_guard=GUARD_N, B=2842, C=5684) and r1["legs_error"] is None and
          r1["scheme"] == "ark4" and r2["legs"] is None and "leg B (n 2842): checkpoint missing" in (r2["legs_error"] or ""))
    return ok, dict(legs=r1["legs"], err2=(r2["legs_error"] or "")[:90])


def t_config_same():
    """rc_config.json unchanged (its sha256 is in the launch line): build_config() text == the committed file"""
    rj = J()
    txt = rj.LJ.config_text(rj.build_config())
    same = open(rj.CONFIG, newline="").read() == txt
    return same, dict(same=same)


def main():
    for n, f in (("accept_lam01", t_accept_lam01), ("smoke_all", t_smoke_all), ("no_fire", t_no_fire),
                 ("legs_list", t_legs_list), ("writer_keys", t_writer_keys), ("legA_real", t_legA_real),
                 ("legA_missing", t_legA_missing), ("legA_incomplete", t_legA_incomplete),
                 ("legA_no_ark4", t_legA_no_ark4), ("guard_diff", t_guard_diff),
                 ("guard_diff_mismatch", t_guard_diff_mismatch), ("deliver_row", t_deliver_row),
                 ("config_same", t_config_same)):
        check(n, f)
    bad = [k for k, v in RES.items() if not v]
    print("test_rc_guard: %d checks, %d failed %s" % (len(RES), len(bad), bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
