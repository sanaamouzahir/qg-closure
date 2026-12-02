"""test_j4_capt3.py -- laptop tests of S-cap-T3 (j4_capt3.py) on the REAL rhem3 / hermlocked / eq_passes / hn_inloop / v2_rec /
j4_sc / j4_ss / j4_cap modules and the numpy toy problem of integrators/tests (no jax, CPU):
 (1) the label additions, pure: rule a) (a Newton run that ends at maxit 20 with a finite residual <= 1e-10 gives the
     last iterate, rule 'newton_maxit20_last_1e-10', only when no 1e-11 label exists; the smallest residual wins; a
     non-finite deployed-map residual gives no label); the tight probe only where the present route failed, never a
     label; the T3 gate on sstop_variant.json; the rules count; b) the record columns
 (2) THE CAPTURE DOES NOT CHANGE A T3 RUN: the locked toy scheme with eq_passes' 'corr' loop (ALT, a firing correction)
     and S-stop's T3 wrappers (as in the child), marched without and with the capture (v2_rec.install + j4_cap's step
     wrapper, through a K.install chain): bit for bit (test_rhem3_phi_pretest.same), the T3 counters equal, T3 removes
     theta stops on the toy, theta_added 0; every third step captured
 (3) after_march with this file's columns (j4_cap.after_march, its step_scalars / capture_step swapped in memory and
     restored): c) |u_acc - u_0| on every step (labelled or not), b) label residual / |e| on every record == numpy,
     a rule-a label writes its arrays with ustar_rule 'newton_maxit20_last_1e-10'; HERM scalars only
 (4) plan and commands: 9 runs; each capture command == S-stop's A3 command (j4_ss.cmd_ss) with this file as the script
     + S-cap's flags (--held-out on KHk0p0336_64 only); HERM == S-cap's HERM command with this file as the script;
     outputs under NIGHT/cap_t3; the references of check 1 = S-stop's A3 folder / the ladder's HERM; smoke items (the
     capture smoke with --tight-probe and steps 21, 24, 27, 30; the T3 check with --check; HERM 7 steps); out_guard;
     missing references stop (exit 2); the child's arguments parse; wrong stencil / variant refused
 (5) the estimate on the laptop copy of S-stop A3's passes.csv of KHk0p0336_64 N 192, when present (record only
     otherwise)
 (6) the gate inputs as the production writers wrote them: S-stop's own folder ($NIGHT/sstop in the job, required when
     its DONE exists; else the laptop copy): sstop_guard on the real ss_table.csv, ref_dir on the seven A3 runs, the T3
     gate on each real sstop_variant.json (j4_ss.run_child's file; spoiled copies fail), the estimate on the seven real
     passes.csv (records per rung, 30.84 GB)
    python -B test_j4_capt3.py"""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_capt3 as CT  # noqa: E402  (j4_cap, j4_ss -> j4_sc -> j4_sx -> hn_inloop; no jax)

CAP, SS, SC, SX, HI = CT.CAP, CT.SS, CT.SC, CT.SX, CT.HI
TESTS = os.path.join(HI.SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
import eq_passes as EP  # noqa: E402
import v2_rec as VR  # noqa: E402
import test_j4_ss as TSS  # noqa: E402  (S-stop's toy correction, unchanged)

G10P = dict(preset="g10p")
assert "jax" not in sys.modules, "the S-cap-T3 modules imported jax"
A3_COPY = [p for p in glob.glob("/mnt/c/Users/mouza/Downloads/solver_job_results_20261130/Sstop_31186380/runs/A3_*/*/"
                                "herm_lock6/KHk0p0336_64/N0192/plain/passes.csv") +
           glob.glob(r"C:\Users\mouza\Downloads\solver_job_results_20261130\Sstop_31186380\runs\A3_*\*\herm_lock6"
                     r"\KHk0p0336_64\N0192\plain\passes.csv")]


# ------------------------------------------------------------------------------------------------ (1) pure
def test_pure():
    u1, u2 = np.ones(3), 2 * np.ones(3)
    q = lambda **kw: dict(dict(src="present", status="maxit", res=5e-11, its=20, maxit=20, u=u1), **kw)   # noqa: E731
    assert CT.last_ok(q()) and not CT.last_ok(q(res=2e-10)) and not CT.last_ok(q(status="converged"))
    assert not CT.last_ok(q(its=7)) and not CT.last_ok(q(maxit=12, its=12)) and not CT.last_ok(q(res=float("nan")))
    assert not CT.last_ok(q(u=None)) and not CT.last_ok(q(status="gmres nonfinite"))
    assert CT.pick_last([q(res=8e-11), q(res=3e-11, u=u2, src="extra")])["u"] is u2 and CT.pick_last([q(res=1e-9)]) is None

    def present(calls, ok):
        def f(cap):
            cap.setdefault("_nk_calls", []).extend(calls)
            if ok:
                return u2, dict(method="newton", rule="newton_1e-11_root", label_ok=True, res_over_nu=1e-11, log={"newton": {}})
            return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, log={"picard": {}, "newton": {}})
        return f

    def nf(cap, u0):
        raise AssertionError("the extra start is not run on an accepted step (u_acc == u_last)")
    acc = lambda: dict(outcome="accepted", u_last=u1.copy(), u_acc=u1.copy(), keep={}, u0=None, nu=3.0)   # noqa: E731
    probes = []

    def probe(cap, ui):
        probes.append(1)
        ui["tight_probe"] = dict(status="maxit")
    # the present route labels: rule a) not used, no probe
    cap = acc()
    us, ui = CT.label_routes_t3(cap, present([q()], True), nf, lambda c, u: 1e-11, probe)
    assert us is u2 and ui["route"] == "present" and ui["rule"] == "newton_1e-11_root" and not probes
    assert cap["_label_info"]["rule"] == "newton_1e-11_root" and "_nk_calls" not in cap
    assert ui["newton_calls"] == [{k: v for k, v in q().items() if k != "u"}]
    # the present route fails, its Newton ended at maxit 20 with 5e-11: the last iterate, rule a), the probe logged
    cap = acc()
    us, ui = CT.label_routes_t3(cap, present([q()], False), nf, lambda c, u: 4e-11, probe)
    assert us is u1 and ui["route"] == "newton_last_iterate" and ui["rule"] == CT.RULE_LAST and ui["label_ok"]
    assert ui["res_over_nu"] == 4e-11 and ui["newton_res"] == 5e-11 and ui["kept_last"]["source"] == "present"
    assert probes == [1] and ui["tight_probe"]["status"] == "maxit"
    assert cap["_label_info"] == dict(rule=CT.RULE_LAST, route="newton_last_iterate", res_over_nu=4e-11, newton_res=5e-11)
    # above 1e-10: no label; a non-finite deployed-map residual: no label
    for calls, rf in (([q(res=3e-10)], lambda c, u: 1e-11), ([q()], lambda c, u: float("nan"))):
        cap = acc()
        us, ui = CT.label_routes_t3(cap, present(calls, False), nf, rf, None)
        assert us is None and ui["route"] is None and cap["_label_info"]["rule"] is None
    # pieces: the extra start runs (S-cap's rule); its own maxit run can give the rule-a label
    pcs = dict(outcome="rejected", u_last=u1.copy(), u_acc=u2.copy(), keep={}, u0=None, nu=3.0)

    def nf2(cap, u0):
        assert np.array_equal(u0, u2)
        cap.setdefault("_nk_calls", []).append(q(src="extra", res=2e-11, u=u0 + 1))
        return None, dict(status="maxit", res=2e-11, its=20)
    us, ui = CT.label_routes_t3(pcs, present([q(res=9e-11)], False), nf2, lambda c, u: 3e-11, None)
    assert np.array_equal(us, u2 + 1) and ui["kept_last"]["source"] == "extra" and ui["extra"]["run"]
    # the T3 gate
    good = dict(variant="T3", violations=0, gate_open_after_fire=0, counts=dict(theta_added=0), check=True,
                after_fire_logged=2, cross_check=dict(ok=True))
    assert CT.t3_ok(good, True, True)[0]
    for bad in (dict(variant="T1"), dict(violations=1), dict(counts=dict(theta_added=1)), dict(gate_open_after_fire=1),
                dict(cross_check=dict(ok=False)), dict(check=False), dict(after_fire_logged=0)):
        assert not CT.t3_ok(dict(good, **bad), True, True)[0], bad
    assert CT.t3_ok(dict(good, check=False, after_fire_logged=0))[0]
    assert not CT.t3_ok({})[0]
    assert CT.rules_count([dict(label_ok="1", ustar_rule="a"), dict(label_ok="0", ustar_rule=""),
                           dict(label_ok="1", ustar_rule=CT.RULE_LAST)]) == {"a": 1, CT.RULE_LAST: 1}
    r = CT.extra_record_cols(dict(norm_ustar_minus_u=2.0, norm_e_dep=4.0, norm_e_tight=0.0), 1.0)
    assert r == dict(label_res=1.0, label_res_over_norm_e=0.5, label_res_over_norm_e_dep=0.25,
                     label_res_over_norm_e_tight=None)
    print("ok (1) rule a) (maxit 20, finite residual <= 1e-10, only without a 1e-11 label, smallest residual, extra "
          "start on pieces); the probe only where the present route failed, never a label; T3 gate; rules count; record "
          "columns b)")


# ------------------------------------------------------------------------------------------------ (2) no change
def factory(box, cap=None, gain=TSS.GAIN_ACT):
    """the locked toy scheme with the 'corr' loop (ALT), S-stop's T3 wrappers as in the child; cap: dict -> the capture
    installed as in the child (a K.install chain: nof's step counter stand-in, v2_rec.install, j4_cap.install_acc)"""
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            SS.make_install_ss(EP.install_corr, "T3", box, False)(s, TSS.ToyCorr("ALT", 0.0, gain=gain))
            HL.install(s, HL.FLAGS_LOCK6)
            if cap is not None:
                recns = types.SimpleNamespace(cur=None, step_i=-1)
                step0, n = s.step, [-1]

                def step(S, dt, tight=False):
                    n[0] += 1
                    recns.step_i = n[0]
                    return step0(S, dt, tight=tight)
                s.step = step
                K = types.SimpleNamespace(install=lambda sch, rec, *a, **kw: sch)
                BOX = VR.install(K, CAP.want_every(3), pick=CAP.pick_cap)
                ACC = CAP.install_acc(K, BOX)
                K.install(s, recns)
                cap.update(BOX=BOX, ACC=ACC, sch=s)
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def toy_pair(rej, dt, gain=TSS.GAIN_ACT):
    b0, b1, cap = {}, {}, {}
    base = TP.march(factory(b0, None, gain), G10P, dt, reject=rej)
    x = TP.march(factory(b1, cap, gain), G10P, dt, reject=rej)
    return base, x, cap, b0, b1


def test_no_change():
    n_caps, n_fires, removed = 0, 0, 0
    for rej, dt in TSS.MARCHES:
        base, x, cap, b0, b1 = toy_pair(rej, dt)
        ok, why = TP.same(base, x)
        assert ok, (rej, dt, why)
        c0, c1 = base[0]._ss["cnt"], x[0]._ss["cnt"]
        assert c0 == c1 and c1["theta_added"] == 0 and c1["violations"] == 0, (c0, c1)
        assert b0["log"] == b1["log"]
        BOX, ACC = cap["BOX"], cap["ACC"]
        assert not BOX["err"] and not ACC["err"], (BOX["err"], ACC["err"])
        assert all(st % 3 == 0 for st in BOX["caps"])
        for st, c in BOX["caps"].items():
            assert sorted(c["keep"]) == CAP.pick_cap(c)
            n_fires += sum(1 for p in c["passes"] if p.get("net_on"))
        n_caps += len(BOX["caps"])
        removed += c1["theta_removed"]
    assert n_caps > 0 and n_fires > 0 and removed > 0, (n_caps, n_fires, removed)
    print("ok (2) the capture does not change a T3 run (%d toy marches, ALT, rejections injected): bit for bit, T3 counters "
          "and after-fire logs equal; %d captured steps, %d fires in them; T3 removed %d theta stops, added 0"
          % (len(TSS.MARCHES), n_caps, n_fires, removed))


# ------------------------------------------------------------------------------------------------ (3) after_march
def ns_child(root, **kw):
    d = dict(case="KHr_64", N=215, arm="LIN_ALT_g0.4", child="sc", stencil="A-L1", held_out=False, exit="on",
             every=3, budget=os.path.join(root, "budget"), cap_gb=32.0)
    d.update(kw)
    return argparse.Namespace(**d)


def test_after_march(root):
    base, x, cap, _, _ = toy_pair((2, 5), 0.1)
    BOX, ACC = cap["BOX"], cap["ACC"]
    calls = sorted(c["n_step_call"] for c in BOX["caps"].values())
    drop, last = {calls[1]}, {calls[2]}                 # one step without any label, one by rule a)

    def present(c):
        n = c["n_step_call"]
        if n in drop or n in last:
            c.setdefault("_nk_calls", []).append(dict(src="present", status="maxit", its=20, maxit=20,
                                                      res=(5e-11 if n in last else 1e-9), u=np.asarray(c["u_last"]) + 2e-3))
            return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, cls="M", log={"newton": {}})
        return np.asarray(c["u_last"], np.float64) + 1e-3, dict(method="newton", rule="newton_1e-11_root", label_ok=True,
                                                               res_over_nu=1e-11, cls="M", log={"newton": {}})

    def label(c):
        return CT.label_routes_t3(c, present, lambda c_, u: (None, {}), lambda c_, u: 7e-12, None)
    tight = lambda c, u: 0.5 * np.asarray(u, np.float64) + 0.25                     # noqa: E731
    s0, c0 = CAP.step_scalars, CAP.capture_step
    d = os.path.join(root, "run")
    os.makedirs(d)
    with CT.t3_columns():
        assert CAP.step_scalars is not s0 and CAP.capture_step is not c0
        st = CAP.after_march(ns_child(root), BOX, ACC, d, label_fn=label, tight_fn=tight)
    assert CAP.step_scalars is s0 and CAP.capture_step is c0, "the swapped functions were not restored"
    assert st["ok"] and st["size"]["granted"], st
    capdir = os.path.join(d, "cap")
    steps = {int(r["step"]): r for r in HI._rcsv(os.path.join(capdir, "steps.csv"))}
    recs = HI._rcsv(os.path.join(capdir, "records.csv"))
    nrec = 0
    for n, c in BOX["caps"].items():
        r = steps[n]
        am = CAP.nrmS(c["u_acc"] - c["u0"], None)
        assert abs(float(r["acc_minus_start"]) - am) <= 1e-8 * am, (n, r["acc_minus_start"], am)
        nc = c["n_step_call"]
        if nc in drop:
            assert r["label_ok"] == "0" and r["label_res"] in ("", None) and r["ustar_kept_last"] == "0"
            assert not os.path.exists(os.path.join(capdir, "step%05d.npz" % n))
            continue
        lres = (7e-12 if nc in last else 1e-11) * float(c["nu"])
        assert abs(float(r["label_res"]) - lres) <= 1e-8 * lres
        assert r["ustar_kept_last"] == str(int(nc in last)) and r["ustar_rule"] == (CT.RULE_LAST if nc in last else "newton_1e-11_root")
        fires = [p["k"] for p in c["passes"] if p.get("net_on")]
        if not fires:
            continue
        z = np.load(os.path.join(capdir, "step%05d.npz" % n))
        assert str(z["ustar_rule"]) == r["ustar_rule"] and abs(float(z["label_res"]) - lres) <= 1e-8 * lres
        us = z["ustar"]
        for rr in [x for x in recs if int(x["step"]) == n]:
            kp = c["keep"][int(rr["k"])]
            e_dep = us - kp["u"] - kp["d"]
            assert abs(float(rr["label_res_over_norm_e_dep"]) - lres / CAP.nrmS(e_dep, None)) <= 1e-8 * float(rr["label_res_over_norm_e_dep"])
            assert abs(float(rr["label_res_over_norm_e"]) - lres / CAP.nrmS(us - kp["u"], None)) <= 1e-8 * float(rr["label_res_over_norm_e"])
            nrec += 1
    assert nrec > 0
    d2 = os.path.join(root, "run_herm")
    os.makedirs(d2)
    with CT.t3_columns():
        st2 = CAP.after_march(ns_child(root, child="plain", arm="HERM", stencil=None), BOX, ACC, d2, label_fn=label,
                              tight_fn=tight)
    assert st2["ok"] and st2["size"]["bytes"] == 0
    assert all(r.get("acc_minus_start") not in ("", None) for r in HI._rcsv(os.path.join(d2, "cap", "steps.csv")))
    print("ok (3) after_march with c) |u_acc - u_0| on every step, b) label residual / |e| on %d records == numpy; a "
          "rule-a label writes its arrays (ustar_rule %s); no label: no array; HERM scalars only; the swapped "
          "functions restored" % (nrec, CT.RULE_LAST))


# ------------------------------------------------------------------------------------------------ (4) plan
def ns(night, **kw):
    d = dict(night=night, sstop="sstop", j2="j2r2", sc="sc", cf=None, cpus=16)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_plan(root):
    night = os.path.join(root, "night")
    a = ns(night)
    H = CT.job_dir(a)
    assert H == os.path.join(night, "cap_t3")
    P = CT.plan(a, H)
    assert len(P) == 9 and [x[1] for x in P] == ["cap"] * 7 + ["HERM"] * 2
    assert [(x[2], x[3]) for x in P] == CAP.CAP_RUNGS + CAP.HERM_RUNGS
    nort = lambda cm: [y for i, y in enumerate(cm) if cm[i - 1] != "--out-root"]          # noqa: E731
    for tid, kind, c, N, cmd, env, base in P:
        assert base.startswith(H + os.sep) and cmd[2] == os.path.join(CT.CODE, "j4_capt3.py") and cmd[3] == "run"
        if kind == "cap":
            ref, renv, rbase = SS.cmd_ss(a, H, c, N, "A3")
            assert rbase == base and renv == env and base == SX.base_of(H, "A3_AL1_ALT_g0p4_exiton_T3")
            assert nort(cmd[:2] + cmd[3:len(ref)]) == nort(ref[:2] + ref[3:]), (cmd, ref)
            want = ["--every", "3", "--budget", os.path.join(H, "done"), "--cap-gb", "32.0"] + (
                ["--held-out"] if c == "KHk0p0336_64" else [])
            assert cmd[len(ref):] == want, (cmd[len(ref):], want)
            assert cmd[cmd.index("--variant") + 1] == "T3" and cmd[cmd.index("--stencil") + 1] == "A-L1"
            assert cmd[cmd.index("--arm") + 1] == "LIN_ALT_g0.4" and cmd[cmd.index("--exit") + 1] == "on"
            assert "--check" not in cmd and "--tight-probe" not in cmd
        else:
            ref, renv, rbase = CAP.child_of(a, H, c, N, plain=True)
            assert nort(cmd[:2] + cmd[3:]) == nort(list(ref[:2]) + list(ref[3:])) and rbase == base and renv == env
            assert cmd[cmd.index("--arm") + 1] == "HERM" and "--variant" not in cmd and "--stencil" not in cmd
        pa = CT.parser().parse_args(cmd[3:])
        assert pa.cmd == "run" and pa.case == c and pa.N == N and pa.held_out == (c == "KHk0p0336_64")
        assert pa.child == ("sc" if kind == "cap" else "plain") and pa.every == 3
    items = CT.smoke_items(a, H)
    assert [(k, c, N) for k, c, N, *_ in items] == [("cap", "KHr_64", 215), ("t3check", "KHk0p0336_64", 192),
                                                   ("herm", "KHr_64", 192)]
    cmd = items[0][4]
    assert cmd[cmd.index("--max-steps") + 1] == "31" and "--tight-probe" in cmd and "--check" not in cmd
    pa = CT.parser().parse_args(cmd[3:])
    assert [s_ for s_ in range(31) if CAP.want_every(pa.every, pa.steps_from)(s_)] == [21, 24, 27, 30] and pa.tight_probe
    cmd = items[1][4]
    assert "--check" in cmd and cmd[cmd.index("--max-steps") + 1] == "3" and "--held-out" in cmd
    assert "--tight-probe" not in cmd and "--steps-from" not in cmd
    cmd = items[2][4]
    assert cmd[cmd.index("--arm") + 1] == "HERM" and cmd[cmd.index("--max-steps") + 1] == "7"
    # the references of check 1 (read only)
    assert CT.a3_base(a) == os.path.join(night, "sstop", "runs", "A3_AL1_ALT_g0p4_exiton_T3")
    assert CT.ref_dir(a, "KHr_64", 192) is None
    os.makedirs(os.path.join(H, "done"), exist_ok=True)
    os.makedirs(os.path.join(H, "report"), exist_ok=True)
    try:
        CT.refs_and_estimate(a, H)
        raise AssertionError("missing references must stop")
    except SystemExit as ex:
        assert ex.code == 2
    try:
        CT.sstop_guard(a)
        raise AssertionError("a missing S-stop must stop")
    except SystemExit as ex:
        assert ex.code == 2
    for bad in (os.path.join(night, "sstop"), os.path.join(night, "cap"), os.path.join(night, "cap", "AL1"),
                os.path.join(night, "sc"), night):
        try:
            CT.out_guard(a, bad)
            raise AssertionError("out_guard accepted %s" % bad)
        except SystemExit as ex:
            assert ex.code == 2
    CT.out_guard(a, H)
    for argv in (["run", "--child", "sc", "--budget", "x", "--stencil", "A-L1"],                      # no variant
                 ["run", "--child", "plain", "--budget", "x", "--arm", "HERM", "--variant", "T3"],    # HERM with T3
                 ["run", "--child", "sc", "--budget", "x", "--variant", "T3", "--stencil", "A-L1", "--exit", "off"]):
        try:
            CT.main(argv)
            raise AssertionError("accepted %s" % argv)
        except SystemExit:
            pass
    for argv in (["run", "--stencil", "C-5"], ["run", "--variant", "T1"]):
        try:
            CT.parser().parse_args(argv)
            raise AssertionError("parsed %s" % argv)
        except SystemExit:
            pass
    print("ok (4) plan: 9 runs (7 captures = S-stop's A3 command with this file as the script + S-cap's flags, --held-out "
          "on KHk0p0336_64 only; 2 HERM = S-cap's HERM command), outputs under NIGHT/cap_t3; check-1 references = "
          "NIGHT/sstop/runs/A3_AL1_ALT_g0p4_exiton_T3 and the ladder's HERM; smoke items; out_guard; missing references / "
          "S-stop stop (exit 2); wrong stencil, variant, exit rule refused")


# ------------------------------------------------------------------------------------------------ (5) estimate
def test_estimate():
    if not A3_COPY:
        print("ok (5) SKIPPED (record only): the laptop copy of S-stop A3's passes.csv is not at hand")
        return
    est = CT.estimate_rows([("KHk0p0336_64", 192, A3_COPY[0])])
    r = est["rows"][0]
    assert (r["steps"], r["steps_fired"], r["records"], r["fires"]) == (63, 62, 185, 123), r
    assert (r["first_fires"], r["plain_after"], r["later_fires"]) == (62, 62, 61), r
    assert abs(r["gb"] - 5.526) < 0.001 and r["heldout"] == "H", r
    print("ok (5) the estimate on S-stop A3's passes.csv of KHk0p0336_64 N 192 (laptop copy): 63 captured steps, 62 "
          "fired, records 185 (first fires 62, plain after 62, later fires 61), %.2f GB" % r["gb"])


# ------------------------------------------------------------------------------------------------ (6) real files
# the gate inputs as the production writers wrote them (no hand-made fixture): S-stop's own folder -- report/ss_table.csv
# (j4_ss tables), each A3 run's sstop_variant.json (j4_ss.run_child), passes.csv and hl_records/runs.csv (the solver).
# In the job: $NIGHT/sstop (ORCD, required when its DONE exists).  On the laptop: the sha-equal copy pulled 2 Dec 2026.
SSTOP_COPY = ["/mnt/c/Users/mouza/Downloads/HERMES_ScapT3_submit_20261202/sstop",
              r"C:\Users\mouza\Downloads\HERMES_ScapT3_submit_20261202\sstop"]
A3_RECORDS = {("KHr_64", 192): 167, ("KHr_64", 203): 164, ("KHr_64", 215): 157, ("TGVk0p2_64", 147): 134,
              ("TGVk0p2_64", 156): 125, ("TGVk0p2_64", 165): 116, ("KHk0p0336_64", 192): 185}


def test_real_files():
    night = os.environ.get("NIGHT") or ""
    src = os.path.join(night, "sstop") if night and os.path.exists(os.path.join(night, "sstop", "done", "DONE")) else None
    src = src or next((p for p in SSTOP_COPY if os.path.exists(os.path.join(p, "done", "DONE"))), None)
    if src is None:
        print("ok (6) SKIPPED (record only): neither NIGHT/sstop nor the laptop copy of S-stop's folder is at hand")
        return
    a = ns(night or "/nonexistent_night", sstop=os.path.abspath(src))
    g = CT.sstop_guard(a)                                 # the real ss_table.csv: sha256 prefix, A3 rows ok, theta_added 0
    assert g["sha256"].startswith(CT.SS_TABLE_SHA_PREFIX), g
    paths = []
    for c, N in CT.CAP_RUNGS:
        r = CT.ref_dir(a, c, N)
        assert r and os.path.exists(os.path.join(r, "passes.csv")), (c, N, r)
        assert os.sep + "N%04d" % N in r and os.sep + c + os.sep in r, (c, N, r)
        ss = CT.J.rjson(os.path.join(r, "sstop_variant.json"), {}) or {}
        ok, why = CT.t3_ok(ss)                            # the T3 gate on the file j4_ss.run_child wrote
        assert ok, (c, N, why)
        for bad in (dict(variant="T1"), dict(violations=1), dict(gate_open_after_fire=1),
                    dict(counts=dict(ss["counts"], theta_added=1)), dict(cross_check=dict(ss["cross_check"], ok=False))):
            assert not CT.t3_ok(dict(ss, **bad))[0], (c, N, bad)
        assert not CT.t3_ok(ss, need_check=True)[0]       # S-stop's full runs ran without --check
        assert int(ss["after_fire_logged"]) >= 1 and CT.t3_ok(ss, need_after_fire=True)[0]
        paths.append((c, N, os.path.join(r, "passes.csv")))
    est = CT.estimate_rows(paths)
    got = {(x["case"], x["N"]): x["records"] for x in est["rows"]}
    assert got == A3_RECORDS, got
    assert est["ok"] and abs(est["total_gb"] - 30.839) < 0.002, (est["total_gb"], est["smoke_gb_max"])
    print("ok (6) real files (%s): ss_table.csv passes sstop_guard; the seven A3 runs resolve by ref_dir, their "
          "sstop_variant.json pass the T3 gate (and fail it when one field is spoiled); estimate %d records, %.2f GB "
          "(+ smoke <= %.2f), under %.0f GB" % (src, sum(got.values()), est["total_gb"], est["smoke_gb_max"], CT.CAP_GB))


def main():
    root = tempfile.mkdtemp(prefix="j4capt3_test_")
    try:
        test_pure()
        test_no_change()
        test_after_march(root)
        test_plan(root)
        test_estimate()
        test_real_files()
        assert "jax" not in sys.modules, "jax imported"
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
