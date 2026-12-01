"""test_j4_cap.py -- laptop tests of S-cap (j4_cap.py) on the REAL rhem3 / hermlocked / eq_passes / hn_inloop / v2_rec /
j4_sc / j4_sc5 modules, the numpy toy problem of integrators/tests (no jax solver, CPU), and CF2's real C-5 file (jax on
CPU only in the LAST test):
 (1) the pure pieces: the pick (first fire, the plain pass after it, every later fire), kinds, the d slots and their
     dtype, the bytes of a captured step, the estimate from a passes.csv, the global fire index
 (2) THE CAPTURE DOES NOT CHANGE THE ITERATION: the locked toy scheme with eq_passes' 'corr' loop (ALT, a firing
     correction), marched plain and marched with v2_rec.install + this file's step wrapper installed through a K.install
     chain as in the child: final state, counters, ledger, error log, v3 counters, pass sequences, pieces, accepted states
     identical (test_rhem3_phi_pretest.same), with and without injected rejections; every third step captured; the kept
     accepted state == the state the step returned, never a wrong step's
 (3) after_march on the toy capture (label / d_tight injected): files, layout, dtypes, bytes == bytes_step, the D_(k-1)
     rule and the iterate chain, r with both targets == numpy on the arrays, unlabelled steps (u in float64, blank
     scalars), the held-out marks, the step scalars, the byte refusal
 (4) checks 2 and 3: the offline c of the stored fire passes (toy map) passes 1e-6; a perturbed c and a NaN fail
 (5) the byte ledger: claims, refusal above the cap, a key claimed again
 (6) plan and commands: 9 runs; the capture child = S-cheap's (A-L1) / S-c5's (C-5) command with this file as the
     script, + --child / --every / --budget, --held-out only on KHk0p0336_64; HERM = hn_inloop's HERM command; outputs
     under NIGHT/cap/<AL1|C5>; references of check 1; out_guard; the child's arguments parse
 (7) the estimate on the laptop copies of the C2 passes.csv (FROM_LANE_066 / 067), when present (record only otherwise)
 (8) LAST, jax on CPU: the offline maps == the solver-side maps: c_al1 == j4_taskp.roll_fn (S-cheap's StencilCorr map),
     c_c5 == j4_sc5.smap with CF2's real C-5 weights, every weight set; cmap_of('C-5') on a stored file
    python -B test_j4_cap.py"""
import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_cap as CP  # noqa: E402  (j4_sc -> j4_sx -> hn_inloop; j4_sc5: no jax)

SC, SC5, SX, HI = CP.SC, CP.SC5, CP.SX, CP.HI
TESTS = os.path.join(HI.SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
import eq_passes as EP  # noqa: E402
import v2_rec as VR  # noqa: E402

G10P = dict(preset="g10p")
assert "jax" not in sys.modules, "the S-cap modules imported jax"
FACTS = [p for p in ("/mnt/c/Users/mouza/Downloads/HERMES_Sc5_facts_20261201", r"C:\Users\mouza\Downloads\HERMES_Sc5_facts_20261201")
         if os.path.isdir(p)]
LANE = [p for p in ("/mnt/c/Users/mouza/Downloads/solver_job_results_20261130/lane_facts_20261201_passes",
                    r"C:\Users\mouza\Downloads\solver_job_results_20261130\lane_facts_20261201_passes") if os.path.isdir(p)]


class ToyCorr(HI.LinCorr):
    """hn_inloop.LinCorr's gate and fire rule (inherited, unchanged) with a toy correction c = -0.45 d"""
    gain = -0.45

    def __init__(self, mode, g):                         # noqa: super().__init__ imports jax (as LazyLinCorr)
        self.mode, self.g, self.rec = mode, float(g), None
        self.fired, self.last_fire = False, None
        self.cnt = dict(fires=0, gate_open=0, no_dprev=0)

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        if nv.get("d_prev") is None:
            return None, dict(no_dprev=True)
        c = self.gain * d
        self.fired, self.last_fire = True, it
        self.cnt["fires"] += 1
        return c, dict(lin=True)

    def charge(self, sch, n):
        sch._V("axpy", n, 2)


def factory(mode, g, cap=None):
    """the locked toy scheme with the 'corr' loop; cap: dict -> the capture is installed as in the child (a K.install
    chain: nof's step counter stand-in, then v2_rec.install, then j4_cap.install_acc)"""
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            EP.install_corr(s, ToyCorr(mode, g))
            HL.install(s, HL.FLAGS_LOCK6)
            if cap is not None:
                recns = types.SimpleNamespace(cur=None, step_i=-1)
                step0, n = s.step, [-1]

                def step(S, dt, tight=False):            # nof's step counter stand-in (inner), and the test's own log
                    n[0] += 1
                    recns.step_i = n[0]
                    out = step0(S, dt, tight=tight)
                    cap["returned"][n[0]] = np.array(out[0]["u"], np.float64)
                    return out
                s.step = step
                K = types.SimpleNamespace(install=lambda sch, rec, *a, **kw: sch)
                BOX = VR.install(K, CP.want_every(3), pick=CP.pick_cap)
                ACC = CP.install_acc(K, BOX)
                K.install(s, recns)
                cap.update(BOX=BOX, ACC=ACC, sch=s)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


# ------------------------------------------------------------------------------------------------ (1) pure pieces
def test_pure(root):
    P = lambda net: dict(passes=[dict(k=i, net_on=x) for i, x in enumerate(net)])     # noqa: E731
    assert CP.pick_cap(P([0, 0, 1, 0, 1, 0])) == [2, 3, 4]
    assert CP.pick_cap(P([0, 0, 1, 0, 0, 1, 0, 1])) == [2, 3, 5, 7]
    assert CP.pick_cap(P([0, 0, 0, 1])) == [3]                       # the attempt stopped at the fire pass
    assert CP.pick_cap(P([0, 0, 0])) == []
    assert CP.kinds_of([2, 3, 4], [2, 4]) == ["first_fire", "plain_after", "later_fire"]
    assert CP.d_slots([2, 3, 4], [2, 4]) == {1: True, 2: True, 3: True, 4: True}
    assert CP.d_slots([2, 3], [2]) == {1: True, 2: True, 3: False}
    S8, S4 = CP.S8, CP.S4
    assert CP.bytes_step([2, 3], [2], True) == 3 * S8 + 5 * S4 == 57671680     # FROM_LANE_067 b: 57.7 MB
    assert CP.bytes_step([2, 3, 4], [2, 4], True) - CP.bytes_step([2, 3], [2], True) == S8 + 4 * S4 == 31457280
    assert CP.bytes_step([2, 3], [2], False) == 2 * S8 + S4 + S4 + S8 + 2 * S4
    assert CP.bytes_step([], [], True) == 0
    assert CP.want_every(3)(0) and CP.want_every(3)(6) and not CP.want_every(3)(4) and not CP.want_every(3)(None)
    # a synthetic passes.csv: step 0 (fires 2, 4), step 1 (not captured), step 3 (a rejected first attempt, then
    # pieces that fire: the pieces do not count in the capture but do in the fire order), step 6 (no fire)
    rows = []

    def add(step, solve, kind, nets):
        for k, x in enumerate(nets):
            rows.append(dict(step=step, solve=solve, kind=kind, k=k, net_on=x))
    add(0, 0, "full", [0, 0, 1, 0, 1, 0])
    add(1, 1, "full", [0, 0, 1, 0])
    add(3, 2, "full", [0, 0, 1, 0, 0])
    add(3, 3, "piece", [0, 0, 1])
    add(3, 4, "full", [0, 0, 1])                         # a later full attempt of step 3: not the first
    add(6, 5, "full", [0, 0, 0])
    p = os.path.join(root, "passes.csv")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=("step", "solve", "kind", "k", "net_on"))
        w.writeheader()
        w.writerows(rows)
    e = CP.estimate_run(p)
    assert (e["steps"], e["steps_fired"], e["records"], e["fires"]) == (3, 2, 5, 3), e
    assert (e["first_fires"], e["plain_after"], e["later_fires"]) == (2, 2, 1)
    assert e["bytes"] == CP.bytes_step_max([2, 3, 4], [2, 4]) + CP.bytes_step_max([2, 3], [2])
    fi = CP.fire_index_map(p)
    assert fi == {(0, 2): 1, (0, 4): 2, (1, 2): 3, (3, 2): 4}, fi      # every first full attempt; the piece = 5, later full = 6
    print("ok (1) pick, kinds, d slots (float64 = a fire's input), bytes per step (57.7 MB + 31.5 MB per later fire), "
          "estimate from passes.csv, global fire index")


# ------------------------------------------------------------------------------------------------ (2) no change
def toy_capture(rej, dt, mode="ALT"):
    base = TP.march(factory(mode, 0.0), G10P, dt, reject=rej)
    cap = dict(returned={})
    x = TP.march(factory(mode, 0.0, cap), G10P, dt, reject=rej)
    return base, x, cap


def test_no_change(root):
    n_caps, n_fires, n_rej = 0, 0, 0
    for rej, dt in (((), 0.1), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1), ((), 0.9), ((1,), 0.9)):
        base, x, cap = toy_capture(rej, dt)
        ok, why = TP.same(base, x)
        assert ok, (rej, dt, why)
        BOX, ACC = cap["BOX"], cap["ACC"]
        assert not BOX["err"] and not ACC["err"], (BOX["err"], ACC["err"])
        assert BOX["caps"] and all(st % 3 == 0 for st in BOX["caps"])
        for st, c in BOX["caps"].items():
            P = c["passes"]
            assert sorted(c["keep"]) == CP.pick_cap(c), (st, sorted(c["keep"]))
            assert c["u0"] is not None and c["S"]["u"] is not None
            # the kept accepted state is the state the step call returned, never another step's
            assert "u_acc" in c and np.array_equal(c["u_acc"], cap["returned"][c["n_step_call"] - 1]), st
            if c["outcome"] == "accepted":
                assert np.array_equal(c["u_acc"], c["u_last"]), st
            n_fires += sum(1 for p in P if p.get("net_on"))
            n_rej += int(c["outcome"] != "accepted")
        n_caps += len(BOX["caps"])
    assert n_fires > 0 and n_caps > 0
    print("ok (2) the capture does not change the iteration (6 toy marches, ALT, rejections injected): bit for bit; "
          "%d captured steps, %d fires in them, %d rejected first attempts; the accepted state of each captured step == "
          "the state its step call returned" % (n_caps, n_fires, n_rej))


# ------------------------------------------------------------------------------------------------ (3) after_march
def ns_child(root, **kw):
    d = dict(case="TGVk0p2_64", N=147, arm="LIN_ALT_g0.4", child="sc", stencil="A-L1", held_out=False, exit="on",
             every=3, budget=os.path.join(root, "budget"), cap_gb=32.0)
    d.update(kw)
    return argparse.Namespace(**d)


def toy_label(drop=()):
    def label(cap):
        if cap["n_step_call"] in drop:
            return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, cls="M", log={"picard": "x"})
        us = np.asarray(cap["u_last"], np.float64) + 1e-3
        return us, dict(method="newton", rule="newton_1e-11_root", label_ok=True, res_over_nu=1e-11, cls="M",
                        log={"newton": {"status": "converged"}}, wall_s=0.1)
    return label


def toy_tight(cap, u):
    return 0.5 * np.asarray(u, np.float64) + 0.25


def test_after_march(root):
    base, x, cap = toy_capture((2, 5), 0.1)
    BOX, ACC = cap["BOX"], cap["ACC"]
    nvec = int(np.asarray(next(iter(BOX["caps"].values()))["u0"]).size)
    drop = {sorted(c["n_step_call"] for c in BOX["caps"].values())[1]}
    d = os.path.join(root, "run")
    os.makedirs(d)
    a = ns_child(root)
    st = CP.after_march(a, BOX, ACC, d, label_fn=toy_label(drop), tight_fn=toy_tight)
    assert st["ok"] and st["size"]["granted"], st
    capdir = os.path.join(d, "cap")
    steps = HI._rcsv(os.path.join(capdir, "steps.csv"))
    recs = HI._rcsv(os.path.join(capdir, "records.csv"))
    logs = [json.loads(l) for l in open(os.path.join(capdir, "ustar_log.jsonl"))]
    assert len(steps) == len(BOX["caps"]) == len(logs) and all(r["rule"] == CP.RULE for r in steps)
    tot, nfile = 0, 0
    for n, c in sorted(BOX["caps"].items()):
        P, keep = c["passes"], c["keep"]
        fires = [p["k"] for p in P if p.get("net_on")]
        p = os.path.join(capdir, "step%05d.npz" % n)
        lab = c["n_step_call"] not in drop
        srow = [r for r in steps if int(r["step"]) == n][0]
        assert int(srow["label_ok"]) == int(lab) and srow["accepted_by"] == ("full" if c["outcome"] == "accepted" else "pieces")
        if lab:
            us = np.asarray(c["u_last"]) + 1e-3
            assert abs(float(srow["err_accepted"]) - CP.nrmS(c["u_acc"] - us, None)) <= 1e-9 * float(srow["err_accepted"])
            assert abs(float(srow["err_start"]) - CP.nrmS(c["u0"] - us, None)) <= 1e-9 * float(srow["err_start"])
            if c.get("e_ref"):
                assert abs(float(srow["err_accepted_over_e_ref"]) * float(c["e_ref"]) - float(srow["err_accepted"])) <= 1e-8 * float(srow["err_accepted"])
            assert abs(float(srow["err_start_over_last_res"]) * P[-1]["nds"] - float(srow["err_start"])) <= 1e-8 * float(srow["err_start"])
        else:
            assert srow.get("err_accepted") in ("", None)
        if not fires or not lab:                         # no fire, or no label (TO_LANE_052 ruling 4): no array
            assert not os.path.exists(p) and not [r for r in recs if int(r["step"]) == n]
            continue
        z = np.load(p)
        nfile += 1
        ks = sorted(keep)
        assert z["ks"].tolist() == ks and z["fires"].tolist() == fires and str(z["heldout"]) == ""
        b = sum(z[k].nbytes for k in z.files if CP.is_field(k))
        assert not CP.is_field("e_ref") and not CP.is_field("ustar_rule") and not CP.is_field("slots_d")
        assert b == CP.bytes_step(ks, fires, lab, nvec), (n, b, CP.bytes_step(ks, fires, lab, nvec))
        tot += b
        sl = CP.d_slots(ks, fires)
        for k, f64 in sl.items():
            assert z["d_%02d" % k].dtype == (np.float64 if f64 else np.float32)
            src = keep[k]["d"] if k in keep else keep[k + 1]["d_prev"]
            assert np.array_equal(z["d_%02d" % k], np.asarray(src, z["d_%02d" % k].dtype))
        assert ("ustar" in z.files) == lab
        for k in ks:
            assert int(z["Dprev_rule_ok_%02d" % k]) == 1 and "Dp_%02d" % k not in z.files
            assert z["dt_%02d" % k].dtype == np.float32
        kf = fires[0]
        if kf + 1 in keep:                               # the iterate after the fire: u_kf + d_kf + c_kf, exactly
            assert int(z["iterate_chain_ok_%02d" % (kf + 1)]) == 1
        for k in fires:
            assert np.array_equal(z["c_%02d" % k], np.asarray(keep[k]["c"], np.float32))
            assert z["e_%02d" % k].dtype == np.float32 and "u_%02d" % k not in z.files
            u = z["ustar"] - z["e_%02d" % k].astype(np.float64)
            assert np.max(np.abs(u - keep[k]["u"])) <= 1e-6 * np.max(np.abs(keep[k]["u"]))
        for r in [r for r in recs if int(r["step"]) == n]:
            k = int(r["k"])
            kp = keep[k]
            if lab:
                us = np.asarray(c["u_last"]) + 1e-3
                e_dep, e_t = us - kp["u"] - kp["d"], us - kp["u"] - toy_tight(c, kp["u"])
                assert abs(float(r["norm_e_dep"]) - CP.nrmS(e_dep, None)) <= 1e-9 * CP.nrmS(e_dep, None)
                if k in fires:
                    rd = CP.nrmS(e_dep - kp["c"], None) / CP.nrmS(e_dep, None)
                    rt = CP.nrmS(e_t - kp["c"], None) / CP.nrmS(e_t, None)
                    assert abs(float(r["r_dep"]) - rd) <= 1e-9 * rd and abs(float(r["r_tight"]) - rt) <= 1e-9 * rt
            else:
                assert r.get("r_dep") in ("", None)
    assert nfile > 0 and tot == st["size"]["bytes"]
    led = json.load(open(os.path.join(a.budget, "bytes_ledger.json")))
    assert led == {os.path.realpath(d): tot}
    # held out: every file marked
    d2 = os.path.join(root, "run_H")
    os.makedirs(d2)
    a2 = ns_child(root, case="KHk0p0336_64", N=192, held_out=True)
    st2 = CP.after_march(a2, BOX, ACC, d2, label_fn=toy_label(), tight_fn=toy_tight)
    assert st2["ok"] and os.path.exists(os.path.join(d2, "HELD_OUT_H.txt")) and os.path.exists(os.path.join(d2, "cap", "HELD_OUT_H.txt"))
    for f in ("steps.csv", "records.csv"):
        assert all(r["heldout"] == "H" for r in HI._rcsv(os.path.join(d2, "cap", f)))
    zs = [f for f in os.listdir(os.path.join(d2, "cap")) if f.endswith(".npz")]
    assert zs and all(str(np.load(os.path.join(d2, "cap", f))["heldout"]) == "H" for f in zs)
    # refusal: a claim that passes the cap writes no array
    d3 = os.path.join(root, "run_big")
    os.makedirs(d3)
    st3 = CP.after_march(ns_child(root, cap_gb=(tot * 1.5) / 1e9), BOX, ACC, d3, label_fn=toy_label(), tight_fn=toy_tight)
    assert not st3["ok"] and not st3["size"]["granted"] and "no array" in st3["why"]
    assert not [f for f in os.listdir(os.path.join(d3, "cap")) if f.endswith(".npz")]
    assert os.path.exists(os.path.join(d3, "cap", "steps.csv"))
    # plain HERM: scalars only
    d4 = os.path.join(root, "run_herm")
    os.makedirs(d4)
    st4 = CP.after_march(ns_child(root, child="plain", arm="HERM", stencil=None), BOX, ACC, d4, label_fn=toy_label(),
                         tight_fn=toy_tight)
    assert st4["ok"] and st4["size"]["bytes"] == 0 and not [f for f in os.listdir(os.path.join(d4, "cap")) if f.endswith(".npz")]
    assert len(HI._rcsv(os.path.join(d4, "cap", "steps.csv"))) == len(BOX["caps"])
    print("ok (3) after_march: %d files, %d B == bytes_step per file (an unlabelled step writes none); dtypes; D_(k-1) rule and "
          "iterate chain; r with both targets == numpy; step scalars beside e_ref and the last residual; held-out marks; "
          "refusal above the cap writes no array; HERM scalars only" % (nfile, tot))
    return capdir


def test_routes(root):
    """TO_LANE_052 rulings 1-2: the extra Newton start only when the present route fails, from the accepted state"""
    u_last, u_pieces = np.arange(4.0), np.arange(4.0) + 0.5
    good = np.ones(4)
    calls = []

    def present_ok(cap):
        return good, dict(method="newton", rule="newton_1e-11_root", label_ok=True, res_over_nu=1e-11, log={"newton": {}})

    def present_no(cap):
        return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, log={"picard": {}, "newton": {}})

    def nf(ok):
        def f(cap, u0):
            calls.append(np.array(u0))
            return (good if ok else None), dict(status="converged" if ok else "maxit", res=1e-12, its=3, res_over_nu=2e-11)
        return f
    acc = dict(outcome="accepted", u_last=u_last, u_acc=u_last.copy(), keep={}, u0=None)
    pcs = dict(outcome="rejected", u_last=u_last, u_acc=u_pieces, keep={}, u0=None)
    us, ui = CP.label_two_routes(acc, present_ok, nf(True))
    assert us is good and ui["route"] == "present" and not calls
    us, ui = CP.label_two_routes(acc, present_no, nf(True))                 # u_acc == the present Newton's start
    assert us is None and not calls and ui["extra"]["run"] is False
    us, ui = CP.label_two_routes(pcs, present_no, nf(True))                 # pieces: Newton from the pieces' result
    assert us is good and np.array_equal(calls[-1], u_pieces) and ui["route"] == "newton_from_accepted"
    assert ui["rule"] == "newton_1e-11_from_accepted" and ui["res_over_nu"] == 2e-11 and ui["extra"]["run"]
    us, ui = CP.label_two_routes(pcs, present_no, nf(False))                # fails there too: no label
    assert us is None and ui["extra"]["status"] == "maxit" and ui["route"] is None
    acc2 = dict(acc, u_acc=None)
    assert CP.label_two_routes(acc2, present_no, nf(True))[0] is None
    print("ok (3b) label routes: the present route first; the extra Newton start only when it fails, from the state the "
          "step accepted (the pieces' result), not repeated when it is the present Newton's own start; no label when "
          "both fail; route and rule recorded")


# ------------------------------------------------------------------------------------------------ (4) checks 2, 3
def test_checks(root, capdir):
    toy = lambda z, k: -0.45 * np.asarray(z["d_%02d" % k], np.float64)      # noqa: E731  ToyCorr's map
    r = CP.check_dir(capdir, toy)
    assert r["ok"] and r["fires"] > 0 and r["c_max_rel"] < 1e-7, r
    f = sorted(x for x in os.listdir(capdir) if x.endswith(".npz"))[0]
    z = dict(np.load(os.path.join(capdir, f)))
    bad = os.path.join(root, "bad")
    os.makedirs(bad)
    k = int(z["fires"][0])
    z1 = dict(z)
    z1["c_%02d" % k] = (z["c_%02d" % k] * np.float32(1.0 + 1e-5)).astype(np.float32)
    np.savez(os.path.join(bad, "step00000.npz"), **z1)
    r1 = CP.check_dir(bad, toy)
    assert not r1["ok"] and not r1["c_ok"] and r1["finite"]
    z2 = dict(z)
    key = "dt_%02d" % k
    z2[key] = z[key].copy()
    z2[key][0] = np.nan
    np.savez(os.path.join(bad, "step00000.npz"), **z2)
    r2 = CP.check_dir(bad, toy)
    assert not r2["ok"] and not r2["finite"] and r2["c_ok"]
    print("ok (4) checks 2 and 3: offline c == stored c (max rel %.1e <= 1e-6, %d fires); a c off by 1e-5 fails; a NaN "
          "fails" % (r["c_max_rel"], r["fires"]))


# ------------------------------------------------------------------------------------------------ (5) ledger
def test_ledger(root):
    p = os.path.join(root, "led", "bytes_ledger.json")
    assert CP.claim(p, "a", 10e9, 32) == (True, 10e9)
    assert CP.claim(p, "b", 20e9, 32) == (True, 30e9)
    assert CP.claim(p, "c", 3e9, 32) == (False, 30e9)
    assert CP.claim(p, "b", 21e9, 32) == (True, 31e9)                # a key claimed again replaces its claim
    assert json.load(open(p)) == {"a": int(10e9), "b": int(21e9)}
    print("ok (5) byte ledger: grants up to 32 GB, refuses above, a re-claim replaces")


# ------------------------------------------------------------------------------------------------ (6) plan
def ns(night, stencil, **kw):
    d = dict(night=night, stencil=stencil, sc="sc", sc5="sc5", j2="j2r2", sq="sq", sg="sg", cf=None, cf2=None, cpus=16)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_plan(root):
    night = os.path.join(root, "night")
    for stencil, aid, child in (("A-L1", "C2", "sc"), ("C-5", "K1", "sc5")):
        a = ns(night, stencil)
        H = CP.job_dir(a)
        assert H == os.path.join(night, "cap", CP.STENCIL_TAG[stencil])
        P = CP.plan(a, H)
        assert len(P) == 9 and [x[1] for x in P] == ["cap"] * 7 + ["HERM"] * 2
        assert [(x[2], x[3]) for x in P] == CP.CAP_RUNGS + CP.HERM_RUNGS
        for tid, kind, c, N, cmd, env, base in P:
            assert base.startswith(H + os.sep) and cmd[2] == os.path.join(CP.CODE, "j4_cap.py") and cmd[3] == "run"
            if kind == "cap":
                if stencil == "A-L1":
                    ref, renv, rbase = SC.cmd_of(a, H, c, N, aid="C2")
                else:
                    with SC._swapped(ARM=SC5.arm5()):
                        ref, renv, rbase = SC5.cmd_of5(a, H, c, N, aid="K1")
                assert "--stencil" in cmd and cmd[cmd.index("--stencil") + 1] == stencil
                assert cmd[cmd.index("--arm") + 1] == "LIN_ALT_g0.4" and cmd[cmd.index("--exit") + 1] == "on"
            else:
                ref, renv, rbase = SC.cmd_of(a, H, c, N, plain="HERM")
                assert cmd[cmd.index("--arm") + 1] == "HERM" and "--stencil" not in cmd
            # the same command as the child's own, but the script and this file's own flags
            tail = cmd[len(ref):]
            nort = lambda cm: [y for i, y in enumerate(cm) if cm[i - 1] != "--out-root"]          # noqa: E731
            assert nort(cmd[:2] + cmd[3:len(ref)]) == nort(ref[:2] + ref[3:]) and rbase == base and renv == env
            want = ["--child", ("plain" if kind == "HERM" else child), "--every", "3", "--budget", os.path.join(H, "done"),
                    "--cap-gb", "32.0"] + (["--held-out"] if c == "KHk0p0336_64" else [])
            assert tail == want, (tail, want)
            pa = CP.parser().parse_args(cmd[3:])
            assert pa.cmd == "run" and pa.case == c and pa.N == N and pa.child == want[1] and pa.held_out == (c == "KHk0p0336_64")
            if child == "sc5" and kind == "cap":
                assert pa.cf2 == SC5.cf2_dir(a) and not pa.check_fires
        # smoke: the capture child gets S-c5's --check-fires (C-5 only)
        cmd, env, base = CP.child_of(a, H, "KHr_64", 215, max_steps=CP.SMOKE_CAP_STEPS, steps_from=CP.SMOKE_FROM)
        assert base == SX.base_of(H, CP.arm_tag(aid), True) and ("--check-fires" in cmd) == (stencil == "C-5")
        assert cmd[cmd.index("--max-steps") + 1] == "31" and cmd[-2:] == ["--steps-from", "21"]
        pa = CP.parser().parse_args(cmd[3:])
        assert [s_ for s_ in range(31) if CP.want_every(pa.every, pa.steps_from)(s_)] == [21, 24, 27, 30]
        cmd, env, base = CP.child_of(a, H, "KHr_64", 192, max_steps=CP.SMOKE_STEPS, plain=True)
        assert "--steps-from" not in cmd and cmd[cmd.index("--arm") + 1] == "HERM"
        # references of check 1 (read only)
        rb = os.path.join(night, "sc" if stencil == "A-L1" else "sc5", "runs", CP.arm_tag(aid))
        assert CP.arm_tag(aid) == ("C2_AL1_ALT_g0p4_exiton" if aid == "C2" else "K1_C5_ALT_g0p4_exiton")
        assert SX.base_of(os.path.join(night, a.sc if stencil == "A-L1" else a.sc5), CP.arm_tag(aid)) == rb
        assert CP.ref_dir(a, "KHr_64", 192) is None                  # nothing there: refs_and_estimate stops (exit 2)
        try:
            os.makedirs(os.path.join(H, "done"), exist_ok=True)
            os.makedirs(os.path.join(H, "report"), exist_ok=True)
            CP.refs_and_estimate(a, H)
            raise AssertionError("missing references must stop")
        except SystemExit as ex:
            assert ex.code == 2
        # out_guard: a folder the job reads, or outside NIGHT/cap -> exit 2
        for bad in (os.path.join(night, "sc"), os.path.join(night, "cap"), os.path.join(night, "sl")):
            try:
                CP.out_guard(a, bad)
                raise AssertionError("out_guard accepted %s" % bad)
            except SystemExit as ex:
                assert ex.code == 2
        CP.out_guard(a, H)
    for bad in ("LIN5", None):
        try:
            CP.tag_stencil(bad)
            raise AssertionError("stencil %r accepted" % bad)
        except SystemExit:
            pass
    print("ok (6) plan: 9 runs (7 captures: S-cheap's / S-c5's child command, this file as the script; 2 HERM: "
          "hn_inloop's HERM command), outputs under NIGHT/cap/<AL1|C5>, --held-out on KHk0p0336_64 only; references of "
          "check 1; out_guard; the child's arguments parse")


# ------------------------------------------------------------------------------------------------ (7) real passes
def test_real_estimate():
    if not LANE:
        print("ok (7) SKIPPED (record only): the laptop copies of the C2 passes.csv are not at hand")
        return
    want = {("KHr_64", 192): 161, ("KHr_64", 203): 155, ("KHr_64", 215): 159, ("TGVk0p2_64", 147): 130,
            ("TGVk0p2_64", 156): 123, ("TGVk0p2_64", 165): 120, ("KHk0p0336_64", 192): 159}     # FROM_LANE_066 csv
    tot = 0
    for (c, N), n in want.items():
        e = CP.estimate_run(os.path.join(LANE[0], "C2_AL1_ALT_g0p4_exiton_%s_N%04d_passes.csv" % (c, N)))
        assert e["records"] == n, (c, N, e)
        tot += e["bytes"]
    assert abs(tot / 1e9 - 29.58) < 0.01 and tot <= CP.CAP_GB * 1e9, tot      # labelled bytes (ruling 4)
    print("ok (7) the estimate on the C2 passes.csv copies: records == FROM_LANE_066's per rung, %.2f GB in all (cap 32)"
          % (tot / 1e9))


# ------------------------------------------------------------------------------------------------ (8) jax LAST
def real_cf2(root):
    for p in [os.environ.get("SC5_CF2")] + [os.path.join(f, "cf2_W") for f in FACTS]:
        if not p:
            continue
        for wd in (os.path.join(p, "W"), p):
            if os.path.exists(os.path.join(wd, "C-5.npz")) and os.path.exists(os.path.join(p, "fit_info.json")):
                dst = os.path.join(root, "cf2")
                os.makedirs(os.path.join(dst, "W"))
                shutil.copy(os.path.join(wd, "C-5.npz"), os.path.join(dst, "W", "C-5.npz"))
                shutil.copy(os.path.join(p, "fit_info.json"), os.path.join(dst, "fit_info.json"))
                return dst, p
    raise AssertionError("CF2's real C-5 file was not found (set SC5_CF2 to CF2's folder)")


def test_maps_jax(root):
    cf2, src = real_cf2(root)
    import j4_taskp as TPK
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rng = np.random.default_rng(5)
    n = (6, 5, 4)
    d, dp = rng.normal(size=(5,) + n), rng.normal(size=(5,) + n) * 0.7
    offs = list(SC5.OFF7)
    W, sig = rng.normal(size=(5, 70)), rng.uniform(0.5, 2.0, size=5)
    cj = np.asarray(TPK.roll_fn(offs)(jnp.asarray(W), jnp.asarray(sig), jnp.asarray(d), jnp.asarray(dp)))
    cn = CP.c_al1(W, sig, offs, d, dp)
    e1 = float(np.max(np.abs(cj - cn)) / np.max(np.abs(cj)))
    assert e1 < 1e-12, e1
    st = SC5.load_stencil5("C-5", cf2)
    w = np.array([1.3, 0.7, 0.9, 1.1, 0.4])
    nd = CP.nrmS(d, w)
    e2 = 0.0
    for b in range(st["nb"]):
        cj = np.asarray(SC5.smap(jnp.asarray(st["Weff"]), jnp.asarray(w), jnp.asarray(d), jnp.asarray(dp), nd, b, st["offs"]))
        cn = CP.c_c5(st["Weff"][b], w, st["offs"], d, dp, nd)
        e2 = max(e2, float(np.max(np.abs(cj - cn)) / np.max(np.abs(cj))))
    assert e2 < 1e-12, e2
    # cmap_of('C-5') on a stored file: the tercile read from the file, the c stored float32 -> rel ~ 1e-8 <= 1e-6
    b = 2
    c = np.asarray(SC5.smap(jnp.asarray(st["Weff"]), jnp.asarray(w), jnp.asarray(d), jnp.asarray(dp), nd, b, st["offs"]))
    fd = os.path.join(root, "c5cap")
    os.makedirs(fd)
    np.savez(os.path.join(fd, "step00000.npz"), fires=np.array([3]), w=w, d_03=d, d_02=dp, c_03=c.astype(np.float32),
             nd_03=np.float64(nd), tercile_03=np.int64(b))
    r = CP.check_dir(fd, CP.cmap_of("C-5", None, cf2))
    assert r["ok"] and r["c_max_rel"] < 1e-6, r
    np.savez(os.path.join(fd, "step00000.npz"), fires=np.array([3]), w=w, d_03=d, d_02=dp, c_03=c.astype(np.float32),
             nd_03=np.float64(nd), tercile_03=np.int64(-1))
    assert not CP.check_dir(fd, CP.cmap_of("C-5", None, cf2))["ok"]          # no tercile stored: the fire fails
    print("ok (8) jax CPU: c_al1 == j4_taskp.roll_fn (S-cheap's map; %.1e); c_c5 == j4_sc5.smap with CF2's real C-5, "
          "every weight set (%.1e; %s); cmap_of('C-5') on a stored file passes, without a tercile fails" % (e1, e2, src))


def main():
    root = tempfile.mkdtemp(prefix="j4cap_test_")
    try:
        test_pure(root)
        test_no_change(root)
        capdir = test_after_march(root)
        test_routes(root)
        test_checks(root, capdir)
        test_ledger(root)
        test_plan(root)
        test_real_estimate()
        assert "jax" not in sys.modules, "jax imported before the jax test"
        test_maps_jax(root)
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
