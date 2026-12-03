"""test_j4_capkhr.py -- tests of CapKHr (j4_capkhr.py, j4_capkhr.slurm) on the REAL modules (j4_capnet, j4_capt3, j4_cap,
v2_rec, the numpy toy of integrators/tests) and real files; no jax:
 (1) the bindings: 2 runs per arm (KHr_64 N 192, 203), NIGHT/cap_t3_khr and NIGHT/cap_net_khr, this file as the script,
     --all-fires, --cap-gb 90, no HERM; the smoke on KHr_64 N 192 (steps 21-30) and the T3 check; out_guard refuses the
     running jobs' folders and the other arm's; everything restored by unbind
 (2) run integrity THROUGH THE REAL WRITER (S-cap-T3's toy capture, j4_cap.after_march with S-cap-T3's columns and its
     label route): labels ok -> ok; every label raising RESOURCE_EXHAUSTED (as j4_capt3.label_t3 records it) -> not ok
     (the OOM in ustar_log AND 0 labelled); RESOURCE_EXHAUSTED in the task log alone -> not ok
 (3) the child (run_khr): j4_capnet's run, then mem_peak.json and the integrity gate: a 0-label / OOM run -> exit 5; a
     good run -> j4_capnet's own rc
 (4) the packing: share = 1.5 x the all-phase peak / card; 2 per arm when 0.9 card holds 4, else 1 per arm, else refused
 (5) smoke_khr: j4_capnet's smoke + integrity + the process peak of every smoke run; an OOM smoke -> not ok
     (smoke_khr_FAILED.json); a good one -> smoke_khr.json with peak_all_phases_bytes = max(march, process)
 (6) the slurm: fresh-output guards for both folders under bash (new taken, own requeue in, another job / a running
     job's folder refused); disk rule F - OTHERS_LEFT_GB - 60 >= 20; partitions, requeue, USR1, 4:00 h, 240G; the unit-test
     line holds this file; both drivers (--which al1 / net) get CAPKHR_MF; bash -n
 (7) the byte estimate of the two rungs on S-stop A3's real passes.csv (NIGHT in the job, the laptop copy otherwise)
    python -B test_j4_capkhr.py"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_capkhr as K  # noqa: E402
import numpy as np  # noqa: E402

CN, CAP, HI, J = K.CN, K.CAP, K.HI, K.J
CT = CN.CT3
assert "jax" not in sys.modules, "the CapKHr modules imported jax"
JOB_MODE = bool(os.environ.get("NIGHT"))
DL = [] if JOB_MODE else [p for p in ("/mnt/c/Users/mouza/Downloads", r"C:\Users\mouza\Downloads") if os.path.isdir(p)]
OOM_TXT = ("JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 1.32GiB with allocator "
           "GPU_0_bfc [executable_name='jit_sqrt']")


def ns(night, **kw):
    d = dict(night=night, sstop="sstop", j2="j2r2", sc="sc", cf=None, cpus=16, snet="snet_2")
    d.update(kw)
    return types.SimpleNamespace(**d)


def expect_exit(fn, code, what):
    try:
        fn()
    except SystemExit as ex:
        assert ex.code == code, (what, ex.code)
        return
    raise AssertionError("%s: no SystemExit" % what)


def lines(p):
    return [ln.rstrip("\n") for ln in open(p)]


# ------------------------------------------------------------------------------------------------ (1) bindings
def test_bind(root):
    night = os.path.join(root, "n1")
    a = ns(night)
    o = dict(rungs=CN.CAP_RUNGS, this=CN.THIS, smoke=CN.SMOKE_CAP, arms=CN.ARMS, reads=CN.reads)
    K.bind()
    try:
        assert CN.arm_dir(a, "al1") == os.path.join(night, "cap_t3_khr")
        assert CN.arm_dir(a, "net") == os.path.join(night, "cap_net_khr")
        for w in ("al1", "net"):
            P = CN.plan(a, w)
            assert [(x[2], x[3]) for x in P] == [("KHr_64", 192), ("KHr_64", 203)] and all(x[1] == "cap" for x in P), P
            for tid, kind, c, N, cmd, env, base in P:
                assert cmd[2] == K.THIS and "--all-fires" in cmd and cmd[cmd.index("--cap-gb") + 1] == "90.0"
                assert base.startswith(os.path.join(CN.arm_dir(a, w), "runs") + os.sep)
            it = CN.smoke_items(a, w)
            assert [(k, c, N) for k, c, N, *_ in it] == [("cap", "KHr_64", 192), ("t3check", "KHk0p0336_64", 192)], it
            cm = it[0][4]
            assert cm[2] == K.THIS and cm[cm.index("--steps-from") + 1] == "21" and cm[cm.index("--max-steps") + 1] == "31"
            for bad in [os.path.join(night, s) for s in ("cap_t3", "cap_net", "cap_net_2")] + [
                    CN.arm_dir(a, "net" if w == "al1" else "al1")]:
                expect_exit(lambda: CN.out_guard(a, w, bad), 2, bad)
            CN.out_guard(a, w, CN.arm_dir(a, w))
        assert CN.smoke is K.smoke_khr and CN.runs is K.runs_khr and CN.tables is K.tables_khr
    finally:
        K.unbind()
        os.environ.pop("CAPNET_SUB", None)
    assert (CN.CAP_RUNGS, CN.THIS, CN.SMOKE_CAP, CN.ARMS, CN.reads) == (o["rungs"], o["this"], o["smoke"], o["arms"],
                                                                         o["reads"])
    assert len(CN.CAP_RUNGS) == 7 and CN.ARMS["al1"]["sub"] == "cap_t3" and CN.ARMS["al1"]["herm"]
    print("ok (1) bindings: 2 runs per arm (KHr_64 N 192, 203) in NIGHT/cap_t3_khr, NIGHT/cap_net_khr, this script, "
          "--all-fires, --cap-gb 90, no HERM; smoke on KHr_64 N 192 steps 21-30 + the T3 check; the running jobs' "
          "folders and the other arm's refused; unbind restores j4_capnet")


# ------------------------------------------------------------------------------------------------ (2) integrity
def toy_capture(root, name, oom):
    """a capture folder written by the REAL writer (S-cap-T3's toy factory: v2_rec.install, install_acc; j4_cap.after_march
    with S-cap-T3's columns); oom: every label raises RESOURCE_EXHAUSTED the way j4_capt3.label_t3's present route
    records it"""
    import test_j4_capt3 as TC3
    _, _, cap, _, _ = TC3.toy_pair((2, 5), 0.1)
    BOX, ACC = cap["BOX"], cap["ACC"]

    def present(c):
        if oom:
            return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, cls="M", raised=OOM_TXT)
        return np.asarray(c["u_last"], np.float64) + 1e-3, dict(method="newton", rule="newton_1e-11_root",
                                                                label_ok=True, res_over_nu=1e-11, cls="M",
                                                                log={"newton": {}})

    def label(c):
        return CT.label_routes_t3(c, present, lambda c_, u: (None, dict(status="raised " + OOM_TXT) if oom else {}),
                                  lambda c_, u: 7e-12, None)
    d = os.path.join(root, name)
    os.makedirs(d)
    a = argparse.Namespace(case="KHr_64", N=192, arm="LIN_ALT_g0.4", child="sc", stencil="A-L1", held_out=False,
                           exit="on", every=3, budget=os.path.join(root, name + "_bud"), cap_gb=90.0)
    with CT.t3_columns():
        st = CAP.after_march(a, BOX, ACC, d, label_fn=label, tight_fn=lambda c_, u: 0.5 * np.asarray(u))
    return d, st


def test_integrity(root):
    good, sg = toy_capture(root, "i_good", False)
    bad, sb = toy_capture(root, "i_oom", True)
    assert sg["ok"] and sg["labelled"] > 0 and sb["ok"] and sb["labelled"] == 0 and sb["steps"] > 0, (sg, sb)
    ig = K.integrity(good)
    assert ig["ok"] and ig["labelled"] == sg["labelled"] and ig["ustar_log_oom"] == 0, ig
    ib = K.integrity(bad)
    assert not ib["ok"] and ib["ustar_log_oom"] > 0 and any("0 labelled" in w for w in ib["why"]), ib
    tl = os.path.join(root, "task.log")
    open(tl, "w").write("2026-12-02 20:00:00 W external/xla bfc_allocator ran out of memory\n" + OOM_TXT + "\n")
    it = K.integrity(good, tl)
    assert not it["ok"] and it["task_log_oom"] == 1 and it["task_log_bfc_warnings"] == 1, it
    open(tl, "w").write("2026-12-02 20:00:00 W external/xla bfc_allocator ran out of memory (retried, ok)\n")
    assert K.integrity(good, tl)["ok"]                    # a warning alone (the retry succeeded) is recorded, not fatal
    assert not K.integrity(os.path.join(root, "nowhere"))["ok"]
    print("ok (2) integrity through the real writer (S-cap-T3's toy capture, j4_cap.after_march): labels ok -> ok (%d "
          "labelled); every label RESOURCE_EXHAUSTED -> not ok (%d steps, 0 labelled, %d OOM in ustar_log); OOM in the "
          "task log alone -> not ok; a bfc warning alone recorded, not fatal" % (sg["labelled"], sb["steps"],
                                                                               ib["ustar_log_oom"]))
    return good, bad


# ------------------------------------------------------------------------------------------------ (3) the child
def test_child(root, good, bad):
    import hl_driver as D
    out = os.path.join(root, "c_out")
    argv = ["run", "--case", "KHr_64", "--N", "192", "--arm", "LIN_ALT_g0.4", "--out-root", out, "--budget",
            os.path.join(root, "c_bud"), "--child", "sc", "--variant", "T3", "--stencil", "A-L1", "--cf", "cf",
            "--all-fires"]
    d = D.run_folder(out, HI.ARM, "KHr_64", 192)
    seen = {}
    m0 = CN.main

    def fake(src, rc):
        def f(av):
            seen["argv"] = list(av)
            if os.path.exists(d):
                shutil.rmtree(d)
            shutil.copytree(src, d)
            return rc
        return f
    try:
        CN.main = fake(bad, 6)
        assert K.main(argv) == 5 and seen["argv"] == argv
        assert not J.rjson(os.path.join(d, "cap", "integrity.json"))["ok"]
        assert os.path.exists(os.path.join(d, "cap", "mem_peak.json"))
        CN.main = fake(good, 6)
        assert K.main(argv) == 6 and J.rjson(os.path.join(d, "cap", "integrity.json"))["ok"]
    finally:
        CN.main = m0
    print("ok (3) the child: j4_capnet's run, then mem_peak.json and the integrity gate: the OOM / 0-label capture -> "
          "exit 5; the good one -> j4_capnet's own rc (6)")


# ------------------------------------------------------------------------------------------------ (4) packing
def test_pack():
    card = 46068.0
    both = dict(al1=True, net=True)
    r = K.pack_khr(card, dict(al1=1.51e9, net=4.0e9), both)
    mf = round(1.5 * 4.0e9 / (card * 2 ** 20), 3) + 0.001
    assert r["ok"] and r["n"] == dict(al1=2, net=2) and abs(r["mf"] - mf) < 1e-12 and r["peak_bytes"] == 4.0e9, r
    r = K.pack_khr(card, dict(al1=10e9, net=1.5e9), both)
    assert r["ok"] and r["n"] == dict(al1=1, net=1), r
    r = K.pack_khr(card, dict(al1=30e9, net=1.5e9), both)
    assert not r["ok"], r
    r = K.pack_khr(card, dict(al1=None, net=10e9), dict(al1=False, net=True))
    assert r["ok"] and r["n"] == dict(al1=0, net=2), r
    assert not K.pack_khr(card, dict(al1=None, net=None), both)["ok"]
    print("ok (4) packing: share = 1.5 x the all-phase peak / card (%.3f at 4.0 GB); 2 per arm at 4 GB, 1 per arm at 10 GB, "
          "refused at 30 GB; one arm live -> 2 for it; no peak -> refused" % mf)


# ------------------------------------------------------------------------------------------------ (5) smoke_khr
def test_smoke(root, good, bad):
    H = os.path.join(root, "s_arm")
    os.makedirs(os.path.join(H, "done"))
    os.makedirs(os.path.join(H, "log"))
    for src in (good, bad):
        J.wjson(os.path.join(src, "cap", "mem_peak.json"), dict(peak_bytes_in_use=3.3e9))
    s0 = K._ORIG["smoke"]
    try:
        K._ORIG["smoke"] = lambda a, w, H_: dict(ok=True, runs=[dict(run="cap", case="KHr_64", N=192, dir=good,
                                                                     peak_bytes=1.51e9),
                                                                dict(run="t3check", case="KHk0p0336_64", N=192, dir=good,
                                                                     peak_bytes=1.4e9)])
        r = K.smoke_khr(None, "al1", H)
        assert r["ok"] and r["khr"]["peak_all_phases_bytes"] == 3.3e9
        assert J.rjson(os.path.join(H, "done", "smoke_khr.json"))["ok"]
        K._ORIG["smoke"] = lambda a, w, H_: dict(ok=True, runs=[dict(run="cap", case="KHr_64", N=192, dir=bad,
                                                                     peak_bytes=1.51e9)])
        H2 = os.path.join(root, "s_arm2")
        os.makedirs(os.path.join(H2, "done"))
        r = K.smoke_khr(None, "net", H2)
        assert not r["ok"] and J.rjson(os.path.join(H2, "done", "smoke_khr_FAILED.json"))
        assert not os.path.exists(os.path.join(H2, "done", "smoke_khr.json"))
        os.remove(os.path.join(good, "cap", "mem_peak.json"))
        H3 = os.path.join(root, "s_arm3")
        os.makedirs(os.path.join(H3, "done"))
        K._ORIG["smoke"] = lambda a, w, H_: dict(ok=True, runs=[dict(run="cap", case="KHr_64", N=192, dir=good,
                                                                     peak_bytes=1.51e9)])
        assert not K.smoke_khr(None, "al1", H3)["ok"]      # no process peak recorded -> not ok
    finally:
        K._ORIG["smoke"] = s0
    print("ok (5) smoke_khr: a good smoke -> smoke_khr.json, peak over all phases = the process peak (3.3 GB) over the "
          "march peak (1.51 GB); an OOM / 0-label smoke run -> smoke_khr_FAILED.json; no process peak -> not ok")


# ------------------------------------------------------------------------------------------------ (6) the slurm
def test_slurm(root):
    sp = os.path.join(CODE, "j4_capkhr.slurm")
    L = lines(sp)
    txt = "\n".join(L)
    for k in ("#SBATCH -p mit_normal_gpu,mit_preemptable", "#SBATCH --requeue", "#SBATCH --signal=B:USR1@600",
              "#SBATCH --time=04:00:00", "#SBATCH --mem=240G", "#SBATCH --gres=gpu:l40s:1", "export CAPNET_SUB=cap_net_khr",
              "H=$NIGHT/cap_t3_khr", "H2=$NIGHT/$CAPNET_SUB", "trap 'stop_requeue USR1' USR1"):
        assert k in L, k
    assert "x = f - l - 60;" in txt and "scontrol requeue $SLURM_JOB_ID" in txt
    code = [ln for ln in L if not ln.startswith("#")]
    drv = [ln for ln in code if "j4_capkhr.py all" in ln]
    assert len(drv) == 4 and sum("--which al1" in ln for ln in drv) == 2 and sum("--which net" in ln for ln in drv) == 2
    assert sum("CAPKHR_MF=$MF" in ln for ln in drv) == 2 and not [ln for ln in code if "j4_capnet.py all" in ln]
    tl = [ln for ln in code if "test_j4_capkhr.py" in ln]
    assert tl and "env -u CAPNET_SUB" in tl[0] and "CAPNET_NIGHT=$NIGHT" in tl[0]
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n", sp], capture_output=True)
        assert r.returncode == 0, r.stderr
        i = next(k for k, ln in enumerate(L) if ln.startswith("# >>> output guards"))
        j = next(k for k, ln in enumerate(L) if ln.startswith("# <<< output guards"))
        block = "\n".join(L[i:j + 1]) + "\necho GUARD_PASSED\n"
        night = os.path.join(root, "n6")
        os.makedirs(night)

        def run(job, H=None, H2=None):
            env = dict(os.environ, NIGHT=night, H=H or os.path.join(night, "cap_t3_khr"),
                       H2=H2 or os.path.join(night, "cap_net_khr"), SLURM_JOB_ID=job)
            r = subprocess.run(["bash", "-c", "set -u\n" + block], env=env, capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr
        rc, out = run("900")
        assert rc == 0 and "GUARD_PASSED" in out, out
        assert all(open(os.path.join(night, s, "done", "JOB_ID")).read().strip() == "900" for s in ("cap_t3_khr", "cap_net_khr"))
        assert run("900")[0] == 0 and run("901")[0] == 2
        for s in ("cap_t3", "cap_net", "cap_net_2"):
            rc, out = run("902", H=os.path.join(night, s))
            assert rc == 2 and "reads" in out, (s, out)
    print("ok (6) slurm: both output folders fresh under bash (taken, own requeue in, another job and the running jobs' "
          "folders refused); disk rule F - OTHERS_LEFT_GB - 60; partitions, requeue, USR1, 4:00 h, 240G; the unit-test "
          "line holds this file; both drivers get CAPKHR_MF; bash -n")


# ------------------------------------------------------------------------------------------------ (7) estimate
def test_estimate():
    night = os.environ.get("CAPNET_NIGHT") or os.environ.get("NIGHT") or next(
        (os.path.join(d, "HERMES_ScapT3_submit_20261202") for d in DL
         if os.path.isdir(os.path.join(d, "HERMES_ScapT3_submit_20261202"))), None)
    assert night and os.path.isdir(os.path.join(night, "sstop", "runs")), "S-stop's runs not found under %r" % night
    a = ns(night)
    paths = []
    for c, N in K.KHR_RUNGS:
        d = CN.ref_dir(a, "al1", c, N)
        assert d and os.path.exists(os.path.join(d, "passes.csv")), (c, N, d)
        paths.append((c, N, os.path.join(d, "passes.csv")))
    est = CN.estimate_rows(paths)
    assert 20 < est["total_gb"] < 30 and est["ok"], est["total_gb"]
    assert 27.0 * 1.1 * 2 <= 60 + 1e-9
    print("ok (7) estimate on S-stop A3's real passes.csv of KHr_64 N 192, 203: %.2f GB, %d records (%d fire records); "
          "the disk rule's 60 GB covers 2 arms x 27 x 1.1" % (est["total_gb"], est["records"], est["fire_records"]))


def main():
    os.environ.pop("CAPNET_SUB", None)
    root = tempfile.mkdtemp(prefix="j4khr_test_")
    try:
        test_bind(root)
        good, bad = test_integrity(root)
        test_child(root, good, bad)
        test_pack()
        test_smoke(root, good, bad)
        test_slurm(root)
        test_estimate()
        print("ALL OK")
    finally:
        K.unbind()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
