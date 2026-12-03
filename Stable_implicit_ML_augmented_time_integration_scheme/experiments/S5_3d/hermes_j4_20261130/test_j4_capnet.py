"""test_j4_capnet.py -- laptop / job tests of CapBoth (j4_capnet.py: both arms, every fire on every step, 90 GB per arm)
and of the combined job j4_capboth.slurm, on the REAL modules (j4_capt3, j4_cap, j4_ss, j4_sc, j4_snet_entry, j4_nn,
v2_rec) and REAL files; jax on CPU only in (3), (4):
 (1) plan, both arms: 7 captures each == S-cap-T3's capture command (j4_capt3.cmd_t3) with this file as the script, the
     arm's stencil / cf / budget, --cap-gb 90 and --all-fires; al1 also S-cap-T3's two HERM commands with --cap-gb 90;
     run folders (A3_... = j4_ss.tag_ss('A3'), NETT3_... = j4_snet.tag_sn('NETT3')); smoke items; out_guard (the other
     arm's folder refused); another stencil / child / variant / exit refused
 (2) the child's binding (no jax): NET-LS -> j4_capt3.run_child reached with j4_sc.load_stencil = load_st, StencilCorr =
     NetCorr, --check -> CHECK, inside run_with_box (snet_check.json); A-L1 -> S-cheap's own names, no snet_check.json;
     --all-fires -> j4_cap's capture names bound for the call, restored; weights absent / not pinned -> exit 2
 (3) THE REAL RECORD (jax CPU): the weights file's sha256 == 2b0038c8...; one real record (D1's KHk0p048_64 'first' held
     row 0): the corrector as this job installs it == S-net's apply path (fire_fn) <= 1e-12, == the independent offline
     map of check 2 (cmap_net) <= 1e-12; the network term is not zero
 (4) check 2 THROUGH THE REAL WRITER (j4_cap.after_march): the corrector's c passes; c = R-1 alone or c x (1 + 1e-5) fails
     (the gating form used by the A-L1 arm; for the network arm check 2 is record-only since 2 Dec ~20:00, see (12))
 (5) S-net's sn_table.csv as written: snet_guard; spoiled sha256 / NETT3 row refused; in the job: the seven NETT3 runs,
     the byte estimate on their real passes.csv <= 90 GB, the T3 gate on each real sstop_variant.json
 (5b) the byte estimate of the new capture rule on S-stop A3's seven real passes.csv: fire records == every fire of the
     first full attempts, plain-after records unchanged, <= 90 GB (87.0 GB)
 (6) the combined slurm (the intended config): j4_capt3.slurm's guard / read / unit-test lines verbatim; both arms through
     j4_capnet.py, al1 with S-cap-T3's driver arguments; the al1 plan == S-cap-T3's with --cap-gb 90 / --all-fires; the
     arm code unchanged since 2c70c877 (sha256 pinned); partitions, requeue, USR1, exclude list, L40S, 240G, 6:00 h,
     disk rule F - 180 >= 20; bash -n
 (7) the packing on S-net's real smoke peak: 2 + 2; one arm done -> 4; a peak too large refused; a small card -> fewer
 (9) resume: the byte ledger never counts a rerun twice (j4_cap.claim's real file; drop_stale_claims, reconcile_ledger)
 (10) requeue: the slurm's own trap block under bash (USR1 -> both drivers stopped, scontrol requeue, exit 0)
 (12) check 2 record-only + the precision probe on a step written by the real writer; stop at max|diff|/max|c| >= 1e-3:
     a stored c off by 1e-4 (TF32-sized) does not stop, off by 1e-2 (bug-sized) stops
 (13) the network arm alone (CAPNET_SUB=cap_net_2) and j4_capnet2.slurm (its guard under bash)
 (11) reuse guard: the slurm's arm 2 guard block under bash (CAPBOTH_REUSE_JOB, done/REUSED.txt)
 (8) every fire on every step THROUGH THE REAL CAPTURE WRITERS (S-cap-T3's toy factory: v2_rec.install, install_acc;
     j4_cap.after_march): the march unchanged; S-cap's pick on n % 3 steps, the fires only on the others; every fire a
     record; steps off the grid without a fire dropped; j4_cap restored
    python -B test_j4_capnet.py     (CAPNET_W, CAPNET_REC, CAPNET_SNET, CAPNET_NIGHT optional on the laptop)"""
import argparse
import csv
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_capnet as CN  # noqa: E402  (j4_capt3, j4_snet_entry: no jax)
import numpy as np  # noqa: E402

CT, E, CAP, SS, SC, SX, HI, NN = CN.CT3, CN.E, CN.CAP, CN.SS, CN.SC, CN.SX, CN.HI, CN.NN
assert "jax" not in sys.modules, "the S-cap-net modules imported jax"
# JOB MODE (2 Dec 2026, job 31394952 failed at test (5b) on a laptop path no job has): when NIGHT is exported (the slurm
# exports it) no laptop copy is ever used; every real file comes from NIGHT or the CAPNET_* variables of the slurm's
# unit-test line.  The laptop copies are a fallback only when NIGHT is not set.
JOB_MODE = bool(os.environ.get("NIGHT"))
DL = [] if JOB_MODE else [p for p in ("/mnt/c/Users/mouza/Downloads", r"C:\Users\mouza\Downloads") if os.path.isdir(p)]
SAVED = dict(STENCILS=SC.STENCILS, load_stencil=SC.load_stencil, StencilCorr=SC.StencilCorr)
PINNED_2C70 = {                                     # git show 2c70c877:<file> | sha256sum (arm 1's code path, S-net's)
    "j4_capt3.py": "b0a030977eedc208a2ad2072a4e14690ee80c97d68242eb4e58d2a7b713ad414",
    "j4_capt3.slurm": "24da5ddc832d7b7e624508635a045031df0140388780b5bea3a43b1ec649fdcc",
    "test_j4_capt3.py": "5c736b22a85dc0221501b0c0e39e1bd9cf27dfe4e0ed91fe22a82c7a8da7cee1",
    "j4_cap.py": "2711c2668ebf21564580fe4745ecc9453641c1f04745a95223e0f5850c020a9b",
    "j4_ss.py": "e8ac06d669f057651eade29c3f9144b755603dcf2e25056e28f3638fccc9f33e",
    "j4_sc.py": "3552cde37dd67a611674f6a1d3946cb16f3c597120bcfda47fb229b089073402",
    "j4_snet_entry.py": "c3a9fa4f0c4d5d3b1ffb539e544c5d83abcd82d6a80518a4f2cbe2915d0692aa",
    "j4_snet.py": "7ef2e4cbbbd0c9924237c44f6d607ea9b90192d88b2c97ffe996fe50572c1a4c",
    "j4_nn.py": "0d66cd8d291aa0050a0bb4c8b839a6564cf8f891823d77ecfb895d820bf5c366"}


def restore():
    for k, v in SAVED.items():
        setattr(SC, k, v)
    E.CHECK["on"] = False


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def ns(night, **kw):
    d = dict(night=night, sstop="sstop", j2="j2r2", sc="sc", cf=None, cpus=16, snet="snet_2")
    d.update(kw)
    return types.SimpleNamespace(**d)


def expect_exit(fn, code, what):
    try:
        fn()
    except SystemExit as ex:
        assert ex.code == code or (code is None and ex.code not in (0, None)), (what, ex.code)
        return
    raise AssertionError("%s: no SystemExit" % what)


def nort(cm):
    return [y for i, y in enumerate(cm) if cm[i - 1] != "--out-root"]


# ------------------------------------------------------------------------------------------------ (1) plan
def test_plan(root):
    night = os.path.join(root, "night")
    a = ns(night)
    H1, H2 = CN.arm_dir(a, "al1"), CN.arm_dir(a, "net")
    assert H1 == os.path.join(night, "cap_t3") and H2 == os.path.join(night, "cap_net")
    import j4_snet as JSN
    assert CN.TAG_NET == JSN.tag_sn("NETT3") and CN.TAG_AL1 == SS.tag_ss("A3")
    for which, H in (("al1", H1), ("net", H2)):
        P = CN.plan(a, which)
        nh = 2 if which == "al1" else 0
        assert len(P) == 7 + nh and [(x[2], x[3]) for x in P] == CAP.CAP_RUNGS + (CT.HERM_RUNGS if nh else [])
        for tid, kind, c, N, cmd, env, base in P:
            if kind == "HERM":
                ref, renv, rbase = CT.cmd_herm(a, H1, c, N)
                assert rbase == base and renv == env
                sw = list(ref)
                sw[sw.index("--cap-gb") + 1] = str(CN.CAP_GB)
                assert cmd == sw or nort(cmd) == nort(sw), (cmd, sw)
                assert cmd[2] == os.path.join(CT.CODE, "j4_capt3.py") and "--all-fires" not in cmd
                continue
            assert base == SX.base_of(H, CN.ARMS[which]["tag"]) and cmd[2] == CN.THIS and cmd[3] == "run"
            ref, renv, rbase = CT.cmd_t3(a, H1, c, N)
            assert renv == env
            sw = list(ref)
            sw[sw.index("--stencil") + 1] = CN.ARMS[which]["stencil"]
            sw[sw.index("--cf") + 1] = H2 if which == "net" else SC.cf_dir(a)
            sw[sw.index("--budget") + 1] = os.path.join(H, "done")
            sw[sw.index("--cap-gb") + 1] = str(CN.CAP_GB)
            sw.insert(sw.index("--cap-gb") + 2, "--all-fires")
            assert nort(cmd[:2] + cmd[3:]) == nort(sw[:2] + sw[3:]), (cmd, sw)
            assert cmd[cmd.index("--variant") + 1] == "T3" and cmd[cmd.index("--child") + 1] == "sc"
            assert cmd[cmd.index("--arm") + 1] == "LIN_ALT_g0.4" and cmd[cmd.index("--exit") + 1] == "on"
            assert ("--held-out" in cmd) == (c == "KHk0p0336_64") and "--check" not in cmd and "--tight-probe" not in cmd
            pa = CN.parser().parse_args(cmd[3:])
            assert pa.all_fires and pa.cap_gb == CN.CAP_GB and pa.every == 3 and pa.child == "sc"
            assert pa.stencil == CN.ARMS[which]["stencil"]
        items = CN.smoke_items(a, which)
        want = [("cap", "KHr_64", 215), ("t3check", "KHk0p0336_64", 192)] + ([("herm", "KHr_64", 192)] if nh else [])
        assert [(k, c, N) for k, c, N, *_ in items] == want
        cmd = items[0][4]
        pa = CN.parser().parse_args(cmd[3:])
        assert cmd[cmd.index("--max-steps") + 1] == "31" and pa.tight_probe and pa.all_fires and pa.steps_from == 21
        cmd = items[1][4]
        assert "--check" in cmd and cmd[cmd.index("--max-steps") + 1] == "3" and "--held-out" in cmd and "--all-fires" in cmd
    assert CN.ref_dir(a, "net", "KHr_64", 192) is None and CN.ref_dir(a, "al1", "KHr_64", 192) is None
    for which, H in (("al1", H1), ("net", H2)):
        for bad in (CN.arm_dir(a, "net" if which == "al1" else "al1"), os.path.join(night, "snet_2"), night,
                    os.path.join(night, "sstop"), os.path.join(night, "elsewhere")):
            expect_exit(lambda: CN.out_guard(a, which, bad), 2, bad)
        CN.out_guard(a, which, H)
    base = ["run", "--case", "KHr_64", "--N", "192", "--arm", "LIN_ALT_g0.4", "--out-root", "x", "--budget", "b",
            "--child", "sc", "--variant", "T3", "--stencil", "NET-LS", "--cf", "cf"]
    for bad in (["--stencil", "C-5"], ["--variant", "T1"], ["--child", "plain"]):
        expect_exit(lambda: CN.parser().parse_args(base + bad), 2, bad)
    expect_exit(lambda: CN.main(base + ["--exit", "off"]), None, "exit off")
    print("ok (1) plan, both arms: 7 captures each == S-cap-T3's capture command with this script, the arm's stencil / cf "
          "/ budget, --cap-gb 90, --all-fires (run folders %s, %s); al1 also S-cap-T3's 2 HERM commands with --cap-gb 90; "
          "smoke items; out_guard (the other arm's folder refused); wrong stencil / variant / child / exit refused" % (
              CN.TAG_AL1, CN.TAG_NET))


# ------------------------------------------------------------------------------------------------ real files
def real_weights():
    p = os.environ.get("CAPNET_W") or ""
    if not p:
        for d in DL:
            q = os.path.join(d, "solver_job_results_20261130", "NNool_31318733", "train", "LS_s2", "params_final.pkl")
            if os.path.exists(q):
                p = q
    assert p and os.path.exists(p), "the pinned weights file was not found (set CAPNET_W)"
    return p


def real_record():
    """(d_k, d_(k-1)) float64 of D1's KHk0p048_64 'first' held row 0: x19 channels 0-4 / 5-9 x sd (j4_cf._fields)"""
    rd = os.environ.get("CAPNET_REC") or ""
    if rd:
        xp, cp = os.path.join(rd, "x19_held.npy"), os.path.join(rd, "prep", "KHk0p048_64.csv")
    else:
        for d in DL:
            q = os.path.join(d, "solver_job_results_20261130", "D1_KHk0p048_64_first_held_row0")
            if os.path.isdir(q):
                xp, cp = os.path.join(q, "x19_held_row0_ch0-9.prefix"), os.path.join(q, "KHk0p048_64.csv")
                assert sha256(xp) == "5528ed2fd4d5839c77bffbf903f96a5b4817f6febb537116ac787641c9adbb10"
                break
        else:
            raise AssertionError("the real record was not found (set CAPNET_REC)")
    with open(xp, "rb") as fh:
        ver = np.lib.format.read_magic(fh)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dt = rd(fh)
        off = fh.tell()
    assert dt == np.dtype("<f4") and not fortran and shape[1:] == (19, 64, 64, 64), (shape, dt)
    x = np.array(np.memmap(xp, dtype="<f4", mode="r", offset=off, shape=(10, 64, 64, 64)), np.float64)
    row = [r for r in csv.DictReader(open(cp)) if r["split"] == "held" and int(r["row"]) == 0]
    assert len(row) == 1, "held row 0 not unique in %s" % cp
    sd = np.array([float(row[0]["sd%d" % i]) for i in range(5)])
    assert np.all(sd > 0) and np.all(np.isfinite(x))
    return x[:5] * sd[:, None, None, None], x[5:10] * sd[:, None, None, None], row[0]["rid"]


def cf_with_weights(root, name):
    cf = os.path.join(root, name)
    os.makedirs(os.path.join(cf, "W"), exist_ok=True)
    shutil.copy(real_weights(), E.params_path(cf))
    return cf


# ------------------------------------------------------------------------------------------------ (2) binding
def test_binding(root):
    cf = cf_with_weights(root, "cf2b")
    out = os.path.join(root, "b_out")
    seen = {}
    old = CT.run_child
    p0 = CAP.pick_cap

    def probe(a):
        seen.update(load=SC.load_stencil is E.load_st, cls=SC.StencilCorr is E.NetCorr, chk=E.CHECK["on"],
                    names=E.NET in SC.STENCILS, stencil=a.stencil, allf=CAP.pick_cap is not p0)
        import hl_driver as D
        os.makedirs(D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else ""), exist_ok=True)
        return 0
    argv = ["run", "--case", "KHk0p0336_64", "--N", "192", "--arm", "LIN_ALT_g0.4", "--out-root", out, "--budget",
            os.path.join(root, "bud"), "--child", "sc", "--variant", "T3", "--stencil", "NET-LS", "--cf", cf,
            "--max-steps", "3"]
    import hl_driver as D
    ck = os.path.join(D.run_folder(out, HI.ARM, "KHk0p0336_64", 192) + "_smoke", E.CHECK_FILE)
    CT.run_child = probe
    try:
        for chk in (False, True):
            for allf in (False, True):
                seen.clear()
                restore()
                assert CN.main(argv + (["--check"] if chk else []) + (["--all-fires"] if allf else [])) == 0
                assert seen == dict(load=True, cls=True, chk=chk, names=True, stencil="NET-LS", allf=allf), seen
                assert CAP.pick_cap is p0
                j = HI.J.rjson(ck)
                assert j and j["stencil"] == "NET-LS" and j["params_sha256"] == E.PARAMS_SHA and j["check"] == chk, j
        restore()
        os.remove(ck)
        al1 = [x if x != "NET-LS" else "A-L1" for x in argv]
        al1[al1.index("--cf") + 1] = os.path.join(root, "no_net_here")
        seen.clear()
        assert CN.main(al1 + ["--all-fires"]) == 0
        assert seen == dict(load=False, cls=False, chk=False, names=False, stencil="A-L1", allf=True), seen
        assert not os.path.exists(ck), "an A-L1 run wrote snet_check.json"
        restore()
        bad = os.path.join(root, "cf_bad")
        os.makedirs(os.path.join(bad, "W"))
        expect_exit(lambda: CN.main([x if x != cf else bad for x in argv]), 2, "weights absent")
        open(E.params_path(bad), "wb").write(open(real_weights(), "rb").read() + b"\0")
        expect_exit(lambda: CN.main([x if x != cf else bad for x in argv]), 2, "weights not the pinned file")
    finally:
        CT.run_child = old
        CAP.pick_cap = p0
        restore()
    print("ok (2) the child: NET-LS -> j4_capt3.run_child reached with load_stencil -> load_st, StencilCorr -> NetCorr, "
          "--check -> CHECK, inside run_with_box (snet_check.json); A-L1 -> S-cheap's own names, no snet_check.json; "
          "--all-fires -> j4_cap's capture names bound for the call and restored; weights absent / not pinned: exit 2")


# ------------------------------------------------------------------------------------------------ (3) real record
def installed_corrector(cf, check=False):
    a = argparse.Namespace(cf=cf, check=check)
    CN.install_net(a)
    st = SC.load_stencil(E.NET, cf)
    lin = types.SimpleNamespace(mode="ALT", g=0.4, rec=None, cnt=dict(fires=0, gate_open=0, no_dprev=0))
    o = SC.StencilCorr.from_lin(lin, st)
    assert type(o).__name__ == "NetCorr" and o.net == E.NET
    return o, lin


def fire(o, d, dp):
    import jax.numpy as jnp
    c, info = o.correct(None, 2, None, jnp.asarray(d), 1.0, dict(d_prev=jnp.asarray(dp)), 0.5, None, 0.01, 0.0)
    assert c is not None and info.get("lin"), info
    return np.asarray(c, np.float64)


def test_real_record(root):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    w = real_weights()
    assert sha256(w) == E.PARAMS_SHA == "2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc", sha256(w)
    cf = cf_with_weights(root, "cf3")
    d, dp, rid = real_record()
    try:
        o, lin = installed_corrector(cf)
        c_inst = fire(o, d, dp)
        assert lin.cnt["fires"] == 1
        P, W_R1, _, sha = E.load_params(cf)
        assert sha == E.PARAMS_SHA
        c_snet = np.asarray(E.fire_fn(W_R1, E.NET)(E.device_params(P), jnp.asarray(d), jnp.asarray(dp)))
        sc_ = float(np.max(np.abs(c_snet)))
        e1 = float(np.max(np.abs(c_inst - c_snet))) / sc_
        assert e1 <= 1e-12, e1
        z = {"d_05": d, "d_04": dp}
        c_off = CN.cmap_net(cf)(z, 5)
        e2 = float(np.max(np.abs(c_off - c_snet))) / sc_
        assert e2 <= 1e-12, e2
        c64 = CN.cmap_net(cf, np64=True)(z, 5)
        e3 = float(np.max(np.abs(c64 - c_snet))) / sc_
        c_r1 = np.asarray(E.fire_fn(W_R1, E.NET_R1)(E.device_params(P), jnp.asarray(d), jnp.asarray(dp)))
        net_share = float(np.max(np.abs(c_snet - c_r1))) / sc_
        assert net_share > 1e-6, net_share
    finally:
        restore()
    print("ok (3) real record %s: weights sha256 %s...; the installed corrector == S-net's apply path (fire_fn) %.1e "
          "(<= 1e-12); the independent offline map (numpy features + numpy R-1 + j4_nn's network) == it %.1e (<= 1e-12); "
          "numpy float64 network %.1e (record only); network term %.2e of max|c|" % (rid, E.PARAMS_SHA[:8], e1, e2, e3,
                                                                                      net_share))
    return d, dp


# ------------------------------------------------------------------------------------------------ (4) real writer
def one_cap(d, dp, c, rng):
    u1 = rng.normal(size=d.shape) * 1e-2
    d2 = 0.3 * d + 1e-3 * rng.normal(size=d.shape) * float(np.std(d))
    P = [dict(k=0, net_on=False, nd=2.0, nds=2.0, q=0.6), dict(k=1, net_on=True, nd=1.0, nds=1.0, q=0.5),
         dict(k=2, net_on=False, nd=0.3, nds=0.3, q=0.3)]
    keep = {1: dict(u=u1, d=d, d_prev=dp, D_prev=dp, c=c), 2: dict(u=u1 + d + c, d=d2, d_prev=d, D_prev=d + c, c=None)}
    u_last = u1 + d + c + d2
    return dict(passes=P, keep=keep, outcome="accepted", h=0.01, dt=0.01, nu=1e-3, e_ref=1.0, w=np.ones(5),
                u0=u1 - dp, u_last=u_last, u_acc=u_last.copy(), n_step_call=3, attempt=0, reason=None, S={})


def write_step(root, name, cap):
    BOX = dict(caps={3: cap}, err=[], sch=object())
    ACC = dict(err=[], kept=1)
    us = cap["u_last"] + 1e-4

    def present(c_):
        return us, dict(method="newton", rule="newton_1e-11_root", label_ok=True, res_over_nu=1e-11, cls="M",
                        log={"newton": {}})

    def label(c_):
        return CT.label_routes_t3(c_, present, lambda c2, u: (None, {}), lambda c2, u: 1e-11, None)
    d = os.path.join(root, name)
    os.makedirs(d)
    a = argparse.Namespace(case="KHr_64", N=215, arm="LIN_ALT_g0.4", child="sc", stencil="NET-LS", held_out=False,
                           exit="on", every=3, budget=os.path.join(root, name + "_bud"), cap_gb=32.0)
    with CT.t3_columns():
        st = CAP.after_march(a, BOX, ACC, d, label_fn=label, tight_fn=lambda c_, u: np.asarray(u) * 0.5)
    assert st["ok"] and st["size"]["granted"] and st["records"] == 2, st
    return os.path.join(d, "cap")


def test_writer(root, d, dp):
    import jax.numpy as jnp
    cf = cf_with_weights(root, "cf4")
    try:
        o, _ = installed_corrector(cf)
        c = fire(o, d, dp)
        P, W_R1, _, _ = E.load_params(cf)
        c_r1 = np.asarray(E.fire_fn(W_R1, E.NET_R1)(E.device_params(P), jnp.asarray(d), jnp.asarray(dp)))
    finally:
        restore()
    rng = np.random.default_rng(5)
    cmap = CN.cmap_net(cf)
    good = write_step(root, "w_good", one_cap(d, dp, c, rng))
    z = np.load(os.path.join(good, "step00003.npz"))
    assert z["d_01"].dtype == np.float64 and z["d_00"].dtype == np.float64 and z["c_01"].dtype == np.float32
    assert str(z["stencil"]) == "NET-LS" and list(z["fires"]) == [1]
    r = CAP.check_dir(good, cmap)
    assert r["ok"] and r["files"] == 1 and r["fires"] == 1 and r["c_max_rel"] <= CAP.C_TOL, r
    rs = {}
    for name, cb in (("w_r1", c_r1), ("w_off", c * (1 + 1e-5))):
        bad = write_step(root, name, one_cap(d, dp, cb, np.random.default_rng(5)))
        rb = CAP.check_dir(bad, cmap)
        assert not rb["ok"] and not rb["c_ok"] and rb["finite"] and rb["c_max_rel"] > CAP.C_TOL, (name, rb)
        rs[name] = rb["c_max_rel"]
    print("ok (4) check 2 through j4_cap.after_march (S-cap-T3's columns and label route): the corrector's c on the "
          "real record passes (%.1e <= %g); stored c = R-1 alone refused (%.1e), c x (1 + 1e-5) refused (%.1e)" % (
              r["c_max_rel"], CAP.C_TOL, rs["w_r1"], rs["w_off"]))


# ------------------------------------------------------------------------------------------------ (5) S-net's files
def snet_copy():
    p = os.environ.get("CAPNET_SNET") or ""
    if p:
        return p, True
    for d in DL:
        q = os.path.join(d, "solver_job_results_20261130", "Snet_31354338")
        if os.path.isdir(q):
            return q, False
    raise AssertionError("S-net's folder was not found (CAPNET_SNET)")


def test_snet_files(root):
    S, in_job = snet_copy()
    a = ns(os.path.dirname(S), snet=os.path.basename(S))
    g = CN.snet_guard(a)
    assert g["sha256"] == CN.SN_TABLE_SHA
    fake = os.path.join(root, "fake_night")
    shutil.copytree(os.path.join(S, "done"), os.path.join(fake, "snet_2", "done"),
                    ignore=shutil.ignore_patterns("*.rc"))
    os.makedirs(os.path.join(fake, "snet_2", "report"))
    t = os.path.join(fake, "snet_2", "report", "sn_table.csv")
    shutil.copy(os.path.join(S, "report", "sn_table.csv"), t)
    af = ns(fake)
    CN.snet_guard(af)
    open(t, "a").write("\n")
    expect_exit(lambda: CN.snet_guard(af), 2, "spoiled sha")
    rows = list(csv.DictReader(open(os.path.join(S, "report", "sn_table.csv"))))
    for r in rows:
        if r["arm_id"] == "NETT3" and r["case"] == "TGVk0p2_64" and r["N"] == "156":
            r["ok"] = "False"
    with open(t, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    old = CN.SN_TABLE_SHA
    CN.SN_TABLE_SHA = sha256(t)
    try:
        expect_exit(lambda: CN.snet_guard(af), 2, "a NETT3 row not ok")
    finally:
        CN.SN_TABLE_SHA = old
    extra = "laptop copy: table only (no run folders)"
    if in_job:
        H = os.path.join(root, "est")
        os.makedirs(os.path.join(H, "done"))
        os.makedirs(os.path.join(H, "report"))
        est = CN.refs_and_estimate(a, "net", H)
        assert est["ok"] and len(est["rows"]) == 7 and est["total_gb"] <= CN.CAP_GB, est
        for c, N in CAP.CAP_RUNGS:
            dref = CN.ref_dir(a, "net", c, N)
            ss = HI.J.rjson(os.path.join(dref, "sstop_variant.json"), {})
            ok, why = CT.t3_ok(ss)
            assert ok, (c, N, why)
            assert not CT.t3_ok(dict(ss, violations=1))[0]
        extra = "the job's folder: seven NETT3 runs found, estimate %.2f GB (%d records), T3 gate ok on each real " \
                "sstop_variant.json" % (est["total_gb"], sum(r["records"] for r in est["rows"]))
    print("ok (5) S-net's real sn_table.csv (%s): snet_guard ok; spoiled sha256 refused; a NETT3 row not ok refused; %s"
          % (S, extra))


# ------------------------------------------------------------------------------------------------ (6) the slurm
def lines(p):
    return [ln.rstrip("\n") for ln in open(p)]


def py_args(line, script="j4_capnet.py"):
    """the driver arguments of a '<script> all ...' launch line, the shell variables kept as written"""
    m = re.search(re.escape(script) + r" (all .*?)(>>|$)", line)
    return m.group(1).split() if m else None


def test_slurm(root):
    s1 = os.path.join(CODE, "j4_capt3.slurm")
    sb = os.path.join(CODE, "j4_capboth.slurm")
    for f, want in PINNED_2C70.items():
        got = sha256(os.path.join(CODE, f))
        assert got == want, "%s changed since 2c70c877 (%s)" % (f, got)
    A, B = lines(s1), lines(sb)
    allowed = {                                       # j4_capt3.slurm lines not copied verbatim, each with its replacement
        "#SBATCH -p mit_normal_gpu": "#SBATCH -p mit_normal_gpu,mit_preemptable",
        "#SBATCH --time=03:00:00": "#SBATCH --time=06:00:00", "#SBATCH -J j4_capt3": "#SBATCH -J j4_capboth",
        "#SBATCH --mem=160G": "#SBATCH --mem=240G",
        "export HN_SUB=cap_t3": None, "export IL_DATA_ROOT=$H/il_data": None,
        "[ -e $H/done/DONE ] && { echo \"== DONE already\"; exit 0; }":
            "if [ -e $H/done/DONE ] && [ -e $H2/done/DONE ]; then echo \"== DONE already (both arms)\"; exit 0; fi",
        "CH=\"\"": None, "export JAX_COMPILATION_CACHE_DIR=$H/jax_cache RCS_NO_POOL=1": "export RCS_NO_POOL=1"}
    body = [ln for ln in A if ln.strip() and not ln.startswith("# ") and not ln.startswith("echo \"== j4_capt3 START")]
    i_tr = next(i for i, ln in enumerate(body) if ln.startswith("stop_requeue()"))
    i_mon = next(i for i, ln in enumerate(body) if ln.startswith("( while true; do"))
    body = body[:i_tr] + body[i_tr + 3:i_mon]       # the trap block and the monitor / launch lines are replaced
    Bs = set(B)
    missing = []
    for ln in body:
        if ln in allowed:
            if allowed[ln] is not None:
                assert allowed[ln] in Bs, (ln, allowed[ln])
            continue
        if ln.startswith("( cd $S5_CODE_ROOT && sha256sum") or ln.startswith("    experiments/") or \
                ln.startswith("    integrators/"):
            continue                                  # CODE_SHA256 block: tee'd to both arms' logs (checked below)
        if ln not in Bs:
            missing.append(ln)
    assert not missing, missing
    assert any("hl_driver.py | tee $H/log/CODE_SHA256_" in ln for ln in B)
    # the launches: both arms through j4_capnet.py; al1 with S-cap-T3's driver arguments (--night --sstop --j2 --cf)
    jA = open(s1).read().replace("\\\n", " ").splitlines()
    jB = open(sb).read().replace("\\\n", " ").splitlines()
    x = py_args([ln for ln in jA if "j4_capt3.py all" in ln and not ln.startswith("#")][0], "j4_capt3.py")
    assert not [ln for ln in jB if "j4_capt3.py all" in ln and not ln.startswith("#")], "j4_capt3.py all still launched"
    L = [ln for ln in jB if "j4_capnet.py all" in ln and not ln.startswith("#")]
    al = [py_args(ln) for ln in L if "--which al1" in ln]
    nt = [py_args(ln) for ln in L if "--which net" in ln]
    assert len(al) == 2 and len(nt) == 2, L
    core = x[1:-3]                                    # --night $NIGHT --sstop sstop --j2 ${J2_SUB:-j2r2} --cf $CF
    assert core == ["--night", "$NIGHT", "--sstop", "sstop", "--j2", "${J2_SUB:-j2r2}", "--cf", "$CF"], core
    assert al[0] == ["all", "--which", "al1"] + core + ["--smoke-only"], al[0]
    assert al[1] == ["all", "--which", "al1"] + core + ["--cpus", "$N1"], al[1]
    assert nt[0] == ["all", "--which", "net", "--night", "$NIGHT", "--j2", "${J2_SUB:-j2r2}", "--smoke-only"], nt[0]
    assert nt[1] == ["all", "--which", "net", "--night", "$NIGHT", "--j2", "${J2_SUB:-j2r2}", "--cpus", "$N2"], nt[1]
    for ln in L:
        e, lg = ("$ENV1", ">> $H/log/j4_capnet_al1.log 2>&1 &") if "--which al1" in ln else (
            "$ENV2", ">> $H2/log/j4_capnet.log 2>&1 &")
        assert ln.strip().startswith("env %s $PY -B $T/j4_capnet.py all" % e) and ln.rstrip().endswith(lg), ln
    assert 'ENV1="HN_SUB=cap_t3 IL_DATA_ROOT=$H/il_data JAX_COMPILATION_CACHE_DIR=$H/jax_cache"' in B
    assert 'ENV2="HN_SUB=cap_net IL_DATA_ROOT=$H2/il_data JAX_COMPILATION_CACHE_DIR=$H2/jax_cache"' in B
    assert "H=$NIGHT/cap_t3" in B and "H2=$NIGHT/cap_net" in B
    for k in ("--exclude=", "-c 16", "--requeue", "--signal=B:USR1@600", "--gres=gpu:l40s:1"):
        assert [ln for ln in A if k in ln] == [ln for ln in B if k in ln], k
    assert "#SBATCH --mem=240G" in B and "#SBATCH --time=06:00:00" in B
    assert "awk -v f=\"$CAPT3_DISK_F\" 'BEGIN { x = f - 180; printf \"%.1f\", x; exit !(x >= 20) }'" in " ".join(B)
    assert "2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc" in " ".join(B)
    assert CN.SN_TABLE_SHA in " ".join(B) and "test_j4_capnet.py" in " ".join(B) and "test_j4_snet.py" in " ".join(B)
    # the al1 plan from the launch arguments (this parser) == S-cap-T3's plan with the intended changes (test 1's rule)
    night = os.path.join(root, "n6")
    sub = {"$NIGHT": night, "${J2_SUB:-j2r2}": "j2r2", "$CF": os.path.join(night, "j4a", "cf"), "$N1": "2"}
    pa = CN.parser().parse_args([sub.get(t, t) for t in al[1]])
    pt = CT.parser().parse_args([sub.get(t, t) for t in x[:-3]])
    assert pa.which == "al1" and pa.cpus == 2 and (pa.night, pa.sstop, pa.j2, pa.cf) == (pt.night, pt.sstop, pt.j2, pt.cf)
    pa.sub = "cap_t3"
    P = CN.plan(pa, "al1")
    R = CT.plan(pt, os.path.join(night, "cap_t3"))
    assert [(t[0], t[2], t[3]) for t in P] == [(t[0], t[2], t[3]) for t in R]
    for p, r in zip(P, R):
        rc = list(r[4])
        rc[rc.index("--cap-gb") + 1] = str(CN.CAP_GB)
        if p[1] == "cap":
            rc.insert(rc.index("--cap-gb") + 2, "--all-fires")
            rc[2] = CN.THIS
        assert nort(p[4]) == nort(rc) and p[5] == r[5] and p[6] == r[6], (p[4], rc)
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n", sb], capture_output=True)
        assert r.returncode == 0, r.stderr
    print("ok (6) combined slurm: j4_capt3.slurm's guard / read / unit-test lines verbatim; both arms through j4_capnet.py "
          "(al1 with S-cap-T3's driver arguments; net); the al1 plan == S-cap-T3's 9 runs with --cap-gb 90 and --all-fires "
          "on the captures (the intended new config); arm code unchanged since 2c70c877 (%d files, sha256); partitions, "
          "requeue, USR1, exclude list, L40S, 240G, 6:00 h, disk rule F - 180; bash -n" % len(PINNED_2C70))


# ------------------------------------------------------------------------------------------------ (7) packing
def test_pack():
    S, _ = snet_copy()
    peak = HI.J.rjson(os.path.join(S, "done", "smoke.json"))["peak_bytes"]
    assert 1.0e9 < peak < 2.0e9, peak
    card = 46068.0
    r = CN.pack_of(card, [("al1", peak, True), ("net", peak, True)])
    assert r["ok"] and r["arms"]["al1"]["n"] == 2 and r["arms"]["net"]["n"] == 2, r
    assert r["used_mib"] <= 0.9 * card
    r = CN.pack_of(card, [("al1", None, False), ("net", peak, True)])
    assert r["ok"] and r["arms"]["al1"]["n"] == 0 and r["arms"]["net"]["n"] == 4, r
    r = CN.pack_of(card, [("al1", 30e9, True), ("net", peak, True)])
    assert not r["ok"], r
    r = CN.pack_of(8000.0, [("al1", peak, True), ("net", peak, True)])
    assert r["ok"] and r["arms"]["al1"]["n"] + r["arms"]["net"]["n"] < 4 and r["used_mib"] <= 0.9 * 8000, r
    r = CN.pack_of(card, [("al1", peak, True), ("net", peak, True)], cpus=2)
    assert r["arms"]["al1"]["n"] == 1 and r["arms"]["net"]["n"] == 1, r
    print("ok (7) packing on S-net's real smoke peak %.2f GB: both arms 2 + 2 (%.0f of %.0f MiB); one arm done -> 4; a "
          "30 GB peak refused; an 8 GB card -> fewer; 2 cpus -> 1 + 1" % (peak / 1e9, CN.pack_of(
              card, [("al1", peak, True), ("net", peak, True)])["used_mib"], card))


# ------------------------------------------------------------------------------------------------ (5b) estimate on A3
A3_RUNS = [p for d in DL for p in [os.path.join(d, "HERMES_ScapT3_submit_20261202")] if os.path.isdir(p)]


def test_estimate_a3():
    """the byte estimate of this capture rule on S-stop A3's seven real passes.csv (laptop copy of NIGHT/sstop, sha-equal):
    fire records == every fire of each step's first full attempt == the table's fire count; <= 90 GB"""
    night = os.environ.get("CAPNET_NIGHT") or os.environ.get("NIGHT") or (A3_RUNS[0] if A3_RUNS else None)
    assert night and os.path.isdir(os.path.join(night, "sstop", "runs")), (
        "S-stop's runs were not found under %r (CAPNET_NIGHT / NIGHT in the job; the laptop copy otherwise)" % night)
    a = ns(night)
    paths, fires_tab = [], 0
    tab = {(r["case"], r["N"]): r for r in csv.DictReader(open(os.path.join(night, "sstop", "report", "ss_table.csv")))
           if r.get("arm_id") == "A3"}
    for c, N in CAP.CAP_RUNGS:
        d = CN.ref_dir(a, "al1", c, N)
        assert d and os.path.exists(os.path.join(d, "passes.csv")), (c, N, d)
        paths.append((c, N, os.path.join(d, "passes.csv")))
        fires_tab += int(float(tab[(c, str(N))]["fires"]))
    est = CN.estimate_rows(paths)
    old = [CAP.estimate_run(p) for _, _, p in paths]
    n_first = 0
    for _, _, p in paths:
        att = CAP.first_attempts(list(csv.DictReader(open(p))))
        n_first += sum(1 for P in att.values() for r in P if CAP._truth(r.get("net_on")))
    assert est["fire_records"] == n_first, (est["fire_records"], n_first)
    assert est["ok"] and est["total_gb"] + est["smoke_gb_max"] <= CN.CAP_GB, est
    assert est["fire_records"] > 2.5 * sum(o["first_fires"] + o["later_fires"] for o in old)
    assert sum(r["plain_after"] for r in est["rows"]) == sum(o["plain_after"] for o in old)
    print("ok (5b) the estimate on S-stop A3's seven real passes.csv: %d records, %d fire records (== every fire of the "
          "first full attempts, %d; the table's fires %d; S-cap-T3's rule gave %d), %.2f GB + smoke <= %.2f GB <= %.0f GB"
          % (est["records"], est["fire_records"], n_first, fires_tab,
             sum(o["first_fires"] + o["later_fires"] for o in old), est["total_gb"], est["smoke_gb_max"], CN.CAP_GB))


# ------------------------------------------------------------------------------------------------ (8) every fire (toy)
def test_all_fires(root):
    """the capture rule through the REAL capture writers (v2_rec.install + j4_cap.install_acc in S-cap-T3's toy factory,
    j4_cap.after_march with S-cap-T3's columns) under all_fires(): the march unchanged; every step captured; on n % 3
    steps S-cap's pick, on others the fires only; steps off the grid without a fire dropped before labelling"""
    import test_j4_capt3 as TC3
    p0, w0, a0 = CAP.pick_cap, CAP.want_every, CAP.after_march
    n_off, n_on, n_fire_rec, n_fires = 0, 0, 0, 0
    ref_steps, old_steps = {}, {}
    for rej, dt in TC3.TSS.MARCHES:                  # S-cap-T3's rule on the same marches: the steps it captures
        old_steps[(rej, dt)] = sorted(TC3.toy_pair(rej, dt)[2]["BOX"]["caps"])
    with CN.all_fires():
        assert CAP.pick_cap is not p0 and CAP.want_every is not w0 and CAP.after_march is not a0
        for rej, dt in TC3.TSS.MARCHES:
            base, x, cap, b0, b1 = TC3.toy_pair(rej, dt)
            ok, why = TC3.TP.same(base, x)
            assert ok, (rej, dt, why)
            BOX = cap["BOX"]
            assert not BOX["err"], BOX["err"]
            for st, c in BOX["caps"].items():
                F = [int(p["k"]) for p in c["passes"] if p.get("net_on")]
                n_fires += len(F)
                if st % 3 == 0:
                    assert sorted(c["keep"]) == p0(c), (st, sorted(c["keep"]))
                    n_on += 1
                else:
                    assert sorted(c["keep"]) == sorted(F), (st, sorted(c["keep"]), F)
                    n_off += 1
            ref_steps[(rej, dt)] = sorted(BOX["caps"])
        # after_march on the last march: off-grid steps without a fire dropped, every fire a record
        d = os.path.join(root, "af_run")
        os.makedirs(d)
        nofire_off = [n for n, c in BOX["caps"].items() if n % 3 and not any(p.get("net_on") for p in c["passes"])]
        want_steps = len(BOX["caps"]) - len(nofire_off)
        fires = {n: [int(p["k"]) for p in c["passes"] if p.get("net_on")] for n, c in BOX["caps"].items()}

        def present(c):
            return np.asarray(c["u_last"], np.float64) + 1e-3, dict(method="newton", rule="newton_1e-11_root",
                                                                    label_ok=True, res_over_nu=1e-11, cls="M",
                                                                    log={"newton": {}})

        def label(c):
            return CT.label_routes_t3(c, present, lambda c_, u: (None, {}), lambda c_, u: 7e-12, None)
        with CT.t3_columns():
            st = CAP.after_march(argparse.Namespace(case="KHr_64", N=215, arm="LIN_ALT_g0.4", child="sc",
                                                    stencil="A-L1", held_out=False, exit="on", every=3,
                                                    budget=os.path.join(root, "af_bud"), cap_gb=CN.CAP_GB),
                                 BOX, cap["ACC"], d, label_fn=label, tight_fn=lambda c_, u: 0.5 * np.asarray(u))
        assert st["ok"] and st["steps"] == want_steps and BOX["all_fires_dropped"] == len(nofire_off), (st, nofire_off)
        recs = HI._rcsv(os.path.join(d, "cap", "records.csv"))
        fr = [r for r in recs if r["kind"] in ("first_fire", "later_fire")]
        n_fire_rec = len(fr)
        assert n_fire_rec == sum(len(f) for f in fires.values()) and n_fire_rec > 0
        assert all(r["kind"] != "plain_after" or int(r["step"]) % 3 == 0 for r in recs)
        files = sorted(f for f in os.listdir(os.path.join(d, "cap")) if f.endswith(".npz"))
        assert len(files) == sum(1 for f in fires.values() if f), (len(files), fires)
        assert any(int(f[4:9]) % 3 for f in files), files
    assert CAP.pick_cap is p0 and CAP.want_every is w0 and CAP.after_march is a0, "not restored"
    for key, new in ref_steps.items():               # every step the old rule captured is captured; plus the others
        assert [n for n in new if n % 3 == 0] == old_steps[key], (key, new, old_steps[key])
        assert len(new) > len(old_steps[key]) and all(n % 3 == 0 for n in old_steps[key]), (key, new)
    assert n_off > 0 and n_on > 0
    print("ok (8) every fire on every step through the real writers (S-cap-T3's toy, %d marches): the march unchanged "
          "(bit for bit); %d grid steps with S-cap's pick, %d other steps with their fires only; after_march: %d fire "
          "records == every fire of the last march, plain-after only on n %% 3 == 0, steps without a fire off the grid "
          "dropped (%d); j4_cap restored" % (len(TC3.TSS.MARCHES), n_on, n_off, n_fire_rec, len(nofire_off)))


# ------------------------------------------------------------------------------------------------ (9) ledger on resume
def test_ledger_resume(root):
    """a rerun of an interrupted run never counts its bytes twice: claims made by the REAL ledger writer (j4_cap.claim);
    the child's drop_stale_claims removes only the dead earlier attempt of the same run; the segment-start
    reconcile_ledger removes every unfinished claim and keeps the finished ones"""
    import hl_driver as D
    H = os.path.join(root, "led_arm")
    os.makedirs(os.path.join(H, "done"))
    led = os.path.join(H, "done", "bytes_ledger.json")
    base = os.path.join(H, "runs", CN.TAG_NET)

    def rd(att, c, N):
        d = D.run_folder(os.path.join(base, att), HI.ARM, c, N)
        os.makedirs(os.path.join(d, "cap"), exist_ok=True)
        return d
    dead = rd("a1_0_1", "KHr_64", 192)               # interrupted after its claim (no cap_stat.json)
    sib = rd("a1_0_2", "KHr_64", 203)                # another run, in flight (no cap_stat.json yet)
    fin = rd("a1_0_3", "TGVk0p2_64", 147)            # finished
    HI.J.wjson(os.path.join(fin, "cap", "cap_stat.json"), dict(ok=True))
    for d, b in ((dead, 40e9), (sib, 30e9), (fin, 10e9)):
        assert CAP.claim(led, os.path.realpath(d), b, CN.CAP_GB)[0]
    new = rd("a2_1_9", "KHr_64", 192)                # the rerun of the dead run
    a = argparse.Namespace(out_root=os.path.join(base, "a2_1_9"), case="KHr_64", N=192, max_steps=None,
                           budget=os.path.join(H, "done"))
    gone = CN.stale_before_run(a)
    assert [g[0] for g in gone] == [os.path.realpath(dead)], gone
    keys = set(HI.J.rjson(led))
    assert keys == {os.path.realpath(sib), os.path.realpath(fin)}, keys
    ok, tot = CAP.claim(led, os.path.realpath(new), 40e9, CN.CAP_GB)
    assert ok and abs(tot - 80e9) < 1, (ok, tot)      # without the removal: 120 GB > 90 GB, refused
    rec = CN.reconcile_ledger(H)
    assert {x["key"] for x in rec["removed"]} == {os.path.realpath(sib), os.path.realpath(new)}, rec
    assert set(HI.J.rjson(led)) == {os.path.realpath(fin)} and rec["kept"] == 1
    assert HI.J.rjson(os.path.join(H, "done", "ledger_reconcile.json"))[-1]["removed"]
    assert all(os.path.isdir(os.path.join(d, "cap")) for d in (dead, sib, new)), "a folder was deleted"
    print("ok (9) resume and the byte ledger (j4_cap.claim's real file): the rerun's child removes only the dead earlier "
          "attempt of its own run (40 GB), keeps a sibling in flight and a finished run; its claim then fits (80 of %.0f "
          "GB; 120 GB without the removal); the segment start removes every unfinished claim, keeps the finished one; "
          "nothing deleted on disk" % CN.CAP_GB)


# ------------------------------------------------------------------------------------------------ (10) requeue (bash)
def test_requeue(root):
    """the slurm's own trap block (stop_requeue + the two traps, read from j4_capboth.slurm) under bash: USR1 arriving
    while the job waits on the two drivers stops both drivers (their PIDs) and calls scontrol requeue <job id>, exit 0;
    the #SBATCH lines ask for the signal (B:USR1@600) and the requeue"""
    import signal
    import time as _t
    sb = os.path.join(CODE, "j4_capboth.slurm")
    L = lines(sb)
    assert "#SBATCH --requeue" in L and "#SBATCH --signal=B:USR1@600" in L
    i = next(k for k, ln in enumerate(L) if ln.startswith("CH1=\"\"; CH2=\"\""))
    block = L[i:i + 6]
    assert block[1].startswith("stop_requeue()") and "scontrol requeue $SLURM_JOB_ID" in block[3]
    assert block[4] == "trap 'stop_requeue USR1' USR1" and block[5] == "trap 'stop_requeue TERM' TERM", block
    assert any(ln.strip() == "CH1=$!" for ln in L) and any(ln.strip() == "CH2=$!" for ln in L)
    if not shutil.which("bash"):
        raise AssertionError("bash is required for test (10)")
    out = os.path.join(root, "rq")
    os.makedirs(out)
    scr = os.path.join(out, "t.sh")
    with open(scr, "w", newline="\n") as fh:
        fh.write("SLURM_JOB_ID=4242\nsleep() { :; }\nscontrol() { echo \"scontrol $*\" > %s/scontrol.txt; }\n" % out)
        fh.write("\n".join(block) + "\n")
        fh.write("command sleep 300 & CH1=$!\ncommand sleep 300 & CH2=$!\necho \"$CH1 $CH2\" > %s/pids\n" % out)
        fh.write("wait $CH1; wait $CH2\necho reached > %s/after\nexit 7\n" % out)
    pr = subprocess.Popen(["bash", scr])
    t0 = _t.time()
    while not os.path.exists(os.path.join(out, "pids")) and _t.time() - t0 < 30:
        _t.sleep(0.1)
    pids = [int(x) for x in open(os.path.join(out, "pids")).read().split()]
    _t.sleep(0.3)
    os.kill(pr.pid, signal.SIGUSR1)
    rc = pr.wait(timeout=60)
    _t.sleep(0.3)
    alive = []
    for p in pids:
        try:
            os.kill(p, 0)
            st = open("/proc/%d/stat" % p).read().split()[2] if os.path.exists("/proc/%d/stat" % p) else "?"
            if st != "Z":
                alive.append(p)
        except OSError:
            pass
    sc = open(os.path.join(out, "scontrol.txt")).read().strip() if os.path.exists(os.path.join(out, "scontrol.txt")) else None
    assert rc == 0 and sc == "scontrol requeue 4242" and not alive and not os.path.exists(os.path.join(out, "after")), (
        rc, sc, alive)
    print("ok (10) requeue: the slurm's trap block under bash: USR1 during the wait on both drivers -> both stopped, "
          "'scontrol requeue <job>' called, exit 0; #SBATCH --requeue and --signal=B:USR1@600 present")


# ------------------------------------------------------------------------------------------------ (11) reuse guard
def test_reuse_guard(root):
    """the slurm's own arm 2 guard block (read from j4_capboth.slurm) under bash: a new folder is taken (done/JOB_ID);
    the same job's requeue is let in; the folder of failed job 31394952 as it stands on ORCD (done/JOB_ID, W/, log/
    only) is reused ONLY with CAPBOTH_REUSE_JOB = its id (done/REUSED.txt appended; nothing deleted or overwritten), and
    the reusing job's requeue is let in by that line even after runs/ exist; refused: no or a wrong CAPBOTH_REUSE_JOB,
    a folder with runs/ / smoke/ / done/smoke.json / done/unit_tests.ok, another job's requeue"""
    if not shutil.which("bash"):
        raise AssertionError("bash is required for test (11)")
    L = lines(os.path.join(CODE, "j4_capboth.slurm"))
    i = next(k for k, ln in enumerate(L) if ln.startswith("# >>> arm 2 guards (j4_snet.slurm's"))
    j = next(k for k, ln in enumerate(L) if ln.startswith("# <<< arm 2 guards"))
    block = "\n".join(L[i:j + 1]) + "\necho GUARD_PASSED\n"
    night = os.path.join(root, "rg_night")

    def run(H2, job, reuse=None):
        env = dict(os.environ, NIGHT=night, H=os.path.join(night, "cap_t3"), H2=H2, SLURM_JOB_ID=job)
        env.pop("CAPBOTH_REUSE_JOB", None)
        if reuse:
            env["CAPBOTH_REUSE_JOB"] = reuse
        r = subprocess.run(["bash", "-c", "set -u\n" + block], env=env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def failed_folder(name, extra=()):
        H2 = os.path.join(night, name)
        for s_ in ("done", "W", "log"):
            os.makedirs(os.path.join(H2, s_), exist_ok=True)
        open(os.path.join(H2, "done", "JOB_ID"), "w").write("31394952\n")
        open(os.path.join(H2, "W", "LS_s2_params_final.pkl"), "wb").write(b"w")
        open(os.path.join(H2, "log", "unit_tests.log"), "w").write("failed\n")
        for e in extra:
            p = os.path.join(H2, e)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if e.endswith("/"):
                os.makedirs(p, exist_ok=True)
            else:
                open(p, "w").write("x\n")
        return H2
    os.makedirs(night)
    rc, out = run(os.path.join(night, "cap_net"), "500")
    assert rc == 0 and "GUARD_PASSED" in out and open(os.path.join(night, "cap_net", "done", "JOB_ID")).read().strip() == "500"
    rc, out = run(os.path.join(night, "cap_net"), "500")
    assert rc == 0 and "GUARD_PASSED" in out, out                          # the same job's requeue
    rc, out = run(os.path.join(night, "cap_net"), "501")
    assert rc == 2 and "not reused" in out, out                            # another job
    H2 = failed_folder("f1")
    before = {p: open(os.path.join(H2, p), "rb").read() for p in ("done/JOB_ID", "W/LS_s2_params_final.pkl",
                                                                  "log/unit_tests.log")}
    for reuse in (None, "31394951"):
        rc, out = run(H2, "600", reuse)
        assert rc == 2 and "not reused" in out and not os.path.exists(os.path.join(H2, "done", "REUSED.txt")), (reuse, out)
    rc, out = run(H2, "600", "31394952")
    assert rc == 0 and "GUARD_PASSED" in out and "reuse:" in out, out
    assert open(os.path.join(H2, "done", "REUSED.txt")).read().startswith("600 reuses ")
    assert {p: open(os.path.join(H2, p), "rb").read() for p in before} == before, "a file was changed"
    os.makedirs(os.path.join(H2, "runs"))                                 # the reusing job ran; then it is requeued
    rc, out = run(H2, "600", "31394952")
    assert rc == 0 and "GUARD_PASSED" in out and "reuse:" not in out, out
    rc, out = run(H2, "601", "31394952")
    assert rc == 2 and "not reused" in out, out                            # another job, the folder now has runs/
    for k, extra in enumerate((["runs/"], ["smoke/"], ["done/smoke.json"], ["done/smoke_FAILED.json"],
                               ["done/unit_tests.ok"])):
        Hx = failed_folder("f2_%d" % k, extra)
        rc, out = run(Hx, "700", "31394952")
        assert rc == 2 and "not reused" in out and not os.path.exists(os.path.join(Hx, "done", "REUSED.txt")), (extra, out)
    print("ok (11) reuse guard (the slurm's arm 2 guard block under bash): new folder taken, own requeue in, another job "
          "out; job 31394952's folder (JOB_ID, W/, log/ only) reused only with CAPBOTH_REUSE_JOB=31394952 (REUSED.txt "
          "appended, no file changed), its requeue let in after runs/ exist; wrong / no id and folders past the guards "
          "(runs/, smoke/, smoke*.json, unit_tests.ok) refused")


# ------------------------------------------------------------------------------------------------ (12) probe (real writer)
def test_probe(root, d, dp):
    """check 2 record-only + the precision probe on a step written by the REAL writer (j4_cap.after_march) with the real
    record and the corrector's c: every path recorded per fire (rel S-norm, max |diff|, / max |c|), ok on the stored c;
    a stored c that is not the map's (x (1 + 1e-4)) -> probe not ok (the stop rule); finite_dir = check 3 alone"""
    cf = cf_with_weights(root, "cf12")
    try:
        o, _ = installed_corrector(cf)
        c = fire(o, d, dp)
    finally:
        restore()
    good = write_step(root, "p_good", one_cap(d, dp, c, np.random.default_rng(5)))
    pr = CN.probe_dir(good, cf)
    assert pr["ok"] and pr["files"] == 1 and pr["fires"] == 1, pr
    r = pr["rows"][0]
    for n, _ in CN.PROBE_PATHS:
        assert set(r[n]) >= {"rel_S", "abs", "rel_max"} and r[n]["rel_S"] <= 1e-6, (n, r[n])
    assert pr["devices"]["np64"] == "numpy" and "cpu" in pr["devices"]["cpu"].lower(), pr["devices"]
    assert CN.finite_dir(good)["finite"] and CN.finite_dir(good)["fires"] == 1
    assert CN.PROBE_STOP == 1e-3
    tf = write_step(root, "p_tf32", one_cap(d, dp, c * (1 + 1e-4), np.random.default_rng(5)))   # a TF32-sized gap
    pt = CN.probe_dir(tf, cf)
    assert pt["ok"] and 5e-5 < pt["max"]["default"]["rel_max"] < CN.PROBE_STOP, pt["max"]
    bad = write_step(root, "p_bad", one_cap(d, dp, c * (1 + 1e-2), np.random.default_rng(5)))   # a wiring-bug-sized gap
    pb = CN.probe_dir(bad, cf)
    assert not pb["ok"] and pb["max"]["default"]["rel_max"] >= CN.PROBE_STOP and CN.finite_dir(bad)["finite"], pb["max"]
    assert not CN.probe_dir(os.path.join(root, "p_none"), cf)["ok"]          # no fire, no pass
    print("ok (12) probe through the real writer (real record, the corrector's c): 4 paths per fire recorded (default "
          "%.1e, highest %.1e, cpu %.1e, numpy float64 %.1e; S-norm relative), ok; stored c x (1 + 1e-4) (TF32-sized): "
          "max|diff|/max|c| %.1e < %g, NOT stopped; x (1 + 1e-2) (bug-sized): %.1e >= %g, STOP; finite_dir = check 3" % (
              pr["max"]["default"]["rel_S"], pr["max"]["highest"]["rel_S"], pr["max"]["cpu"]["rel_S"],
              pr["max"]["np64"]["rel_S"], pt["max"]["default"]["rel_max"], CN.PROBE_STOP,
              pb["max"]["default"]["rel_max"], CN.PROBE_STOP))


# ------------------------------------------------------------------------------------------------ (13) arm 2 alone
def test_capnet2(root):
    """CAPNET_SUB=cap_net_2: the network arm's folder, commands, guards; the slurm j4_capnet2.slurm (fresh-output guard
    under bash, CAPNET_SUB exported, the tests run without it, --which net only, partitions / requeue / USR1 / 4:30 h /
    240G, disk rule F - 90 - ARM1_LEFT_GB >= 20, bash -n)"""
    night = os.path.join(root, "n13")
    a = ns(night)
    old = os.environ.pop("CAPNET_SUB", None)
    try:
        assert CN.arm_dir(a, "net") == os.path.join(night, "cap_net")
        os.environ["CAPNET_SUB"] = "cap_net_2"
        H = CN.arm_dir(a, "net")
        assert H == os.path.join(night, "cap_net_2") and CN.arm_dir(a, "al1") == os.path.join(night, "cap_t3")
        for tid, kind, c, N, cmd, env, base in CN.plan(a, "net"):
            assert base.startswith(os.path.join(H, "runs") + os.sep) and cmd[cmd.index("--cf") + 1] == H
            assert cmd[cmd.index("--budget") + 1] == os.path.join(H, "done")
        CN.out_guard(a, "net", H)
        for bad in (os.path.join(night, "cap_net"), os.path.join(night, "cap_t3"), night):
            expect_exit(lambda: CN.out_guard(a, "net", bad), 2, bad)
        for bad in ("../x", "a/b", "cap_t3", "."):
            os.environ["CAPNET_SUB"] = bad
            expect_exit(lambda: CN.sub_of("net"), 2, bad)
    finally:
        os.environ.pop("CAPNET_SUB", None)
        if old is not None:
            os.environ["CAPNET_SUB"] = old
    sp = os.path.join(CODE, "j4_capnet2.slurm")
    L = lines(sp)
    txt = "\n".join(L)
    for k in ("#SBATCH -p mit_normal_gpu,mit_preemptable", "#SBATCH --requeue", "#SBATCH --signal=B:USR1@600",
              "#SBATCH --time=04:30:00", "#SBATCH --mem=240G", "#SBATCH --gres=gpu:l40s:1", "export CAPNET_SUB=cap_net_2",
              "H2=$NIGHT/$CAPNET_SUB"):
        assert k in L, k
    ex = [ln for ln in lines(os.path.join(CODE, "j4_capboth.slurm")) if ln.startswith("#SBATCH --exclude=")]
    assert ex and ex[0] in L
    assert "x = f - 90 - l;" in txt and "ARM1_LEFT_GB" in txt
    drv = [ln for ln in L if "j4_capnet.py all" in ln and not ln.startswith("#")]
    assert len(drv) == 2 and all("--which net" in ln and "--which al1" not in ln for ln in drv), drv
    code = [ln for ln in L if not ln.startswith("#")]
    assert not [ln for ln in code if "j4_capt3.py" in ln or "--which al1" in ln or "$NIGHT/cap_t3/" in ln]
    tl = [ln for ln in L if "test_j4_capnet.py" in ln or "test_j4_snet.py" in ln]
    assert len(tl) == 2 and all("env -u CAPNET_SUB" in ln for ln in tl) and "CAPNET_NIGHT=$NIGHT" in tl[1], tl
    assert "scontrol requeue $SLURM_JOB_ID" in txt and "trap 'stop_requeue USR1' USR1" in L
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n", sp], capture_output=True)
        assert r.returncode == 0, r.stderr
        i = next(k for k, ln in enumerate(L) if ln.startswith("for f in \"$NIGHT\" \"$NIGHT/cap_net\""))
        j = next(k for k, ln in enumerate(L) if ln.startswith("[ -f \"$H2/done/JOB_ID\" ] ||"))
        block = "\n".join(L[i:j + 1]) + "\necho GUARD_PASSED\n"
        os.makedirs(night, exist_ok=True)

        def run(H2, job):
            env = dict(os.environ, NIGHT=night, H2=H2, SLURM_JOB_ID=job)
            r = subprocess.run(["bash", "-c", "set -u\n" + block], env=env, capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr
        H2 = os.path.join(night, "cap_net_2")
        rc, out = run(H2, "800")
        assert rc == 0 and "GUARD_PASSED" in out and open(os.path.join(H2, "done", "JOB_ID")).read().strip() == "800"
        assert run(H2, "800")[0] == 0 and run(H2, "801")[0] == 2
        rc, out = run(os.path.join(night, "cap_net"), "802")
        assert rc == 2 and "reads" in out, out
    print("ok (13) the network arm alone: CAPNET_SUB=cap_net_2 moves its folder, run folders, cf and ledger; cap_net / "
          "cap_t3 / NIGHT refused as output; bad names exit 2; j4_capnet2.slurm: --which net only, CAPNET_SUB exported "
          "and kept out of the tests, partitions, requeue, USR1, 4:30 h, 240G, disk rule F - 90 - ARM1_LEFT_GB; its "
          "fresh-output guard under bash (new taken, own requeue in, another job and cap_net refused); bash -n")


def main():
    os.environ.pop("CAPNET_SUB", None)              # the tests check the default and set the override
    root = tempfile.mkdtemp(prefix="j4cn_test_")
    try:
        test_plan(root)
        test_binding(root)
        test_snet_files(root)
        test_slurm(root)
        test_pack()
        test_estimate_a3()
        test_all_fires(root)
        test_ledger_resume(root)
        test_requeue(root)
        test_reuse_guard(root)
        test_capnet2(root)
        assert "jax" not in sys.modules
        d, dp = test_real_record(root)
        test_writer(root, d, dp)
        test_probe(root, d, dp)
        print("ALL OK")
    finally:
        restore()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
