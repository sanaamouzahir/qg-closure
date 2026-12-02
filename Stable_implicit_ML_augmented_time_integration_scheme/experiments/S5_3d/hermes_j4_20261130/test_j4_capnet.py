"""test_j4_capnet.py -- laptop / job tests of S-cap-net (j4_capnet.py, arm 2) and of the combined job j4_capboth.slurm,
on the REAL modules (j4_capt3, j4_cap, j4_ss, j4_sc, j4_snet_entry, j4_nn) and REAL files; jax on CPU only in (3), (4):
 (1) plan and commands: 7 runs; each == S-cap-T3's capture command (j4_capt3.cmd_t3) with this file as the script,
     --stencil NET-LS, --cf NIGHT/cap_net, run folders under NIGHT/cap_net/runs/NETT3_NETLS_ALT_g0p4_exiton (= S-net's
     tag_sn('NETT3')); smoke items (the capture smoke with --tight-probe, steps 21, 24, 27, 30; the T3 check with --check);
     check 1's reference = S-net's NETT3 run folder; out_guard refuses cap_t3 / snet_2 / NIGHT; the child's arguments
     parse; another stencil / child / variant / exit refused
 (2) the child's binding (no jax): j4_capt3.run_child is reached with j4_sc.load_stencil = j4_snet_entry.load_st,
     j4_sc.StencilCorr = NetCorr, --check -> j4_snet_entry.CHECK, inside run_with_box (snet_check.json written); the
     weights refused (exit 2) when absent or not the pinned file
 (3) THE REAL RECORD (jax CPU): the weights file's sha256 == 2b0038c8... (the pinned file: CAPNET_W, else the laptop copy
     of NIGHT/nn_ool_4/train/LS_s2/params_final.pkl); one real record (d_k, d_(k-1) of D1's KHk0p048_64 'first' held row 0:
     CAPNET_REC = NIGHT/d1/prep/first/KHk0p048_64, else its laptop copy): the corrector as this job installs it
     (install_net -> j4_sc.load_stencil / j4_sc.StencilCorr.from_lin -> NetCorr.correct) == S-net's apply path
     (j4_snet_entry.fire_fn) <= 1e-12, and == the independent offline map of check 2 (cmap_net: numpy features, numpy R-1
     (j4_cap.c_al1), j4_nn's network forward) <= 1e-12; the network term is not zero
 (4) check 2 THROUGH THE REAL WRITER: one captured step written by j4_cap.after_march (S-cap-T3's columns, j4_capt3's
     label route) with the real record's d and the corrector's c; j4_cap.check_dir with cmap_net passes; the same step
     with c = R-1 alone (the network dropped) or c x (1 + 1e-5) fails
 (5) the gate inputs as the production writers wrote them: S-net's sn_table.csv (CAPNET_SNET = NIGHT/snet_2 in the job,
     else the laptop copy): snet_guard passes; a spoiled sha256 and a spoiled NETT3 row are refused (exit 2); in the job
     (CAPNET_SNET with runs): ref_dir finds the seven NETT3 runs, the byte estimate on their real passes.csv <= 32 GB, the
     T3 gate on each real sstop_variant.json
 (6) the combined slurm: arm 1 == what j4_capt3.slurm (job 31380595) would run: every line of j4_capt3.slurm's guards,
     reads and unit-test line verbatim in j4_capboth.slurm; arm 1's driver arguments == j4_capt3.slurm's (only --cpus
     and --smoke-only differ), the same per-arm env (HN_SUB, IL_DATA_ROOT, JAX cache); the plan from them == S-cap-T3's;
     the code of arm 1's path unchanged since 2c70c877 (sha256 pinned); both partitions, requeue, USR1 600 s, the
     14-node exclude list of j4_capt3.slurm, one L40S, 5:30 h; disk rule F - 64 >= 20; bash -n
 (7) the packing: S-net's real smoke peak (1.51 GB) for both arms -> 3 + 2 processes within 0.9 x 46068 MiB; one arm
     done -> the other gets 5; a peak too large -> refused; a small card -> fewer processes
    python -B test_j4_capnet.py     (CAPNET_W, CAPNET_REC, CAPNET_SNET optional on the laptop)"""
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
DL = [p for p in ("/mnt/c/Users/mouza/Downloads", r"C:\Users\mouza\Downloads") if os.path.isdir(p)]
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
    H = CN.job_dir(a)
    assert H == os.path.join(night, "cap_net")
    import j4_snet as JSN
    assert CN.TAG == JSN.tag_sn("NETT3"), (CN.TAG, JSN.tag_sn("NETT3"))
    P = CN.plan(a, H)
    assert len(P) == 7 and [(x[2], x[3]) for x in P] == CAP.CAP_RUNGS and all(x[1] == "cap" for x in P)
    H1 = os.path.join(night, "cap_t3")
    for tid, kind, c, N, cmd, env, base in P:
        assert base == SX.base_of(H, "NETT3_NETLS_ALT_g0p4_exiton") and cmd[2] == CN.THIS and cmd[3] == "run"
        ref, renv, rbase = CT.cmd_t3(a, H1, c, N)
        assert renv == env and rbase == SX.base_of(H1, SS.tag_ss("A3"))
        sw = list(ref)
        sw[sw.index("--stencil") + 1] = "NET-LS"
        sw[sw.index("--cf") + 1] = H
        sw[sw.index("--budget") + 1] = os.path.join(H, "done")
        assert nort(cmd[:2] + cmd[3:]) == nort(sw[:2] + sw[3:]), (cmd, sw)
        assert cmd[cmd.index("--variant") + 1] == "T3" and cmd[cmd.index("--child") + 1] == "sc"
        assert cmd[cmd.index("--arm") + 1] == "LIN_ALT_g0.4" and cmd[cmd.index("--exit") + 1] == "on"
        assert ("--held-out" in cmd) == (c == "KHk0p0336_64") and "--check" not in cmd and "--tight-probe" not in cmd
        pa = CN.parser().parse_args(cmd[3:])
        assert pa.stencil == "NET-LS" and pa.cf == H and pa.every == 3 and pa.cap_gb == 32.0 and pa.child == "sc"
    items = CN.smoke_items(a, H)
    assert [(k, c, N) for k, c, N, *_ in items] == [("cap", "KHr_64", 215), ("t3check", "KHk0p0336_64", 192)]
    cmd = items[0][4]
    pa = CN.parser().parse_args(cmd[3:])
    assert cmd[cmd.index("--max-steps") + 1] == "31" and pa.tight_probe and "--check" not in cmd
    assert [s_ for s_ in range(31) if CAP.want_every(pa.every, pa.steps_from)(s_)] == [21, 24, 27, 30]
    cmd = items[1][4]
    assert "--check" in cmd and cmd[cmd.index("--max-steps") + 1] == "3" and "--held-out" in cmd
    assert CN.snet_base(a) == os.path.join(night, "snet_2", "runs", "NETT3_NETLS_ALT_g0p4_exiton")
    assert CN.ref_dir(a, "KHr_64", 192) is None
    for bad in (os.path.join(night, "cap_t3"), os.path.join(night, "snet_2"), night, os.path.join(night, "d1"),
                os.path.join(night, "elsewhere")):
        expect_exit(lambda: CN.out_guard(a, bad), 2, bad)
    CN.out_guard(a, H)
    base = ["run", "--case", "KHr_64", "--N", "192", "--arm", "LIN_ALT_g0.4", "--out-root", "x", "--budget", "b",
            "--child", "sc", "--variant", "T3", "--stencil", "NET-LS", "--cf", "cf"]
    for bad in (["--stencil", "A-L1"], ["--variant", "T1"], ["--child", "plain"]):
        expect_exit(lambda: CN.parser().parse_args(base + bad), 2, bad)
    expect_exit(lambda: CN.main(base + ["--exit", "off"]), None, "exit off")
    print("ok (1) plan: 7 runs == S-cap-T3's capture command with this script, NET-LS, --cf NIGHT/cap_net, runs under "
          "%s; smoke items; check 1 -> S-net's NETT3 folder; out_guard; wrong stencil / variant / child / exit refused" % CN.TAG)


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

    def probe(a):
        seen.update(load=SC.load_stencil is E.load_st, cls=SC.StencilCorr is E.NetCorr, chk=E.CHECK["on"],
                    names=E.NET in SC.STENCILS, stencil=a.stencil)
        import hl_driver as D
        os.makedirs(D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else ""), exist_ok=True)
        return 0
    argv = ["run", "--case", "KHk0p0336_64", "--N", "192", "--arm", "LIN_ALT_g0.4", "--out-root", out, "--budget",
            os.path.join(root, "bud"), "--child", "sc", "--variant", "T3", "--stencil", "NET-LS", "--cf", cf,
            "--max-steps", "3"]
    CT.run_child = probe
    try:
        for chk in (False, True):
            seen.clear()
            restore()
            assert CN.main(argv + (["--check"] if chk else [])) == 0
            assert seen == dict(load=True, cls=True, chk=chk, names=True, stencil="NET-LS"), seen
            import hl_driver as D
            j = HI.J.rjson(os.path.join(D.run_folder(out, HI.ARM, "KHk0p0336_64", 192) + "_smoke", E.CHECK_FILE))
            assert j and j["stencil"] == "NET-LS" and j["params_sha256"] == E.PARAMS_SHA and j["check"] == chk, j
        restore()
        bad = os.path.join(root, "cf_bad")
        os.makedirs(os.path.join(bad, "W"))
        expect_exit(lambda: CN.main([x if x != cf else bad for x in argv]), 2, "weights absent")
        open(E.params_path(bad), "wb").write(open(real_weights(), "rb").read() + b"\0")
        expect_exit(lambda: CN.main([x if x != cf else bad for x in argv]), 2, "weights not the pinned file")
    finally:
        CT.run_child = old
        restore()
    print("ok (2) the child: j4_capt3.run_child reached with load_stencil -> load_st, StencilCorr -> NetCorr, NET-LS "
          "listed, --check -> CHECK (on / off), inside run_with_box (snet_check.json); weights absent / not pinned: exit 2")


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
        est = CN.refs_and_estimate(a, H)
        assert est["ok"] and len(est["rows"]) == 7 and est["total_gb"] <= CN.CAP_GB, est
        for c, N in CAP.CAP_RUNGS:
            dref = CN.ref_dir(a, c, N)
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


def py_args(line):
    """the driver arguments of a 'j4_capt3.py all ...' launch line, the shell variables kept as written"""
    m = re.search(r"j4_capt3\.py (all .*?)(>>|$)", line)
    return m.group(1).split() if m else None


def test_slurm(root):
    s1 = os.path.join(CODE, "j4_capt3.slurm")
    sb = os.path.join(CODE, "j4_capboth.slurm")
    for f, want in PINNED_2C70.items():
        got = sha256(os.path.join(CODE, f))
        assert got == want, "%s changed since 2c70c877 (%s)" % (f, got)
    A, B = lines(s1), lines(sb)
    allowed = {                                       # arm 1 lines not copied verbatim, each with its replacement
        "#SBATCH -p mit_normal_gpu": "#SBATCH -p mit_normal_gpu,mit_preemptable",
        "#SBATCH --time=03:00:00": "#SBATCH --time=05:30:00", "#SBATCH -J j4_capt3": "#SBATCH -J j4_capboth",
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
                ln.startswith("    integrators/") or ln.startswith("    experiments/S5_3d/hermlocked/hl_driver.py >"):
            continue                                  # CODE_SHA256 block: tee'd to both arms' logs (checked below)
        if ln not in Bs:
            missing.append(ln)
    assert not missing, missing
    assert any("hl_driver.py | tee $H/log/CODE_SHA256_" in ln for ln in B)
    # the launch: env and arguments of arm 1
    jA = open(s1).read().replace("\\\n", " ").splitlines()
    jB = open(sb).read().replace("\\\n", " ").splitlines()
    a1 = [ln for ln in jA if "j4_capt3.py all" in ln and not ln.startswith("#")][0]
    b1 = [ln for ln in jB if "j4_capt3.py all" in ln and not ln.startswith("#")]
    assert len(b1) == 2, b1                           # the smoke launch, then the runs launch
    x, ys, yr = py_args(a1), py_args(b1[0]), py_args(b1[1])
    assert x[:-3] == ["all", "--night", "$NIGHT", "--sstop", "sstop", "--j2", "${J2_SUB:-j2r2}", "--cf", "$CF"], x
    assert x[-3:] == ["--cpus", "${SLURM_CPUS_PER_TASK:-16}", "${SMOKE:+--smoke-only}"], x
    assert ys == x[:-1] + ["--smoke-only"], ys
    assert yr == x[:-3] + ["--cpus", "$N1"], yr
    for ln in b1:
        assert ln.strip().startswith("env $ENV1 $PY -B $T/j4_capt3.py all") and ln.rstrip().endswith(
            ">> $H/log/j4_capt3.log 2>&1 &"), ln
    assert 'ENV1="HN_SUB=cap_t3 IL_DATA_ROOT=$H/il_data JAX_COMPILATION_CACHE_DIR=$H/jax_cache"' in B
    assert "H=$NIGHT/cap_t3" in B and "H2=$NIGHT/cap_net" in B
    for k in ("--exclude=", "-c 16", "--mem=160G", "--requeue", "--signal=B:USR1@600", "--gres=gpu:l40s:1"):
        assert [ln for ln in A if k in ln] == [ln for ln in B if k in ln], k
    assert "awk -v f=\"$CAPT3_DISK_F\" 'BEGIN { x = f - 64; printf \"%.1f\", x; exit !(x >= 20) }'" in " ".join(B)
    assert "2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc" in " ".join(B)
    assert CN.SN_TABLE_SHA in " ".join(B) and "test_j4_capnet.py" in " ".join(B) and "test_j4_snet.py" in " ".join(B)
    # the plan from arm 1's launch arguments == S-cap-T3's own (j4_capt3.parser on both argument lists)
    night = os.path.join(root, "n6")
    sub = {"$NIGHT": night, "${J2_SUB:-j2r2}": "j2r2", "$CF": os.path.join(night, "j4a", "cf"),
           "${SLURM_CPUS_PER_TASK:-16}": "16", "${SMOKE:+--smoke-only}": ""}
    pa = CT.parser().parse_args([sub.get(t, t) for t in x if sub.get(t, t)])
    sub["$N1"] = "3"
    pb = CT.parser().parse_args([sub.get(t, t) for t in yr])
    assert pb.cpus == 3 and pa.cpus == 16 and not pa.smoke_only and not pb.smoke_only
    assert {k: v for k, v in vars(pa).items() if k != "cpus"} == {k: v for k, v in vars(pb).items() if k != "cpus"}
    H1 = os.path.join(night, "cap_t3")
    norm = lambda P: [(t[0], t[1], t[2], t[3], nort(t[4]), t[5], t[6]) for t in P]   # noqa: E731
    assert norm(CT.plan(pa, H1)) == norm(CT.plan(pb, H1))
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n", sb], capture_output=True)
        assert r.returncode == 0, r.stderr
    print("ok (6) combined slurm: arm 1 == j4_capt3.slurm (every guard / read / unit-test line verbatim; driver arguments "
          "identical but --cpus / --smoke-only; same per-arm env; the same 9-run plan); arm 1's code unchanged since "
          "2c70c877 (%d files, sha256); partitions, requeue, USR1, exclude list, L40S, 5:30 h, disk rule F - 64; bash -n"
          % len(PINNED_2C70))


# ------------------------------------------------------------------------------------------------ (7) packing
def test_pack():
    S, _ = snet_copy()
    peak = HI.J.rjson(os.path.join(S, "done", "smoke.json"))["peak_bytes"]
    assert 1.0e9 < peak < 2.0e9, peak
    card = 46068.0
    r = CN.pack_of(card, [("cap_t3", peak, True), ("cap_net", peak, True)])
    assert r["ok"] and r["arms"]["cap_t3"]["n"] == 3 and r["arms"]["cap_net"]["n"] == 2, r
    assert r["used_mib"] <= 0.9 * card
    r = CN.pack_of(card, [("cap_t3", None, False), ("cap_net", peak, True)])
    assert r["ok"] and r["arms"]["cap_t3"]["n"] == 0 and r["arms"]["cap_net"]["n"] == 5, r
    r = CN.pack_of(card, [("cap_t3", 30e9, True), ("cap_net", peak, True)])
    assert not r["ok"], r
    r = CN.pack_of(12000.0, [("cap_t3", peak, True), ("cap_net", peak, True)])
    assert r["ok"] and r["arms"]["cap_t3"]["n"] + r["arms"]["cap_net"]["n"] < 5 and r["used_mib"] <= 0.9 * 12000, r
    r = CN.pack_of(card, [("cap_t3", peak, True), ("cap_net", peak, True)], cpus=2)
    assert r["arms"]["cap_t3"]["n"] == 1 and r["arms"]["cap_net"]["n"] == 1, r
    print("ok (7) packing on S-net's real smoke peak %.2f GB: both arms 3 + 2 (%.0f of %.0f MiB); one arm done -> 5; a "
          "30 GB peak refused; a 12 GB card -> fewer; 2 cpus -> 1 + 1" % (peak / 1e9, CN.pack_of(
              card, [("cap_t3", peak, True), ("cap_net", peak, True)])["used_mib"], card))


def main():
    root = tempfile.mkdtemp(prefix="j4cn_test_")
    try:
        test_plan(root)
        test_binding(root)
        test_snet_files(root)
        test_slurm(root)
        test_pack()
        assert "jax" not in sys.modules
        d, dp = test_real_record(root)
        test_writer(root, d, dp)
        print("ALL OK")
    finally:
        restore()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
