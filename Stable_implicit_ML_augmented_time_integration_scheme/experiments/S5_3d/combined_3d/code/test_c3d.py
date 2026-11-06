"""test_c3d.py -- laptop checks of the combined 3-D job's wrappers (no jax, no simulation; ONE process).
    python -B experiments/S5_3d/combined_3d/code/test_c3d.py
(1) c3_gates: membership rule (A, B always; D arms iff spv verdict PASS; C arms = the lq.verdict PASS cases), the run
    record is written, a later call with other verdicts is REFUSED (membership is fixed before stage 2);
(2) lqc: the window / rung rule from a screening record (W = 128 m0, rungs 128 ... 16, dt = W h / N), the registry scope
    (foc's cases = the passing new cases, lowq's own table keeps H1_64 for the stock gate), plan check, the label carries
    the grid size (cost3d.grid_of), refusals (no screening record, incomplete record, unknown case, empty list), the
    E31 stand-in (norm + stock folder only), refs_json_check for a new case;
(3) spc: the scope (the two heaters), install_x refuses a non-heater case, wire replaces sfc's flux install and patch,
    caselist gives window + rungs, the report runs on an empty OUT through the wrapper;
(4) the slot shim (only where fcntl and /proc exist, i.e. on ORCD): 4 slots -> a 5th process waits; a retime waits for
    the barrier, then holds every slot."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import contextlib

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
sys.path.insert(0, CODE)
ok_all = True


def check(name, cond):
    global ok_all
    print("%-100s %s" % (name, "ok" if cond else "FAIL"), flush=True)
    ok_all = ok_all and bool(cond)


def refused(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception as e:                                    # noqa: BLE001
        print("   (raised %s: %s)" % (type(e).__name__, e))
        return False
    return False


tmp = tempfile.mkdtemp(prefix="c3d_test_")
try:
    # ---------------------------------------------------------------------------------------------- (1) gates
    import c3_gates as CG
    lqo, spo, rec = (os.path.join(tmp, x) for x in ("lq", "spv", "rec"))
    os.makedirs(os.path.join(lqo, "json"))
    os.makedirs(os.path.join(spo, "md"))
    json.dump({"verdict": "PASS", "fails": [], "missing": []}, open(os.path.join(spo, "md", "verdict.json"), "w"))
    lqv, _ = CG.lq_verdicts(SI, lqo)
    check("(1) lq.verdict on no records: every case NO VERDICT", all(v["verdict"] == "NO VERDICT" for v in lqv.values())
          and sorted(lqv) == ["LQ1", "LQ2", "LQ3"])
    m = CG.membership({"LQ1": {"verdict": "PASS"}, "LQ2": {"verdict": "FAIL"}, "LQ3": {"verdict": "NO VERDICT"}},
                      {"verdict": "PASS"})
    check("(1) membership: A, B always; D arms on PASS; C arms = [LQ1]", m == dict(
        A_sfc_lf0=True, B_sfc_soft=True, D_spc_lf0=True, D_spc_soft=True, C_lqc_lf0=["LQ1"], C_lqc_soft=["LQ1"]))
    m2 = CG.membership({"LQ1": {"verdict": "FAIL"}}, {"verdict": "FAIL"})
    check("(1) membership: D FAIL -> no D arms; no passing case -> no C arms",
          not m2["D_spc_soft"] and not m2["D_spc_lf0"] and m2["C_lqc_soft"] == [])
    with contextlib.redirect_stdout(io.StringIO()):
        r1 = CG.main(["--lq-tree", SI, "--lq-out", lqo, "--spv-out", spo, "--record", rec])
    mem = json.load(open(os.path.join(rec, "membership.json")))["membership"]
    check("(1) c3_gates main writes the run record (verdicts.json + membership.json)",
          r1 == 0 and os.path.isfile(os.path.join(rec, "verdicts.json")) and mem["D_spc_soft"] and mem["C_lqc_soft"] == [])
    json.dump({"verdict": "FAIL"}, open(os.path.join(spo, "md", "verdict.json"), "w"))
    with contextlib.redirect_stderr(io.StringIO()):
        r2 = CG.main(["--lq-tree", SI, "--lq-out", lqo, "--spv-out", spo, "--record", rec])
    check("(1) a changed verdict after the membership is fixed: REFUSED (rc 2)", r2 == 2)

    # ---------------------------------------------------------------------------------------------- (2) lqc
    import lqc as LQ
    S, F, H, Q = LQ.S, LQ.F, LQ.H, LQ.Q
    saved = {k: dict(v) for k, v in (("ALL", F.ALL), ("LOWQ", F.LOWQ), ("HIGHQ", F.HIGHQ), ("PART_OF", F.PART_OF),
                                      ("QC", Q.CASES))}
    scr = os.path.join(tmp, "screen")
    os.makedirs(os.path.join(scr, "json"))
    h = 1.7e-5
    json.dump(dict(case="LQ1", flux="stock", complete=True, m0=34, h_rk3=h),
              open(os.path.join(scr, "json", "lq_LQ1_stock.json"), "w"))
    json.dump(dict(case="LQ3", flux="stock", complete=False, m0=20, h_rk3=h),
              open(os.path.join(scr, "json", "lq_LQ3_stock.json"), "w"))
    cfg = LQ.config("LQ1", scr)
    check("(2) rule: W = 128 m0 = 4352, rungs 128..16, dt = W h / N",
          cfg["window"] == 4352 and cfg["rungs"] == (128, 96, 64, 48, 32, 24, 16) and
          abs(cfg["dt"][0] - 4352 * h / 128) < 1e-20 and abs(cfg["dt"][-1] - 4352 * h / 16) < 1e-20)
    check("(2) dt / h_RK3 of the rungs = m0 x (1, 1.33, 2, 2.67, 4, 5.33, 8)",
          [round(d / h / 34, 2) for d in cfg["dt"]] == [1.0, 1.33, 2.0, 2.67, 4.0, 5.33, 8.0])
    check("(2) refused: incomplete screening record", refused(lambda: LQ.config("LQ3", scr), LQ.Refused))
    check("(2) refused: no screening record", refused(lambda: LQ.config("LQ2", scr), LQ.Refused))
    check("(2) refused: unknown / empty case list", refused(lambda: LQ.passing("LQ9"), LQ.Refused) and
          refused(lambda: LQ.passing(""), LQ.Refused))
    check("(2) passing list parsed", LQ.passing("LQ1, LQ3") == ["LQ1", "LQ3"])
    LQ.register(["LQ1"], scr)
    check("(2) scope: foc's cases = [LQ1_64] (low q), lowq's table keeps H1_64 (stock gate)",
          sorted(F.ALL) == ["LQ1_64"] and sorted(F.LOWQ) == ["LQ1_64"] and not F.HIGHQ and
          F.PART_OF == {"LQ1_64": "lowq"} and "H1_64" in Q.CASES and F.win_of("LQ1_64") == 4352)
    check("(2) the plan gives the rule's dt (lowq.check_plan, no mismatch)", Q.check_plan() == [])
    from integrators.tools import cost3d as CO
    check("(2) cost3d.grid_of reads 64 from the label", CO.grid_of("LQ1_64") == 64)
    os.environ[LQ.ENV_ROOT] = os.path.join(tmp, "lqroot")
    cx = types.SimpleNamespace(S6=types.SimpleNamespace(Norm="NORM"))
    rl = LQ._R31Lite(cx, "LQ1_64")
    os.makedirs(LQ.stock_dir("LQ1_64"))
    open(os.path.join(LQ.stock_dir("LQ1_64"), "h4_000000.npy"), "w").close()
    check("(2) E31 stand-in: the norm, the stock folder (c 0 present, c 100 absent, other case None)",
          rl.Z.S6.Norm == "NORM" and rl.ref_path("LQ1_64", 0).endswith("h4_000000.npy") and
          rl.ref_path("LQ1_64", 100) is None and rl.ref_path("H1_64", 0) is None)
    LQ._ORIG["refs_json_check"] = lambda c: "orig"
    fake = types.SimpleNamespace(name="LQ1_64", R31=rl)
    check("(2) refs_json_check: a new case has no E31 runner; another case goes to hfa's",
          LQ.refs_json_check_x(fake)["path"] is None and LQ.refs_json_check_x(types.SimpleNamespace(name="H1_64")) == "orig")
    LQ._ORIG.clear()
    LQ._CFG.clear()
    for k, reg in (("ALL", F.ALL), ("LOWQ", F.LOWQ), ("HIGHQ", F.HIGHQ), ("PART_OF", F.PART_OF), ("QC", Q.CASES)):
        reg.clear()
        reg.update(saved[k])

    # ---------------------------------------------------------------------------------------------- (3) spc
    import spc as SC
    check("(3) spc sees the flux variant of this tree", SC.FLUX_VARIANT in ("soft", "lf0"))
    SC.wire()
    check("(3) scope: the two heaters", sorted(F.ALL) == ["H1_64", "Q1a_64"] and not F.HIGHQ)
    check("(3) wire replaced sfc.install_smooth_flux and sfc.patch",
          S.install_smooth_flux is SC.install_x and S.patch is SC.patch_x)
    check("(3) install_x refuses a non-heater case", refused(
        lambda: SC.install_x(types.SimpleNamespace(name="KHr_64"), None, None, 0.1, None), S.Refused))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        SC.caselist()
    lines = buf.getvalue().split("\n")
    check("(3) caselist: '<case> <window> <rungs>'", "H1_64 3393 30,20,15,11,8" in lines and "Q1a_64 1010 10,8" in lines)
    rout, rpr = os.path.join(tmp, "rep_out"), os.path.join(tmp, "rep_pr")
    os.makedirs(rout)
    os.makedirs(rpr)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rr = SC.main(["report", "--out", rout, "--price-root", rpr])
    md = os.path.join(rout, "md", "SMOOTH_FLUX_CMP.md")
    txt = open(md, encoding="utf-8").read() if os.path.exists(md) else ""
    check("(3) report through the wrapper on an empty OUT: md written, heaters only (no KH / TGV section)",
          rr in (0, 1) and bool(txt) and "strong heater" in txt and "Kelvin" not in txt and "Taylor-Green" not in txt)

    # ---------------------------------------------------------------------------------------------- (4) shim
    try:
        import fcntl  # noqa: F401
        have = os.path.exists("/proc/self/cmdline")
    except ImportError:
        have = False
    if not have:
        print("(4) slot shim: no fcntl / proc here (laptop): tested in the ORCD dry run")
    else:
        sem = os.path.join(tmp, "sem")
        os.makedirs(sem)
        env = dict(os.environ, C3D_SEM_DIR=sem, C3D_SLOTS="2", PYTHONPATH=CODE, C3D_CHAIN="X")
        env.pop("C3D_SEM_HELD", None)
        hold = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(6)"], env=env) for _ in range(2)]
        time.sleep(1.5)
        t1 = time.time()
        subprocess.run([sys.executable, "-c", "pass"], env=env, check=True)
        waited = time.time() - t1
        check("(4) 2 slots held -> a third process waits for one (%.1f s)" % waited, waited > 3.0)
        for p in hold:
            p.wait()
        open(os.path.join(sem, "active_X"), "w").close()
        open(os.path.join(sem, "active_Y"), "w").close()
        rt = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)", "retime"], env=env)
        time.sleep(3)
        check("(4) a retime waits for the barrier (chain Y not in its retime phase)", rt.poll() is None)
        open(os.path.join(sem, "done_Y"), "w").close()
        rt.wait(timeout=60)
        check("(4) after the barrier the retime ran (rc 0) and marked retime_X", rt.returncode == 0 and
              os.path.exists(os.path.join(sem, "retime_X")))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
