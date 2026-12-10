"""test_sp_v2.py -- laptop tests of the spec-v2 Taylor-Green job (no GPU, no jax solver run).
  --pure   case table vs TRAINING_DATA_SPEC_v2 (3a / 3b / 3e / 3d / 2 / 6), labels and coefficients, the chain's
           registrations in a fresh process (2-D tg2 / lk_chain labels at 64 / 128 / 256, 3-D cs_case labels, the law
           wired for the --case of the process, kappa0 T^3 left on the case JSON's law), the slurm's fixed lines
  default  + the job end to end with the fake build (sp_v2_fakebuild) and the fake HERM child (the REAL fetched census
           records, read by sp_stats unchanged): the coefficient loop (dev 2 when dev 1 misses), levels.json / LEVELS.csv
           written, search + keep rule + D at the largest step, LADDERS.csv, resume launches nothing
    python -B test_sp_v2.py [--pure]"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sp_v2_cases as VC  # noqa: E402

RES, SKIP = {}, {}
FETCH = os.environ.get("SP_TG_FAKE_SRC", r"C:\Users\mouza\Downloads\herm_step_probe_20261208\fetch_A0")


def check(name, ok, **info):
    RES[name] = bool(ok)
    print("  %-30s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)
    return ok


def skip(name, why):
    SKIP[name] = why
    print("  %-30s SKIP  %s" % (name, why), flush=True)


def t_table():
    cs = VC.cases()
    check("v2_count_19", len(cs) == 19 and len({c["id"] for c in cs}) == 19)   # 16 of spec v2 + job D (2-D D 1 gap, 10 Dec)
    D = {(c["dim"], c["N_grid"], c["law"], c["D_target"]) for c in VC.cases(["D"])}
    check("v2_job_D", D == {(2, 64, "rho", 1.0), (2, 64, "const", 1.0), (2, 64, "t3", 1.0)})
    A = {(c["dim"], c["N_grid"], c["law"], c["D_target"]) for c in VC.cases(["A"])}
    check("v2_job_A", A == {(2, 64, "rho", 0.01), (2, 64, "t3", 0.1), (2, 64, "rho", 3.0), (3, 64, "rho", 0.01),
                            (3, 64, "t3", 0.1), (3, 64, "const", 1.0), (3, 64, "rho", 3.0), (3, 64, "t3", 10.0)})
    B = {(c["dim"], c["N_grid"], c["law"], c["D_target"]) for c in VC.cases(["B"])}
    check("v2_job_B", B == {(2, 128, "const", 1.0), (2, 128, "t3", 10.0), (2, 256, "rho", 0.01), (2, 256, "rho", 3.0)})
    C = {(c["dim"], c["law"], c["D_target"], c["split"]) for c in VC.cases(["C"])}
    check("v2_job_C", C == {(d, "rho", 0.3, "selection") for d in (2, 3)} | {(d, "const", 5.0, "selection")
                                                                            for d in (2, 3)})
    g = {(c["dim"], c["N_grid"], c["law"], c["D_target"]): c["guess"] for c in cs}
    check("v2_guesses_3d", g[(2, 64, "rho", 0.01)] == 3.5e-5 and g[(2, 256, "rho", 3.0)] == 2.6e-3 and
          g[(3, 64, "t3", 10.0)] == 2.5e-2 and g[(2, 128, "const", 1.0)] == 1.7e-3)
    check("v2_dt_ref", abs(VC.dt_ref(64) - 6.634e-3) < 1e-6 and abs(VC.dt_ref(128) - 3.317e-3) < 1e-6 and
          abs(VC.dt_ref(256) - 1.6586e-3) < 1e-6)
    c128 = [c for c in cs if c["N_grid"] == 128][0]
    check("v2_scan_128", list(c128["scan"]) == [123, 172, 246, 344, 492], scan=c128["scan"])
    c256 = [c for c in cs if c["N_grid"] == 256]
    check("v2_jobB_cut", all(list(c["scan"]) == [344, 492, 689] and c["ref_factor"] == 0 for c in c256)
          and c128["ref_factor"] == 0 and all(c["ref_factor"] == 4 for c in cs if c["N_grid"] == 64)
          and all(c["prio"] > c128["prio"] for c in c256), scan=[c["scan"] for c in c256])
    import inspect
    import sp_end_check as EC
    check("v2_endcheck_ref_by_factor", 'c.get("ref_factor", 4)' in inspect.getsource(EC.check_v2))
    lab = VC.label(2, 64, "rho", 3.5e-5)
    check("v2_label", lab == "TG2k3p5000em05r_64" and VC.label(3, 64, "t3", 2.5e-4) == "TGVk2p5000em04_64" and
          VC.label(2, 128, "const", 1.7e-3).endswith("c_128") and VC.coef_of(1.234567e-3) == 1.2346e-3)
    check("v2_second_legs", sorted(c["id"] for c in cs if c["second_leg"]) == ["TG2_t3_D0p1_64", "TGV_const_D1_64"])


def t_chain():
    d = tempfile.mkdtemp(prefix="sp_v2_reg_")
    try:
        reg = {"TG2k3p5000em05r_64": dict(dim=2, N=64, law="rho", coef=3.5e-5, case="x"),
               "TG2k2p1000em02_128": dict(dim=2, N=128, law="t3", coef=2.1e-2, case="y"),
               "TGVk2p3000em03c_64": dict(dim=3, N=64, law="const", coef=2.3e-3, case="z")}
        p = os.path.join(d, "reg.json")
        json.dump(reg, open(p, "w"))
        env = dict(os.environ, SP_V2_REG=p)
        code = ("import sys; sys.path.insert(0, %r); import sp_v2_chain as C; "
                "C.apply(['x', '--case', sys.argv[1]]); import sp_tg_law as LW; "
                "import tg2_chain as T, lk_chain as L, lk_phys as PH, cs_case as CC; "
                "print(T.is_lk('TG2k3p5000em05r_64'), L.case_of_label('TG2k2p1000em02_128')['N'], "
                "L.cells_of('TG2k2p1000em02_128'), 128 in PH.GRIDS_SWEEP, T.is_lk('TG2k0p2_64'), "
                "CC.CASES['TGVk2p3000em03c_64']['kappa0'], 'TGVk0p2_64' in CC.CASES, "
                "(LW.STATE.get('wired') or {}).get('law'), LW.STATE.get('relax_h'))") % HERE
        out = {}
        for lab in ("TG2k3p5000em05r_64", "TG2k2p1000em02_128", "TGVk2p3000em03c_64"):
            x = subprocess.run([sys.executable, "-B", "-c", code, lab], env=env, capture_output=True, text=True,
                               timeout=300)
            out[lab] = ((x.stdout.strip().splitlines() or [""])[-1], x.stderr[-400:])
        base = "True 128 81920 True True 0.0023 True"
        check("chain_rho_2d_wired", out["TG2k3p5000em05r_64"][0] == base + " rho False", got=out["TG2k3p5000em05r_64"])
        check("chain_t3_not_swapped", out["TG2k2p1000em02_128"][0] == base + " None None",
              got=out["TG2k2p1000em02_128"])
        check("chain_const_3d_wired", out["TGVk2p3000em03c_64"][0] == base + " const False",
              got=out["TGVk2p3000em03c_64"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_slurm():
    s = open(os.path.join(HERE, "sp_v2_job.slurm")).read()
    check("v2_slurm_lines", "--signal=B:USR1@300" in s and "scontrol requeue" in s and "SP_V2_JOBS" in s and
          "node3512" in s and "env -i" in s and "sp_v2_job.py all" in s and "grep -q L40S" not in s)


def t_e2e():
    if not os.path.isdir(os.path.join(FETCH, "aprime3d")):
        return skip("v2_e2e", "no fetched census at %s" % FETCH)
    run = tempfile.mkdtemp(prefix="sp_v2_e2e_")
    env = dict(os.environ, SP_TG_FAKE_CHILD=os.path.join(HERE, "sp_tg_fakechild.py"), SP_TG_FAKE_SRC=FETCH,
               SP_V2_FAKE_BUILD=os.path.join(HERE, "sp_v2_fakebuild.py"), SP_TG_CARD_BYTES=str(46068 * (1 << 20)))
    env.pop("SLURM_JOB_ID", None)
    for c in VC.cases(["A"]):
        env["SP_V2_FAKE_SCALE_%s" % c["id"]] = repr(c["D_target"] / (c["dt_ref"] * c["guess"]))
    try:
        cmd = [sys.executable, "-B", os.path.join(HERE, "sp_v2_job.py"), "all", "--run", run, "--code-root", HERE,
               "--jobs", "A"]
        x = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3000)
        if not check("v2_e2e_rc", x.returncode == 0, rc=x.returncode):
            print(x.stdout[-3000:], x.stderr[-2000:])
            return
        lv = json.load(open(os.path.join(run, "levels", "TG2_rho_D3_64.json")))
        check("v2_level_two_devs", lv["status"] == "accepted" and len(lv["developments"]) == 2 and
              abs(lv["D_reached"] / 3.0 - 1) < 1e-9, D=lv["D_reached"], devs=len(lv["developments"]))
        lt = json.load(open(os.path.join(run, "levels", "TGV_t3_D10_64.json")))
        check("v2_level_one_dev", lt["status"] == "accepted" and len(lt["developments"]) == 1)
        rows = list(csv.DictReader(open(os.path.join(run, "LEVELS.csv"))))
        check("v2_levels_csv", len(rows) == 8 and all(r["status"] == "accepted" for r in rows))
        s = json.load(open(os.path.join(run, "search", "TGV_const_D1_64.json")))
        check("v2_search", 1 <= len(s["ladder"]["N"]) <= 10 and s["ladder"]["status"] == "proposed" and
              "keep" in s and s["D_at_largest_step"] is not None, ladder=s["ladder"]["N"], keep=s["keep"])
        pr = list(csv.DictReader(open(os.path.join(run, "probe_rows.csv"))))
        legs = {(r["case"], r["leg"]) for r in pr}
        check("v2_refs_second_leg", ("TGV_const_D1_64", "ref8") in legs and ("TG2_t3_D0p1_64", "ref8") in legs and
              ("TG2_rho_D3_64", "ref8") not in legs and ("TG2_rho_D3_64", "ref") in legs)
        check("v2_ladders_csv", len(list(csv.DictReader(open(os.path.join(run, "LADDERS.csv"))))) > 8)
        n_logs = len(glob.glob(os.path.join(run, "log", "*.log")))
        os.remove(os.path.join(run, "done", "probe.json"))          # force the probe phase to run again
        z = subprocess.run(cmd[:3] + ["probe"] + cmd[4:], env=env, capture_output=True, text=True, timeout=600)
        check("v2_resume_launches_nothing", z.returncode == 0 and " start " not in z.stdout and
              len(glob.glob(os.path.join(run, "log", "*.log"))) == n_logs)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for t in (t_table, t_chain, t_slurm):
        t()
    if "--pure" not in argv:
        t_e2e()
    bad = [k for k, v in RES.items() if not v]
    print("test_sp_v2: %d passed, %d failed %s, %d skipped %s" % (len(RES) - len(bad), len(bad), bad, len(SKIP),
                                                                    sorted(SKIP)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
