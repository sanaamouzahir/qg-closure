"""test_sp_tg.py -- laptop tests of the Taylor-Green probe job (no GPU, no jax, no jaxfluids).
  --pure   (the slurm's env -i line) law strings vs the census case JSON's law, case table vs TRAINING_DATA_SPEC 3a / 3b /
           3c / 2c, packing arithmetic, the error formulas, power iteration, the slurm's fixed lines
  default  + the job end to end with the fake child (sp_tg_fakechild: the REAL census records of the fetched A0 copy,
           SP_TG_FAKE_SRC, read by sp_stats unchanged): 3b / 3c drives, gate, match, references, second legs,
           probe_rows.csv, search json, resumability (a rerun launches nothing); skipped (reported) without the fetch.
    python -B test_sp_tg.py [--pure]"""
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sp_tg_cases as TC  # noqa: E402
import sp_tg_law as LW  # noqa: E402
import sp_tg_pool as PL  # noqa: E402
import sp_tg_job as J  # noqa: E402
import sp_tg_run as RN  # noqa: E402

RES, SKIP = {}, {}
FETCH = os.environ.get("SP_TG_FAKE_SRC", r"C:\Users\mouza\Downloads\herm_step_probe_20261208\fetch_A0")


def check(name, ok, **info):
    RES[name] = bool(ok)
    print("  %-28s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)
    return ok


def skip(name, why):
    SKIP[name] = why
    print("  %-28s SKIP  %s" % (name, why), flush=True)


def t_law():
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "big1_tgv2d_20261203"))
    import tg2_phys as TP
    rng = np.random.default_rng(1)
    T, rho = rng.random(1000) + 0.5, rng.random(1000) + 0.5
    for k in TP.KAPPAS:
        orig = eval(TP.conductivity_string(k), {"jnp": np})(T)
        mine = LW.k_fun("t3", k, np)(T, rho)
        check("law_t3_eq_case_json_%s" % k, np.array_equal(orig, mine), orig=TP.conductivity_string(k),
              mine=LW.k_law_str("t3", k))
    c = LW.k_fun("const", 0.3, np)(T, rho)
    r = LW.k_fun("rho", 0.3, np)(T, rho)
    check("law_const_rho", np.all(c == 0.3) and c.shape == T.shape and np.array_equal(r, 0.3 * rho))
    try:
        LW.k_law_str("bad", 1.0)
        check("law_refuses_unknown", False)
    except ValueError:
        check("law_refuses_unknown", True)
    check("law_orig_installs_nothing", LW.wire("orig", 0.0, 2) is LW.STATE and LW.STATE["law"] is None)


def t_cases():
    cs = TC.cases()
    ids = [c["id"] for c in cs]
    check("cases_count_14", len(cs) == 14 and len(set(ids)) == 14, n=len(cs))
    check("cases_3b_first", [c["kind"] for c in cs[:2]] == ["3b", "3b"] and all(c["start"] == (123,) for c in cs[:2])
          and {c["level"] for c in cs[:2]} == {0.2, 0.317})
    c3 = [c for c in cs if c["kind"] == "3c"]
    want = {(d, law, k) for d in (2, 3) for law in ("const", "rho") for k in (0.2, 0.8, 0.4)}
    check("cases_3c_set", {(c["dim"], c["law"], c["level"]) for c in c3} == want)
    check("cases_second_legs", sorted(c["id"] for c in cs if c["second_leg"]) == sorted(
        [TC.case_id(2, "orig", 0.2), TC.case_id(3, "const", 0.2)]))
    check("cases_selection_04", all((c["split"] == "selection") == (c["level"] == 0.4) for c in c3))
    # start ladders == the present ladders of 3a (A0 rows flagged present ladder) for 0.2 / 0.8
    p = os.path.join(os.path.dirname(FETCH), "A0_existing_records.csv")
    if os.path.isfile(p):
        rows = list(csv.DictReader(open(p, newline="")))
        flagcol = [k for k in rows[0] if "present" in k.lower() or k == "flag"]
        ok = True
        for dim, lab in ((2, "TG2k0p2_64"), (2, "TG2k0p8_64"), (3, "TGVk0p2_64"), (3, "TGVk0p8_64")):
            have = sorted(int(r["N"]) for r in rows if r.get("case") == lab and any(
                "present" in str(r.get(k, "")).lower() or str(r.get(k, "")).lower() in ("true", "1") for k in flagcol))
            k = 0.2 if "0p2" in lab else 0.8
            if have and have != sorted(TC.start_ladder(dim, k)):
                ok = False
                print("     %s A0 present %s vs %s" % (lab, have, TC.start_ladder(dim, k)))
        check("cases_start_eq_A0_present", ok, cols=flagcol)
    else:
        skip("cases_start_eq_A0_present", "no %s" % p)
    check("cases_roots", TC.roots(2, 0.4)["LTJ_CASE_ROOT"].endswith("tg2_B_val/cases") and
          TC.roots(2, 0.8)["G10P_SRC_OUT"].endswith("tg2_A_train/ref_out") and
          TC.roots(3, 0.4)["LTJ_CASE_ROOT"].endswith("cs16/run_1/cases"))
    check("cases_span", abs(TC.SPAN - 0.81603005477156) < 1e-12, span=TC.SPAN)


def t_pool():
    L40, H100 = 46068 * (1 << 20), 81559 * (1 << 20)
    m3 = PL.mf_of(1.51e9, L40)
    check("pool_mf_3d_l40s", abs(m3 - (2 * 1.51e9 + PL.GIB) / L40) < 1e-15 and 9 * m3 <= 0.90, mf=m3, nine=9 * m3)
    check("pool_mf_cap", PL.mf_of(1e12, H100) == PL.ALONE_MF)
    check("pool_oom_regex", bool(PL.OOM_RE.search("jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of "
                                                  "memory while trying to allocate")))


def t_errors():
    import numpy as np
    rng = np.random.default_rng(2)
    ur = rng.standard_normal((5, 3, 3, 2)) + 2.0
    e = rng.standard_normal(ur.shape) * 1e-6
    d = tempfile.mkdtemp()
    try:
        np.save(os.path.join(d, "u.npy"), ur + e)
        w = np.array([1.0, 2.0, 3.0, 4.0, 5.0]).reshape(5, 1, 1, 1)
        o = J.error_vs_ref(dict(end_state=os.path.join(d, "u.npy")), ur, w, 1e-9, dict(N=10))
        want_rel = np.linalg.norm(e) / np.linalg.norm(ur)
        want_s = math.sqrt(float(np.sum((w * e) ** 2)))
        check("err_rel_l2", abs(o["err_rel_l2"] / want_rel - 1) < 1e-8)
        check("err_stop_norm_over_tau", abs(o["err_stop_norm"] / want_s - 1) < 1e-8 and
              abs(o["err_over_tau"] * 1e-9 / want_s - 1) < 1e-8)
        o1 = J.error_vs_ref(dict(end_state=os.path.join(d, "u.npy")), ur, w.ravel(), None, dict(N=10))
        check("err_w_1d_broadcast", abs(o1["err_stop_norm"] / want_s - 1) < 1e-8 and o1["err_over_tau"] is None)
    finally:
        shutil.rmtree(d)
    sd = os.path.join(FETCH, "aprime3d", "TGVk0p2_64", "N0220", "plain")
    if os.path.isfile(os.path.join(sd, "solves.csv")):
        so = [x for x in csv.DictReader(open(os.path.join(sd, "solves.csv"))) if x["kind"] == "full"]
        check("tau_of_real_solves", J.tau_of(sd) == float(so[-1]["floor"]) * float(so[-1]["nu"]), tau=J.tau_of(sd))
        same = J.cmp_rows(sd, sd, 20)
        check("cmp_rows_self_identical", same["identical"] and same["n_compared"] > 100, n=same["n_compared"])
        d2 = tempfile.mkdtemp()
        try:
            for f in ("steps.csv", "solves.csv"):
                shutil.copyfile(os.path.join(sd, f), os.path.join(d2, f))
            rows = list(csv.DictReader(open(os.path.join(d2, "solves.csv"))))
            rows[0]["npass"] = str(int(rows[0]["npass"]) + 1)
            with open(os.path.join(d2, "solves.csv"), "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
            df = J.cmp_rows(sd, d2, 20)
            check("cmp_rows_perturbed_differs", not df["identical"] and df["n_diffs"] == 1, diffs=df["first_diffs"])
        finally:
            shutil.rmtree(d2)
    else:
        skip("tau_of_real_solves", "no fetched A' records")


def t_power():
    import numpy as np
    A = np.diag(np.linspace(-1.0, -50.0, 40))
    pw = RN.power_rho(lambda u, v: A @ v, np.zeros(40), np, np)
    check("power_rho_diag", abs(pw["rho"] - 50.0) < 1e-5 and pw["converged"], rho=pw["rho"], its=pw["iters"])


def t_slurm():
    s = open(os.path.join(HERE, "sp_tg_job.slurm")).read()
    exc = ("--exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,"
           "node1600,node3205,node3505,node3512")
    check("slurm_lines", exc in s and "--signal=B:USR1@300" in s and "#SBATCH --requeue" in s and
          "scontrol requeue" in s and "grep -q L40S" not in s and "env -i" in s and "h_vmem" not in s)


def t_e2e():
    if not os.path.isdir(os.path.join(FETCH, "aprime3d")) or not os.path.isdir(os.path.join(FETCH, "tg2_B_val")):
        return skip("e2e_fake_child", "no fetched census at %s" % FETCH)
    run = tempfile.mkdtemp(prefix="sp_tg_e2e_")
    env = dict(os.environ, SP_TG_FAKE_CHILD=os.path.join(HERE, "sp_tg_fakechild.py"), SP_TG_FAKE_SRC=FETCH,
               SP_TG_CARD_BYTES=str(46068 * (1 << 20)))
    env.pop("SLURM_JOB_ID", None)
    try:
        cmd = [sys.executable, "-B", os.path.join(HERE, "sp_tg_job.py")]
        x = subprocess.run(cmd + ["probe", "--run", run, "--code-root", HERE], env=env, capture_output=True, text=True,
                           timeout=3000)
        y = subprocess.run(cmd + ["rows", "--run", run, "--code-root", HERE], env=env, capture_output=True, text=True,
                           timeout=600)
        ok = x.returncode == 0 and y.returncode == 0
        if not check("e2e_rc", ok, probe=x.returncode, rows=y.returncode):
            print(x.stdout[-3000:], x.stderr[-3000:], y.stderr[-2000:])
            return
        rows = list(csv.DictReader(open(os.path.join(run, "probe_rows.csv"))))
        by = {}
        for r in rows:
            by.setdefault(r["case"], []).append(r)
        b = by[TC.case_id(2, "orig", 0.2)]
        ups = [r for r in b if r["leg"] == "up"]
        check("e2e_3b_up_le6", 1 <= len(ups) <= 6, n_up=len(ups), Ns=sorted(int(r["N"]) for r in b))
        nm = max(int(r["N"]) for r in b if r["leg"] in ("start", "up"))
        check("e2e_3b_refs", {int(r["N"]) for r in b if r["leg"] == "ref"} == {4 * nm} and
              {int(r["N"]) for r in b if r["leg"] == "ref8"} == {8 * nm})
        er = [float(r["err_rel_l2"]) for r in sorted(b, key=lambda r: -int(r["N"])) if r["leg"] in ("start", "up")]
        check("e2e_err_falls_with_N", er == sorted(er) and all(v > 0 for v in er), err=er[:3])
        mt = json.load(open(os.path.join(run, "match.json")))
        c = mt[TC.case_id(3, "const", 0.8)]
        check("e2e_match", c["ok"] and abs(c["coef"] - 80.0 / 77.0) < 1e-12, coef=c["coef"])
        g = json.load(open(os.path.join(run, "gate.json")))
        check("e2e_gate", g["law_ok"] and len(g["rows"]) == 2)
        s3 = json.load(open(os.path.join(run, "search", TC.case_id(3, "const", 0.8) + ".json")))
        check("e2e_3c_ladder", 1 <= len(s3["ladder"]["N"]) <= 10 and s3["ladder"]["status"].startswith("proposed"),
              ladder=s3["ladder"])
        c3 = by[TC.case_id(3, "rho", 0.2)]
        st = [r for r in c3 if r["leg"] == "start"]
        check("e2e_3c_start_ladder", sorted(int(r["N"]) for r in st) == list(TC.start_ladder(3, 0.2)))
        check("e2e_rows_have_stats", all(r["fullpass_mean"] != "" or r["share_fallback"] == "1.0" for r in rows
                                         if r["status"] == "ok") and all(r["exit_rule"] == "ON" for r in rows))
        n_logs = len(glob.glob(os.path.join(run, "log", "*.log")))
        z = subprocess.run(cmd + ["probe", "--run", run, "--code-root", HERE], env=env, capture_output=True, text=True,
                           timeout=600)
        started = z.stdout.count("] start ")
        check("e2e_resume_launches_nothing", z.returncode == 0 and started == 0 and
              len(glob.glob(os.path.join(run, "log", "*.log"))) == n_logs, started=started)
    finally:
        shutil.rmtree(run, ignore_errors=True)


def t_chain256():
    code = ("import sys, argparse; sys.path.insert(0, %r); import sp_tg256_chain as C; C.apply(); "
            "import tg2_job as TJ; import lk_chain as L, tg2_chain as T, lk_phys as PH, tg2_phys as TP; "
            "TJ.MODE['kappas'] = [0.8]; LJ = TJ.LJ; "
            "c = L.case_of_label('TG2k0p8_256'); j = TP.case_json(256, 0.8); "
            "print(c['N'], L.cells_of('TG2k0p8_256'), T.is_lk('TG2k0p2_256'), T.is_lk('TG2k0p2_64'), "
            "256 in PH.GRIDS_SWEEP, LJ.cases_of(argparse.Namespace(grid=256)), j['domain']['x']['cells'], "
            "j['domain']['z']['cells'], abs(j['domain']['z']['range'][1] - 5 * 4.0 / 256) < 1e-15, "
            "T.is_lk('TG2k0p317_256'))") % HERE
    x = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=300)
    out = (x.stdout.strip().splitlines() or [""])[-1]
    check("chain256_labels", x.returncode == 0 and out == "256 327680 True True True [('TG2k0p8_256', 0.8)] 256 5 True "
          "False", out=out, err=x.stderr[-500:])


def t_e2e256():
    if not os.path.isdir(os.path.join(FETCH, "tg2_A_train")):
        return skip("e2e256_fake_child", "no fetched census at %s" % FETCH)
    run = tempfile.mkdtemp(prefix="sp_tg256_e2e_")
    env = dict(os.environ, SP_TG_FAKE_CHILD=os.path.join(HERE, "sp_tg_fakechild.py"), SP_TG_FAKE_SRC=FETCH,
               SP_TG_CARD_BYTES=str(46068 * (1 << 20)))
    env.pop("SLURM_JOB_ID", None)
    try:
        cmd = [sys.executable, "-B", os.path.join(HERE, "sp_tg256_job.py")]
        x = subprocess.run(cmd + ["all", "--run", run, "--code-root", HERE], env=env, capture_output=True, text=True,
                           timeout=3000)
        if not check("e2e256_rc", x.returncode == 0, rc=x.returncode):
            print(x.stdout[-3000:], x.stderr[-3000:])
            return
        rows = list(csv.DictReader(open(os.path.join(run, "probe_rows.csv"))))
        by = {}
        for r in rows:
            by.setdefault(r["case"], []).append(r)
        check("e2e256_cases", sorted(by) == sorted(["TG2_orig_k0p2_256", "TG2_orig_k0p8_256", "TG2_const_m0p2_256",
                                                     "TG2_rho_m0p2_256"]), cases=sorted(by))
        b = by["TG2_orig_k0p8_256"]
        sc = sorted(int(r["N"]) for r in b if r["leg"] == "scan")
        nm = max(int(r["N"]) for r in b if r["leg"] != "ref")
        check("e2e256_scan_ref", sc == [123, 175, 250, 350, 500, 700] and
              [int(r["N"]) for r in b if r["leg"] == "ref"] == [4 * nm], legs=sorted((r["leg"], int(r["N"])) for r in b))
        check("e2e256_fill", any(r["leg"] in ("fill", "up", "down") for r in b))
        mt = json.load(open(os.path.join(run, "match.json")))
        check("e2e256_match", mt["TG2_const_m0p2_256"]["ok"] and abs(mt["TG2_const_m0p2_256"]["coef"] - 20.0 / 77) < 1e-12)
        s = json.load(open(os.path.join(run, "search", "TG2_rho_m0p2_256.json")))
        check("e2e256_ladder", 1 <= len(s["ladder"]["N"]) <= 10, ladder=s["ladder"])
    finally:
        shutil.rmtree(run, ignore_errors=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for t in (t_law, t_cases, t_pool, t_errors, t_power, t_slurm, t_chain256):
        t()
    if "--pure" not in argv:
        t_e2e()
        t_e2e256()
    bad = [k for k, v in RES.items() if not v]
    print("test_sp_tg: %d passed, %d failed %s, %d skipped %s" % (len(RES) - len(bad), len(bad), bad, len(SKIP),
                                                                    sorted(SKIP)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
