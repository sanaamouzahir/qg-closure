"""test_rcs.py -- laptop tests of rcs.py's pure parts (no jax): the fits, the pricing rule, the equal-error rules, the
solve statistics, the report end to end on synthetic records, the stage on temp folders, the CLI refusals.
The jax side (wiring, timers, runs, prices) is tested on ORCD by the CPU preflight (rcs.py imports + smoke).
Run: python -B test_rcs.py   (exit 0 = all passed)"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rcs as R  # noqa: E402

N_OK, N_FAIL = [0], [0]


def check(name, cond):
    if cond:
        N_OK[0] += 1
    else:
        N_FAIL[0] += 1
        print("FAIL", name)


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


# ---- the memory shim ran at import
check("shim: PREALLOCATE false", os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") == "false")
check("shim: MEM_FRACTION 0.95", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION") == "0.95")
os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION")
rec = R._jax_env_check()
check("shim: re-asserted when an import removed it", rec["reasserted"] and rec["now"]["XLA_PYTHON_CLIENT_MEM_FRACTION"]
      == "0.95")

# ---- fits
ks = [3, 5, 8, 12, 15, 20]
ts = [0.002 + 0.006 * k for k in ks]
f = R.lstsq_fit(ts, ks)
check("fit a, b exact", close(f["a"], 0.002) and close(f["b"], 0.006) and f["c"] is None and close(f["r2"], 1.0))
ws = [0, 1, 0, 1, 1, 0]
ts2 = [0.001 + 0.005 * k + 0.0007 * w for k, w in zip(ks, ws)]
f2 = R.lstsq_fit(ts2, ks, ws)
check("fit a, b, c exact", close(f2["a"], 0.001) and close(f2["b"], 0.005) and close(f2["c"], 0.0007))
f3 = R.lstsq_fit([0.1, 0.1, 0.1], [10, 10, 10])
check("fit: no spread -> a 0, b = t / k", f3["a"] == 0.0 and close(f3["b"], 0.01) and "no iteration spread" in f3["rule"])
f4 = R.lstsq_fit(ts, ks, [1] * len(ks))
check("fit: constant w -> no c", f4["c"] is None and close(f4["b"], 0.006))
check("fit: empty", R.lstsq_fit([], [])["a"] is None)

# ---- pricing
pr = {"f": 0.01, "norm[n=1310720]": 1e-4, "axpy[n=1310720]": 1e-4, "gmres_it_r": 0.006, "solve_r": 0.001,
      "admissible": 2e-4, "L_apply": 7e-4}
led = {"f": 10, "f_fd": 4, "fdnorm[n=1310720]": 3, "vcycle_r": 99, "warm_resid_r": 2, "gmres_it_r": 20, "solve_r": 5,
       "admissible": 3, "norm[n=1310720]": 7, "axpy[n=1310720]": 1}
t, miss = R.priced(led, pr)
want = 14 * 0.01 + 10 * 1e-4 + 20 * 0.006 + 5 * 0.001 + 3 * 2e-4 + 1e-4
check("priced: aliases, INFO skipped", close(t, want) and miss == [])
t2, _ = R.priced(led, dict(pr, f_fd=0.02))
check("priced: own price beats the alias", close(t2, want + 4 * 0.01))
t3, _ = R.priced(led, pr, warm_resid={"r": 0.0005})
check("priced: warm residual re-priced", close(t3, want - 2 * 0.006 + 2 * 0.0005))
t4, _ = R.priced(led, pr, ops_only=True)
check("priced: ops only drops admissible + norm (fdnorm aliased to norm too)",
      close(t4, want - 3 * 2e-4 - 7 * 1e-4 - 3 * 1e-4))
_t5, m5 = R.priced({"hv": 3, "f": 1}, pr)
check("priced: missing keys listed", m5 == ["hv"])

# ---- equal error: HERMES interpolation in error, log-log
H = [dict(N=n, err_T_rel_l2=1e-3 * (100.0 / n) ** 4, completed=True, c=float(n) * 70.0) for n in R.HERMES_GOOD]
e = R.eq_hermes(H, 1e-6, "err_T_rel_l2", lambda r: r["c"])
n_exact = 100.0 * (1e-3 / 1e-6) ** 0.25
check("eq_hermes: exact on a power law", e is not None and close(e["N"], n_exact, 1e-9) and close(e["cost"], 70 * n_exact, 1e-9))
check("eq_hermes: not bracketed -> None", R.eq_hermes(H, 1e-30, "err_T_rel_l2", lambda r: r["c"]) is None)
H2 = H + [dict(N=57, err_T_rel_l2=1e-12, completed=True, c=1.0)]
check("eq_hermes: rungs outside HERMES_GOOD ignored", R.eq_hermes(H2, 1e-12, "err_T_rel_l2", lambda r: r["c"]) is None)
# RK: smallest measured N meeting the target, MEASURED when N - 1 misses
RK = [dict(N=n, err_T_rel_l2=e_, completed=True) for n, e_ in ((29121, 1e-7), (29122, 5.6e-8), (29123, 2.9e-8),
                                                              (29125, 2.6e-8), (30000, 5e-11))]
c = R.eq_comp("rk3", RK, 3e-8, "err_T_rel_l2", lambda r: r["N"] * 0.04)
check("eq_comp rk3: MEASURED pair", c["N"] == 29123 and c["how"] == "MEASURED" and close(c["cost"], 29123 * 0.04))
c2 = R.eq_comp("rk3", RK[:1] + RK[2:], 3e-8, "err_T_rel_l2", lambda r: r["N"])
check("eq_comp rk3: bracket when N - 1 not run", c2["N"] == 29123 and c2["how"].startswith("bracket (29121"))
check("eq_comp rk3: not reached", R.eq_comp("rk3", RK, 1e-12, "err_T_rel_l2", lambda r: 1.0) is None)
AR = [dict(N=n, err_T_rel_l2=1e-2 * (100.0 / n) ** 3, completed=True) for n in (339, 474, 663, 929, 1300, 1821, 2420)]
c3 = R.eq_comp("ark3", AR, 1e-5, "err_T_rel_l2", lambda r: 0.2 * r["N"])
n3 = 100.0 * (1e-2 / 1e-5) ** (1.0 / 3.0)
check("eq_comp ark3: interpolated on a power law", c3["how"].startswith("INTERPOLATED") and close(c3["N"], n3, 1e-9)
      and close(c3["cost"], 0.2 * n3, 1e-9))
c4 = R.eq_comp("ark3", AR, 1e-12, "err_T_rel_l2", lambda r: 0.2 * r["N"])
check("eq_comp ark3: extrapolated (order 3.00)", c4["how"].startswith("EXTRAPOLATED (order 3.00"))
AR2 = AR + [dict(N=2419, err_T_rel_l2=AR[-1]["err_T_rel_l2"] * 1.01, completed=True)]
c5 = R.eq_comp("ark3", AR2, AR[-1]["err_T_rel_l2"] * 1.005, "err_T_rel_l2", lambda r: r["N"])
check("eq_comp ark3: MEASURED pair", c5["how"] == "MEASURED" and c5["N"] == 2420)
check("eq_comp: incomplete rows ignored", R.eq_comp("rk3", [dict(N=5, err_T_rel_l2=1e-9, completed=False)], 1e-8,
                                                    "err_T_rel_l2", lambda r: 1.0) is None)

# ---- solve statistics
recs = []
for i, k in enumerate((4, 6, 9, 12, 7, 5, 11)):
    fresh = (i % 3 == 0)
    su = 0.0004 if fresh else 0.0
    recs.append(dict(g="r", vcycles=k, wall_s=0.0015 + 0.006 * k + su + (0.0008 if i % 2 else 0.0), warm=True,
                     warm_used=bool(i % 4 == 1), nA_r0=i % 2, tol=1e-9 if i < 4 else 3e-8, rcs_setup_s=su,
                     rcs_fresh=fresh))
recs.append(dict(g="c", vcycles=10, wall_s=0.09, warm=False))
st = R.solve_stats(recs)
g = st["r|warm|tol"]
check("solve_stats: groups", sorted(st) == ["c|cold|default", "r|warm|tol"])
check("solve_stats: fit net of set-up (a, b, c)", close(g["fit"]["a"], 0.0015, 1e-6) and close(g["fit"]["b"], 0.006, 1e-6)
      and close(g["fit"]["c"], 0.0008, 1e-6))
check("solve_stats: set-ups", g["n_fresh_setup"] == 3 and close(g["setup_mean_s"], 0.0004))
check("solve_stats: tolerances", g["tol_min"] == 1e-9 and g["tol_max"] == 3e-8 and g["its_total"] == 54)
check("compile_seconds: backend event preferred", R.compile_seconds({"/jax/core/compile/backend_compile_duration": [2, 3.0],
                                                                      "/jax/core/compile/jaxpr_trace_duration": [2, 1.0]}) == 3.0)
check("compile_seconds: else the sum", R.compile_seconds({"/x/compilation": [1, 1.5], "/y/compile": [1, 0.5]}) == 2.0)

# ---- report end to end (synthetic records)
tmp = tempfile.mkdtemp(prefix="rcs_test_")
try:
    out = os.path.join(tmp, "out")
    rr = R.rroot(out)
    base = {"f": 0.009, "L_apply": 7e-4, "L_form[3d]": 7e-4, "axpy[n=1310720]": 1.1e-4, "scale[n=1310720]": 9e-5,
            "norm[n=1310720]": 1.3e-4, "vop[n=1310720]": 5e-5, "admissible": 1.4e-4, "monitor_probe": 0.01}
    tabs = {}
    for s, parts in R.TABLE_OF.items():
        t_ = dict(base)
        for fam, mode in parts:
            k = "c" if fam.endswith("_c") else "r"
            t_.update({"solve_" + k: 0.0012, "gmres_it_" + k: 0.0045, "solve_setup_" + k: 3e-4,
                       "warm_resid_price_" + k: 6e-4 if mode == "warm" else None})
        tabs[s] = t_
    pts = [dict(mode=m, tol=tl, its=5 + i, t_med_s=0.001 + 0.0045 * (5 + i), raw_s=[0.0], warm_used=(m == "warm"),
                nA_r0=1 if m == "warm" else 0) for m in ("cold", "warm") for i, tl in enumerate(R.TOLS)]
    fams = {fam: dict(kind=k, dt=0.0024, points=pts, fit_cold=R.lstsq_fit([p["t_med_s"] for p in pts[:8]], [p["its"] for p in pts[:8]]),
                      fit_warm=R.lstsq_fit([p["t_med_s"] for p in pts[8:]], [p["its"] for p in pts[8:]]),
                      fit_joint=R.lstsq_fit([p["t_med_s"] for p in pts], [p["its"] for p in pts],
                                            [p["nA_r0"] for p in pts]), setup_s=3e-4)
            for fam, _s, _g, k in R.FAMILIES}
    R.wjson(os.path.join(rr, "prices", "TGC_64.json"), dict(complete=True, tables=tabs, families=fams))
    hled = {"f": 2598, "f_fd": 2596, "fdnorm[n=1310720]": 5192, "axpy[n=1310720]": 78541, "scale[n=1310720]": 24198,
            "L_form[3d]": 2233, "L_apply": 11673, "norm[n=1310720]": 6655, "admissible": 1368, "solve_r": 2245,
            "solve_setup_r": 2233, "gmres_it_r": 15029, "vcycle_r": 12791, "solve_c": 2245, "solve_setup_c": 2233,
            "gmres_it_c": 15383, "vcycle_c": 13145, "vop[n=1310720]": 4117, "warm_resid_r": 2238, "warm_resid_c": 2238}
    runs = {
        "hermes": dict(scheme="hermes", N=339, Nt=339, complete=True, ledger=hled, wall_single_s=150.0,
                       observers_total_s=8.0, compile_in_wall_s=1.0, err_T_rel_l2=3.48e-8, err_T_scheme_norm=3.42e-8,
                       same_errors_as_old=True, old_row=dict(wall_single_s=152.7, wall_condition="shared GPU"),
                       timers={"f": dict(n=2598, total_s=20.0, mean_s=0.0077), "f_fd": dict(n=2596, total_s=19.0, mean_s=0.0073),
                               "solve_r": dict(n=2245, total_s=40.0, mean_s=0.0178), "solve_c": dict(n=2245, total_s=60.0, mean_s=0.0267)},
                       solves=R.solve_stats(recs), observers={"monitor_probe": dict(n=339, total_s=4.0),
                                                              "err_eval": dict(n=3, total_s=0.5)}),
        "rk3": dict(scheme="rk3", N=29123, Nt=29123, complete=True,
                    ledger={"f": 87369, "axpy[n=1310720]": 145615, "scale[n=1310720]": 58246}, wall_single_s=1000.0,
                    observers_total_s=200.0, timers={"step[rk3]": dict(n=29123, total_s=800.0, mean_s=800.0 / 29123)},
                    solves={}, observers={}),
    }
    for s, r_ in runs.items():
        R.wjson(os.path.join(rr, "runs", "%s.json" % s), r_)
    rows = [dict(scheme="hermes_g10s", N=n, completed=True, err_T_rel_l2=3e-8 * (400.0 / n) ** 4,
                 err_T_scheme_norm=2.9e-8 * (400.0 / n) ** 4, ledger={k: v * n / 339.0 for k, v in hled.items()},
                 ledger_start={"f": 100, "norm[n=1310720]": 10}) for n in (1821, 1300, 929, 663, 474, 339, 242, 173)]
    rows += [dict(scheme="rk3", N=n, completed=True, err_T_rel_l2=e_, err_T_scheme_norm=0.96 * e_,
                  ledger={"f": 3 * n, "axpy[n=1310720]": 5 * n, "scale[n=1310720]": 2 * n})
             for n, e_ in ((29121, 1e-7), (29122, 5.6e-8), (29123, 2.9e-8), (29126, 8e-9), (29127, 4e-9))]
    rows += [dict(scheme="ark3", N=n, completed=True, err_T_rel_l2=1e-2 * (100.0 / n) ** 3,
                  err_T_scheme_norm=0.6e-2 * (100.0 / n) ** 3,
                  ledger={"f": 4 * n, "L_apply": 8 * n, "L_form[3d]": n, "solve_r": 3 * n, "gmres_it_r": 30 * n,
                          "solve_setup_r": n, "axpy[n=1310720]": 27 * n}) for n in (929, 1300, 1821, 2420, 4027)]
    R.wjson(os.path.join(rr, "ledgers_TGC_64.json"), dict(rows=rows))
    oldcsv = os.path.join(tmp, "old.csv")
    with open(oldcsv, "w") as fh:
        fh.write("key,median_s\nf,0.0113\nL_apply,7.2e-4\nL_form[3d],7.1e-4\naxpy[n=1310720],1.2e-4\n"
                 "scale[n=1310720],8.8e-5\nnorm[n=1310720],1.3e-4\nvop[n=1310720],5.3e-5\nadmissible,1.45e-4\n"
                 "gmres_it_r,0.00618\ngmres_it_c,0.00623\nsolve_r,0.0\nsolve_c,0.0\nsolve_setup_r,3e-4\n"
                 "solve_setup_c,3e-4\n")
    import argparse
    rc = R.report(argparse.Namespace(out=out, old_price=oldcsv))
    md = open(os.path.join(out, "md", "RECOST_TGC_64.md"), encoding="utf-8").read()
    rep = json.load(open(os.path.join(rr, "report.json")))
    check("report rc 0", rc == 0)
    for sec in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "### relative l2", "### scheme norm"):
        check("report has %s" % sec, sec in md)
    fr = rep["fair"]["rk3"]
    check("report: RK fair = the measured fused step", close(fr["step_mean_s"], 800.0 / 29123))
    eq = rep["equal_error"]["err_T_rel_l2"]["3e-08"]
    check("report: RK3 at 3e-8 = N 29123 measured (old prices)", eq["old"]["rk3"]["N"] == 29123 and eq["old"]["rk3"]["how"] == "MEASURED")
    check("report: RK3 fair cost = N x measured step", close(eq["fair"]["rk3"]["cost"], 29123 * 800.0 / 29123))
    h = eq["old"]["hermes"]
    check("report: HERMES bracketed at 3e-8", h is not None and 339 < h["N"] < 474)
    check("report: HERMES ops < all (bookkeeping, start, residuals)", h["cost_ops"] < h["cost"])
    ar = eq["new"]["ark3"]
    check("report: ARK3 interpolated under the new prices", ar is not None and ar["how"].startswith(("INTERPOLATED", "EXTRAPOLATED")))
    fh_ = rep["fair"]["hermes"]
    check("report: HERMES fair f = in-run mean", close(fh_["prices"]["f"], 0.0077) and fh_["source"]["f"].startswith("in-run"))
    check("report: HERMES fair GMRES from the in-run fit", close(fh_["prices"]["gmres_it_r"], 0.006, 1e-6)
          and close(fh_["warm_resid"]["r"], 0.0008, 1e-6))
    check("report: untimed key falls back to the new table", fh_["source"]["axpy[n=1310720]"] == "new table")
    check("report: md mentions old table row", "old table (cold, converged" in md)

    # ---- stage on temp folders: the derived reference record + the T state restored from the RK3 h/4 last field
    import numpy as np
    src1 = os.path.join(tmp, "lean_out1")
    pool = os.path.join(tmp, "pool")
    start = os.path.join(pool, "work", "run_ltj1t", "reference_start", "TGC_64", "h4_000000.npy")
    os.makedirs(os.path.dirname(start))
    np.save(start, np.zeros((5, 4, 4, 4)))
    uT = np.random.default_rng(3).standard_normal((5, 4, 4, 4))
    orig = os.path.join(tmp, "orig_h4_029130.npy")
    np.save(orig, uT)
    lfp = os.path.join(pool, "lastfield", "rk3", "TGC_64__W29130__N116520.npz")
    os.makedirs(os.path.dirname(lfp))
    np.savez_compressed(lfp, u=uT, t=np.float64(2.0))
    R.wjson(os.path.join(src1, "json", R.CAMP, "reference", "TGC_64.json"), dict(
        complete=True, window=29130, grid=[0, 100, 200, 29100, 29130], base_dir=os.path.dirname(start), c_base=0,
        files_read_sha256={"0": dict(path=start, sha256=R.sha_file(start))},
        files_written_sha256={"100": dict(path="/gone/h4_000100.npy", sha256="x"),
                              "29130": dict(path="/gone/h4_029130.npy", sha256=R.sha_file(orig))},
        start=dict(path=start, sha256=R.sha_file(start))))
    R.wjson(os.path.join(src1, "json", R.CAMP, "cmp", "rk3", "TGC_64__T29130", "N116520.json"), dict(
        completed=True, err_T_rel_l2=0.0, err_T_scheme_norm=0.0, last_field=dict(saved=True, path=lfp,
                                                                                  sha256=R.sha_file(lfp))))
    R.wjson(os.path.join(pool, "cases", "run_ltj1t", "TGC_64", "setup.json"), {"complete": True})
    R.wjson(os.path.join(pool, "cases", "run_ltj1t", "TGC_64", "stock", "h4_000000.json.tmp.5"), {})
    ns = argparse.Namespace(out=os.path.join(tmp, "o2"), work=os.path.join(tmp, "w2"), case_root=os.path.join(tmp, "cr"),
                            src_out1=src1, src_pool=pool)
    rc = R.stage(ns)
    rc2 = R.stage(ns)
    check("stage rc 0 twice (idempotent)", rc == 0 and rc2 == 0)
    dr = R.rjson(os.path.join(ns.out, "json", R.CAMP, "reference", "TGC_64.json"))
    tf = os.path.join(ns.work, "reference", "TGC_64", "h4_029130.npy")
    check("stage: T state restored bit for bit", R.sha_file(tf) == R.sha_file(orig)
          and dr["rcs_derived"]["bit_identical_to_the_reference_file"] is True)
    check("stage: derived grid {0, T}, files_written = the restored file", dr["grid"] == [0, 29130]
          and list(dr["files_written_sha256"]) == ["29130"] and dr["files_written_sha256"]["29130"]["path"] == tf)
    check("stage: start kept", dr["files_read_sha256"]["0"]["path"] == start)
    check("stage: setup copied, .tmp skipped", os.path.exists(os.path.join(ns.case_root, "TGC_64", "setup.json"))
          and not os.path.exists(os.path.join(ns.case_root, "TGC_64", "stock")))
    R.wjson(os.path.join(ns.case_root, "TGC_64", "setup.json"), {"complete": False})
    try:
        R.stage(ns)
        check("stage refuses a changed copy", False)
    except R.Refused:
        check("stage refuses a changed copy", True)
    R.wjson(os.path.join(src1, "json", R.CAMP, "cmp", "rk3", "TGC_64__T29130", "N116520.json"), dict(
        completed=True, err_T_rel_l2=1e-12, err_T_scheme_norm=0.0, last_field=dict(saved=True, path=lfp)))
    try:
        R.stage(argparse.Namespace(out=os.path.join(tmp, "o3"), work=os.path.join(tmp, "w3"),
                                   case_root=os.path.join(tmp, "cr3"), src_out1=src1, src_pool=pool))
        check("stage refuses an h/4 run that is not the reference", False)
    except R.Refused:
        check("stage refuses an h/4 run that is not the reference", True)
    # ---- CLI
    check("cli: --out required", R.main(["report"]) == 2)
    check("cli: stage needs its roots", R.main(["stage", "--out", tmp]) == 2)
    check("cli: run needs --work", R.main(["run", "--out", tmp, "--scheme", "rk3"]) == 2)
    check("schemes: ORDER covers SCHEMES", sorted(R.ORDER) == sorted(R.SCHEMES))
    check("schemes: N values", [R.SCHEMES[s]["N"] for s in R.ORDER] == [339, 2420, 2420, 1689, 29123, 26266])
    check("row paths", R.row_path("/o", "ark3w", "ark3__warm", 2420, 29130).replace("\\", "/").endswith(
        "ark3/TGC_64__T29130__warm/N02420.json") and R.row_path("/o", "rk4", "rk4", 26266, 29130).replace("\\", "/")
        .endswith("cmp/rk4/TGC_64__T29130/N26266.json") and R.row_path("/o", "hermes", "g10s_plain__T29130", 339, 29130)
        .replace("\\", "/").endswith("runs/g10s_plain__T29130/TGC_64_N0339.json"))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# ---- the component table (pure parts): stats, aggregation, f-eq tables, repricing, equal error, the report
s_ = R.stats([1.0, 2.0, 3.0])
check("stats: mean / sd / cv", close(s_["mean"], 2.0) and close(s_["sd"], 1.0) and close(s_["cv"], 0.5))


def fake_state(nm, fsec, scale):
    keys = {"f": dict(mean=fsec, cv=0.01, n=60), "L_apply": dict(mean=0.06 * fsec, cv=0.02, n=60),
            "axpy[n=1310720]": dict(mean=0.01 * fsec * scale, cv=0.05, n=60),
            "norm[n=1310720]": dict(mean=0.012 * fsec, cv=0.05, n=60), "admissible": dict(mean=0.013 * fsec, cv=0.1, n=60),
            "L_form[3d]": dict(mean=0.06 * fsec, cv=0.02, n=60), "scale[n=1310720]": dict(mean=0.008 * fsec, cv=0.05, n=60),
            "vop[n=1310720]": dict(mean=0.005 * fsec, cv=0.05, n=60), "step[rk3]": dict(mean=3.0 * fsec, cv=0.01, n=30)}
    fams = {}
    for fam, _s, _gn, _k in R.TFAMILIES:
        fams[fam] = dict(fit_cold=dict(a=0.1 * fsec, b=0.5 * fsec, c=None),
                         fit_joint=dict(a=0.05 * fsec, b=0.5 * fsec, c=0.07 * fsec), setup_s=0.03 * fsec)
    return dict(state=nm, c=0.0, keys=keys, fams=fams)


PS = [fake_state("c0", 0.010, 1.0), fake_state("c7282", 0.012, 1.0), fake_state("T", 0.011, 2.0)]
AG = R.aggregate(PS)
check("aggregate: f-eq of f = 1 on every state", close(AG["keys"]["f"]["feq"]["mean"], 1.0) and close(AG["keys"]["f"]["feq"]["sd"], 0.0))
check("aggregate: f-eq of L_apply = 0.06 (state-independent ratio)", close(AG["keys"]["L_apply"]["feq"]["mean"], 0.06))
check("aggregate: spread across states seen", close(AG["keys"]["axpy[n=1310720]"]["feq"]["max"], 0.02)
      and close(AG["keys"]["axpy[n=1310720]"]["feq"]["min"], 0.01))
check("aggregate: seconds across states", close(AG["keys"]["f"]["s"]["mean"], 0.011))
check("aggregate: GMRES b f-eq 0.5, c 0.07", close(AG["fams"]["hermes_r"]["joint"]["b"]["feq"]["mean"], 0.5)
      and close(AG["fams"]["hermes_r"]["joint"]["c"]["feq"]["mean"], 0.07))
TB = R.feq_tables(AG)
check("feq_tables: hermes = joint fits incl. warm_resid", close(TB["hermes"]["gmres_it_c"], 0.5)
      and close(TB["hermes"]["warm_resid_r"], 0.07) and close(TB["hermes"]["solve_r"], 0.05))
check("feq_tables: ark3 / ark4 = cold fits, no warm residual", close(TB["ark3"]["solve_r"], 0.1) and "warm_resid_r" not in TB["ark3"]
      and close(TB["ark4"]["gmres_it_r"], 0.5))
check("feq_tables: ark3w = the ARK3 family's joint fit", close(TB["ark3w"]["warm_resid_r"], 0.07))
check("feq_tables: rk tables have the fused step", close(TB["rk3"]["step[rk3]"], 3.0) and "gmres_it_r" not in TB["rk3"])
row = dict(ledger={"f": 10, "gmres_it_r": 20, "warm_resid_r": 4, "solve_r": 5, "norm[n=1310720]": 3, "admissible": 2,
                   "L_apply": 10}, ledger_start={"f": 2, "gmres_it_r": 3})
c_all, _ = R.cost_feq(row, TB["hermes"], "hermes")
want = 10 + 16 * 0.5 + 4 * 0.07 + 5 * 0.05 + 3 * 0.012 + 2 * 0.013 + 10 * 0.06
check("cost_feq new: warm residual at its own key", close(c_all, want))
c_ops, _ = R.cost_feq(row, TB["hermes"], "hermes", ops=True)
check("cost_feq new ops: start excluded, bookkeeping dropped", close(c_ops, want - 3 * 0.012 - 2 * 0.013 - (2 + 3 * 0.5)))
OLDT = {"f": 0.0113, "gmres_it_r": 0.0062, "solve_r": 0.0, "L_apply": 7.2e-4, "axpy[n=1310720]": 1.2e-4,
        "norm[n=1310720]": 1.3e-4, "admissible": 1.45e-4}
oq = R.old_feq(OLDT)
co, _ = R.cost_feq(row, oq, "hermes", old=True)
check("cost_feq old all: residual charged as an iteration", close(co, 10 + 20 * 0.0062 / 0.0113 + 3 * 1.3e-4 / 0.0113
                                                                 + 2 * 1.45e-4 / 0.0113 + 10 * 7.2e-4 / 0.0113))
coo, _ = R.cost_feq(row, oq, "hermes", ops=True, old=True)
check("cost_feq old ops: residual at L_apply + axpy (the audit)", close(
    coo, 10 + 16 * 0.0062 / 0.0113 + 4 * (7.2e-4 + 1.2e-4) / 0.0113 + 10 * 7.2e-4 / 0.0113 - (2 + 3 * 0.0062 / 0.0113)))
hled = {"f": 2600, "gmres_it_r": 15000, "warm_resid_r": 2200, "solve_r": 2245, "gmres_it_c": 15400, "warm_resid_c": 2200,
        "solve_c": 2245, "L_apply": 11673, "norm[n=1310720]": 6655, "admissible": 1368, "axpy[n=1310720]": 78541}
LRt = [dict(scheme=arm, N=n, completed=True, err_T_rel_l2=3e-8 * (400.0 / n) ** 4, err_T_scheme_norm=2.9e-8 * (400.0 / n) ** 4,
            ledger={k: v * n / 339.0 for k, v in hled.items()}, ledger_start={"f": 100})
       for arm in ("hermes_g10s", "hermes_g10") for n in (929, 663, 474, 339, 242, 173)]
LRt += [dict(scheme="rk3", N=n, completed=True, err_T_rel_l2=e_, err_T_scheme_norm=0.96 * e_,
             ledger={"f": 3 * n, "axpy[n=1310720]": 5 * n, "scale[n=1310720]": 2 * n})
        for n, e_ in ((29121, 1e-7), (29122, 5.6e-8), (29123, 2.9e-8), (29126, 8e-9), (29127, 4e-9))]
LRt += [dict(scheme="ark3", N=n, completed=True, err_T_rel_l2=1e-2 * (100.0 / n) ** 3, err_T_scheme_norm=0.6e-2 * (100.0 / n) ** 3,
             ledger={"f": 4 * n, "L_apply": 8 * n, "solve_r": 3 * n, "gmres_it_r": 30 * n, "axpy[n=1310720]": 27 * n})
        for n in (929, 1300, 1821, 2420, 4027)]
EQ = R.eq_table(LRt, OLDT, TB)
c3 = EQ["err_T_rel_l2"]["3e-08"]
check("eq_table: RK3 measured in both price sets", c3["rk3"]["old"]["N"] == 29123 and c3["rk3"]["new"]["N"] == 29123)
check("eq_table: RK3 new = 3 f + 5 axpy + 2 scale per step (f-eq)", close(
    c3["rk3"]["new"]["cost"], 29123 * (3 + 5 * TB["rk3"]["axpy[n=1310720]"] + 2 * TB["rk3"]["scale[n=1310720]"])))
check("eq_table: HERMES both arms, old and new, ops below all", all(
    c3[arm][x] and c3[arm][x]["cost_ops"] < c3[arm][x]["cost"] for arm in ("hermes_g10s", "hermes_g10") for x in ("old", "new")))
check("eq_table: ARK3 found, ARK4 absent -> None", c3["ark3"]["new"] is not None and c3["ark4"]["new"] is None)
tmp2 = tempfile.mkdtemp(prefix="rcs_t2_")
try:
    out2 = os.path.join(tmp2, "out")
    R.wjson(os.path.join(R.rroot(out2), "table", "TGC_64.json"), dict(
        complete=True, aggregate=AG, feq_tables=TB, dts={"hermes": 0.0024, "ark3": 3.4e-4, "ark4": 4.8e-4},
        samples=dict(dt_over_h=1.12, gen_wall_s=600, states=[dict(name="c0", c=0.0, finite=True, admissible=True)])))
    R.wjson(os.path.join(R.rroot(out2), "ledgers_TGC_64.json"), dict(rows=LRt))
    R.wjson(os.path.join(R.rroot(out2), "xcheck", "TGC_64_hermes.json"), dict(
        steps=30, N_dt=339, state=dict(name="c14565"), wall_s=12.0, predicted_s=10.0, wall_over_predicted=1.2))
    oc = os.path.join(tmp2, "old.csv")
    with open(oc, "w") as fh:
        fh.write("key,median_s\n" + "".join("%s,%r\n" % kv for kv in OLDT.items()))
    import argparse as _ap
    rc = R.treport(_ap.Namespace(out=out2, old_price=oc))
    mdt = open(os.path.join(out2, "md", "COMPONENT_TABLE_TGC_64.md"), encoding="utf-8").read()
    check("treport rc 0 + every section", rc == 0 and all(x in mdt for x in (
        "## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "### relative l2", "### scheme norm")))
    check("treport: the old table row in the solve section", "| old table |" in mdt)
finally:
    shutil.rmtree(tmp2, ignore_errors=True)
check("cli: table / treport / tsmoke / xcheck registered", R.main(["table", "--out", "x"]) == 2)
check("FAM_TOLS: HERMES covers the run tolerances 1e-10 .. 3e-8", min(t for t in R.FAM_TOLS["hermes"] if t > 1e-12) == 1e-10
      and max(R.FAM_TOLS["hermes"]) == 3e-8)

# ---- localize: pool paths copied (sha-checked) and replaced; missing paths kept; directories copied
tmp3 = tempfile.mkdtemp(prefix="rcs_t3_")
try:
    fake = os.path.join(tmp3, "pool") + "/"
    old_pref = R.POOL_PREFIX
    R.POOL_PREFIX = fake
    os.makedirs(fake + "a/dir")
    with open(fake + "a/f.npy", "wb") as fh:
        fh.write(b"abc")
    with open(fake + "a/dir/g.json", "w") as fh:
        fh.write("{}")
    loc = os.path.join(tmp3, "local")
    its = []
    o = R.localize({"x": fake + "a/f.npy", "y": [fake + "a/dir"], "z": fake + "gone.npy", "w": "keep"}, loc, its)
    check("localize: file copied + replaced", o["x"] == os.path.join(loc, "a/f.npy") and open(o["x"], "rb").read() == b"abc")
    check("localize: dir copied + replaced", o["y"][0] == os.path.join(loc, "a/dir") and os.path.exists(os.path.join(loc, "a/dir/g.json")))
    check("localize: missing pool path kept, others kept", o["z"] == fake + "gone.npy" and o["w"] == "keep")
    o2 = R.localize({"x": fake + "a/f.npy"}, loc, its)
    check("localize: idempotent", o2["x"] == o["x"] and its[-1]["status"] == "exists")
    R.POOL_PREFIX = old_pref
finally:
    shutil.rmtree(tmp3, ignore_errors=True)

# ---- V2: quadratic solve model
ptsq = [dict(mode="cold", its=k, t_med_s=0.001 + 0.003 * k + 0.0002 * k * k, nA_r0=0) for k in (7, 9, 11, 13, 16)]
ptsq += [dict(mode="warm", its=k, t_med_s=0.001 + 0.003 * k + 0.0002 * k * k + 0.0005, nA_r0=1) for k in (6, 8, 10, 12)]
q1 = R.quad_fit([p for p in ptsq if p["mode"] == "cold"], False)
check("quad_fit cold exact", close(q1["a"], 0.001, 1e-6) and close(q1["b"], 0.003, 1e-6) and close(q1["c2"], 0.0002, 1e-6))
q2 = R.quad_fit(ptsq, True)
check("quad_fit joint: w = the residual", close(q2["w"], 0.0005, 1e-6) and close(q2["c2"], 0.0002, 1e-6))
tq = {"f": 1.0, "q_a_r": 0.1, "q_b_r": 1.0, "q_c2_r": 0.05, "q_w_r": 0.2, "solve_setup_r": 0.07, "L_apply": 0.13}
lq = {"f": 10, "solve_r": 4, "gmres_it_r": 44, "warm_resid_r": 4, "solve_setup_r": 2, "L_apply": 3, "vcycle_r": 40}
cq, _m = R.priced_q(lq, tq)
check("priced_q: n (a + b kbar + c2 kbar^2) + n_r0 w", close(cq, 10 + 4 * (0.1 + 10 + 0.05 * 100) + 4 * 0.2 + 2 * 0.07 + 3 * 0.13))
check("cli: v2 commands registered", R.main(["xcheck2", "--out", "x"]) == 2 and R.main(["fcheck", "--out", "x"]) == 2)

print("test_rcs: %d passed, %d failed" % (N_OK[0], N_FAIL[0]))
sys.exit(0 if N_FAIL[0] == 0 else 1)
