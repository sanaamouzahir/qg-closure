"""test_foc.py -- laptop toys for the fourth-order comparator driver (numpy only, no jax, no simulation; ONE process).
    S5_EXPERIMENTS=<main tree>/experiments python -B experiments/S5_3d/fourth_order_cmp/code/test_foc.py
Uses the laptop copies of job 27911326's OUT (run_g10) and job 27564772's price tables / RK3 cells when present.
(1) imports pull in no jax; the plan gives the spec dt;
(2) import: job 27911326's references, arm rows, ARK3 runs and ARK3 searches land where this job reads them, byte-equal,
    never overwritten (a second import is a no-op; a changed destination is refused);
(3) paths: RK4 / ARK4 runs and searches never under ark3/ or match*/ (bn_report would read them as ARK3); ARK3 = hfa's;
(4) ledger_check: the stage count per step (RK4 4 f; ARK4 6 f / 5 solves / 12 L / 1 L form) and a wrong ledger fails;
(5) last-field names distinct across arms / comparators / variants; save_last_field writes float64 + sha;
(6) order fit on a synthetic order-4 series = 4;
(7) the report on a toy OUT (the imported KH / TGV rows + synthetic RK3 / RK4 / ARK4 runs priced from real ledgers,
    exact searches, stability records): md + csv written, eps rows keyed by the Pareto front, ratios present, the
    missing low-q rows and unsearched slots flagged by --final."""
import json
import os
import shutil
import sys
import tempfile
import types

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import foc as F  # noqa: E402
import foc_report as FR  # noqa: E402

H, C, B = F.H, F.C, F.B
MAINX = os.environ.get("S5_EXPERIMENTS", "")
G10 = os.path.join(MAINX, "S5_3d", "g10_fullrun", "run_g10")
PR = os.path.join(MAINX, "S5_3d", "fullT_group_meeting_plots_3d", "run_fullT3d", "prices", "cost_breakeven_3d_like_1d")
OLDRK3 = os.path.join(MAINX, "S5_3d", "fullT_group_meeting_plots_3d", "run_fullT3d", "json", "cells", "rk3")
ok_all = True


def check(name, cond):
    global ok_all
    print("%-78s %s" % (name, "ok" if cond else "FAIL"))
    ok_all = ok_all and bool(cond)


check("(1) no jax after importing foc + foc_report", "jax" not in sys.modules)
check("(1) the plan gives the spec dt", F.Q.check_plan() == [])
tmp = tempfile.mkdtemp(prefix="foc_test_", dir=os.environ.get("FOC_TEST_TMP") or None)
try:
    out = os.path.join(tmp, "out")
    have_g10 = os.path.isdir(G10)
    if have_g10:
        a = types.SimpleNamespace(out=out, g10_out=G10, prev_out=G10)
        rc = F.do_import(a)
        man = C.load(os.path.join(F.jroot(out), "import", "IMPORT.json"))
        n_rows = sum(1 for x in man["items"] if x["rel"].startswith("runs/"))
        n_m = sum(1 for x in man["items"] if x["rel"].startswith("match"))
        n_a = sum(1 for x in man["items"] if x["rel"].startswith("ark3/"))
        check("(2) import rc 0: %d arm rows (3 arms x 15), %d ARK3 searches (x4), %d ARK3 runs" % (n_rows, n_m, n_a),
              rc == 0 and n_rows == 45 and n_m == 180 and n_a >= 80)
        same = all(B.sha(os.path.join(F.jroot(out), x["rel"])) == x["sha256"] == B.sha(x["source"])
                   for x in man["items"][:40])
        check("(2) copies byte-equal to the sources", same)
        rows = F.arm_rows(out, "KHr_64")
        check("(2) arm_rows reads the reused KH rows (24)", len(rows) == 24)
        check("(2) a second import is a no-op", F.do_import(a) == 0 and len(C.load(os.path.join(
            F.jroot(out), "import", "IMPORT.json"))["items"]) == len(man["items"]))
        p0 = os.path.join(F.jroot(out), man["items"][0]["rel"])
        with open(p0, "a") as fh:
            fh.write(" ")
        try:
            F.do_import(a)
            refused = False
        except Exception as ex:                          # noqa: BLE001
            refused = "Refused" in type(ex).__name__
        check("(2) a changed destination is refused (never overwritten)", refused)
        with open(p0, "rb") as fh:
            b_ = fh.read()
        with open(p0, "wb") as fh:
            fh.write(b_[:-1])
    else:
        print("(2) SKIPPED: no laptop copy of job 27911326's OUT at %s" % G10)
    # (3) paths
    p_rk4 = F.cmp_run_path(out, "rk4", "cold", "KHr_64", 1000)
    p_m = F.cmp_match_path(out, "ark4", "warm", "scheme", "g10_plain", "KHr_64", 50)
    rel_rk4 = os.path.relpath(p_rk4, F.jroot(out)).replace("\\", "/")
    rel_m = os.path.relpath(p_m, F.jroot(out)).replace("\\", "/")
    check("(3) RK4 run path %s not under ark3/" % rel_rk4, not rel_rk4.startswith("ark3/"))
    check("(3) ARK4 match path %s not under match*/" % rel_m, not rel_m.startswith("match"))
    check("(3) ARK3 paths = hfa's", F.cmp_run_path(out, "ark3", "warm", "KHr_64", 7) == H.ark3_path(out, "KHr_64", 7, 2000, "warm")
          and F.cmp_match_path(out, "ark3", "cold", "rel_l2", "g10_plain", "KHr_64", 50) == H.match_path(
              out, "g10_plain", "KHr_64", 50, "rel_l2", "cold"))
    check("(3) low-q aid / window args", F.aid_of("g10_plain", "HOT_64") == "g10_plain__T6200" and
          F.aid_of("g10_plain", "KHr_64") == "g10_plain" and F.win_arg("KHr_64") is None and F.win_arg("H1_64") == "3393")
    # (4) ledger checks
    from integrators.baseline import rk4 as R4, rk3 as R3m
    from integrators.tools import ledger3d as LG
    n = 5 * 64 ** 3
    led = LG.Ledger()
    for _ in range(10):
        R4.count_step(led, n)
    r_rk4 = dict(steps=10, ledger=led.totals_by_key(), ledger_by_comp=led.totals_by_comp())
    r_ark4 = dict(steps=10, ledger={"f": 60, "solve_r": 50, "L_apply": 120, "L_form[3d]": 10},
                  counters={"n_f": 60, "n_S_real": 50, "n_L": 120, "n_Lform": 10, "n_steps": 10})
    bad4 = dict(r_ark4, ledger=dict(r_ark4["ledger"], solve_r=30))
    check("(4) ledger check: RK4 ok, ARK4 ok, a 3-solve ARK4 ledger fails",
          F.ledger_check("rk4", r_rk4)["ok"] and F.ledger_check("ark4", r_ark4)["ok"] and
          F.ledger_check("ark4", bad4)["ok"] is False and F.ledger_check("rk3", r_rk4)["ok"] is False)
    # (5) last-field names + save
    case = types.SimpleNamespace(name="KHr_64", spec={"cend": 2000})
    names = set()
    for ex in (dict(arm="g10_plain", arm_id="g10_plain"), dict(arm="g10_net", arm_id="g10_net__w66884ca4"),
               dict(arm="ark3", ark3_variant="cold"), dict(arm="ark3", ark3_variant="warm"),
               dict(arm="ark4", comparator="ark4", variant="cold"), dict(arm="ark4", comparator="ark4", variant="warm"),
               dict(arm="rk4", comparator="rk4", variant="cold"), dict(arm="rk3", comparator="rk3", variant="cold")):
        names.add(F.lf_name({}, ex, case, 50)[0])
    check("(5) 8 distinct last-field names", len(names) == 8)
    import numpy as np
    os.environ[F.LF_ENV] = os.path.join(tmp, "lf")
    F._LAST.update(u=np.arange(10.0).reshape(2, 5), t=1.5, case="KHr_64")
    lf = F.save_last_field(case, 50, {}, dict(arm="rk4", comparator="rk4", variant="cold", window_h_rk3=2000))
    with np.load(lf["path"]) as z:
        zu, zt = z["u"], float(z["t"])
    check("(5) save_last_field: float64 state + t, sha recorded", lf["saved"] and zu.dtype == np.float64 and
          zt == 1.5 and lf["sha256"] == H.sha256_file(lf["path"]))
    F._LAST.clear()
    check("(5) no state -> recorded as not saved", not F.save_last_field(case, 50, {}, {})["saved"])
    del os.environ[F.LF_ENV]
    # (6) order fit
    pairs, fit, nn = FR.order_rows([(d, 3.0 * d ** 4) for d in (0.1, 0.05, 0.04, 0.02)])
    check("(6) fitted order of e = 3 dt^4 is 4 (%.6f); pairs all 4" % fit, abs(fit - 4) < 1e-9 and
          all(abs(p - 4) < 1e-9 for _, _, p in pairs))
    # (7) report on the toy OUT
    if have_g10 and os.path.isdir(PR):
        src = sorted(p for p in os.listdir(os.path.join(F.jroot(out), "ark3", "KHr_64")) if p.endswith(".json"))
        ark = C.load(os.path.join(F.jroot(out), "ark3", "KHr_64", src[-1]))
        old_rk3 = C.load(os.path.join(OLDRK3, "KHr_64_M1.json")) if os.path.isdir(OLDRK3) else None
        rows = F.arm_rows(out, "KHr_64")
        for s_, v_ in (("rk3", "cold"), ("rk4", "cold"), ("ark4", "cold"), ("ark4", "warm")):
            for norm, ek in FR.NORMS:
                for r in rows:
                    e = float(r[ek])
                    Ns = 3000 if s_ in ("rk3", "rk4") else 300
                    for N_, err in ((Ns, 0.9 * e), (Ns - 1, 1.1 * e)):
                        p = F.cmp_run_path(out, s_, v_, "KHr_64", N_)
                        if os.path.exists(p):
                            continue
                        if s_.startswith("ark"):
                            x = dict(ark)
                            x["ledger"] = {k: int(v * 1.5) for k, v in (ark.get("ledger") or {}).items()}
                        else:
                            led = LG.Ledger()
                            for _ in range(N_):
                                (R4 if s_ == "rk4" else R3m).count_step(led, n)
                            x = dict(old_rk3 or ark, ledger=led.totals_by_key(), ledger_by_comp=led.totals_by_comp())
                        x.update(case="KHr_64", N=N_, comparator=s_, variant=v_, completed=True, err_T_rel_l2=err,
                                 err_T_scheme_norm=err, steps=N_, dt=2000 * 1e-3 / N_, job="test",
                                 last_field=dict(saved=True, sha256="0" * 64, path="toy"))
                        x["ledger_check"] = F.ledger_check(s_, x)
                        H.wjson(p, x)
                    m = dict(N_star=Ns, err_N_star=0.9 * e, N_star_minus_1=Ns - 1, err_N_star_minus_1=1.1 * e,
                             verdict="exact: toy", comparator=s_, variant=v_, norm=norm, arm_id=r["arm_id"],
                             case="KHr_64", N_arm=int(r["N"]), probes=[dict(N=Ns), dict(N=Ns - 1)], nmax=8000)
                    H.wjson(F.cmp_match_path(out, s_, v_, norm, r["arm_id"], "KHr_64", r["N"]), m)
        for s_ in ("rk3", "rk4"):
            H.wjson(F.stab_path(out, s_, "KHr_64"), dict(N_star=1500, verdict="exact: toy", dt_lim=1e-3))
        rc = FR.main_report(types.SimpleNamespace(out=out, price_root=PR, old_rk3=OLDRK3, final=True))
        with open(os.path.join(out, "md", "FOURTH_ORDER_CMP.md"), encoding="utf-8") as fh:
            md = fh.read()
        import csv

        def rd(nm):
            with open(os.path.join(out, "csv", nm), encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
        eps = rd("foc_eps.csv")
        kh = [y for y in eps if y["case"] == "KHr_64"]
        rows_csv = rd("foc_rows.csv")
        khr = [x for x in rows_csv if x["case"] == "KHr_64"]
        check("(7) report wrote md + csv; KH: 24 rows, %d eps levels (Pareto front, both norms)" % len(kh),
              rc == 1 and len(khr) == 24 and len(kh) >= 2 and "Cost at equal error" in md)
        check("(7) KH eps rows carry RK4 / ARK4 ratios and ARK3 (reused searches) text",
              all(y.get("rk4_cold_ratio_headline") not in (None, "", "not recorded") for y in kh) and
              all("N*" in y["ark3_cold_text"] for y in kh) and all("N*" in y["ark4_warm_text"] for y in kh))
        check("(7) costs priced for the synthetic RK4 / ARK4 runs (status ok)",
              all(x["rk4_cold_rel_l2_feq_N_star"] not in ("", "not recorded", "None") for x in khr))
        chk_lines = md.split("## Checks")[-1].strip().splitlines()
        kinds = {}
        for ln in chk_lines:
            k_ = " ".join(w for w in ln.split()[1:] if not w.replace(".", "").replace("-", "").replace("e", "").isdigit())[:60]
            kinds.setdefault(ln.split(":")[-1].strip()[:50], ln)
        for k_, ln in list(kinds.items())[:12]:
            print("    check kind: %s" % ln[:160])
        check("(7) --final flags the missing low-q rows, the unsearched TGV slots, the toy ARK4 ledger",
              "HOT_64 g10_plain N 124: MISSING row" in md and "TGVL_64 g10_net__w14ac168d N 80: RK4 rel_l2 not searched" in md
              and "ledger per step != stage count" in md)   # the toy ARK4 ledger is a scaled ARK3 one: must be caught
        check("(7) reused rows not flagged for a missing last field",
              "KHr_64 g10_plain N 50: no last field" not in md)
    else:
        print("(7) SKIPPED: no laptop copy of the rows / the price tables")
finally:
    shutil.rmtree(("\\\\?\\" + os.path.abspath(tmp)) if os.name == "nt" else tmp, ignore_errors=True)  # MAX_PATH
    if os.path.exists(tmp):
        print("WARNING: temporary folder %s not removed" % tmp)
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
