"""test_pp.py -- laptop unit tests of the 2-D price-table job (no jax, no GPU, json / csv only), on REAL artefacts:
the HERM campaign records (Downloads/herm_campaign_records_20261214), the comparator RUN's json (a laptop copy of
paa_job2_run_3), the 22 Dec report CSVs, and a real alone-timed 2-D V2 table of the same 256 x 512 x 5 grid (Lecoanet
uniform density LKHc1em2_256__main.json: hermes families only; the ARK families in the pricing test are COPIES of its
hermes_r fits, renamed -- a mechanism test of the pricing path, never a price).
One test per call (laptop rule):  python -I test_pp.py <name>      names: plan alone herm_ledger ark_ledger price check
                                                                           reprice lint
Env: S5_CODE_ROOT (a checkout of the tree), PP_HERM, PP_PAA, PP_REPORTS, PP_LKTABLE (defaults below)."""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
os.environ.setdefault("S5_CODE_ROOT", os.path.dirname(os.path.dirname(S5)))
sys.path.insert(0, HERE)
DL = "C:/Users/mouza/Downloads"
HERM = os.environ.get("PP_HERM", DL + "/herm_campaign_records_20261214")
PAA = os.environ.get("PP_PAA", "")
REPORTS = os.environ.get("PP_REPORTS", DL + "/comparator_vs_HERM_20261222")
LKT = os.environ.get("PP_LKTABLE", DL + "/lecoanet_kh2d_sweep256_20261206/sweep_256_1/tables/LKHc1em2_256__main.json")
OK = []


def check(name, cond, info=""):
    OK.append((name, bool(cond)))
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, info), flush=True)


def t_plan():
    import pp_table as T
    want = {"C0": ("campaign_2d_2", [0, 1, 2, 3], 8.0), "C1": ("campaign_2d_5", [0, 1, 2, 3], 4.0),
            "C2": ("campaign_2d_5", [0, 1, 2], 4.0), "C3": ("campaign_2d_5", [0, 1, 2], 4.0),
            "V1": ("campaign_2d_5", [0, 1, 2], 4.0), "C4": ("campaign_2d_6", [0, 1, 2], 4.0),
            "C5": ("campaign_2d_6", [0, 1, 2], 4.0)}
    rows = T.job2_rows()
    check("plan: JOB2 has the 7 2-D cases", sorted(r[1] for r in rows) == sorted(want), [r[:2] for r in rows])
    for c, (camp, rungs, tc) in want.items():
        p = T.case_plan(HERM, c, rows)
        nonstate = [w for w in p["why"] if "state" not in w]
        check("plan %s: campaign / rungs / compare time" % c, (p["campaign"], [r["rung"] for r in p["rungs"]],
                                                               p["t_compare"]) == (camp, rungs, tc))
        check("plan %s: dt_check + N x dt = 8 + HERM n_steps: no refusal" % c, not nonstate, nonstate)
        check("plan %s: 4 families per rung" % c, len(p["families"]) == 4 * len(rungs))
        check("plan %s: laptop records hold no npy -> refused on states (the job's machine check)" % c,
              any("states" in w for w in p["why"]))
        Ns = [r["N"] for r in p["rungs"]]
        check("plan %s: N = 20880 29760 41680 (57840)" % c, Ns == [20880, 29760, 41680, 57840][:len(rungs)], Ns)
        check("plan %s: ref h N = 8 / ref_h dt" % c, p["ref"]["N"] == int(round(8.0 / p["ref"]["dt"])), p["ref"])
    check("plan: sname rule", T.sname(0.0) == "state_t0.npy" and T.sname(2.0) == "state_t2.npy" and T.sname(3.5) ==
          "state_t3p5.npy")


def t_alone():
    import pp_table as T
    rows = [["0", "GPU-a"], ["1", "GPU-b"]]
    check("alone: one card listed -> that card", T.my_uuids([["0", "GPU-x"]], "3") == ["GPU-x"])
    check("alone: CUDA_VISIBLE_DEVICES index picks its card", T.my_uuids(rows, "1") == ["GPU-b"])
    check("alone: CUDA_VISIBLE_DEVICES uuid picks its card", T.my_uuids(rows, "GPU-a") == ["GPU-a"])
    check("alone: unmatched index -> unreadable (None)", T.my_uuids(rows, "5") is None)
    check("alone: no visible-devices variable -> every card (conservative)", T.my_uuids(rows, None) == ["GPU-a", "GPU-b"])
    check("alone: empty card ok", T.alone_ok([]))
    check("alone: other process not ok", not T.alone_ok([(123, "500")]))
    check("alone: only me ok at the end", T.alone_ok([(77, "900")], 77) and not T.alone_ok([(77, "9"), (78, "9")], 77))
    check("alone: unreadable not ok", not T.alone_ok(None))


def _rep(case):
    import csv
    import pp_reprice as RP
    return list(csv.DictReader(open(os.path.join(REPORTS, RP.REPORT[case] + ".csv"), newline="")))


def t_herm_ledger():
    import pp_price as PP
    n = 0
    for case, runs in PP.HERM_RUNS.items():
        rep = _rep(case)
        for camp, r in runs:
            d = os.path.join(HERM, camp, "runs", case, "rung%d" % r)
            for row in [x for x in rep if x["scheme"] == "HERM" and x["exit_rule"] == "ON" and x["rung"] == str(r)]:
                t = float(row["save_t"])
                tot, st, info = PP.herm_ledger(d, t)
                got = {k: sum(v for kk, v in tot.items() if kk.split("|", 1)[1] == k) for k in
                       ("f", "f_fd", "solve_r", "solve_c", "gmres_it_r", "gmres_it_c")}
                exp = {k: int(float(row[k])) for k in got}
                check("herm_ledger %s rung %d t %g == report counters" % (case, r, t), got == exp, (got, exp) if got != exp
                      else "")
                check("herm_ledger %s rung %d t %g: start keys only from ramps (%d ramps)" % (case, r, t, info["ramps"]),
                      all(k.startswith("start|") for k in st) and info["ramps"] == int(row["ramps"]))
                n += 1
    check("herm_ledger: rows checked", n >= 40, n)


def t_ark_ledger():
    import pp_price as PP
    import pp_reprice as RP
    if not PAA:
        check("ark_ledger: PP_PAA set (laptop copy of paa_job2_run_3 json)", False)
        return
    n = 0
    for case in RP.REPORT:
        for x in _rep(case):
            if x["scheme"] not in ("ARK3", "ARK4") or x["status"] != "finished" or not x.get("save_t"):
                continue
            led, end = PP.ark_ledger(os.path.join(PAA, "runs", case, "%s_rung%s" % (x["scheme"].lower(), x["rung"])))
            if not end or end.get("status") != "ok" or abs(float(x["save_t"]) - end["t_reached"]) > 1e-9:
                continue
            fs, ss = RP.ARK_STAGES[x["scheme"].lower()]
            check("ark_ledger %s %s rung %s: f == report f and == stages x steps" % (case, x["scheme"], x["rung"]),
                  led["f"] == int(float(x["f"])) == fs * end["k"] and led["solve_r"] == ss * end["k"],
                  (led["f"], x["f"], end["k"]))
            n += 1
    check("ark_ledger: finished runs checked", n >= 10, n)


def _tables(tmp, case="C4", ark=True):
    """a test tables folder: the REAL LKHc1em2_256 table filed under `case`; ARK families = renamed hermes_r copies"""
    T = json.load(open(LKT))
    if ark:
        for st in T["per_state"]:
            for fk in list(st["fams"]):
                if fk.startswith("hermes_r@N"):
                    for meth in ("ark3_r", "ark4_r"):
                        for N in (20880, 29760, 41680, 57840):
                            st["fams"]["%s@N%d" % (meth, N)] = copy.deepcopy(st["fams"][fk])
        for fk in list(T["summary"]["fams"]):
            if fk.startswith("hermes_r@N1280"):
                for meth in ("ark3_r", "ark4_r"):
                    for N in (20880, 29760, 41680, 57840):
                        T["summary"]["fams"]["%s@N%d" % (meth, N)] = copy.deepcopy(T["summary"]["fams"][fk])
    os.makedirs(os.path.join(tmp, "tables"), exist_ok=True)
    json.dump(T, open(os.path.join(tmp, "tables", "%s__main.json" % case), "w"))
    json.dump({case: {}}, open(os.path.join(tmp, "tables", "agree.json"), "w"))
    return T


def t_price():
    import pp_price as PP
    tmp = tempfile.mkdtemp()
    try:
        _tables(tmp)
        d = os.path.join(HERM, "campaign_2d_6", "runs", "C4", "rung0")
        tot, st, _i = PP.herm_ledger(d, 4.0)
        c = PP.price_herm(tmp, "C4", 20880, tot, st)
        check("price HERM C4 rung0 t4 on a real 2-D table: every key priced", c["C"] and not c["missing"] and c["C"] > 0,
              c)
        f = sum(v for k, v in tot.items() if k.endswith("|f")) - sum(v for k, v in st.items() if k.endswith("|f"))
        check("price HERM: cost > f count (solves cost more than nothing)", c["C"] > f, (c["C"], f))
        check("price HERM: start ramp priced apart, > 0", c["start_f"] and c["start_f"] > 0, c["start_f"])
        check("price: slab keys set (n 3276800)", PP.slab_keys()["n"] == 3276800, PP.slab_keys())
        import wp_report as WR
        check("price: fdnorm alias + norm bookkeeping of the slab", WR.ALIAS.get("fdnorm[n=3276800]") == "norm[n=3276800]"
              and "norm[n=3276800]" in WR.BOOKKEEPING)
        led = {"L_form[3d]": 15254, "axpy[n=3276800]": 411858, "f": 61016, "L_apply": 122032, "vop[n=3276800]": 15254,
               "solve_r": 45762, "solve_setup_r": 15254, "gmres_it_r": 183048, "vcycle_r": 137289, "warm_resid_r": 45759}
        a = PP.price_ark(tmp, "C4", "ark3", 41680, led)
        check("price ARK3 (real C4 rung2 ledger; COPIED fits): priced, no missing", a.get("C_v2_kbar") and not
              a.get("missing"), {k: a.get(k) for k in ("C_v2_kbar", "missing", "flags", "solve_pricing")})
        check("price ARK3: warm -> the joint fit of ark3_r at its own N", a["fits"]["r"]["fam"] == "ark3_r" and
              a["fits"]["r"]["mode"] == "joint" and a["fits"]["r"]["N_fit"] == 41680, a["fits"])
        b = PP.price_ark(tmp, "C4", "ark4", 99999, led)
        check("price ARK4 at an unmeasured N: flagged nearest fit (never silent)", "nearest" in (b.get("flags") or ""),
              b.get("flags"))
        tmp2 = tempfile.mkdtemp()
        _tables(tmp2, ark=False)
        z = PP.price_ark(tmp2, "C4", "ark3", 41680, led)
        check("price ARK3 without an ARK family: reported missing, no cost", "fit:ark3_r" in (z.get("missing") or "")
              and z.get("C_v2") is None, z.get("missing"))
        shutil.rmtree(tmp2)
    finally:
        shutil.rmtree(tmp)


def t_check():
    import pp_table as T
    pl = T.case_plan(HERM, "C4")
    Tb = json.load(open(LKT))
    why = T.check_table(Tb, pl)
    check("check: a table without the planned families is refused", any("family" in w for w in why), why[:3])
    check("check: the timing-spread, alone and card checks run", any("alone" in w for w in why), why[-3:])
    check("check: dry / incomplete table refused", T.check_table(dict(complete=True, dry=True), pl) ==
          ["no complete main table"])


def t_reprice():
    import pp_reprice as RP
    import pp_table as T
    if not PAA:
        check("reprice: PP_PAA set", False)
        return
    tmp = tempfile.mkdtemp()
    try:
        _tables(tmp)
        pl = T.case_plan(HERM, "C4")
        json.dump(dict(cases={"C4": pl}), open(os.path.join(tmp, "plan.json"), "w"))
        os.makedirs(os.path.join(tmp, "checks"))
        json.dump(dict(ok=True, cases={"C4": dict(ok=True, sha256="test")}), open(os.path.join(tmp, "checks", "check.json"),
                                                                                    "w"))
        out = os.path.join(tmp, "out")
        rc = RP.main(["--tables", tmp, "--herm", HERM, "--paa", PAA, "--reports", REPORTS, "--out", out, "--cases", "C4"])
        check("reprice C4 (test table): rc 0, consistency all pass", rc == 0, rc)
        md = open(os.path.join(out, "PRICED_SUMMARY.md"), encoding="utf-8").read()
        check("reprice: summary + rows + pairs written", "## C4" in md and os.path.exists(
            os.path.join(out, RP.REPORT["C4"] + "_priced.csv")) and os.path.exists(os.path.join(out, RP.REPORT["C4"] +
                                                                                                 "_pairs.csv")))
        import csv
        rows = list(csv.DictReader(open(os.path.join(out, RP.REPORT["C4"] + "_priced.csv"))))
        h = [r for r in rows if r["scheme"] == "HERM"]
        check("reprice: 3 HERM rungs x 2 saves priced", len(h) == 6 and all(float(r["priced_f"]) > 0 for r in h), len(h))
    finally:
        shutil.rmtree(tmp)


def t_lint():
    s = open(os.path.join(HERE, "pp_job.slurm")).read()
    sub = open(os.path.join(HERE, "submit_pp.sh")).read()
    ex = "node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205," \
         "node3505,node3512,node2433"
    check("lint: mit_normal_gpu only", "#SBATCH -p mit_normal_gpu" in s and "preemptable" not in s)
    check("lint: the 15-node exclude exactly", "#SBATCH --exclude=%s\n" % ex in s)
    check("lint: job name Step probe", '#SBATCH -J "Step probe"' in s)
    check("lint: one L40S", "#SBATCH --gres=gpu:l40s:1" in s)
    code = "\n".join(ln for ln in (s + "\n" + sub).splitlines() if not ln.lstrip().startswith("# "))
    check("lint: no requeue / afterok / dependency in directives or commands", "--requeue" not in code and
          "scontrol requeue" not in code and "afterok" not in code and "--dependency" not in code)
    check("lint: --export without commas", all("," not in ln.split("--export", 1)[1].split()[0]
                                                for ln in sub.splitlines() if "--export" in ln))
    check("lint: --time set, below the partition max", "#SBATCH --time=01:45:00" in s)
    check("lint: no CR bytes", all(b"\r" not in open(os.path.join(HERE, f), "rb").read() for f in os.listdir(HERE)
                                  if os.path.isfile(os.path.join(HERE, f))))
    check("lint: alone checked before every table", s.count("pp_table.py alone") >= 2)


TESTS = dict(plan=t_plan, alone=t_alone, herm_ledger=t_herm_ledger, ark_ledger=t_ark_ledger, price=t_price,
             check=t_check, reprice=t_reprice, lint=t_lint)

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in TESTS:
        raise SystemExit("usage: python -I test_pp.py <%s>" % "|".join(TESTS))
    TESTS[sys.argv[1]]()
    bad = [n for n, ok in OK if not ok]
    print("%s: %d/%d pass%s" % (sys.argv[1], len(OK) - len(bad), len(OK), (" FAIL: %s" % bad) if bad else ""))
    sys.exit(1 if bad else 0)
