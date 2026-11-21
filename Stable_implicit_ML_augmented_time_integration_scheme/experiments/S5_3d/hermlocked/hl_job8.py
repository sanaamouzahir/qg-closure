"""hl_job8.py -- item 7 of experiments/spec/PLOT_RECORDS_NEEDED_20261119.md (Sanaa agreed, 19 Nov): the LOCKED rule
(lock6: exit rule + start_tol 3e-10 + exact estimate recorded; quintic predictor) for HERM and HERMES on
  KHr_64       Kelvin-Helmholtz, kappa0 0.003 (the net's training conduction; work-precision job's case)
  TGVk0p1_64   Taylor-Green, kappa0 0.1 (the conduction sweep's case; outside the net's training range)
at N = 130, 260, 520, 1040 (factor 2) x arms herm_lock6 / hermes_lock6 = 16 runs, same records as ruling 7 (Section 9
tables, steps.csv with per-step costs priced per step from each step's own ledger = item 6).  TGV kappa0 0.05 is in
campaign7 already.
ONE GPU job, its own folder HL8 (never the ruling-7 run folder), steps gated in-process, each writing HL8/done/<step>.json:
  stage8   (1) the SAME lock: every scheme / solver / record file of this tree has the sha recorded for the ruling-7
               run (RUN7/CODE_SHA256_hl.txt) -- any difference = STOP;
           (2) per case: its own V2 table(s) copied sha-checked (KHr_64: wp16 main + rungs + agree.json; TGVk0p1_64:
               cs16 main), its own reference record (pinned sha) and every file it lists sha-checked, its own measured
               net price = feq_measured + norm[n] + axpy[n] of its own table (the wp_report2 / cs16 headline rule),
               the table's net = the champion (weights sha);
           (3) per case: the published HERM / HERMES costs (C_measured_nn) of its own job recomputed by this job's
               pricer from the stored run folders (every completed row) -- any difference > 1e-9 relative = STOP;
           (4) the champion net's sha
  dry8     the 4 short runs (2 cases x 2 arms, N 130, 3 steps): nof rc accepted, every charged key priced, the Section 10
           record checks, the measured peaks (caps = 1.8 x the largest, cs16's rule)
  runs8    the 16 runs (longest first, packed by cs.run_dag with cs9's card check)
  price8   the Section 9 tables of every run priced by its case's price (hl_records_v2/), the Section 10 checks per run,
           report/runs8.csv
Pricing: both cases by the work-precision report's own code (hl_v2price.WPPrice = wp_report.price_run + wp_report2's net
rule).  TGVk0p1_64's job (cs16) wrote no agree.json: its report priced with no agreement record (cs.py / wp_report read
it with default {}), so the per-rung or nearest-measured-dt fit -- WPPriceCS mirrors exactly that, and stage8 (3) proves
it on the published rows.  KHr_64's WP ladder is 20 x 2^k: N 130 / 260 / 520 / 1040 are priced with the nearest measured
dt's fit (wp_report.choose_fit's own rule, flagged 'nearest' in the fit record).
    python -B hl_job8.py all  --hl HL8 --run1 RUN1 --run7 RUN7      (the job: stage8 -> dry8 -> runs8 -> price8)
    python -B hl_job8.py run  --case C --N n --arm A --out-root O [--max-steps k]   (one run; child process)"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hl_job as J  # noqa: E402

S5 = J.S5
SCR = "/orcd/scratch/orcd/010/sanaamz"
WP16 = SCR + "/inloop1/wp16/run_1"
LTJ2 = SCR + "/inloop1/run_1/ladder/stage_pool"
CS16 = SCR + "/inloop1/cs16/run_1"
NET_DIR = SCR + "/inloop1/round2/stage/champ_r5_b8x64/model_zm"
NET_SHA = "6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364"
POOL_LTJ2 = "/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2"
RUNGS8 = (130, 260, 520, 1040)
ARMS8 = ("herm_lock6", "hermes_lock6")
DRY_N8 = 130
CASES8 = {
    "KHr_64": dict(words="trained conduction Kelvin-Helmholtz, kappa0 0.003 (KHr), 64^3 (the work-precision job's case)",
                   job="wp16", tables=("KHr_64__main.json", "KHr_64__rungs.json", "agree.json"), src=WP16,
                   reference=LTJ2 + "/run_ltj2_out/json/" + J.CAMP + "/reference/KHr_64.json",
                   reference_sha256="a7374bf527784e6d8d2aa8228a4c8b4fb9c5b59a4365b08e9d3f1ba4e29613a8",
                   published=WP16 + "/report_wp_report2/runs_all.csv", net_price_expected=0.2902),
    "TGVk0p1_64": dict(words="conduction Taylor-Green, kappa0 0.1 (the conduction sweep's case, outside the net's training "
                             "range), 64^3", job="cs16", tables=("TGVk0p1_64__main.json",), src=CS16,
                       reference=CS16 + "/ref_out/json/" + J.CAMP + "/reference/TGVk0p1_64.json",
                       reference_sha256="20eaae5a5662ffe87e763dca59417125d1c6bbf2b79c92a4a357d17c98bbb565",
                       published=CS16 + "/report/runs_all.csv", net_price_expected=None)}
NET_PRICE_TOL = 5e-4          # KHr_64: the coordinator's 0.2902 (rounded) against the table's own sum
# the files that make the lock: identical bytes to the ruling-7 run's recorded sha (RUN7/CODE_SHA256_hl.txt)
LOCK_FILES = ("integrators/scheme/hermlocked.py", "integrators/scheme/hermlocked_rec.py", "integrators/scheme/rhem3.py",
              "integrators/scheme/rhem2.py", "integrators/scheme/rhem4.py", "integrators/scheme/rhem5.py",
              "integrators/scheme/march3.py", "integrators/tools/ledger3d.py", "integrators/tools/cost3d.py",
              "integrators/rhs/jaxfluids_heat.py", "experiments/S5_3d/nn2_netonoff/code/nof.py",
              "experiments/S5_3d/nn2_netonoff/code/nof_core.py", "experiments/S5_3d/nn2_lock2/code/nzm.py",
              "experiments/S5_3d/nn2_inloop1/code/il_gen.py", "experiments/S5_3d/nn2_inloop1/code/il_gen_nocap.py",
              "experiments/S5_3d/nn2_inloop1/code/il_net.py", "experiments/S5_3d/nn2_inloop1/wp16/wp_solver.py",
              "experiments/S5_3d/nn2_inloop1/wp16/wp_report.py", "experiments/S5_3d/nn2_inloop1/wp16/wp_report2.py",
              "experiments/S5_3d/nn2_inloop1/wp16/wp_solvek.py", "experiments/S5_3d/nn2_inloop1/cs16/cs_solver.py",
              "experiments/S5_3d/nn2_inloop1/cs16/cs_wire.py", "experiments/S5_3d/nn2_inloop1/cs16/cs_case.py",
              "experiments/S5_3d/nn2_inloop1/cs16/cs.py", "experiments/S5_3d/nn2_inloop1/cs16/cs9.py",
              "experiments/S5_3d/hermlocked/hl_driver.py", "experiments/S5_3d/hermlocked/hl_tables.py",
              "experiments/S5_3d/hermlocked/hl_v2price.py", "experiments/S5_3d/hermlocked/section9.py",
              "experiments/S5_3d/hermlocked/hl_job7.py")


def plan_rows8(out_root):
    """2 cases x 4 rungs x 2 arms = 16 rows"""
    import hl_driver as D
    return [dict(case=c, rung=n, arm=arm, output_folder=D.run_folder("<out_root>", arm, c, n).replace(os.sep, "/"),
                 condition="always (item 7, 19 Nov)", source="item 7 rung (N 130 x 2^k)")
            for c in CASES8 for arm in ARMS8 for n in RUNGS8]


# ------------------------------------------------------------------------------------------------ pricing
def inputs_dir(hl, case):
    return os.path.join(hl, "inputs", CASES8[case]["job"])


def wp_price_cls():
    import hl_v2price as V

    class WPPriceCS(V.WPPrice):
        """WPPrice on a job folder that may hold no agree.json (cs16): agreement record {} (cs.py / wp_report's own
        default for a missing file); everything else = WPPrice"""

        def __init__(self, wp_out, case):
            ag = os.path.join(wp_out, "tables", "agree.json")
            if os.path.exists(ag):
                V.WPPrice.__init__(self, wp_out, case)
                return
            wp = os.path.join(S5, "nn2_inloop1", "wp16")
            if wp not in sys.path:
                sys.path.insert(0, wp)
            import wp_report as WR
            self.WR, self.case, self.wp_out = WR, case, wp_out
            self.T = WR.load_tables(wp_out, case)
            if "main" not in self.T:
                raise V.MissingPrice("no main WP table for %s under %s" % (case, wp_out))
            self.fits = WR.fam_fits(self.T)
            self.ag = {}
            self.pr, self.nnp = WR.price_keys(self.T)
            self.net_price = self.nnp["measured"] + self.pr[V.NORM_N] + self.pr[V.AXPY_N]
            self.N, self.solves = None, None
    return WPPriceCS


def price8(hl_or_dir, case, N=None, run_dir=None, wp_out=None):
    """the case's own price (WP pricer on its own staged tables; wp_out overrides the folder, e.g. for tests)"""
    return wp_price_cls()(wp_out or inputs_dir(hl_or_dir, case), case).bind(N or 1, run_dir)


def reproduce8(hl, case, wp_out=None, published=None):
    """the case's published HERM / HERMES costs (C_measured_nn, completed rows of its own job) recomputed"""
    pub = published or CASES8[case]["published"]
    rows = [r for r in csv.DictReader(open(pub, newline="", encoding="utf-8"))
            if r["case"] == case and r["arm"] in ("HERM", "HERMES") and str(r.get("source", "")).startswith("new")
            and r.get("C_measured_nn") not in ("", None)]
    out, ok = [], bool(rows)
    for r in rows:
        d = r["dir"]
        rw = J.rjson(os.path.join(d, "row.json"), {}) or {}
        st = (rw.get("ledger_by_comp") or {}).get("start") or {}
        try:
            c = price8(hl, case, int(r["N"]), d, wp_out=wp_out).run_cost(rw.get("ledger") or {}, st)
        except Exception as ex:                                     # noqa: BLE001  recorded
            c = "%s: %s" % (type(ex).__name__, ex)
        w = float(r["C_measured_nn"])
        eq = isinstance(c, float) and abs(c - w) <= 1e-9 * max(1.0, abs(w))
        ok = ok and eq
        out.append(dict(arm=r["arm"], N=int(r["N"]), published=w, recomputed=c, equal=eq))
    return dict(ok=ok, n=len(out), rows=out, source=pub)


# ------------------------------------------------------------------------------------------------ stage8
def lock_same(run7, root):
    """(ok, rows): every LOCK_FILES sha of this tree == the ruling-7 run's recorded sha"""
    rec = {}
    for ln in open(os.path.join(run7, "CODE_SHA256_hl.txt")):
        p = ln.split()
        if len(p) == 2:
            rec[p[1].lstrip("*")] = p[0]
    rows, ok = [], True
    for f in LOCK_FILES:
        mine = J.sha(os.path.join(root, *f.split("/")))
        same = rec.get(f) is not None and mine == rec[f]
        ok = ok and same
        rows.append(dict(file=f, sha256=mine, run7=rec.get(f), same=same))
    return ok, rows


def ref_check(case):
    c = CASES8[case]
    rr = J.rjson(c["reference"], {}) or {}
    bad = []
    for grp in ("files_read_sha256", "files_written_sha256"):
        for k, v in (rr.get(grp) or {}).items():
            p = v["path"]
            if p.startswith(POOL_LTJ2):
                p = LTJ2 + "/run_ltj2_work" + p[len(POOL_LTJ2):]
            if p.startswith("/orcd/pool/") or not os.path.exists(p) or J.sha(p) != v["sha256"]:
                bad.append((grp, k, p))
    n = sum(len(rr.get(g) or {}) for g in ("files_read_sha256", "files_written_sha256"))
    s = J.sha(c["reference"]) if os.path.exists(c["reference"]) else None
    return dict(ok=bool(rr.get("complete") and s == c["reference_sha256"] and not bad and n), reference=c["reference"],
                sha256=s, n_files=n, bad=bad[:10])


def stage8(a):
    import hl_v2price as V
    res = dict(tree_commit=J.tree())
    ok_lock, rows = lock_same(a.run7, J.SI)
    res["lock"] = dict(ok=ok_lock, run7=a.run7, files=rows)
    ok = ok_lock
    res["cases"] = {}
    for case, c in CASES8.items():
        log, ok_t = [], True
        for f in c["tables"]:
            src = os.path.join(c["src"], "tables", f)
            ok_t = J.copy_checked(src, os.path.join(inputs_dir(a.hl, case), "tables", f), log) and ok_t \
                if os.path.exists(src) else False
        T = J.rjson(os.path.join(inputs_dir(a.hl, case), "tables", c["tables"][0]), {}) or {}
        net_ok = ((T.get("nn_net") or {}).get("weights_sha256") == NET_SHA and bool(T.get("complete")))
        price, parts = (V.net_price_of(os.path.join(inputs_dir(a.hl, case), "tables", c["tables"][0])) if ok_t
                        else (None, None))
        exp_ok = c["net_price_expected"] is None or (price is not None and abs(price - c["net_price_expected"]) <=
                                                     NET_PRICE_TOL)
        ref = ref_check(case)
        rep = reproduce8(a.hl, case) if (ok_t and net_ok) else dict(ok=False, why="tables / net not ok")
        cr = dict(tables=log, tables_ok=ok_t, table_net_is_champion=net_ok, net_price=price, net_price_parts=parts,
                  net_price_expected=c["net_price_expected"], net_price_ok=bool(price and exp_ok), reference=ref,
                  reproduced=rep)
        cr["ok"] = bool(ok_t and net_ok and cr["net_price_ok"] and ref["ok"] and rep["ok"])
        res["cases"][case] = cr
        ok = ok and cr["ok"]
        with open(os.path.join(a.hl, "STAGED_SHA256.txt"), "a") as fh:
            for x in log:
                if x.get("ok") and x.get("sha256"):
                    fh.write("%s  %s\n" % (x["sha256"], os.path.relpath(x["dst"], a.hl)))
    res["net_sha_ok"] = J.sha(os.path.join(NET_DIR, "weights.pkl")) == NET_SHA
    res["ok"] = bool(ok and res["net_sha_ok"])
    J.wjson(os.path.join(a.hl, "done", "stage8.json"), res)
    J.say("stage8 %s: lock %s; %s; net sha %s" % (
        "OK" if res["ok"] else "STOP", ok_lock, ["%s price %s ref %s reproduced %s/%s" % (
            k, v["net_price"], v["reference"]["ok"], v["reproduced"].get("ok"), v["reproduced"].get("n"))
            for k, v in res["cases"].items()], res["net_sha_ok"]))
    return 0 if res["ok"] else 3


# ------------------------------------------------------------------------------------------------ child env / one run
def case_env8(hl, run1, case, who, tag):
    if case == "KHr_64":
        e = dict(os.environ, G10P_SRC_OUT=LTJ2 + "/run_ltj2_out", G10P_SRC_WORK=LTJ2 + "/run_ltj2_work")
        e.pop("LTJ_CASE_ROOT", None)
    else:
        e = dict(os.environ, LTJ_CASE_ROOT=os.path.join(run1, "cases"), G10P_SRC_OUT=os.path.join(run1, "ref_out"),
                 G10P_SRC_WORK=os.path.join(run1, "ref_work"))
    e.pop("G10P_PRICE_ROOT", None)                          # in-run pricing OFF (as ruling 7): priced by price8
    e.update(IL_REC_OFF="1", HL_PRICE_TABLE=os.path.join(inputs_dir(hl, case), "tables", CASES8[case]["tables"][0]))
    if who == "HERMES":
        e.update(N2D3_NET=NET_DIR, N2D3_NET_SHA256=NET_SHA, N2D3_V3_NET_STOP_READS="D",
                 IL_DATA_ROOT=os.path.join(hl, "il_data8", tag))
    return e


def run_one(a):
    """one run on the lock: KHr_64 through hl_driver.run (wp_solver, as TGVL_64); TGVk0p1_64 through cs_solver (the
    sweep's own wiring, as hl_driver.identity_who) with the arm's flag set + the lock's declared overrides"""
    import hl_driver as D
    for c, v in CASES8.items():
        D.CASES7.setdefault(c, dict(words=v["words"], new=False))
    a.preset = getattr(a, "preset", None) or D.PRESET
    a.flags = None
    if a.case == "KHr_64":
        return D.run(a)
    if a.case != "TGVk0p1_64":
        raise D.Refused("item 7 cases are %s (got %r)" % (sorted(CASES8), a.case))
    D.check_preset(a.preset)
    flags = D.flags_of(a.arm)
    who = D.who_of(a.arm)
    d = D.run_folder(a.out_root, a.arm, a.case, a.N) + ("_smoke" if a.max_steps else "")
    hd = os.path.join(d, "hl_records")
    if os.path.exists(os.path.join(hd, "runs.csv")):
        raise D.Refused("%s already holds records: nothing is overwritten" % hd)
    os.makedirs(d, exist_ok=True)
    D.write_plan(os.path.join(d, "plan_run.csv"), [r for r in plan_rows8(a.out_root) if r["rung"] == int(a.N) and
                                                   r["arm"] == a.arm and r["case"] == a.case] or
                 [dict(case=a.case, rung=int(a.N), arm=a.arm, output_folder=d, condition="not in the plan table",
                       source="command line")])
    from integrators.scheme import hermlocked as HL
    from integrators.scheme import hermlocked_rec as HR
    D.code_paths()
    if who == "HERMES":
        for d_ in (os.path.join(S5, "nn2_inloop1", "code"), os.path.join(S5, "nn2_lock2", "code")):
            if d_ not in sys.path:
                sys.path.insert(1, d_)
        import il_gen_nocap  # noqa: F401
    import cs_solver
    import nof_core as K
    built = []
    HL.patch_nof_core(K, flags, allow_net=(who == "HERMES"))
    D.declare_lock_overrides(K, flags)
    b1 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *aa, **kw):
        sch = b1(orig, cls, R3m, *aa, **kw)
        HR.install(sch, maxit=D._maxit())
        built.append(sch)
        return sch
    K.build_scheme_class = build_scheme_class
    sub_ = "IL2" if who == "HERMES" else "plain"
    rc = cs_solver.main([who, "run", "--case", a.case, "--N", str(int(a.N)), "--arm", sub_, "--out",
                         os.path.join(a.out_root, a.arm), "--no-save", "--no-eps"] +
                        (["--max-steps", str(int(a.max_steps))] if a.max_steps else []))
    if built:
        D.write_records(built[-1], d, hd, flags, a, None, {}, rc)
    return rc


def child(hl, run1, case, arm, N, root, max_steps=None):
    import hl_driver as D
    cmd = [J.PY, "-B", os.path.join(CODE, "hl_job8.py"), "run", "--case", case, "--N", str(N), "--arm", arm,
           "--out-root", root] + (["--max-steps", str(max_steps)] if max_steps else [])
    tag = "%s_%s_N%04d%s" % (case, arm, N, "_smoke" if max_steps else "")
    return cmd, case_env8(hl, run1, case, D.who_of(arm), tag)


# ------------------------------------------------------------------------------------------------ per-step costs
STEP_COST_COLS = ("run", "step", "t", "outcome", "C_step", "C_accepted_attempt", "C_rejected_attempts",
                  "C_fallback_pieces", "C_other", "net_calls", "C_net")


def step_costs(rd, P, run):
    """item 6 (PLOT_RECORDS_NEEDED_20261119 A.2) -> (rows, attribution): every counted step priced from ITS OWN records
    by the case's price with EVERY solve priced by its own GMRES count (the run's headline rule: per-solve k from
    solves_k.csv, a + b k + c2 k^2 + w nA_r0), so the price is linear and the steps sum to the run's cost exactly
    (start excluded, as the headline).  The run-phase solves of solves_k.csv (in call order) are attributed to the
    step's components in execution order -- the full attempts, then the fallback pieces -- by each component's own
    ledger solve count per family, and every attribution is VERIFIED: per component and family, sum k == gmres_it -
    warm_resid and sum nA_r0 == warm_resid of its ledger, and every run-phase solve is used exactly once (any
    difference: attribution not ok = failed run).  Columns: C_step = accepted full attempt + rejected attempts +
    fallback pieces + C_other (the step's remaining non-solve work), net_calls, C_net = net calls x the measured net
    price (inside C_step).  (dry8 job 29721644: the Section 9 steps.csv has no cost column.)"""
    import hl_v2price as V
    import hl_tables as T
    if P.solves is None:
        return [], dict(ok=False, why="no checked solves_k.csv bound: per-solve pricing impossible", n_solves=None)
    q = {g: sorted((r for r in P.solves if r["phase"] != "start" and r["g"] == g), key=lambda r: int(r["i"]))
         for g in ("r", "c")}
    pos = {"r": 0, "c": 0}
    bad = []

    def take(led, where):
        f = V.flat(led)
        seg = []
        for g in ("r", "c"):
            n = int(f.get("solve_" + g, 0) or 0)
            part = q[g][pos[g]:pos[g] + n]
            pos[g] += n
            want_k = int(f.get("gmres_it_" + g, 0) or 0) - int(f.get("warm_resid_" + g, 0) or 0)
            if len(part) != n or sum(r["k"] for r in part) != want_k or                     sum(r["nA_r0"] for r in part) != int(f.get("warm_resid_" + g, 0) or 0):
                bad.append((where, g, n, len(part), sum(r["k"] for r in part), want_k))
            seg += part
        return seg

    def price(led, seg):
        return P._price(led, None, seg) if led else 0.0
    rows = []
    for st in rd.steps:
        atts = st["atts"] or []
        comps = []
        for x, a_ in enumerate(atts):
            kind = "acc" if (st["outcome"] == "full" and x == len(atts) - 1) else "rej"
            comps.append((kind, a_["ledger"], take(a_["ledger"], (st["step"], "attempt %d" % x))))
        for p in st["pieces"]:
            comps.append(("pcs", p["ledger"], take(p["ledger"], (st["step"], "piece %s" % p.get("id")))))
        rest = dict(st["ledger"])
        for _k, led, _seg in comps:
            rest = T._sub(rest, led)
        fr = V.flat(rest)
        if any(int(fr.get(k, 0) or 0) for k in ("solve_r", "solve_c", "gmres_it_r", "gmres_it_c")):
            bad.append((st["step"], "remainder holds solves", {k: fr.get(k) for k in ("solve_r", "solve_c")}))
        seg_all = [r for _k, _l, sg in comps for r in sg]
        c = price(st["ledger"], seg_all)
        ca = sum(price(led, sg) for k, led, sg in comps if k == "acc")
        cr = sum(price(led, sg) for k, led, sg in comps if k == "rej")
        cp = sum(price(led, sg) for k, led, sg in comps if k == "pcs")
        n = V.split_nn(st["ledger"])[1]
        rows.append(dict(run=run, step=st["step"], t=st.get("t"), outcome=st["outcome"], C_step=c, C_accepted_attempt=ca,
                         C_rejected_attempts=cr, C_fallback_pieces=cp, C_other=c - ca - cr - cp, net_calls=n,
                         C_net=n * P.net_price))
    left = {g: len(q[g]) - pos[g] for g in q}
    if any(left.values()):
        bad.append(("run", "run-phase solves not attributed to any step", left))
    return rows, dict(ok=not bad, bad=bad[:10], n_solves={g: len(q[g]) for g in q})


def write_step_costs(folder, rows):
    import hl_tables as T
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "step_costs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(STEP_COST_COLS)
        for r in rows:
            w.writerow([T._f(r.get(k)) for k in STEP_COST_COLS])


# ------------------------------------------------------------------------------------------------ checks
def checks_of(hl, case, arm, N, d, rc, short):
    """nof rc accepted, every key priced, the Section 10 record checks (hl_job7.section10_7), the run's price"""
    import hl_driver as D
    import hl_tables as T
    import hl_job7 as J7
    from integrators.scheme import hermlocked as HL
    row = J.rjson(os.path.join(d, "row.json"), {}) or {}
    na, why = J.nof_accept(d, rc)
    recj = J.rjson(os.path.join(d, "hl_records", "hl_rec.json"))
    s10, C, miss, runs_row = {}, None, None, None
    try:
        P = price8(hl, case, N, d)
        miss = P.missing(row.get("ledger") or {})
    except Exception as ex:                                     # noqa: BLE001  recorded
        P, miss = None, ["%s: %s" % (type(ex).__name__, ex)]
    if recj and P is not None:
        rd = T.RecData(recj["rec"])
        meta = dict(recj["meta"], counted_steps=len(rd.steps)) if short else recj["meta"]    # full: N - 3 (as price7)
        tabs = T.build(rd, meta, P)
        T.write(os.path.join(d, "hl_records_v2"), tabs, extra_json=dict(priced="item 7 price (WP pricer, case's own "
                                                                                "tables + measured net price)"))
        s10 = J7.section10_7(tabs["checks"], tabs["runs"][0], tabs["steps"], HL.FLAGSETS[D.ARMS7[arm][1]])
        if short:
            s10["steps_equal_max_steps"] = len(rd.steps) == J.SMOKE_STEPS
        C = tabs["runs"][0]["C"]
        s10["C_priced"] = C is not None and math.isfinite(C)
        sc, att = step_costs(rd, P, meta["run"])
        write_step_costs(os.path.join(d, "hl_records_v2"), sc)
        s10["per_step_costs_priced"] = len(sc) == len(rd.steps) and all(
            r["C_step"] is not None and math.isfinite(r["C_step"]) and r["C_step"] > 0 for r in sc)
        s10["step_solves_attributed"] = bool(att["ok"])
        ssum = sum(r["C_step"] for r in sc)
        s10["step_costs_sum_to_run_C"] = (C is not None and abs(ssum - C) <= 1e-9 * max(1.0, abs(C)))
        with open(os.path.join(d, "hl_records_v2", "step_costs_check.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(attribution=att, sum_C_step=ssum, run_C=C, rule="|sum C_step - C| <= 1e-9 C"), fh, indent=1,
                      default=str)
        runs_row = tabs["runs"][0]
    pm = (row.get("peak_memory") or {}).get("peak_bytes_in_use")
    r = dict(case=case, arm=arm, N=N, rc=rc, nof=why, missing=miss, C=C, peak_bytes=pm, section10=s10, run=d,
             failed=[k for k, v in s10.items() if not v])
    r["ok"] = bool(na and recj and not miss and s10 and all(s10.values()) and (pm or not short))
    return r, runs_row


# ------------------------------------------------------------------------------------------------ the job steps
def dry8(a):
    J.need(a.hl, "stage8")
    res, ok, peaks = dict(tree_commit=J.tree(), runs=[]), True, []
    root = os.path.join(a.hl, "dry8")
    import hl_driver as D
    for case in CASES8:
        for arm in ARMS8:
            cmd, e = child(a.hl, a.run1, case, arm, DRY_N8, root, J.SMOKE_STEPS)
            e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            J.say("dry8: %s" % " ".join(cmd))
            rc = subprocess.call(cmd, env=e, cwd=J.SI)
            r, _ = checks_of(a.hl, case, arm, DRY_N8, D.run_folder(root, arm, case, DRY_N8) + "_smoke", rc, True)
            ok = ok and r["ok"]
            peaks.append(r["peak_bytes"] or 0)
            res["runs"].append(r)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(os.path.join(a.hl, "done", "dry8.json"), res)
    J.say("dry8 %s: peak %s; %s" % ("OK" if ok else "STOP", res["peak_bytes"],
                                    [(r["case"], r["arm"], r["failed"], r["missing"]) for r in res["runs"] if not r["ok"]]))
    return 0 if ok else 3


def runs8(a):
    J.need(a.hl, "stage8", "dry8")
    import cs
    import cs9  # noqa: F401  (packing check + OOM-aware retries installed on cs)
    import hl_driver as D
    card = cs9.card_mib()
    mf, nproc = J.caps(J.done(a.hl, "dry8").get("peak_bytes"), card)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    cs.say("caps from the dry8 peak: mf %.3f x card %.0f MiB, %d processes" % (mf, card, nproc))
    root = os.path.join(a.hl, "runs8")
    tasks = []
    for r in plan_rows8(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        cmd, env = child(a.hl, a.run1, r["case"], r["arm"], r["rung"], root)
        # only the task's own settings (cs.run_dag merges them over os.environ); hl8_gpu.slurm unsets G10P_PRICE_ROOT
        # and LTJ_CASE_ROOT, so the removals of case_env8 hold in the pool too
        env = {k: v for k, v in env.items() if os.environ.get(k) != v}
        tasks.append(cs.Task("r8_%s_%s_N%04d" % (r["case"], r["arm"], r["rung"]), cmd, env, "solver", (),
                             float(r["rung"]) * (2.0 if D.who_of(r["arm"]) == "HERMES" else 1.0),
                             done=lambda d=d: os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and
                             J.nof_accept(d, None)[0]))
    return cs.run_dag(a.hl, tasks, nproc, "item 7, %d runs" % len(tasks))


def price8_step(a):
    import section9 as S9
    import hl_tables as T
    import hl_driver as D
    root = os.path.join(a.hl, "runs8")
    res, rows, ok = dict(tree_commit=J.tree(), runs=[]), [], True
    for r in plan_rows8(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
        x, rr = checks_of(a.hl, r["case"], r["arm"], r["rung"], d, sm.get("rc"), False)
        ok = ok and x["ok"]
        res["runs"].append(x)
        if rr:
            rows.append(dict(rr, arm=r["arm"]))
    os.makedirs(os.path.join(a.hl, "report"), exist_ok=True)
    with open(os.path.join(a.hl, "report", "runs8.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(("arm",) + S9.names(S9.RUNS))
        for r in rows:
            w.writerow([r.get("arm")] + [T._f(r.get(c)) for c in S9.names(S9.RUNS)])
    res.update(ok=ok, n=len(rows))
    J.wjson(os.path.join(a.hl, "done", "price8.json"), res)
    J.say("price8 %s: %d runs; failed %s" % ("OK" if ok else "STOP", len(rows),
                                             [(x["case"], x["arm"], x["N"], x["failed"], x["missing"])
                                              for x in res["runs"] if not x["ok"]]))
    return 0 if ok else 3


def all_steps(a):
    for name, fn in (("stage8", stage8), ("dry8", dry8), ("runs8", runs8), ("price8", price8_step)):
        if name in ("stage8", "dry8") and (J.done(a.hl, name) or {}).get("ok") and \
                J.done(a.hl, name).get("tree_commit") == J.tree():
            J.say("%s: done at this tree (resumed)" % name)
            continue
        rc = fn(a)
        if rc:
            J.say("%s rc %s: STOP (no later step started)" % (name, rc))
            return rc
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("all", "stage8", "dry8", "runs8", "price8"):
        p = sp.add_parser(n)
        p.add_argument("--hl", required=True)
        p.add_argument("--run1", default=CS16)
        p.add_argument("--run7", default=SCR + "/hermlocked3d/run_1")
    r = sp.add_parser("run")
    r.add_argument("--case", required=True, choices=tuple(CASES8))
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--arm", required=True, choices=ARMS8)
    r.add_argument("--out-root", required=True)
    r.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        import hl_driver as D
        try:
            return run_one(a)
        except D.Refused as ex:
            print("[hl_job8] REFUSED: %s" % ex, flush=True)
            return 2
    os.makedirs(os.path.join(a.hl, "done"), exist_ok=True)
    return {"all": all_steps, "stage8": stage8, "dry8": dry8, "runs8": runs8, "price8": price8_step}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
