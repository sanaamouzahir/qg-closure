"""cmp20_job.py -- the conduction-sweep comparator job (cost at fixed target errors, 20 Nov).  No jax in this process:
every run / table is a child process, packed by cs.py's pool with cs9's card check.  Every step writes
OUT/done/<step>.json with 'ok' and the tree commit (RUN_TREE_COMMIT); a step refuses unless the steps before it are ok
AT THE SAME TREE (hl_job.need).  Two submissions, the second only after the first passed (no afterok chains):
  gate      stage20 -> dry20 -> smoke20
  campaign  (gate ok) runs20 -> tables20 -> price20
  stage20  (CPU)  every input pinned by sha256 (references, price tables, wp16 rows, TGC table) and copied into OUT/inputs;
                  the cases' own V2 sample states copied (sha source == copy) into OUT/work/samples (the table step reuses
                  them: no regeneration); TGC: hermLOCKED campaign 7's staged case / reference present (read only);
                  the stored TGC comparator folders present; the champion net sha (the table's net timer)
  dry20    (GPU)  every (group, method, variant) type, 3 steps (wp_cmp.dry: compile + timed rep): finite, per-solve check,
                  the ledger's every charged key priced by the case's table (STOP otherwise), the absolute guard live
                  (observed every step); + the dry ARK table (state c0, 2 tolerances) on TGV kappa0 0.8
  smoke20  (GPU)  the same, 6 steps, in its own folder: the process peaks -> caps (1.8 x the largest; sum <= 0.9 card)
  runs20   (GPU)  plan.json's tasks (rungs, explicit searches, extensions after their rungs), longest first, done markers
  tables20 (GPU)  per case ALONE (cap 0.95): the ARK families at every completed new ARK rung (cmp20_table.py)
  price20  (CPU)  cmp20_price.py: V2 cost per run, envelopes, cost at the targets, PRICE_CHECK (unpriced key = STOP)
    python -B cmp20_job.py gate|campaign|stage20|dry20|smoke20|runs20|tables20|price20 --out OUT"""
import argparse
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
HLD = os.path.join(S5, "hermlocked")
for _d in (HLD, os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "nn2_inloop1", "wp16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import hl_job as J  # noqa: E402  (pure python helpers: say / sha / wjson / rjson / tree / done / need / caps / copy_checked)

PLAN = os.path.join(CODE, "plan.json")
SCR = "/orcd/scratch/orcd/010/sanaamz"
RUN1 = SCR + "/inloop1/cs16/run_1"
WP16 = SCR + "/inloop1/wp16/run_1"
LTJ2 = SCR + "/inloop1/run_1/ladder/stage_pool"
RUN7 = SCR + "/hermlocked3d/run_1"
LTJ1T = ("/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj1t/"
         "json/halves_fullT_vs_ark3_3d")
NET_DIR = SCR + "/inloop1/round2/stage/champ_r5_b8x64/model_zm"
NET_SHA = "6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364"
CAMP = "halves_fullT_vs_ark3_3d"
REF_REL = "json/" + CAMP + "/reference/%s.json"
# pinned 20 Nov (sha256sum on ORCD, read only)
REF_SHA = {"TGVk0p1_64": "20eaae5a5662ffe87e763dca59417125d1c6bbf2b79c92a4a357d17c98bbb565",
           "TGVk0p2_64": "0b2c3d6afbd62dba6e34e76e1818ffe4db826201700894fe5c8f04b11574e526",
           "TGVk0p252_64": "84fe82d677005589ed0e3b5cd1e59dd73bd35bde784ee2234f485356d0a502b0",
           "TGVk0p317_64": "58aebc99599d400ce7c5d753172f602f211894960d7b953361f3d77663ac05a9",
           "TGVk0p4_64": "88fdd3d72d1bda900884e3f748e6e663fd0d9de08e38da0bc8be641f0294ff75",
           "TGVk0p8_64": "5f9f35bc032bb09dacd9ae590ff12d3c2b29a8ec9321e81337d84d65ad4dbd5e",
           "KHk0p0336_64": "046fe5c205f639e47a64734f6dae15206d594b9ef9fa86a552ce7335a2a65b29",
           "KHr_64": "a7374bf527784e6d8d2aa8228a4c8b4fb9c5b59a4365b08e9d3f1ba4e29613a8",
           "TGVL_64": "249ee5ef51ad3f41864a929e03d74731d007533bf34033d246f5148470251d23",
           "TGC_64": "4e12d5ed18502eff224649d24dd5322cb7a1bf257a90f6c9736c67e1511a6b76"}
TABLE_SHA = {"TGVk0p1_64__main.json": "e3f3e1d9ded20c56eed19beb2e212e85193669dab41e453e65fb5f534228d572",
             "TGVk0p2_64__main.json": "3c676bb90ab32d0251b77d7d3d411d92ea8cef31cbf37d734587910783eb7649",
             "TGVk0p252_64__main.json": "ae07a80a1cf1e0239758a383a08e120781719f99d96512ef8f304adb11d0b2bc",
             "TGVk0p317_64__main.json": "dfac3064b1e816057e0b5e3cf540b14489f6026b172befcac193d71159dc004f",
             "TGVk0p4_64__main.json": "218b57ccd07f72c6d75dd27848e946bc0dbee3ceff258a9e4cd6bad6027b68f5",
             "TGVk0p8_64__main.json": "b520308dcf4b7ae8102a50f7c6eef85a0082396c2ee8f59343d660557456910f",
             "KHk0p0336_64__main.json": "3bdd12eb72bbe066250910320e1692ca71322e258c38781eac5f5033701f1635",
             "KHr_64__main.json": "6503b08740027588b8a327f111044b739851504fa4c2799ed92ccafa36256838",
             "KHr_64__rungs.json": "58b82c74b7282e488150cee71a899fe734370c880e7fb9d69878c753347ed44d",
             "TGVL_64__main.json": "e4b353d181bcd900a05f57ee496891475b4e6cfa5d76a768e7a8f737fb40559d",
             "TGVL_64__rungs.json": "efc54f97de0efe1a49a18fee4ece3e2908572dc1f17211c6717c5df403d6e919",
             "agree.json": "f72147963eec70382d1ef3cc81f19ee273d087f3dec6e4524bdf8d03daa4d2b9",
             "TGC_64.json": "90288d4c9f041effc207a34ad8c00904c3d14689bdadc696f55f3d211a9ee0be"}
WP16_RUNS_SHA = "530f8891317fff8fd0ffaa1d9d6ecf1f21f103f3424d75192e3c30095b9c92ab"
# dry / smoke: every (group, method, variant) type at a planned rung
SHORT = (("TGVk0p8_64", "rk3", "cold", 18472), ("TGVk0p8_64", "rk4", "cold", 16642),
         ("TGVk0p8_64", "ark3", "warm", 283), ("TGVk0p8_64", "ark4", "warm", 194),
         ("KHk0p0336_64", "ark3", "warm", 359), ("KHk0p0336_64", "rk4", "cold", 6065),
         ("TGVL_64", "ark3", "warm", 900), ("KHr_64", "ark4", "warm", 60), ("TGC_64", "ark4", "cold", 300))
DRY_TABLE = ("TGVk0p8_64", "ark3:283", "ark4:194")


def P_():
    return J.rjson(PLAN)


def group(case):
    return P_()["cases"][case]["group"]


def case_env(case, base=None):
    """the child's case inputs (reference OUT / WORK, case root); in-run pricing off (priced by price20)"""
    g = group(case)
    e = dict(os.environ if base is None else base)
    for k in ("LTJ_CASE_ROOT", "G10P_PRICE_ROOT", "LTJ_JOB"):
        e.pop(k, None)
    if g == "cs16":
        e.update(LTJ_CASE_ROOT=RUN1 + "/cases", G10P_SRC_OUT=RUN1 + "/ref_out", G10P_SRC_WORK=RUN1 + "/ref_work")
    elif g == "wp16":
        e.update(G10P_SRC_OUT=LTJ2 + "/run_ltj2_out", G10P_SRC_WORK=LTJ2 + "/run_ltj2_work")
    else:
        e.update(LTJ_JOB="1", LTJ_CASE_ROOT=RUN7 + "/cases", G10P_SRC_OUT=RUN7 + "/ref_out",
                 G10P_SRC_WORK=RUN7 + "/ref_work")
    return e


def ref_path(case):
    g = group(case)
    return {"cs16": RUN1 + "/ref_out/", "wp16": LTJ2 + "/run_ltj2_out/", "tgc": RUN7 + "/ref_out/"}[g] + REF_REL % case


def table_src(name):
    if name == "TGC_64.json":
        return RUN7 + "/inputs/v2/TGC_64.json"
    if name.startswith(("KHr_64", "TGVL_64")) or name == "agree.json":
        return WP16 + "/tables/" + name
    return RUN1 + "/tables/" + name


def sample_src(case):
    return (WP16 if group(case) == "wp16" else RUN1) + "/work/samples/" + case


# ------------------------------------------------------------------------------------------------ stage20
def stage20(a):
    res, ok = dict(tree_commit=J.tree(), refs={}, tables=[], samples={}), True
    for c, want in REF_SHA.items():
        p = ref_path(c)
        got = J.sha(p) if os.path.exists(p) else None
        res["refs"][c] = dict(path=p, sha256=got, ok=(got == want))
        ok = ok and got == want
    tdir = os.path.join(a.out, "inputs", "tables")
    for name, want in TABLE_SHA.items():
        log = []
        okc = J.copy_checked(table_src(name), os.path.join(tdir, name), log)
        got = J.sha(os.path.join(tdir, name)) if okc else None
        res["tables"].append(dict(name=name, src=table_src(name), sha256=got, ok=bool(okc and got == want)))
        ok = ok and okc and got == want
    log = []
    okw = J.copy_checked(WP16 + "/report/runs_all.csv", os.path.join(a.out, "inputs", "wp16_runs_all.csv"), log)
    okw = okw and J.sha(os.path.join(a.out, "inputs", "wp16_runs_all.csv")) == WP16_RUNS_SHA
    res["wp16_runs_all"] = dict(ok=okw)
    ok = ok and okw
    for c, v in P_()["cases"].items():
        if v["group"] == "tgc":
            continue
        src = sample_src(c)
        files = sorted(f for f in os.listdir(src) if f.endswith(".npy")) if os.path.isdir(src) else []
        want_n = int(4 * v["W"])
        names_ok = len(files) == 3 and all(f.endswith("_of_%d.npy" % want_n) for f in files)
        cl = []
        for f in files:
            cl.append(J.copy_checked(os.path.join(src, f), os.path.join(a.out, "work", "samples", c, f), log))
        res["samples"][c] = dict(src=src, files=files, n_gen=want_n, ok=bool(names_ok and all(cl)))
        ok = ok and res["samples"][c]["ok"]
    t7 = dict(cases=os.path.isdir(RUN7 + "/cases/TGC_64"), ref_check=(J.rjson(RUN7 + "/done/ref_check.json", {}) or {})
              .get("ok"), stored={s: len(os.listdir(os.path.join(LTJ1T, s, "TGC_64__T29130")))
                                  if os.path.isdir(os.path.join(LTJ1T, s, "TGC_64__T29130")) else 0
                                  for s in ("ark3", "cmp/ark4", "cmp/rk3", "cmp/rk4")})
    t7["ok"] = bool(t7["cases"] and t7["ref_check"] and all(t7["stored"].values()))
    res["tgc"] = t7
    ok = ok and t7["ok"]
    res["net_sha_ok"] = J.sha(os.path.join(NET_DIR, "weights.pkl")) == NET_SHA
    ok = ok and res["net_sha_ok"]
    with open(os.path.join(a.out, "STAGED_SHA256.txt"), "w") as fh:
        for root, _d, fs in os.walk(os.path.join(a.out, "inputs")):
            for f in sorted(fs):
                p = os.path.join(root, f)
                fh.write("%s  %s\n" % (J.sha(p), os.path.relpath(p, a.out)))
        for root, _d, fs in os.walk(os.path.join(a.out, "work", "samples")):
            for f in sorted(fs):
                p = os.path.join(root, f)
                fh.write("%s  %s\n" % (J.sha(p), os.path.relpath(p, a.out)))
    res["ok"] = bool(ok)
    J.wjson(os.path.join(a.out, "done", "stage20.json"), res)
    J.say("stage20 %s: refs %s, tables %s, samples %s, tgc %s, net %s" % (
        "OK" if ok else "STOP", sum(v["ok"] for v in res["refs"].values()), sum(t["ok"] for t in res["tables"]),
        sum(v["ok"] for v in res["samples"].values()), t7, res["net_sha_ok"]))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ dry20 / smoke20
def key_check(out, case, scheme, ledger):
    """every charged key of a dry ledger priced: cs16 / wp16 by the case's table (wp_report.price_other; solves need
    the family -> checked structurally: solve_r / gmres_it_r present and no complex solves); TGC by its V2 table"""
    import wp_report as WR
    g = group(case)
    tdir = os.path.join(out, "inputs", "tables")
    if g == "tgc":
        import cmp20_rcs as SH
        qt = SH.quad_tabs(os.path.join(tdir, "TGC_64.json"))
        _c, miss = SH.priced_q(ledger or {}, qt["ark4" if scheme == "ark4" else scheme])
        return dict(ok=not miss, missing=miss)
    T = {"main": J.rjson(os.path.join(tdir, "%s__main.json" % case))}
    pr, _nnp = WR.price_keys(T)
    _o, miss, nn, _excl = WR.price_other(ledger or {}, pr)
    structural = []
    if scheme in ("ark3", "ark4"):
        if not int((ledger or {}).get("solve_r", 0) or 0):
            structural.append("no solve_r in an ARK ledger")
        if int((ledger or {}).get("solve_c", 0) or 0):
            structural.append("complex solves in an ARK ledger (no ARK complex family)")
    if nn:
        structural.append("net calls in a comparator ledger")
    return dict(ok=not miss and not structural, missing=miss, structural=structural)


def short20(a, sub, steps, need):
    J.need(a.out, *need)
    res, ok, peaks = dict(tree_commit=J.tree(), runs=[]), True, []
    for case, scheme, variant, N in SHORT:
        cmd = [J.PY, "-B", os.path.join(CODE, "cmp20_cmp.py"), "dry", "--plan", PLAN, "--case", case, "--scheme", scheme,
               "--variant", variant, "--N", str(N), "--steps", str(steps), "--out", os.path.join(a.out, sub)]
        e = case_env(case)
        e.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        e["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.30"
        J.say("%s: %s" % (sub, " ".join(cmd)))
        rc = subprocess.call(cmd, env=e, cwd=J.SI)
        d = J.rjson(os.path.join(a.out, sub, "dry", "cmp_%s_%s_%s.json" % (scheme, variant, case)), {}) or {}
        g = J.rjson(os.path.join(a.out, sub, "dry", "guard_%s_%s_%s.json" % (scheme, variant, case)), {}) or {}
        led = ((d.get("reps") or [{}])[-1] or {}).get("ledger") or {}
        kc = key_check(a.out, case, scheme, led) if led else dict(ok=False, missing=["no ledger"])
        pk = ((d.get("peak_memory_process") or {}).get("peak_bytes_in_use"))
        gl = bool(g.get("installed")) and int(g.get("n_obs") or 0) >= 2 * steps
        r = dict(case=case, scheme=scheme, variant=variant, N=N, rc=rc, dry_ok=d.get("ok"), keys=kc, guard=g,
                 guard_live=gl, peak_bytes=pk, wall_per_step_s=d.get("wall_per_step_s"),
                 ok=bool(rc == 0 and d.get("ok") and kc["ok"] and gl))
        ok = ok and r["ok"]
        peaks.append(pk or 0)
        res["runs"].append(r)
    if sub == "dry20":
        c, d3, d4 = DRY_TABLE
        cmd = [J.PY, "-B", os.path.join(CODE, "cmp20_table.py"), "--plan", PLAN, "--case", c, "--", "dry", "--case", c,
               "--out", os.path.join(a.out, sub), "--work", os.path.join(a.out, "work"), "--dts", d3, d4, "--tag", "dry"]
        e = case_env(c)
        e.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.45")
        rc = subprocess.call(cmd, env=e, cwd=J.SI)
        T = J.rjson(os.path.join(a.out, sub, "tables", "%s__dry.json" % c), {}) or {}
        fams = sorted(((T.get("summary") or {}).get("fams") or {}).keys())
        want = ["ark3_r@N%s" % d3.split(":")[1], "ark4_r@N%s" % d4.split(":")[1]]
        res["table"] = dict(rc=rc, fams=fams, want=want, ok=(rc == 0 and all(w in fams for w in want)))
        ok = ok and res["table"]["ok"]
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(os.path.join(a.out, "done", "%s.json" % sub), res)
    J.say("%s %s: peak %s; failed %s" % (sub, "OK" if ok else "STOP", res["peak_bytes"],
                                       [(r["case"], r["scheme"], r["keys"], r["guard_live"]) for r in res["runs"]
                                        if not r["ok"]] + ([res["table"]] if not res.get("table", {"ok": 1})["ok"] else [])))
    return 0 if ok else 3


def dry20(a):
    return short20(a, "dry20", 3, ("stage20",))


def smoke20(a):
    return short20(a, "smoke20", 6, ("stage20", "dry20"))


# ------------------------------------------------------------------------------------------------ runs20 / tables20
def tasks20(out):
    import cs
    P = P_()
    T = []
    for t in P["tasks"]:
        d = os.path.join(out, "cmp", "%s__%s" % (t["scheme"], t["variant"]), t["case"])
        cmd = [J.PY, "-B", os.path.join(CODE, "cmp20_cmp.py"), "run", "--plan", PLAN, "--task", t["id"], "--out", out]
        env = {k: v for k, v in case_env(t["case"]).items() if os.environ.get(k) != v}
        for k in ("LTJ_CASE_ROOT", "LTJ_JOB"):
            if k in os.environ and k not in case_env(t["case"]):
                raise SystemExit("cmp20_job: %s set in the job env; the child would inherit it" % k)
        T.append(cs.Task(t["id"], cmd, env, "solver", t.get("deps", ()), float(t["est_wall_s"]),
                         done=lambda d=d, i=t["id"]: (J.rjson(os.path.join(d, "%s.end.json" % i), {}) or {})
                         .get("rc") == 0))
    return T


def runs20(a):
    J.need(a.out, "stage20", "dry20", "smoke20")
    import cs
    import cs9  # noqa: F401  (packing check + OOM-aware retries installed on cs)
    card = cs9.card_mib()
    mf, nproc = J.caps(J.done(a.out, "smoke20").get("peak_bytes"), card)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    J.say("caps from the smoke20 peak: mf %.3f x card %.0f MiB, %d processes" % (mf, card, nproc))
    T = tasks20(a.out)
    rc = cs.run_dag(a.out, T, nproc, "comparators, %d tasks" % len(T))
    J.wjson(os.path.join(a.out, "done", "runs20.json"), dict(tree_commit=J.tree(), ok=True, rc=rc, n=len(T)))
    return rc


def completed_new(out, case, scheme):
    Ns = set()
    base = os.path.join(out, "cmp")
    for sv in os.listdir(base) if os.path.isdir(base) else []:
        if not sv.startswith(scheme + "__"):
            continue
        d = os.path.join(base, sv, case)
        for f in os.listdir(d) if os.path.isdir(d) else []:
            if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit() and \
                    (J.rjson(os.path.join(d, f), {}) or {}).get("completed"):
                Ns.add(int(f[1:-5]))
    return sorted(Ns)


def tables20(a):
    J.need(a.out, "stage20", "dry20", "smoke20")
    import cs
    import cs9  # noqa: F401
    os.environ["CS_MF_TABLE"] = "0.95"
    T, want = [], {}
    for c, v in P_()["cases"].items():
        if v["group"] == "tgc":
            continue
        dts = []
        for s in ("ark3", "ark4"):
            Ns = completed_new(a.out, c, s)
            if Ns:
                dts.append("%s:%s" % (s, ",".join(str(n) for n in Ns)))
        if not dts:
            continue
        want[c] = dts
        tj = os.path.join(a.out, "tables", "%s__cmp20.json" % c)
        cmd = [J.PY, "-B", os.path.join(CODE, "cmp20_table.py"), "--plan", PLAN, "--case", c, "--", "table", "--case", c,
               "--out", a.out, "--work", os.path.join(a.out, "work"), "--dts"] + dts + ["--tag", "cmp20"]
        env = {k: v2 for k, v2 in case_env(c).items() if os.environ.get(k) != v2}
        T.append(cs.Task("table20_%s" % c, cmd, env, "table", (), 1.0,
                         done=lambda tj=tj: bool((J.rjson(tj, {}) or {}).get("complete"))))
    rc = cs.run_dag(a.out, T, 1, "ARK price tables (alone), %d cases" % len(T))
    ok = all((J.rjson(os.path.join(a.out, "tables", "%s__cmp20.json" % c), {}) or {}).get("complete") for c in want)
    J.wjson(os.path.join(a.out, "done", "tables20.json"), dict(tree_commit=J.tree(), ok=ok, rc=rc, dts=want))
    return 0 if ok else 3


def price20(a):
    cmd = [J.PY, "-B", os.path.join(CODE, "cmp20_price.py"), "--out", a.out, "--plan", PLAN,
           "--wp16-runs", os.path.join(a.out, "inputs", "wp16_runs_all.csv"), "--tgc-root", LTJ1T]
    rc = subprocess.call(cmd, cwd=J.SI)
    J.wjson(os.path.join(a.out, "done", "price20.json"), dict(tree_commit=J.tree(), ok=(rc == 0), rc=rc))
    return rc


def gate(a):
    for name, fn in (("stage20", stage20), ("dry20", dry20), ("smoke20", smoke20)):
        dn = J.done(a.out, name) or {}
        if dn.get("ok") and dn.get("tree_commit") == J.tree():
            J.say("%s: done at this tree (resumed)" % name)
            continue
        rc = fn(a)
        if rc:
            J.say("%s rc %s: STOP (no later step started)" % (name, rc))
            return rc
    J.say("gate OK: stage20, dry20, smoke20 passed")
    return 0


def campaign(a):
    J.need(a.out, "stage20", "dry20", "smoke20")
    rc_runs = runs20(a)
    J.say("runs20 rc %s: tables for every completed new ARK rung" % rc_runs)
    rc_t = tables20(a)
    if rc_t:
        J.say("tables20 rc %s: STOP (no pricing)" % rc_t)
        return rc_t
    rc_p = price20(a)
    return max(rc_runs, rc_p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gate", "campaign", "stage20", "dry20", "smoke20", "runs20", "tables20", "price20"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    return {"gate": gate, "campaign": campaign, "stage20": stage20, "dry20": dry20, "smoke20": smoke20,
            "runs20": runs20, "tables20": tables20, "price20": price20}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
