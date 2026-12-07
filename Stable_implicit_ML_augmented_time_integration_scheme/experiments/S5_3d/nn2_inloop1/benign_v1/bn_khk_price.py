"""bn_khk_price.py -- V2 pricing per solve of the six-KH locked HERM runs (job 29901526, RUN = inloop1/khk6_1) with
sweep10's OWN pricer, unchanged: hermlocked/hl_price10i.py (lane decisions 13-15: each raised, unrecorded solve of a
rejected attempt / piece counted as a charged solve with 0 recorded iterations, start shortfall excluded, flagged
cost_is_lower_bound; DRY matcher first) and hermlocked/hl_price10kb.py (ruling 11a fallback: the mean-count convention,
the independent cross-check of sweep10's delivery).  No jax, READ ONLY on the run folders.  Additive: the two pricers
read hl_job10.CASES10 / ARMS10 and hl_job8.CASES8; this file points them at the six new cases IN MEMORY (HERM arm only)
and stages each case's own in-job V2 table (RUN/tables/<case>__main.json, sha-checked copy) as the pricer's inputs.
Layout (HL = RUN/price_hl): HL/runs10 -> RUN/runs (symlink), HL/inputs/khk6/tables/<case>__main.json, then the pricers'
own outputs HL/MATCH_OK.json | MATCH_FAIL.json, HL/price10_ld13/, HL/price10_fallback_kbar/; this file adds
HL/khk_priced/{runs_by_rung.csv, cross_checks.json, envelope_targets.csv, done.json}.
Steps (resumable, each skipped when its output exists): stage -> dry (rc 3 = STOP, no pricing) -> ld13 -> kbar -> post.
    python -B bn_khk_price.py all --run RUN [--hl HL]
Exit: 0 ok; 2 refused (inputs); 3 dry matcher failed; 4 a pricer failed; 6 a cross-check failed."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
HLD = os.path.join(S5, "hermlocked")
for _d in (HLD, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
if SI not in sys.path:
    sys.path.insert(0, SI)
import bn_khk as KK  # noqa: E402  (labels, rungs; pure python at import)

ARM = "herm_lock6"
JOB = "khk6"
TARGETS = (1e-6, 1e-7, 1e-8, 1e-9)
LADDER = tuple(sorted(set(KK.build_config()["khk"]["ref_ladder"]) | {151, 160, 170, 181, 192, 203, 215, 226, 246, 271,
                                                                     320, 640}))


def say(m):
    print("[bn_khk_price %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def wire(cases):
    """the pricers' registries pointed at the new cases (in memory; hl_job8 / hl_job10 unchanged on disk)"""
    import hl_job8 as J8
    import hl_job10 as J10
    for c in list(J10.CASES10):
        J10.CASES10.pop(c)
    for c in cases:
        J10.CASES10[c] = dict(words="Kelvin-Helmholtz, conduction kappa0 %r (six-KH job), 64^3" % dict(KK.new_cases())[c],
                              job=JOB, tables=("%s__main.json" % c,), rungs=LADDER)
        J8.CASES8[c] = J10.CASES10[c]
    J10.ARMS10 = (ARM,)
    return J8, J10


def stage(run, hl, cases):
    os.makedirs(hl, exist_ok=True)
    link = os.path.join(hl, "runs10")
    if not os.path.lexists(link):
        os.symlink(os.path.join(run, "runs"), link)
    rows, ok = [], os.path.isdir(os.path.join(link, ARM))
    for c in cases:
        src = os.path.join(run, "tables", "%s__main.json" % c)
        dst = os.path.join(hl, "inputs", JOB, "tables", "%s__main.json" % c)
        good = os.path.isfile(src) and bool(json.load(open(src)).get("complete"))
        if good and not os.path.isfile(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
        same = good and os.path.isfile(dst) and sha(src) == sha(dst)
        rows.append(dict(case=c, table=src, sha256=sha(src) if good else None, complete=good, copy_identical=same))
        ok = ok and same
    rec = dict(ok=ok, tables=rows, runs10=os.path.realpath(link), utc=time.strftime("%FT%TZ", time.gmtime()),
               tree=os.environ.get("RUN_TREE_COMMIT"), job=os.environ.get("SLURM_JOB_ID"))
    wjson(os.path.join(hl, "khk_priced", "stage.json"), rec)
    say("stage: %s" % ("OK" if ok else "REFUSED %s" % rows))
    return ok


# ------------------------------------------------------------------------------------------------ post (delivery tables)
def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def envelope(pts):
    """the cost-error lower envelope (sweep10 delivery's rule): sorted by error, kept when cheaper than every
    smaller-error point"""
    pts = sorted((e, c) for e, c in pts if e and c and e > 0 and c > 0)
    front, best = [], float("inf")
    for e, c in pts:
        if c < best:
            front.append((e, c))
            best = c
    return front


def at(front, t):
    """cost at error t: log-log between envelope points, flat beyond the largest error, None when not reached"""
    if not front or t < front[0][0]:
        return None
    if t >= front[-1][0]:
        return front[-1][1]
    for (e1, c1), (e2, c2) in zip(front, front[1:]):
        if e1 <= t <= e2:
            s = (math.log(t) - math.log(e1)) / (math.log(e2) - math.log(e1))
            return math.exp(math.log(c1) + s * (math.log(c2) - math.log(c1)))
    return None


def post(hl, cases):
    ld = {(r["case"], int(r["N"])): r for r in csv.DictReader(open(os.path.join(hl, "price10_ld13", "runs10_ld13.csv")))}
    kb = {(r["case"], int(r["N"])): r for r in csv.DictReader(open(os.path.join(hl, "price10_fallback_kbar",
                                                                                "runs10_fallback_kbar.csv")))}
    acc = {k: r for k, r in ld.items() if r["nof_accepted"] == "1"}
    clean = {k: r for k, r in acc.items() if r["n_unrecorded_rejected_solves"] == "0"}
    short = {k: r for k, r in acc.items() if r["n_unrecorded_rejected_solves"] not in ("0", "")}
    c1 = [(k, f(r["C"]), f(kb[k]["C"])) for k, r in clean.items() if k not in kb or f(r["C"]) != f(kb[k]["C"])]
    c2 = [(k, f(r["C_other_convention"]), f(kb[k]["C"])) for k, r in short.items()
          if k not in kb or f(r["C_other_convention"]) != f(kb[k]["C"])]
    ratios = [f(r["C"]) / f(r["C_other_convention"]) for r in clean.values()]
    lo, hi = (min(ratios), max(ratios)) if ratios else (None, None)
    c3 = [(k, f(r["C"]) / f(r["C_other_convention"])) for k, r in short.items()
          if lo is not None and not (lo * 0.99 <= f(r["C"]) / f(r["C_other_convention"]) <= hi * 1.01)]
    allr = [f(r["C"]) / f(r["C_other_convention"]) for r in acc.values()]
    cross = dict(n_accepted=len(acc), n_clean=len(clean), n_short=len(short),
                 check1_exact_headline_vs_kbar_per_solve=dict(ok=not c1, fails=c1[:20]),
                 check2_exact_second_column_vs_kbar_mean_count=dict(ok=not c2, fails=c2[:20]),
                 check3_ratio_band=dict(clean_min=lo, clean_max=hi, band=(lo * 0.99, hi * 1.01) if lo else None,
                                        ok=not c3, outliers=c3, note="record only (decision 15: the band is not a "
                                        "criterion; the spread term c2 sum (k - kbar)^2 explains it)"),
                 ratio_per_solve_over_mean_count=dict(min=min(allr) if allr else None, max=max(allr) if allr else None))
    wjson(os.path.join(hl, "khk_priced", "cross_checks.json"), cross)
    runs = []
    for c in cases:
        for n in LADDER:
            r, k = ld.get((c, n), {}), kb.get((c, n), {})
            done = r.get("nof_accepted") == "1"
            runs.append(dict(case_code=c, kappa0=dict(KK.new_cases())[c], scheme="HERM (locked, lock6 quintic)", N=n,
                             dt=r.get("dt"), completed="yes" if done else "no (piece failed after 4 halvings)",
                             cost_feq=r.get("C") if done else None, cost_rule="wp_report C_v2, every solve at its own "
                             "GMRES count (rule 13 for unrecorded solves)",
                             cost_other_convention_feq=r.get("C_other_convention") if done else None,
                             other_convention="wp_report C_v2_kbar, mean GMRES count",
                             cost_fallback_kbar_crosscheck_feq=k.get("C") if done else None,
                             n_unrecorded_rejected_solves=r.get("n_unrecorded_rejected_solves"),
                             n_unrecorded_start_solves=r.get("n_unrecorded_start_solves"),
                             cost_is_lower_bound=r.get("cost_is_lower_bound"), note=r.get("note"),
                             err_rel_l2=r.get("err_rel_l2"), err_scheme_norm=r.get("err_scheme_norm"),
                             passes_total=r.get("passes_total"), counted_steps=r.get("counted_steps"),
                             steps_fell_back=r.get("steps_fell_back"), section10_ok=r.get("section10_ok"),
                             solves_matched_to_steps=r.get("solves_attributed"),
                             step_costs_sum_equals_cost=r.get("step_sum_equals_run_C"), nof=r.get("nof")))
    with open(os.path.join(hl, "khk_priced", "runs_by_rung.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)
    env = []
    for c in cases:
        for norm in ("err_rel_l2", "err_scheme_norm"):
            fr = envelope([(f(x[norm]), f(x["cost_feq"])) for x in runs if x["case_code"] == c and x["completed"] == "yes"])
            fr2 = envelope([(f(x[norm]), f(x["cost_other_convention_feq"])) for x in runs
                            if x["case_code"] == c and x["completed"] == "yes"])
            for t in TARGETS:
                lb = any(x["cost_is_lower_bound"] == "1" for x in runs if x["case_code"] == c and x["completed"] == "yes"
                         and f(x["cost_feq"]) in [p[1] for p in fr])
                env.append(dict(case_code=c, kappa0=dict(KK.new_cases())[c],
                                norm="relative l2" if norm == "err_rel_l2" else "scheme norm", target=t,
                                cost_herm_feq=at(fr, t), cost_herm_mean_count_feq=at(fr2, t),
                                envelope_holds_a_lower_bound_point=lb,
                                envelope_points=json.dumps([[float("%.6g" % e), float("%.6g" % q)] for e, q in fr])))
    with open(os.path.join(hl, "khk_priced", "envelope_targets.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(env[0].keys()))
        w.writeheader()
        w.writerows(env)
    ok = cross["check1_exact_headline_vs_kbar_per_solve"]["ok"] and cross["check2_exact_second_column_vs_kbar_mean_count"]["ok"]
    say("post: %d accepted (%d complete records, %d lower bound); check1 %s, check2 %s, ratio band %s; per-solve / mean "
        "count %s" % (len(acc), len(clean), len(short), not c1, not c2, (lo, hi), cross["ratio_per_solve_over_mean_count"]))
    return ok, cross


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("all",))
    ap.add_argument("--run", required=True)
    ap.add_argument("--hl", default=None)
    a = ap.parse_args(argv)
    hl = a.hl or os.path.join(a.run, "price_hl")
    cases = [c for c, _k in KK.new_cases()]
    if not stage(a.run, hl, cases):
        return 2
    wire(cases)
    import hl_price10i as P13
    import hl_price10kb as PKB
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()))
    if not os.path.isfile(os.path.join(hl, "MATCH_OK.json")):
        rc = P13.main(["--hl", hl, "--dry"])
        res["dry_rc"] = rc
        if rc:
            say("dry matcher FAILED (%s): no pricing" % os.path.join(hl, "MATCH_FAIL.json"))
            wjson(os.path.join(hl, "khk_priced", "done.json"), dict(res, ok=False))
            return 3
    res["dry"] = json.load(open(os.path.join(hl, "MATCH_OK.json")))
    if not os.path.isfile(os.path.join(hl, "price10_ld13", "done.json")):
        res["ld13_rc"] = P13.main(["--hl", hl])
    res["ld13"] = json.load(open(os.path.join(hl, "price10_ld13", "done.json")))
    if not os.path.isfile(os.path.join(hl, "price10_fallback_kbar", "done.json")):
        res["kbar_rc"] = PKB.main(["--hl", hl])
    res["kbar"] = {k: v for k, v in json.load(open(os.path.join(hl, "price10_fallback_kbar", "done.json"))).items()
                   if k != "runs"}
    if not res["ld13"].get("ok"):
        wjson(os.path.join(hl, "khk_priced", "done.json"), dict(res, ok=False))
        return 4
    ok, cross = post(hl, cases)
    res.update(cross_ok=ok, ok=bool(ok))
    wjson(os.path.join(hl, "khk_priced", "done.json"), res)
    return 0 if ok else 6


if __name__ == "__main__":
    sys.exit(main())
