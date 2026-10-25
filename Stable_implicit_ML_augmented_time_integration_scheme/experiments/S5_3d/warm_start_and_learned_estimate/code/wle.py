"""wle.py -- campaign 'warm start and learned estimate' (3-D lane, 25 Oct 2026; plan: scratchpad PLAN_3D_CAMPAIGN2_*.md).

Goal: a cheaper three-step scheme at the SAME accuracy on the six 64^3 cases, by removing work per step:
  arm 'base'      the production three-step scheme (1-D data-lane rules, Picard, exact estimate) = job 26560873's rows;
  arm 'warm'      + warm-started shifted solves (warm_start 'on'; job 26648374: -13..59 % Krylov, same actions/error);
  arm 'warm_n3'   + the learned estimate (est 'ml', a 9-scalar MLP replaces the estimate's E^-1 action; one exact check
                  every 32 estimates, as the scheme's est_check).
One change per arm, each on top of the previous one.  RK3 at h_RK3 is the comparator (wall per h_RK3 on the same node).

    python -B wle.py rk3   --out OUT --case C
    python -B wle.py data  --out OUT --case C --M m           production march (warm on) recording the 9 estimate features
    python -B wle.py train --out OUT                           N3 on train cases, val case; a-priori on every case
    python -B wle.py arm   --out OUT --case C --M m --arm base|warm|warm_n3 [--repeats 3]
    python -B wle.py plots --out OUT ; table --out OUT ; paths --out OUT

Split (the 22 Oct whole-case design, kept): train KHr_64, SLABprm_64, H1_64; validation HOT_64; test Q1a_64, TGVL_64 (the
estimator never sees them before the in-loop test).
Output tree (type first, one folder per arm): OUT/json/{rk3_comparator,estimate_data,<arm>/cells}/..., OUT/models/
learned_estimate/, OUT/json/learned_estimate/{training,a_priori}.json, OUT/png/<arm>/, OUT/png/learned_estimate_a_priori/,
OUT/md/tables/RESULTS.md, OUT/md/captions/<folder>.md.
"""
import argparse
import contextlib
import glob
import json
import math
import os
import sys
import time
import traceback

DETFLAG = "--xla_gpu_deterministic_ops=true"
assert "jax" not in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
ROOT = os.path.dirname(os.path.dirname(S5))
for _d in (ROOT, os.path.join(S5, "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import s5_run as S5R  # noqa: E402  (e31ctx before jax)

CAMPAIGN = "warm_start_and_learned_estimate_20261025"
ARMS = ("base", "warm", "warm_n3")
ARM_FOLDER = {"base": "three_step_scheme_production", "warm": "warm_started_solves",
              "warm_n3": "warm_started_solves_and_learned_estimate"}
ARM_WORDS = {"base": "three-step scheme (production)", "warm": "+ warm-started shifted solves",
             "warm_n3": "+ warm-started solves + learned estimate"}
ARM_OPTS = {"base": {}, "warm": {"warm_start": "on"}, "warm_n3": {"warm_start": "on", "est": "ml"}}
NET = "learned_estimate"
SPLIT = {"KHr_64": "train", "SLABprm_64": "train", "H1_64": "train", "HOT_64": "val", "Q1a_64": "test", "TGVL_64": "test"}
CASE_WORDS = {"KHr_64": "Kelvin–Helmholtz", "SLABprm_64": "slab with pressure", "H1_64": "strong heater",
              "HOT_64": "hot conduction bump", "Q1a_64": "weak heater", "TGVL_64": "Taylor–Green"}
DATA_RUNGS = {"TGVL_64": [2.5, 5, 10], "KHr_64": [2.5, 5, 10], "SLABprm_64": [2.5, 5, 10],
              "H1_64": [28.25, 56.5, 113, 226], "Q1a_64": [16.75, 33.5, 67, 134], "HOT_64": [50, 100, 200, 400]}
PROD_RUNGS = {c: list(S5R.CASES[c]["M"]) for c in SPLIT}                 # the S5 rungs of job 26560873
STRETCH = {"TGVL_64": 20, "KHr_64": 20, "SLABprm_64": 20, "H1_64": 226, "Q1a_64": 134, "HOT_64": 400}
SPLIT.update(json.loads(os.environ.get("WLE_WIRING_SPLIT", "{}")))      # laptop 16^3 wiring only (never set in the job)
PROD_RUNGS.update({c: list(S5R.CASES[c]["M"]) for c in SPLIT if c not in PROD_RUNGS})
ACC_TOL = 1.05                                                            # "same accuracy": error at T <= 1.05 x base


def say(msg):
    print("[wle %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def P(*a):
    return os.path.join(*a)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    S5R.write_json_atomic(p, obj)
    say("saved %s" % p)


def num(M):
    M = float(M)
    return int(M) if M.is_integer() else M


def mtag(M):
    return ("%g" % float(M)).replace(".", "p")


def fields_of(case):
    from ml3d.fields3d import Fields
    if not hasattr(case, "_fields"):
        case._fields = Fields.from_context(case.cx, case.prob.w)
    return case._fields


# ------------------------------------------------------------------------------------------------ rk3
def rk3(a):
    final = P(a.out, "json", "rk3_comparator", "%s.json" % a.case)
    if os.path.exists(final):
        say("rk3 %s: SKIP (finished)" % a.case)
        return 0
    try:
        case = S5R.Case(a.case)
        cend = int(round(float(case.spec["cend"])))
        err_all = case.err
        # only the error at T: RK3 passes EVERY reference point (one file read + norm each: 6 min for 200 points on the
        # Kelvin-Helmholtz window, job 26819493; the heaters' 904 / 1600 points would hit the stage timeout)
        case.err = lambda c, u: err_all(c, u) if int(round(c)) == cend else None
        row = S5R.cell(case, "rk3", 1, 3)
        row["errors_note"] = "error evaluated at T only (c = %d)" % cend
        row["wall_per_h_unit_s"] = row["wall_s"] / float(case.spec["cend"]) if row.get("wall_s") else None
    except Exception as ex:                                  # noqa: BLE001
        row = {"case": a.case, "status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
               "traceback": traceback.format_exc()[-4000:]}
    row.update(campaign=CAMPAIGN, job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
    bad = str(row.get("status", "")).startswith("error")
    wjson(final.replace(".json", ".error.json") if bad else final, row)
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------------ data (estimate features)
class FeatureSink(list):
    """the scheme's `record` list (accepted formula steps; rolled back with del rec[n0:] on a failed step): each record
    is reduced AT ONCE to the 9 estimate features, the exact estimate and the bound (no field is kept)"""

    def __init__(self, fields, ewom):
        list.__init__(self)
        self.fields, self.ewom = fields, ewom

    def append(self, r):
        import numpy as np
        from ml3d import features3d as F
        f, eb, es = F.est_features(r["alpha"], float(r["h"]), r["kappa"], self.fields.dx, self.fields.w, ewom=self.ewom)
        f = [float(v) for v in np.asarray(f)]
        e_sharp = float(r["e_sharp"])
        list.append(self, {"t": float(r["t"]), "h": float(r["h"]), "feats": f, "e_sharp": e_sharp,
                           "e_bound": float(r["e_bound"]), "npass": r.get("npass"),
                           "y": (math.log10(e_sharp) - f[0]) if e_sharp > 0 else None})


def data(a):
    M = num(a.M)
    final = P(a.out, "json", "estimate_data", "%s_M%s.json" % (a.case, mtag(M)))
    if os.path.exists(final):
        say("data %s M=%s: SKIP (finished)" % (a.case, M))
        return 0
    row = {"case": a.case, "M": M, "split": SPLIT[a.case], "campaign": CAMPAIGN, "job": os.environ.get("SLURM_JOB_ID")}
    try:
        from integrators.scheme import rhem3 as R3, march3 as M3
        case = S5R.Case(a.case, refs=False)
        nint, dt, Meff = S5R.rung(case, M, 3)
        o, start = S5R.scheme_rules(case)
        o.update(warm_start="on")
        sink = FeatureSink(fields_of(case), R3.HEM3["EWom"][0])
        sch = R3.RHEM3(case.prob, fields=fields_of(case), record=sink, **o)
        say("DATA %s M=%s (dt = %.4g h_RK3, Nt = %d, window %g h_RK3): production rules + warm start, recording the "
            "estimate features of every accepted step (split %s)" % (a.case, M, Meff, nint, case.spec["cend"],
                                                                       SPLIT[a.case]))
        t1 = time.perf_counter()
        res = M3.march(sch, case.u0, case.t0, dt, case.t0 + nint * dt, start=start,
                       on_step=lambda S, r, u: case.prob.take(), on_start=lambda S, r: case.prob.take(),
                       on_fail=lambda ex, info: case.prob.take())
        S5R._block(res["u"])
        row.update(status=res["status"], wall_s=time.perf_counter() - t1, M_effective=Meff, dt=dt, Nt=nint,
                   halvings=len(res["halvings"]), nsubfb=int(sch.cnt.d.get("n_subfb", 0)), rows=list(sink),
                   n_rows=len(sink))
        say("data %s M=%s: %s, %d estimate rows, wall %.1f s" % (a.case, M, res["status"], len(sink), row["wall_s"]))
    except Exception as ex:                                  # noqa: BLE001
        row.update(status="error:%s" % type(ex).__name__, error=str(ex)[:2000], traceback=traceback.format_exc()[-6000:])
        say("data %s M=%s: ERROR %s" % (a.case, M, row["error"][:300]))
    bad = str(row.get("status", "")).startswith("error")
    wjson(final.replace(".json", ".error.json") if bad else final, row)
    return 1 if bad else 0


def load_rows(out, role=None):
    """[(case, M, row)] of every estimate row, optionally of one split"""
    out_ = []
    for p in sorted(glob.glob(P(out, "json", "estimate_data", "*.json"))):
        if p.endswith(".error.json"):
            continue
        d = json.load(open(p))
        if role is not None and d["split"] != role:
            continue
        for r in d.get("rows", []):
            if r.get("y") is not None and all(math.isfinite(v) for v in r["feats"]) and math.isfinite(r["y"]):
                out_.append((d["case"], d["M"], r))
    return out_


def train(a):
    import numpy as np
    from ml3d import models3d as M3D, fit3d as FIT
    tj = P(a.out, "json", NET, "training.json")
    if os.path.exists(tj):
        say("train: SKIP (finished)")
        return 0
    tr, va = load_rows(a.out, "train"), load_rows(a.out, "val")
    if not va and os.environ.get("WLE_WIRING_SPLIT"):
        va = tr                                              # laptop wiring: one case only
    if not tr or not va:
        raise SystemExit("train: empty train (%d) or val (%d) set" % (len(tr), len(va)))
    X = np.array([r["feats"] for _, _, r in tr], np.float64)
    Y = np.array([[r["y"]] for _, _, r in tr], np.float64)
    Xv = np.array([r["feats"] for _, _, r in va], np.float64)
    Yv = np.array([[r["y"]] for _, _, r in va], np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    net = M3D.build("N3", seed=0, name=NET)
    d = P(a.out, "models", NET)
    os.makedirs(d, exist_ok=True)
    st, man = FIT.resume_setup(d, resume=True)
    if man is None or not man.get("complete"):
        G = [(((X - mu) / sd).astype(np.float32), None, Y.astype(np.float32), np.ones(len(X), np.float32))]
        Gv = [(((Xv - mu) / sd).astype(np.float32), None, Yv.astype(np.float32), np.ones(len(Xv), np.float32))]
        info = FIT.fit(net, G, Gv, epochs=int(a.epochs), lr=2e-3, wd=1e-6, batch=64, patience=80, schedule="step3",
                       seed=0, log=sys.stdout, device="auto", state_path=st, resume=True,
                       config_extra={"campaign": CAMPAIGN, "n_train": len(X)})
        from ml3d import features3d as F
        M3D.save_net(d, net, dict(kind="N3", arch="mlp", cin=int(X.shape[1]), cout=1, features=F.N3_FEATURES,
                                  mu=mu.tolist(), sd=sd.tolist(), macs=net.meta["macs"], target="log10(e_sharp/e_bound)",
                                  n_train=len(X), n_val=len(Xv), best_val=info["best_val"], best_epoch=info["best_epoch"],
                                  history=info["history"], campaign=CAMPAIGN, complete=True))
        hist = info["history"]
    else:
        hist = man.get("history")
    net = M3D.load_net(d)
    # a-priori per (case, M): the run-time estimate e = e_bound 10^min(0, net) against the exact e_sharp
    ap = []
    for c, M, r in load_rows(a.out):
        z = (np.asarray(r["feats"]) - np.asarray(net.meta["mu"])) / np.asarray(net.meta["sd"])
        yh = float(np.asarray(net.infer(z[None].astype(np.float32))).ravel()[0])
        ap.append({"case": c, "M": M, "split": SPLIT[c], "y": r["y"], "y_net": yh,
                   "log10_est_over_exact": min(0.0, yh) - r["y"]})
    summ = []
    for c in SPLIT:
        for M in sorted({x["M"] for x in ap if x["case"] == c}, key=float):
            v = np.array([x["log10_est_over_exact"] for x in ap if x["case"] == c and x["M"] == M])
            summ.append({"case": c, "M": M, "split": SPLIT[c], "n": int(len(v)),
                         "median_log10_ratio": float(np.median(v)), "rms_log10_ratio": float(np.sqrt(np.mean(v ** 2))),
                         "share_underestimate_2x": float(np.mean(v < -math.log10(2.0))),
                         "share_underestimate_10x": float(np.mean(v < -1.0)), "min_log10_ratio": float(v.min())})
    wjson(P(a.out, "json", NET, "a_priori.json"), {"campaign": CAMPAIGN, "rows": ap})
    wjson(tj, {"campaign": CAMPAIGN, "n_train": len(X), "n_val": len(Xv), "history": hist, "model_dir": d,
               "split": SPLIT, "summary": summ})
    for s_ in summ:
        say("  estimate %s %s M=%s (n=%d): median log10(est/exact) %+.3f, rms %.3f, under 2x %.0f%%, under 10x %.0f%%" % (
            s_["split"], s_["case"], s_["M"], s_["n"], s_["median_log10_ratio"], s_["rms_log10_ratio"],
            100 * s_["share_underestimate_2x"], 100 * s_["share_underestimate_10x"]))
    return 0


# ------------------------------------------------------------------------------------------------ arms (S5 cell path)
@contextlib.contextmanager
def scheme_with(net, fields):
    """s5_run.run_rhem3 builds R3.RHEM3(prob, **opts): give it the learned estimate and the fields (same measurement path
    as every S5 row: one source for errors, walls, counts)"""
    from integrators.scheme import rhem3 as R3
    orig = R3.RHEM3

    class WithNet(orig):
        def __init__(self, prob, **o):
            orig.__init__(self, prob, fields=fields, est_net=net, **o)
    R3.RHEM3 = WithNet
    try:
        yield
    finally:
        R3.RHEM3 = orig


def arm(a):
    M = num(a.M)
    final = P(a.out, "json", ARM_FOLDER[a.arm], "cells", "%s_M%s.json" % (a.case, mtag(M)))
    if os.path.exists(final):
        say("arm %s %s M=%s: SKIP (finished)" % (a.arm, a.case, M))
        return 0
    row = {}
    try:
        case = S5R.Case(a.case)
        opts = dict(ARM_OPTS[a.arm])
        S5R.RUNNERS["rhem3_arm"] = lambda case_, M_, obs=None: S5R.run_rhem3(case_, M_, obs=obs, opts=opts)
        net = None
        if a.arm == "warm_n3":
            from ml3d import models3d as M3D
            net = M3D.load_net(P(a.out, "models", NET))
        cm = scheme_with(net, fields_of(case)) if net is not None else contextlib.nullcontext()
        say("ARM %s (%s) %s M=%s: the S5 cell (cold run with errors at every reference point + %d timed repeats)" % (
            a.arm, ARM_WORDS[a.arm], a.case, M, int(a.repeats)))
        with cm:
            row = S5R.cell(case, "rhem3_arm", M, int(a.repeats))
        row["wall_per_h_unit_s"] = row["wall_s"] / float(case.spec["cend"]) if row.get("wall_s") else None
        c = row.get("counters") or {}
        n3 = max(int(row.get("n_three_step") or 0), 1)
        row["actions_per_step"] = c.get("n_actions", 0) / n3 if c else None
        row["est_checks"] = c.get("n_est_check")
    except Exception as ex:                                  # noqa: BLE001
        row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
               "traceback": traceback.format_exc()[-6000:]}
    row.update(case=a.case, M=M, arm=a.arm, arm_words=ARM_WORDS[a.arm], options=ARM_OPTS[a.arm], split=SPLIT[a.case],
               campaign=CAMPAIGN, job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
    say("arm %s %s M=%s: %s, error at T %s, passes/step %s, actions/step %s, wall %s s" % (
        a.arm, a.case, M, row.get("status"), row.get("err_T"), _mean(row.get("passes_per_step")),
        row.get("actions_per_step"), row.get("wall_s")))
    bad = str(row.get("status", "")).startswith("error")
    wjson(final.replace(".json", ".error.json") if bad else final, row)
    return 1 if bad else 0


def _mean(v):
    v = [x for x in (v or []) if x is not None]
    return sum(v) / len(v) if v else None


# ------------------------------------------------------------------------------------------------ results / table
def results(out):
    R = {"cells": {}, "rk3": {}, "train": None}
    for k, f in ARM_FOLDER.items():
        for p in glob.glob(P(out, "json", f, "cells", "*.json")):
            if not p.endswith(".error.json"):
                d = json.load(open(p))
                R["cells"][(d["case"], float(d["M"]), k)] = d
    for p in glob.glob(P(out, "json", "rk3_comparator", "*.json")):
        if not p.endswith(".error.json"):
            d = json.load(open(p))
            R["rk3"][d["case"]] = d
    tp = P(out, "json", NET, "training.json")
    R["train"] = json.load(open(tp)) if os.path.exists(tp) else None
    return R


def g(x, f="%.3g"):
    try:
        return f % x
    except TypeError:
        return "-" if x is None else str(x)


def cell_verdict(r, b):
    """per (case, M) and arm vs base: same accuracy (error at T <= 1.05 x base), stable (S5 is_stable, no halving), cost
    (wall ratio)"""
    if r is None or b is None:
        return "incomplete"
    if not r.get("stable") or r.get("halvings"):
        return "UNSTABLE/halved"
    if b.get("err_T") and r.get("err_T") and r["err_T"] > ACC_TOL * b["err_T"]:
        return "LESS ACCURATE (%.3gx)" % (r["err_T"] / b["err_T"])
    if b.get("wall_s") and r.get("wall_s"):
        return "same accuracy, wall %.2fx" % (r["wall_s"] / b["wall_s"])
    return "same accuracy"


def table(a):
    R = results(a.out)
    L = ["# Warm-started solves and the learned estimate on the six 64^3 cases (%s)" % CAMPAIGN, "",
         "Arms: %s. Each adds one change to the previous one. Same S5 cell path as job 26560873 (cold run with errors at "
         "every reference point, then timed repeats; median wall). RK3 at h_RK3 = the comparator on this node. 'Same "
         "accuracy' = error at T <= %.2f x the production scheme at the same (case, M)." % (
             "; ".join("%s = %s" % (k, ARM_WORDS[k]) for k in ARMS), ACC_TOL), ""]
    if R["train"]:
        T = R["train"]
        L += ["## 1. Learned estimate, a-priori (per case, M): log10(estimate / exact)", "",
              "Trained on %d steps (train cases), validated on %d (hot bump). The run-time estimate is e_bound x "
              "10^min(0, net): never above the bound; an UNDER-estimate loosens the stop test." % (T["n_train"],
                                                                                                 T["n_val"]), "",
              "| set | case | M | n | median | rms | under 2x | under 10x | worst |", "|---|---|---|---|---|---|---|---|---|"]
        for s_ in T["summary"]:
            L.append("| %s | %s | %s | %d | %+.3f | %.3f | %.0f%% | %.0f%% | %+.2f |" % (
                s_["split"], CASE_WORDS.get(s_["case"], s_["case"]), s_["M"], s_["n"], s_["median_log10_ratio"], s_["rms_log10_ratio"],
                100 * s_["share_underestimate_2x"], 100 * s_["share_underestimate_10x"], s_["min_log10_ratio"]))
        L.append("")
    L += ["## 2. Per (case, M, arm)", "",
          "| case | split | M | arm | status | halvings | fallbacks | passes/step | actions/step | error at T | error / "
          "production | wall (s) | wall / production | wall per h / RK3 | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    keys = sorted({(c, M) for c, M, _ in R["cells"]}, key=lambda k: (list(SPLIT).index(k[0]), k[1]))
    for c, M in keys:
        b = R["cells"].get((c, M, "base"))
        rk = R["rk3"].get(c) or {}
        for k in ARMS:
            r = R["cells"].get((c, M, k))
            if r is None:
                continue
            er = r["err_T"] / b["err_T"] if (b and b.get("err_T") and r.get("err_T")) else None
            wr = r["wall_s"] / b["wall_s"] if (b and b.get("wall_s") and r.get("wall_s")) else None
            rr = (r["wall_per_h_unit_s"] / rk["wall_per_h_unit_s"]) if (r.get("wall_per_h_unit_s") and
                                                                        rk.get("wall_per_h_unit_s")) else None
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                CASE_WORDS.get(c, c), SPLIT[c], g(M), ARM_WORDS[k], r.get("status"), r.get("halvings"), r.get("nsubfb"),
                g(_mean(r.get("passes_per_step"))), g(r.get("actions_per_step")), g(r.get("err_T")), g(er, "%.3f"),
                g(r.get("wall_s")), g(wr, "%.3f"), g(rr, "%.2f"), cell_verdict(r, b) if k != "base" else "reference"))
    L += ["", "RK3 at h_RK3 per case: " + "; ".join("%s error at T %s, wall per h %s s" % (
        CASE_WORDS.get(c, c), g((d.get("err_T"))), g(d.get("wall_per_h_unit_s"))) for c, d in R["rk3"].items()), ""]
    L += ["## 3. Pre-registered verdict", ""] + verdict(R) + [""]
    p = P(a.out, "md", "tables", "RESULTS.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    say("saved %s" % p)
    print("\n".join(L))
    return 0


def verdict(R):
    out = []
    for k in ("warm", "warm_n3"):
        prod = [(c, M) for c in SPLIT for M in PROD_RUNGS[c]]
        vs = [cell_verdict(R["cells"].get((c, float(M), k)), R["cells"].get((c, float(M), "base"))) for c, M in prod]
        n_ok = sum(v.startswith("same accuracy") for v in vs)
        walls = [float(v.split("wall ")[1].rstrip("x")) for v in vs if "wall " in v]
        out.append("- %s: %d of %d production cells at the same accuracy and stable; wall vs production per cell: %s. "
                   "ACCEPTED iff all cells pass and every wall ratio < 1." % (
                       ARM_WORDS[k], n_ok, len(prod), ", ".join("%.2f" % w for w in walls) or "-"))
        out[-1] += " -> %s" % ("ACCEPTED" if n_ok == len(prod) and walls and max(walls) < 1.0 else "NOT accepted")
    st = []
    for c, M in STRETCH.items():
        for k in ("base", "warm_n3"):
            r = R["cells"].get((c, float(M), k))
            if r:
                st.append("%s M=%s %s: %s" % (CASE_WORDS[c], M, ARM_WORDS[k], "stable" if r.get("stable") and not
                                                 r.get("halvings") else "UNSTABLE/halved"))
    if st:
        out.append("- stretch rungs (stability): " + "; ".join(st))
    return out


def plots(a):
    import plots_wle as PW
    n = PW.make_all(a.out, results(a.out), ARMS, ARM_FOLDER, ARM_WORDS, CASE_WORDS, SPLIT, NET, say)
    return 0 if n > 0 else 1


def paths(a):
    L = ["OUTPUT TREE (campaign %s) under %s" % (CAMPAIGN, a.out),
         "  RK3 comparator:        json/rk3_comparator/<case>.json",
         "  estimate data:         json/estimate_data/<case>_M<M>.json  (9 features + exact estimate per accepted step)",
         "  learned estimate:      models/%s/ ; json/%s/{training,a_priori}.json ; png/learned_estimate_a_priori/" % (NET, NET)]
    for k in ARMS:
        L.append("  arm '%s' (%s): json/%s/cells/<case>_M<M>.json ; png/%s/*.png" % (
            ARM_FOLDER[k], ARM_WORDS[k], ARM_FOLDER[k], ARM_FOLDER[k]))
    L += ["  tables:                md/tables/RESULTS.md ; captions md/captions/<png folder>.md ; job log log/<name>.<id>.log"]
    if os.path.isdir(a.out):
        f = sorted(os.path.relpath(p, a.out) for p in glob.glob(P(a.out, "**", "*"), recursive=True)
                   if os.path.isfile(p) and "state" + os.sep not in p)
        L += ["FILES PRESENT NOW (%d):" % len(f)] + ["  " + x for x in f]
    print("\n".join(L), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rk3", "data", "arm"):
        q = sp.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--case", required=True, choices=sorted(SPLIT) + ["TGV16"])
        if name != "rk3":
            q.add_argument("--M", required=True)
        if name == "arm":
            q.add_argument("--arm", required=True, choices=ARMS)
            q.add_argument("--repeats", default=3)
    t = sp.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", default=600)
    for name in ("plots", "table", "paths"):
        q = sp.add_parser(name)
        q.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit({"rk3": rk3, "data": data, "train": train, "arm": arm, "plots": plots, "table": table,
              "paths": paths}[a.cmd](a))


if __name__ == "__main__":
    main()
