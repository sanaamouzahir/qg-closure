"""lp.py -- campaign 'learned predictor' (3-D lane, 25 Oct 2026).  On top of the ACCEPTED scheme (three-step + warm-started
solves + learned estimate, job 26829180), remove the predictor's E^-1 action:
  arm 'accepted'   the accepted scheme (rational predictor: one action per step);
  arm 'quintic'    + the free quintic extrapolation as the predictor (no action; non-ML; may cost passes);
  arm 'learned'    + the learned predictor u_P = u_Q + s_Q net (the 1-D Step-1 net, 32 channels + 7 FiLM constants, no action).
One change per arm vs 'accepted'.  Same S5 cell path as campaign 2 (one process per case here), same rungs, RK3 rows of
campaign 2 reused for the RK3 ratio (same node type; re-timed rows are in that campaign).

    python -B lp.py data  --out OUT --pool POOL --case C --Ms m1,m2     (accepted scheme, recording P1 samples)
    python -B lp.py train --out OUT --pool POOL [--steps 5000]
    python -B lp.py arms  --out OUT --case C --Ms m1,m2 --estimate-model DIR [--repeats 3]
    python -B lp.py table --out OUT ; plots --out OUT ; paths --out OUT --pool POOL
Split (kept): train KHr_64, SLABprm_64, H1_64; validation HOT_64; test Q1a_64, TGVL_64 (a-priori + in-loop only).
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
WLE_CODE = os.path.join(S5, "warm_start_and_learned_estimate", "code")
for _d in (ROOT, os.path.join(S5, "code"), WLE_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import wle as W  # noqa: E402

S5R = W.S5R
CAMPAIGN = "learned_predictor_20261025"
ARMS = ("accepted", "quintic", "learned")
FOLDER = {"accepted": "accepted_scheme_rational_predictor", "quintic": "accepted_scheme_quintic_predictor",
          "learned": "accepted_scheme_learned_predictor"}
WORDS = {"accepted": "accepted scheme (warm solves + learned estimate, rational predictor)",
         "quintic": "accepted scheme + free quintic predictor", "learned": "accepted scheme + learned predictor"}
OPTS = {"accepted": {"warm_start": "on", "est": "ml"}, "quintic": {"warm_start": "on", "est": "ml", "pred": "quintic"},
        "learned": {"warm_start": "on", "est": "ml", "pred": "ml3"}}
NET = "learned_predictor"
ACC_TOL = W.ACC_TOL


def say(msg):
    print("[lp %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


_CASE = {}


def case_obj(name, refs=True):
    if name not in _CASE:
        if _CASE:
            raise RuntimeError("one case per process: have %s, asked %s" % (list(_CASE), name))
        _CASE[name] = S5R.Case(name, refs=refs)
    return _CASE[name]


@contextlib.contextmanager
def scheme_with(fields, est_net=None, pred_net=None):
    """s5_run.run_rhem3 builds R3.RHEM3(prob, **opts): hand it the fields and the nets (one measurement path)"""
    from integrators.scheme import rhem3 as R3
    orig = R3.RHEM3

    class WithNets(orig):
        def __init__(self, prob, **o):
            orig.__init__(self, prob, fields=fields, est_net=est_net, pred_net=pred_net, **o)
    R3.RHEM3 = WithNets
    try:
        yield
    finally:
        R3.RHEM3 = orig


# ------------------------------------------------------------------------------------------------ data
class PredSink(list):
    """the scheme's record list: each accepted step -> one P1 sample (x 32 ch, c 7, y 5 ch, float32) written to disk at
    once, plus the scalars of the a-priori metrics (rational-predictor and quintic errors); no field kept in memory"""

    def __init__(self, folder, fields, meta):
        list.__init__(self)
        self.folder, self.fields, self.meta, self.n = folder, fields, meta, 0
        os.makedirs(folder, exist_ok=True)

    def append(self, r):
        import numpy as np
        from ml3d import features3d as F
        kap = self.fields.kappa(r["un"])
        spd = self.fields.speed(r["un"])
        x, c, sQ = F.pred_channels3(r["uq"], r["um"], r["un"], r["fq"], r["fm"], r["fn"], float(r["h"]), kap, spd,
                                    self.fields.dx)
        uQ = F.quintic_u(r["uq"], r["um"], r["un"], r["fq"], r["fm"], r["fn"], float(r["h"]))
        y = F.p1_target(r["u1"], uQ, sQ)
        w = self.fields.w
        nq = float(np.asarray(F.wnorm(r["u1"] - uQ, w)))
        nr = float(np.asarray(F.wnorm(r["u1"] - r["uP"], w)))
        n1 = float(np.asarray(F.wnorm(r["u1"], w)))
        p = os.path.join(self.folder, "step_%04d.npz" % self.n)
        np.savez(p + ".tmp.npz", x=np.asarray(x, np.float32), c=np.asarray(c, np.float32), y=np.asarray(y, np.float32),
                 sQ=np.asarray(sQ, np.float64), meta_json=np.asarray(json.dumps(dict(
                     self.meta, step=self.n, t=float(r["t"]), h=float(r["h"]), err_quintic=nq, err_rational=nr,
                     norm_u1=n1))))
        os.replace(p + ".tmp.npz", p)
        list.append(self, {"t": float(r["t"]), "file": p, "err_quintic": nq, "err_rational": nr})
        self.n += 1

    def __delitem__(self, k):                              # a rolled-back step: its file is removed too
        rows = self[k] if isinstance(k, slice) else [self[k]]
        for r in rows:
            try:
                os.remove(r["file"])
            except OSError:
                pass
        list.__delitem__(self, k)


def data(a):
    rc = 0
    for M_ in a.Ms.split(","):
        M = W.num(M_)
        final = os.path.join(a.out, "json", "predictor_data", "%s_M%s.json" % (a.case, W.mtag(M)))
        if os.path.exists(final):
            say("data %s M=%s: SKIP (finished)" % (a.case, M))
            continue
        row = {"case": a.case, "M": M, "split": W.SPLIT[a.case], "campaign": CAMPAIGN}
        try:
            from integrators.scheme import rhem3 as R3, march3 as M3
            from ml3d import models3d as M3D
            case = case_obj(a.case, refs=False)
            nint, dt, Meff = S5R.rung(case, M, 3)
            o, start = S5R.scheme_rules(case)
            o.update(OPTS["accepted"])
            fold = os.path.join(a.pool, W.SPLIT[a.case], a.case, "M%s" % W.mtag(M))
            sink = PredSink(fold, W.fields_of(case), {"case": a.case, "M": M, "split": W.SPLIT[a.case],
                                                       "campaign": CAMPAIGN})
            est = M3D.load_net(a.estimate_model)
            sch = R3.RHEM3(case.prob, fields=W.fields_of(case), est_net=est, record=sink, **o)
            t1 = time.perf_counter()
            res = M3.march(sch, case.u0, case.t0, dt, case.t0 + nint * dt, start=start,
                           on_step=lambda S, r, u: case.prob.take(), on_start=lambda S, r: case.prob.take(),
                           on_fail=lambda ex, info: case.prob.take())
            S5R._block(res["u"])
            row.update(status=res["status"], wall_s=time.perf_counter() - t1, M_effective=Meff, folder=fold,
                       n_samples=len(sink), rows=[{k: v for k, v in r.items() if k != "file"} for r in sink])
            say("data %s M=%s: %s, %d samples -> %s, wall %.1f s" % (a.case, M, res["status"], len(sink), fold,
                                                                    row["wall_s"]))
        except Exception as ex:                              # noqa: BLE001
            row.update(status="error:%s" % type(ex).__name__, error=str(ex)[:2000],
                       traceback=traceback.format_exc()[-6000:])
            say("data %s M=%s: ERROR %s" % (a.case, M, row["error"][:300]))
        bad = str(row.get("status", "")).startswith("error")
        W.wjson(final.replace(".json", ".error.json") if bad else final, row)
        rc |= 1 if bad else 0
    return rc


# ------------------------------------------------------------------------------------------------ train
def load_samples(pool, split):
    import numpy as np
    out = []
    for p in sorted(glob.glob(os.path.join(pool, split, "*", "M*", "step_*.npz"))):
        if p.endswith(".tmp.npz"):
            continue
        z = np.load(p)
        out.append((z["x"], z["c"], z["y"], json.loads(str(z["meta_json"])), p))
    return out


def train(a):
    import numpy as np
    from ml3d import models3d as M3D, fit3d as FIT
    tj = os.path.join(a.out, "json", NET, "training.json")
    if os.path.exists(tj):
        say("train: SKIP (finished)")
        return 0
    tr, va = load_samples(a.pool, "train"), load_samples(a.pool, "val")
    if not tr or not va:
        if os.environ.get("WLE_WIRING_SPLIT") and tr:
            va = tr                                          # laptop wiring: one case only
        else:
            raise SystemExit("train: empty train (%d) / val (%d)" % (len(tr), len(va)))
    G = FIT.group_by_shape([s[0] for s in tr], [s[1] for s in tr], [s[2] for s in tr], [1.0] * len(tr))
    Gv = FIT.group_by_shape([s[0] for s in va], [s[1] for s in va], [s[2] for s in va], [1.0] * len(va))
    batch = int(a.batch)
    bpe = sum(int(math.ceil(len(g[0]) / float(batch))) for g in G)
    epochs = int(math.ceil(float(a.steps) / bpe))
    patience = int(math.ceil(1500.0 / bpe))
    d = os.path.join(a.out, "models", NET)
    os.makedirs(d, exist_ok=True)
    st, man = FIT.resume_setup(d, resume=True)
    net = M3D.build("P1", arch="small", variant="full", seed=0, name=NET)
    say("fit %s: %d train / %d val samples, %d params, %d MAC/cell, %d epochs x %d steps, patience %d" % (
        NET, len(tr), len(va), net.meta["params"], net.meta["macs_per_point"], epochs, bpe, patience))
    if man is None or not man.get("complete"):
        info = FIT.fit(net, G, Gv, epochs=epochs, lr=2e-3, wd=1e-6, batch=batch, patience=patience, schedule="step3",
                       seed=0, log=sys.stdout, device="auto", state_path=st, resume=True,
                       config_extra={"campaign": CAMPAIGN, "n_train": len(tr)})
        M3D.save_net(d, net, {"complete": True, "campaign": CAMPAIGN, "consts": None, "n_train": len(tr),
                              "n_val": len(va), "best_val": info["best_val"], "best_epoch": info["best_epoch"],
                              "history": info["history"], "target": "(u_{n+1} - u_Q) / s_Q"})
        hist = info["history"]
    else:
        hist = man.get("history")
    net = M3D.load_net(d)
    # a-priori per (case, M): predictor error |u1 - uP| / |u1 - u_Q| (net) beside the rational predictor's
    rows = []
    for split in ("train", "val", "test"):
        for x, c, y, meta, p in load_samples(a.pool, split):
            yh = np.asarray(net.infer(x, c), np.float64)
            res = float(np.linalg.norm(y - yh) / max(np.linalg.norm(y), 1e-300))
            rows.append(dict(meta, split=split, net_over_quintic=res,
                             rational_over_quintic=meta["err_rational"] / max(meta["err_quintic"], 1e-300)))
    summ = []
    for cse in W.SPLIT:
        for M in sorted({r["M"] for r in rows if r["case"] == cse}, key=float):
            v = [r for r in rows if r["case"] == cse and r["M"] == M]
            summ.append({"case": cse, "M": M, "split": v[0]["split"], "n": len(v),
                         "median_net_over_quintic": float(np.median([r["net_over_quintic"] for r in v])),
                         "median_rational_over_quintic": float(np.median([r["rational_over_quintic"] for r in v]))})
    W.wjson(os.path.join(a.out, "json", NET, "a_priori.json"), {"campaign": CAMPAIGN, "rows": rows})
    W.wjson(tj, {"campaign": CAMPAIGN, "n_train": len(tr), "n_val": len(va), "history": hist, "summary": summ,
                 "model_dir": d})
    for s_ in summ:
        say("  predictor %s %s M=%s (n=%d): |u1-uP|/|u1-uQ| net %.3f, rational %.3f (median)" % (
            s_["split"], s_["case"], s_["M"], s_["n"], s_["median_net_over_quintic"], s_["median_rational_over_quintic"]))
    return 0


# ------------------------------------------------------------------------------------------------ arms
def arms(a):
    from ml3d import models3d as M3D
    rc = 0
    for M_ in a.Ms.split(","):
        M = W.num(M_)
        for arm in ARMS:
            final = os.path.join(a.out, "json", FOLDER[arm], "cells", "%s_M%s.json" % (a.case, W.mtag(M)))
            if os.path.exists(final):
                say("arm %s %s M=%s: SKIP (finished)" % (arm, a.case, M))
                continue
            row = {}
            try:
                case = case_obj(a.case)
                opts = dict(OPTS[arm])
                S5R.RUNNERS["rhem3_lp"] = lambda case_, M__, obs=None: S5R.run_rhem3(case_, M__, obs=obs, opts=opts)
                est = M3D.load_net(a.estimate_model)
                pred = M3D.load_net(os.path.join(a.out, "models", NET)) if arm == "learned" else None
                with scheme_with(W.fields_of(case), est, pred):
                    row = S5R.cell(case, "rhem3_lp", M, int(a.repeats))
                row["wall_per_h_unit_s"] = row["wall_s"] / float(case.spec["cend"]) if row.get("wall_s") else None
                cn = row.get("counters") or {}
                row["actions_per_step"] = cn.get("n_actions", 0) / max(int(row.get("n_three_step") or 0), 1)
                row["predictor_fallbacks"] = cn.get("n_predfb")
            except Exception as ex:                          # noqa: BLE001
                row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
                       "traceback": traceback.format_exc()[-6000:]}
            row.update(case=a.case, M=M, arm=arm, arm_words=WORDS[arm], options=OPTS[arm], split=W.SPLIT[a.case],
                       campaign=CAMPAIGN, job=os.environ.get("SLURM_JOB_ID"))
            say("arm %s %s M=%s: %s, error at T %s, passes/step %s, actions/step %s, wall %s s, predictor fallbacks %s" % (
                arm, a.case, M, row.get("status"), row.get("err_T"), W._mean(row.get("passes_per_step")),
                row.get("actions_per_step"), row.get("wall_s"), row.get("predictor_fallbacks")))
            bad = str(row.get("status", "")).startswith("error")
            W.wjson(final.replace(".json", ".error.json") if bad else final, row)
            rc |= 1 if bad else 0
    return rc


# ------------------------------------------------------------------------------------------------ table / plots / paths
def results(out, rk3_dir=None):
    R = {"cells": {}, "rk3": {}, "train": None}
    for k, f in FOLDER.items():
        for p in glob.glob(os.path.join(out, "json", f, "cells", "*.json")):
            if not p.endswith(".error.json"):
                d = json.load(open(p))
                R["cells"][(d["case"], float(d["M"]), k)] = d
    for p in glob.glob(os.path.join(rk3_dir or "", "*.json")):
        if not p.endswith(".error.json"):
            d = json.load(open(p))
            R["rk3"][d["case"]] = d
    tp = os.path.join(out, "json", NET, "training.json")
    R["train"] = json.load(open(tp)) if os.path.exists(tp) else None
    return R


def verdict_cell(r, b):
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
    R = results(a.out, a.rk3_dir)
    g = W.g
    L = ["# Learned predictor on top of the accepted scheme (%s)" % CAMPAIGN, "",
         "Arms: %s. 'Same accuracy' = error at T <= %.2f x the accepted scheme at the same (case, M)." % (
             "; ".join("%s = %s" % (k, WORDS[k]) for k in ARMS), ACC_TOL), ""]
    if R["train"]:
        L += ["## 1. Predictor a-priori (per case, M): median |u_{n+1} - u_P| / |u_{n+1} - u_Q|", "",
              "| set | case | M | n | learned predictor | rational predictor (one action) |", "|---|---|---|---|---|---|"]
        for s_ in R["train"]["summary"]:
            L.append("| %s | %s | %s | %d | %.3f | %.3f |" % (s_["split"], W.CASE_WORDS.get(s_["case"], s_["case"]),
                                                             s_["M"], s_["n"], s_["median_net_over_quintic"],
                                                             s_["median_rational_over_quintic"]))
        L.append("")
    L += ["## 2. Per (case, M, arm)", "",
          "| case | split | M | arm | status | passes/step | actions/step | predictor fallbacks | error at T | error / "
          "accepted | wall (s) | wall / accepted | wall per h / RK3 | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    keys = sorted({(c, M) for c, M, _ in R["cells"]}, key=lambda k: (list(W.SPLIT).index(k[0]), k[1]))
    for c, M in keys:
        b = R["cells"].get((c, M, "accepted"))
        rk = R["rk3"].get(c) or {}
        for k in ARMS:
            r = R["cells"].get((c, M, k))
            if r is None:
                continue
            er = r["err_T"] / b["err_T"] if (b and b.get("err_T") and r.get("err_T")) else None
            wr = r["wall_s"] / b["wall_s"] if (b and b.get("wall_s") and r.get("wall_s")) else None
            rr = r["wall_per_h_unit_s"] / rk["wall_per_h_unit_s"] if (r.get("wall_per_h_unit_s") and
                                                                      rk.get("wall_per_h_unit_s")) else None
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                W.CASE_WORDS.get(c, c), W.SPLIT[c], g(M), WORDS[k], r.get("status"), g(W._mean(r.get("passes_per_step"))),
                g(r.get("actions_per_step")), r.get("predictor_fallbacks"), g(r.get("err_T")), g(er, "%.3f"),
                g(r.get("wall_s")), g(wr, "%.3f"), g(rr, "%.2f"), verdict_cell(r, b) if k != "accepted" else "reference"))
    L += ["", "## 3. Pre-registered verdict", ""]
    for k in ("quintic", "learned"):
        vs = [verdict_cell(R["cells"].get((c, M, k)), R["cells"].get((c, M, "accepted"))) for c, M in keys]
        ok = sum(v.startswith("same accuracy") for v in vs)
        walls = [float(v.split("wall ")[1].rstrip("x")) for v in vs if "wall " in v]
        L.append("- %s: %d of %d cells same accuracy + stable; wall vs accepted: %s -> %s" % (
            WORDS[k], ok, len(keys), ", ".join("%.2f" % w for w in walls) or "-",
            "ACCEPTED" if keys and ok == len(keys) and walls and max(walls) < 1.0 else "NOT accepted"))
    p = os.path.join(a.out, "md", "tables", "RESULTS.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    say("saved %s" % p)
    print("\n".join(L))
    return 0


def plots(a):
    import plots_wle as PW
    R = results(a.out, a.rk3_dir)
    ren = {"accepted": "base", "quintic": "quintic", "learned": "learned"}
    R2 = dict(R, cells={(c, M, ren[k]): v for (c, M, k), v in R["cells"].items()})
    arms2 = ("base", "quintic", "learned")
    folder2 = {"base": FOLDER["accepted"], "quintic": FOLDER["quintic"], "learned": FOLDER["learned"]}
    words2 = {"base": WORDS["accepted"], "quintic": WORDS["quintic"], "learned": WORDS["learned"]}
    n = PW.make_all(a.out, R2, arms2, folder2, words2, W.CASE_WORDS, W.SPLIT, "no_estimate_in_this_campaign", say)
    return 0 if n > 0 else 1


def paths(a):
    L = ["OUTPUT TREE (campaign %s) under %s ; samples on the pool %s/<split>/<case>/M<M>/step_*.npz" % (
        CAMPAIGN, a.out, a.pool)]
    for k in ARMS:
        L.append("  arm '%s' (%s): json/%s/cells/<case>_M<M>.json ; png/%s/*.png" % (FOLDER[k], WORDS[k], FOLDER[k],
                                                                                  FOLDER[k]))
    L += ["  learned predictor: models/%s/ ; json/%s/{training,a_priori}.json ; data rows json/predictor_data/" % (NET, NET),
          "  table md/tables/RESULTS.md ; captions md/captions/ ; log log/<name>.<id>.log"]
    if os.path.isdir(a.out):
        f = sorted(os.path.relpath(p, a.out) for p in glob.glob(os.path.join(a.out, "**", "*"), recursive=True)
                   if os.path.isfile(p) and "state" + os.sep not in p)
        L += ["FILES PRESENT NOW (%d):" % len(f)] + ["  " + x for x in f]
    print("\n".join(L), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("data", "arms"):
        q = sp.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--case", required=True, choices=sorted(W.SPLIT))
        q.add_argument("--Ms", required=True)
        q.add_argument("--estimate-model", required=True)
        if name == "data":
            q.add_argument("--pool", required=True)
        else:
            q.add_argument("--repeats", default=3)
    t = sp.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--pool", required=True)
    t.add_argument("--steps", default=5000)
    t.add_argument("--batch", default=4)
    for name in ("table", "plots"):
        q = sp.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--rk3-dir", default=None, help="campaign 2's json/rk3_comparator (RK3 wall per h, same node type)")
    q = sp.add_parser("paths")
    q.add_argument("--out", required=True)
    q.add_argument("--pool", required=True)
    a = ap.parse_args()
    sys.exit({"data": data, "train": train, "arms": arms, "table": table, "plots": plots, "paths": paths}[a.cmd](a))


if __name__ == "__main__":
    main()
