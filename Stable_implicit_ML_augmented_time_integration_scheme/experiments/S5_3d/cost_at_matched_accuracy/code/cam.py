"""cam.py -- campaign 'cost at matched accuracy' (3-D lane, 25 Oct 2026): the tri-objective table of the best ML-augmented
three-step scheme on the six 64^3 cases.  Per case, a LADDER of step sizes for
  the production three-step scheme, the best arm of campaign 'warm start and learned estimate' (its trained estimate is
  read from that campaign's model folder), RK3 (M 1 .. 2) and ARK3 (the production rungs),
and from the ladders: the cost (wall per h_RK3) each method needs to reach a given error at T (log-log interpolation along
its own ladder, never extrapolated), the largest stable M, and the error at every rung.  Errors at T only (one reference
read per run).

    python -B cam.py cell  --out OUT --case C --method production|best|rk3|ark3 --M m [--repeats 2] --best-arm warm|warm_n3
                           --estimate-model DIR
    python -B cam.py table --out OUT ; plots --out OUT ; paths --out OUT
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
import wle as W  # noqa: E402  (s5_run -> e31ctx before jax)

S5R = W.S5R
# the 128^3 resolution twins (E31 contexts; RK3 h/4 references on the pool): test cases of a resolution campaign only
for _k, _w in (("H1_128", "strong heater 128^3"), ("HOT_128", "hot conduction bump 128^3"),
               ("Q1a_128", "weak heater 128^3"), ("KHr_128", "Kelvin-Helmholtz 128^3"),
               ("TGVL_128", "Taylor-Green 128^3")):
    W.SPLIT.setdefault(_k, "test")
    W.CASE_WORDS.setdefault(_k, _w)
CAMPAIGN = "cost_at_matched_accuracy_20261025"
METHODS = ("production", "best", "rk3", "ark3", "oracle_start", "converged")
FOLDER = {"production": "three_step_scheme_production", "best": "best_ml_augmented_three_step_scheme",
          "rk3": "rk3_comparator", "ark3": "ark3_comparator",
          "oracle_start": "three_step_scheme_exact_start_history", "converged": "three_step_scheme_converged_solves"}
SCHEME = {"rk3": "rk3", "ark3": "ark3", "oracle_start": "rhem3_oracle", "converged": "rhem3_tight"}
LADDER = {"TGVL_64": [2.5, 5, 10, 20], "KHr_64": [2.5, 5, 10, 20], "SLABprm_64": [2.5, 5, 10, 20],
          "H1_64": [28.25, 56.5, 113, 226], "Q1a_64": [16.75, 33.5, 67, 134], "HOT_64": [50, 100, 200, 400]}
RK3_LADDER = [0.5, 1, 1.25, 1.5, 2]


def say(msg):
    print("[cam %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def words(method, best_arm):
    return {"production": "three-step scheme (production)", "best": "three-step scheme %s" % W.ARM_WORDS[best_arm],
            "rk3": "RK3", "ark3": "ARK3", "oracle_start": "three-step scheme, exact start history (diagnostic)",
            "converged": "three-step scheme, every pass loop converged (diagnostic)"}[method]


_CASE = {}


def case_obj(name, cend_override=None):
    """ONE context per process (the adapter's kernel cache is per context: one case per process, all its cells);
    cend_override = a longer window in h_RK3 (a reference file must exist at T: checked here, before any run)"""
    if name not in _CASE:
        if _CASE:
            raise RuntimeError("one case per process: have %s, asked %s" % (list(_CASE), name))
        case = S5R.Case(name)
        if cend_override:
            case.spec = dict(case.spec, cend=float(cend_override))
            if case.ref_state(float(cend_override)) is None:
                raise RuntimeError("no reference state at T = t0 + %s h_RK3 for %s" % (cend_override, name))
        cend = int(round(float(case.spec["cend"])))
        err_all = case.err
        case.err = lambda c, u: err_all(c, u) if int(round(c)) == cend else None     # error at T only
        _CASE[name] = case
    return _CASE[name]


def run_case(a):
    """every (method, M) of the plan 'production:2.5,5;best:...;rk3:1,2;ark3:10,5' for ONE case in this process"""
    rc = 0
    for part in a.plan.split(";"):
        if not part.strip():
            continue
        m, Ms = part.split(":")
        for M in Ms.split(","):
            ns = argparse.Namespace(**dict(vars(a), method=m.strip(), M=M.strip()))
            rc |= cell(ns)
    return rc


def cell(a):
    M = W.num(a.M)
    final = os.path.join(a.out, "json", FOLDER[a.method], "cells", "%s_M%s.json" % (a.case, W.mtag(M)))
    if os.path.exists(final):
        say("%s %s M=%s: SKIP (finished)" % (a.method, a.case, M))
        return 0
    row = {}
    try:
        case = case_obj(a.case, getattr(a, "cend", None))
        cm = contextlib.nullcontext()
        if a.method in ("production", "best"):
            opts = {} if a.method == "production" else dict(W.ARM_OPTS[a.best_arm])
            S5R.RUNNERS["rhem3_cam"] = lambda case_, M_, obs=None: S5R.run_rhem3(case_, M_, obs=obs, opts=opts)
            scheme = "rhem3_cam"
            if a.method == "best" and opts.get("est") == "ml":
                from ml3d import models3d as M3D
                cm = W.scheme_with(M3D.load_net(a.estimate_model), W.fields_of(case))
        else:
            scheme = SCHEME[a.method]
        say("CELL %s (%s) %s M=%s: cold run (error at T) + %d timed repeats" % (a.method, words(a.method, a.best_arm),
                                                                               a.case, M, int(a.repeats)))
        with cm:
            row = S5R.cell(case, scheme, M, int(a.repeats))
        row["wall_per_h_unit_s"] = row["wall_s"] / float(case.spec["cend"]) if row.get("wall_s") else None
        row["errors_note"] = "error evaluated at T only"
    except Exception as ex:                                  # noqa: BLE001
        row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
               "traceback": traceback.format_exc()[-6000:]}
    row.update(cend_used=getattr(a, "cend", None), case=a.case, M=M, method=a.method, method_words=words(a.method, a.best_arm), best_arm=a.best_arm,
               campaign=CAMPAIGN, job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
    say("%s %s M=%s: %s, error at T %s, wall %s s, stable %s" % (a.method, a.case, M, row.get("status"),
                                                                row.get("err_T"), row.get("wall_s"), row.get("stable")))
    bad = str(row.get("status", "")).startswith("error")
    W.wjson(final.replace(".json", ".error.json") if bad else final, row)
    return 1 if bad else 0


def results(out):
    R = {}
    for m, f in FOLDER.items():
        for p in glob.glob(os.path.join(out, "json", f, "cells", "*.json")):
            if not p.endswith(".error.json"):
                d = json.load(open(p))
                R[(d["case"], m, float(d["M"]))] = d
    return R


def ladder(R, case, method):
    """[(M, err, wall per h)] of the stable rungs, by M"""
    out = []
    for (c, m, M), d in R.items():
        if c == case and m == method and d.get("stable") and not d.get("halvings") and d.get("err_T") and \
                d.get("wall_per_h_unit_s"):
            out.append((M, float(d["err_T"]), float(d["wall_per_h_unit_s"])))
    return sorted(out)


def cost_at(lad, e):
    """wall per h at error e by log-log interpolation between the two rungs that bracket e; None if not bracketed"""
    pts = sorted((x[1], x[2]) for x in lad)
    for (e1, w1), (e2, w2) in zip(pts, pts[1:]):
        if e1 <= e <= e2 and e1 > 0 and e2 > e1:
            t = (math.log(e) - math.log(e1)) / (math.log(e2) - math.log(e1))
            return math.exp(math.log(w1) + t * (math.log(w2) - math.log(w1)))
    for e1, w1 in pts:
        if abs(e1 - e) <= 1e-12 * max(e, 1e-300):
            return w1
    return None


def table(a):
    R = results(a.out)
    g = W.g
    best_arm = next((d.get("best_arm") for d in R.values() if d.get("best_arm")), "?")
    L = ["# Cost at matched accuracy, six 64^3 cases (%s)" % CAMPAIGN, "",
         "Methods: production three-step scheme; the best ML-augmented arm (%s); RK3 at M = %s x h_RK3; ARK3 at the "
         "production rungs. Error at T vs the RK3 h/4 reference; wall = median of the timed repeats on this node." % (
             W.ARM_WORDS.get(best_arm, best_arm), RK3_LADDER), "",
         "## 1. Every run, per case x method x M", "",
         "| case | method | M | status | stable | halvings | error at T | wall (s) | wall per h_RK3 (ms) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in W.SPLIT:
        for m in METHODS:
            for (cc, mm, M), d in sorted(R.items(), key=lambda kv: kv[0][2]):
                if cc == c and mm == m:
                    L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                        W.CASE_WORDS.get(c, c), d.get("method_words"), g(M), d.get("status"), d.get("stable"),
                        d.get("halvings"), g(d.get("err_T")), g(d.get("wall_s")),
                        g(1e3 * d["wall_per_h_unit_s"] if d.get("wall_per_h_unit_s") else None)))
    L += ["", "## 2. Cost to reach the error of RK3 at h_RK3, per case (ratio to RK3; < 1 = cheaper at equal accuracy)", "",
          "| case | target error (RK3, M=1) | production | best ML arm | ARK3 | largest stable M: production / best / RK3 |",
          "|---|---|---|---|---|---|"]
    for c in W.SPLIT:
        rk = R.get((c, "rk3", 1.0))
        if not rk or not rk.get("err_T"):
            continue
        e, w0 = float(rk["err_T"]), float(rk["wall_per_h_unit_s"])
        cells = []
        for m in ("production", "best", "ark3"):
            lad = ladder(R, c, m)
            w = cost_at(lad, e)
            if w:
                cells.append(g(w / w0, "%.2f"))
            elif lad and all(x[1] <= e for x in lad):     # every stable rung MORE accurate: the cheapest one bounds it
                cells.append("<= %s (all rungs more accurate)" % g(min(x[2] for x in lad) / w0, "%.2f"))
            else:
                cells.append("not bracketed")
        ms = [max([x[0] for x in ladder(R, c, m)] or [None], key=lambda v: -1 if v is None else v)
              for m in ("production", "best", "rk3")]
        L.append("| %s | %s | %s | %s | %s | %s |" % (W.CASE_WORDS.get(c, c), g(e), cells[0], cells[1], cells[2],
                                                       " / ".join(g(x) for x in ms)))
    L += ["", "'not bracketed' = the method's stable ladder never reaches that error (no extrapolation); '<= x (all rungs "
          "more accurate)' = even its cheapest stable rung is more accurate than RK3 at h_RK3, so x bounds the cost from "
          "above.", ""]
    L += ["## 3. Each three-step rung against RK3 at the SAME error (RK3's cost interpolated along its own ladder)", "",
          "| case | method | M | error at T | wall per h (ms) | RK3 wall per h at that error (ms) | speed-up vs RK3 |",
          "|---|---|---|---|---|---|---|"]
    for c in W.SPLIT:
        rl = ladder(R, c, "rk3")
        for m in ("production", "best"):
            for M, e, w in ladder(R, c, m):
                wr = cost_at(rl, e)
                L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                    W.CASE_WORDS.get(c, c), words(m, best_arm) if best_arm != "?" else m, g(M), g(e), g(1e3 * w),
                    g(1e3 * wr) if wr else "outside RK3's ladder", g(wr / w, "%.2f") if wr else "-"))
    L.append("")
    L += ["## 4. Observed order between consecutive stable rungs, per case and method: log(e2/e1) / log(M2/M1)", "",
          "| case | method | rungs (M) | orders |", "|---|---|---|---|"]
    for c in W.SPLIT:
        for m in METHODS:
            lad = ladder(R, c, m)
            if len(lad) >= 2:
                o = ["%.2f" % (math.log(e2 / e1) / math.log(M2 / M1)) for (M1, e1, _), (M2, e2, _) in zip(lad, lad[1:])
                     if e1 > 0 and e2 > 0 and M2 > M1]
                L.append("| %s | %s | %s | %s |" % (W.CASE_WORDS.get(c, c), words(m, best_arm) if best_arm != "?" else m,
                                                   ", ".join(g(x[0]) for x in lad), ", ".join(o)))
    L.append("")
    taus = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    L += ["## 5. Cost to reach a tolerance: the cheapest stable run with error at T <= tau (wall per h_RK3 in ms, its M)",
          "", "| case | method | " + " | ".join("error <= %.0e" % t for t in taus) + " |", "|---|---|" + "---|" * len(taus)]
    for c in W.SPLIT:
        for m in METHODS:
            lad = ladder(R, c, m)
            if not lad:
                continue
            cells = []
            for t in taus:
                ok = [x for x in lad if x[1] <= t]
                b = min(ok, key=lambda x: x[2]) if ok else None
                cells.append("%.3g (M %s)" % (1e3 * b[2], g(b[0])) if b else "-")
            L.append("| %s | %s | %s |" % (W.CASE_WORDS.get(c, c), words(m, best_arm) if best_arm != "?" else m,
                                            " | ".join(cells)))
    L.append("")
    p = os.path.join(a.out, "md", "tables", "RESULTS.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    say("saved %s" % p)
    print("\n".join(L))
    return 0


def plots(a):
    import plots_cam as PC
    n = PC.make_all(a.out, results(a.out), METHODS, FOLDER, W.CASE_WORDS, W.SPLIT, ladder, say)
    return 0 if n > 0 else 1


def paths(a):
    L = ["OUTPUT TREE (campaign %s) under %s" % (CAMPAIGN, a.out)]
    for m in METHODS:
        L.append("  %s: json/%s/cells/<case>_M<M>.json" % (m, FOLDER[m]))
    L += ["  plots: png/cost_against_accuracy_all_methods/*.png ; captions md/captions/ ; table md/tables/RESULTS.md ; "
          "log log/<name>.<id>.log"]
    if os.path.isdir(a.out):
        f = sorted(os.path.relpath(p, a.out) for p in glob.glob(os.path.join(a.out, "**", "*"), recursive=True)
                   if os.path.isfile(p))
        L += ["FILES PRESENT NOW (%d):" % len(f)] + ["  " + x for x in f]
    print("\n".join(L), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("cell", "case"):
        c = sp.add_parser(name)
        c.add_argument("--out", required=True)
        c.add_argument("--case", required=True, choices=sorted(W.SPLIT))
        if name == "cell":
            c.add_argument("--method", required=True, choices=METHODS)
            c.add_argument("--M", required=True)
        else:
            c.add_argument("--plan", required=True, help="'production:2.5,5;best:2.5,5;rk3:1,2;ark3:10,5'")
        c.add_argument("--repeats", default=2)
        c.add_argument("--best-arm", default="warm_n3", choices=("warm", "warm_n3"))
        c.add_argument("--estimate-model", default=None)
        c.add_argument("--cend", default=None, help="window length in h_RK3 (default: the case's S5 window)")
    for name in ("table", "plots", "paths"):
        q = sp.add_parser(name)
        q.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit({"cell": cell, "case": run_case, "table": table, "plots": plots, "paths": paths}[a.cmd](a))


if __name__ == "__main__":
    main()
