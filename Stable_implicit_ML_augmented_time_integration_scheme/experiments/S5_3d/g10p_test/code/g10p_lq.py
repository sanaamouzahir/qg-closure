"""g10p_lq.py -- OPTIONAL low-q rescale probe (Sanaa 10 Nov; prepared, NOT submitted).  The phase-1 test (g10p.py, job
28546599) at LOW q: old rule (V4 = preset g10, as the running low-q job) and new rule (V9 = preset g10p) plain Picard side
by side on IDENTICAL steps: 8 consecutive full-dt steps from exact reference history (RK3 h_RK3/4 from a stored smooth-flux
reference grid state, in memory), per-leaf truth + tight tree, f-eq.  Purpose: the factor (new / old) of error and f-eq
measured AT LOW Q, to rescale the old-rule low-q costs of the conduction Taylor-Green (TGC_64) and the variable-density
heater (SHV_64) instead of borrowing the high-q factor.

Thin wrapper: g10p.py is imported and NOT edited; this file only changes its module constants and its wiring:
  cases   TGC_64 (window 29130 h_RK3) and SHV_64 (window 56129 h_RK3): the low-q lean job's cases (run_ltj1t), wired as
          ltj job 1 (ljc, LTJ_CASE_ROOT = run_ltj1t's case root, read only), smooth flux from run_ltj1t's reference record
  rungs   TGC N 1300, 474; SHV N 2506, 913 (two rungs per case from the running ladders; M = W // N h_RK3 = 22 and 61:
          the integer M is up to 2 % below W / N, recorded per sample)
  starts  two grid states per case (middle and late of the window; multiples of the 100 h_RK3 reference grid):
          TGC c0 14500, 22000; SHV c0 28000, 42000
  schemes V4 (g10) and V9 (g10p) only (no g10s)
Environment (all job inputs): G10P_OUT, G10P_SRC_OUT / G10P_SRC_WORK (run_ltj1t OUT / WORK, read only), LTJ_CASE_ROOT
(run_ltj1t's case root, read only), G10P_PRICE_ROOT (run_ltj1t's L40S price tables).
Commands:  <jax py> -B g10p_lq.py lane --case TGC_64|SHV_64      python -B g10p_lq.py summary      python -B g10p_lq.py plan
Exit 0 ok, 1 a sample failed, 2 refused."""
import glob
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import g10p as P  # noqa: E402  (sets LTJ_JOB 2 at import; overridden below)

os.environ["LTJ_JOB"] = "1"
P.SCHEMES = (("V4", "g10", "old g10 (the running low-q job's rule)"), ("V9", "g10p", "g10p (new rule, stop rule v3)"))
WINDOWS = {"TGC_64": 29130, "SHV_64": 56129}
LQ = {"TGC_64": dict(rungs=(1300, 474), alternating=(), states=(14500, 22000)),
      "SHV_64": dict(rungs=(2506, 913), alternating=(), states=(28000, 42000))}
P.PHASE1 = {c: dict(rungs=d["rungs"], alternating=()) for c, d in LQ.items()}
P.SMOKE = dict(case="TGC_64", N=1300, c0=14500, scheme="V9", nsteps=1)


def plan_list():
    out = []
    for case, d in LQ.items():
        for c0 in d["states"]:
            for N in d["rungs"]:
                out.append(dict(case=case, N=N, c0=c0, M=WINDOWS[case] // N, alternating=False,
                                schemes=[v for v, _p, _w in P.SCHEMES]))
    return out


def wire(toy=False):
    import ltj as L
    H, Sf = L.H, L.S
    if not toy:
        if not os.environ.get(L.CASE_ROOT_ENV):
            raise SystemExit("g10p_lq: %s (run_ltj1t's case root, read only) is not set" % L.CASE_ROOT_ENV)
        L.wire("1")
        Sf.patch(P.env("G10P_SRC_OUT"))                       # sfc reads run_ltj1t's reference record (READ ONLY)
    H.wire_scheme()
    H._CUR.update(steps=None, substep_net="off", arm_opts={})
    return L, H


P.plan_list = plan_list
P.wire = wire


def rescale_table():
    """per sample: V9 / V4 of the 8-step end error (both norms) and of f-eq -- the low-q rescale factors, per case x rung x
    start (never pooled)"""
    out = P.env("G10P_OUT")
    lines = ["", "## Low-q rescale factors (new g10p / old g10), per sample", "",
             "| case | N | c0 | M | err rel V4 | err rel V9 | ratio rel | err sch V4 | err sch V9 | ratio sch | f-eq V4 | "
             "f-eq V9 | ratio f-eq | fell back V4 / V9 (of 8) |", "|" + "---|" * 14]
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "samples", "*.json"))):
        if p.endswith(".error.json"):
            continue
        smp = json.load(open(p))
        ps = (smp.get("checks") or {}).get("per_scheme") or {}
        a, b = ps.get("V4") or {}, ps.get("V9") or {}

        def rt(x, y):
            return (y / x) if isinstance(x, float) and isinstance(y, float) and x > 0 else None
        r = dict(case=smp["case"], N=smp["N"], c0=smp["c0"], M=smp["M"], e4=a.get("err_rel"), e9=b.get("err_rel"),
                 s4=a.get("err_sch"), s9=b.get("err_sch"), f4=a.get("feq"), f9=b.get("feq"))
        r.update(r_rel=rt(r["e4"], r["e9"]), r_sch=rt(r["s4"], r["s9"]), r_feq=rt(r["f4"], r["f9"]))
        rows.append(r)
        lines.append("| %s | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s |" % (
            r["case"], r["N"], r["c0"], r["M"], P.fmt(r["e4"]), P.fmt(r["e9"]), P.fmt(r["r_rel"]), P.fmt(r["s4"]),
            P.fmt(r["s9"]), P.fmt(r["r_sch"]), P.fmt(r["f4"], "%.0f"), P.fmt(r["f9"], "%.0f"), P.fmt(r["r_feq"]),
            a.get("fell_back"), b.get("fell_back")))
    with open(os.path.join(out, "md", "G10P_PHASE1.md"), "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    P.wjson(os.path.join(out, "md", "rescale_factors.json"), rows)
    P.say("rescale table: %d samples -> md/G10P_PHASE1.md (appended), md/rescale_factors.json" % len(rows))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["lane"]:
        c = argv[argv.index("--case") + 1] if "--case" in argv else None
        if c not in LQ:
            raise SystemExit("g10p_lq lane --case %s" % "|".join(LQ))
        P.WINDOW = WINDOWS[c]                                  # one case per process: g10p's window constant
    if argv[:1] == ["summary"]:
        rc = P.summary()
        return rc or rescale_table()
    if argv[:1] == ["smoke"]:
        P.WINDOW = WINDOWS[P.SMOKE["case"]]
    return P.main(argv)


if __name__ == "__main__":
    sys.exit(main())
