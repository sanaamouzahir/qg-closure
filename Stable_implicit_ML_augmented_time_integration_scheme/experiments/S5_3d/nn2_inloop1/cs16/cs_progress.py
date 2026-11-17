"""cs_progress.py -- the running progress record of the conduction sweep (Sanaa 16 Nov: record results AS THEY COME).
No jax; read only (setup records, reference records, done/*.rc, q-probe passes.csv); safe on the login node while the
job runs.  Each call APPENDS a dated block to RUN/report/progress.md and rewrites RUN/report/progress.csv (one row per
case) + RUN/report/progress_q.csv (the partial q table: median / max plain q per rung and level, absolute dt).
    python3 -B cs_progress.py --out RUN"""
import argparse
import csv
import glob
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs_case as CC  # noqa: E402  (pure python)
import cs_qsum as QS  # noqa: E402
from cs import QRUNGS, STAGE1  # noqa: E402


def rj(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def rc_of(out, tid):
    p = os.path.join(out, "done", tid + ".rc")
    try:
        ls = [x.split() for x in open(p) if x.strip()]
    except OSError:
        return "not started" if not os.path.exists(os.path.join(out, "log", tid.replace(":", "_") + ".log")) else "running"
    return "ok" if any(x[0] == "0" for x in ls) else "rc %s (%d tries)" % (ls[-1][0], len(ls))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = a.out
    rows, qrows = [], []
    for c in STAGE1:
        rec = rj(os.path.join(out, "cases", c, "setup.json")) or {}
        ref = (glob.glob(os.path.join(out, "ref_out", "json", "*", "reference", c + ".json")) or [None])[0]
        rr = rj(ref) if ref else None
        sc = (rr or {}).get("self_convergence") or {}
        nq = sum(1 for N in QRUNGS[CC.CASES[c]["flow"]] if os.path.exists(os.path.join(
            out, "qprobe", "HERM", c, "N%04d" % N, "plain_smoke", "passes.csv")))
        tab = rj(os.path.join(out, "tables", c + "__main.json")) or {}
        rows.append(dict(case=c, flow=CC.CASES[c]["flow"], kappa0=CC.CASES[c]["kappa0"],
                         setup=rc_of(out, "setup:" + c), h_rk3=rec.get("h_rk3"), window=rec.get("window"),
                         spinup_steps=(rec.get("spinup") or {}).get("n"), reference=rc_of(out, "ref:" + c),
                         ref_order_scheme=(sc.get("order_at_T") or {}).get("scheme_norm"),
                         ref_order_rel=(sc.get("order_at_T") or {}).get("rel_l2"), ref_verdict=sc.get("verdict"),
                         ref_err_sub_scheme=(sc.get("richardson_err_h4_at_T") or {}).get("scheme_norm"),
                         ref_err_T_est_scheme=(sc.get("richardson_err_h4_extrapolated_to_T") or {}).get("scheme_norm"),
                         ref_sub=sc.get("c_sub"), prices=rc_of(out, "prices:" + c), samples=rc_of(out, "samples:" + c),
                         q_rungs_done="%d/%d" % (nq, len(QRUNGS[CC.CASES[c]["flow"]])),
                         v2_table="complete" if tab.get("complete") else "-"))
        for N in QRUNGS[CC.CASES[c]["flow"]]:
            d = os.path.join(out, "qprobe", "HERM", c, "N%04d" % N, "plain_smoke")
            if not os.path.exists(os.path.join(d, "passes.csv")):
                continue
            rw = rj(os.path.join(d, "row.json")) or {}
            for r in QS.summarise(os.path.join(d, "passes.csv")):
                if r["which"] == "main":
                    qrows.append(dict(case=c, kappa0=CC.CASES[c]["kappa0"], N=N, dt=rw.get("dt"), level=r["level"],
                                      passes=r["passes"], q_median=r["q_median"], q_max=r["q_max"],
                                      frac_q_gt1=r["frac_q_gt1"]))
    R = os.path.join(out, "report")
    os.makedirs(R, exist_ok=True)
    for p, rs in ((os.path.join(R, "progress.csv"), rows), (os.path.join(R, "progress_q.csv"), qrows)):
        if rs:
            with open(p, "w", newline="") as fh:
                w = csv.DictWriter(fh, list(rs[0]))
                w.writeheader()
                w.writerows(rs)
    g = lambda v: "-" if v is None else ("%.3g" % v if isinstance(v, float) else str(v))     # noqa: E731
    md = ["", "## %s" % time.strftime("%Y-%m-%d %H:%M %Z"), "",
          "| case | kappa0 | setup | h_RK3 | W | reference | order (scheme / rel) | ref err at sub-window (est. at T) |"
          " prices | samples | q rungs | V2 table |", "|" + "---|" * 12]
    for r in rows:
        md.append("| %s | %s | %s | %s | %s | %s | %s / %s | %s (%s) | %s | %s | %s | %s |" % (
            r["case"], r["kappa0"], r["setup"], g(r["h_rk3"]), g(r["window"]), r["reference"], g(r["ref_order_scheme"]),
            g(r["ref_order_rel"]), g(r["ref_err_sub_scheme"]), g(r["ref_err_T_est_scheme"]), r["prices"], r["samples"],
            r["q_rungs_done"], r["v2_table"]))
    if qrows:
        md += ["", "Partial q table (HERM plain q_phi, main steps; dt absolute):", "",
               "| case | kappa0 | N | dt | level | passes | q median | q max | frac q>1 |", "|" + "---|" * 9]
        for q in qrows:
            md.append("| %s | %s | %d | %s | %s | %d | %s | %s | %s |" % (q["case"], q["kappa0"], q["N"], g(q["dt"]),
                                                                       q["level"], q["passes"], g(q["q_median"]),
                                                                       g(q["q_max"]), g(q["frac_q_gt1"])))
    with open(os.path.join(R, "progress.md"), "a") as fh:
        fh.write("\n".join(md) + "\n")
    print("[cs_progress] %d cases, %d q rows -> %s" % (len(rows), len(qrows), R), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
