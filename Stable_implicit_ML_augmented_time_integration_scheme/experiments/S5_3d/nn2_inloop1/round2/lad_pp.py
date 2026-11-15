"""lad_pp.py -- per-pass record (table B kind) at ANY rung / step / net, for the round-3 stop-certification diagnostic
(15 Nov).  New entry beside the ladder's lad.py (imported unchanged; its module constants are set in THIS process only):
    <jax py> -B lad_pp.py --out OUT --case KHr_64 --N 320 --step 152 --arm HERM|HERMES [--net ZMDIR --net-sha SHA]
HERM = nof.py arm plain; HERMES = il_gen_nocap.py arm IL2 (caps 1e300, stop/reject D) with the given stamped net.
Writes OUT/perpass/<case>_<arm>_N<N>_step<step>.csv: every pass of that step's full attempt (and its depth-0 pieces when
the attempt is rejected) with e_k against u* (n2d3 newton_exact, tol 1e-13), |d_k|, |D_k|, nd (solver norm), q, test.
    python lad_pp.py summarize --out OUT     -> OUT/stop_cert.csv: per solve, the STOP pass: e_stop (solver norm),
the stop quantity nd_stop, ratio e_stop / nd_stop (how much error the stop test leaves for its |d|), passes, net calls."""
import argparse
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAD = os.path.join(os.path.dirname(HERE), "ladder")
sys.path.insert(0, LAD)
import lad as L  # noqa: E402


def run(a):
    L.FLOWS = {a.case: int(a.N)}
    L.PP_STEP = {a.case: int(a.step)}
    if a.arm == "HERMES":
        if not (a.net and a.net_sha):
            raise SystemExit("lad_pp: HERMES needs --net and --net-sha")
        L.NET_DIR_REL = os.path.abspath(a.net)                    # os.path.join(root, abs) == abs
        L.NET_SHA = a.net_sha
    ns = argparse.Namespace(out=a.out, case=a.case, arm=a.arm)
    os.makedirs(os.path.join(a.out, "perpass"), exist_ok=True)
    rc = L.perpass(ns)
    src = os.path.join(a.out, "perpass", "%s_%s_step%03d.csv" % (a.case, a.arm, int(a.step)))
    dst = os.path.join(a.out, "perpass", "%s_%s_N%d_step%03d.csv" % (a.case, a.arm, int(a.N), int(a.step)))
    if os.path.exists(src):
        os.replace(src, dst)
    return rc


def summarize(a):
    out = []
    for f in sorted(glob.glob(os.path.join(a.out, "perpass", "*_N*_step*.csv"))):
        R = list(csv.DictReader(open(f)))
        by = {}
        for r in R:
            by.setdefault(r["solve"], []).append(r)
        for s, rows in by.items():
            rows.sort(key=lambda r: int(r["k"]))
            last = rows[-1]
            e = float(last["e_k_solver"])
            nd = float(last["nd_solver"]) if last["nd_solver"] not in ("", "None") else float("nan")
            out.append(dict(file=os.path.basename(f), flow=last["flow"], arm=last["arm"], dt=last["dt"], step=last["step"],
                            solve=s, kind=last["kind"], h_over_dt=last["h_over_dt"], passes=len(rows),
                            net_calls=sum(int(r["net_on"]) for r in rows), end_ok=last["solve_end_ok"],
                            end_reason=last["solve_end_reason"], e_stop=e, nd_stop=nd, e_over_nd=e / nd if nd else None,
                            e_traj=" ".join("%.2e" % float(r["e_k_solver"]) for r in rows),
                            nd_traj=" ".join("%.2e" % float(r["nd_solver"]) for r in rows if r["nd_solver"] not in ("", "None")),
                            net_traj="".join(r["net_on"] for r in rows)))
    if out:
        with open(os.path.join(a.out, "stop_cert.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    print("lad_pp summarize: %d solves -> %s" % (len(out), os.path.join(a.out, "stop_cert.csv")))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=("run", "summarize"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--step", type=int)
    ap.add_argument("--arm", choices=("HERM", "HERMES"))
    ap.add_argument("--net")
    ap.add_argument("--net-sha")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    sys.exit(main())
