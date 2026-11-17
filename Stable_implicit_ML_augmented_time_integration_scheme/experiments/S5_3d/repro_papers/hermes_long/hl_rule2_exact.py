"""hl_rule2_exact.py -- rule 2 (information only) at the EXACT common times (16-17 Nov follow-up to the HK1 overlap
check): a stored truth sample time t_tr and one of our output times t_k = k dt_out coincide when |t_tr - t_k| <= 1e-9.
At those times both sides are evaluated on the same state time, so the difference is the time-step / schedule
difference only (no interpolation).  The interpolated maximum (DONE.json rule2_info) is kept as the secondary number.
    python -B hl_rule2_exact.py --out ROOT --truth DIR_WITH_<CASE>_N<N>_scalars.json
Writes ROOT/post/rule2_exact_common_times.csv and ROOT/post/rule2_summary.csv.  Numpy only."""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import hl_cases as HC     # noqa: E402

KEYS = {"TGV": (("E_kin", "Ek_dim"), ("enstrophy", "enstrophy_c2_dim"), ("eps_visc", "eps_visc_c2_dim")),
        "KH": (("E_kin", "Ek"), ("enstrophy", "enstrophy_c2"), ("eps_visc", "eps_visc_c2"))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", required=True)
    a = ap.parse_args(argv)
    rows, summ = [], []
    for rid, r in HC.RUNS.items():
        if r["dt_div"] != 1:
            continue
        case, N = r["case"], r["N"]
        pre = ("HTGV_%s" if case == "TGV" else "HKH_%s") % rid
        p = os.path.join(a.out, case, rid, pre + "_scalars.csv")
        tp = os.path.join(a.truth, "%s_N%d_scalars.json" % (case, N))
        if not (os.path.exists(p) and os.path.exists(tp)):
            continue
        with open(p) as fh:
            ours = list(csv.DictReader([ln for ln in fh if not ln.startswith("#")]))
        tr = json.load(open(tp))
        tw = HC.TRUTH_WINDOW_END[case]
        do = HC.dt_out(case)
        byk = {int(round(float(o["t"]) / do)): o for o in ours}
        worst, n = {}, 0
        for q in tr:
            t = float(q["t"])
            if t > tw + 1e-9:
                continue
            k = int(round(t / do))
            if k not in byk or abs(k * do - t) > 1e-9:
                continue
            o = byk[k]
            n += 1
            row = dict(run=rid, case=case, N=N, t=t)
            for tk, ok in KEYS[case]:
                ref, val = float(q[tk]), float(o[ok])
                rel = abs(val - ref) / max(abs(ref), 1e-300)
                row.update({"truth_" + tk: ref, "ours_" + tk: val, "rel_" + tk: rel})
                worst[tk] = max(worst.get(tk, 0.0), rel)
            rows.append(row)
        dn = os.path.join(a.out, case, rid, "DONE.json")
        interp = json.load(open(dn)).get("rule2_info", {}) if os.path.exists(dn) else {}
        summ.append(dict(run=rid, case=case, N=N, n_exact_common_times=n,
                         **{"exact_max_rel_" + k: worst.get(k, float("nan")) for k, _ in KEYS[case]},
                         **{"interp_max_rel_" + k: (interp.get("max_rel_over_overlap") or {}).get(k, float("nan"))
                            for k, _ in KEYS[case]}))
    post = os.path.join(a.out, "post")
    os.makedirs(post, exist_ok=True)
    cols = ["run", "case", "N", "t"] + [p + k for k, _ in KEYS["KH"] for p in ("truth_", "ours_", "rel_")]
    with open(os.path.join(post, "rule2_exact_common_times.csv"), "w", newline="") as fh:
        fh.write("# rule 2, INFORMATION ONLY: stored truth vs ours at the exact common times |t_truth - k dt_out| <= 1e-9 "
                 "(same definitions: grid_study.make_diag, 2nd-order central; raw units)\n")
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.17g" % v if isinstance(v, float) else v) for k, v in r.items()})
    scols = ["run", "case", "N", "n_exact_common_times"] + ["exact_max_rel_" + k for k, _ in KEYS["KH"]] + \
        ["interp_max_rel_" + k for k, _ in KEYS["KH"]]
    with open(os.path.join(post, "rule2_summary.csv"), "w", newline="") as fh:
        fh.write("# primary: exact common times; secondary: ours linearly interpolated to every truth sample time "
                 "(fails across sub-0.02 transients, see LOG 16 Nov 22:50)\n")
        w = csv.DictWriter(fh, fieldnames=scols)
        w.writeheader()
        for r in summ:
            w.writerow({k: ("%.6g" % v if isinstance(v, float) else v) for k, v in r.items()})
    print("rule2 exact: %d rows, %s" % (len(rows), [(s["run"], s["n_exact_common_times"]) for s in summ]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
