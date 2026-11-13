"""field_orders.py -- grid convergence of the FIELDS at every stored full-field time (the 4 named times AND every Tier 4
time), with the observed order.  Sanaa 13 Nov 2026 (post_truth_merged_v2; postprocess.py's own fields_diff.csv uses the
4 named times only and gives pairs, no order).  Numbers only; nothing passes or fails.
Fields: <root>/<CASE>_N<N>_dtx1/field_<label>_{N<N>,restricted64,restricted128}.npy, label = the 4 named times and
tier4_bNNNNN (a base-block index: the same physical time on every grid, step = b x N/32 at dt x 1).  The comparison
functions are postprocess.py's (imported, not copied): rel / rel_inf / b3_cols (rel l2 and rel L-inf per conserved
variable and all together, velocity and temperature).
Population: all cells of the common grid m^3 (periodic unit box, no mask exists); grids N > m restricted by exact 2^k
block means of the conserved variables (the runs' own restricted files, written on device by grid_study.restrict).
Writes OUT/<CASE>/fields_diff_all_times.csv (every pair of grids, every time, common grids 64 and 128) and
OUT/<CASE>/field_orders.csv (common grid 64: e64 = |64 - 256|, e128 = |128 - 256|, p = log2(e64 / e128) per norm and
variable, and the reference-corrected p = log2(ratio - 1); blank when undefined), and TIMES.csv (label -> step per grid, t, from each run's schedule).
    python -B field_orders.py --root MERGED_ROOT --out OUT --cases KH,TGV
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import postprocess as PP                     # noqa: E402

GRIDS = (64, 128, 256)


def labels(d, N):
    out = set()
    for p in glob.glob(os.path.join(d, "field_*_N%d.npy" % N)) + glob.glob(os.path.join(d, "field_*_restricted*.npy")):
        m = re.match(r"^field_(.+?)_(?:N\d+|restricted\d+)\.npy$", os.path.basename(p))
        if m:
            out.add(m.group(1))
    return out


def load(d, N, lab, m):
    p = os.path.join(d, "field_%s_N%d.npy" % (lab, N)) if N == m else os.path.join(d, "field_%s_restricted%d.npy" % (lab, m))
    if os.path.exists(p):
        return np.load(p)
    q = os.path.join(d, "field_%s_N%d.npy" % (lab, N))
    return PP.restrict(np.load(q), m) if (N > m and os.path.exists(q)) else None


def t_of(info, step):
    s = info["schedule"]
    ns, dts, dtw = int(s["n_spin"]), float(s["dt_spin"]), float(s["dt_win"])
    return step * dts if step <= ns else ns * dts + (step - ns) * dtw


def step_of(lab, N, info):
    if lab.startswith("tier4_b"):
        return int(lab[len("tier4_b"):]) * N // 32
    ff = info.get("schedule", {}).get("full_fields", {})
    return ff.get(lab, 0 if lab == "t0_initial" else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="KH,TGV")
    a = ap.parse_args(argv)
    for c in a.cases.split(","):
        D = {N: os.path.join(a.root, "%s_N%d_dtx1" % (c, N)) for N in GRIDS}
        D = {N: d for N, d in D.items() if os.path.exists(os.path.join(d, "scalars.json"))}
        if len(D) < 2:
            print("%s: fewer than 2 grids, skipped" % c)
            continue
        INFO = {N: json.load(open(os.path.join(d, "run_info.json"))) for N, d in D.items()}
        gas = next((PP.gas_of(INFO[N]) for N in D if PP.gas_of(INFO[N]) is not None), None)
        labs = sorted(set.intersection(*[labels(D[N], N) for N in D]),
                      key=lambda L: (step_of(L, max(D), INFO[max(D)]) or 0, L))
        oc = os.path.join(a.out, c)
        os.makedirs(oc, exist_ok=True)
        trows, frows, orows = [], [], []
        for lab in labs:
            st = {N: step_of(lab, N, INFO[N]) for N in D}
            tt = {N: (t_of(INFO[N], st[N]) if st[N] is not None else None) for N in D}
            tv = [x for x in tt.values() if x is not None]
            spread = (max(tv) - min(tv)) if tv else float("nan")
            trows.append(dict(label=lab, **{"step_N%d" % N: st[N] for N in D}, **{"t_N%d" % N: tt[N] for N in D},
                              t_spread_across_grids=spread))
            t = tt[max(D)]
            for m in (64, 128):
                F = {N: load(D[N], N, lab, m) for N in D if N >= m}
                F = {N: f for N, f in F.items() if f is not None}
                gs = sorted(F)
                for i, A in enumerate(gs):
                    for B in gs[i + 1:]:
                        r = dict(label=lab, t=t, common_grid=m, grid=A, against=B, rel_l2_all=PP.rel(F[A], F[B]),
                                 **{v: PP.rel(F[A][j], F[B][j]) for j, v in enumerate(PP.VARS)},
                                 **PP.b3_cols(F[A], F[B], gas))
                        frows.append(r)
                if m == 64 and all(N in F for N in (64, 128, 256)):
                    e1 = [x for x in frows if x["label"] == lab and x["common_grid"] == 64 and x["grid"] == 64 and
                          x["against"] == 256][0]
                    e2 = [x for x in frows if x["label"] == lab and x["common_grid"] == 64 and x["grid"] == 128 and
                          x["against"] == 256][0]
                    for k in e1:
                        if k in ("label", "t", "common_grid", "grid", "against") or not isinstance(e1[k], float):
                            continue
                        q = e1[k] / e2[k] if e2[k] else float("nan")
                        orows.append(dict(label=lab, t=t, norm_variable=k, e_64_vs_256=e1[k], e_128_vs_256=e2[k],
                                          ratio=q, p_observed=(math.log2(q) if q > 0 else ""),
                                          p_reference_corrected=(math.log2(q - 1.0) if q > 1 else "")))
        PP.wcsv(os.path.join(oc, "TIMES.csv"), trows)
        PP.wcsv(os.path.join(oc, "fields_diff_all_times.csv"), frows, PP.POP_COMMON)
        PP.wcsv(os.path.join(oc, "field_orders.csv"), orows,
                PP.POP_COMMON + "; on the common 64^3 grid: p_observed = log2(e(64 vs 256) / e(128 vs 256)); with 256 as "
                "the reference and error = C h^p the ratio is 2^p + 1, so p_reference_corrected = log2(ratio - 1) "
                "(both assume the asymptotic range)")
        print("%s: %d times (%s .. %s), %d pair rows, %d order rows, max t spread %.3g" % (
            c, len(labs), labs[0] if labs else "", labs[-1] if labs else "", len(frows), len(orows),
            max((r["t_spread_across_grids"] for r in trows), default=float("nan"))), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
