"""hq_scheme.py -- Task A (Sanaa 11 Nov): rescore the out-of-loop net in the scheme's OWN norm, the production function.
Runs on the DATA tree (the tree that generated the records, s5_trees/de0630ca: integrators/rhs/jaxfluids_heat.py there is
byte-identical to e1823c11's, sha 39506d10).  The scheme is built exactly as the generator builds its targets' scheme
(n2d3.py Lane.__init__ + do_step: g10p.wire(), nnj.case_of(case, 2000), g10p.make_scheme(H, NJ, case, 'g10p')); the norm
is that scheme's sch.p.norm (Prob3D.norm = sqrt(Prob3D.dot(a, a)), the norm the stop rule and the generator's nd read).
Per record (paths from hq_scan's per_record.csv, the trainer reader's population):
  e1 = (u* - u_k - d_k) = y_fd * max|d_k|_f   (record arrays y_fd, sd)
  c  = the net's correction = p * max|d_k|_f   (p = hq_scan pred: production x_of / predictor / to_qfree; sigma_f inside)
  |e1|, |e1 - c|, |d_k| (check vs the record's scalar nd), per-field squares via sch.p.dot on field-masked arrays.
Also dumps sch.p.w and compares it with the least-squares weights (an independent path): refuses (rc 3) on mismatch.
  python hq_scheme.py --list L --pred P --out O --lsq W.json"""
import argparse
import csv
import json
import math
import os
import sys
import time

TREE = os.environ["S5_CODE_ROOT"]
S5 = os.path.join(TREE, "experiments", "S5_3d")
for d_ in (TREE, os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"),
           os.path.join(S5, "nn2_data_v3", "code")):
    if d_ not in sys.path:
        sys.path.insert(0 if d_ == TREE else 1, d_)

FIELDS = ("rho", "mx", "my", "mz", "E")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lsq", required=True)
    ap.add_argument("--case", required=True)     # nnj.case_of: ONE case per process
    a = ap.parse_args()
    import numpy as np
    import g10p as G1
    L, H = G1.wire()
    import nnj as NJ
    import jax.numpy as jnp
    import n2d3_names as DN
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.list)) if r["case"] == a.case]
    lsq = json.load(open(a.lsq))
    info, out = {}, []
    for case in sorted(set(r["case"] for r in rows)):
        t1 = time.time()
        cs = NJ.case_of(case, DN.WINDOW)
        sch = G1.make_scheme(H, NJ, cs, DN.PRESET)
        P = sch.p
        w = np.asarray(P.w, dtype=np.float64)
        wf = np.array([float(np.max(w[i])) for i in range(5)]) if w.ndim >= 1 and w.shape[0] == 5 else None
        wspread = [float(np.max(w[i]) - np.min(w[i])) for i in range(5)] if wf is not None else None
        ls = np.array(lsq[case]["w"])
        rel = (np.abs(wf - ls) / wf).tolist() if wf is not None else None
        info[case] = dict(w_shape=list(w.shape), w_per_field=wf.tolist() if wf is not None else None,
                          w_spread_within_field=wspread, w_lsq=ls.tolist(), rel_diff=rel, build_s=time.time() - t1,
                          norm_fn="%s.%s" % (type(P).__module__, type(P).__qualname__), dtype_test=str(jnp.zeros(1).dtype))
        print("[hq_scheme] %s: norm %s, w shape %s, per field %s, lsq %s, rel diff %s" % (
            case, info[case]["norm_fn"], w.shape, wf, ls, rel), flush=True)
        spread_ok = wspread is not None and all(sp <= 1e-15 * max(abs(x), 1e-300) for sp, x in zip(wspread, wf))
        info[case]["w_constant_within_field"] = bool(spread_ok)       # review m2: asserted, not only recorded
        if rel is None or max(rel) > 1e-6 or not spread_ok:
            json.dump(info, open(os.path.join(a.out, "norm_check_%s.json" % a.case), "w"), indent=1)
            print("[hq_scheme] STOP: production weights and least-squares weights disagree", flush=True)
            sys.exit(3)
        for r in [r for r in rows if r["case"] == case]:
            f = r["path"]
            parts = f.split("/")
            pf = os.path.join(a.pred, "%s__%s__%s__%s.npy" % (r["split"], case, parts[-2], parts[-1][:-4]))
            with np.load(f, allow_pickle=False) as z:
                y = np.asarray(z["y_fd"], dtype=np.float64)
                sd = np.asarray(z["sd"], dtype=np.float64)
                dh = np.asarray(z["x19"][0:5], dtype=np.float64)
            p = np.asarray(np.load(pf), dtype=np.float64)
            b = sd[:, None, None, None]
            e1, c, d = y * b, p * b, dh * b
            E1, C, D = jnp.asarray(e1), jnp.asarray(c), jnp.asarray(d)
            n_e1, n_r, n_d, n_c = P.norm(E1), P.norm(E1 - C), P.norm(D), P.norm(C)
            row = dict(path=f, case=case, n_e1=n_e1, n_r=n_r, n_c=n_c, n_d=n_d, nd_scalar=float(r["nd"]),
                       chk_nd=n_d / float(r["nd"]), ratio=n_r / n_e1 if n_e1 > 0 else None)
            for i, fn in enumerate(FIELDS):
                m = np.zeros((5, 1, 1, 1))
                m[i] = 1.0
                M = jnp.asarray(m)
                row["sq_e1_" + fn] = P.dot(E1 * M, E1 * M)
                row["sq_r_" + fn] = P.dot((E1 - C) * M, (E1 - C) * M)
                row["sq_c_" + fn] = P.dot(C * M, C * M)
                row["sq_d_" + fn] = P.dot(D * M, D * M)              # review m3: |d_f|^2 in the scheme norm
            out.append(row)
        print("[hq_scheme] %s: %d records in %.1f s" % (case, len(out), time.time() - t1), flush=True)
    json.dump(info, open(os.path.join(a.out, "norm_check_%s.json" % a.case), "w"), indent=1)
    keys = list(out[0].keys())
    with open(os.path.join(a.out, "scheme_norm_per_record_%s.csv" % a.case), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in out:
            wr.writerow(r)
    print("[hq_scheme] done: %d rows" % len(out), flush=True)


if __name__ == "__main__":
    main()
