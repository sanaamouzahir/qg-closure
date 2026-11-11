"""hq_taskA.py -- Task A + additions 2-5 (laptop, numpy only), from hq_scan's per_record.csv and hq_scheme's
scheme_norm_per_record.csv (production sch.p.norm / sch.p.dot) + norm_check.json (production weights w_f).
Scores (per record, then summed per cell):
  net        c = p max|d|_f                          (the trained net)
  damp       c = beta_f d_k   (beta_f per case and field, least squares on TRAINING records, scheme-norm = per-field L2)
  rescale    c = alpha_f p max|d|_f  (alpha_f per case and field, least squares on TRAINING records in the scheme norm)
  EV_scheme  = 1 - sum |e1 - c|^2 / sum |e1|^2      (scheme norm, unweighted)
  EV_qfree   = 1 - sum w ms(t - c/max|d|) / sum w ms(t)   (report's unit, w = min(1, max(q, 0.01)))
  ratio      = |e1 - c| / |e1| per record (scheme norm)
Error bars: 90 % bootstrap over whole SOLVES within the cell (2000 draws, seed 0).
Mismatch (addition 5): per record and field, share of the TRAINING loss (raw err^2 / (sigma_f max|d_f|)^2) vs share of the
SCHEME error (w_f^2 raw err^2) of the net's residual; M = max_f train share / scheme share.
  python hq_taskA.py <per_record.csv> <dir with scheme_norm_per_record_<case>.csv + norm_check_<case>.json> <out>"""
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

F = ("rho", "mx", "my", "mz", "E")
SIG = dict(rho=0.1479557923377978, mx=0.15509320373956112, my=0.20945540117091507, mz=0.1414935696372088,
           E=0.07893744754375563)          # manifest target_norm.sigma of n2v2_out (f7cb49b1); replaced by --manifest
BANDS = ["q(0.2,0.4]", "q(0.4,0.6]", "q(0.6,0.8]", "q(0.8,0.9]", "q(0.9,0.97]", "q(0.97,1]"]
ORDER = {"train": 0, "select": 1, "test_rung": 2, "test_both": 3}
LABEL = {"train": "train (IN-SAMPLE)", "select": "select (early stop, IN-SAMPLE-ish)", "test_rung": "test_rung",
         "test_both": "test_both"}


def fl(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def main(pr, sdir, od, manifest=None):
    import glob
    if manifest:
        sg = json.load(open(manifest))["target_norm"]["sigma"]
        SIG.update({f: float(sg[i]) for i, f in enumerate(F)})
    os.makedirs(od, exist_ok=True)
    A = {r["path"]: r for r in csv.DictReader(open(pr))}
    S = [r for p_ in sorted(glob.glob(os.path.join(sdir, "scheme_norm_per_record_*.csv"))) for r in csv.DictReader(open(p_))]
    W = {}
    for p_ in sorted(glob.glob(os.path.join(sdir, "norm_check_*.json"))):
        W.update({c: np.array(v["w_per_field"]) for c, v in json.load(open(p_)).items()})
    recs = []
    chk = []
    for s in S:
        r = dict(A[s["path"]])
        r.update({k: s[k] for k in s})
        c = r["case"]
        n = fl(r["ncell"])
        for i, f in enumerate(F):
            a = W[c][i] ** 2 * fl(r["sd_" + f]) ** 2 * n          # scheme weight x cells: dot = a x mean of q-free products
            tt = fl(r["ms_t_" + f])
            dd = fl(r["rms_dhat_" + f]) ** 2
            td = fl(r["beta_t_" + f]) * dd                         # mean(t d^)
            pp = fl(r["rms_p_" + f]) ** 2
            tp = fl(r["cos_t_p_" + f]) * math.sqrt(tt * pp) if np.isfinite(fl(r["cos_t_p_" + f])) else 0.0
            r["_a_" + f], r["_tt_" + f], r["_dd_" + f], r["_td_" + f], r["_pp_" + f], r["_tp_" + f] = a, tt, dd, td, pp, tp
            chk.append(fl(r["sq_e1_" + f]) / (a * tt) if a * tt > 0 else 1.0)   # production dot vs derived: must be 1
        recs.append(r)
    chk = np.array(chk)
    print("check production sq_e1_f vs w_f^2 sd_f^2 N ms_t_f: min %.8f max %.8f" % (np.nanmin(chk), np.nanmax(chk)))
    # ---- fits on TRAINING records, per case and field
    beta, alpha = {}, {}
    fits_in = os.environ.get("HQ_FITS")          # task (b): reuse the TRAIN fits of the main records (never refit on b)
    if fits_in:
        fj = json.load(open(fits_in))
        beta, alpha = fj["beta_damping"], fj["alpha_rescale"]
        src = "loaded from %s" % fits_in
    else:
        src = "least squares on split train of THIS folder, per case and field, scheme norm (= per-field L2 with w_f)"
        for c in W:
            tr = [r for r in recs if r["case"] == c and r["split"] == "train"]

            beta[c] = {f: (sum(r["_a_" + f] * r["_td_" + f] for r in tr) / sum(r["_a_" + f] * r["_dd_" + f] for r in tr))
                       if tr else float("nan") for f in F}
            alpha[c] = {f: (sum(r["_a_" + f] * r["_tp_" + f] for r in tr) / sum(r["_a_" + f] * r["_pp_" + f] for r in tr))
                        if tr else float("nan") for f in F}
    json.dump(dict(beta_damping=beta, alpha_rescale=alpha, fit=src, n_train={c: sum(1 for r in recs if r["case"] == c and
                   r["split"] == "train") for c in W}), open(os.path.join(od, "fits.json"), "w"), indent=1)
    # ---- per-record scores
    for r in recs:
        c = r["case"]
        e1 = sum(fl(r["sq_e1_" + f]) for f in F)
        r["S_e1"] = e1
        r["S_net"] = sum(fl(r["sq_r_" + f]) for f in F)
        r["S_damp"] = sum(r["_a_" + f] * (r["_tt_" + f] - 2 * beta[c][f] * r["_td_" + f] + beta[c][f] ** 2 * r["_dd_" + f]) for f in F)
        r["S_resc"] = sum(r["_a_" + f] * (r["_tt_" + f] - 2 * alpha[c][f] * r["_tp_" + f] + alpha[c][f] ** 2 * r["_pp_" + f]) for f in F)
        r["Q_t"] = sum(r["_tt_" + f] for f in F) / 5.0
        r["Q_net"] = fl(r["ms_r"])
        r["Q_damp"] = sum(r["_tt_" + f] - 2 * beta[c][f] * r["_td_" + f] + beta[c][f] ** 2 * r["_dd_" + f] for f in F) / 5.0
        r["Q_resc"] = sum(r["_tt_" + f] - 2 * alpha[c][f] * r["_tp_" + f] + alpha[c][f] ** 2 * r["_pp_" + f] for f in F) / 5.0
        for k in ("net", "damp", "resc"):
            r["ratio_" + k] = math.sqrt(max(r["S_" + k], 0.0) / e1) if e1 > 0 else np.nan
        qx = fl(r["q_exact"])
        r["err_after_net_over_e_k"] = r["ratio_net"] * qx if np.isfinite(qx) else np.nan   # |e1 - c| / |e_k|
        # addition 5: field shares of the net residual, training loss vs scheme norm
        trl = {f: fl(r["ms_r_" + f]) / SIG[f] ** 2 for f in F}
        sch = {f: fl(r["sq_r_" + f]) for f in F}
        T, Sx = sum(trl.values()), sum(sch.values())
        mm = {f: (trl[f] / T) / (sch[f] / Sx) if sch[f] > 0 and T > 0 else np.nan for f in F}
        r["mismatch_max"] = max(mm[f] for f in F)
        r["mismatch_min"] = min(mm[f] for f in F)
        for f in F:
            r["train_share_resid_" + f] = trl[f] / T if T > 0 else np.nan
            r["scheme_share_resid_" + f] = sch[f] / Sx if Sx > 0 else np.nan
            r["scheme_share_target_" + f] = fl(r["sq_e1_" + f]) / e1 if e1 > 0 else np.nan
    keep = ["path", "case", "split", "N", "v2kind", "k", "q_clean", "q_band", "q_exact", "weight_w", "solve_id", "sample",
            "nd", "nu", "n_d", "chk_nd"] + ["sd_" + f for f in F] + ["n_e1", "n_r", "n_c", "S_e1", "S_net", "S_damp", "S_resc",
            "ratio_net", "ratio_damp", "ratio_resc", "err_after_net_over_e_k", "Q_t", "Q_net", "Q_damp", "Q_resc", "mismatch_max", "mismatch_min"] + \
        ["sq_e1_" + f for f in F] + ["sq_r_" + f for f in F] + ["sq_c_" + f for f in F] + \
        ["train_share_resid_" + f for f in F] + ["scheme_share_resid_" + f for f in F]
    with open(os.path.join(od, "per_record_scheme.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([k.replace("n_d", "abs_d_scheme_norm") if k == "n_d" else k for k in keep])
        for r in recs:
            w.writerow([r.get(k) for k in keep])
    rng = np.random.default_rng(0)

    def cell_stats(rs):
        sol = defaultdict(list)
        for r in rs:
            sol[r["solve_id"]].append(r)
        keys = list(sol)

        def ev(rr, num, den, wt):
            a = sum((fl(r["weight_w"]) if wt else 1.0) * r[num] for r in rr)
            b = sum((fl(r["weight_w"]) if wt else 1.0) * r[den] for r in rr)
            return 1 - a / b if b > 0 else np.nan
        out = [len(rs), len(keys), len(set(r["sample"] for r in rs))]
        for num, den, wt in (("S_net", "S_e1", False), ("Q_net", "Q_t", True), ("S_damp", "S_e1", False),
                             ("Q_damp", "Q_t", True), ("S_resc", "S_e1", False), ("Q_resc", "Q_t", True)):
            v0 = ev(rs, num, den, wt)
            if num in ("S_net", "Q_net") and len(keys) > 1:
                bs = []
                for _ in range(2000):
                    pick = rng.integers(0, len(keys), len(keys))
                    bs.append(ev([r for i in pick for r in sol[keys[i]]], num, den, wt))
                out += [v0, float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))]
            elif num in ("S_net", "Q_net"):
                out += [v0, np.nan, np.nan]
            else:
                out.append(v0)
        rt = np.array([r["ratio_net"] for r in rs])
        out += [float(np.median(rt)), float(np.percentile(rt, 90)), float(rt.max()), int((rt > 1).sum()),
                float(np.median([r["ratio_damp"] for r in rs])), float(np.median([r["mismatch_max"] for r in rs]))]
        tot = sum(r["S_net"] for r in rs)
        shares = {f: sum(fl(r["sq_r_" + f]) for r in rs) / tot for f in F}
        tsh = {f: sum(fl(r["sq_e1_" + f]) for r in rs) / sum(r["S_e1"] for r in rs) for f in F}
        top = max(F, key=lambda f: shares[f])
        out += ["%s (%.2f of resid, %.2f of target)" % (top, shares[top], tsh[top])]
        out += [shares[f] for f in F] + [tsh[f] for f in F]
        return out
    hdr = ["n", "independent solves", "steps", "EV_scheme net", "EV_scheme net p5", "EV_scheme net p95",
           "EV_qfree net (w)", "EV_qfree p5", "EV_qfree p95", "EV_scheme damp", "EV_qfree damp", "EV_scheme rescaled net",
           "EV_qfree rescaled net", "ratio median", "ratio p90", "ratio max", "count ratio>1", "damp ratio median",
           "median mismatch max", "field carrying most residual"] + ["resid share " + f for f in F] + \
        ["target share " + f for f in F]
    for name, keyf, srt in (("table_cells.csv", lambda r: r["q_band"], lambda s: BANDS.index(s) if s in BANDS else 99),
                            ("table_pass.csv", lambda r: "k=%02d" % int(r["k"]), lambda s: s)):
        g = defaultdict(list)
        for r in recs:
            g[(r["case"], r["split"], int(r["N"]), r["v2kind"], keyf(r))].append(r)
        with open(os.path.join(od, name), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case", "split", "rung", "kind", "q band" if "cells" in name else "pass"] + hdr)
            for k in sorted(g, key=lambda k: (k[0], ORDER[k[1]], k[2], k[3], srt(k[4]))):
                w.writerow([k[0], LABEL[k[1]], "N%d" % k[2], k[3], k[4]] +
                           [("%.4g" % x) if isinstance(x, float) else x for x in cell_stats(g[k])])
        # per pass pooled over rungs within case x split x kind (second view, still not across cases)
    g = defaultdict(list)
    for r in recs:
        g[(r["case"], r["split"], r["v2kind"], int(r["k"]))].append(r)
    with open(os.path.join(od, "table_pass_allrungs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "split", "kind", "pass (all rungs of the split)"] + hdr)
        for k in sorted(g, key=lambda k: (k[0], ORDER[k[1]], k[2], k[3])):
            w.writerow([k[0], LABEL[k[1]], k[2], k[3]] + [("%.4g" % x) if isinstance(x, float) else x for x in cell_stats(g[k])])
    # mismatch vs worsening
    mm = np.array([r["mismatch_max"] for r in recs])
    rt = np.array([r["ratio_net"] for r in recs])
    from scipy.stats import spearmanr
    res = dict(spearman_mismatch_vs_ratio=float(spearmanr(mm, rt)[0]),
               median_mismatch_ratio_gt1=float(np.median(mm[rt > 1])), median_mismatch_ratio_le1=float(np.median(mm[rt <= 1])),
               n_ratio_gt1=int((rt > 1).sum()), n=len(rt), check_production_dot=[float(np.nanmin(chk)), float(np.nanmax(chk))])
    for c in W:
        m = np.array([r["case"] == c for r in recs])
        res[c] = dict(spearman=float(spearmanr(mm[m], rt[m])[0]), n_ratio_gt1=int((rt[m] > 1).sum()), n=int(m.sum()),
                      median_mismatch_ratio_gt1=float(np.median(mm[m & (rt > 1)])) if (m & (rt > 1)).any() else None,
                      median_mismatch_ratio_le1=float(np.median(mm[m & (rt <= 1)])))
    json.dump(res, open(os.path.join(od, "mismatch_summary.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
