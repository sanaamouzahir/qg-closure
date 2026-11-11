"""hq_explain_local.py -- Task B numbers from per_record.csv (laptop; numpy/scipy only).  Writes CSV/JSON into <out>:
  q_stats_case_kind_pass.csv      q_clean / true contraction q_ex / next-pass q: median, p10, p90 per case x kind x pass
  q_correlations.csv              Spearman and Pearson between the rates, per case x kind
  amp_by_pass.csv, amp_by_qband.csv   rms of target / net / residual, net/target amplitude, cosine, the residual left
                                  by the best per-record constant rescale (1 - cos^2) x |t|^2, per case x kind x split
  slope_ci.json                   log-log slope of net energy vs target energy (and residual vs target) per case x kind,
                                  95 % bootstrap CI resampling SOLVES (the independent unit), 2000 draws, seed 0
  loss_share_fit_by_pass.csv      share of the fit-set weighted loss (zero net and trained net) per case x kind x pass
  loss_concentration.json         share of the fit-set zero-net loss held by the top 1 / 5 / 10 % of records
  usage: python hq_explain_local.py <per_record.csv> <out dir>"""
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr

BANDS = ["q(0.4,0.6]", "q(0.6,0.8]", "q(0.8,0.9]", "q(0.9,0.97]", "q(0.97,1]"]


def fn(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def pct(v, p):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return float(np.percentile(v, p)) if len(v) else np.nan


def wcsv(path, hdr, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        for r in rows:
            w.writerow(["%.6g" % x if isinstance(x, float) else x for x in r])


def amp_row(rs):
    t = np.array([fn(r["ms_t"]) for r in rs])
    p = np.array([fn(r["ms_p"]) for r in rs])
    res = np.array([fn(r["ms_r"]) for r in rs])
    c = np.array([fn(r["cos_t_p"]) for r in rs])
    resc = t * (1.0 - c ** 2)                    # the residual left by the best constant rescale a p, a = <t,p>/<p,p>
    return [len(rs), len(set(r["solve_id"] for r in rs)), float(np.sqrt(np.median(t))), float(np.sqrt(np.median(p))),
            float(np.sqrt(np.median(res))), float(np.median(np.sqrt(p / t))), float(np.median(c)),
            float(np.sum(res) / np.sum(t)), float(np.sum(resc) / np.sum(t)), float(np.sum(resc) / np.sum(res))]


def main(p, od):
    os.makedirs(od, exist_ok=True)
    R = list(csv.DictReader(open(p)))
    cases, kinds = ("TGVL_64", "KHr_64"), ("piece", "att")
    # ---- q stats
    rows = []
    for c in cases:
        for kd in kinds:
            for k in range(2, 13):
                rs = [r for r in R if r["case"] == c and r["v2kind"] == kd and int(r["k"]) == k]
                if not rs:
                    continue
                row = [c, kd, k, len(rs)]
                for key in ("q_clean", "q_exact", "q_kp1", "q_km1", "A_scalar"):
                    v = [fn(r[key]) for r in rs]
                    row += [pct(v, 50), pct(v, 10), pct(v, 90)]
                row.append(float(np.mean([fn(r["q_exact"]) > 1 for r in rs])))
                rows.append(row)
    hdr = ["case", "kind", "pass k", "n"]
    for key in ("q_clean", "q_exact", "q_next", "q_prev", "A=|e1|/|d|"):
        hdr += [key + " median", key + " p10", key + " p90"]
    wcsv(os.path.join(od, "q_stats_case_kind_pass.csv"), hdr + ["frac q_exact > 1"], rows)
    rows = []
    for c in cases:
        for kd in kinds:
            rs = [r for r in R if r["case"] == c and r["v2kind"] == kd]
            for a, b in (("q_clean", "q_exact"), ("q_clean", "q_kp1"), ("q_exact", "q_kp1"), ("q_clean", "A_scalar"),
                         ("q_exact", "A_scalar"), ("q_clean", "k"), ("q_clean", "ms_t"), ("k", "ms_t")):
                x = np.array([fn(r[a]) for r in rs])
                y = np.array([fn(r[b]) for r in rs])
                m = np.isfinite(x) & np.isfinite(y)
                rows.append([c, kd, a, b, int(m.sum()), float(spearmanr(x[m], y[m])[0]), float(pearsonr(x[m], y[m])[0])])
    wcsv(os.path.join(od, "q_correlations.csv"), ["case", "kind", "a", "b", "n", "spearman", "pearson"], rows)
    # ---- amplitudes
    ah = ["case", "kind", "split", "group", "n", "solves", "rms target (sqrt median ms)", "rms net", "rms residual",
          "median |net|/|t|", "median cos(t,net)", "sum resid / sum target", "sum best-rescale resid / sum target",
          "share of net residual removable? 1 - this = amplitude part"]
    for name, keyf, order in (("amp_by_pass.csv", lambda r: "k=%s" % r["k"], None),
                              ("amp_by_qband.csv", lambda r: r["q_band"], BANDS)):
        rows = []
        for c in cases:
            for kd in kinds:
                for sp in ("train", "select", "test_rung", "test_both"):
                    g = defaultdict(list)
                    for r in R:
                        if r["case"] == c and r["v2kind"] == kd and r["split"] == sp:
                            g[keyf(r)].append(r)
                    ks = sorted(g, key=lambda s: (order.index(s) if order and s in order else int(s[2:]) if s.startswith("k=") else 99))
                    for key in ks:
                        rows.append([c, kd, sp, key] + amp_row(g[key]))
        ah2 = ah[:-1] + ["best-rescale resid / net resid"]
        wcsv(os.path.join(od, name), ah2, rows)
    # ---- slopes with CI (bootstrap over solves)
    rng = np.random.default_rng(0)
    out = {}
    for c in cases:
        for kd in kinds:
            rs = [r for r in R if r["case"] == c and r["v2kind"] == kd]
            sol = defaultdict(list)
            for r in rs:
                sol[r["solve_id"]].append(r)
            keys = list(sol)
            res = {}
            for lab, yk in (("net_vs_target", "ms_p"), ("resid_vs_target", "ms_r")):
                def slope(rr):
                    x = np.log(np.array([fn(r["ms_t"]) for r in rr]))
                    y = np.log(np.array([fn(r[yk]) for r in rr]))
                    return float(np.polyfit(x, y, 1)[0])
                s0 = slope(rs)
                bs = []
                for _ in range(2000):
                    pick = rng.integers(0, len(keys), len(keys))
                    bs.append(slope([r for i in pick for r in sol[keys[i]]]))
                res[lab] = dict(slope=s0, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                n_records=len(rs), n_solves=len(keys))
            out["%s|%s" % (c, kd)] = res
    json.dump(out, open(os.path.join(od, "slope_ci.json"), "w"), indent=1)
    # ---- fit-set loss share by pass (trainer loss = mean over cells of w_norm (y/sigma - p/sigma)^2; shares use the
    #      q-free unit per field divided by sigma_f^2 as the trainer does)
    sig = dict(rho=0.1479557923377978, mx=0.15509320373956112, my=0.20945540117091507, mz=0.1414935696372088,
               E=0.07893744754375563)
    fit = [r for r in R if r["split"] == "train"]

    def tl(r, key):          # the record's trainer-unit loss (sum over fields of ms_f / sigma_f^2) / 5 x weight
        return fn(r["weight_w"]) * sum(fn(r["%s_%s" % (key, f)]) / sig[f] ** 2 for f in sig) / 5.0
    Z = np.array([tl(r, "ms_t") for r in fit])
    Nn = np.array([tl(r, "ms_r") for r in fit])
    rows = []
    for c in cases:
        for kd in kinds:
            for k in range(2, 13):
                m = np.array([r["case"] == c and r["v2kind"] == kd and int(r["k"]) == k for r in fit])
                if m.sum():
                    rows.append([c, kd, k, int(m.sum()), float(Z[m].sum() / Z.sum()), float(Nn[m].sum() / Nn.sum()),
                                 float(np.median(Z[m]) / np.median(Z))])
    wcsv(os.path.join(od, "loss_share_fit_by_pass.csv"),
         ["case", "kind", "pass k", "n fit records", "share of zero-net loss", "share of trained-net loss",
          "median record zero-loss / fit median"], rows)
    zs = np.sort(Z)[::-1]
    conc = {("top %d%%" % q): float(zs[:max(1, int(len(zs) * q / 100))].sum() / zs.sum()) for q in (1, 5, 10, 25)}
    conc["n_fit"] = len(zs)
    json.dump(conc, open(os.path.join(od, "loss_concentration.json"), "w"), indent=1)
    print("done", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
