"""hq_tables.py -- tables + summary plots from hq_scan's per_record.csv (laptop, numpy/matplotlib only, no records read).
Groups: case x split x rung x kind x clean-q band; never pooled across cases.
  python hq_tables.py <per_record.csv> <out dir>"""
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np

BANDS = ["q(0.2,0.4]", "q(0.4,0.6]", "q(0.6,0.8]", "q(0.8,0.9]", "q(0.9,0.97]", "q(0.97,1]", "q(1,inf]"]


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def med(rs, k):
    v = [fnum(r.get(k)) if not isinstance(r.get(k), float) else r.get(k) for r in rs]
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def wev(rs, rk="ms_r", tk="ms_t"):
    num = den = 0.0
    for r in rs:
        w, a, b = fnum(r.get("weight_w")), fnum(r.get(rk)), fnum(r.get(tk))
        if None in (w, a, b):
            return None
        num += w * a
        den += w * b
    return 1.0 - num / den if den > 0 else None


def wmean(rs, k):
    num = den = 0.0
    for r in rs:
        w, a = fnum(r.get("weight_w")), fnum(r.get(k))
        if w is None or a is None:
            return None
        num += w * a
        den += w
    return num / den if den > 0 else None


def f(x, fmt="%.3g"):
    return "-" if x is None else (fmt % x)


COLS = [("n", None), ("solves", None), ("steps", None), ("EV_w", "ev"), ("EV_scheme_norm", "ev:ms_r_scheme:ms_t_scheme"),
        ("med err after/before net (scheme norm)", "err_after_net_over_before"), ("mse_net_w", "wm:ms_r"), ("mse_zero_w", "wm:ms_t"),
        ("EV_q=q_exact", "ev:ms_r_qexact"), ("EV_q=q_next", "ev:ms_r_qnext"), ("EV_q=0.3", "ev:ms_r_q03"),
        ("EV_q=0.5", "ev:ms_r_q05"), ("EV_q=0.9", "ev:ms_r_q09"),
        ("med q_clean", "q_clean"), ("med q_next", "q_kp1"), ("med q_exact", "q_exact"),
        ("med A=|e1|/|d|", "A_scalar"), ("med q/(1-q)", "A_picard_qclean"), ("med rms/max d", "rms_dhat"),
        ("med rms t", "rms_t"), ("med cos(t,d)", "cos_t_dhat"), ("med beta_t", "beta_t"), ("med beta_net", "beta_p"),
        ("med cos(t,net)", "cos_t_p"), ("med |net|/|t|", "amp_p_over_t"), ("med best rescale", "proj_t_on_p"),
        ("med d/nu", "D_over_nu"), ("med label tol/|e1|", "label_noise_ratio"), ("med k", "k"), ("med k/npass", "pl_kpos"),
        ("med cos(d,dprev)", "cos_d_dprev")]


def row_of(rs):
    out = []
    for nm, k in COLS:
        if nm == "n":
            out.append(str(len(rs)))
        elif nm == "solves":
            out.append(str(len(set(r["solve_id"] for r in rs))))
        elif nm == "steps":
            out.append(str(len(set(r["sample"] for r in rs))))
        elif k == "ev":
            out.append(f(wev(rs)))
        elif k.startswith("ev:"):
            parts = k.split(":")
            out.append(f(wev(rs, parts[1], parts[2]) if len(parts) == 3 else wev(rs, parts[1])))
        elif k.startswith("wm:"):
            out.append(f(wmean(rs, k[3:])))
        else:
            out.append(f(med(rs, k)))
    return out


FIELDS = ("rho", "mx", "my", "mz", "E")


def scheme_weights(rows):
    """the scheme's field weights w_f (Prob3D.norm = sqrt(sum_f w_f^2 |a_f|^2)), recovered per case by non-negative least
    squares from the records' own |d_k| (scalar nd) and the stored d_k / max|d_k| channels (rms, max per field); the
    fit residual is reported (it must be at round-off: the norm has fixed weights per run)"""
    from scipy.optimize import nnls
    out = {}
    for case in sorted(set(r["case"] for r in rows)):
        rs = [r for r in rows if r["case"] == case]
        X = np.array([[fnum(r["sd_" + x]) ** 2 * fnum(r["ncell"]) * fnum(r["rms_dhat_" + x]) ** 2 for x in FIELDS] for r in rs])
        y = np.array([fnum(r["nd"]) ** 2 for r in rs])
        sc = X.max(0)
        c, _ = nnls(X / sc, y)
        w2 = c / sc
        rel = np.abs(np.sqrt(X @ w2) / np.sqrt(y) - 1.0)
        out[case] = dict(w=np.sqrt(w2).tolist(), fit_rel_err_max=float(rel.max()), n=len(rs))
    return out


def add_derived(rows, W):
    for r in rows:
        w = W[r["case"]]["w"]
        a = [w[i] ** 2 * fnum(r["sd_" + x]) ** 2 for i, x in enumerate(FIELDS)]
        r["ms_t_scheme"] = sum(a[i] * fnum(r["ms_t_" + x]) for i, x in enumerate(FIELDS))
        r["ms_r_scheme"] = sum(a[i] * fnum(r["ms_r_" + x]) for i, x in enumerate(FIELDS))
        r["err_after_net_over_before"] = math.sqrt(r["ms_r_scheme"] / r["ms_t_scheme"]) if r["ms_t_scheme"] > 0 else None
        sdm = max(fnum(r["sd_" + x]) for x in ("mx", "my", "mz"))
        r["mom_over_E_maxd"] = sdm / fnum(r["sd_E"])
        r["beta_t_mom"] = float(np.mean([fnum(r["beta_t_" + x]) for x in ("mx", "my", "mz")]))
        r["beta_p_mom"] = float(np.mean([fnum(r["beta_p_" + x]) for x in ("mx", "my", "mz")]))


def main(p, od):
    rows = [r for r in load(p) if "error" not in r or r.get("error") in ("", "not recorded")]
    W = scheme_weights(rows)
    add_derived(rows, W)
    import json
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "scheme_norm_weights.json"), "w") as fh:
        json.dump(W, fh, indent=1)
    keys = list(rows[0].keys())
    with open(os.path.join(od, "..", "per_record.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("not recorded" if r.get(k) in (None, "") else r.get(k)) for k in keys})
    use = [r for r in rows if r.get("usable_fd") == "1"]
    os.makedirs(od, exist_ok=True)
    g = defaultdict(list)
    for r in use:
        g[(r["case"], r["split"], int(r["N"]), r["v2kind"], r["q_band"])].append(r)
    hdr = ["case", "split", "rung", "kind", "q band"] + [c for c, _ in COLS]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    csvrows = [hdr]
    order = {"train": 0, "select": 1, "test_rung": 2, "test_both": 3}
    for key in sorted(g, key=lambda k: (k[0], order[k[1]], k[2], k[3], BANDS.index(k[4]) if k[4] in BANDS else 99)):
        vals = [key[0], key[1], "N%d" % key[2], key[3], key[4]] + row_of(g[key])
        lines.append("| " + " | ".join(vals) + " |")
        csvrows.append(vals)
    with open(os.path.join(od, "table_case_split_rung_kind_qband.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(od, "table_case_split_rung_kind_qband.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows(csvrows)
    # per solve (the independent unit inside a cell)
    gs = defaultdict(list)
    for r in use:
        gs[(r["case"], r["split"], int(r["N"]), r["v2kind"], r["solve_id"])].append(r)
    hs = ["case", "split", "rung", "kind", "solve", "route", "n", "q_clean list", "q_exact list", "A list", "rms/max d list",
          "EV_w", "med cos(t,net)", "med |net|/|t|"]
    sl = ["| " + " | ".join(hs) + " |", "|" + "---|" * len(hs)]
    for key in sorted(gs, key=lambda k: (k[0], order[k[1]], k[2], k[3], k[4])):
        rs = sorted(gs[key], key=lambda r: int(r["k"]))
        sl.append("| " + " | ".join([key[0], key[1], "N%d" % key[2], key[3], key[4].split("/")[-2] + "/" + key[4].split("/")[-1],
                                     rs[0].get("target_route", ""), str(len(rs)),
                                     " ".join(f(fnum(r["q_clean"]), "%.2f") for r in rs),
                                     " ".join(f(fnum(r["q_exact"]), "%.2f") for r in rs),
                                     " ".join(f(fnum(r["A_scalar"]), "%.2f") for r in rs),
                                     " ".join(f(fnum(r["rms_dhat"]), "%.3f") for r in rs),
                                     f(wev(rs)), f(med(rs, "cos_t_p")), f(med(rs, "amp_p_over_t"))]) + " |")
    with open(os.path.join(od, "table_per_solve.md"), "w") as fh:
        fh.write("\n".join(sl) + "\n")
    print("groups %d, solves %d, usable %d of %d rows" % (len(g), len(gs), len(use), len(rows)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
