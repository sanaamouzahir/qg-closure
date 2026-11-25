"""t2_core.py -- Test 2 (DRAFT spec SPEC_test2_net_first_gate_20261125): the pure-numpy pieces.  No jax at import.

Definitions are the existing code's, imported or restated with the source named (never re-derived):
  records   arm A's net-off records with pick 'first' in sel/selected_passes_netoff.csv (= Test 1's first gate-open
            iteration, t1_run.main's join on (case, rung, n, k))
  split     Test 1 Q8: step index n % 5 != 0 -> 'fit', n % 5 == 0 -> 'held'
  bands     t1_geom.BANDS on the stored q_phi (Test 1's q_k), plus '0.6-1' and 'all'
  S norm    |a|_S = sqrt(sum_f w_f^2 sum_i a_f(i)^2), w = the step file's stop-norm weights (t1_geom.ip / v2_unroll.wnorm)
  target    t = (u* - u_k - d_k) / max|d_k|_f  (the q-free column y_fd_tight, n2v2_names.TARGET_COLUMN); y = t / sigma_f
  scale     s_k = sigma_f max|d_k|_f  (v2_unroll.pass_inputs); c = s_k (y_hat - mean_f y_hat) at run time (correction)
  loss E    per record and field W_rf = (w_q / wm) kappa_f, kappa_f = 5N (w_f sigma_f max|d_f|)^2 / |d_k|_S^2
            (n2v2_train.loss_weights_of), w_q = min(1, max(q, 1e-2)) (n2v2_train.weight_of), wm = FIT mean w_q;
            then (1/5N) sum_f W_rf sum_i (y - y_hat)^2 = (w_q / wm) |e - c|_S^2 / |d_k|_S^2
  r_net     |e - c|_S / |e|_S;  rho = r qhat;  sav = ln(1/r) / ln(1/qhat)  (t1_geom.derived)
"""
import csv
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
T1 = os.path.join(S5, "test1_geometry_20261124")
if T1 not in sys.path:
    sys.path.insert(0, T1)
import t1_geom as TG  # noqa: E402

BANDS = [b[0] for b in TG.BANDS] + ["0.6-1", "all"]
T1_COLS = ("r_1", "r_10", "r_AA", "r_AA5", "r_lin", "r_lin_band", "qhat", "norm_e", "q_k")
RAW_META = dict(target_norm=dict(rule="dmax", sigma=[1.0] * 5), consts=[[0.0] * 4, [1.0] * 4],
                extra_inputs=dict(names=["pass_k", "member_flag", "log2_dt_over_h"], channels=[23, 24, 25],
                                  mu=[0.0] * 3, sd=[1.0] * 3))
SCAL = (("sd", 5), ("w", 5), ("ss", 5), ("c4", 4), ("e3", 3))


def say(tag, m):
    import time
    print("[%s %s] %s" % (tag, time.strftime("%H:%M:%S"), m), flush=True)


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, cols=None):
    cols = cols or list(rows[0].keys())
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("%.10g" % v if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    os.replace(tmp, p)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def split_of(n):
    """Test 1 Q8 (and Part II SM8): steps whose index is divisible by 5 are held out"""
    return "held" if int(n) % 5 == 0 else "fit"


def in_band(q, b):
    if b == "all":
        return True
    if b == "0.6-1":
        return math.isfinite(q) and 0.6 <= q < 1.0
    return TG.band_of(q) == b


# ------------------------------------------------------------------------------------------------ records
def first_records(index_rows, sel_rows):
    """the first gate-open records (pick 'first'), t1_run.main's join; every record must have a net-off pick"""
    pick = {(p["case"], str(int(p["rung"])), str(int(p["n"])), str(int(p["k"]))): p["pick"] for p in sel_rows}
    out = []
    for r in index_rows:
        key = (r["case"], str(int(r["rung"])), str(int(r["n"])), str(int(r["k"])))
        pk = pick.get(key)
        if pk not in ("first", "random"):
            raise SystemExit("t2: record %s has no net-off pick" % r["rid"])
        if pk == "first":
            out.append(r)
    return out


def plan_rows(firsts):
    """index rows of the Test 2 data: split by step, a row number per split file (record order kept)"""
    rows, cnt = [], {"fit": 0, "held": 0}
    for r in firsts:
        sp = split_of(r["n"])
        q = fnum(r["q_phi"])
        rows.append(dict(rid=r["rid"], case=r["case"], N=int(r["rung"]), step=int(r["n"]), k=int(r["k"]), split=sp,
                         row=cnt[sp], q_k=q, band=TG.band_of(q) or "", step_file=r["step_file"], rec_file=r["rec_file"],
                         ch19=r["ch19"], ch20=r["ch20"], ch21=r["ch21"], ch22=r["ch22"], ch23=r["ch23"], ch25=r["ch25"]))
        cnt[sp] += 1
    return rows, cnt


def key_of(r):
    return (r["case"], str(int(r["N"])), str(int(r["step"])), str(int(r["k"])))


# ------------------------------------------------------------------------------------------------ norms / loss E
def nrm(a, w):
    return TG.nrm(a, w)


def mean_floor(e, w):
    """|mean_f e|_S / |e|_S: the part of e no zero-mean correction can remove (the run time projects c to zero mean)"""
    m = np.mean(e.reshape(e.shape[0], -1), axis=1)[:, None, None, None] * np.ones_like(e)
    return nrm(m, w) / nrm(e, w)


def wq_of(q):
    """n2v2_train.weight_of: min(1, max(q, 1e-2)) on the record's plain rate"""
    return float(min(1.0, max(float(q), 1e-2)))


def kappa_e(w, sigma, sd, nd, ncell):
    """n2v2_train.loss_weights_of: kappa_f = 5N (w_f sigma_f sd_f)^2 / |d_k|_S^2"""
    w, sigma, sd = (np.asarray(x, np.float64).reshape(5) for x in (w, sigma, sd))
    return 5.0 * ncell * (w * sigma * sd) ** 2 / (float(nd) ** 2)


def loss_weights(S, sigma, wm=None):
    """W (n, 5) float64 = (w_q / wm) kappa_f for the scalar table S (dict of arrays); wm = mean w_q of S when None"""
    wq = np.array([wq_of(q) for q in S["q_k"]])
    wm = float(np.mean(wq)) if wm is None else float(wm)
    K = np.stack([kappa_e(S["w"][i], sigma, S["sd"][i], S["nd"][i], S["ncell"][i]) for i in range(len(wq))])
    return (wq / wm)[:, None] * K, wm


def standardise(c4, e3, consts, extra):
    """C (n, 7) float32: the 4 constants (c - mu) / sd and the 3 extra (x - mu) / sd (v2_unroll.pass_inputs)"""
    mu, sd = np.asarray(consts[0], np.float64), np.asarray(consts[1], np.float64)
    me, se = np.asarray(extra["mu"], np.float64), np.asarray(extra["sd"], np.float64)
    return np.concatenate([(np.asarray(c4, np.float64) - mu) / sd, (np.asarray(e3, np.float64) - me) / se],
                          axis=1).astype(np.float32)


class Scaled(object):
    """lazy float32 view y = t * inv (per field) of a (n, 5, ...) float64 memmap t: the trained target y = t / sigma.
    train.fit / n2v2_train._to_dev only take len(), shape and [idx]"""

    def __init__(self, base, inv):
        self.base = base
        self.inv = np.asarray(inv, np.float64).reshape(5)
        self.shape = tuple(base.shape)
        self.dtype = np.dtype(np.float32)
        self.ndim = len(self.shape)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        t = np.asarray(self.base[idx], dtype=np.float64)
        b = self.inv[:, None, None, None] if t.ndim == self.ndim - 1 else self.inv[None, :, None, None, None]
        return (t * b).astype(np.float32)


# ------------------------------------------------------------------------------------------------ scalar tables
def scal_cols():
    out = []
    for n, k in SCAL:
        out += ["%s%d" % (n, i) for i in range(k)]
    return out


def to_table(rows):
    """prep rows (csv dicts) -> dict of arrays"""
    S = {}
    for n, k in SCAL:
        S[n] = np.array([[fnum(r["%s%d" % (n, i)]) for i in range(k)] for r in rows], np.float64)
    for c in ("q_k", "nd", "ne", "qhat", "ncell", "qg", "q_in", "r_zm_floor"):
        S[c] = np.array([fnum(r[c]) for r in rows], np.float64)
    S["row"] = np.array([int(r["row"]) for r in rows], np.int64)
    return S


def load_scalars(run):
    """every prep/<case>.csv merged; per split, the rows in file-row order"""
    rows = []
    d = os.path.join(run, "prep")
    for f in sorted(os.listdir(d)):
        if f.endswith(".csv"):
            rows += read_csv(os.path.join(d, f))
    out = {}
    for sp in ("fit", "held"):
        rs = sorted([r for r in rows if r["split"] == sp], key=lambda r: int(r["row"]))
        if [int(r["row"]) for r in rs] != list(range(len(rs))):
            raise SystemExit("t2: prep rows of split %s are not 0..n-1 (a case missing?)" % sp)
        out[sp] = (rs, to_table(rs))
    return out


def fit_meta(S_fit):
    """the v2 'from scratch' normalisation on the FIT records (v2_net.norm_meta): consts / extra (mu, sd + 1e-12) of the
    raw scalars, sigma = rms of the q-free target per field over FIT records and cells"""
    sys.path.insert(0, os.path.join(S5, "v2_trainer_20261122"))
    import v2_net as VN
    ss = np.sum(S_fit["ss"], axis=0)
    n = float(np.sum(S_fit["ncell"]))
    return VN.norm_meta(S_fit["c4"], np.sqrt(ss / n), S_fit["e3"])


# ------------------------------------------------------------------------------------------------ tables
def quart(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], np.float64)
    if v.size == 0:
        return 0, math.nan, math.nan, math.nan
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return int(v.size), float(q1), float(md), float(q3)


def derived(r, net):
    """rho and sav of r_<net> (t1_geom.derived's formulas on this record's qhat)"""
    o = {"qhat": r["qhat"], "r_x": r["r_" + net]}
    TG.derived(o, ("r_x",))
    r["rho_" + net], r["sav_" + net] = o["rho_x"], o["sav_x"]
    return r


def frac_lt(a, b):
    p = [(x, y) for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y)]
    return (sum(1 for x, y in p if x < y) / float(len(p))) if p else math.nan, len(p)


def by_band(recs, nets, cases):
    """per net x split x band x case: n and quartiles of r_net, rho_net, sav_net; medians of the Test 1 columns on the SAME
    records; fraction r_net < r_AA and r_net < r_lin"""
    out = []
    for net in nets:
        for sp in ("held", "fit"):
            for b in BANDS:
                for c in list(cases) + ["all"]:
                    g = [r for r in recs if r["split"] == sp and in_band(r["q_k"], b) and (c == "all" or r["case"] == c)]
                    if not g:
                        continue
                    row = dict(net=net, split=sp, band=b, case=c, n_records=len(g))
                    for col in ("r_%s" % net, "rho_%s" % net, "sav_%s" % net, "r_%s_unproj" % net):
                        n, q1, md, q3 = quart([r[col] for r in g])
                        nm = col.replace("_%s" % net, "_net")
                        row.update({nm + "_q1": q1, nm + "_median": md, nm + "_q3": q3})
                    for col in ("r_AA", "r_AA5", "r_lin", "r_lin_band", "r_1", "r_10", "qhat", "r_zm_floor"):
                        row[col + "_median"] = quart([r[col] for r in g])[2]
                    row["frac_net_lt_AA"], row["n_pairs_AA"] = frac_lt([r["r_" + net] for r in g], [r["r_AA"] for r in g])
                    row["frac_net_lt_lin"], row["n_pairs_lin"] = frac_lt([r["r_" + net] for r in g],
                                                                         [r["r_lin"] for r in g])
                    out.append(row)
    return out


def reading(rows, net):
    """the reading fixed in advance (spec section 6): held-out, band 0.6-1, all cases, medians"""
    def get(sp):
        for r in rows:
            if r["net"] == net and r["split"] == sp and r["band"] == "0.6-1" and r["case"] == "all":
                return r
        return None
    h, f = get("held"), get("fit")
    if h is None:
        return None
    rn, ra, rl = h["r_net_median"], h["r_AA_median"], h["r_lin_median"]
    gap = (rn / f["r_net_median"]) if (f is not None and f["r_net_median"] > 0) else math.nan
    return dict(net=net, n=h["n_records"], r_net=rn, r_AA=ra, r_lin=rl, r_zm_floor=h["r_zm_floor_median"],
                frac_net_lt_AA=h["frac_net_lt_AA"], passes_bar=bool(rn <= ra), at_linear_ceiling=bool(rn <= rl),
                r_net_fit=(f["r_net_median"] if f else math.nan), gap_held_over_fit=gap,
                gap_flag=bool(math.isfinite(gap) and gap > 1.25))
