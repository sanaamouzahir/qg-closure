"""j4_af.py -- task AF of TO_LANE_025 section 4: closed-form fits on the records AFTER A FIRE (S-X3 of S-record).
CPU only, numpy only (no jax, no solver run).  New file; no existing file is edited.  Imported as they are: j4_sx
(load_after_fire, the reader of the S-X3 files), j4_cf (the recipe: feats, gram_full, cols, a_cols, quad_res, solve),
j4_common (boot_median), t1_geom (nrm, apply_full: the route that wrote r_lin).

Records: every step*.npz of the six S-X3 folders NIGHT/sx/sx3/<case>_N<n>/ (the two smoke folders are not read), read
with j4_sx.load_after_fire.  Per file: the fire pass (j = 0, label 'fire'), one pass after (j = 1, 'after fire 1'),
two passes after (j = 2, 'after fire 2'), where they exist.  Target e_j = u* - u_j - d_tight_j (the folders' README).
Inputs, each divided by max|d_k| per field (d_k = d_tight_j, as j4_sx.after_fire formed r_lin): d_k, d_(k-1) (the
deployed update of the previous pass), D_(k-1) (the update APPLIED at the previous pass, d + c).

  AF-0   no fit: J4a's A-L1 and LIN5 files applied as they are (c = sigma max|d_k| (W x), x = d_k, d_(k-1))
  AF-1   d_k, d_(k-1)             offsets 0, +-1        fitted on j = 1 only; j = 2 only; j = 1 and 2 together
  AF-2   d_k, D_(k-1)             offsets 0, +-1        the same three sets
  AF-3   d_k, d_(k-1), D_(k-1)    offsets 0, +-1        the same three sets
  AF-4   as AF-3                  LIN5's 19 offsets     j = 1 and 2 together
Recipe (j4_cf's): least squares on 20,000 seeded points per record, record weight 1/|e|_S^2, output scale max|d_k| per
field, normal equations per field, condition number reported, SVD (lstsq) above 1e10 (j4_cf.solve); sigma = rms of
e / max|d_k| per field over the fit records, stored with W (W = W_1 / sigma).
Score (j4_cf's): r = |e - c|_S / |e|_S per record from the FULL-field Gram (j4_cf.gram_full, j4_cf.quad_res), on the
rung left out (six folds) and on the case left out (two folds); 'in sample' (fitted on every record of the set) is
given beside them.  Per pass label: n, median, quartiles, share with r >= 1, mean saving ln(1/r) / ln(1/q_hat), and
rho = r / r(AF-0) per record with the bootstrap interval of its median (j4_common.boot_median).
CHECK, gating: the ladder's own W (fit a of NIGHT/lin/lin_W.npz) applied by j4_sx.after_fire's own route
(t1_geom.apply_full on t1_geom.feat_fields) reproduces r_lin of every row of the folders' records.csv to 1e-6, and the
rows and the file records match one to one.  If not: report/af_check.csv, done/af_check_FAILED.json, exit 5, no fit.
Writes only NIGHT/<sub> (default af): report/af_table.csv, report/af_records.csv, report/af_check.csv,
report/af_fits.csv, report/af_info.json, W/<fit>.npz, done/DONE.
    python j4_af.py --night NIGHT [--sub af] [--sx sx] [--cf NIGHT/j4a/cf] [--lin NIGHT/lin/lin_W.npz] [--workers n]"""
import argparse
import hashlib
import math
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_cf as CF  # noqa: E402  (numpy only)
import j4_sx as SX  # noqa: E402  (load_after_fire, rungs; imports hn_inloop: no jax)

TG = JC.TG
RUNGS = SX.rungs()                                       # the six rungs of S-X3
LABELS = SX.LABELS                                       # ('fire', 'after fire 1', 'after fire 2'): j = 0, 1, 2
OFF7, OFF19 = CF.offs_of((1,)), CF.OFF19
D_CH, DP_CH, DD_CH = list(range(0, 5)), list(range(5, 10)), list(range(10, 15))    # d_k, d_(k-1), D_(k-1) in F
NCOL = CF.N_BASE                                         # the superset columns that need no d_(k-2) (405)
CHECK_TOL = 1e-6
FIT_SETS = (("j1", (1,)), ("j2", (2,)), ("j12", (1, 2)))
FITS = [("AF-1", D_CH + DP_CH, OFF7, s) for s in FIT_SETS] + [("AF-2", D_CH + DD_CH, OFF7, s) for s in FIT_SETS] + \
       [("AF-3", D_CH + DP_CH + DD_CH, OFF7, s) for s in FIT_SETS] + [("AF-4", D_CH + DP_CH + DD_CH, OFF19, FIT_SETS[2])]
CH_NAME = {0: "d_k", 5: "d_(k-1)", 10: "D_(k-1)"}
LIMITS = ["88 records one pass after a fire and 18 two passes after (102 at the fire): small sets; the fits on j = 2 "
          "only rest on at most 18 records, fewer in a fold",
          "KHr_64 N = 215 has two captured attempts: its rows are n = 2 and leaving it out changes little",
          "the updates in the files are float32 (d_dep, d_tight, c, d_prev); u*, u_n and u_fire are float64; the "
          "iterates after the fire are rebuilt from the float32 updates",
          "both cases are FIT cases: no held-out case; the tests are leave-one-rung-out (6 folds) and "
          "leave-one-case-out (2 folds)",
          "the 20,000 fit points of a record are drawn with default_rng([20261124, index of the record in the sorted "
          "record list]) (j4_cf's rule with this list's own index: these records have no lin_fit index)"]


def say(m):
    JC.say("j4_af", m)


def fit_name(fit, sname):
    return "%s_%s" % (fit, sname)


def task_of(chs, offs):
    """a j4_cf task (the fields j4_cf.quad_res / apply_direct read): columns of the superset, 'max' scaling"""
    return dict(cols=CF.cols(chs, offs), cols_f=None, a_in="max", s_out="max", prod=False)


# ================================================================================================ the records
def folders(sx3):
    return [(c, N, os.path.join(sx3, "%s_N%04d" % (c, N))) for c, N in RUNGS]


def list_files(sx3):
    out = []
    for c, N, d in folders(sx3):
        if not os.path.isdir(d):
            raise SystemExit("j4_af: the S-X3 folder %s is missing" % d)
        fs = sorted(f for f in os.listdir(d) if f.startswith("step") and f.endswith(".npz"))
        out += [(c, N, os.path.join(d, f)) for f in fs]
    return out


def csv_rows(sx3):
    """{(case, N, step, k): row} of the folders' records.csv (the scalars S-record wrote from its float64 fields)"""
    out = {}
    for c, N, d in folders(sx3):
        p = os.path.join(d, "records.csv")
        if not os.path.exists(p):
            raise SystemExit("j4_af: %s is missing" % p)
        for r in JC.read_csv(p):
            if not r.get("label"):
                continue
            key = (c, N, int(float(r["step"])), int(float(r["k"])))
            if key in out:
                raise SystemExit("j4_af: %s holds %s twice" % (p, key))
            out[key] = r
    return out


G = {}


def _init(W_lad, sig_lad, files):
    G.update(W=W_lad, sig=sig_lad, index={p: i for i, (_, _, p) in enumerate(files)})


def do_file(job):
    """every record of one S-X3 file: scalars, the ladder's r by after_fire's own route, the Gram at the 20,000 seeded
    points (fit) and on the full field (score).  No field leaves the worker."""
    case, N, path = job
    z = np.load(path)
    w = np.asarray(z["w"], np.float64).reshape(-1)
    step = int(z["step"])
    w2 = w ** 2
    out = []
    for j, g in enumerate(SX.load_after_fire(path)):
        e, d = np.asarray(g["e"], np.float64), np.asarray(g["d_tight"], np.float64)
        sd = np.maximum(np.max(np.abs(d), axis=(1, 2, 3)), 1e-300)
        b = sd[:, None, None, None]
        F = np.concatenate([d / b, np.asarray(g["d_prev"], np.float64) / b, np.asarray(g["D_prev"], np.float64) / b], axis=0)
        ef = e.reshape(5, -1)
        e2f = np.einsum("fi,fi->f", ef, ef)
        ne = TG.nrm(e, w)
        # the ladder's stencil, exactly as j4_sx.after_fire formed r_lin
        cl = TG.apply_full(TG.feat_fields(d, np.asarray(g["d_prev"], np.float64), sd), G["W"], G["sig"] * sd)
        r_lad = TG.nrm(e - cl, w) / ne
        rng = np.random.default_rng([CF.SEED, 3 * G["index"][path] + j])
        P = rng.choice(ef.shape[1], size=min(CF.N_PTS, ef.shape[1]), replace=False)
        X = CF.feats(F, P, NCOL)
        S, Xe, _ = CF.gram_full(F, e, NCOL)
        out.append(dict(case=case, N=N, step=step, k=int(g["k"]), j=j, label=g["label"], file=os.path.basename(path),
                        sd=sd, w2=w2, e2f=e2f, E2=float(np.sum(w2 * e2f)), norm_e=ne, ncell=float(ef.shape[1]),
                        norm_d_tight=TG.nrm(d, w), qhat=ne / TG.nrm(e + d, w), r_ladder=r_lad,
                        S_fit=X.T @ X, Xe_fit=ef[:, P] @ X, S=S, Xe=Xe))
    return out


def load_records(a, files, W_lad, sig_lad):
    t0 = time.time()
    nw = max(1, min(int(a.workers), len(files)))
    if nw == 1:
        _init(W_lad, sig_lad, files)
        parts = [do_file(f) for f in files]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(nw, initializer=_init, initargs=(W_lad, sig_lad, files)) as pool:
            parts = pool.map(do_file, files, chunksize=1)
    recs = [r for p in parts for r in p]
    for i, r in enumerate(recs):
        r["rid"] = "%s_N%04d_s%05d_k%d" % (r["case"], r["N"], r["step"], r["k"])
    say("%d records of %d files read in %.0f s (%d workers): %s" % (
        len(recs), len(files), time.time() - t0, nw, {lb: sum(1 for r in recs if r["label"] == lb) for lb in LABELS}))
    return recs


# ================================================================================================ the gating check
def check(recs, rows, tol=CHECK_TOL):
    """the ladder's W on the file records against r_lin of records.csv, one to one"""
    out, ok = [], True
    keys = {(r["case"], r["N"], r["step"], r["k"]): r for r in recs}
    if len(keys) != len(recs):
        raise SystemExit("j4_af: two file records with the same (case, N, step, k)")
    for key in sorted(set(keys) | set(rows)):
        r, c = keys.get(key), rows.get(key)
        o = dict(case=key[0], N=key[1], step=key[2], k=key[3])
        if r is None or c is None:
            o.update(ok=False, why="in records.csv, not in the files" if r is None else "in the files, not in records.csv")
        else:
            rl = float(c["r_lin"])
            dev = abs(r["r_ladder"] - rl)
            g = dev <= tol * max(1.0, abs(rl)) and c["label"] == r["label"]
            o.update(label=r["label"], r_lin_csv=rl, r_recomputed=r["r_ladder"], dev=dev, dev_rel=dev / max(abs(rl), 1e-300),
                     norm_e_csv=float(c["norm_e"]), norm_e_recomputed=r["norm_e"],
                     norm_e_rel_dev=abs(r["norm_e"] / float(c["norm_e"]) - 1.0), ok=bool(g),
                     why="" if g else ("label %s vs %s" % (c["label"], r["label"]) if c["label"] != r["label"] else
                                       "deviation above %.0e x max(1, r_lin)" % tol))
            r["r_lin_csv"] = rl
        ok = ok and o["ok"]
        out.append(o)
    devs = [o["dev"] for o in out if "dev" in o]
    summ = dict(ok=bool(ok and out), records=len(recs), csv_rows=len(rows), compared=len(devs),
                failed=sum(1 for o in out if not o["ok"]), max_dev=max(devs) if devs else None, tol=tol,
                rule="|r - r_lin| <= tol x max(1, r_lin) on every record; rows and file records one to one",
                max_dev_by_label={lb: max([o["dev"] for o in out if o.get("label") == lb and "dev" in o] or [math.nan])
                                  for lb in LABELS})
    return out, summ


# ================================================================================================ fits and scores
def fit(train, t):
    """j4_cf.fit_chunk's accumulation for one task ('max' scaling, weight 1 / |e|_S^2) and j4_cf.solve.
    -> W_1 (sigma-1 convention, c = max|d_k| (W_1 x)), sigma, info"""
    c = t["cols"]
    nf = len(c)
    A, b, ss, nc = np.zeros((5, nf, nf)), np.zeros((5, nf)), np.zeros(5), 0.0
    ac = CF.a_cols(c, np.ones(5))
    for r in train:
        wt, s, w2 = 1.0 / r["E2"], r["sd"], r["w2"]
        Sc = r["S_fit"][np.ix_(c, c)]
        for f in range(5):
            A[f] += (wt * w2[f] * s[f] ** 2) * (ac[:, None] * Sc * ac[None, :])
            b[f] += (wt * w2[f] * s[f]) * (ac * r["Xe_fit"][f, c])
        ss += r["e2f"] / (s * s)
        nc += r["ncell"]
    W1, cd, svd = CF.solve(A, b)
    return W1, np.sqrt(ss / nc), dict(n_records=len(train), cond_max=max(cd), cond=cd, svd=bool(svd))


def r_of(r, t, W1):
    """|e - c|_S / |e|_S of one record from its full-field Gram (j4_cf.quad_res)"""
    sc = dict(a=dict(max=np.ones(5)), s=dict(max=r["sd"]))
    res = CF.quad_res(t, W1, sc, r["S"], r["Xe"], r["e2f"])
    return math.sqrt(float(np.sum(r["w2"] * res)) / r["E2"])


def folds(recs):
    """[(leave, name, test predicate)]: in sample, six rungs, two cases"""
    out = [("none (in sample)", "all", lambda r: False)]
    out += [("rung", "%s_N%04d" % (c, N), lambda r, c=c, N=N: r["case"] == c and r["N"] == N) for c, N in RUNGS]
    out += [("case", c, lambda r, c=c: r["case"] == c) for c in sorted({c for c, _ in RUNGS})]
    return out


def save_w(wdir, name, W1, sig, chs, offs, info, extra):
    """j4_cf.save_fits' format (W (1, 5, nf) = W_1 / sigma, sigma (1, 5), offs, a_in, s_out) + the input channels"""
    os.makedirs(wdir, exist_ok=True)
    p = os.path.join(wdir, "%s.npz" % name)
    np.savez(p, W=(W1 / sig[:, None])[None], sigma=sig[None],
             offs=np.array([[-1 if ax is None else ax, o] for ax, o in offs], np.int64), a_in="max", s_out="max",
             channels=np.array(chs, np.int64), inputs=np.array([CH_NAME[g] for g in chs if g in CH_NAME]),
             order="feature j = (position of the channel in `channels`) * len(offs) + offset index; channels 0-4 d_k, "
                   "5-9 d_(k-1), 10-14 D_(k-1), each over max|d_k| of its field; c = sigma max|d_k| (W x)",
             n_records=info["n_records"], cond_max=info["cond_max"], svd=info["svd"], **extra)
    return p


def run_fits(recs, a, H, af0):
    """every fit x every fold.  -> record rows (one per record, fit, leave), fit rows"""
    rows, fits = [], []
    FL = folds(recs)
    for fit_, chs, offs, (sname, js) in FITS:
        name = fit_name(fit_, sname)
        t = task_of(chs, offs)
        pool = [r for r in recs if r["j"] in js]
        for leave, fname, test in FL:
            train = [r for r in pool if not test(r)]
            held = recs if leave.startswith("none") else [r for r in recs if test(r)]
            fr = dict(fit=name, family=fit_, fit_set=sname, inputs=" ".join(CH_NAME[g] for g in chs if g in CH_NAME),
                      n_off=len(offs), features=len(t["cols"]), leave=leave, left_out=fname, n_train=len(train),
                      n_scored=len(held))
            if not train:
                fr.update(status="no record to fit on")
                fits.append(fr)
                continue
            W1, sig, info = fit(train, t)
            fr.update(status="fitted", cond_max=info["cond_max"], svd=info["svd"],
                      n_train_by_label="|".join("%s:%d" % (lb, sum(1 for r in train if r["label"] == lb)) for lb in LABELS))
            wn = name + ("" if leave.startswith("none") else "__leave_%s_%s" % (leave, fname))
            fr["W_file"] = os.path.basename(save_w(os.path.join(H, "W"), wn, W1, sig, chs, offs, info, dict(
                fit=name, leave=leave, left_out=fname)))
            fits.append(fr)
            for r in held:
                rr = r_of(r, t, W1)
                rows.append(dict(rid=r["rid"], fit=name, family=fit_, fit_set=sname, leave=leave, left_out=fname, r=rr,
                                 in_fit_set=r["j"] in js))
    return rows, fits


def load_af0(cf, lin):
    """J4a's files as they are, and the ladder's fit a: {name: (task, W_1 = W sigma)}"""
    out, sha = {}, {}
    for nm in ("A-L1", "LIN5"):
        p = os.path.join(cf, "W", "%s.npz" % nm)
        z = np.load(p)
        if str(z["a_in"]) != "max" or str(z["s_out"]) != "max" or z["W"].shape[0] != 1:
            raise SystemExit("j4_af: %s is not a one-bin stencil in the 'max' scaling" % p)
        offs = [(None if int(ax) < 0 else int(ax), int(o)) for ax, o in z["offs"]]
        W = np.asarray(z["W"][0], np.float64) * np.asarray(z["sigma"][0], np.float64)[:, None]
        if W.shape != (5, 10 * len(offs)) or not np.all(np.isfinite(W)):
            raise SystemExit("j4_af: %s: W %s for %d offsets" % (p, W.shape, len(offs)))
        out["AF-0_" + nm] = (task_of(D_CH + DP_CH, offs), W)
        sha[nm] = dict(file=os.path.abspath(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), n_off=len(offs))
    z = np.load(lin)
    Wl, sl = np.asarray(z["W_a"], np.float64), np.asarray(z["sigma"], np.float64)
    out["AF-0_ladder_fit_a"] = (task_of(D_CH + DP_CH, OFF19), Wl * sl[:, None])
    sha["ladder_lin_W"] = dict(file=os.path.abspath(lin), sha256=hashlib.sha256(open(lin, "rb").read()).hexdigest(), n_off=19)
    return out, sha, Wl, sl


# ================================================================================================ tables
def _q(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], np.float64)
    if v.size == 0:
        return 0, math.nan, math.nan, math.nan
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return int(v.size), float(q1), float(md), float(q3)


def saving(r, qhat):
    """ln(1/r) / ln(1/q_hat) (t1_geom.derived's rule); None when it is not defined"""
    if not (r > 0 and 0 < qhat < 1 and math.isfinite(r) and math.isfinite(qhat)):
        return None
    return math.log(1.0 / r) / math.log(1.0 / qhat)


def stats(g):
    """g: record rows (r, qhat, rho_AL1, rho_LIN5) of one cell"""
    rr = [x["r"] for x in g]
    n, q1, md, q3 = _q(rr)
    sv = [x["saving"] for x in g if x["saving"] is not None]
    o = dict(n=n, r_median=md, r_q1=q1, r_q3=q3, share_r_ge_1=(sum(1 for x in rr if x >= 1.0) / float(n) if n else math.nan),
             saving_mean=(float(np.mean(sv)) if sv else math.nan), saving_n=len(sv), qhat_median=_q([x["qhat"] for x in g])[2])
    for ref in ("AL1", "LIN5"):
        m, lo, hi = JC.boot_median([x["rho_" + ref] for x in g])
        o.update({"rho_%s_median" % ref: m, "rho_%s_lo" % ref: lo, "rho_%s_hi" % ref: hi})
    return o


def tables(recs, frows, af0r):
    """af_records rows (one per record, fit, leave) and af_table rows (per fit, leave, scope, pass label)"""
    by = {r["rid"]: r for r in recs}
    out = []
    for nm, rs in af0r.items():                          # AF-0: no fit, so no fold: every record once
        for rid, rr in rs.items():
            out.append(dict(rid=rid, fit=nm, family="AF-0", fit_set="-", leave="none (no fit)", left_out="-", r=rr,
                            in_fit_set=False))
    out += frows
    for x in out:
        r = by[x["rid"]]
        x.update(case=r["case"], N=r["N"], step=r["step"], k=r["k"], j=r["j"], label=r["label"], qhat=r["qhat"],
                 norm_e=r["norm_e"], norm_d_tight=r["norm_d_tight"], r_lin_csv=r.get("r_lin_csv"),
                 r_AF0_AL1=af0r["AF-0_A-L1"][x["rid"]], r_AF0_LIN5=af0r["AF-0_LIN5"][x["rid"]])
        x["rho_AL1"], x["rho_LIN5"] = x["r"] / x["r_AF0_AL1"], x["r"] / x["r_AF0_LIN5"]
        x["saving"] = saving(x["r"], r["qhat"])
    cols = ["rid", "case", "N", "step", "k", "j", "label", "fit", "family", "fit_set", "leave", "left_out", "in_fit_set", "r",
            "rho_AL1", "rho_LIN5", "saving", "qhat", "norm_e", "norm_d_tight", "r_AF0_AL1", "r_AF0_LIN5", "r_lin_csv"]
    out = [dict((k, x.get(k)) for k in cols) for x in out]
    tab = []
    keys = []
    for x in out:
        k = (x["fit"], x["family"], x["fit_set"], x["leave"])
        if k not in keys:
            keys.append(k)
    scopes = [("all", lambda x: True)] + [("case " + c, lambda x, c=c: x["case"] == c) for c in sorted({c for c, _ in RUNGS})] + \
             [("rung %s N %d" % (c, N), lambda x, c=c, N=N: x["case"] == c and x["N"] == N) for c, N in RUNGS]
    for k in keys:
        gk = [x for x in out if (x["fit"], x["family"], x["fit_set"], x["leave"]) == k]
        for sname, sf in scopes:
            for lb in LABELS:
                g = [x for x in gk if x["label"] == lb and sf(x)]
                if not g:
                    continue
                tab.append(dict(dict(fit=k[0], family=k[1], fit_set=k[2], leave=k[3], scope=sname, label=lb,
                                     in_fit_set=g[0]["in_fit_set"]), **stats(g)))
    return out, tab


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--night", required=True)
    p.add_argument("--sub", default="af")
    p.add_argument("--sx", default="sx")
    p.add_argument("--sx3", help="the folder that holds the six S-X3 folders (default NIGHT/<sx>/sx3)")
    p.add_argument("--cf")
    p.add_argument("--lin")
    p.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    p.add_argument("--tol", type=float, default=CHECK_TOL)
    a = p.parse_args(argv)
    H = os.path.join(a.night, a.sub)
    sx3 = a.sx3 or os.path.join(a.night, a.sx, "sx3")
    cf = a.cf or os.path.join(a.night, "j4a", "cf")
    lin = a.lin or os.path.join(a.night, "lin", "lin_W.npz")       # hn_inloop.child_cmd's path of the ladder's fit a
    for s in ("report", "done", "W"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("done already")
        return 0
    t0 = time.time()
    af0, sha, Wl, sl = load_af0(cf, lin)
    files = list_files(sx3)
    rows = csv_rows(sx3)
    say("%d S-X3 files, %d rows in the records.csv of the six folders" % (len(files), len(rows)))
    recs = load_records(a, files, Wl, sl)
    chk, summ = check(recs, rows, a.tol)
    JC.write_csv(os.path.join(H, "report", "af_check.csv"), chk, ["case", "N", "step", "k", "label", "ok", "why", "r_lin_csv",
                 "r_recomputed", "dev", "dev_rel", "norm_e_csv", "norm_e_recomputed", "norm_e_rel_dev"])
    say("CHECK (the ladder's W reproduces r_lin of records.csv): %s; %d compared, largest deviation %s, by label %s" % (
        "OK" if summ["ok"] else "FAILED", summ["compared"], summ["max_dev"], summ["max_dev_by_label"]))
    if not summ["ok"]:
        JC.wjson(os.path.join(H, "done", "af_check_FAILED.json"), summ)
        say("STOP: the check failed on %d of %d records (report/af_check.csv): no fit" % (summ["failed"], len(chk)))
        return 5
    JC.wjson(os.path.join(H, "done", "af_check.json"), summ)
    af0r = {nm: {r["rid"]: r_of(r, t, W) for r in recs} for nm, (t, W) in af0.items()}
    # the quadratic form against the direct route, on the ladder's stencil (the scoring path is the right one)
    qdev = max(abs(af0r["AF-0_ladder_fit_a"][r["rid"]] - r["r_ladder"]) / max(1.0, r["r_ladder"]) for r in recs)
    if not qdev <= 1e-6:
        JC.wjson(os.path.join(H, "done", "af_check_FAILED.json"), dict(summ, ok=False, quad_form_vs_direct=qdev))
        say("STOP: the full-field quadratic form differs from the direct application by %.3g" % qdev)
        return 5
    frows, fits = run_fits(recs, a, H, af0)
    out, tab = tables(recs, frows, af0r)
    JC.write_csv(os.path.join(H, "report", "af_records.csv"), out)
    JC.write_csv(os.path.join(H, "report", "af_table.csv"), tab)
    cols = ["fit", "family", "fit_set", "inputs", "n_off", "features", "leave", "left_out", "n_train", "n_train_by_label",
            "n_scored", "status", "cond_max", "svd", "W_file"]
    JC.write_csv(os.path.join(H, "report", "af_fits.csv"), fits, cols)
    JC.wjson(os.path.join(H, "report", "af_info.json"), dict(
        records={lb: sum(1 for r in recs if r["label"] == lb) for lb in LABELS},
        records_by_rung={"%s_N%04d" % (c, N): {lb: sum(1 for r in recs if r["label"] == lb and r["case"] == c and r["N"] == N)
                                               for lb in LABELS} for c, N in RUNGS},
        files=len(files), check=summ, quad_form_vs_direct_max_rel_dev=qdev, stencils_read=sha, sx3=os.path.abspath(sx3),
        fits=len([f for f in fits if f["status"] == "fitted"]), fits_without_records=[f for f in fits if f["status"] != "fitted"],
        svd_used=[(f["fit"], f["leave"], f["left_out"]) for f in fits if f.get("svd")], limits=LIMITS,
        columns=dict(r="|e - c|_S / |e|_S of the record with the fit that did NOT see its rung (leave 'rung') or its case "
                       "(leave 'case'); 'none (in sample)': fitted on every record of the fit set",
                     share_r_ge_1="share of the records with r >= 1 (the correction makes the error larger)",
                     saving_mean="mean of ln(1/r) / ln(1/q_hat) over the records where it is defined (saving_n)",
                     rho_AL1="r / r of AF-0 with J4a's A-L1 on the same record; rho_LIN5 likewise with J4a's LIN5; "
                             "*_lo, *_hi = the 95 % bootstrap interval of the median (j4_common.boot_median)",
                     in_fit_set="whether records of this pass label are in the fit's set (j1 / j2 / j12)",
                     scope="all records / one case / one rung"),
        wall_s=time.time() - t0))
    open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    say("done: %d record rows, %d table rows, %d fits, %.0f s -> %s" % (len(out), len(tab), len(fits), time.time() - t0,
                                                                          os.path.join(H, "report")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
