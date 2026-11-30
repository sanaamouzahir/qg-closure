"""lin_fit.py -- HERMES night J1, first task: the closed-form linear stencil LIN (spec v4.1 section 3; Test 1's Q8).
CPU only, numpy only.  Nothing is trained; no solver is run.

LIN: c = s_k (W x), x = d_k and d_(k-1) over max|d_k| per field at the centre and offsets +-1, +-4, +-8 along each
axis (190 features), s_k = sigma_f max|d_k|_f with sigma = arm A's plan meta (Test 1's s_k).  Least squares with record
weight 1/|e|_S^2 and 20,000 seeded points per record: t1_geom.normal_eq_terms / solve_W unchanged, the point draw is
t1_run.pass1's (default_rng([seed, record index]), seed 20261124 = Test 1's).
Fits (records of FIT cases, 'train' steps n % 5 != 0 only):
  a        first gate-open
  b        first gate-open and later
  c_<C>    first gate-open, FIT case C left out (four fits)
Every non-sealed record is then scored with every fit on the full field: r = |e - c|_S / |e|_S, and r_proj with the
run time's zero-mean projection of c per field (v2_unroll.correction).  Q1..Q7 (t1_geom.quantities) per record give
Anderson depth 1 (r_AA), qhat, |e|_S; CONSISTENCY STOP (exit 7): |e|_S, qhat and r_AA must equal Test 1's
test1_records.csv on every record to 1e-8 relative (same data, same formulas).
    python lin_fit.py --data D --plan P --sel S --test1 T1CSV --out O [--workers 16]
Writes only under --out: lin_W.npz, lin_fitinfo.json, lin_records.csv, t2_r_by_band_lin.csv, lin_check.json, DONE."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hn_common as H  # noqa: E402

TG = H.TG
N_PTS = 20000
SEED = 20261124
CONS_TOL = 1e-8


def say(m):
    H.say("lin_fit", m)


def fit_keys(r):
    """the fits a record enters (train steps of FIT cases only)"""
    if r["_split"] != "train":
        return []
    ks = ["b"]
    if r["_it"] == "first":
        ks.append("a")
        ks += ["c_" + c for c in H.FIT if c != r["case"]]
    return ks


def all_keys():
    return ["a", "b"] + ["c_" + c for c in H.FIT]


# ------------------------------------------------------------------------------------------------ workers
G = {}


def _init(data, sigma, seed):
    G.update(data=data, sigma=np.asarray(sigma, np.float64), seed=int(seed))


def _fields(r, s_cache):
    """t1_run._fields unchanged in substance"""
    z = np.load(os.path.join(G["data"], r["rec_file"]))
    if r["step_file"] not in s_cache:
        s = np.load(os.path.join(G["data"], r["step_file"]))
        s_cache.clear()
        s_cache[r["step_file"]] = (np.asarray(s["ustar"], np.float64), np.asarray(s["w"], np.float64))
    us, w = s_cache[r["step_file"]]
    u, d, dp = (np.asarray(z["u"], np.float64), np.asarray(z["d_tight"], np.float64),
                np.asarray(z["d_prev"], np.float64))
    e = us - u - d
    sd = np.maximum(np.max(np.abs(d), axis=(1, 2, 3)), 1e-300)
    return e, d, dp, w, sd, G["sigma"] * sd


def pass1(group):
    out, AB, cache = [], {}, {}
    for idx, r in group:
        e, d, dp, w, sd, s = _fields(r, cache)
        o = TG.quantities(e, d, dp, w)
        o["_idx"] = idx
        out.append(o)
        ks = fit_keys(r)
        if ks:
            rng = np.random.default_rng([G["seed"], idx])
            P = rng.choice(e[0].size, size=min(N_PTS, e[0].size), replace=False)
            A, b = TG.normal_eq_terms(TG.feat_fields(d, dp, sd), e, s, w, P)
            for key in ks:
                if key not in AB:
                    AB[key] = [np.zeros_like(A), np.zeros_like(b), 0]
                AB[key][0] += A
                AB[key][1] += b
                AB[key][2] += 1
    return out, AB


def apply_many(x10, Ws, s):
    """{key: c} with c_f = s_f (W_f x) for every W of Ws in ONE sweep of the 190 shifted fields (= t1_geom.apply_full)"""
    c = {k: np.zeros((W.shape[0],) + x10.shape[1:]) for k, W in Ws.items()}
    j = 0
    for g in range(x10.shape[0]):
        for ax, o in TG.offsets():
            xs = x10[g] if ax is None else np.roll(x10[g], -o, axis=ax)
            for k, W in Ws.items():
                c[k] += W[:, j][:, None, None, None] * xs[None]
            j += 1
    return {k: s[:, None, None, None] * v for k, v in c.items()}


def zero_mean(c):
    return c - np.mean(c.reshape(c.shape[0], -1), axis=1)[:, None, None, None]


def pass2(args):
    group, Ws = args
    out, cache = [], {}
    for idx, r in group:
        e, d, dp, w, sd, s = _fields(r, cache)
        ne = TG.nrm(e, w)
        cs = apply_many(TG.feat_fields(d, dp, sd), Ws, s)
        o = {"_idx": idx}
        for k, c in cs.items():
            o["r_lin_" + k] = TG.nrm(e - c, w) / ne
            o["r_lin_%s_proj" % k] = TG.nrm(e - zero_mean(c), w) / ne
        out.append(o)
    return out


# ------------------------------------------------------------------------------------------------ main
def load_records(data, sel_csv):
    idx_rows = H.read_csv(os.path.join(data, "record_index.csv"))
    pick = {(p["case"], str(int(p["rung"])), str(int(p["n"])), str(int(p["k"]))): p["pick"] for p in H.read_csv(sel_csv)}
    recs, groups, skipped = [], {}, {}
    for i, r in enumerate(idx_rows):
        if H.is_sealed(r["case"]):
            skipped[r["case"]] = skipped.get(r["case"], 0) + 1
            continue
        if H.role_of(r["case"]) not in ("FIT", "SELECT"):
            raise SystemExit("lin_fit: case %s is neither FIT nor SELECT nor sealed: STOP" % r["case"])
        pk = pick.get((r["case"], str(int(r["rung"])), str(int(r["n"])), str(int(r["k"]))))
        if pk not in ("first", "random"):
            raise SystemExit("lin_fit: record %s has no net-off pick" % r["rid"])
        r["_split"] = H.split_of(r["case"], r["n"])
        r["_it"] = "first" if pk == "first" else "later"
        q = H.fnum(r["q_phi"])
        recs.append(dict(rid=r["rid"], case=r["case"], N=int(r["rung"]), step=int(r["n"]), k=int(r["k"]),
                         role=H.role_of(r["case"]), split=r["_split"], iteration=r["_it"], q_k=q,
                         band=TG.band_of(q) or "", _i=i))
        groups.setdefault(r["step_file"], []).append((len(recs) - 1, r))
    return recs, list(groups.values()), skipped


def consistency(recs, t1csv):
    t1 = {r["rid"]: r for r in H.read_csv(t1csv)}
    bad = []
    for r in recs:
        q = t1.get(r["rid"])
        if q is None:
            bad.append((r["rid"], "not in Test 1"))
            continue
        for a, b in (("norm_e", "norm_e"), ("qhat", "qhat"), ("r_AA", "r_AA")):
            x, y = r[a], H.fnum(q[b])
            if not abs(x / y - 1.0) <= CONS_TOL:
                bad.append((r["rid"], "%s %.12g vs Test 1 %.12g" % (a, x, y)))
        r["r_lin_test1"] = H.fnum(q["r_lin"])
    return bad


def main(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "DONE")):
        say("done already")
        return 0
    sigma = json.load(open(a.plan))["meta"]["target_norm"]["sigma"]
    recs, groups, skipped = load_records(a.data, a.sel)
    say("records %d (sealed skipped %s), steps %d" % (len(recs), skipped, len(groups)))
    import multiprocessing as mp
    pool = mp.Pool(a.workers, initializer=_init, initargs=(a.data, sigma, SEED)) if a.workers > 0 else None
    if pool is None:
        _init(a.data, sigma, SEED)
    imap = pool.imap_unordered if pool is not None else (lambda fn, it, chunksize=1: map(fn, it))
    AB = {}
    try:
        for done, (out, ab) in enumerate(imap(pass1, groups, chunksize=1)):
            for o in out:
                recs[o.pop("_idx")].update({k: o[k] for k in ("norm_e", "norm_d", "qhat", "r_AA", "r_1", "cos_e_d",
                                                               "cos_d_dprev", "a")})
            for k, (A, b, n) in ab.items():
                if k not in AB:
                    AB[k] = [np.zeros_like(A), np.zeros_like(b), 0]
                AB[k][0] += A
                AB[k][1] += b
                AB[k][2] += n
            if (done + 1) % 200 == 0:
                say("pass 1: %d / %d steps (%.0f s)" % (done + 1, len(groups), time.time() - t0))
        bad = consistency(recs, a.test1)
        if bad:
            H.write_csv(os.path.join(a.out, "lin_consistency_failures.csv"), [dict(rid=x, why=y) for x, y in bad])
            say("CONSISTENCY FAILED on %d records vs Test 1 (e.g. %s): STOP" % (len(bad), bad[:3]))
            return 7
        say("consistency OK: |e|_S, qhat, r_AA equal Test 1 on %d records (to %g)" % (len(recs), CONS_TOL))
        Ws, info = {}, {}
        for k in all_keys():
            A, b, n = AB[k]
            Ws[k] = TG.solve_W(A, b)
            info[k] = dict(n_records=n, cond=[float(np.linalg.cond(A[f])) for f in range(A.shape[0])])
        np.savez(os.path.join(a.out, "lin_W.npz"), sigma=np.asarray(sigma, np.float64),
                 **{"W_" + k: v for k, v in Ws.items()})
        say("fits: %s" % {k: v["n_records"] for k, v in info.items()})
        for out in imap(pass2, [(g, Ws) for g in groups], chunksize=1):
            for o in out:
                recs[o.pop("_idx")].update(o)
        t2 = time.time()
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    cols = ["rid", "case", "N", "step", "k", "role", "split", "iteration", "q_k", "band", "qhat", "norm_e", "norm_d",
            "a", "cos_e_d", "cos_d_dprev", "r_1", "r_AA", "r_lin_test1"]
    for k in all_keys():
        cols += ["r_lin_" + k, "r_lin_%s_proj" % k]
    H.write_csv(os.path.join(a.out, "lin_records.csv"), recs, cols)
    rows = H.r_by_band_rows(recs, "r_AA", "AA1", "-")
    for k in all_keys():
        rows += H.r_by_band_rows(recs, "r_lin_" + k, "LIN_" + k, "-")
        rows += H.r_by_band_rows(recs, "r_lin_%s_proj" % k, "LIN_%s_proj" % k, "-")
    H.write_csv(os.path.join(a.out, "t2_r_by_band_lin.csv"), rows, H.BY_BAND_COLS)
    # the brief's check: LIN on held-out steps must reproduce Test 1's 0.04-0.06 (band 0.6-1, first gate-open)
    chk = []
    for c in H.FIT:
        g = [r for r in recs if r["case"] == c and r["split"] == "val" and r["iteration"] == "first"
             and H.in_band(r["q_k"], "0.6-1")]
        chk.append(dict(case=c, n=len(g), r_lin_b=H.quart([r["r_lin_b"] for r in g])[2],
                        r_lin_a=H.quart([r["r_lin_a"] for r in g])[2],
                        r_lin_test1=H.quart([r["r_lin_test1"] for r in g])[2],
                        r_AA=H.quart([r["r_AA"] for r in g])[2]))
    ok = all(math.isfinite(x["r_lin_a"]) and x["r_lin_a"] <= 0.10 for x in chk if x["n"] >= 5)
    json.dump(dict(rule="per FIT case, val steps, first gate-open, band 0.6-1: median r_lin_a <= 0.10 (Test 1: "
                        "0.04-0.06 pooled); r_lin_test1 = Test 1's own stencil on the same records",
                   ok=ok, rows=chk, fitinfo=info, sigma=sigma, seed=SEED, n_points=N_PTS, wall_s=time.time() - t0,
                   pass2_s=t2 - t0, commit=a.commit), open(os.path.join(a.out, "lin_check.json"), "w"), indent=1)
    json.dump(info, open(os.path.join(a.out, "lin_fitinfo.json"), "w"), indent=1)
    for x in chk:
        say("check %s: n %d r_lin_a %.4g r_lin_b %.4g Test1-stencil %.4g r_AA %.4g" % (
            x["case"], x["n"], x["r_lin_a"], x["r_lin_b"], x["r_lin_test1"], x["r_AA"]))
    if not ok:
        say("LIN CHECK FAILED (median r_lin_a > 0.10 on a FIT case's val steps): STOP")
        return 8
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%c") + "\n")
    say("done in %.0f s" % (time.time() - t0))
    return 0


def cli(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--sel", required=True)
    p.add_argument("--test1", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--commit", default="")
    return main(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(cli())
