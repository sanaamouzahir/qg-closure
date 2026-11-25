"""t1_run.py -- Test 1 driver (spec SPEC_test1_target_geometry_20261124).  CPU only; no training; no solver.

    identity  --data D --plan P --out O           the spec's 10-record check FIRST (raw |u* - u - d_k|_S vs |s_k y_k|_S
                                                  to 1e-6, s_k and the channels from the trainer's own
                                                  v2_unroll.pass_inputs); exit 5 = STOP
    main      --data D --plan P --sel S --census C --out O --workers W --seed SEED
              pass 1 (all records): Q1..Q7 + Q8 normal equations on FIT steps (n % 5 != 0; 20,000 seeded points/record)
              solve W (all bands; per band), pass 2 (held-out steps n % 5 == 0): r_lin on the full field
              -> test1_records.csv, test1_by_band.csv, test1_step_rates.csv, TEST1_REPORT.md, q8_W.npz, run_meta.json
Records are streamed (one step group per task); nothing is written outside --out."""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import t1_geom as TG  # noqa: E402

N_PTS = 20000
SAMPLE_COLS = ("a", "cos_e_d", "cos_d_dprev", "qhat", "a_mono", "h", "gamma", "g2_d", "g2_dprev") + TG.R_COLS
ID_COLS = ("rid", "case", "N", "step", "k", "first_gate_open", "pick", "class", "q_k", "band", "q8_split",
           "d_over_floor", "q7_flag", "norm_e", "norm_d", "norm_dprev")


def say(m):
    print("[t1 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return math.nan


def load_rec(data, r):
    s = np.load(os.path.join(data, r["step_file"]))
    z = np.load(os.path.join(data, r["rec_file"]))
    return s, z


# ------------------------------------------------------------------------------------------------ identity (spec 2)
def identity(a):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    sys.path.insert(0, os.path.join(os.path.dirname(CODE), "v2_trainer_20261122"))
    import v2_unroll as U
    meta = json.load(open(a.plan))["meta"]
    sigma = np.asarray(meta["target_norm"]["sigma"], np.float64)
    rows = read_csv(os.path.join(a.data, "record_index.csv"))[:10]
    out, ok = [], True
    for r in rows:
        s, z = load_rec(a.data, r)
        u, d, dp, us = (np.asarray(z["u"], np.float64), np.asarray(z["d_tight"], np.float64),
                        np.asarray(z["d_prev"], np.float64), np.asarray(s["ustar"], np.float64))
        w = np.asarray(s["w"], np.float64)
        ch, sk, _c, _e = U.pass_inputs(meta, jnp.asarray(d), jnp.asarray(dp), jnp.asarray(u), jnp.asarray(s["S_u"]),
                                       np.ones(u.shape[1:]), 1.4, float(s["h"]), (1.0, 1.0, 1.0), 0.5, int(r["k"]),
                                       float(s["dt"]))
        ch, sk = np.asarray(ch), np.asarray(sk)
        y = (us - u - d) / sk[:, None, None, None]                       # the trainer's target e_k / s_k
        e_raw = us - u - d
        n_raw = math.sqrt(float(np.sum((w * w) * e_raw * e_raw)))       # independent formula
        n_code = float(U.wnorm(jnp.asarray(sk[:, None, None, None] * y), jnp.asarray(w)))
        sd = sk / sigma                                                   # max|d_k| per field, from the code's s_k
        d_reb, dp_reb = ch[0:5] * sd[:, None, None, None], ch[5:10] * sd[:, None, None, None]
        sd_mine = np.max(np.abs(d), axis=(1, 2, 3))
        x_mine = TG.feat_fields(d, dp, sd_mine)
        rel = abs(n_raw - n_code) / n_raw
        rd = float(np.max(np.abs(d_reb - d)) / np.max(np.abs(d)))
        rp = float(np.max(np.abs(dp_reb - dp)) / np.max(np.abs(dp)))
        rx = float(np.max(np.abs(x_mine - ch[0:10])))
        rs = float(np.max(np.abs(sigma * sd_mine - sk) / sk))
        good = rel <= 1e-6 and rd <= 1e-12 and rp <= 1e-12 and rx <= 1e-12 and rs <= 1e-14
        ok = ok and good
        out.append(dict(rid=r["rid"], norm_raw=n_raw, norm_s_y=n_code, rel=rel, d_k_rebuild_rel=rd,
                        d_km1_rebuild_rel=rp, channels_0_9_maxabs=rx, s_k_rel=rs, ok=good))
        say("identity %s rel %.3e d %.1e dprev %.1e ch %.1e s %.1e -> %s" % (r["rid"], rel, rd, rp, rx, rs, good))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "identity_check.json"), "w") as fh:
        json.dump(dict(ok=ok, sigma=sigma.tolist(), records=out,
                       rule="|u*-u_k-d_k|_S (numpy) == |s_k y_k|_S (v2_unroll.wnorm, s_k from v2_unroll.pass_inputs) to 1e-6"),
                  fh, indent=1)
    if not ok:
        say("IDENTITY FAILED: STOP")
        return 5
    say("identity OK on %d records" % len(out))
    return 0


# ------------------------------------------------------------------------------------------------ workers
G = {}


def _init(data, sigma, seed):
    G.update(data=data, sigma=np.asarray(sigma, np.float64), seed=int(seed))


def _fields(r, s_cache):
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
    """one step group: Q1..Q7 per record; Q8 normal-equation sums for FIT-step records (band 'all' and its band)"""
    out, AB, cache = [], {}, {}
    for idx, r in group:
        e, d, dp, w, sd, s = _fields(r, cache)
        o = TG.quantities(e, d, dp, w)
        o["_idx"] = idx
        out.append(o)
        if r["_split"] == "fit":
            rng = np.random.default_rng([G["seed"], idx])
            P = rng.choice(e[0].size, size=min(N_PTS, e[0].size), replace=False)
            A, b = TG.normal_eq_terms(TG.feat_fields(d, dp, sd), e, s, w, P)
            for key in ("all", r["_band"]):
                if key is None:
                    continue
                if key not in AB:
                    AB[key] = [np.zeros_like(A), np.zeros_like(b), 0]
                AB[key][0] += A
                AB[key][1] += b
                AB[key][2] += 1
    return out, AB


def pass2(args):
    group, Ws = args
    out, cache = [], {}
    for idx, r in group:
        e, d, dp, w, sd, s = _fields(r, cache)
        x10 = TG.feat_fields(d, dp, sd)
        ne = TG.nrm(e, w)
        o = {"_idx": idx}
        o["r_lin"] = TG.nrm(e - TG.apply_full(x10, Ws["all"], s), w) / ne
        Wb = Ws.get(r["_band"])
        o["r_lin_band"] = TG.nrm(e - TG.apply_full(x10, Wb, s), w) / ne if Wb is not None else math.nan
        out.append(o)
    return out


# ------------------------------------------------------------------------------------------------ tables
def quart(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], np.float64)
    if v.size == 0:
        return 0, math.nan, math.nan, math.nan
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    return int(v.size), float(q1), float(md), float(q3)


def num_cols(recs):
    skip = set(ID_COLS) - {"q_k", "d_over_floor", "norm_e", "norm_d", "norm_dprev"}
    cols = []
    for k in recs[0]:
        if k in skip or k.startswith("_"):
            continue
        cols.append(k)
    return cols


def by_band(recs, cases):
    cols = num_cols(recs)
    bands = [b[0] for b in TG.BANDS] + ["0.6-1", "all"]
    sel_b = {b[0]: (lambda r, b=b[0]: r["band"] == b) for b in TG.BANDS}
    sel_b["0.6-1"] = lambda r: (math.isfinite(r["q_k"]) and 0.6 <= r["q_k"] < 1.0)
    sel_b["all"] = lambda r: True
    rows = []
    for b in bands:
        for it in ("first", "later"):
            for c in list(cases) + ["all"]:
                g = [r for r in recs if sel_b[b](r) and (r["first_gate_open"] == (it == "first"))
                     and (c == "all" or r["case"] == c)]
                if not g:
                    continue
                for col in cols:
                    n, q1, md, q3 = quart([r[col] for r in g])
                    rows.append(dict(band=b, iteration=it, case=c, column=col, n_records=len(g), n=n, q1=q1,
                                     median=md, q3=q3))
    return rows


def step_rates(recs, census):
    by = {(r["case"], str(int(r["rung"])), str(int(r["n"]))): r for r in census}
    out, miss = [], []
    for r in recs:
        if not r["first_gate_open"]:
            continue
        c = by.get((r["case"], str(r["N"]), str(r["step"])))
        if c is None:
            miss.append(dict(case=r["case"], N=r["N"], step=r["step"]))
            continue
        rates = [x for x in json.loads(c["rates"]) if x is not None]
        out.append(dict(case=r["case"], N=r["N"], step=r["step"], k_first=r["k"], q_first=r["q_k"],
                        q_max_step=max(rates) if rates else math.nan, max_rate_from2=fnum(c["max_rate_from2"]),
                        plain_passes=int(c["passes"]), reason=c["reason"], reject_pass=c["reject_pass"],
                        census_class=c["class"], **{"class": r["class"]}))
    return out, miss


def write_step_rates(out, recs, census_csv):
    """test1_step_rates.csv whenever any step joins the census (job 30398998 wrote nothing because 244 of 2,757 steps
    were missing from the census given: the aprime_1 census lacks arm A's added rungs); the steps that do not join are
    listed in test1_step_rates_missing.csv"""
    sr, miss = step_rates(recs, read_csv(census_csv))
    if sr:
        write(os.path.join(out, "test1_step_rates.csv"), sr)
    if miss:
        write(os.path.join(out, "test1_step_rates_missing.csv"), miss)
    say("step rates: %d steps joined, %d missing (census %s)" % (len(sr), len(miss), census_csv))
    return sr, miss


def write(p, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(p, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("%.10g" % v if isinstance(v, float) else v) for k, v in r.items() if k in cols})


# ------------------------------------------------------------------------------------------------ main
def main(a):
    t0 = time.time()
    meta = json.load(open(a.plan))["meta"]
    sigma = meta["target_norm"]["sigma"]
    idx_rows = read_csv(os.path.join(a.data, "record_index.csv"))
    sel = read_csv(a.sel)
    pick = {(p["case"], str(int(p["rung"])), str(int(p["n"])), str(int(p["k"]))): p["pick"] for p in sel}
    recs, groups = [], {}
    for i, r in enumerate(idx_rows):
        key = (r["case"], str(int(r["rung"])), str(int(r["n"])), str(int(r["k"])))
        pk = pick.get(key)
        if pk not in ("first", "random"):
            raise SystemExit("t1: record %s has no net-off pick in %s" % (r["rid"], a.sel))
        q = fnum(r["q_phi"])
        n = int(r["n"])
        r["_band"] = TG.band_of(q)
        r["_split"] = "held" if n % 5 == 0 else "fit"
        recs.append(dict(rid=r["rid"], case=r["case"], N=int(r["rung"]), step=n, k=int(r["k"]),
                         first_gate_open=(pk == "first"), pick=pk, **{"class": r["twin_class"]}, q_k=q,
                         band=r["_band"] or "", q8_split=r["_split"], d_over_floor=fnum(r["d_over_floor"]),
                         q7_flag="exact (plain history, first gate-open)" if pk == "first" else "later iteration"))
        groups.setdefault(r["step_file"], []).append((i, r))
    # the first-pick record of each step must be its smallest k (bn_select.netoff_passes: first = cand[0])
    bad = 0
    for g in groups.values():
        ks = sorted(int(r["k"]) for _, r in g)
        first = [int(r["k"]) for i, r in g if recs[i]["first_gate_open"]]
        bad += int(first != [ks[0]])
    nfirst = sum(r["first_gate_open"] for r in recs)
    say("records %d (first %d, later %d), steps %d, first-pick != min k in %d steps"
        % (len(recs), nfirst, len(recs) - nfirst, len(groups), bad))
    G_list = list(groups.values())
    import multiprocessing as mp
    AB = {}
    pool = mp.Pool(a.workers, initializer=_init, initargs=(a.data, sigma, a.seed)) if a.workers > 0 else None
    if pool is None:                                     # serial (laptop tests: one process)
        _init(a.data, sigma, a.seed)
    imap = pool.imap_unordered if pool is not None else (lambda fn, it, chunksize=1: map(fn, it))
    try:
        done = 0
        for out, ab in imap(pass1, G_list, chunksize=1):
            for o in out:
                recs[o.pop("_idx")].update(o)
            for k, (A, b, n) in ab.items():
                if k not in AB:
                    AB[k] = [np.zeros_like(A), np.zeros_like(b), 0]
                AB[k][0] += A
                AB[k][1] += b
                AB[k][2] += n
            done += 1
            if done % 200 == 0:
                say("pass 1: %d / %d steps (%.0f s)" % (done, len(G_list), time.time() - t0))
        t1 = time.time()
        Ws, fitinfo = {}, {}
        for k, (A, b, n) in AB.items():
            Ws[k] = TG.solve_W(A, b)
            fitinfo[k] = dict(n_records=n, cond=[float(np.linalg.cond(A[f])) for f in range(A.shape[0])])
        say("Q8 fits: %s" % {k: v["n_records"] for k, v in fitinfo.items()})
        np.savez(os.path.join(a.out, "q8_W.npz"), **{"W_" + k: v for k, v in Ws.items()})
        held = [[(i, r) for i, r in g if r["_split"] == "held"] for g in G_list]
        held = [(g, Ws) for g in held if g]
        for out in imap(pass2, held, chunksize=1):
            for o in out:
                recs[o.pop("_idx")].update(o)
        t2 = time.time()
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    for r in recs:
        r.setdefault("r_lin", math.nan)
        r.setdefault("r_lin_band", math.nan)
        TG.derived(r)
    cols = list(ID_COLS) + [c for c in SAMPLE_COLS] + [p + c[2:] for c in TG.R_COLS for p in ("rho_", "sav_")]
    write(os.path.join(a.out, "test1_records.csv"), recs, cols)
    cases = sorted({r["case"] for r in recs})
    bb = by_band([{k: r[k] for k in cols} for r in recs], cases)
    write(os.path.join(a.out, "test1_by_band.csv"), bb)
    sr, miss = write_step_rates(a.out, recs, a.census)
    miss = len(miss)
    wall = time.time() - t0
    rm = dict(seed=a.seed, n_points=N_PTS, workers=a.workers, wall_s=wall, pass1_s=t1 - t0, pass2_s=t2 - t1,
              q8_fits=fitinfo, sigma=sigma, records=len(recs), first=nfirst, steps=len(groups), first_not_min_k=bad,
              step_rates_joined=len(sr), step_rates_missing=miss, commit=a.commit)
    with open(os.path.join(a.out, "run_meta.json"), "w") as fh:
        json.dump(rm, fh, indent=1)
    import t1_report
    t1_report.write_report(a.out, rm)
    say("done in %.0f s" % wall)
    return 0


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("identity", "main"))
    p.add_argument("--data", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sel")
    p.add_argument("--census")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--commit", default="")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    return identity(a) if a.phase == "identity" else main(a)


if __name__ == "__main__":
    sys.exit(cli())
