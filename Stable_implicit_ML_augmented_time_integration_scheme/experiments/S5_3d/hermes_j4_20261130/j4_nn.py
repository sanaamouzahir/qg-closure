"""j4_nn.py -- NN-OOL: a pointwise network in place of A-L1's linear map, OUT OF LOOP (no solver), on R-1's records.
Sanaa's direct order (1 Dec 2026): "use same inputs and outputs, everything same but with the network, on that same
training data (out of loop)".  New file; no existing file is edited (j4_sf / j4_cf / j4_data / j4_common imported as
they are).  Writes only NIGHT/$NN_SUB (default nn_ool; 1 Dec ~21:30: the sub-folder is the env variable NN_SUB, read
the same way by j4_nn.slurm, which refuses an existing non-empty folder that is not this job's own).

WHAT IS THE SAME AS A-L1 / R-1 (read from j4_cf.fit_chunk, j4_cf.scales, j4_sf.fit_step):
  inputs   per grid point, the 70 features of A-L1: d_k and d_(k-1) of the 5 fields at offsets 0, +-1 in x, y, z
           (j4_cf.cols(range(10), offs_of((1,))), A-L1's column order), each field's d_k and d_(k-1) divided by THAT
           field's max|d_k| (the stored x19 channels 0-9; scaling 'max', a_in = ones)
  output   c_f = max|d_k,f| * y_f (s_out 'max'); target e = u* - u_k - d_k (the stored t times max|d_k|)
  loss     A-L1's: least squares, NO L_log (A-L1's task has no 'irls'; L_log was only L-L3 / C-2 / C-5):
             L = sum over fit records r of (1 / |e_r|_S^2) sum_f w_f^2 sum_{p in P_r} (e_f(p) - c_f(p))^2
           P_r = the same 20,000 points per record as the closed-form fits (default_rng([20261124, seed_index(rid)]),
           j4_data.seed_index of D1's merged index, as j4_sf), |e_r|_S over the full field.  The record-uniform batch
           (B records drawn uniformly) makes the expected batch loss proportional to this L.
  records  R-1's: A-L1's 2,505 fit records (FIT5, first and later, steps n % 5 != 0) + D1's fit split of KHk0p048_64 and
           TGVk0p4_64, first and later (181 + 126 + 193 + 127) = 3,132; j4_sf's universe, held-out guard and EXPECTED
           counts, unchanged (gating, exit 5).  Never in training: the V steps (n % 5 == 0) of every fit case, D1's held
           split, and every record of TGVk0p252_64 and KHk0p0336_64.
WHAT CHANGES: the map.  One network with 5 outputs, pointwise (shared over points), on the same 70 scaled features:
  g(x) = W3 silu(W2 silu(W1 x + b1) + b2) + b3, widths 70 -> 32 -> 32 -> 5 (3,493 trained parameters), float32.
  Four arms, three seeds each (NP, NS: A-L1's loss; LP, LS: the same arms with L_log, Sanaa's order 1 Dec ~15:40):
    NP  ("network alone")    y = g(x)                       -- the network REPLACES W x
    NS  ("network + R-1")    y = W_R1 x + g(x), W_R1 frozen  -- W_R1 = the closed form on the same 3,132 records (in
                                                              float64), last layer of g zero at the start: step 0 = R-1
    LP / LS  = NP / NS with the loss L_log of the J4b trainings (j4_model.loss_of 'log', delta 0.02, reused as is):
             mean over the batch's records of 1/2 ln(r^2 + delta^2), r^2 = |e - c|_S^2 / |e|_S^2 on the record's sampled
             points (the r j4_cf.irls reads); everything else equal
  Adam (b1 0.9, b2 0.999, eps 1e-8; j4_model's), cosine 2e-3 -> 2e-5, 20,000 steps, batch 8 records x 20,000 points.
  The kept network = the last step (no selection on V: the V rows of the table stay out of sample).
GATES (exit 5, nothing trained):
  (a) j4_sf's held-out guard and the per-case counts (3,132 = 2,505 + 181 + 126 + 193 + 127; D1's TGVk0p4_64: its fit
      split only, by the prep csv's split column).
  (b) REPRODUCTION: the network's own data path (the cached float32 features at the sampled points, the float64 targets
      and the per-record weights) with the MLP replaced by the linear layer and solved in closed form on A-L1's records
      must return J4a's A-L1: max|W1 - W1(J4a)| / max|W1(J4a)| <= GATE_TOL = 1e-10 (W1 = W sigma, j4_sf's measure), and the record
      count equal to J4a's fit_info.json.  The cache is lossless (float32 x19 values: asserted exactly).
  (c) PATH: the full-field evaluation path (the 70 features by periodic rolls on the device) with A-L1's W equals
      j4_cf.apply_direct on 3 V + 3 H records, max and L2 relative difference <= 1e-12.
  (d) MEMORY (exit 6, 2 Dec 2026, FROM_LANE_089): every compiled program of the training phase (step_fn of the four
      arms) lowered and compiled at the real shapes; resident device bytes (the validation set) + the largest program's
      argument + output + temp - alias bytes (XLA memory_analysis) <= 0.5 x the card (46068 MiB), and no cache byte on
      the card; the numbers go to done/nn_mem_gate.json.
TABLE (record only): every V and H record of the universe (j4_sf's: CF2's sources + D1's), full field: r = |e - c|_S /
|e|_S, r per field (fields 0-4), the high-wavenumber shares (j4_cf's columns), for A-L1 (J4a's file), R-1 (the closed
form here; S-fit's R-1.npz compared when present, record only) and the twelve networks; then j4_common.cell_rows (CF2's
A10 rows: per set, case, iteration, k-bin, band; rho median with its 95 % bootstrap interval) against A-L1 AND against
R-1, and j4_sf.field_rows per field against both.
Disk: the bytes the job will write are computed first; above 10 GB it refuses (exit 2).  The feature cache lives in host RAM
only (17.5 GB float32 + 2.5 GB float64 at 3,132 x 20,000 points; never on the card since FROM_LANE_089, never on disk);
each step's 8 records are sent to the card (batch_of); rebuilt after a requeue.
Resume: every training checkpoints every 1,000 steps and on SIGTERM / SIGUSR1 (state.pkl; the job requeues itself).
    python j4_nn.py all  --night NIGHT [--cf CF] [--cf2 CF2] [--workers n] [--smoke]
    python j4_nn.py plan --night NIGHT                                     (counts, bytes, arms; writes nothing)"""
import argparse
import hashlib
import math
import os
import pickle
import re
import signal
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sf as SF  # noqa: E402  (no jax at import)

CF, JD, JC, J = SF.CF, SF.JD, SF.JC, SF.J
SUB = "nn_ool"                                            # the default output sub-folder (env NN_SUB overrides)
SUB_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def sub_of():
    """the output sub-folder of NIGHT: env NN_SUB, default "nn_ool"; one plain path component (j4_nn.slurm checks the
    same rule)"""
    v = os.environ.get("NN_SUB", "") or SUB
    if not SUB_RE.match(v) or v in (".", ".."):
        say("STOP: NN_SUB=%r is not one plain folder name" % v)
        raise SystemExit(2)
    return v


AL1_SHA_PREFIX = "084780b8"                               # J4a's A-L1.npz (j4_sf.slurm's guard)
DISK_CAP = 10.0e9
# Gate (b) tolerance, 1e-10 (was SF.REPRO_TOL = 1e-12; raised on Sanaa's direct go, 1 Dec 2026). Why: kappa(normal matrix)
# ~= 8.2e4 (j4_cf fit_info), machine eps 2.2e-16 -> order-of-summation bound ~= 2e-11; observed 3.3e-12 on job 31253260
# (FROM_LANE_084); a wrong record/scaling/point shows ~1e-4.  j4_sf's REPRO_TOL and gates (a), (c) are unchanged.
GATE_TOL = 1e-10
PATH_TOL, PATH_N = 1e-12, 3
AL1_COLS, OFF7 = SF.AL1_COLS, SF.OFF7
NFEAT = len(AL1_COLS)                                     # 70
assert NFEAT == 70
WIDTHS = (32, 32)
# id, R-1 frozen under the network, loss.  'lsq' = A-L1's least squares; 'log' = L_log of the J4b trainings (j4_model.loss_of
# 'log', delta 0.02: mean over the batch's records of 1/2 ln(r^2 + delta^2), r^2 = |e - c|_S^2 / |e|_S^2 on the record's
# sampled points, as j4_cf.irls reads r) -- Sanaa's order, 1 Dec ~15:40
ARMS = (("NP", False, "lsq"), ("NS", True, "lsq"), ("LP", False, "log"), ("LS", True, "log"))
DELTA = 0.02                                              # j4_model BASE delta (FINAL_TRAINING_DESIGN section 4)
LOG_CFG = dict(loss="log", delta=DELTA)
SEEDS = (0, 1, 2)
STEPS, BATCH = 20000, 8
LR0, LR1 = 2.0e-3, 2.0e-5                                 # j4_model.LR0, LR1
B1, B2, EPS = 0.9, 0.999, 1e-8                            # j4_model.B1, B2, EPS
CKPT_EVERY, KEEP_EVERY, LOG_EVERY, VAL_EVERY, VAL_N = 1000, 5000, 100, 1000, 64
SMOKE = dict(steps=60, val_every=20, ckpt_every=20, keep_every=40, log_every=10, val_n=4, seeds=(0,))
STOP = {"flag": False}
FIELD_COLS = SF.REC_F_COLS                                # j4_common.REC_COLS + r_f0..r_f4


def say(m):
    print("[j4_nn %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def _on_term(sig, frm):
    STOP["flag"] = True


def n_params(widths=WIDTHS):
    w = (NFEAT,) + tuple(widths) + (5,)
    return int(sum(w[i] * w[i + 1] + w[i + 1] for i in range(len(w) - 1)))


def names(seeds=SEEDS):
    return ["%s_s%d" % (arm, s) for arm, _, _ in ARMS for s in seeds]


def skip_of(name):
    return {x[0]: x[1] for x in ARMS}[name.split("_")[0]]


def loss_kind(name):
    return {x[0]: x[2] for x in ARMS}[name.split("_")[0]]


# ================================================================================================ paths and guards
def job_dir(a):
    return os.path.join(a.night, sub_of())


def reads(a):
    return SF.reads(a) + [os.path.join(a.night, "sfit"), os.path.join(a.night, "d1", "prep")]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    sub = sub_of()
    if h != os.path.realpath(os.path.join(a.night, sub)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, sub))
        raise SystemExit(2)


def planned_bytes(n_eval, n_models, n_train, steps, n_par=None):
    """an upper bound of what the job writes (bytes): per-record csv rows, A10 / field tables, training states,
    kept parameters, curves, logs"""
    n_par = n_params() if n_par is None else n_par
    per_state = 3 * (n_par * 4 + 70 * 5 * 8) + 4096       # params + Adam m, v + the frozen W
    rec = n_eval * n_models * 1500
    a10 = 2 * n_models * 2 * 12 * 2 * 4 * 4 * 1500        # 2 refs x models x sets x cases x its x k-bins x bands
    fields = 2 * n_models * 2 * 12 * 2 * 1500
    train = n_train * (2 * per_state + (steps // KEEP_EVERY + 2) * per_state + (steps // LOG_EVERY + 1) * 200)
    parts = n_eval * n_models * 1500
    return int(rec + a10 + fields + train + parts + 50e6)


# ================================================================================================ data: the fit cache
def universe_and_fit(a, expected=None):
    """j4_sf's universe (CF2's sources + D1's four), R-1's fit list, held-out guard and counts.  -> (recs, specs, fitr,
    seeds, info); raises SystemExit(5) on a guard / count failure, SystemExit(2) when inputs are missing"""
    recs, specs = SF.universe(a)
    expected = SF.EXPECTED if expected is None else expected
    info = {}
    bad, n = SF.held_out_guard(recs, SF.fit_of_r1)
    nh = sum(1 for r in recs if r["case"] in JC.HSET)
    info["held_out_guard"] = dict(n=n, n_problems=len(bad), problems=bad[:20], held_out_records_in_universe=nh)
    if bad or not nh:
        info["why"] = "held-out guard: %d problems (held-out records in the universe: %d)" % (len(bad), nh)
        raise _Gate(info)
    cr = SF.counts(recs, SF.fit_of_r1)
    ca = SF.counts(recs, CF._fit())
    want_a = {k: v for k, v in expected.items() if k[0] in JC.FIT5}
    info["counts"] = dict(r1={"%s|%s" % k: v for k, v in sorted(cr.items())}, r1_total=sum(cr.values()),
                          al1_total=sum(ca.values()), expected_total=sum(expected.values()))
    if cr != expected or ca != want_a:
        info["why"] = "record counts differ from EXPECTED: %s" % {"%s|%s" % k: (cr.get(k), expected.get(k)) for k in
                                                                  sorted(set(cr) | set(expected)) if cr.get(k) != expected.get(k)}
        raise _Gate(info)
    mi = SF.merged_index(a)
    if not os.path.exists(os.path.join(mi, "record_index.csv")):
        info["why"] = "D1's merged index %s/record_index.csv missing" % mi
        raise _Gate(info, 2)
    seeds = JD.seed_index(mi)
    fitr = sorted((r for r in recs if SF.fit_of_r1(r)), key=lambda r: r["rid"])
    miss = [r["rid"] for r in fitr if r["rid"] not in seeds]
    if miss:
        info["why"] = "%d fit records not in the seed index (e.g. %s)" % (len(miss), miss[:3])
        raise _Gate(info, 2)
    info.update(seed_index=os.path.join(mi, "record_index.csv"), seed_index_sha256=SF.SC.sha256(os.path.join(mi, "record_index.csv")),
                sources=specs)
    return recs, specs, fitr, seeds, info


class _Gate(Exception):
    def __init__(self, info, rc=5):
        Exception.__init__(self, info.get("why"))
        self.info, self.rc = info, rc


def _build_one(r):
    """one fit record through A-L1's own sampling: -> (rid, X float32 (n, 70), T float64 (n, 5) = e / max|d_k| at the
    points, om (5,) = w_f^2 max|d_k,f|^2 / |e|_S^2, A = X^T X (70, 70), XT (5, 70) = T^T X, kq = |e|_S^2 on the points /
    |e|_S^2 on the field (L_log's denominator: r on the points)), all from the CACHED X"""
    F, e, _x, _rms, _hp = CF._fields(r)
    w2 = r["w"] ** 2
    ef = e.reshape(5, -1)
    e2f = np.einsum("fi,fi->f", ef, ef)
    E2 = float(np.sum(w2 * e2f))
    CF._ne_check(r, E2)
    rng = np.random.default_rng([CF.SEED, CF.G["seeds"][r["rid"]]])
    P = rng.choice(ef.shape[1], size=min(CF.N_PTS, ef.shape[1]), replace=False)
    X64 = CF.feats(F, P)[:, AL1_COLS]
    X32 = X64.astype(np.float32)
    if not np.array_equal(X32.astype(np.float64), X64):
        raise RuntimeError("j4_nn: the features of %s are not float32-exact (the cache would not be lossless)" % r["rid"])
    sd = np.asarray(r["sd"], np.float64)
    T = (ef[:, P] / sd[:, None]).T.copy()
    om = (1.0 / E2) * w2 * sd * sd                        # j4_cf.fit_chunk: wt (1/E2) * w2 * s^2, s = max|d_k| ('max')
    Xd = X32.astype(np.float64)
    kq = float(np.sum(w2 * np.einsum("fi,fi->f", ef[:, P], ef[:, P]))) / E2
    return r["rid"], X32, T, om, Xd.T @ Xd, T.T @ Xd, kq


def _build_chunk(chunk):
    return [_build_one(r) for r in chunk]


def _pool(a, specs, seeds):
    args = (specs, None, {}, seeds, [], None)
    if a.workers > 0:
        import multiprocessing as mp
        return mp.get_context("fork").Pool(a.workers, initializer=CF._init, initargs=args)
    CF._init(*args)
    return None


def build_cache(a, fitr, specs, seeds):
    """the fit cache in RAM: X (R, n, 70) float32, T (R, n, 5) float64, om (R, 5), A (R, 70, 70), XT (R, 5, 70); rows in
    rid order"""
    t0 = time.time()
    pos = {r["rid"]: i for i, r in enumerate(fitr)}
    pool = _pool(a, specs, seeds)
    X = T = None
    om = np.zeros((len(fitr), 5))
    kq = np.zeros(len(fitr))
    A = np.zeros((len(fitr), NFEAT, NFEAT))
    XT = np.zeros((len(fitr), 5, NFEAT))
    seen = 0
    try:
        chunks = CF._chunks(fitr, 12)
        it = pool.imap_unordered(_build_chunk, chunks) if pool is not None else map(_build_chunk, chunks)
        for out in it:
            for rid, x32, t, o, a_, xt, k_ in out:
                i = pos[rid]
                if X is None:
                    X = np.zeros((len(fitr),) + x32.shape, np.float32)
                    T = np.zeros((len(fitr),) + t.shape, np.float64)
                if x32.shape != X.shape[1:]:
                    raise RuntimeError("j4_nn: %s has %d points, the others %d" % (rid, x32.shape[0], X.shape[1]))
                X[i], T[i], om[i], A[i], XT[i], kq[i] = x32, t, o, a_, xt, k_
                seen += 1
            if STOP["flag"]:
                raise SystemExit(0)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    assert seen == len(fitr)
    say("cache: %d records x %d points x %d features (%.2f GB float32 + %.2f GB float64) in %.0f s" % (
        X.shape[0], X.shape[1], NFEAT, X.nbytes / 1e9, T.nbytes / 1e9, time.time() - t0))
    return dict(X=X, T=T, om=om, kq=kq, A=A, XT=XT, rids=[r["rid"] for r in fitr], recs=fitr)


def closed_form(cache, sel):
    """the linear layer solved in closed form on the cache's rows `sel` (rid order): A_f = sum om_f X^T X, b_f = sum
    om_f T_f^T X; j4_cf.solve (its condition rule) -> (W1 (5, 70), cond per field, svd used)"""
    Af = np.zeros((5, NFEAT, NFEAT))
    bf = np.zeros((5, NFEAT))
    for i in sel:
        for f in range(5):
            Af[f] += cache["om"][i, f] * cache["A"][i]
            bf[f] += cache["om"][i, f] * cache["XT"][i, f]
    return CF.solve(Af, bf)


def gate_step(a, H, cache, recs):
    """gate (b): A-L1 reproduced from the cache; R-1 here.  -> (rc, W_AL1 (J4a, sigma-1), W_R1 here)"""
    p = os.path.join(SF.cf_dir(a), "W", "A-L1.npz")
    finfo = JC.rjson(os.path.join(SF.cf_dir(a), "fit_info.json")) or {}
    z = np.load(p)
    Wj = np.asarray(z["W"][0], np.float64) * np.asarray(z["sigma"][0], np.float64)[:, None]
    fit_al1 = CF._fit()
    sel_a = [i for i, r in enumerate(cache["recs"]) if fit_al1(r)]
    W1a, cda, svda = closed_form(cache, sel_a)
    dev = SF.rel_dev(W1a, Wj)
    nj = int(((finfo.get("A-L1", {}).get("bins") or [{}])[0]).get("n_records") or -1)
    W_R1, cdr, svdr = closed_form(cache, range(len(cache["recs"])))
    rec = dict(ok=False, tol=GATE_TOL, max_rel_dev=dev, n_records=len(sel_a), n_records_j4a=nj, j4a_file=p,
               j4a_sha256=SF.SC.sha256(p), cond_al1=cda, svd_al1=svda, cond_r1=cdr, svd_r1=svdr,
               n_r1=len(cache["recs"]), rule="the linear layer in closed form from the network's own cache on A-L1's "
               "records == J4a's A-L1 (max|W1 - W1(J4a)| / max|W1(J4a)| <= %g, W1 = W sigma), n == fit_info.json" % GATE_TOL)
    sp = os.path.join(a.night, "sfit", "W", "R-1.npz")
    sj = JC.rjson(os.path.join(a.night, "sfit", "done", "r1_fit.json")) or {}
    if os.path.exists(sp) and sj.get("ok") and sj.get("r1_sha256") == SF.SC.sha256(sp):
        zs = np.load(sp)
        rec["r1_vs_sfit"] = dict(file=sp, sha256=sj["r1_sha256"], max_rel_dev=SF.rel_dev(
            W_R1, np.asarray(zs["W"][0], np.float64) * np.asarray(zs["sigma"][0], np.float64)[:, None]),
            note="record only")
    else:
        rec["r1_vs_sfit"] = dict(file=sp, note="S-fit's R-1 absent or not ok: not compared (record only)")
    say("gate (b): A-L1 from the cache: max relative difference %.3e (limit %g), records %d (J4a %d)" % (
        dev, GATE_TOL, len(sel_a), nj))
    ok = dev <= GATE_TOL and len(sel_a) == nj
    rec["ok"] = bool(ok)
    np.savez(os.path.join(H, "W", "R-1_nn.npz"), W1=W_R1, offs=np.array([[-1 if ax is None else ax, o] for ax, o in OFF7]))
    rec["r1_here_sha256"] = SF.SC.sha256(os.path.join(H, "W", "R-1_nn.npz"))
    rec["r1_here_W1_sha256"] = hashlib.sha256(np.ascontiguousarray(W_R1).tobytes()).hexdigest()
    old = JC.rjson(os.path.join(H, "done", "nn_gate.json")) or {}
    if old.get("ok") and old.get("r1_here_W1_sha256") != rec["r1_here_W1_sha256"]:
        rec.update(ok=False, why="R-1 here differs from the previous segment's (the cache is not deterministic)")
        ok = False
    JC.wjson(os.path.join(H, "done", "nn_gate.json"), rec)
    if not ok:
        JC.wjson(os.path.join(H, "done", "nn_gate_FAILED.json"), rec)
        return 5, Wj, W_R1
    return 0, Wj, W_R1


# ================================================================================================ the map (jax)
def jx():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    return jax, jnp


def init_params(seed, widths=WIDTHS):
    """He-style normal init (std 1 / sqrt(fan_in)), biases 0, the LAST layer zero (step 0: g = 0)"""
    rng = np.random.default_rng([20261201, seed])
    w = (NFEAT,) + tuple(widths) + (5,)
    P = []
    for i in range(len(w) - 1):
        W = rng.normal(size=(w[i], w[i + 1])) / math.sqrt(w[i])
        if i == len(w) - 2:
            W = np.zeros_like(W)
        P.append((W.astype(np.float32), np.zeros(w[i + 1], np.float32)))
    return P


def make_fns(skip, Wl, kind="lsq"):
    """-> (y_of(P, X32) float64 (..., 5), loss(P, X, T, om, kq)); kind 'lsq' (A-L1's) or 'log' (j4_model.loss_of)"""
    jax, jnp = jx()
    Wl_j = jnp.asarray(Wl, jnp.float64) if skip else None

    def g(P, x):
        h = x
        for W, b in P[:-1]:
            h = jax.nn.silu(h @ W + b)
        W, b = P[-1]
        return h @ W + b

    def y_of(P, x):
        y = g(P, x).astype(jnp.float64)
        if skip:
            y = y + jnp.einsum("...j,fj->...f", x.astype(jnp.float64), Wl_j)
        return y

    def loss(P, X, T, om, kq):
        d = T - y_of(P, X)
        if kind == "lsq":
            return jnp.sum(om[:, None, :] * d * d) / X.shape[0]
        import j4_model as M
        res2 = jnp.sum(om[:, None, :] * d * d, axis=(1, 2))   # |e - c|_S^2 (points) / |e|_S^2 (field), per record
        return M.loss_of(LOG_CFG, res2, kq, None)              # r^2 = res2 / kq: |e - c|_S^2 / |e|_S^2 on the points
    return y_of, loss


def lin_y(Wl):
    _, jnp = jx()
    W = jnp.asarray(Wl, jnp.float64)
    return lambda P, x: jnp.einsum("...j,fj->...f", x.astype(jnp.float64), W)


def feats_full(F10):
    """(n, 70) float32 on the device: A-L1's columns by periodic rolls (= j4_cf.shifted / feats)"""
    _, jnp = jx()
    out = []
    for g in range(10):
        for ax, o in OFF7:
            out.append(F10[g] if ax is None else jnp.roll(F10[g], -o, axis=ax))
    return jnp.stack(out, axis=-1).reshape(-1, NFEAT)


def lr_at(step, total):
    return LR1 + 0.5 * (LR0 - LR1) * (1.0 + math.cos(math.pi * min(step, total) / float(total)))


# ================================================================================================ training
def _np_tree(t):
    return [(np.asarray(W), np.asarray(b)) for W, b in t]


def _sha_params(P):
    h = hashlib.sha256()
    for W, b in P:
        h.update(np.ascontiguousarray(np.asarray(W)).tobytes())
        h.update(np.ascontiguousarray(np.asarray(b)).tobytes())
    return h.hexdigest()


def host_cache(cache):
    """the training cache kept in HOST memory (numpy, never on the card): X float32, T / om / kq float64.
    Why (2 Dec 2026, FROM_LANE_089): jobs 31272221 and 31311965 both ran out of GPU memory asking for 17,539,200,000
    bytes = 3132 x 20000 x 70 x 4, the float32 cache.  The request came from the cache's UPLOAD, not from the step:
    0b7c6542's run_all did jnp.asarray(cache["X"]) with no dtype, which in jax 0.11 is lax.stage(X) -> the executable
    jit(stage) = 'ROOT copy(parameter)' (argument 17,539,200,000 + output 17,539,200,000 bytes, alias 0; XLA
    memory_analysis at the real shape), i.e. TWO cache copies on the card (35.1e9 bytes) against the allocator's cap
    0.75 x 46068 MiB = 36.2e9 bytes, part of it already reserved by gate (c).  It ran asynchronously, so the failure
    surfaced at the first sync on a value that depends on the cache (float(L) after jit_step_fn).  Here the cache never
    goes to the card; each step's 8 records are taken on the host and sent with jax.device_put (batch_of)."""
    return dict(X=np.ascontiguousarray(cache["X"], np.float32), T=np.ascontiguousarray(cache["T"], np.float64),
                om=np.ascontiguousarray(cache["om"], np.float64), kq=np.ascontiguousarray(cache["kq"], np.float64))


def batch_of(dev, idx):
    """the batch rows of the HOST cache (host_cache), gathered on the host and sent to the card -> (X, T, om, kq) device
    arrays, leading size len(idx).  Same rows, same order, same dtypes and values as the device gather of 0b7c6542 and the
    in-jit DX[idx] of 5b3017b5 (test (8): 2 steps, all four arms, bitwise).  The compiled step sees batch-sized arrays
    only; the card holds one batch (8 x 20000 x 75 values, ~0.05 GB), never the cache (FROM_LANE_089, see host_cache)."""
    jax, _ = jx()
    i = np.asarray(idx)
    return tuple(jax.device_put(np.ascontiguousarray(np.asarray(dev[k])[i])) for k in ("X", "T", "om", "kq"))


# ------------------------------------------------------------------------------------------------ memory gate (d)
MEM_FRAC = 0.5                                            # budget = MEM_FRAC x the card's memory
CARD_BYTES = 46068 * 2 ** 20                              # one L40S (the slurm refuses any other card)


def batch_specs(n_points, batch=BATCH):
    """ShapeDtypeStructs of one step's batch at the real shapes: X (B, n, 70) f32, T (B, n, 5) f64, om (B, 5), kq (B,)"""
    jax, _ = jx()
    S = jax.ShapeDtypeStruct
    return (S((batch, n_points, NFEAT), np.float32), S((batch, n_points, 5), np.float64), S((batch, 5), np.float64),
            S((batch,), np.float64))


def step_specs(n_points, widths=WIDTHS):
    """the full argument list of step_fn(P, m, v, t, lr, X, T, om, kq) as ShapeDtypeStructs (t, lr: python floats, as
    train_one passes them)"""
    jax, _ = jx()
    P = [(jax.ShapeDtypeStruct(W.shape, W.dtype), jax.ShapeDtypeStruct(b.shape, b.dtype)) for W, b in init_params(0, widths)]
    return (P, P, P, 1.0, LR0) + batch_specs(n_points)


def train_programs(W_R1, n_points):
    """the compiled programs of the training phase with their real-shape arguments: step_fn of each arm (its inputs are
    batch_of's batch).  The cache needs no program: it stays on the host (host_cache)."""
    out = []
    for nm, skip, kind in ARMS:
        _, loss = make_fns(skip, W_R1, kind)
        out.append(("step_fn " + nm, make_step(loss), step_specs(n_points)))
    return out


def tree_bytes(t):
    """bytes of the device arrays (jax.Array) in a nested dict / list / tuple; numpy (host) arrays count 0"""
    jax, _ = jx()
    return int(sum(x.nbytes for x in jax.tree_util.tree_leaves(t) if isinstance(x, jax.Array)))


def mem_gate(programs, resident, card=None, frac=None):
    """gate (d): every program is lowered with ShapeDtypeStructs and compiled for the current backend (nothing is
    allocated); its device need = argument + output + temp - alias bytes (XLA memory_analysis).  need = resident (device
    arrays held across the phase: the validation set) + the largest program need; ok iff need <= frac x card.
    -> dict (json-ready)"""
    jax, _ = jx()
    card = int(card or CARD_BYTES)
    frac = MEM_FRAC if frac is None else frac
    rows = []
    for name, fn, args in programs:
        ma = fn.lower(*args).compile().memory_analysis()
        a_, o_, t_, al = (int(ma.argument_size_in_bytes), int(ma.output_size_in_bytes), int(ma.temp_size_in_bytes),
                          int(ma.alias_size_in_bytes))
        rows.append(dict(program=name, argument_bytes=a_, output_bytes=o_, temp_bytes=t_, alias_bytes=al,
                         need_bytes=a_ + o_ + t_ - al))
    top = max((r["need_bytes"] for r in rows), default=0)
    need = int(resident) + top
    budget = int(frac * card)
    lim = None
    try:
        lim = (jax.devices()[0].memory_stats() or {}).get("bytes_limit")
    except Exception:                                     # noqa: BLE001  CPU backends have no memory_stats
        lim = None
    return dict(ok=bool(need <= budget), need_bytes=need, resident_bytes=int(resident), largest_program_bytes=top,
                budget_bytes=budget, frac=frac, card_bytes=card, allocator_bytes_limit=lim,
                backend=jax.default_backend(), programs=rows,
                rule="need = resident device arrays + max over the phase's compiled programs of (argument + output + "
                     "temp - alias) bytes (XLA memory_analysis at the real shapes) <= %g x the card (%d bytes)" % (frac, card))


def make_step(loss):
    """the compiled Adam step on ONE batch: step_fn(P, m, v, t, lr, X, T, om, kq) -> (P, m, v, L).  Its inputs are the
    batch arrays of batch_of (8 records), never the cache (job 31272221, FROM_LANE_087; see batch_of)."""
    jax, jnp = jx()
    tm = jax.tree_util.tree_map

    @jax.jit
    def step_fn(P, m, v, t, lr, X, T, om, kq):
        L, gr = jax.value_and_grad(loss)(P, X, T, om, kq)
        m = tm(lambda a_, b_: B1 * a_ + (1 - B1) * b_, m, gr)
        v = tm(lambda a_, b_: B2 * a_ + (1 - B2) * b_ * b_, v, gr)
        P = tm(lambda p_, a_, b_: p_ - (lr * (a_ / (1 - B1 ** t)) / (jnp.sqrt(b_ / (1 - B2 ** t)) + EPS)).astype(p_.dtype),
               P, m, v)
        return P, m, v, L
    return step_fn


def train_one(H, name, dev, W_R1, val, cfg):
    """one training; resumable.  -> 'done' | 'stopped'"""
    jax, jnp = jx()
    d = os.path.join(H, "train", name)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "DONE.json")):
        say("%s: done already" % name)
        return "done"
    skip = skip_of(name)
    seed = int(name.rsplit("_s", 1)[1])
    y_of, loss = make_fns(skip, W_R1, loss_kind(name))
    tm = jax.tree_util.tree_map
    step_fn = make_step(loss)

    sp = os.path.join(d, "state.pkl")
    if os.path.exists(sp):
        St = pickle.load(open(sp, "rb"))
        P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in St["P"]]
        m = [(jnp.asarray(W), jnp.asarray(b)) for W, b in St["m"]]
        v = [(jnp.asarray(W), jnp.asarray(b)) for W, b in St["v"]]
        rng = np.random.default_rng()
        rng.bit_generator.state = St["rng"]
        step, log, vlog = St["step"], St["log"], St["vlog"]
        say("%s: resumed at step %d" % (name, step))
    else:
        P0 = init_params(seed)
        P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in P0]
        m = tm(jnp.zeros_like, P)
        v = tm(jnp.zeros_like, P)
        rng = np.random.default_rng([seed, 20261201, 7])
        step, log, vlog = 0, [], []
        vlog.append(dict(step=0, **validate(y_of, P, val)))

    def save():
        St = dict(P=_np_tree(P), m=_np_tree(m), v=_np_tree(v), rng=rng.bit_generator.state, step=step, log=log, vlog=vlog,
                  name=name, skip=skip, seed=seed, widths=list(WIDTHS), steps=cfg["steps"], batch=BATCH)
        t_ = sp + ".tmp"
        with open(t_, "wb") as fh:
            pickle.dump(St, fh)
        os.replace(t_, sp)
        write_curve(d, log, vlog)

    R = int(dev["X"].shape[0])
    t0 = time.time()
    while step < cfg["steps"]:
        if STOP["flag"]:
            save()
            say("%s: stopped at step %d (checkpoint written)" % (name, step))
            return "stopped"
        idx = rng.integers(0, R, size=BATCH)
        lr = lr_at(step, cfg["steps"])
        P, m, v, L = step_fn(P, m, v, float(step + 1), lr, *batch_of(dev, idx))
        step += 1
        if step % cfg["log_every"] == 0 or step == 1:
            log.append(dict(step=step, lr=lr, loss=float(L), wall_s=time.time() - t0))
        if step % cfg["val_every"] == 0 or step == cfg["steps"]:
            vlog.append(dict(step=step, **validate(y_of, P, val)))
            say("%s: step %d loss %.4e  V median r %.4f" % (name, step, float(L), vlog[-1]["val_median_r"]))
        if step % cfg["keep_every"] == 0:
            kp = os.path.join(d, "params_step%d.pkl" % step)
            if not os.path.exists(kp):
                pickle.dump(dict(P=_np_tree(P), step=step), open(kp, "wb"))
        if step % cfg["ckpt_every"] == 0:
            save()
    save()
    fp = os.path.join(d, "params_final.pkl")
    pickle.dump(dict(P=_np_tree(P), step=step, skip=skip, widths=list(WIDTHS),
                     W_R1=(np.asarray(W_R1) if skip else None)), open(fp, "wb"))
    JC.wjson(os.path.join(d, "DONE.json"), dict(name=name, skip=skip, loss=loss_kind(name), seed=seed, steps=step, params=n_params(),
                                                 params_sha256=_sha_params(P), file_sha256=SF.SC.sha256(fp),
                                                 last_val=vlog[-1] if vlog else None, kept="the last step"))
    say("%s: done (%d steps)" % (name, step))
    return "done"


def write_curve(d, log, vlog):
    JC.write_csv(os.path.join(d, "curve_train.csv"), log or [dict(step="", lr="", loss="", wall_s="")],
                 ["step", "lr", "loss", "wall_s"])
    JC.write_csv(os.path.join(d, "curve_val.csv"), vlog or [dict(step="")],
                 ["step", "val_n", "val_median_r", "val_mean_ln_r"])


def validate(y_of, P, val):
    """full-field r on the fixed V subset (monitoring only; the kept network is the last step)"""
    if not val:
        return dict(val_n=0, val_median_r=math.nan, val_mean_ln_r=math.nan)
    rs = [r_of_record(y_of, P, v)[0] for v in val]
    return dict(val_n=len(rs), val_median_r=float(np.median(rs)), val_mean_ln_r=float(np.mean(np.log(rs))))


# ================================================================================================ full-field evaluation
def load_eval(r):
    """(record, F10 float32 (10, ...), e float64 (5, ...)) -- j4_cf._fields, lossless back to float32"""
    F, e, _x, _rms, _hp = CF._fields(r)
    F10 = F[:10].astype(np.float32)
    if not np.array_equal(F10.astype(np.float64), F[:10]):
        raise RuntimeError("j4_nn: %s channels 0-9 are not float32-exact" % r["rid"])
    return r, F10, e


def r_of_record(y_of, P, v):
    """-> (r, r per field (5,), res (5,), e2 (5,), c (5, ...) float64) of a loaded record on the device"""
    _, jnp = jx()
    y = y_of(P, v["X"])                                   # (n, 5)
    c = (v["sd"][:, None] * y.T).reshape(v["e"].shape)
    R = v["e"] - c
    res = jnp.sum(R.reshape(5, -1) ** 2, axis=1)
    r = float(jnp.sqrt(jnp.sum(v["w2"] * res) / jnp.sum(v["w2"] * v["e2"])))
    return r, np.sqrt(np.asarray(res) / np.asarray(v["e2"])), np.asarray(res), np.asarray(v["e2"]), c


def to_dev(rec, F10, e):
    _, jnp = jx()
    F = jnp.asarray(F10)
    ej = jnp.asarray(e, jnp.float64)
    return dict(X=feats_full(F), e=ej, e2=jnp.sum(ej.reshape(5, -1) ** 2, axis=1), sd=jnp.asarray(rec["sd"], jnp.float64),
                w2=jnp.asarray(np.asarray(rec["w"], np.float64) ** 2), rec=rec)


def hw_parts(R):
    """per cut of j4_common.HW_CUTS: (share of sum w2 |.|^2 above the cut, per field shares), Parseval on the device"""
    _, jnp = jx()
    p = jnp.abs(jnp.fft.fftn(R, axes=(1, 2, 3))) ** 2
    tot = jnp.sum(p.reshape(5, -1), axis=1)
    out = []
    for cut in JC.HW_CUTS:
        mk = jnp.asarray(JC.hw_mask(R.shape[1:], cut))
        hi = jnp.sum((p * mk[None]).reshape(5, -1), axis=1)
        out.append((np.asarray(hi), np.asarray(tot)))
    return out


def path_check(a, H, recs, Wj):
    """gate (c): the device path with A-L1's W == j4_cf.apply_direct (3 V + 3 H records, sorted by rid)"""
    pick = []
    for s in ("V", "H"):
        pick += sorted((r for r in recs if r["set"] == s), key=lambda r: r["rid"])[:PATH_N]
    y_of = lin_y(Wj)
    rows, ok = [], len(pick) == 2 * PATH_N
    t = SF.offline_task("A-L1")
    for r in pick:
        F, e, _x, rms, _hp = CF._fields(r)
        rr, F10, e_ = load_eval(r)
        v = to_dev(rr, F10, e_)
        c = np.asarray(r_of_record(y_of, None, v)[4])
        direct = CF.apply_direct(t, Wj, CF.scales(r, rms), F)
        dv = float(np.max(np.abs(c - direct)) / np.max(np.abs(direct)))
        l2 = float(np.linalg.norm(c - direct) / np.linalg.norm(direct))
        ok = ok and dv <= PATH_TOL and l2 <= PATH_TOL
        rows.append(dict(rid=r["rid"], case=r["case"], set=r["set"], max_dev=dv, l2_dev=l2))
    JC.wjson(os.path.join(H, "done", "nn_path_check.json"), dict(ok=bool(ok), tol=PATH_TOL, records=rows, rule=(
        "c of the device path (70 features by periodic rolls, float64 linear map, times max|d_k|) == j4_cf.apply_direct "
        "with J4a's A-L1, max and L2 relative difference <= 1e-12")))
    say("gate (c) path: %s (%d records)" % ("OK" if ok else "NOT HELD: STOP", len(rows)))
    return 0 if ok else 5


def eval_models(H, W_AL1, W_R1, seeds):
    """{name: (y_of, P)}: A-L1 (J4a), R-1 (closed form here), the networks (their final parameters)"""
    _, jnp = jx()
    M = {"A-L1": (lin_y(W_AL1), None), "R-1": (lin_y(W_R1), None)}
    for nm in names(seeds):
        z = pickle.load(open(os.path.join(H, "train", nm, "params_final.pkl"), "rb"))
        y_of, _ = make_fns(z["skip"], W_R1)
        M[nm] = (y_of, [(jnp.asarray(W), jnp.asarray(b)) for W, b in z["P"]])
    return M


def eval_step(a, H, recs, W_AL1, W_R1, seeds):
    """every V and H record, full field, every model -> rec/<model>.csv (REC_COLS + r_f0..4); resumable by chunk"""
    from concurrent.futures import ThreadPoolExecutor
    import json
    M = eval_models(H, W_AL1, W_R1, seeds)
    sr = sorted((r for r in recs if r["set"] in ("V", "H")), key=lambda r: r["rid"])
    if getattr(a, "max_eval", 0):
        sr = CF._thin(sr, a.max_eval)
    pd_ = os.path.join(H, "eval_parts")
    os.makedirs(pd_, exist_ok=True)
    chunks = CF._chunks(sr, 32)
    open_store(a)
    t0 = time.time()
    with ThreadPoolExecutor(max(1, min(4, a.workers or 1))) as ex:
        for ci, ch in enumerate(chunks):
            pp = os.path.join(pd_, "%05d.json" % ci)
            if os.path.exists(pp):
                continue
            if STOP["flag"]:
                return "stopped"
            out = []
            for r, F10, e in ex.map(load_eval, ch):
                v = to_dev(r, F10, e)
                hwe = hw_parts(v["e"])
                w2 = np.asarray(r["w"], np.float64) ** 2
                for nm, (y_of, P) in M.items():
                    rr, rf, res, e2, c = r_of_record(y_of, P, v)
                    hwl = hw_parts(v["e"] - c)
                    row = dict(model=nm, rid=r["rid"], case=r["case"], set=r["set"], iteration=r["iteration"],
                               step=r["step"], k=r["k"], q_k=r["q_k"], qhat=r["qhat"], r=rr)
                    for j, (tag, tage) in enumerate((("hwl", "hwe"), ("hwl8", "hwe8"))):
                        hi, tot = hwl[j]
                        he, te = hwe[j]
                        row[tag] = float(np.sum(w2 * hi) / np.sum(w2 * tot))
                        row[tage] = float(np.sum(w2 * he) / np.sum(w2 * te))
                        for i in range(5):
                            row["%s_f%d" % (tag, i)] = float(hi[i] / tot[i])
                            row["%s_f%d" % (tage, i)] = float(he[i] / te[i])
                    for i in range(5):
                        row["r_f%d" % i] = float(rf[i])
                    out.append(row)
            JC.wjson(pp, out)
            say("eval: chunk %d / %d (%.0f s)" % (ci + 1, len(chunks), time.time() - t0))
    by = {}
    for ci in range(len(chunks)):
        for row in json.load(open(os.path.join(pd_, "%05d.json" % ci))):
            by.setdefault(row.pop("model"), []).append(row)
    os.makedirs(os.path.join(H, "offline", "rec"), exist_ok=True)
    for nm, rows in by.items():
        JC.write_csv(os.path.join(H, "offline", "rec", "%s.csv" % nm), rows, FIELD_COLS)
    return by


def tables(a, H, by, seeds):
    """CF2's A10 rows and j4_sf's per-field rows, against A-L1 and against R-1; cross-checks (record only)"""
    O = os.path.join(H, "offline")
    info = dict(models=sorted(by), n_records={k: len(v) for k, v in by.items()})
    for ref in ("A-L1", "R-1"):
        rmap = {r["rid"]: r["r"] for r in by[ref]}
        a10 = []
        for nm in ["A-L1", "R-1"] + names(seeds):
            if nm == ref or not by.get(nm):
                continue
            kind = "closed form" if nm in ("A-L1", "R-1") else "network (%s, loss %s)" % (
                "R-1 frozen + MLP" if skip_of(nm) else "MLP alone",
                "least squares" if loss_kind(nm) == "lsq" else "L_log delta %g" % DELTA)
            npar = 70 * 5 if nm in ("A-L1", "R-1") else n_params()
            meta = dict(block="NN-OOL", task=nm, kind=kind, tier="", features_or_parameters=npar, price_per_fire="",
                        reference=ref, note="record only (NN-OOL offline table); rho = r / r of %s on the same record, "
                        "full field, scored here" % ref)
            a10 += JC.cell_rows(meta, by[nm], rmap)
        tag = ref.replace("-", "")
        JC.write_csv(os.path.join(O, "nn_offline_a10_vs%s.csv" % tag), a10 or [dict.fromkeys(JC.RESULT_COLS, "")],
                     JC.RESULT_COLS)
        fr = SF.field_rows(by, SF.ref_map(by[ref]), "rid", ("set", "case", "iteration"))
        fr = [{k.replace("vs_AL1", "vs_%s" % tag): v for k, v in row.items()} for row in fr]
        SF.HI._wcsv(os.path.join(O, "nn_offline_fields_vs%s.csv" % tag), fr or [dict(empty=1)])
    info["cross_checks"] = dict(A_L1_vs_j4a_rec=SF.cross(by["A-L1"], os.path.join(SF.cf_dir(a), "rec", "A-L1.csv")),
                                R_1_vs_sfit_offline=SF.cross(by["R-1"], os.path.join(a.night, "sfit", "offline", "rec",
                                                                                     "R-1.csv")))
    return info


# ================================================================================================ driver
def open_store(a):
    """the record store of this process (j4_cf._fields reads j4_cf.G)"""
    CF.G.update(store=JD.open_store(JD.parse_sources(a.specs), None), part={})


def load_val(a, recs, n):
    """the fixed V subset for the curves: V records of the fit cases, rid order, thinned evenly to n"""
    from concurrent.futures import ThreadPoolExecutor
    v = CF._thin(sorted((r for r in recs if r["set"] == "V"), key=lambda r: r["rid"]), n)
    open_store(a)
    with ThreadPoolExecutor(max(1, min(4, a.workers or 1))) as ex:
        return [to_dev(*x) for x in ex.map(load_eval, v)]


def cfg_of(a):
    if a.smoke:
        return dict(steps=SMOKE["steps"], val_every=SMOKE["val_every"], ckpt_every=SMOKE["ckpt_every"],
                    keep_every=SMOKE["keep_every"], log_every=SMOKE["log_every"], val_n=SMOKE["val_n"], seeds=SMOKE["seeds"])
    return dict(steps=a.steps or STEPS, val_every=VAL_EVERY, ckpt_every=CKPT_EVERY, keep_every=KEEP_EVERY,
                log_every=LOG_EVERY, val_n=VAL_N, seeds=SEEDS)


def run_all(a, expected=None):
    """-> rc: 0 done / stopped for requeue; 2 inputs or disk; 4 a record-only part failed; 5 a gate failed; 6 gate (d) memory"""
    H = job_dir(a)
    out_guard(a, H)
    cfg = cfg_of(a)
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    p = os.path.join(SF.cf_dir(a), "W", "A-L1.npz")
    if not os.path.exists(p):
        say("STOP: J4a's A-L1 missing (%s)" % p)
        return 2
    try:
        recs, specs, fitr, seeds, info = universe_and_fit(a, expected)
    except _Gate as g:
        os.makedirs(os.path.join(H, "done"), exist_ok=True)
        JC.wjson(os.path.join(H, "done", "nn_gate_FAILED.json"), dict(g.info, ok=False))
        say("GATE (a) NOT HELD: %s" % g)
        return g.rc
    except SystemExit as ex:
        say("STOP: universe: %s" % ex)
        return 2
    a.specs = specs
    n_eval = sum(1 for r in recs if r["set"] in ("V", "H"))
    nb = planned_bytes(n_eval, 2 + len(names(cfg["seeds"])), len(names(cfg["seeds"])), cfg["steps"])
    for s in ("done", "W", "log", "train", "offline"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    JC.wjson(os.path.join(H, "done", "nn_bytes.json"), dict(planned_bytes=nb, cap=DISK_CAP, n_eval=n_eval,
                                                            n_fit=len(fitr), ok=nb <= DISK_CAP))
    if nb > DISK_CAP:
        say("STOP: the job would write %.2f GB (cap %.0f GB)" % (nb / 1e9, DISK_CAP / 1e9))
        return 2
    say("records: fit %d (%s), V + H %d; planned bytes %.3f GB" % (len(fitr), info["counts"]["r1"], n_eval, nb / 1e9))
    cache = build_cache(a, fitr, specs, seeds)
    rc, W_AL1, W_R1 = gate_step(a, H, cache, recs)
    JC.wjson(os.path.join(H, "done", "nn_data.json"), dict(info, n_points=int(cache["X"].shape[1]), n_fit=len(fitr),
                                                           fit_rids_sha256=hashlib.sha256("\n".join(cache["rids"]).encode()).hexdigest(),
                                                           tree_commit=J.tree()))
    if rc:
        say("GATE (b) NOT HELD: STOP (done/nn_gate_FAILED.json)")
        return rc
    open_store(a)
    if path_check(a, H, recs, W_AL1):
        return 5
    dev = host_cache(cache)                               # host memory only (FROM_LANE_089); nothing of it on the card
    n_points = int(dev["X"].shape[1])
    del cache
    val = load_val(a, recs, cfg["val_n"])
    mg = mem_gate(train_programs(W_R1, n_points), tree_bytes(val))
    mg.update(n_points=n_points, batch=BATCH, n_fit=int(dev["X"].shape[0]), cache_device_bytes=tree_bytes(dev),
              cache_host_bytes=int(sum(x.nbytes for x in dev.values())))
    JC.wjson(os.path.join(H, "done", "nn_mem_gate.json"), mg)
    say("gate (d) memory: need %.3f GB (resident %.3f + largest program %.3f) budget %.3f GB: %s" % (
        mg["need_bytes"] / 1e9, mg["resident_bytes"] / 1e9, mg["largest_program_bytes"] / 1e9, mg["budget_bytes"] / 1e9,
        "OK" if mg["ok"] else "NOT HELD: STOP"))
    if not mg["ok"] or mg["cache_device_bytes"]:
        JC.wjson(os.path.join(H, "done", "nn_mem_gate_FAILED.json"), mg)
        return 6
    for nm in names(cfg["seeds"]):
        if train_one(H, nm, dev, W_R1, val, cfg) == "stopped":
            return 0
    del dev, val
    by = eval_step(a, H, recs, W_AL1, W_R1, cfg["seeds"])
    if by == "stopped":
        return 0
    try:
        info_t = tables(a, H, by, cfg["seeds"])
        rc = 0
    except Exception as ex:                               # noqa: BLE001  record only
        info_t, rc = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300])), 4
    JC.wjson(os.path.join(H, "done", "nn_status.json"), dict(info_t, ok=rc == 0, tree_commit=J.tree(), smoke=a.smoke,
                                                             steps=cfg["steps"], seeds=list(cfg["seeds"])))
    if rc == 0:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    say("NN-OOL %s" % ("done" if rc == 0 else "tables failed: %s" % info_t))
    return rc


def plan(a):
    recs, specs, fitr, seeds, info = universe_and_fit(a)
    n_eval = sum(1 for r in recs if r["set"] in ("V", "H"))
    nb = planned_bytes(n_eval, 2 + len(names()), len(names()), STEPS)
    print(dict(fit=len(fitr), counts=info["counts"], n_eval=n_eval, trainings=names(), params=n_params(),
               planned_bytes=nb, cap=DISK_CAP))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("all", "plan"))
    p.add_argument("--night", required=True)
    p.add_argument("--cf")
    p.add_argument("--cf2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--max-eval", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    a.max_records = 0
    for s_ in (signal.SIGTERM, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(s_, _on_term)
    if a.cmd == "plan":
        return plan(a)
    return run_all(a)


if __name__ == "__main__":
    sys.exit(main())
