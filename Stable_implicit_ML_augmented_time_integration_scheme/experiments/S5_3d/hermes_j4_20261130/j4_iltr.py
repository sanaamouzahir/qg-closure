"""j4_iltr.py -- in-loop training, round 1 (Sanaa, 2 Dec 2026 ~23:05: "no need to generate more if this is the in-loop
data and it's enough, can we run the training?"), per FROM_LANE_097's spec, on the data that exists (FROM_LANE_101).
New file; no existing file is edited.  NN-OOL's code path (j4_nn: universe, R-1 cache, gates (b)-(d), the network, its
training, its evaluation pieces) is imported and run unchanged; this file adds the in-loop records.

DATA (read only).  Per arm, its own firing runs (Sanaa, 17:45: each arm trains on its own data):
  cap_t3     A-L1 under T3 (job 31400399): NIGHT/cap_t3/runs/A3_AL1_ALT_g0p4_exiton_T3
  cap_net_2  NET-LS under T3 (job 31407103): NIGHT/cap_net_2/runs/NETT3_NETLS_ALT_g0p4_exiton
  Fit rungs: TGVk0p2_64 N 147, 156, 165 and KHr_64 N 215.  KHk0p0336_64 N 192 is held out (table only, never fitted).
  KHr_64 N 192 / 203 are not read (0 labels: OOM, NOTE_capt3_KHr_zero_labels_20261202).
  A record = one fire (pass kind first_fire / later_fire) of a labelled captured step (one npz per labelled step).
  Fitted: fire records of fit rungs with step n % 5 != 0.  Table only: n % 5 == 0 (IL-V), the held-out rung (IL-H), and
  the plain pass after the first fire.  A rule-a label (newton_maxit20_last_1e-10) is kept only if label residual /
  |u* - u| <= 0.01 (spec [P]).  Guard (exit 5): a held-out record or an n % 5 == 0 record in a fit.
  Gate (exit 5, before anything is fitted): the labelled fire records per arm x rung x kind are counted from the real
  files (done/il_counts.json, the job's first json); any fit rung with 0 fit records in an arm refuses.
INPUT AND TARGET (A-L1's, unchanged: spec section 0).  Inputs: the deployed d_k and d_(k-1) the solver applied at the fire
  (stored float64), each field / its own max|d_k|, the 70 columns (j4_cf.feats, A-L1's column order); output c_f =
  max|d_k,f| y_f.  Target: e_tight = u* - u_k - d_tight_k (= stored e_kk - dt_kk): spec section (a) marks d_tight as
  Sanaa's decision [S] (R-1's stored definition, one definition for the pooled data); e_dep = u* - u_k - d_k is scored
  beside it (column r_dep) and c7_rel (|d_tight - d_dep| / |d_dep|) is reported per arm.  --target dep switches.
  Weights 1 / |e|_S^2 w_f^2 max|d_f|^2; 20,000 points per record, default_rng([20261124, i]), i = 100,000 + rank
  (cap_t3) or 200,000 + rank (cap_net_2), rank in sorted (case, N, step, k) of the arm's fit records.
ARMS.  Closed form, A-L1's form (j4_cf.solve): F-IL (cap_t3 only), F-PO (R-1's 3,132 + cap_t3), F-X (R-1 + cap_net_2,
  table only), F-B (R-1 + both, table only).  Network N-PO: the linear part = the closed form on R-1 + cap_net_2, frozen,
  plus NN-OOL's MLP (70 -> 32 -> 32 -> 5, SiLU), L_log delta 0.02, 3 seeds x 20,000 steps, batch 8 x 20,000 points,
  j4_nn.train_one unchanged (arm name LS_s<seed>), on the host cache R-1 + cap_net_2.
GATES (as NN-OOL): (a) the counts / guard above + j4_nn's universe gate; (b) j4_nn.gate_step (A-L1 from the cache) and
  F-PO with the in-loop weight 0 == R-1 (<= 1e-10, j4_nn.GATE_TOL); (c) j4_nn.path_check; (d) j4_nn.mem_gate.
TABLE (record only): CF2's A10 rows (j4_common.cell_rows) against A-L1 and against R-1, models A-L1, R-1, S-net's network
  (NN-OOL LS s2, the pinned file), F-IL, F-PO, F-X, F-B, N-PO s0-2, on: HT-V / HT-H (the universe's V and H records, as
  NN-OOL), IL-V / IL-H per capture (fires; plain-after rows as their own sets), and the shift column (median r IL-H /
  HT-H on KHk0p0336_64; IL-V / HT-V per case KHr_64, TGVk0p2_64), per model and capture.
    python j4_iltr.py all  --night NIGHT [--cf CF] [--cf2 CF2] [--workers n] [--target tight|dep]
    python j4_iltr.py counts --night NIGHT                                       (the count gate alone, writes the json)"""
import argparse
import csv
import hashlib
import json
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
import j4_nn as NN  # noqa: E402  (no jax at import)

SF, CF, JD, JC, J = NN.SF, NN.CF, NN.JD, NN.JC, NN.J
SUB = "il_r1"
SUB_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
ARMS_IL = {"cap_t3": dict(tag="A3_AL1_ALT_g0p4_exiton_T3", seed0=100000, fits="F"),
           "cap_net_2": dict(tag="NETT3_NETLS_ALT_g0p4_exiton", seed0=200000, fits="N")}
FIT_RUNGS = [("TGVk0p2_64", 147), ("TGVk0p2_64", 156), ("TGVk0p2_64", 165), ("KHr_64", 215)]
HELD_RUNG = ("KHk0p0336_64", 192)
FIRE_KINDS = ("first_fire", "later_fire")
RULE_LAST, RULE_A_MAX = "newton_maxit20_last_1e-10", 0.01
SEED_PTS = CF.SEED                                        # 20261124
N_PTS = CF.N_PTS                                          # 20,000
PO_TOL = NN.GATE_TOL                                       # 1e-10: j4_nn gate (b)'s tolerance (summation order, kappa ~8e4)
SNET_PARAMS = "nn_ool_4/train/LS_s2/params_final.pkl"     # S-net's network (sha256 2b0038c8...), read only
SNET_SHA = "2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc"
STOP = NN.STOP


def say(m):
    print("[j4_iltr %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def sub_of():
    v = os.environ.get("ILR1_SUB", "") or SUB
    if not SUB_RE.match(v) or v in (".", ".."):
        say("STOP: ILR1_SUB=%r is not one plain folder name" % v)
        raise SystemExit(2)
    return v


def job_dir(a):
    return os.path.join(a.night, sub_of())


def reads(a):
    return NN.reads(a) + [os.path.join(a.night, s) for s in ("cap_t3", "cap_net_2", "cap_net", "nn_ool_4", "snet_2")]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    if h != os.path.realpath(os.path.join(a.night, sub_of())):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, sub_of()))
        raise SystemExit(2)


# ================================================================================================ in-loop records
def run_dirs(night, arm):
    """{(case, N): finished capture run folder} of an arm (j4_cap.cap_run_dir: the latest attempt with cap_stat.json)"""
    import j4_cap as CAP
    base = os.path.join(night, arm, "runs", ARMS_IL[arm]["tag"])
    return {(c, N): CAP.cap_run_dir(base, c, N) for c, N in FIT_RUNGS + [HELD_RUNG]}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def il_records(night, arm, dirs=None):
    """the records of one arm from the capture's own files (records.csv + steps.csv + the npz of each labelled step).
    -> (records, dropped)"""
    dirs = run_dirs(night, arm) if dirs is None else dirs
    out, dropped = [], []
    for (c, N), d in sorted(dirs.items()):
        if not d:
            continue
        capd = os.path.join(d, "cap")
        steps = {int(r["step"]): r for r in SF.HI._rcsv(os.path.join(capd, "steps.csv")) if r.get("step") not in (None, "")}
        for r in SF.HI._rcsv(os.path.join(capd, "records.csv")):
            if r.get("step") in (None, "") or str(r.get("label_ok")) != "1":
                continue
            st, k, kind = int(r["step"]), int(r["k"]), r["kind"]
            npz = os.path.join(capd, "step%05d.npz" % st)
            rule = (steps.get(st) or {}).get("ustar_rule") or ""
            lr = _f(r.get("label_res_over_norm_e"))
            rec = dict(rid="IL|%s|%s|%d|%d|%d" % (arm, c, N, st, k), arm=arm, case=c, N=N, step=st, k=k, kind=kind,
                       npz=npz, rule=rule, label_res_over_norm_e=lr, c7_rel=_f(r.get("c7_rel")), q_k=_f(r.get("q")),
                       qhat=_f(r.get("q")), held=(c, N) == HELD_RUNG,
                       set=("ILH" if (c, N) == HELD_RUNG else ("ILV" if st % 5 == 0 else "ILF")))
            rec["iteration"] = "first" if kind == "first_fire" else ("later" if kind == "later_fire" else "plain")
            if not os.path.exists(npz):
                dropped.append(dict(rec, why="no npz"))
                continue
            if rule == RULE_LAST and not (lr <= RULE_A_MAX):
                dropped.append(dict(rec, why="rule-a label with residual / |e| %s > %g" % (lr, RULE_A_MAX)))
                continue
            out.append(rec)
    return out, dropped


def fit_of(rec):
    return rec["set"] == "ILF" and rec["kind"] in FIRE_KINDS


def counts(night, arms=tuple(ARMS_IL)):
    """the count gate: labelled fire records per arm x rung x kind, fit / V / H; ok iff every fit rung has >= 1 fit
    record in every arm and the held-out guard holds -> dict (json-ready), {arm: records}"""
    info, recs, ok, why = dict(arms={}), {}, True, []
    for arm in arms:
        dirs = run_dirs(night, arm)
        rr, dropped = il_records(night, arm, dirs)
        recs[arm] = rr
        rows = {}
        for r in rr:
            key = "%s N %d" % (r["case"], r["N"])
            rows.setdefault(key, {}).setdefault(r["kind"], dict(fit=0, V=0, H=0))
            rows[key][r["kind"]]["fit" if fit_of(r) else ("H" if r["held"] else ("V" if r["set"] == "ILV" else "fit"))] += 1
        nfit = {"%s N %d" % rn: sum(1 for r in rr if fit_of(r) and (r["case"], r["N"]) == rn) for rn in FIT_RUNGS}
        bad = [k for k, v in nfit.items() if v == 0]
        guard = [r["rid"] for r in rr if fit_of(r) and (r["held"] or r["step"] % 5 == 0)]
        c7 = [r["c7_rel"] for r in rr if r["kind"] in FIRE_KINDS and math.isfinite(r["c7_rel"])]
        info["arms"][arm] = dict(run_dirs={"%s N %d" % k: v for k, v in dirs.items()}, by_rung_kind=rows,
                                 fit_records_by_rung=nfit, fit_total=sum(nfit.values()),
                                 il_v_fires=sum(1 for r in rr if r["set"] == "ILV" and r["kind"] in FIRE_KINDS),
                                 il_h_fires=sum(1 for r in rr if r["held"] and r["kind"] in FIRE_KINDS),
                                 dropped=len(dropped), dropped_why=sorted({x["why"] for x in dropped}),
                                 labels_by_rule={k: sum(1 for r in rr if r["rule"] == k) for k in sorted({r["rule"] for r in rr})},
                                 c7_rel_median=(float(np.median(c7)) if c7 else None),
                                 c7_rel_p90=(float(np.percentile(c7, 90)) if c7 else None),
                                 zero_fit_rungs=bad, guard_problems=guard[:20])
        if bad:
            ok = False
            why.append("%s: fit rungs with 0 fit records: %s" % (arm, bad))
        if guard:
            ok = False
            why.append("%s: held-out / V records in the fit: %s" % (arm, guard[:5]))
    info.update(ok=ok, why=why, fit_rungs=["%s N %d" % x for x in FIT_RUNGS], held_rung="%s N %d" % HELD_RUNG,
                rule="fit = fire records (first / later) of fit rungs at n % 5 != 0, labelled, rule-a only if residual / "
                     "|e| <= 0.01; refuse if any fit rung has 0 fit records in an arm")
    return info, recs


def seed_ranks(recs, arm):
    """i = seed0 + rank in sorted (case, N, step, k) of the arm's fit records"""
    fit = sorted((r for r in recs if fit_of(r)), key=lambda r: (r["case"], r["N"], r["step"], r["k"]))
    return {r["rid"]: ARMS_IL[arm]["seed0"] + i for i, r in enumerate(fit)}


def il_fields(rec, target="tight", z=None):
    """(F10 float64 (10, ...) = d_k / sd, d_(k-1) / sd; e (5, ...) float64 (the target); e_dep; sd (5,); w (5,)) of one
    in-loop record from its npz.  Fires: e_tight = e_kk - dt_kk, e_dep = e_kk - d_kk (e_kk = u* - u_k, stored).
    Plain pass after the first fire kf (table only): u_k = u_kf + d_kf + c_kf, so u* - u_k = e_kf - d_kf - c_kf"""
    z = np.load(rec["npz"], allow_pickle=False) if z is None else z
    k = rec["k"]
    d = np.asarray(z["d_%02d" % k], np.float64)
    dp = np.asarray(z["d_%02d" % (k - 1)], np.float64)
    dt = np.asarray(z["dt_%02d" % k], np.float64)
    if rec["kind"] in FIRE_KINDS:
        us_u = np.asarray(z["e_%02d" % k], np.float64)
    else:
        kf = int(z["first_fire_k"])
        if int(z["iterate_chain_ok_%02d" % k]) != 1:
            raise ValueError("%s: the iterate chain of the plain pass does not hold" % rec["rid"])
        us_u = (np.asarray(z["e_%02d" % kf], np.float64) - np.asarray(z["d_%02d" % kf], np.float64)
                - np.asarray(z["c_%02d" % kf], np.float64))
    e_t, e_d = us_u - dt, us_u - d
    sd = np.maximum(np.max(np.abs(d), axis=(1, 2, 3)), 1e-300)
    b = sd[:, None, None, None]
    F10 = np.concatenate([d / b, dp / b], axis=0)
    # The capture stores the solver's S-norm weights as the solver holds them: shape (5, 1, 1, 1) (v2_rec.py:59 keeps
    # s.prob_raw.w, the broadcast form; j4_cap.py:519 writes it as is).  One weight per field: flatten to (5,)
    # (job 31427015 failed on the (5, 1, 1, 1) form: om came out (5, 1, 1, 5)).  R-1's records carry w0..w4, shape (5,).
    w = np.asarray(z["w"], np.float64).reshape(-1)
    if w.shape != (5,) or not np.all(np.isfinite(w)):
        raise ValueError("%s: the stored S-norm weights are not 5 finite numbers (%s)" % (rec["rid"], z["w"].shape))
    return F10, (e_t if target == "tight" else e_d), (e_d if target == "tight" else e_t), sd, w


def build_one_il(args):
    """one in-loop fit record through A-L1's sampling (j4_nn._build_one's quantities): -> (rid, X float32 (n, 70) or
    None, T (n, 5) or None, om (5,), A (70, 70), XT (5, 70), kq)"""
    rec, seed_i, keep_x, target = args
    F10, e, _ed, sd, w = il_fields(rec, target)
    w2 = w ** 2
    ef = e.reshape(5, -1)
    E2 = float(np.sum(w2 * np.einsum("fi,fi->f", ef, ef)))
    rng = np.random.default_rng([SEED_PTS, int(seed_i)])
    P = rng.choice(ef.shape[1], size=min(N_PTS, ef.shape[1]), replace=False)
    X32 = CF.feats(F10, P)[:, NN.AL1_COLS].astype(np.float32)
    Xd = X32.astype(np.float64)
    T = (ef[:, P] / sd[:, None]).T.copy()
    om = (1.0 / E2) * w2 * sd * sd
    kq = float(np.sum(w2 * np.einsum("fi,fi->f", ef[:, P], ef[:, P]))) / E2
    return rec["rid"], (X32 if keep_x else None), (T if keep_x else None), om, Xd.T @ Xd, T.T @ Xd, kq


def build_il_cache(recs, ranks, keep_x, target, workers=0):
    fit = sorted((r for r in recs if fit_of(r)), key=lambda r: r["rid"])
    args = [(r, ranks[r["rid"]], keep_x, target) for r in fit]
    if workers > 0:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            out = pool.map(build_one_il, args, chunksize=4)
    else:
        out = [build_one_il(x) for x in args]
    n = len(out)
    C = dict(om=np.zeros((n, 5)), kq=np.zeros(n), A=np.zeros((n, NN.NFEAT, NN.NFEAT)), XT=np.zeros((n, 5, NN.NFEAT)),
             rids=[o[0] for o in out], recs=fit, X=None, T=None)
    if keep_x and n:
        C["X"] = np.zeros((n,) + out[0][1].shape, np.float32)
        C["T"] = np.zeros((n,) + out[0][2].shape, np.float64)
    for i, (rid, x, t, o, a_, xt, k_) in enumerate(out):
        C["om"][i], C["A"][i], C["XT"][i], C["kq"][i] = o, a_, xt, k_
        if keep_x:
            C["X"][i], C["T"][i] = x, t
    return C


def closed_form_multi(parts):
    """the linear layer in closed form over several caches' rows: parts = [(cache, weight)], A_f = sum w om_f X^T X,
    b_f = sum w om_f T_f^T X; j4_cf.solve -> (W1, cond, svd)"""
    Af = np.zeros((5, NN.NFEAT, NN.NFEAT))
    bf = np.zeros((5, NN.NFEAT))
    for C, wt in parts:
        if wt == 0 or not len(C["om"]):
            continue
        Af += wt * np.einsum("rf,rij->fij", C["om"], C["A"])
        bf += wt * np.einsum("rf,rfj->fj", C["om"], C["XT"])
    return CF.solve(Af, bf)


def concat_caches(a_, b_):
    """the network's host cache: R-1's rows then the in-loop rows (X float32, T, om, kq)"""
    return dict(X=np.concatenate([a_["X"], b_["X"]]), T=np.concatenate([a_["T"], b_["T"]]),
                om=np.concatenate([a_["om"], b_["om"]]), kq=np.concatenate([a_["kq"], b_["kq"]]))


# ================================================================================================ evaluation
def models(H, a, W, net_names):
    """{name: (y_of, P)}: the linear maps W[name]; S-net's network; N-PO's networks"""
    _, jnp = NN.jx()
    M = {nm: (NN.lin_y(Wm), None) for nm, Wm in W.items()}
    p = os.path.join(a.night, SNET_PARAMS)
    z = pickle.load(open(p, "rb"))
    M["SNET-LS-s2"] = (NN.make_fns(True, np.asarray(z["W_R1"], np.float64), "log")[0],
                       [(jnp.asarray(Wt), jnp.asarray(b)) for Wt, b in z["P"]])
    for nm in net_names:
        z = pickle.load(open(os.path.join(H, "train", nm, "params_final.pkl"), "rb"))
        M["N-PO-" + nm.split("_")[1]] = (NN.make_fns(True, np.asarray(z["W_R1"], np.float64), "log")[0],
                                         [(jnp.asarray(Wt), jnp.asarray(b)) for Wt, b in z["P"]])
    return M


def score(M, r, F10_32, e, e_alt, w, sd):
    """rows of one record for every model: r (target), r per field, hw shares, r_alt (the other target)"""
    _, jnp = NN.jx()
    v = NN.to_dev(dict(r, sd=sd, w=w), F10_32, e)
    hwe = NN.hw_parts(v["e"])
    w2 = np.asarray(w, np.float64) ** 2
    ea = np.asarray(e_alt, np.float64) if e_alt is not None else None
    out = []
    for nm, (y_of, P) in M.items():
        rr, rf, res, e2, c = NN.r_of_record(y_of, P, v)
        hwl = NN.hw_parts(v["e"] - c)
        row = dict(model=nm, rid=r["rid"], case=r["case"], set=r["set"], iteration=r["iteration"], step=r["step"],
                   k=r["k"], q_k=r["q_k"], qhat=r["qhat"], r=rr, src=r.get("arm", "HT"), kind=r.get("kind", ""))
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
        if ea is not None:
            cn = np.asarray(c)
            ra = np.sum(((ea - cn).reshape(5, -1)) ** 2, axis=1)
            e2a = np.sum((ea.reshape(5, -1)) ** 2, axis=1)
            row["r_alt"] = float(np.sqrt(np.sum(w2 * ra) / np.sum(w2 * e2a)))
        out.append(row)
    return out


def eval_il(H, M, recs, target, part):
    """every IL-V / IL-H record (fires and plain-after) of one capture, every model; resumable by part file"""
    pp = os.path.join(H, "eval_parts", "il_%s.json" % part)
    if os.path.exists(pp):
        return json.load(open(pp))
    rows = []
    sel = sorted((r for r in recs if r["set"] in ("ILV", "ILH")), key=lambda r: r["rid"])
    for r in sel:
        try:
            F10, e, ea, sd, w = il_fields(r, target)
        except ValueError as ex:
            say("eval: %s skipped (%s)" % (r["rid"], ex))
            continue
        rr = dict(r)
        rr["set"] = r["set"] + ("" if r["kind"] in FIRE_KINDS else "_plain")
        if r["kind"] not in FIRE_KINDS:
            rr["iteration"] = "first"
        rows += score(M, rr, F10.astype(np.float32), e, ea, w, sd)
        if STOP["flag"]:
            return "stopped"
    os.makedirs(os.path.dirname(pp), exist_ok=True)
    JC.wjson(pp, rows)
    return rows


def eval_ht(a, H, M, recs):
    """the universe's V and H records (NN-OOL's HT sets), every model; resumable by chunk"""
    sr = sorted((r for r in recs if r["set"] in ("V", "H")), key=lambda r: r["rid"])
    if getattr(a, "max_eval", 0):
        sr = CF._thin(sr, a.max_eval)
    pd_ = os.path.join(H, "eval_parts")
    os.makedirs(pd_, exist_ok=True)
    chunks = CF._chunks(sr, 32)
    NN.open_store(a)
    rows = []
    for ci, ch in enumerate(chunks):
        pp = os.path.join(pd_, "ht_%05d.json" % ci)
        if not os.path.exists(pp):
            if STOP["flag"]:
                return "stopped"
            out = []
            for r in ch:
                rr, F10, e = NN.load_eval(r)
                out += score(M, dict(rr, set=r["set"]), F10, e, None, np.asarray(r["w"], np.float64),
                             np.asarray(r["sd"], np.float64))
            JC.wjson(pp, out)
        rows += json.load(open(pp))
    return rows


def shift_rows(by):
    """the shift column per model and capture: median r IL-H / HT-H on KHk0p0336_64 (fires), IL-V / HT-V per fit case"""
    out = []
    for nm, rows in by.items():
        ht = [x for x in rows if x["src"] == "HT"]
        for arm in ARMS_IL:
            il = [x for x in rows if x["src"] == arm]
            pairs = [("H", "KHk0p0336_64", "ILH", "H")] + [("V", c, "ILV", "V") for c in ("KHr_64", "TGVk0p2_64")]
            for lab, case, s_il, s_ht in pairs:
                a_ = [x["r"] for x in il if x["set"] == s_il and x["case"] == case]
                b_ = [x["r"] for x in ht if x["set"] == s_ht and x["case"] == case]
                ma, mb = (float(np.median(a_)) if a_ else None), (float(np.median(b_)) if b_ else None)
                out.append(dict(model=nm, capture=arm, set=lab, case=case, n_il=len(a_), n_ht=len(b_), median_r_il=ma,
                                median_r_ht=mb, shift=(ma / mb if ma is not None and mb else None)))
    return out


def tables(H, by):
    O = os.path.join(H, "offline")
    os.makedirs(os.path.join(O, "rec"), exist_ok=True)
    cols = NN.FIELD_COLS + ["src", "kind", "r_alt"]
    for nm, rows in by.items():
        JC.write_csv(os.path.join(O, "rec", "%s.csv" % nm), rows, cols)
    sets = ("V", "H", "ILV", "ILH", "ILV_plain", "ILH_plain")
    for ref in ("A-L1", "R-1"):
        a10 = []
        for src in ["HT"] + list(ARMS_IL):
            rmap = {x["rid"]: x["r"] for x in by[ref] if x["src"] == src}
            for nm, rows in by.items():
                if nm == ref:
                    continue
                meta = dict(block="IL-R1", task=nm, kind=("closed form" if nm[0] in "ARF" else "network"), tier=src,
                            features_or_parameters="", price_per_fire="", reference=ref,
                            note="record only; rows of source %s (HT = HERM trajectories, else the capture)" % src)
                a10 += JC.cell_rows(meta, [x for x in rows if x["src"] == src], rmap, sets=sets)
        JC.write_csv(os.path.join(O, "ilr1_a10_vs%s.csv" % ref.replace("-", "")), a10 or [dict.fromkeys(JC.RESULT_COLS, "")],
                     JC.RESULT_COLS)
    sh = shift_rows(by)
    SF.HI._wcsv(os.path.join(O, "ilr1_shift.csv"), sh or [dict(empty=1)])
    return dict(models=sorted(by), n_rows={k: len(v) for k, v in by.items()}, shift_rows=len(sh))


# ================================================================================================ driver
def run_all(a):
    H = job_dir(a)
    out_guard(a, H)
    for s in ("done", "W", "log", "train", "offline", "eval_parts"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    # gate (a), in-loop: the counts from the real files, first
    info, il = counts(a.night)
    info.update(target=a.target, tree_commit=J.tree(), target_note=(
        "target e_tight = u* - u_k - d_tight (spec FROM_LANE_097 section (a), marked Sanaa's decision [S]: R-1's stored "
        "definition, one definition for the pooled data); inputs = the deployed d the solver applied; e_dep scored beside "
        "it (r_alt)" if a.target == "tight" else "target e_dep = u* - u_k - d_dep (--target dep)"))
    JC.wjson(os.path.join(H, "done", "il_counts.json"), info)
    say("in-loop counts: %s" % {k: (v["fit_records_by_rung"], v["il_v_fires"], v["il_h_fires"]) for k, v in info["arms"].items()})
    if not info["ok"]:
        JC.wjson(os.path.join(H, "done", "il_counts_FAILED.json"), info)
        say("GATE (a, in-loop) NOT HELD: %s" % info["why"])
        return 5
    if a.counts_only:
        return 0
    if SF.SC.sha256(os.path.join(a.night, SNET_PARAMS)) != SNET_SHA:
        say("STOP: S-net's network %s is not the pinned file" % SNET_PARAMS)
        return 2
    # R-1's universe and cache (j4_nn, unchanged)
    try:
        recs, specs, fitr, seeds, uinfo = NN.universe_and_fit(a)
    except NN._Gate as g:
        JC.wjson(os.path.join(H, "done", "nn_gate_FAILED.json"), dict(g.info, ok=False))
        return g.rc
    a.specs = specs
    t0 = time.time()
    cache = NN.build_cache(a, fitr, specs, seeds)
    rc, W_AL1, W_R1 = NN.gate_step(a, H, cache, recs)
    if rc:
        return rc
    ph = dict(r1_cache_s=time.time() - t0)
    # the in-loop caches
    t0 = time.time()
    ilc = {}
    for arm in ARMS_IL:
        ilc[arm] = build_il_cache(il[arm], seed_ranks(il[arm], arm), keep_x=(arm == "cap_net_2"), target=a.target,
                                  workers=a.workers)
    ph["il_cache_s"] = time.time() - t0
    # closed forms
    R1 = dict(om=cache["om"], A=cache["A"], XT=cache["XT"])
    W = {"A-L1": W_AL1, "R-1": W_R1}
    W["F-IL"] = closed_form_multi([(ilc["cap_t3"], 1.0)])[0]
    W["F-PO"] = closed_form_multi([(R1, 1.0), (ilc["cap_t3"], 1.0)])[0]
    W["F-X"] = closed_form_multi([(R1, 1.0), (ilc["cap_net_2"], 1.0)])[0]
    W["F-B"] = closed_form_multi([(R1, 1.0), (ilc["cap_t3"], 1.0), (ilc["cap_net_2"], 1.0)])[0]
    W0 = closed_form_multi([(R1, 1.0), (ilc["cap_t3"], 0.0)])[0]
    po0 = SF.rel_dev(W0, W_R1)
    gb = dict(ok=bool(po0 <= PO_TOL), F_PO_inloop_weight0_vs_R1=po0, tol=PO_TOL,
              n_fit=dict(R1=len(fitr), cap_t3=len(ilc["cap_t3"]["rids"]), cap_net_2=len(ilc["cap_net_2"]["rids"])))
    JC.wjson(os.path.join(H, "done", "il_gate_b.json"), gb)
    if not gb["ok"]:
        say("GATE (b, in-loop) NOT HELD: F-PO with weight 0 vs R-1 %.3e" % po0)
        return 5
    for nm in ("F-IL", "F-PO", "F-X", "F-B"):
        np.savez(os.path.join(H, "W", "%s.npz" % nm), W1=W[nm], offs=np.array([[-1 if ax is None else ax, o] for ax, o in NN.OFF7]))
    NN.open_store(a)
    if NN.path_check(a, H, recs, W_AL1):
        return 5
    # N-PO: the linear part = the closed form on R-1 + cap_net_2, frozen; NN-OOL's LS training
    cfg = NN.cfg_of(a)
    seeds_n = cfg["seeds"]
    dev = NN.host_cache(concat_caches(cache, ilc["cap_net_2"]))
    W_NPO = W["F-X"]
    n_points = int(dev["X"].shape[1])
    del cache
    val = NN.load_val(a, recs, cfg["val_n"])
    mg = NN.mem_gate(NN.train_programs(W_NPO, n_points), NN.tree_bytes(val))
    mg.update(n_fit=int(dev["X"].shape[0]), cache_host_bytes=int(sum(x.nbytes for x in dev.values())), phases=ph)
    JC.wjson(os.path.join(H, "done", "il_mem_gate.json"), mg)
    if not mg["ok"]:
        return 6
    net_names = ["LS_s%d" % s for s in seeds_n]
    t0 = time.time()
    for nm in net_names:
        if NN.train_one(H, nm, dev, W_NPO, val, cfg) == "stopped":
            return 0
    ph["train_s"] = time.time() - t0
    del dev, val
    # the table
    t0 = time.time()
    M = models(H, a, W, net_names)
    by = {}
    ht = eval_ht(a, H, M, recs)
    if ht == "stopped":
        return 0
    parts = [ht]
    for arm in ARMS_IL:
        x = eval_il(H, M, il[arm], a.target, arm)
        if x == "stopped":
            return 0
        parts.append(x)
    for rows in parts:
        for row in rows:
            row = dict(row)
            by.setdefault(row.pop("model"), []).append(row)
    ph["eval_s"] = time.time() - t0
    try:
        ti = tables(H, by)
        rc = 0
    except Exception as ex:                               # noqa: BLE001  record only
        ti, rc = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300])), 4
    JC.wjson(os.path.join(H, "done", "il_status.json"), dict(ti, ok=rc == 0, phases_s=ph, tree_commit=J.tree(),
                                                             target=a.target, seeds=list(seeds_n), steps=cfg["steps"]))
    if rc == 0:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    say("round 1 %s; phases %s" % ("done" if rc == 0 else "tables failed: %s" % ti, ph))
    return rc


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("all", "counts"))
    p.add_argument("--night", required=True)
    p.add_argument("--cf")
    p.add_argument("--cf2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--max-eval", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--target", choices=("tight", "dep"), default="tight")
    a = p.parse_args(argv)
    a.max_records, a.counts_only = 0, a.cmd == "counts"
    for s_ in (signal.SIGTERM, getattr(signal, "SIGUSR1", signal.SIGTERM)):
        signal.signal(s_, NN._on_term)
    return run_all(a)


if __name__ == "__main__":
    sys.exit(main())
