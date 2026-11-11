"""hq_scan.py -- why the out-of-loop NN2 v2.1 net fails on high-q half-step pieces (investigation 11 Nov 2026).
READ-ONLY analysis of the nn2_data_v3 reduced records (trainer layout) and the net n2v2_out.  Every quantity the pipeline
already produces is taken from the pipeline's own code: records via n2v2_data.iter_records, the population via
n2v2_train.usable_reason, the weight via n2v2_train.weight_of, the 23 inputs via n2v2_train.x_of (= features.pass_channels
+ the standardised constants), the net via models.load_net + n2v2_train.predictor, its output unit via n2v2_train.to_qfree.
New here are only per-record diagnostics (norms, alignments, rates read from the step's DONE.json pass log).

  python hq_scan.py scan  --root R --steps S --model M --out O --shard i --nshard n     (one shard; resumable)
  python hq_scan.py merge --out O                                                       (rows_*.jsonl -> per_record.csv)
  python hq_scan.py plots --root R --steps S --model M --out O --list L                  (field slices of listed records)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

TREE = os.environ["S5_CODE_ROOT"]
CODE = os.path.join(TREE, "experiments", "S5_3d", "nn2_retrain_v2", "code")
for p_ in (TREE, CODE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
os.environ.setdefault("N2V2_PRESET", "g10p")
import n2v2_data as V  # noqa: E402
import n2v2_names as NM  # noqa: E402
import n2v2_train as TR  # noqa: E402

SPLITS = ("train", "select", "test_rung", "test_both")
COL = "y_fd"            # the headline score column of the report (u* - u_k - d_k) / max|d_k|
COLT = "y_fd_tight"     # the trained column


def load_net(model):
    from ml3d.g7 import models as Mo
    import hashlib
    m = Mo.load_manifest(model)
    with open(os.path.join(model, "weights.pkl"), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    net = Mo.load_net(model)
    return TR.net_spec_of_manifest(TR.predictor(net), m), sha


def predict(spec, z, q_override=None):
    """the net's output in the q-free unit, through the production x_of / to_qfree; q_override replaces the clean q of
    the q channel (raw4_clean[3] = log10 max(q, 1e-3), the builder's own convention)"""
    zz = z
    if q_override is not None:
        zz = dict(z)
        r = np.array(z["raw4_clean"], dtype=np.float64)
        r[3] = math.log10(max(float(q_override), 1e-3))
        zz["raw4_clean"] = r
    X = TR.x_of(zz, spec["consts"], spec["q_input"])[None]
    P = np.asarray(spec["predict"](X), dtype=np.float64)
    return TR.to_qfree(spec, P[0], zz)


def _dot(a, b):
    return float(np.sum(a * b))


def _cos(a, b):
    na, nb = math.sqrt(_dot(a, a)), math.sqrt(_dot(b, b))
    return _dot(a, b) / (na * nb) if na > 0 and nb > 0 else None


def _pr(a):
    """participation ratio (sum a^2)^2 / (n sum a^4): 1 = spread evenly, 1/n = one cell"""
    a2 = a * a
    s2, s4 = float(np.sum(a2)), float(np.sum(a2 * a2))
    return (s2 * s2) / (a.size * s4) if s4 > 0 else None


class Done:
    def __init__(self, steps):
        self.steps, self.cache = steps, {}

    def get(self, sid):
        if sid not in self.cache:
            p = os.path.join(self.steps, sid, "DONE.json")
            try:
                with open(p) as fh:
                    self.cache = {sid: json.load(fh)}
            except (OSError, ValueError):
                self.cache = {sid: None}
        return self.cache[sid]


def pass_info(done, sc):
    """rates of the record's own solve from the step's DONE.json pass log (the scheme's |D_k| / nu and q per pass) and
    the target continuation series (route picard_psi): q at k-1, k, k+1, k+2; the solve's last rates; the sum of the
    future increments (an upper bound of |e_(k+1)| / nu by the triangle inequality)"""
    out = {}
    if done is None:
        return dict(pl_status="no DONE.json")
    sid_ = int(str(sc.get("solve_id", "/solve-01")).split("solve")[-1])
    sv = [s for s in done.get("solves", []) if int(s.get("id", -9)) == sid_]
    if not sv:
        return dict(pl_status="solve not in DONE.json")
    s = sv[0]
    ps = s.get("passes") or []
    k = int(sc["k"])
    byk = {int(p["k"]): p for p in ps}
    out["pl_status"] = "ok"
    out["pl_npass"] = len(ps)
    out["pl_kpos"] = k / max(len(ps) - 1, 1)
    out["pl_solve_stop_test"] = (ps[-1].get("test") if ps else None)
    for off, nm in ((-1, "q_km1"), (0, "q_k_log"), (1, "q_kp1"), (2, "q_kp2")):
        p = byk.get(k + off)
        out[nm] = (float(p["q"]) if p is not None and p.get("q") is not None else None)
    p = byk.get(k)
    out["Dnu_k_log"] = float(p["D_over_nu"]) if p is not None else None
    rates = [float(p["q"]) for p in ps if p.get("q") is not None and int(p["k"]) >= 2]
    out["q_solve_last3_median"] = float(np.median(rates[-3:])) if rates else None
    out["q_solve_max"] = float(max(rates)) if rates else None
    out["q_solve_min_k2"] = float(min(rates)) if rates else None
    fut = [float(p["D_over_nu"]) for p in ps if int(p["k"]) > k]
    tg = (done.get("targets") or {}).get(str(sid_)) or {}
    cs = tg.get("cont_series") or []
    out["target_route_log"] = tg.get("route")
    out["n_future_passes"] = len(fut)
    if tg.get("route") == "picard_psi" and cs:
        out["future_sum_over_nu"] = float(sum(fut) + sum(float(x) for x in cs))
        cr = [cs[i + 1] / cs[i] for i in range(min(len(cs) - 1, 6)) if cs[i] > 0]
        out["q_cont_first5_median"] = float(np.median(cr[:5])) if cr else None
        out["cont_first_over_nu"] = float(cs[0])
    else:
        out["future_sum_over_nu"] = None
        out["q_cont_first5_median"] = None
        out["cont_first_over_nu"] = None
    return out


SC_KEYS = ("split", "case", "N", "third", "window", "v2kind", "kind_v3", "k", "k_band", "depth", "h", "dt", "M", "step",
           "priority", "sample", "solve_id", "q_clean", "q_in_clean", "q_in", "rate", "nd", "nu", "D_over_nu",
           "e_k_over_nu", "q_exact", "d_tight_vs_rec", "cfl", "solve_status", "solve_reason", "solve_npass",
           "solve_useful", "solve_rec_stopped_at", "target_route", "target_status", "target_res", "target_map",
           "target_label", "target_polish_status", "target_polish_best", "target_polish_gap_over_nu",
           "target_cont_status", "target_cont_best", "target_cont_gap_over_nu", "target_newton_converged",
           "target_newton_res", "step_outcome", "t_step", "t_solve0", "c_start")


def record_row(f, sc, spec, done):
    row = {k: sc.get(k) for k in SC_KEYS}
    row["path"] = f
    ok_t, why_t = TR.usable_reason(sc, COLT)
    ok_f, why_f = TR.usable_reason(sc, COL)
    row.update(usable_tight=int(ok_t), usable_fd=int(ok_f), usable_reason=why_t)
    qc = sc.get("q_clean")
    row["weight_w"] = TR.weight_of(sc) if qc is not None else None
    row["q_band"] = (NM.q_band_label(NM.q_band(qc)) if NM.q_band(qc) is not None else "q_none")
    row.update(pass_info(done, sc))
    with np.load(f, allow_pickle=False) as zf:
        z = {k: np.array(zf[k]) for k in ("x19", "raw4", "raw4_clean", "s", "sd", "su", COL, COLT) if k in zf.files}
    sd = np.asarray(z["sd"], dtype=np.float64)
    dh = np.asarray(z["x19"][0:5], dtype=np.float64)          # d_k / max|d_k| per field (pass_channels ch 0-4)
    dph = np.asarray(z["x19"][5:10], dtype=np.float64)        # d_(k-1) / max|d_k|
    t = np.asarray(z[COL], dtype=np.float64)
    tt = np.asarray(z[COLT], dtype=np.float64)
    ncell = float(np.prod(t.shape[1:]))
    # ---- consistency of the q channel: raw4_clean[3] = log10 max(q_clean, 1e-3)
    row["chk_qchan"] = float(z["raw4_clean"][3] - math.log10(max(float(qc), 1e-3))) if qc is not None else None
    row["chk_raw4_eq_clean"] = float(np.max(np.abs(z["raw4"] - z["raw4_clean"])))
    # ---- sizes and shapes
    row["ms_t"] = float(np.mean(t * t))                       # this record's zero-net mse (unweighted, over fields x cells)
    row["ms_tt"] = float(np.mean(tt * tt))
    row["rms_t"] = math.sqrt(row["ms_t"])
    row["rms_dhat"] = math.sqrt(float(np.mean(dh * dh)))      # rms / max of d_k (1 = flat, small = localised)
    row["rms_dprevhat"] = math.sqrt(float(np.mean(dph * dph)))
    row["pr_dhat"] = _pr(dh)
    row["pr_t"] = _pr(t)
    row["cos_t_dhat"] = _cos(t, dh)
    row["beta_t"] = _dot(t, dh) / max(_dot(dh, dh), 1e-300)   # t ~ beta d_k / max|d_k| (Picard: beta = q/(1-q))
    row["cos_d_dprev"] = _cos(dh, dph)
    row["ratio_dprev_d_l2"] = math.sqrt(_dot(dph * sd[:, None, None, None], dph * sd[:, None, None, None]) /
                                        max(_dot(dh * sd[:, None, None, None], dh * sd[:, None, None, None]), 1e-300))
    row["cos_t_tt"] = _cos(t, tt)
    row["rel_t_minus_tt"] = math.sqrt(_dot(t - tt, t - tt) / max(_dot(t, t), 1e-300))
    # ---- the generator's scalar norms vs the stored arrays (independent: identifies the norm, checks the target)
    d_abs = dh * sd[:, None, None, None]
    e1 = t * sd[:, None, None, None]                          # u* - u_k - d_k = e_(k+1), physical units (float32 stored)
    l2d, l2e1 = math.sqrt(_dot(d_abs, d_abs)), math.sqrt(_dot(e1, e1))
    row["l2_d"], row["l2_e1"] = l2d, l2e1
    row["nd_over_l2d"] = float(sc["nd"]) / l2d if l2d > 0 else None
    row["A_arrays"] = l2e1 / l2d if l2d > 0 else None          # |e_(k+1)| / |d_k| from the arrays (2-norm)
    qx, ek = sc.get("q_exact"), sc.get("e_k_over_nu")
    row["A_scalar"] = (float(qx) * float(ek) / float(sc["D_over_nu"])) if (qx is not None and ek is not None) else None
    if qx is not None and float(qx) < 1:
        row["A_upper"] = float(qx) / (1.0 - float(qx))         # identity: q_ex/(1+q_ex) <= A <= q_ex/(1-q_ex)
        row["A_lower"] = float(qx) / (1.0 + float(qx))
    row["A_picard_qclean"] = float(qc) / (1.0 - float(qc)) if (qc is not None and float(qc) < 1) else None
    qn = row.get("q_kp1")
    row["A_picard_qnext"] = float(qn) / (1.0 - float(qn)) if (qn is not None and float(qn) < 1) else None
    row["e1_over_nu"] = float(qx) * float(ek) if (qx is not None and ek is not None) else None
    lab = sc.get("target_cont_best") if sc.get("target_route") == "picard_psi" else sc.get("target_newton_res")
    row["label_tol_over_nu"] = lab
    row["label_noise_ratio"] = (float(lab) / row["e1_over_nu"]) if (lab is not None and row["e1_over_nu"]) else None
    # ---- per field
    for i, fn in enumerate(("rho", "mx", "my", "mz", "E")):
        row["sd_" + fn] = float(sd[i])
        row["rms_t_" + fn] = math.sqrt(float(np.mean(t[i] ** 2)))
        row["rms_dhat_" + fn] = math.sqrt(float(np.mean(dh[i] ** 2)))
        row["beta_t_" + fn] = _dot(t[i], dh[i]) / max(_dot(dh[i], dh[i]), 1e-300)
        row["cos_t_dhat_" + fn] = _cos(t[i], dh[i])
    # ---- the net (production path)
    if spec is not None:
        p = predict(spec, z)
        r = t - p
        row["ms_p"] = float(np.mean(p * p))
        row["ms_r"] = float(np.mean(r * r))
        row["ms_r_tight"] = float(np.mean((tt - p) ** 2))
        row["ev_rec"] = 1.0 - row["ms_r"] / row["ms_t"] if row["ms_t"] > 0 else None
        row["cos_t_p"] = _cos(t, p)
        row["amp_p_over_t"] = math.sqrt(row["ms_p"] / row["ms_t"]) if row["ms_t"] > 0 else None
        row["beta_p"] = _dot(p, dh) / max(_dot(dh, dh), 1e-300)
        row["cos_p_dhat"] = _cos(p, dh)
        row["proj_t_on_p"] = _dot(t, p) / max(_dot(p, p), 1e-300)   # best rescale of p (1 = right amplitude)
        for i, fn in enumerate(("rho", "mx", "my", "mz", "E")):
            row["rms_p_" + fn] = math.sqrt(float(np.mean(p[i] ** 2)))
            row["cos_t_p_" + fn] = _cos(t[i], p[i])
            row["beta_p_" + fn] = _dot(p[i], dh[i]) / max(_dot(dh[i], dh[i]), 1e-300)
            row["ms_r_" + fn] = float(np.mean(r[i] ** 2))
            row["ms_rt_" + fn] = float(np.mean((tt[i] - p[i]) ** 2))     # residual vs the TRAINED column y_fd_tight
            row["ms_tt_" + fn] = float(np.mean(tt[i] ** 2))
            row["ms_t_" + fn] = float(np.mean(t[i] ** 2))
        # counterfactual q inputs (H7): the same record with the q channel at another rate
        for nm, qv in (("qexact", qx), ("qnext", qn), ("q05", 0.5), ("q03", 0.3), ("q09", 0.9)):
            if qv is None or not math.isfinite(float(qv)) or float(qv) <= 0:
                row["ms_r_" + nm] = None
                row["ms_p_" + nm] = None
                continue
            pc = predict(spec, z, q_override=float(qv))
            row["ms_r_" + nm] = float(np.mean((t - pc) ** 2))
            row["ms_p_" + nm] = float(np.mean(pc * pc))
        # the zero-q-channel sensitivity: d p / d log10 q (finite difference, rms)
    row["ncell"] = ncell
    return row


def scan(a):
    os.makedirs(a.out, exist_ok=True)
    spec, sha = (load_net(a.model) if a.model != "none" else (None, None))
    rows_p = os.path.join(a.out, "rows_%02d.jsonl" % a.shard)
    have = set()
    if os.path.exists(rows_p):
        with open(rows_p) as fh:
            for ln in fh:
                try:
                    have.add(json.loads(ln)["path"])
                except (ValueError, KeyError):
                    pass
    done = Done(a.steps)
    n, t0 = 0, time.time()
    with open(rows_p, "a") as fh:
        for i, (f, sc) in enumerate(V.iter_records(a.root, list(SPLITS))):
            if i % a.nshard != a.shard or f in have:
                continue
            if a.limit and n >= a.limit:
                break
            try:
                row = record_row(f, sc, spec, done.get(sc.get("sample")))
                row["net_sha256"] = sha
            except Exception as ex:                       # noqa: BLE001  recorded, never silent
                row = dict(path=f, error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
            fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            n += 1
            if n % 25 == 0:
                print("[hq_scan %d] %d records, %.1f s" % (a.shard, n, time.time() - t0), flush=True)
    print("[hq_scan %d] done %d new records in %.1f s" % (a.shard, n, time.time() - t0), flush=True)


def pred(a):
    """Task A stage 0: the net's q-free output p (float32, 5 x N^3) of every record, through the production x_of /
    predictor / to_qfree, saved as <out>/pred/<split>__<case>__N<rung>__<r_j>.npy (the scheme-norm stage multiplies by
    max|d_k| per field: c_k = sigma_f max|d_k|_f y = max|d_k|_f p)"""
    spec, sha = load_net(a.model)
    od = os.path.join(a.out, "pred")
    os.makedirs(od, exist_ok=True)
    n = 0
    for i, (f, sc) in enumerate(V.iter_records(a.root, list(SPLITS))):
        if i % a.nshard != a.shard:
            continue
        if a.limit and n >= a.limit:
            break
        dst = os.path.join(od, "%s__%s__N%04d__%s.npy" % (sc["split"], sc["case"], int(sc["N"]),
                                                          os.path.basename(f)[:-4]))
        if os.path.exists(dst):
            continue
        with np.load(f, allow_pickle=False) as zf:
            z = {k: np.array(zf[k]) for k in ("x19", "raw4", "raw4_clean", "s", "sd")}
        p = predict(spec, z).astype(np.float32)
        np.save(dst + ".tmp.npy", p)
        os.replace(dst + ".tmp.npy", dst)
        n += 1
    print("[pred %d] %d records, net sha %s" % (a.shard, n, sha), flush=True)


def count(a):
    """review B1: the reader's own population of the root (n2v2_data.iter_records over SPLITS: every record the scan
    visits) and its usable part (n2v2_train.usable_reason on the score column), with the smoke limit applied per
    shard exactly as scan applies it -> <out>/n_expected.json; check() requires per_record.csv to have exactly
    n_expected rows"""
    per_shard, n_use, per_split = [0] * a.nshard, 0, {}
    for i, (f, sc) in enumerate(V.iter_records(a.root, list(SPLITS))):
        per_shard[i % a.nshard] += 1
        per_split[sc.get("split")] = per_split.get(sc.get("split"), 0) + 1
        n_use += int(TR.usable_reason(sc, COL)[0])
    n_all = sum(per_shard)
    n_exp = sum(min(n, a.limit) for n in per_shard) if a.limit else n_all
    res = dict(n_expected=n_exp, n_records=n_all, n_usable_fd=n_use, per_split=per_split, per_shard=per_shard,
               limit=a.limit, nshard=a.nshard, root=a.root,
               rule="n2v2_data.iter_records(root, %s); usable = n2v2_train.usable_reason(sc, '%s')" % (list(SPLITS), COL))
    with open(os.path.join(a.out, "n_expected.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("count: %s" % res, flush=True)


def merge(a):
    import csv
    import glob
    rows = []
    for p in sorted(glob.glob(os.path.join(a.out, "rows_*.jsonl"))):
        with open(p) as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    rows.append(json.loads(ln))
                except ValueError:                        # a line cut by a kill (scancel / preemption)
                    print("merge: skipped a partial line in %s" % p)
    seen, uniq = set(), []
    for r in rows:                                        # a record re-done after a partial line: keep the first
        if r.get("path") in seen:
            continue
        seen.add(r.get("path"))
        uniq.append(r)
    rows = uniq
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(a.out, "per_record.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("not recorded" if r.get(k) is None else r.get(k)) for k in keys})
    print("merge: %d rows, %d columns, %d errors" % (len(rows), len(keys), sum(1 for r in rows if "error" in r)))


def plots(a):
    """mid-plane (z = N/2) and target-peak-plane slices of t, the net p and d_k / max|d_k| for the listed records;
    seismic, gaussian interpolation, symmetric limits per row, no text on the canvases (captions in the report)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spec, _sha = load_net(a.model)
    with open(a.list) as fh:
        items = [ln.strip().split("\t") for ln in fh if ln.strip()]
    os.makedirs(os.path.join(a.out, "png"), exist_ok=True)
    for tag, f in items:
        with np.load(f, allow_pickle=False) as zf:
            z = {k: np.array(zf[k]) for k in ("x19", "raw4", "raw4_clean", "s", "sd", "su", COL)}
        t = np.asarray(z[COL], dtype=np.float64)
        p = predict(spec, z)
        dh = np.asarray(z["x19"][0:5], dtype=np.float64)
        N = t.shape[-1]
        kz = int(np.argmax(np.sum(t * t, axis=(0, 1, 2))))
        for pl, iz in (("mid", N // 2), ("peak", kz)):
            fig, ax = plt.subplots(4, 5, figsize=(15, 12.4))
            for j in range(5):
                lim = max(float(np.max(np.abs(t[j][:, :, iz]))), float(np.max(np.abs(p[j][:, :, iz]))), 1e-30)
                for r_, (arr, L) in enumerate(((t[j], lim), (p[j], lim), (t[j] - p[j], lim),
                                               (dh[j], max(float(np.max(np.abs(dh[j][:, :, iz]))), 1e-30)))):
                    a_ = ax[r_, j]
                    a_.imshow(arr[:, :, iz].T, cmap="seismic", vmin=-L, vmax=L, origin="lower", interpolation="gaussian",
                              aspect="equal")
                    a_.set_xticks([])
                    a_.set_yticks([])
            fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.03, hspace=0.03)
            fig.savefig(os.path.join(a.out, "png", "%s_%s.png" % (tag, pl)), dpi=80)
            plt.close(fig)
        print("plots: %s (%s) peak z %d" % (tag, f, kz), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("scan", "merge", "plots", "pred", "count"))
    ap.add_argument("--root")
    ap.add_argument("--steps")
    ap.add_argument("--model", default="none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--list")
    ap.add_argument("--limit", type=int, default=0)        # smoke only: at most this many new records per shard
    a = ap.parse_args(argv)
    {"scan": scan, "merge": merge, "plots": plots, "pred": pred, "count": count}[a.cmd](a)


if __name__ == "__main__":
    main()
