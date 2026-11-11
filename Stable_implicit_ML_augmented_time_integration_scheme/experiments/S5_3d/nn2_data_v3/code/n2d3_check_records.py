"""n2d3_check_records.py -- the record check of an assembled NN2 data v3 trainer root, before any training (Sanaa 10 Nov:
CPU check job on the reduced set, then the out-of-loop training only if it is clean).  numpy only (no jax, no GPU).

Every record is read with the v2.1 TRAINER's own code (branch nn2-retrain-v2-20261109; --trainer-code or
N2D3_TRAINER_CODE = the dir holding n2v2_data.py / n2v2_train.py / n2v2_names.py), never a re-implemented reader:
  A. n2v2_data.data_inputs (the trainer job's own inputs check: formats, preset label, every listed record file exists)
  B. n2v2_data.iter_records over the trainer's splits -> counts per split vs --expect; every r_<j>.npz on disk is listed
     by its meta.json (no orphan, none missing); the folder's split = the record's split
  C. split by WHOLE STEP: no sample (step) id in two splits
  D. the trainer's input constants and target scale from the usable fit records: n2v2_train.consts_of, sigma_of
  E. per record (parallel workers): every array the trainer and its evaluation read is present; all arrays finite
     (np.isfinite(...).all()); the 23-channel input n2v2_train.x_of(z, consts) (3-D records) and the trained target
     column / sigma in float32 (build_memmap's operation) finite; sd > 0; shapes / dtypes one signature per case;
     the scalars the trainer reads present and finite; preset = the data label; the label's own residual
     (route picard_psi: target_cont_best; +fd_polish: target_polish_best; +newton_root: target_newton_res) and
     target_res <= --res-tol where stored; n2v2_train.usable_reason tabled (an unusable record is NOT bad: the trainer
     drops it and counts it; it is reported)
Output: a per-(case, N, split) table + the list of bad records (md + json); rc 0 only if everything is clean, else 1
(2 = the check could not run: bad arguments / trainer code missing).
    python -B n2d3_check_records.py --root <trainer_root> --trainer-code <dir> \
        --expect train=1202,select=291,test_both=274,test_rung=841 --workers 8 --out <dir>"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

# arrays the trainer (build_memmap: x19, raw4_clean, the target column) and its evaluation (ev_tables / to_qfree: s, sd;
# raw4 for the legacy q input) read; y_fd + su are the data's declared extra columns (n2d3 record_arrays)
TRAINER_ARRAYS = ("x19", "raw4_clean", "raw4", "s", "sd")
DATA_ARRAYS = ("su", "y_fd", "y_fd_tight")
# scalars the trainer reads (usable_reason / train_filter / weight_of / kind_counts / ids_of / group_keys)
REQ_SCALARS = ("format", "usable", "k", "k_band", "v2kind", "split", "case", "N", "third", "window", "solve_sha",
               "q_clean", "q_in_clean", "q_in", "nd", "nu", "L_index", "sample", "preset", "target_route")
NUM_SCALARS = ("k", "N", "third", "window", "q_clean", "q_in_clean", "q_in", "nd", "nu", "L_index")
RES_TOL = 1e-11
_W = {}


def load_trainer(code):
    if not code or not os.path.isfile(os.path.join(code, "n2v2_data.py")):
        raise SystemExit("REFUSED (rc 2): trainer code dir %r has no n2v2_data.py (--trainer-code / N2D3_TRAINER_CODE)"
                         % code)
    if code not in sys.path:
        sys.path.insert(0, code)
    import n2v2_data as V
    import n2v2_names as TN
    import n2v2_train as T
    for m in (V, TN, T):
        if os.path.dirname(os.path.abspath(m.__file__)) != os.path.abspath(code):
            raise SystemExit("REFUSED (rc 2): %s imported from %s, not the trainer code %s" % (m.__name__, m.__file__, code))
    return V, TN, T


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def label_residual(sc):
    """(name, value) of the residual of the label's own route (None value: not stored)"""
    r = str(sc.get("target_route") or "")
    if r.endswith("+fd_polish"):
        k = "target_polish_best"
    elif r.endswith("+newton_root") or r.startswith("newton"):
        k = "target_newton_res"
    elif r == "picard_psi":
        k = "target_cont_best"
    else:
        return "route %r" % r, None
    return k, sc.get(k)


def _init(code, consts, sigma, column, preset, res_tol):
    V, TN, T = load_trainer(code)
    _W.update(T=T, consts=consts, sigma=np.asarray(sigma, dtype=np.float64), column=column, preset=preset,
              res_tol=float(res_tol))


def check_one(item):
    """(path, folder split, scalars) -> dict(bad=[reasons], sig, usable, why, route, res)"""
    f, folder_split, sc = item
    T, column = _W["T"], _W["column"]
    bad = []
    out = dict(f=f, case=sc.get("case"), N=sc.get("N"), split=folder_split, sample=sc.get("sample"),
               route=str(sc.get("target_route")))
    # scalars
    miss = [k for k in REQ_SCALARS if k not in sc]
    if miss:
        bad.append("missing scalars %s" % miss)
    nonf = [k for k in NUM_SCALARS if k in sc and sc[k] is not None and fnum(sc[k]) is None]
    if nonf:
        bad.append("non-finite scalars %s" % nonf)
    if sc.get("split") != folder_split:
        bad.append("scalars split %r in folder %r" % (sc.get("split"), folder_split))
    if sc.get("preset") != _W["preset"]:
        bad.append("preset %r (data label %r)" % (sc.get("preset"), _W["preset"]))
    rk, rv = label_residual(sc)
    out["res_key"] = rk
    if rv is None:
        out["res"] = None
    elif fnum(rv) is None:
        bad.append("label residual %s non-finite (%r)" % (rk, rv))
        out["res"] = None
    else:
        out["res"] = float(rv)
        if float(rv) > _W["res_tol"]:
            bad.append("label residual %s = %.3g > %.0e" % (rk, float(rv), _W["res_tol"]))
    tr = fnum(sc.get("target_res"))
    if sc.get("target_res") is not None and (tr is None or tr > _W["res_tol"]):
        bad.append("target_res %r > %.0e or non-finite" % (sc.get("target_res"), _W["res_tol"]))
    try:
        ok, why = T.usable_reason(sc, column)
    except Exception as ex:                                       # noqa: BLE001
        ok, why = False, "usable_reason raised %s: %s" % (type(ex).__name__, ex)
        bad.append(why)
    out["usable"], out["why"] = bool(ok), why
    # arrays
    sig = {}
    try:
        with np.load(f, allow_pickle=False) as z:
            names = set(z.files)
            missa = [k for k in TRAINER_ARRAYS + DATA_ARRAYS + (column,) if k not in names]
            if missa:
                bad.append("missing arrays %s" % sorted(set(missa)))
            for k in sorted(names - {"_scalars"}):
                a = z[k]
                sig[k] = (str(a.dtype), tuple(int(x) for x in a.shape))
                if a.dtype.kind not in "fiu":
                    bad.append("array %s dtype %s" % (k, a.dtype))
                elif not np.isfinite(a).all():
                    bad.append("array %s: %d non-finite of %d" % (k, int(a.size - np.isfinite(a).sum()), a.size))
            if "sd" in names and not (np.asarray(z["sd"]) > 0).all():
                bad.append("sd not > 0")
            if "x19" in names and "raw4_clean" in names:
                if z["x19"].ndim == 4:                            # the trainer's 23-channel input (3-D records)
                    x = T.x_of(z, _W["consts"])
                    if x.dtype != np.float32 or x.shape[0] != 23 or not np.isfinite(x).all():
                        bad.append("x_of: dtype %s shape %s finite %s" % (x.dtype, x.shape, bool(np.isfinite(x).all())))
                    out["x_of"] = True
                else:
                    out["x_of"] = False
            if column in names:                                   # build_memmap's target: column / sigma, float32
                y = (np.asarray(z[column], dtype=np.float64) /
                     _W["sigma"].reshape((-1,) + (1,) * (z[column].ndim - 1))).astype(np.float32)
                if not np.isfinite(y).all():
                    bad.append("target %s / sigma not finite in float32" % column)
    except Exception as ex:                                       # noqa: BLE001
        bad.append("load failed %s: %s" % (type(ex).__name__, str(ex)[:200]))
    out["sig"] = sig
    out["bad"] = bad
    return out


def parse_expect(s):
    if not s:
        return None
    d = {}
    for it in s.split(","):
        k, v = it.split("=")
        d[k.strip()] = int(v)
    return d


def run(root, code, expect=None, workers=4, out_dir=None, res_tol=RES_TOL, log=print):
    t0 = time.time()
    V, TN, T = load_trainer(code)
    column = TN.TARGET_COLUMN
    splits = tuple(TN.SPLITS)
    bad_global = []
    # A. the trainer job's own inputs check
    try:
        inp = V.data_inputs(root, hash_scalars=True)
        preset = inp["preset"]
        log("A. data_inputs: OK, preset %s, %d folders, %d records, per split %s, manifest sha %s" % (
            preset, inp["n_folders"], inp["n_records"], inp["per_split"], inp["data_manifest_sha256"][:12]))
        if inp.get("unfinished"):
            bad_global.append("unfinished folders (no meta.json): %s" % inp["unfinished"])
    except V.InputRefused as ex:
        inp, preset = None, None
        bad_global.append("data_inputs refused: %s" % ex)
        log("A. data_inputs REFUSED: %s" % ex)
    # B. the trainer's loader
    items, per_split = [], {s: 0 for s in splits}
    try:
        for f, sc in V.iter_records(root, splits):
            fs = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f))))
            items.append((f, fs, sc))
            per_split[fs] = per_split.get(fs, 0) + 1
    except Exception as ex:                                       # noqa: BLE001  (a listed record unreadable / missing)
        bad_global.append("iter_records failed after %d records: %s: %s" % (len(items), type(ex).__name__, str(ex)[:300]))
    log("B. iter_records: %d records, per split %s" % (len(items), per_split))
    if expect is not None:
        for s in sorted(set(expect) | set(per_split)):
            if expect.get(s, 0) != per_split.get(s, 0):
                bad_global.append("split %s: %d records, expected %d" % (s, per_split.get(s, 0), expect.get(s, 0)))
    listed = set(os.path.normcase(os.path.abspath(f)) for f, _s, _c in items)
    base = os.path.join(root, "out")
    orphans = []
    for dp, _dn, fn in os.walk(base):
        for x in fn:
            if x.startswith("r_") and x.endswith(".npz"):
                p = os.path.normcase(os.path.abspath(os.path.join(dp, x)))
                if p not in listed:
                    orphans.append(os.path.relpath(os.path.join(dp, x), root))
    if orphans:
        bad_global.append("%d record files on disk not listed by any meta.json: %s" % (len(orphans), orphans[:10]))
    log("B. record files on disk not listed by meta.json: %d" % len(orphans))
    # C. split by whole step
    where = {}
    for f, fs, sc in items:
        where.setdefault(sc.get("sample"), set()).add(fs)
    multi = {k: sorted(v) for k, v in where.items() if len(v) > 1}
    if multi:
        bad_global.append("%d steps in more than one split: %s" % (len(multi), dict(list(multi.items())[:10])))
    log("C. steps (sample ids): %d; in more than one split: %d" % (len(where), len(multi)))
    # D. the trainer's constants and target scale (usable fit records, = train_stage)
    fit = [(f, sc) for f, fs, sc in items if fs == TN.FIT_SPLIT and T.usable(sc, column)]
    try:
        consts = T.consts_of(fit) if fit else None
        sigma = T.sigma_of(fit, column) if fit else None
    except Exception as ex:                                       # noqa: BLE001  (a fit record the trainer cannot read)
        fit, consts, sigma = [], None, None
        bad_global.append("trainer consts_of / sigma_of failed: %s: %s" % (type(ex).__name__, str(ex)[:300]))
    if fit:
        if not (np.isfinite(consts[0]).all() and np.isfinite(consts[1]).all() and np.isfinite(sigma).all() and
                (sigma > 0).all()):
            bad_global.append("trainer constants / sigma not finite: consts %s sigma %s" % (consts, sigma))
        log("D. consts_of / sigma_of over %d usable fit records: mu %s sd %s sigma %s" % (
            len(fit), np.round(consts[0], 4).tolist(), np.round(consts[1], 4).tolist(),
            ["%.4g" % x for x in sigma]))
    else:
        consts, sigma = (np.zeros(4), np.ones(4)), np.ones(5)
        bad_global.append("no usable fit (%s) record (or unreadable): the trainer would refuse; record checks below use "
                          "placeholder constants" % TN.FIT_SPLIT)
    # E. every record
    args = (code, (np.asarray(consts[0]), np.asarray(consts[1])), np.asarray(sigma), column, preset or "g10p", res_tol)
    if workers and workers > 1:
        with Pool(int(workers), initializer=_init, initargs=args) as pool:
            res = pool.map(check_one, items, chunksize=4)
    else:
        _init(*args)
        res = [check_one(it) for it in items]
    sigs = {}
    for r in res:
        sigs.setdefault(r["case"], {}).setdefault(json.dumps(sorted(r["sig"].items())), []).append(r["f"])
    for case, d in sigs.items():
        if len(d) > 1:
            n_ = {k: len(v) for k, v in d.items()}
            maj = max(n_, key=n_.get)
            for k, v in d.items():
                if k != maj:
                    for f in v:
                        next(r for r in res if r["f"] == f)["bad"].append("shape/dtype signature differs from case %s's "
                                                                           "majority" % case)
    bad_recs = [r for r in res if r["bad"]]
    # table per (case, N, split)
    tab = {}
    for r in res:
        k = (r["case"], int(r["N"]) if fnum(r["N"]) is not None else -1, r["split"])
        t = tab.setdefault(k, dict(records=0, usable=0, bad=0, routes={}, res_max=None, res_none=0, steps=set(),
                                   unusable={}))
        t["records"] += 1
        t["usable"] += int(r["usable"])
        t["bad"] += int(bool(r["bad"]))
        rt = r["route"].replace("newton_exact_after_continuation", "nec").replace("newton_exact", "ne")
        t["routes"][rt] = t["routes"].get(rt, 0) + 1
        if r["res"] is None:
            t["res_none"] += 1
        else:
            t["res_max"] = r["res"] if t["res_max"] is None else max(t["res_max"], r["res"])
        t["steps"].add(r["sample"])
        if not r["usable"]:
            t["unusable"][r["why"]] = t["unusable"].get(r["why"], 0) + 1
    lines = ["# NN2 data v3: record check (n2d3_check_records.py)", "",
             "root `%s`; trainer code `%s`; %d records; rc %s; %.0f s" % (
                 root, code, len(res), 0 if not (bad_recs or bad_global) else 1, time.time() - t0), "",
             "Per (case, N, split). usable = n2v2_train.usable_reason (the trainer drops the rest, not bad). "
             "label res = the residual of the label's own route (ne = newton_exact, nec = newton_exact_after_continuation).",
             "", "| case | N | split | steps | records | usable | bad | label res max | res not stored | routes | unusable reasons |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (c, N, s), t in sorted(tab.items()):
        lines.append("| %s | %d | %s | %d | %d | %d | %d | %s | %d | %s | %s |" % (
            c, N, s, len(t["steps"]), t["records"], t["usable"], t["bad"],
            "-" if t["res_max"] is None else "%.2e" % t["res_max"], t["res_none"],
            ", ".join("%s %d" % kv for kv in sorted(t["routes"].items())),
            "; ".join("%s %d" % kv for kv in sorted(t["unusable"].items())) or "-"))
    lines += ["", "Per split: %s (expected %s)" % (per_split, expect),
              "Shape / dtype signatures per case: %s" % {c: len(d) for c, d in sigs.items()}, "",
              "## Global problems (%d)" % len(bad_global)] + ["- %s" % b for b in bad_global] + [
              "", "## Bad records (%d)" % len(bad_recs)] + ["- `%s`: %s" % (os.path.relpath(r["f"], root), "; ".join(r["bad"]))
                                                          for r in bad_recs[:500]]
    md = "\n".join(lines) + "\n"
    rc = 0 if not (bad_recs or bad_global) else 1
    summ = dict(rc=rc, root=root, trainer_code=code, n_records=len(res), per_split=per_split, expect=expect,
                preset=preset, inputs=(dict(inp, folders=None) if inp else None), bad_global=bad_global,
                bad_records=[dict(f=r["f"], bad=r["bad"]) for r in bad_recs],
                signatures={c: [json.loads(k) for k in d] for c, d in sigs.items()},
                table=[dict(case=c, N=N, split=s, steps=len(t["steps"]), records=t["records"], usable=t["usable"],
                            bad=t["bad"], res_max=t["res_max"], res_none=t["res_none"], routes=t["routes"],
                            unusable=t["unusable"]) for (c, N, s), t in sorted(tab.items())],
                consts=[np.asarray(consts[0]).tolist(), np.asarray(consts[1]).tolist()], sigma=np.asarray(sigma).tolist(),
                x_of_applied=sum(1 for r in res if r.get("x_of")), res_tol=res_tol, wall_s=time.time() - t0)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "N2D3_RECORD_CHECK.md"), "w", encoding="utf-8") as fh:
            fh.write(md)
        with open(os.path.join(out_dir, "n2d3_record_check.json"), "w", encoding="utf-8") as fh:
            json.dump(summ, fh, indent=1, default=str)
    log(md)
    log("== RECORD CHECK rc %d: %d records, %d bad records, %d global problems" % (rc, len(res), len(bad_recs),
                                                                                  len(bad_global)))
    return rc, summ


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--trainer-code", default=os.environ.get("N2D3_TRAINER_CODE"))
    ap.add_argument("--expect", default=None, help="train=1202,select=291,...")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--res-tol", type=float, default=RES_TOL)
    a = ap.parse_args(argv)
    if not os.path.isdir(a.root):
        print("REFUSED (rc 2): root %s is not a directory" % a.root)
        return 2
    rc, _s = run(a.root, a.trainer_code, parse_expect(a.expect), a.workers, a.out, a.res_tol)
    return rc


if __name__ == "__main__":
    sys.exit(main())
