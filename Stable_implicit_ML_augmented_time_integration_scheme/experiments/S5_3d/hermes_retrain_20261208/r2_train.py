"""r2_train.py -- the 8 Dec retrain (Sanaa, 8 Dec evening): the stage-1c UNCOUPLED 565 network (b1_n2c 'n2w12') retrained
OUT OF THE LOOP on the bigger ensemble (present records + the new stage-2 records, r2_src), WARM-STARTED from stage 1c's
kept uncoupled checkpoint (LPW_s2, sha256 5817a175...).  ADDITIVE beside hermes_big1_20261203: the training step, loss,
sampler, schedule, checkpointing and per-record r are b1_train's own functions, called unchanged.

  python r2_train.py manifest --run RUN --sources sources.json            -> manifest.csv, counts, COVERAGE_D.md, LABEL_FILTER.md
  python r2_train.py all --run RUN --sources sources.json --init LPW_s2_params_final.pkl [--stage1c-eval LPW_s2.csv]
         phases (each stamps RUN/done/<phase>.json; resumable): load -> train (3 seeds) -> eval -> select -> tables
  python r2_train.py tables --run RUN

RECIPE (HERMES_LOCK_SPEC 5; stage 1c, b1_train plan 1c arm LPW):
  network   n2w12, 2 -> 12 -> 12 -> 1, dilations 1 / 4 / 8, tanh / tanh / identity, 565 parameters, one weight set for d = 1, 2, 3
  inputs    per field d_k / s_f, d_(k-1) / s_f, s_f = max|d_k,f| (float32); target T = (u* - u_k - d_k) / s_f (float64)
  loss      mean over records of 1/2 ln(r^2 + delta^2), delta 0.02, r = |e - c|_S / |e|_S in the stop test's weighted norm,
            full field, c = s y without P_0 (b1_train.make_loss('log', base=False)); equal weight per record; the step
            loss = mean over d of the per-d mean (d_weight 'equal')
  sampler   ONE record per (d, case) per step (b1_train.TrainSet; a new step size of a present case is the same case)
  optimiser Adam (0.9, 0.999, 1e-8), cosine 2e-2 -> 2e-4 over 20,000 steps (b1_train.make_step, lr_at), Adam state fresh
  start     WARM: every seed starts from the SAME stage-1c checkpoint; seeds 0, 1, 2 differ only in the data order
            (numpy default_rng([seed, 20261203, 11]), b1_train's own draw).  Written as a step-0 state.pkl that
            b1_train.train_one resumes from (the warm weights, zero Adam moments, the seed's fresh rng, step 0).
  kept      per seed the last step; the champion = the best seed on the FULL selection set (mean over d of the per-d median
            r), as stage 1c.  The baseline (the warm-start network itself) is evaluated on every record beside it."""
import argparse
import json
import math
import os
import pickle
import shutil
import signal
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
B1 = os.path.join(os.path.dirname(CODE), "hermes_big1_20261203")
for p in (CODE, B1):
    if p not in sys.path:
        sys.path.insert(0, p)
import b1_rec as B  # noqa: E402
import b1_n2c as C  # noqa: E402
import b1_train as T  # noqa: E402
import r2_src as R  # noqa: E402

ARCH = "n2w12"
CFG = dict(arch=ARCH, params=565, seeds=(0, 1, 2), steps=20000, lr0=2.0e-2, lr_div=T.LR_DIV, delta=T.DELTA,
           d_weight="equal", kind="log", base=False, adam=(T.B1, T.B2, T.EPS), log_every=T.LOG_EVERY,
           val_every=T.VAL_EVERY, ckpt_every=T.CKPT_EVERY, val_per_d=T.VAL_PER_D, hold_every=5, slab_rel_tol=1.0e-2,
           label_filter=0.01, present_label_filter=False, warm_start=True)
SMOKE = dict(steps=12, val_every=6, ckpt_every=6, log_every=2, val_per_d=2, seeds=(0,))
EVAL_COLS = ("model", "d", "case", "role", "split", "source", "version", "rid", "rung", "dt", "D", "n", "k", "level",
             "attempt", "q_phi", "band", "r", "r_P0", "ne", "nd", "label_res_over_e") + tuple("r_f%d" % i for i in range(5))
STOP = {"flag": False}


def say(m):
    print("[r2_train %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    t = "%s.tmp%d" % (p, os.getpid())
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def cfg_of(a):
    c = dict(CFG)
    if a.smoke:
        c.update(SMOKE)
    if getattr(a, "steps", 0):
        c["steps"] = int(a.steps)
    if getattr(a, "seeds", ""):
        c["seeds"] = tuple(int(x) for x in a.seeds.split(","))
    if getattr(a, "lr0", None):
        c["lr0"] = float(a.lr0)
    B.SLAB_REL_TOL = float(c["slab_rel_tol"])
    T.CUR["arch"] = c["arch"]
    return c


def read_manifest(run):
    rows = R.read_csv(os.path.join(run, "manifest.csv"))
    for r in rows:
        r["d"], r["include"], r["n"], r["k"] = int(r["d"]), int(r["include"]), int(r["n"]), int(r["k"])
    return rows


# ================================================================================================ manifest
def label_filter_md(rows, thr):
    """present records (version stage1): how many fail the 1 % label filter, per (d, case, split) -- reported, never
    dropped (stage 1c's handling).  The ratio is the index writer's own (label_res_over_e / _over_ne column, the writer's
    norm); 3-D indexes carry none -> computed at load (done/load.json) and in the eval csvs."""
    by = {}
    for r in rows:
        if not r["include"] or r["version"] != R.STAGE1:
            continue
        x = R.fnum(r["label_res_over_e"])
        k = (r["d"], r["case"], r["split"])
        a = by.setdefault(k, [0, 0, 0])
        a[0] += 1
        if not math.isfinite(x):
            a[2] += 1
        elif x >= thr:
            a[1] += 1
    L = ["# Present records and the 1 % label filter (reported only; stage 1c's handling kept)", "",
         "| d | case | split | records | fail >= 1 % | ratio not in the index (3-D: see load / eval) |", "|---|---|---|---|---|---|"]
    for k in sorted(by):
        L.append("| %d | %s | %s | %d | %d | %d |" % (k + tuple(by[k])))
    return "\n".join(L) + "\n"


def cmd_manifest(a, cfg):
    srcs, extra = R.load_sources(a.sources)
    rows = R.manifest(srcs, extra, cfg["hold_every"], hash_files=not a.no_hash)
    os.makedirs(os.path.join(a.run, "done"), exist_ok=True)
    R.write_csv(os.path.join(a.run, "manifest.csv"), rows, R.MAN_COLS)
    inc, exc = R.counts(rows)
    R.write_csv(os.path.join(a.run, "counts_included.csv"),
                [dict(d=k[0], case=k[1], role=k[2], split=k[3], version=k[4], records=v) for k, v in sorted(inc.items())],
                ("d", "case", "role", "split", "version", "records"))
    R.write_csv(os.path.join(a.run, "counts_excluded.csv"),
                [dict(d=k[0], case=k[1], source=k[2], reason=k[3], records=v) for k, v in sorted(exc.items())],
                ("d", "case", "source", "reason", "records"))
    with open(os.path.join(a.run, "COVERAGE_D.md"), "w") as fh:
        fh.write(R.coverage_md(rows))
    with open(os.path.join(a.run, "LABEL_FILTER_PRESENT.md"), "w") as fh:
        fh.write(label_filter_md(rows, cfg["label_filter"]))
    missing = [r["rid"] for r in rows if r["include"] and "MISSING" in (r.get("rec_sha256"), r.get("step_sha256"))]
    idx = {s["name"]: dict(root=s["root"], index=s["index"], version=s["version"],
                           index_sha256=R.sha256_file(s["index"] if os.path.isabs(s["index"]) else os.path.join(s["root"], s["index"])))
           for s in srcs if s["kind"] == "lab"}
    info = dict(rows=len(rows), included=sum(r["include"] for r in rows), n_missing=len(missing), missing=missing[:50],
                per_split={sp: sum(1 for r in rows if r["include"] and r["split"] == sp) for sp in ("fit", "V", "select", "eval")},
                excluded_by_reason={k: sum(1 for r in rows if not r["include"] and r["reason"].split(":")[0] == k)
                                    for k in sorted({r["reason"].split(":")[0] for r in rows if not r["include"]})},
                sources=idx, sources_json_sha256=R.sha256_file(a.sources), drop_cases=extra["drop_cases"],
                fd_off_flagged={k: dict(flagged=v[0], included=v[1]) for k, v in R.fd_off_counts(rows).items()},
                fd_off_rule="reported only: records with fd_off = 1 are KEPT (Sanaa 9 Dec ~22:45, as stage 1c); the 1 % "
                            "label filter is the quality gate",
                manifest_sha256=R.sha256_file(os.path.join(a.run, "manifest.csv")), hashed=not a.no_hash)
    wjson(os.path.join(a.run, "done", "manifest.json"), info)
    say("manifest: %d rows, %d included %s; excluded %s; missing files %d" % (
        len(rows), info["included"], info["per_split"], info["excluded_by_reason"], len(missing)))
    return 5 if missing else 0


# ================================================================================================ load
def _load_one(m):
    """manifest row -> b1_train._load_one's tuple (rid, X, T, om, ne, nd, q, label_res_over_e, w, s)"""
    if m["kind"] == "lab":
        return T._load_one(m)
    try:
        q = B.xy(R.load_repo_record(T.ROOTS[m["source"]], m))
        return (m["rid"], q["X"], q["T"].astype(np.float64), q["om"], q["ne"], q["nd"], B.fnum(m["q_phi"]),
                B.fnum(m["label_res_over_e"]), q["w"], q["s"])
    except Exception as ex:                                  # noqa: BLE001
        return (m["rid"], "%s: %s" % (type(ex).__name__, str(ex)[:300]))


def load_set(rows, roots, workers):
    out, bad = {}, []
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers, initializer=T._init, initargs=(roots,))
        it = pool.imap_unordered(_load_one, rows, chunksize=4)
    else:
        T._init(roots)
        pool, it = None, map(_load_one, rows)
    try:
        for res in it:
            if isinstance(res[1], str):
                bad.append(dict(rid=res[0], why=res[1]))
            else:
                out[res[0]] = res[1:]
            if STOP["flag"]:
                raise SystemExit(0)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out, bad


# ================================================================================================ warm start
def warm_params(path):
    z = pickle.load(open(path, "rb"))
    arch = z.get("arch", "n2")
    if arch != ARCH:
        raise ValueError("warm start %s is arch %s, not %s" % (path, arch, ARCH))
    P = [tuple(np.asarray(x, np.float32) for x in layer) for layer in C.from_state_dict(z["state_dict"])]
    if C.n_params(P) != 565 or not all(np.all(np.isfinite(x)) for L in P for x in L):
        raise ValueError("warm start %s: %d parameters / non-finite" % (path, C.n_params(P)))
    return P


def write_warm_state(run, name, P, seed, val):
    """the step-0 state b1_train.train_one resumes from: warm weights, zero Adam moments, the seed's fresh data-order rng"""
    d_ = os.path.join(run, "train", name)
    os.makedirs(d_, exist_ok=True)
    sp = os.path.join(d_, "state.pkl")
    if os.path.exists(sp) or os.path.exists(os.path.join(d_, "DONE.json")):
        return
    import jax.numpy as jnp
    sc, meds = T.sel_score([tuple(jnp.asarray(x) for x in L) for L in P], None, False, val)
    rng = np.random.default_rng([seed, 20261203, 11])
    St = dict(P=[tuple(np.array(x) for x in L) for L in P], m=[tuple(np.zeros_like(x) for x in L) for L in P],
              v=[tuple(np.zeros_like(x) for x in L) for L in P], rng=rng.bit_generator.state, step=0, log=[],
              vlog=[dict(step=0, score=sc, **{"med_d%d" % k: x for k, x in meds.items()})])
    with open(sp + ".tmp", "wb") as fh:
        pickle.dump(St, fh)
    os.replace(sp + ".tmp", sp)


# ================================================================================================ eval
def eval_all(run, rows, roots, models):
    ev = [m for m in rows if m["include"] and m["split"] in ("V", "select", "eval")]
    out = {nm: [] for nm, _ in models}
    T._init(roots)
    bad, t0 = [], time.time()
    for i, m in enumerate(ev):
        res = _load_one(m)
        if isinstance(res[1], str):
            bad.append(dict(rid=m["rid"], why=res[1]))
            continue
        item = res[1:]
        for nm, P in models:
            r, r0, rf = T.r_record(P, item, None, m["d"])
            row = {k: m[k] for k in ("d", "case", "role", "split", "source", "version", "rid", "rung", "dt", "D", "n", "k",
                                     "level", "attempt", "q_phi", "band")}
            row.update(model=nm, r=r, r_P0=r0, ne=item[3], nd=item[4], label_res_over_e=item[6])
            row.update({"r_f%d" % j: float(x) for j, x in enumerate(rf)})
            out[nm].append(row)
        if STOP["flag"]:
            return None
        if (i + 1) % 500 == 0:
            say("eval %d / %d (%.0f s)" % (i + 1, len(ev), time.time() - t0))
    for nm, rr in out.items():
        R.write_csv(os.path.join(run, "eval", "%s.csv" % nm), rr, EVAL_COLS)
    wjson(os.path.join(run, "done", "eval.json"), dict(n=len(ev), failed=bad, models=[nm for nm, _ in models],
                                                      wall_s=time.time() - t0))
    return bad


def sel_score_csv(path):
    by = {}
    for r in R.read_csv(path):
        if r["split"] == "select":
            by.setdefault(int(r["d"]), []).append(float(r["r"]))
    meds = {d: float(np.median(v)) for d, v in by.items()}
    return (float(np.mean(list(meds.values()))) if meds else math.nan), meds


def stage1c_identity(run, ref_csv):
    """the warm-start network on the present records here == stage 1c's own evaluation of it (eval/LPW_s2.csv), per rid"""
    ref = {r["rid"]: float(r["r"]) for r in R.read_csv(ref_csv)}
    dev, n = 0.0, 0
    for r in R.read_csv(os.path.join(run, "eval", "baseline.csv")):
        if r["version"] == R.STAGE1 and r["rid"] in ref:
            n += 1
            dev = max(dev, abs(float(r["r"]) - ref[r["rid"]]) / max(abs(ref[r["rid"]]), 1e-300))
    return dict(compared=n, max_rel_dev=dev, ref_sha256=R.sha256_file(ref_csv))


def train_params(run, cfg, a, names, rows_info):
    return dict(
        what="HERMES N2 out-of-loop retrain on the bigger ensemble, warm start (Sanaa 8 Dec 2026)",
        code=dict(trainer="experiments/S5_3d/hermes_retrain_20261208/r2_train.py (b1_train functions unchanged)",
                  commit=os.environ.get("R2_TREE", "")),
        network=dict(arch=cfg["arch"], channels=[2, 12, 12, 1], dilations=list(C.DIL), activations=list(C.ACT),
                     coupled=False, params=565, weights_dtype="float32", shared_over_d=[1, 2, 3]),
        warm_start=dict(path=a.init, sha256=R.sha256_file(a.init) if a.init else None,
                        origin="stage 1c job 31988172, train_1c_1/train/LPW_s2/params_final.pkl (kept uncoupled seed)"),
        inputs="per field d_k / s_f and d_(k-1) / s_f, s_f = max |d_k,f|, float32",
        target="(u* - u_k - d_k) / s_f, float64",
        loss=dict(form="mean over records of 1/2 ln(r^2 + delta^2)", delta=cfg["delta"],
                  r="|e - c|_S / |e|_S, stop-test weighted norm, full field, c without P_0",
                  record_weight="equal", per_step="one record per (d, case)", d_pooling="mean over d of the per-d mean",
                  not_used="rate weight, band term"),
        optimizer=dict(name="adam", betas=[cfg["adam"][0], cfg["adam"][1]], eps=cfg["adam"][2], lr0=cfg["lr0"],
                       lr_final=cfg["lr0"] / cfg["lr_div"], schedule="cosine", steps=cfg["steps"], adam_state="fresh"),
        seeds=dict(seeds=list(cfg["seeds"]), meaning="data order only (numpy default_rng([seed, 20261203, 11])); all seeds "
                   "start from the same warm checkpoint", names=names),
        selection="best seed on the full selection set: mean over d of the per-d median r; then the solver test",
        records=dict(rules="r2_src: pieces out, in_training 0 out, new-source keep 0 / label filter out, drop_cases out; "
                     "present records keep stage 1c's handling (no 1 % filter)", hold_every=cfg["hold_every"],
                     slab_rel_tol=cfg["slab_rel_tol"], **rows_info))


def cmd_all(a, cfg):
    run = a.run
    for sub in ("done", "train", "eval", "log", "tables"):
        os.makedirs(os.path.join(run, sub), exist_ok=True)
    srcs, _ = R.load_sources(a.sources)
    roots = {s["name"]: s["root"] for s in srcs}
    rows = read_manifest(run)
    if not a.init:
        say("STOP: the warm start is ordered; --init missing")
        return 2
    P_warm = warm_params(a.init)
    names = ["W_s%d" % s for s in cfg["seeds"]]
    mi = json.load(open(os.path.join(run, "done", "manifest.json")))
    wjson(os.path.join(run, "TRAIN_PARAMS.json"), train_params(run, cfg, a, names, dict(
        manifest_sha256=mi["manifest_sha256"], sources_json_sha256=mi["sources_json_sha256"], per_split=mi["per_split"],
        excluded_by_reason=mi["excluded_by_reason"], index_files=mi["sources"])))
    pending = [(nm, s) for nm, s in zip(names, cfg["seeds"]) if not os.path.exists(os.path.join(run, "train", nm, "DONE.json"))]
    if pending:
        fit = [m for m in rows if m["include"] and m["split"] == "fit"]
        sel = [m for m in rows if m["include"] and m["split"] == "select"]
        if a.smoke:
            keep = {}
            for m in fit:
                keep.setdefault((m["d"], m["case"]), []).append(m)
            fit = [x for v in keep.values() for x in v[:2]]
        t0 = time.time()
        data, bad = load_set(fit, roots, a.workers)
        vrows = T.val_subset(sel, cfg["val_per_d"])
        vdata, vbad = load_set(vrows, roots, a.workers)
        lr = [v[6] for v in data.values()]
        wjson(os.path.join(run, "done", "load.json"), dict(
            n_fit=len(fit), n_loaded=len(data), bad=bad + vbad, n_val=len(vdata), wall_s=time.time() - t0,
            bytes_host=int(sum(x[0].nbytes + x[1].nbytes for x in data.values())),
            per_d=T.count_by(fit, lambda m: "d%s" % m["d"]), cases=T.count_by(fit, lambda m: "d%s|%s" % (m["d"], m["case"])),
            fit_label_res_over_e_ge_1pct=int(sum(1 for x in lr if math.isfinite(x) and x >= cfg["label_filter"]))))
        if bad or vbad:
            say("load: %d records failed: STOP" % len(bad + vbad))
            return 6
        val = [(int(m["d"]), vdata[m["rid"]]) for m in vrows]
        ts = T.TrainSet(fit, data, T.wq_bar_of(fit))
        say("load: %d training records in %d (d, case) groups, %d monitoring records" % (len(data), len(ts.keys), len(val)))
        tcfg = dict(d_weight=cfg["d_weight"], log_every=cfg["log_every"], val_every=cfg["val_every"],
                    ckpt_every=cfg["ckpt_every"])
        for nm, s in pending:
            write_warm_state(run, nm, P_warm, s, val)
            if T.train_one(run, nm, ts, None, False, "log", s, cfg["steps"], cfg["lr0"], val, tcfg) == "stopped":
                return 0
        del data
    wjson(os.path.join(run, "done", "train.json"), dict(names=names, cfg=cfg, init=a.init,
                                                       init_sha256=R.sha256_file(a.init)))
    if not os.path.exists(os.path.join(run, "done", "eval.json")):
        import jax.numpy as jnp
        models = [("zero", None), ("baseline", [tuple(jnp.asarray(x) for x in L) for L in P_warm])]
        for nm in names:
            P, _ = T.load_params(run, nm)
            models.append((nm, P))
        bad = eval_all(run, rows, roots, models)
        if bad is None:
            return 0
        if bad:
            say("eval: %d records failed: STOP" % len(bad))
            return 6
    scores = {nm: sel_score_csv(os.path.join(run, "eval", "%s.csv" % nm)) for nm in names + ["baseline"]}
    best = min(names, key=lambda nm: scores[nm][0])
    sel = dict(scores={nm: dict(score=v[0], per_d=v[1]) for nm, v in scores.items()}, champion=best,
               rule="best seed on the full selection set: mean over d of the per-d median r (stage 1c)")
    if a.stage1c_eval:
        sel["stage1c_identity"] = stage1c_identity(run, a.stage1c_eval)
    wjson(os.path.join(run, "done", "select.json"), sel)
    shutil.copyfile(os.path.join(run, "train", best, "params_final.pkl"), os.path.join(run, "champion_params_final.pkl"))
    import r2_tables
    r2_tables.write_all(run, names, best)
    say("champion %s: selection score %.5f (baseline %.5f)" % (best, scores[best][0], scores["baseline"][0]))
    return 0


POOL_PREFIXES = ("/orcd/pool",)
PROBE_TIMEOUT = 120.0
RC_POOL = 9


def probe_one(root, index):
    """read the source's index and its first record's rec + step file, sha256 each; -> json line (bytes, seconds)"""
    if os.environ.get("R2_PROBE_SLEEP"):
        time.sleep(float(os.environ["R2_PROBE_SLEEP"]))
    t0 = time.time()
    ip = index if os.path.isabs(index) else os.path.join(root, index)
    nb = os.path.getsize(ip)
    rows = R.read_csv(ip)
    sh = {}
    for f in (rows[0]["rec_file"], rows[0]["step_file"]) if rows else ():
        p = os.path.join(root, f)
        sh[f] = R.sha256_file(p)
        nb += os.path.getsize(p)
    print(json.dumps(dict(bytes=nb, seconds=time.time() - t0, files=sh, index_rows=len(rows))), flush=True)
    return 0


def cmd_probe(a, cfg):
    """the bounded pool read probe (coordinator, 10 Dec): after the code / identity gates and BEFORE any other pool access,
    one subprocess per pool source reads its index and one record (rec + step file) under a timeout; a timeout or an
    error stops the job with RC_POOL and a clear message, so a stalled pool cannot burn the allocation.  Throughput is
    logged per source (done/pool_probe.json)."""
    import subprocess
    srcs, _ = R.load_sources(a.sources)
    pool = [s for s in srcs if any(str(s["root"]).startswith(p) for p in a.pool_prefix)]
    out, bad = {}, []
    for s in pool:
        t0 = time.time()
        pr = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "probe-one", "--run", a.run,
                               "--root", s["root"], "--index", s["index"]], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True)
        try:
            so, se = pr.communicate(timeout=a.probe_timeout)
            if pr.returncode != 0:
                bad.append("%s: read error rc %d: %s" % (s["name"], pr.returncode, se.strip()[-300:]))
                continue
            r = json.loads(so.strip().splitlines()[-1])
            r["MB_per_s"] = r["bytes"] / 1e6 / max(r["seconds"], 1e-9)
            r["wall_s"] = time.time() - t0
            out[s["name"]] = r
            say("pool probe %s: %.1f MB in %.2f s (%.1f MB/s), %d index rows" % (s["name"], r["bytes"] / 1e6, r["seconds"],
                                                                              r["MB_per_s"], r["index_rows"]))
        except subprocess.TimeoutExpired:
            pr.kill()
            try:
                pr.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            bad.append("%s: TIMEOUT after %.0f s reading %s (pool stall)" % (s["name"], a.probe_timeout, s["root"]))
    wjson(os.path.join(a.run, "done", "pool_probe.json"), dict(sources=out, failed=bad, timeout_s=a.probe_timeout,
                                                              prefixes=list(a.pool_prefix), n_pool_sources=len(pool)))
    if bad:
        say("POOL PROBE FAILED (rc %d): %s" % (RC_POOL, "; ".join(bad)))
        return RC_POOL
    say("pool probe: %d pool sources read OK" % len(pool))
    return 0


IDENT_TOL = 1e-6


def evalx_identity(run, models, per_d):
    """re-score `per_d` present selection records per d of the main job's manifest with the SAME function (eval_all ->
    b1_train.r_record) and the same models; every r and r_P0 must equal the main job's eval csv to IDENT_TOL (relative)"""
    rows = read_manifest(run)
    srcs = json.load(open(os.path.join(run, "sources.json")))["sources"]
    roots = {s_["name"]: s_["root"] for s_ in srcs}
    pick = []
    for d in sorted({m["d"] for m in rows}):
        sel = sorted((m for m in rows if m["include"] and m["split"] == "select" and m["d"] == d), key=lambda m: m["rid"])
        pick += sel[:per_d]
    tmp = os.path.join(run, "extra", "identity")
    for sub in ("eval", "done"):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
    bad = eval_all(tmp, pick, roots, models)
    dev, n = 0.0, 0
    for nm, _ in models:
        ref = {(r["source"], r["rid"]): r for r in R.read_csv(os.path.join(run, "eval", "%s.csv" % nm))}
        for r in R.read_csv(os.path.join(tmp, "eval", "%s.csv" % nm)):
            q = ref.get((r["source"], r["rid"]))
            if q is None:
                dev = math.inf
                continue
            for col in ("r", "r_P0"):
                a_, b_ = float(r[col]), float(q[col])
                dev = max(dev, abs(a_ - b_) / max(abs(b_), 1e-300))
            n += 1
    return dict(ok=bool(not bad and n > 0 and dev <= IDENT_TOL), max_rel_dev=dev, n=n, tol=IDENT_TOL, failed=bad or [],
                rids=[m["rid"] for m in pick], rule="same function (eval_all / b1_train.r_record), same models, same records")


def cmd_evalx(a, cfg):
    """the FULL selection set (coordinator, 10 Dec): extra selection sources (e.g. the four new selection cases) evaluated
    AFTER training with the same models (zero, baseline, every seed) -> RUN/eval_extra; RUN/eval_full = eval + eval_extra;
    champion and per-case / per-d selection scores on the full set -> done/select_full.json, champion_full_params_final.pkl;
    tables on the full set -> RUN/tables_full"""
    import jax.numpy as jnp
    run = a.run
    tr = json.load(open(os.path.join(run, "done", "train.json")))
    names = tr["names"]
    xr = os.path.join(run, "extra")
    os.makedirs(os.path.join(xr, "done"), exist_ok=True)
    srcs, extra = R.load_sources(a.sources)
    rows = R.manifest(srcs, extra, cfg["hold_every"], hash_files=not a.no_hash)
    R.write_csv(os.path.join(xr, "manifest.csv"), rows, R.MAN_COLS)
    for r in rows:
        r["d"], r["include"], r["n"], r["k"] = int(r["d"]), int(r["include"]), int(r["n"]), int(r["k"])
    bad_role = sorted({r["case"] for r in rows if r["include"] and r["role"] != "select"})
    if bad_role:
        say("evalx: STOP, extra sources must be selection cases; got %s" % bad_role)
        return 2
    roots = {s["name"]: s["root"] for s in srcs}
    models = [("zero", None), ("baseline", [tuple(jnp.asarray(x) for x in L) for L in warm_params(a.init)])]
    for nm in names:
        models.append((nm, T.load_params(run, nm)[0]))
    ev = os.path.join(run, "eval_extra")
    os.makedirs(ev, exist_ok=True)
    tmp = os.path.join(xr, "evalrun")
    for sub in ("eval", "done"):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
    bad = eval_all(tmp, rows, roots, models)
    if bad is None:
        return 0
    if bad:
        say("evalx: %d records failed: STOP" % len(bad))
        return 6
    ident = evalx_identity(run, models, a.identity_per_d)
    wjson(os.path.join(run, "done", "evalx_identity.json"), ident)
    if not ident["ok"]:
        say("evalx: STOP, identity check FAILED: max rel dev %.3e > %.0e on %d records (done/evalx_identity.json)" % (
            ident["max_rel_dev"], ident["tol"], ident["n"]))
        return 7
    say("evalx: identity check OK, %d present selection records x %d models re-scored, max rel dev %.2e" % (
        ident["n"], len(models), ident["max_rel_dev"]))
    full = os.path.join(run, "eval_full")
    os.makedirs(full, exist_ok=True)
    for nm, _ in models:
        shutil.copyfile(os.path.join(tmp, "eval", "%s.csv" % nm), os.path.join(ev, "%s.csv" % nm))
        rr = R.read_csv(os.path.join(run, "eval", "%s.csv" % nm)) + R.read_csv(os.path.join(ev, "%s.csv" % nm))
        R.write_csv(os.path.join(full, "%s.csv" % nm), rr, EVAL_COLS)
    out = {}
    for nm in ["baseline"] + names:
        rr = [r for r in R.read_csv(os.path.join(full, "%s.csv" % nm)) if r["split"] == "select"]
        byd, byc = {}, {}
        for r in rr:
            byd.setdefault(int(r["d"]), []).append(float(r["r"]))
            byc.setdefault("d%s|%s" % (r["d"], r["case"]), []).append(float(r["r"]))
        meds = {d: float(np.median(v)) for d, v in sorted(byd.items())}
        out[nm] = dict(score=float(np.mean(list(meds.values()))), per_d=meds,
                       per_case={c: dict(median=float(np.median(v)), n=len(v)) for c, v in sorted(byc.items())})
    best = min(names, key=lambda nm: out[nm]["score"])
    wjson(os.path.join(run, "done", "select_full.json"), dict(scores=out, champion=best, extra_sources=a.sources,
                                                             extra_sources_sha256=R.sha256_file(a.sources),
                                                             rule="best seed on the FULL selection set (present + new "
                                                                  "selection cases): mean over d of the per-d median r"))
    shutil.copyfile(os.path.join(run, "train", best, "params_final.pkl"), os.path.join(run, "champion_full_params_final.pkl"))
    import r2_tables
    r2_tables.write_all(run, names, best, eval_dir="eval_full", out_dir="tables_full")
    say("evalx: full-selection champion %s score %.5f (baseline %.5f)" % (best, out[best]["score"], out["baseline"]["score"]))
    return 0


def _stop(sig, frm):
    STOP["flag"] = True
    T.STOP["flag"] = True


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("manifest", "all", "tables", "probe", "probe-one", "evalx"))
    p.add_argument("--root", default=None)
    p.add_argument("--index", default=None)
    p.add_argument("--probe-timeout", type=float, default=PROBE_TIMEOUT)
    p.add_argument("--pool-prefix", action="append", default=None)
    p.add_argument("--identity-per-d", type=int, default=4)
    p.add_argument("--run", required=True)
    p.add_argument("--sources", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--stage1c-eval", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--seeds", default="")
    p.add_argument("--lr0", type=float, default=None, help="peak of the cosine (default 2e-2, the lock spec's from-scratch "
                   "value; the warm-start peak is Sanaa's ruling: lr_warm_check)")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-hash", action="store_true")
    a = p.parse_args(argv)
    signal.signal(signal.SIGTERM, _stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _stop)
    if a.cmd == "probe-one":
        return probe_one(a.root, a.index)
    a.pool_prefix = tuple(a.pool_prefix or POOL_PREFIXES)
    cfg = cfg_of(a)
    if a.cmd == "probe":
        os.makedirs(os.path.join(a.run, "done"), exist_ok=True)
        return cmd_probe(a, cfg)
    if a.cmd == "manifest":
        return cmd_manifest(a, cfg)
    if a.cmd == "evalx":
        return cmd_evalx(a, cfg)
    if a.cmd == "tables":
        import r2_tables
        tr = json.load(open(os.path.join(a.run, "done", "train.json")))
        sel = json.load(open(os.path.join(a.run, "done", "select.json")))
        r2_tables.write_all(a.run, tr["names"], sel["champion"])
        return 0
    return cmd_all(a, cfg)


if __name__ == "__main__":
    sys.exit(main())
