"""test_n2v2_fit_overlap.py -- speed fixes A / B of the NN2 v2.1 trainer (Sanaa 10 Nov).  Needs jax (CPU is enough: run
it in a CPU job on ORCD, never on the login node).
    S5_EXPERIMENTS=<main tree>/experiments N2V2_KEEP_RECORDS_TO=$W/rec python -B test_n2v2.py      (writes the records)
    JAX_PLATFORMS=cpu python -B test_n2v2_fit_overlap.py $W/rec $W/fo                              (this test)
The records are the toy records test_n2v2.py writes through the REAL data path (n2v2_data.write_run); they are read by
the trainer's own loader (n2v2_train.select / consts_of / sigma_of / build_memmap -> X23 memmaps).  Every fit runs in
its OWN subprocess, so the two operands of each comparison are produced independently:
 (1) fix B bit identity: ml3d/g7/train.fit (the ORIGINAL loop, with train_stage's digest_v2 patch) vs
     n2v2_train.fit_overlap, batch 3 (several steps per epoch, a ragged last batch), 4 epochs: the per-epoch (train,
     val) history, the best epoch / val and every final weight byte-equal;
 (2) the same through the production entry point train_stage (N2V2_FIT_PATH original | overlap, batch 32, 3 epochs):
     the saved weights sha and the history equal;
 (3) resume: fit_overlap stopped after epoch 1 (stop_after, as a preempted task) and resumed from fit_state.pkl ==
     the uninterrupted fit_overlap.  BITWISE only when the run is deterministic (CPU, or GPU with
     --xla_gpu_deterministic_ops=true); with determinism OFF (speed fix A on a GPU) this check is LOOSENED to losses
     within rtol 5e-2 (a resumed fit is then not exactly the uninterrupted one), and (1) / (2) are SKIPPED (fix B's
     identity is defined under determinism);
 (4) fix A: n2v2.train_xla_flags drops / keeps --xla_gpu_deterministic_ops=true by N2V2_DETERMINISTIC (0 | 1 | unset
     = 0) and refuses another value; the job body defaults N2V2_DETERMINISTIC to 0 and refuses another value.
Exit 0 all ok; 1 a failure."""
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DET = "--xla_gpu_deterministic_ops=true"
EPOCHS, BATCH = 4, 3


def worker(mode, mm, out):
    """one fit in this process: mode original | overlap | overlap_stop1 | overlap_resume | stage_original | stage_overlap"""
    import numpy as np
    import n2v2_train as TR
    import n2v2_names as NM
    from ml3d.g7 import models as Mo
    from ml3d.g7 import train as T
    import jax
    if mode.startswith("stage_"):
        os.environ["N2V2_FIT_PATH"] = mode.split("_", 1)[1]
        net, m = TR.train_stage("m", mm["root"], out, ["train"], ["select"], "y_fd_tight", NM.ARCH, 3, T.LR, 0, "fresh",
                                log=open(os.path.join(out, "log.txt"), "a"))
        res = dict(weights_sha256=m["weights_sha256"], history=[list(h) for h in m["history"]], best_val=m["best_val"],
                   best_epoch=m["best_epoch"], fit_path=m["fit_path"], gpu_determinism=m["gpu_determinism"])
    else:
        X, Y, w = TR.open_memmap(mm["dir"], "fit", mm["fit"])
        Xv, Yv, wv = TR.open_memmap(mm["dir"], "stop", mm["stop"])
        wm = float(np.mean(w))
        G = {int(X.shape[-1]): (X, Y, (w / wm).astype(np.float32))}
        Gv = {int(Xv.shape[-1]): (Xv, Yv, (wv / wm).astype(np.float32))}
        net = Mo.build("N2", NM.ARCH, 23, 5, d=3, seed=0, name="t")
        sp = os.path.join(out, "fit_state.pkl")
        kw = dict(lr=T.LR, seed=0, batch=BATCH, log=open(os.path.join(out, "log.txt"), "a"),
                  state_path=(sp if mode.startswith("overlap_") else None),
                  stop_after=(1 if mode == "overlap_stop1" else None), init_kind="fresh")
        if mode == "original":
            keep = T._digest
            T._digest = TR.digest_v2                              # exactly as the old train_stage
            try:
                r = T.fit(net, G, Gv, EPOCHS, **kw)
            finally:
                T._digest = keep
        else:
            r = TR.fit_overlap(net, G, Gv, EPOCHS, **kw)
        if r is None:
            res = dict(stopped=True)
        else:
            best, ep, hist = r
            res = dict(best=best, ep=ep, history=[list(h) for h in hist],
                       params=[(np.asarray(W).tolist(), np.asarray(b).tolist()) for W, b in net.params],
                       params_sha=hashlib.sha256(b"".join(np.ascontiguousarray(a, dtype=np.float32).tobytes()
                                                          for W, b in net.params for a in (W, b))).hexdigest())
    res.update(platform=jax.devices()[0].platform, xla_flags=os.environ.get("XLA_FLAGS", ""))
    with open(os.path.join(out, "res.json"), "w") as fh:
        json.dump(res, fh)


def run(mode, mm, out):
    os.makedirs(out, exist_ok=True)
    r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "--worker", mode, json.dumps(mm), out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("worker %s failed rc %d" % (mode, r.returncode))
    return json.load(open(os.path.join(out, "res.json")))


def main(rec_root, work):
    import numpy as np
    import n2v2_train as TR
    OK = []

    def check(name, cond):
        OK.append((name, bool(cond)))
        print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    # the trainer's own loader on the real-path records (as train_stage)
    tr, n_tr = TR.select(rec_root, ["train"], "y_fd_tight")
    va, n_va = TR.select(rec_root, ["select"], "y_fd_tight")
    consts = TR.consts_of(tr)
    sig = TR.sigma_of(tr, "y_fd_tight")
    mmd = os.path.join(work, "mm")
    TR.build_memmap(mmd, "fit", tr, consts, "y_fd_tight", sig)
    TR.build_memmap(mmd, "stop", va, consts, "y_fd_tight", sig)
    mm = dict(dir=mmd, root=rec_root, fit=json.load(open(os.path.join(mmd, "fit.json"))),
              stop=json.load(open(os.path.join(mmd, "stop.json"))))
    print("records: fit %d (of %d read), stop %d (of %d read); batch %d -> %d steps per epoch" % (
        len(tr), n_tr, len(va), n_va, BATCH, -(-len(tr) // BATCH)), flush=True)
    check("toy set large enough for several steps per epoch and a ragged last batch (fit %d, stop %d)" % (len(tr), len(va)),
          len(tr) >= 2 * BATCH + 1 and len(va) >= 1)
    o = run("original", mm, os.path.join(work, "original"))
    det = o["platform"] == "cpu" or DET in o["xla_flags"].split()
    print("platform %s, XLA_FLAGS %r -> deterministic %s" % (o["platform"], o["xla_flags"], det), flush=True)
    b = run("overlap", mm, os.path.join(work, "overlap"))
    if det:
        check("fix B: fit_overlap == the original train.fit, per-epoch (train, val) history bit for bit: %s" % (
            [(h[0], "%.9e" % h[1], "%.9e" % h[2]) for h in o["history"]]), o["history"] == b["history"])
        check("fix B: best val / epoch identical (%.9e at %d)" % (o["best"], o["ep"]),
              o["best"] == b["best"] and o["ep"] == b["ep"])
        check("fix B: every final weight byte-identical (sha %s / %s)" % (o["params_sha"][:12], b["params_sha"][:12]),
              o["params_sha"] == b["params_sha"] and o["params"] == b["params"])
        so = run("stage_original", mm, os.path.join(work, "stage_o"))
        sb = run("stage_overlap", mm, os.path.join(work, "stage_b"))
        check("fix B through train_stage (N2V2_FIT_PATH original vs overlap, batch 32): weights sha %s / %s, history "
              "equal; manifest records fit_path and gpu_determinism" % (so["weights_sha256"][:12], sb["weights_sha256"][:12]),
              so["weights_sha256"] == sb["weights_sha256"] and so["history"] == sb["history"]
              and so["fit_path"] == "original" and sb["fit_path"] == "overlap"
              and set(sb["gpu_determinism"]) >= {"N2V2_DETERMINISTIC", "XLA_FLAGS", "deterministic_ops"})
    else:
        print("SKIP fix B bit identity: determinism OFF on %s (defined under deterministic ops only)" % o["platform"])
    rs = os.path.join(work, "resume")
    s1 = run("overlap_stop1", mm, rs)
    s2 = run("overlap_resume", mm, rs)
    hb, hr = np.array(b["history"]), np.array(s2["history"])
    if det:
        check("resume: fit_overlap stopped after epoch 1 + resumed from fit_state.pkl == uninterrupted, bitwise",
              s1.get("stopped") and s2["history"] == b["history"] and s2["params_sha"] == b["params_sha"])
    else:
        check("resume (determinism OFF: LOOSENED to rtol 5e-2 on the losses, not bitwise): max rel diff %.2e" % (
            float(np.max(np.abs(hr - hb) / np.maximum(np.abs(hb), 1e-30)))),
              s1.get("stopped") and hr.shape == hb.shape and np.allclose(hr, hb, rtol=5e-2, atol=0))
    with open(os.path.join(rs, "fit_state.pkl"), "rb") as fh:
        S = pickle.load(fh)
    check("resume state: train.fit's format (keys, cfg with the digest_v2 data digest), done after %d epochs" % EPOCHS,
          set(S) == {"cfg", "P", "M", "V", "t", "lr", "bad", "hist", "next_ep", "done", "best", "rng"}
          and S["next_ep"] == EPOCHS and S["done"] is True and len(S["cfg"]["data"]) == 64)
    # (4) fix A: the flag edit (pure env; no backend here)
    sys.path.insert(0, HERE)
    env0 = dict(os.environ)
    for k in ("N2SF_OUT", "N2SF_POOL"):                          # as test_n2v2.py imports the driver
        os.environ.setdefault(k, os.path.join(work, k.lower()))
    try:
        import n2v2 as DRV
        got = {}
        for v in ("0", "1", None):
            os.environ["XLA_FLAGS"] = "--foo=1 " + DET
            if v is None:
                os.environ.pop("N2V2_DETERMINISTIC", None)
            else:
                os.environ["N2V2_DETERMINISTIC"] = v
            DRV.train_xla_flags()
            got[v] = os.environ["XLA_FLAGS"].split()
        os.environ["N2V2_DETERMINISTIC"] = "2"
        try:
            DRV.train_xla_flags()
            bad = False
        except DRV.Refused:
            bad = True
    finally:
        os.environ.clear()
        os.environ.update(env0)
    check("fix A: N2V2_DETERMINISTIC 0 drops the flag (%s), 1 keeps it once (%s), unset = 0, '2' refused" % (
        got["0"], got["1"]), got["0"] == ["--foo=1"] and got["1"] == ["--foo=1", DET] and got[None] == ["--foo=1"] and bad)
    body = open(os.path.join(HERE, "n2v2_body.sh")).read()
    check("fix A: the job body defaults N2V2_DETERMINISTIC to 0 and refuses another value; the global flag stays for the "
          "other tasks", "export N2V2_DETERMINISTIC=${N2V2_DETERMINISTIC:-0}" in body
          and 'case "$N2V2_DETERMINISTIC" in 0|1)' in body and 'export XLA_FLAGS="${XLA_FLAGS:-} ' + DET + '"' in body)
    n_bad = sum(1 for _n, ok in OK if not ok)
    print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
    return 1 if n_bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4])
        sys.exit(0)
    sys.exit(main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])))
