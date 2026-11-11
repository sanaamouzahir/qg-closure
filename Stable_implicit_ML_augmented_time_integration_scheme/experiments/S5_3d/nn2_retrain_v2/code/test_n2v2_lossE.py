"""test_n2v2_lossE.py -- loss E of the NN2 v2.1 trainer (11 Nov; design nn2_target_rescale_design_20261111 option E).
Needs jax (CPU).  Laptop: WSL venv, JAX_PLATFORMS=cpu; ORCD: a CPU job.
    S5_EXPERIMENTS=<main tree>/experiments N2V2_KEEP_RECORDS_TO=$W/rec python -B test_n2v2.py     (writes the toy records)
    JAX_PLATFORMS=cpu python -B test_n2v2_lossE.py $W/rec $W/le <ref tree>
<ref tree> = a copy of commit 1a020498's Stable_implicit_ML_augmented_time_integration_scheme (at least ml3d/ and
experiments/S5_3d/nn2_retrain_v2/code/): the reference for "A unchanged bit for bit".  Every fit runs in its OWN subprocess.
 (1) identity: on toy 8^3 records with the KH production weights, the loss E functional of the trainer (loss_weights_of ->
     kappa; the training loss expression mean(_wexp(W, a) (yhat - y)^2) evaluated in float64) equals
     Prob3D.norm(e - c)^2 / Prob3D.norm(d)^2 (integrators/rhs/jaxfluids_heat.Prob3D, the production dot) to 1e-12, per
     record and for a w_q-weighted batch; nd_x = the scalar nd; wrong weights (TG's) are refused; bad pins are refused.
 (2) A bit for bit: train_stage under N2V2_LOSS unset and =A vs the 1a020498 trainer (ref tree): memmap bytes + json,
     history, best val / epoch, zero val, saved weights sha; fit_overlap batch 3 identical too.
 (3) the batch-size-1 guard: train.fit's reshape mis-broadcasts (1, 5) weights into (5, 5, ...) (shown); _wexp does not;
     a record's loss in a chunk of 1 == its share of a chunk of 2; train_stage with N2V2_FIT_PATH=original under E is
     REFUSED (and the job body refuses it).
 (4) resume under E: stopped after epoch 1 + resumed == uninterrupted, bitwise (CPU); a loss-A state does not resume
     under E.
 (6) the loss-E model dir passes n2d3_core.net_input (the net on/off run's loader) like a loss-A one, and its manifest
     keeps every key of 1a020498's manifest with equal run-time keys.
 (7) the loss-E model loads through the 1a020498 / e1823c11 loader (the scorer's) with byte-equal predictions.
 (5) selection: under E the manifest best val = min of the history's val, at its epoch; the saved net's val recomputed
     independently (predictor + Prob3D norms in float64 on the stop records) = best val (float32 rtol 2e-5); the
     manifest records the loss mode, kappa stats, weights source / sha, nd check.
Exit 0 all ok; 1 a failure."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
KH_W = [0.0009534786776884762, 0.0019077879792315916, 0.007789702886034772, 0.04487608526888526, 0.0007658064941856449]
TG_W = [0.0007764919639676414, 0.0023377098756536424, 0.0031120733974903773, 0.003001901277024512, 0.0008934343476573339]
FN = "integrators.scheme.rhem3._CountedProb"


def weights_dir(path, cases):
    """a folder of norm_check_<case>.json in hq_scheme's format; returns the pin string"""
    os.makedirs(path, exist_ok=True)
    pins = []
    for c, w in cases.items():
        j = {c: dict(w_shape=[5, 1, 1, 1], w_per_field=list(w), w_spread_within_field=[0.0] * 5, w_lsq=list(w),
                     rel_diff=[0.0] * 5, norm_fn=FN, dtype_test="float64")}
        p = os.path.join(path, "norm_check_%s.json" % c)
        with open(p, "w") as fh:
            json.dump(j, fh, indent=1)
        pins.append("%s=%s" % (c, hashlib.sha256(open(p, "rb").read()).hexdigest()))
    return ",".join(pins)


def prob3d(w):
    """the production Prob3D (integrators/rhs/jaxfluids_heat.py) on a stand-in context: only its dot / norm are used"""
    import types
    import jax.numpy as jnp
    from integrators.rhs import jaxfluids_heat as JH
    ident = lambda u: u                                             # noqa: E731
    ops = types.SimpleNamespace(RC=types.SimpleNamespace(f=ident), _f=ident, _jC=lambda u, v: v, _jG=lambda u, v: v)
    cx = types.SimpleNamespace(ops=ops, gas=[1.4], S=types.SimpleNamespace(u=jnp.ones((5, 2, 2, 2))))
    return JH.Prob3D(cx, jnp.asarray(w, dtype=jnp.float64).reshape(5, 1, 1, 1))


# ------------------------------------------------------------------------------------------------ workers (subprocesses)
def worker(mode, cfg, out):
    import numpy as np
    import n2v2_names as NM
    import n2v2_train as TR                                          # first: it puts the tree's root on sys.path
    from ml3d.g7 import models as Mo
    from ml3d.g7 import train as T
    import jax
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")
    res = {}
    if mode in ("stage", "stage_stop1"):
        net, m = TR.train_stage("m", cfg["root"], out, ["train"], ["select"], "y_fd_tight", NM.ARCH, cfg.get("epochs", 3),
                                T.LR, 0, "fresh", log=log, stop_after=(1 if mode == "stage_stop1" else None),
                                extra=dict(inputs=dict(preset="g10p", data_manifest_sha256="toy")))
        if m is None:
            res = dict(stopped=True)
        else:
            mm = os.path.join(out, "_memmap", "m")
            res = dict(weights_sha256=m["weights_sha256"], history=[list(h) for h in m["history"]], best_val=m["best_val"],
                       best_epoch=m["best_epoch"], zero_net_val=m["zero_net_val"], loss=m.get("loss"),
                       loss_E=m.get("loss_E"), target_norm=m["target_norm"], consts=m["consts"],
                       memmap={f: hashlib.sha256(open(os.path.join(mm, f), "rb").read()).hexdigest()
                               for f in sorted(os.listdir(mm)) if f.endswith(".npy")},
                       memmap_json={f: {k: v for k, v in json.load(open(os.path.join(mm, f))).items() if k != "utc"}
                                    for f in sorted(os.listdir(mm)) if f.endswith(".json")},
                       field_rms=(m.get("loss_share") or {}).get("field_rms"))
    elif mode == "fo_batch3":                                        # fit_overlap direct, batch 3, 4 epochs (as test_n2v2_fit_overlap)
        tr, _ = TR.select(cfg["root"], ["train"], "y_fd_tight")
        va, _ = TR.select(cfg["root"], ["select"], "y_fd_tight")
        consts, sig = TR.consts_of(tr), TR.sigma_of(tr, "y_fd_tight")
        mmd = os.path.join(out, "mm")
        X, Y, w = TR.build_memmap(mmd, "fit", tr, consts, "y_fd_tight", sig)
        Xv, Yv, wv = TR.build_memmap(mmd, "stop", va, consts, "y_fd_tight", sig)
        wm = float(np.mean(w))
        G = {int(X.shape[-1]): (X, Y, (w / wm).astype(np.float32))}
        Gv = {int(Xv.shape[-1]): (Xv, Yv, (wv / wm).astype(np.float32))}
        net = Mo.build("N2", NM.ARCH, 23, 5, d=3, seed=0, name="t")
        best, ep, hist = TR.fit_overlap(net, G, Gv, 4, lr=T.LR, seed=0, batch=3, log=log, init_kind="fresh")
        res = dict(best=best, ep=ep, history=[list(h) for h in hist],
                   params_sha=hashlib.sha256(b"".join(np.ascontiguousarray(a, dtype=np.float32).tobytes()
                                                      for W, b in net.params for a in (W, b))).hexdigest())
    elif mode == "fo_e":                                             # loss E, fit_overlap direct (resume test), batch 3
        tr, _ = TR.select(cfg["root"], ["train"], "y_fd_tight")
        va, _ = TR.select(cfg["root"], ["select"], "y_fd_tight")
        consts, sig = TR.consts_of(tr), TR.sigma_of(tr, "y_fd_tight")
        ls = TR.loss_setup("E")
        mmd = os.path.join(cfg["work"], "mm_e")
        X, Y, w = TR.build_memmap(mmd, "fit", tr, consts, "y_fd_tight", sig, loss=ls)
        Xv, Yv, wv = TR.build_memmap(mmd, "stop", va, consts, "y_fd_tight", sig, loss=ls)
        wm = float(np.mean(w))
        WE = ((w.astype(np.float64) / wm)[:, None] * TR.open_K(mmd, "fit", len(w))).astype(np.float32)
        WEv = ((wv.astype(np.float64) / wm)[:, None] * TR.open_K(mmd, "stop", len(wv))).astype(np.float32)
        G = {int(X.shape[-1]): (X, Y, WE)}
        Gv = {int(Xv.shape[-1]): (Xv, Yv, WEv)}
        net = Mo.build("N2", NM.ARCH, 23, 5, d=3, seed=0, name="t")
        try:
            r = TR.fit_overlap(net, G, Gv, 4, lr=T.LR, seed=0, batch=3, log=log, init_kind="fresh", loss_e=True,
                               state_path=(os.path.join(out, "fit_state.pkl") if cfg.get("state") else None),
                               stop_after=(1 if cfg.get("stop1") else None))
        except RuntimeError as ex:
            r = None
            res["error"] = str(ex)
        if r is None:
            res["stopped"] = True
        else:
            best, ep, hist = r
            res.update(best=best, ep=ep, history=[list(h) for h in hist],
                       params_sha=hashlib.sha256(b"".join(np.ascontiguousarray(a, dtype=np.float32).tobytes()
                                                          for W, b in net.params for a in (W, b))).hexdigest())
    elif mode == "fo_a_state":                                       # loss A fit_overlap writing a state (cross-mode resume)
        tr, _ = TR.select(cfg["root"], ["train"], "y_fd_tight")
        va, _ = TR.select(cfg["root"], ["select"], "y_fd_tight")
        consts, sig = TR.consts_of(tr), TR.sigma_of(tr, "y_fd_tight")
        mmd = os.path.join(out, "mm")
        X, Y, w = TR.build_memmap(mmd, "fit", tr, consts, "y_fd_tight", sig)
        Xv, Yv, wv = TR.build_memmap(mmd, "stop", va, consts, "y_fd_tight", sig)
        wm = float(np.mean(w))
        net = Mo.build("N2", NM.ARCH, 23, 5, d=3, seed=0, name="t")
        TR.fit_overlap(net, {int(X.shape[-1]): (X, Y, (w / wm).astype(np.float32))},
                       {int(Xv.shape[-1]): (Xv, Yv, (wv / wm).astype(np.float32))}, 4, lr=T.LR, seed=0, batch=3, log=log,
                       init_kind="fresh", state_path=cfg["state_path"], stop_after=1)
        res["stopped"] = True
    elif mode == "load_pred":                                        # the scorer's loader (hq_scan.load_net): manifest -> spec
        m = Mo.load_manifest(cfg["model"])
        spec = TR.net_spec_of_manifest(TR.predictor(Mo.load_net(cfg["model"])), m)
        va, _ = TR.select(cfg["root"], ["select"], "y_fd_tight")
        with np.load(va[0][0], allow_pickle=False) as z:
            x = TR.x_of(z, spec["consts"], spec["q_input"])
            p = TR.to_qfree(spec, spec["predict"](x[None])[0], z)
        res = dict(q_input=spec["q_input"], target_norm=spec["target_norm"],
                   pred_sha=hashlib.sha256(np.ascontiguousarray(p, dtype=np.float64).tobytes()).hexdigest())
    elif mode == "stage_refuse_original":
        try:
            TR.train_stage("m", cfg["root"], out, ["train"], ["select"], "y_fd_tight", NM.ARCH, 2, T.LR, 0, "fresh", log=log)
            res = dict(refused=False)
        except SystemExit as ex:
            res = dict(refused=True, msg=str(ex))
    res.update(platform=jax.devices()[0].platform)
    with open(os.path.join(out, "res.json"), "w") as fh:
        json.dump(res, fh)


def run(mode, cfg, out, env=None, tree=None):
    """one worker in a subprocess; tree = another code dir (the 1a020498 reference)"""
    os.makedirs(out, exist_ok=True)
    e = dict(os.environ)
    for k in ("N2V2_LOSS", "N2V2_SOLVER_WEIGHTS", "N2V2_SOLVER_WEIGHTS_SHA256", "N2V2_FIT_PATH"):
        e.pop(k, None)
    e.update(env or {})
    script = os.path.abspath(__file__)
    if tree is not None:                                              # run THIS worker code against the ref tree's modules
        code = os.path.join(tree, "experiments", "S5_3d", "nn2_retrain_v2", "code")
        dst = os.path.join(code, "_lossE_worker.py")
        shutil.copyfile(script, dst)
        script = dst
    r = subprocess.run([sys.executable, "-B", script, "--worker", mode, json.dumps(cfg), out], capture_output=True,
                       text=True, env=e)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("worker %s failed rc %d" % (mode, r.returncode))
    return json.load(open(os.path.join(out, "res.json")))


# ------------------------------------------------------------------------------------------------ main
def main(rec_root, work, ref_tree):
    import numpy as np
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import n2v2_train as TR
    OK = []

    def check(name, cond):
        OK.append((name, bool(cond)))
        print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)

    # ---- (1) identity against the production Prob3D norm, KH weights, 8^3 toy records
    pins = weights_dir(os.path.join(work, "wKH"), {"KHr_64": KH_W})
    os.environ["N2V2_SOLVER_WEIGHTS"], os.environ["N2V2_SOLVER_WEIGHTS_SHA256"] = os.path.join(work, "wKH"), pins
    sw = TR.solver_weights()
    check("solver weights read from the pinned file (KH; sha %s)" % sw["sha256_all"][:12],
          np.array_equal(sw["w"]["KHr_64"], np.array(KH_W)))
    P = prob3d(KH_W)
    rng = np.random.default_rng(3)
    sh = (5, 8, 8, 8)
    recs = []
    for i in range(4):
        scale = np.array([1e-2, 3e-3, 1e-3, 2e-4, 5e-2])[:, None, None, None] * 10.0 ** rng.uniform(-2, 2)
        d = rng.standard_normal(sh) * scale * rng.uniform(0.2, 3.0, (5, 1, 1, 1))
        e = rng.standard_normal(sh) * scale * 0.5
        sd = np.max(np.abs(d).reshape(5, -1), axis=1)
        sig = rng.uniform(0.05, 0.3, 5)
        y = e / (sig * sd)[:, None, None, None]
        yhat = y + 0.3 * rng.standard_normal(sh)
        c = (sig * sd)[:, None, None, None] * yhat
        x19 = np.zeros((19,) + sh[1:])
        x19[0:5] = d / sd[:, None, None, None]
        nd = P.norm(jnp.asarray(d))
        sc = dict(split="train", case="KHr_64", N=80, v2kind="piece", j=i, k=3, nd=nd)
        kap, ndx, ratio = TR.loss_weights_of(sc, x19, sd, sw["w"]["KHr_64"], sig)
        direct = P.norm(jnp.asarray(e - c)) ** 2 / P.norm(jnp.asarray(d)) ** 2
        W = jnp.asarray(kap[None])                                    # one record, w_q / wm = 1
        mine = float(jnp.mean(TR._wexp(W, jnp.asarray(yhat[None])) * (jnp.asarray(yhat[None]) - jnp.asarray(y[None])) ** 2))
        recs.append(dict(kap=kap, y=y, yhat=yhat, direct=direct, sc=sc, x19=x19, sd=sd, sig=sig))
        check("(1) identity record %d: trainer loss E %.15e vs Prob3D |e-c|^2/|d|^2 %.15e (rel %.1e <= 1e-12); nd_x / nd "
              "- 1 = %.1e" % (i, mine, direct, abs(mine / direct - 1), ratio - 1),
              abs(mine / direct - 1) <= 1e-12 and abs(ratio - 1) <= 1e-12)
    wq = np.array([1.0, 0.5, 0.01, 0.9])
    wm = float(np.mean(wq))
    Wb = jnp.asarray((wq / wm)[:, None] * np.stack([r["kap"] for r in recs]))
    Yb = jnp.asarray(np.stack([r["y"] for r in recs]))
    Pb = jnp.asarray(np.stack([r["yhat"] for r in recs]))
    mine_b = float(jnp.mean(TR._wexp(Wb, Pb) * (Pb - Yb) ** 2))
    direct_b = float(np.mean([(q / wm) * r["direct"] for q, r in zip(wq, recs)]))
    check("(1) identity, batch of 4 with w_q / wm: %.15e vs mean_r (w_q/wm) |e-c|^2_S/|d|^2_S %.15e (rel %.1e <= 1e-12); "
          "the mean over the 5 fields and the cells is taken exactly once" % (mine_b, direct_b, abs(mine_b / direct_b - 1)),
          abs(mine_b / direct_b - 1) <= 1e-12)
    r0 = recs[0]
    try:
        TR.loss_weights_of(r0["sc"], r0["x19"], r0["sd"], np.array(TG_W), r0["sig"])
        bad = False
    except SystemExit:
        bad = True
    check("(1) wrong weights (TG's on a KH record): nd_x != stored nd -> REFUSED", bad)
    sc_loop = dict(r0["sc"], split="train_loop", phase="in", nd=123.0)
    k_loop, _ndx, rr = TR.loss_weights_of(sc_loop, r0["x19"], r0["sd"], np.array(KH_W), r0["sig"])
    check("(1) in-loop record: nd_x from its own d, the scalar nd NOT used (kappa equal, no check)",
          rr is None and np.array_equal(k_loop, r0["kap"]))
    for lab, env in (("unpinned", {"N2V2_SOLVER_WEIGHTS_SHA256": ""}),
                     ("wrong sha", {"N2V2_SOLVER_WEIGHTS_SHA256": "KHr_64=" + "0" * 64}),
                     ("no folder", {"N2V2_SOLVER_WEIGHTS": os.path.join(work, "nope")})):
        keep = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            TR.solver_weights()
            ref = False
        except SystemExit:
            ref = True
        for k, v in keep.items():
            os.environ[k] = v
        check("(1) weights input %s -> REFUSED" % lab, ref)
    jj = json.load(open(os.path.join(work, "wKH", "norm_check_KHr_64.json")))
    jj["KHr_64"]["norm_fn"] = "somewhere.Else"
    os.makedirs(os.path.join(work, "wBad"))
    json.dump(jj, open(os.path.join(work, "wBad", "norm_check_KHr_64.json"), "w"))
    os.environ["N2V2_SOLVER_WEIGHTS"] = os.path.join(work, "wBad")
    os.environ["N2V2_SOLVER_WEIGHTS_SHA256"] = "KHr_64=" + hashlib.sha256(
        open(os.path.join(work, "wBad", "norm_check_KHr_64.json"), "rb").read()).hexdigest()
    try:
        TR.solver_weights()
        ref = False
    except SystemExit:
        ref = True
    check("(1) a weights file not read from the production wrapper (norm_fn) -> REFUSED", ref)
    os.environ["N2V2_LOSS"] = "B"
    try:
        TR.loss_mode()
        ref = False
    except SystemExit:
        ref = True
    os.environ.pop("N2V2_LOSS")
    check("(1) N2V2_LOSS=B -> REFUSED; unset = %s" % TR.loss_mode(), ref and TR.loss_mode() == "A")
    for k in ("N2V2_SOLVER_WEIGHTS", "N2V2_SOLVER_WEIGHTS_SHA256"):
        os.environ.pop(k, None)

    # ---- (2) A bit for bit vs the 1a020498 trainer
    cfg = dict(root=rec_root, work=work, epochs=3)
    ref = run("stage", cfg, os.path.join(work, "A_ref"), tree=ref_tree)
    a_unset = run("stage", cfg, os.path.join(work, "A_unset"))
    a_A = run("stage", cfg, os.path.join(work, "A_A"), env={"N2V2_LOSS": "A"})
    for lab, x in (("N2V2_LOSS unset", a_unset), ("N2V2_LOSS=A", a_A)):
        check("(2) A bit for bit (%s) vs 1a020498: weights sha %s / %s, history %s, best %r at %d, zero val, memmap bytes "
              "+ identity json" % (lab, x["weights_sha256"][:12], ref["weights_sha256"][:12],
                                   [(h[0], "%.9e" % h[1], "%.9e" % h[2]) for h in x["history"]], x["best_val"], x["best_epoch"]),
              x["weights_sha256"] == ref["weights_sha256"] and x["history"] == ref["history"]
              and x["best_val"] == ref["best_val"] and x["best_epoch"] == ref["best_epoch"]
              and x["zero_net_val"] == ref["zero_net_val"] and x["memmap"] == ref["memmap"]
              and x["memmap_json"] == ref["memmap_json"] and x["loss"] == ref["loss"] and x["loss_E"] == {"mode": "A"})
    fr = run("fo_batch3", cfg, os.path.join(work, "fo_ref"), tree=ref_tree)
    fn = run("fo_batch3", cfg, os.path.join(work, "fo_new"))
    check("(2) A: fit_overlap batch 3 (ragged last batch) vs 1a020498: history and every weight byte-identical (%s)" % (
        fn["params_sha"][:12]), fn["history"] == fr["history"] and fn["params_sha"] == fr["params_sha"])

    # ---- (3) the batch-size-1 guard
    W1 = jnp.asarray(np.arange(1, 6, dtype=np.float64)[None])        # (1, 5)
    a1 = jnp.ones((1, 5, 2, 2, 2))
    old = W1.reshape((-1,) + (1,) * (a1.ndim - 1)) * a1
    new = TR._wexp(W1, a1) * a1
    check("(3) train.fit's reshape on a (1, 5) chunk broadcasts to %s (silently wrong); _wexp keeps %s" % (
        tuple(old.shape), tuple(new.shape)), tuple(old.shape) == (5, 5, 2, 2, 2) and tuple(new.shape) == (1, 5, 2, 2, 2))
    l1 = [float(jnp.mean(TR._wexp(Wb[i:i + 1], Pb[i:i + 1]) * (Pb[i:i + 1] - Yb[i:i + 1]) ** 2)) for i in range(2)]
    l2 = float(jnp.mean(TR._wexp(Wb[0:2], Pb[0:2]) * (Pb[0:2] - Yb[0:2]) ** 2))
    check("(3) a record's loss in a chunk of 1 == its share in a chunk of 2 (%.6e + %.6e = 2 x %.6e)" % (l1[0], l1[1], l2),
          abs((l1[0] + l1[1]) / (2 * l2) - 1) <= 1e-12)
    wt = weights_dir(os.path.join(work, "wToy"), {"TGV16": [1.0] * 5})
    envE = {"N2V2_LOSS": "E", "N2V2_SOLVER_WEIGHTS": os.path.join(work, "wToy"), "N2V2_SOLVER_WEIGHTS_SHA256": wt}
    g = run("stage_refuse_original", cfg, os.path.join(work, "refuse"), env=dict(envE, N2V2_FIT_PATH="original"))
    check("(3) train_stage, N2V2_LOSS=E with N2V2_FIT_PATH=original -> REFUSED (%s)" % g.get("msg", "")[:80], g["refused"])
    body = open(os.path.join(HERE, "n2v2_body.sh")).read()
    check("(3) the job body refuses N2V2_FIT_PATH other than overlap under E, and N2V2_LOSS other than A | E",
          'case "$N2V2_LOSS" in A|E)' in body and '[ "${N2V2_FIT_PATH:-overlap}" = overlap ]' in body)

    # ---- (4) resume under E
    u = run("fo_e", dict(cfg), os.path.join(work, "e_full"), env=envE)
    rs = os.path.join(work, "e_resume")
    s1 = run("fo_e", dict(cfg, state=True, stop1=True), rs, env=envE)
    s2 = run("fo_e", dict(cfg, state=True), rs, env=envE)
    check("(4) loss E resume: stopped after epoch 1 + resumed == uninterrupted, bitwise (history %s)" % (
        [(h[0], "%.6e" % h[2]) for h in u["history"]]),
          s1.get("stopped") and s2.get("history") == u["history"] and s2.get("params_sha") == u["params_sha"])
    xa = os.path.join(work, "x_state")
    run("fo_a_state", dict(cfg, state_path=os.path.join(xa, "fit_state.pkl")), xa)
    cross = run("fo_e", dict(cfg, state=True), xa, env=envE)
    check("(4) a loss-A fit state does not resume under E (refused: %s)" % cross.get("error", "")[:60],
          "another configuration" in cross.get("error", ""))

    # ---- (5) selection wired + manifest
    e = run("stage", dict(cfg, epochs=4), os.path.join(work, "E_stage"), env=envE)
    vals = [h[2] for h in e["history"]]
    check("(5) selection: best val %.9e = min of the history's val at epoch %d (%s)" % (
        e["best_val"], e["best_epoch"], ["%.6e" % v for v in vals]),
          e["best_val"] == min(vals) and e["best_epoch"] == e["history"][int(np.argmin(vals))][0])
    # independent recompute of the saved net's val on the stop records: predictor + Prob3D (unit toy weights) in float64
    from ml3d.g7 import models as Mo
    md = os.path.join(work, "E_stage", "m")
    m = Mo.load_manifest(md)
    pr = TR.predictor(Mo.load_net(md))
    va, _ = TR.select(rec_root, ["select"], "y_fd_tight")
    tr, _ = TR.select(rec_root, ["train"], "y_fd_tight")
    wmq = float(np.mean([TR.weight_of(s_) for _f, s_ in tr]))
    P1 = prob3d([1.0] * 5)
    sig = np.asarray(m["target_norm"]["sigma"])
    cons = (np.asarray(m["consts"][0]), np.asarray(m["consts"][1]))
    tot = []
    for f, s_ in va:
        with np.load(f, allow_pickle=False) as z:
            x = TR.x_of(z, cons)
            yq = np.asarray(z["y_fd_tight"], dtype=np.float64)
            sd = np.asarray(z["sd"], dtype=np.float64)
            dd = np.asarray(z["x19"][0:5], dtype=np.float64) * sd[:, None, None, None]
        yh = pr(x[None])[0]
        ee = yq * sd[:, None, None, None]
        cc = (sig * sd)[:, None, None, None] * yh
        tot.append(TR.weight_of(s_) / wmq * P1.norm(jnp.asarray(ee - cc)) ** 2 / P1.norm(jnp.asarray(dd)) ** 2)
    indep = float(np.mean(tot))
    check("(5) the saved net's selection value recomputed independently (predictor + Prob3D norms, float64): %.9e vs "
          "best val %.9e (rel %.1e <= 2e-5)" % (indep, e["best_val"], abs(indep / e["best_val"] - 1)),
          abs(indep / e["best_val"] - 1) <= 2e-5)
    le = e["loss_E"] or {}
    check("(5) manifest: loss mode E, rule, formula, weights source / files / sha, kappa stats, nd check (max dev %s), "
          "field rms" % ((le.get("nd_check_fit") or {}).get("max_abs_dev")),
          le.get("mode") == "E" and le.get("rule") == "scheme_rel_d" and le.get("weights_sha256_all")
          and le.get("kappa_stats_fit") and le.get("nd_check_fit", {}).get("n_checked", 0) > 0
          and "loss E" in (e["loss"] or "") and e["field_rms"] and e["memmap_json"]["fit.json"].get("loss_mode") == "E")
    # ---- (6) the loss-E model dir loads through the generator / net on-off path exactly as a loss-A model does
    sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(HERE)), "nn2_data_v3", "code"))
    import n2d3_core as NC
    got = {}
    for lab, d_ in (("E", md), ("A_ref", os.path.join(work, "A_ref", "m")), ("A_new", os.path.join(work, "A_A", "m"))):
        sha_ = hashlib.sha256(open(os.path.join(d_, "weights.pkl"), "rb").read()).hexdigest()
        try:
            got[lab] = NC.net_input(d_, preset="g10p", expect_sha=sha_)
        except Exception as ex:                                       # noqa: BLE001
            got[lab] = dict(error="%s: %s" % (type(ex).__name__, ex))
    check("(6) n2d3_core.net_input (N2D3_NET + N2D3_NET_SHA256 path) accepts the loss-E model as the loss-A ones: %s" % (
        {k: (v.get("error") or v.get("net_weights_sha256", "")[:12]) for k, v in got.items()}),
          all("error" not in v and v.get("net_preset") == "g10p" for v in got.values()))
    mr = Mo.load_manifest(os.path.join(work, "A_ref", "m"))
    miss = sorted(set(mr) - set(m))
    same = {k: (m.get(k) == mr.get(k)) for k in ("kind", "arch", "cin", "cout", "features_version", "channels", "variant",
                                                 "q_input", "q_input_rule", "target", "spec")}
    check("(6) the loss-E manifest keeps every key of the 1a020498 manifest (missing %s) and the run-time keys equal %s; "
          "target_norm rule %s" % (miss, same, m["target_norm"]["rule"]),
          not miss and all(same.values()) and m["target_norm"]["rule"] == mr["target_norm"]["rule"])
    lo = run("load_pred", dict(cfg, model=md), os.path.join(work, "load_ref"), tree=ref_tree)
    ln = run("load_pred", dict(cfg, model=md), os.path.join(work, "load_new"))
    check("(7) the loss-E model loads through the 1a020498 loader (= e1823c11's: net_spec_of_manifest / predictor / "
          "to_qfree / ml3d unchanged between them; the scorer's path) with q_input %s, sigma from target_norm; its q-free "
          "prediction is byte-equal to this branch's loader (%s)" % (lo["q_input"], lo["pred_sha"][:12]),
          lo["pred_sha"] == ln["pred_sha"] and lo["q_input"] == "clean" and lo["target_norm"] == m["target_norm"])
    n_bad = sum(1 for _n, ok in OK if not ok)
    print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
    return 1 if n_bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        worker(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4])
        sys.exit(0)
    sys.exit(main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])))
