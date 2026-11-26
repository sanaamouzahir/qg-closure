"""t2_train.py -- Test 2 training of ONE (arm, seed) (DRAFT spec SPEC_test2_net_first_gate_20261125, section 4).

The present network's trainer, imported and unchanged: n2v2_train.fit_overlap (Adam with torch semantics, weight decay
1e-6, batch 32, StepLR step max(epochs // 3, 1) gamma 0.3, loss E with per-record-and-field weights), il_net.activate
(the cin-26 split forward), il_train._patch_tr (the 26-channel device concat), il_train2.install_band (the band term
LAM x the loss-E weights on P_K0 (y_hat - y), fit set only), il_train.install_projected_selection (the logged held-out
functional = loss E with the zero-mean projection).  Data: Test 2's memmaps (t2_prep), FIT rows only.

Arms:
  W  warm from the present network (round-5 champion b8x64_ep20, unmarked dir + its _zm sibling pinned by sha,
     il_train2.parent_warm); its own normalisation (4 constants, 3 extra, sigma) unchanged; the round-5 recipe:
     lr 2e-4, 20 epochs, band (8, 64), plain fit loss, weight rule base
  F  from scratch (v2_net.fresh(seed)); the normalisation fitted on the FIT records (v2_net.norm_meta); the present
     chain's from-scratch learning rate 2e-3; band (8, 64)
The network kept = the LAST epoch's parameters (the fit state; round 5's own rule for the champion, il2_last).  The
held-out loss is computed every epoch by fit_overlap and LOGGED ONLY: patience is set above the epoch count so it never
stops the fit, and its 'best' is never used.
    python t2_train.py --run RUN --arm W|F --seed S [--epochs E --lr LR --band K0:LAM --parent DIR --parent-sha SHA
                       --parent-zm-sha SHA]"""
import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import t2_core as C  # noqa: E402

S5 = C.S5
for _d in (os.path.join(S5, "nn2_inloop1", "round2"), os.path.join(S5, "v2_trainer_20261122")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import il_train2 as I2  # noqa: E402  (il_train, il_net, n2v2_train, nzm, ml3d.g7.models; no jax at import)

IT, IN, TR, Mo = I2.IT, I2.IN, I2.TR, I2.Mo
ARCH, CIN, COUT, FORM = "dil2t_w8", 26, 5, "sep"
DEFAULTS = dict(W=dict(lr=2.0e-4, epochs=20, band="8:64"), F=dict(lr=2.0e-3, epochs=60, band="8:64"))
BATCH, WD = 32, 1.0e-6                                   # fit_overlap's defaults = the present network's job


def say(m):
    C.say("t2_train", m)


def wjson(p, o):
    t = p + ".tmp%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def digest_of(ids, Cs, Ws):
    """resume digest without reading the big arrays: the record ids, C and W of both sets"""
    h = hashlib.sha256("\n".join(ids).encode())
    for x in list(Cs) + list(Ws):
        h.update(memoryview(np.ascontiguousarray(x)).cast("B"))
    return lambda G, Gv: h.hexdigest()


def sets(run, meta, sigma):
    """(G, Gv, info): FIT rows (X26, y = t / sigma, W) and held rows (the logged functional), W with the FIT wm"""
    S = C.load_scalars(run)
    (rf, Sf), (rh, Sh) = S["fit"], S["held"]
    Cf = C.standardise(Sf["c4"], Sf["e3"], meta["consts"], meta["extra_inputs"])
    Ch = C.standardise(Sh["c4"], Sh["e3"], meta["consts"], meta["extra_inputs"])
    Wf, wm = C.loss_weights(Sf, sigma)
    Wh, _ = C.loss_weights(Sh, sigma, wm)
    inv = 1.0 / np.asarray(sigma, np.float64)
    Xf = IT.X26(np.load(os.path.join(run, "x19_fit.npy"), mmap_mode="r"), Cf)
    Xh = IT.X26(np.load(os.path.join(run, "x19_held.npy"), mmap_mode="r"), Ch)
    Yf = C.Scaled(np.load(os.path.join(run, "t_fit.npy"), mmap_mode="r"), inv)
    Yh = C.Scaled(np.load(os.path.join(run, "t_held.npy"), mmap_mode="r"), inv)
    if not (np.all(np.isfinite(Wf)) and np.all(np.isfinite(Wh)) and np.all(np.isfinite(Cf)) and np.all(np.isfinite(Ch))):
        raise SystemExit("t2_train: non-finite weights / constants")
    ids = [r["rid"] for r in rf] + [r["rid"] for r in rh]
    G = {CIN: (Xf, Yf, Wf.astype(np.float32))}
    Gv = {CIN: (Xh, Yh, Wh.astype(np.float32))}
    return G, Gv, dict(n_fit=len(rf), n_held=len(rh), wm=wm, digest=digest_of(ids, (Cf, Ch), (G[CIN][2], Gv[CIN][2])))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--arm", required=True, choices=("W", "F"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--band")
    p.add_argument("--parent")
    p.add_argument("--parent-sha")
    p.add_argument("--parent-zm-sha")
    p.add_argument("--vchunk", type=int, default=32)
    p.add_argument("--stop-after", type=int, default=None,
                   help="tests only: leave after this epoch's state is saved, as a requeue cut would (rc 9)")
    a = p.parse_args(argv)
    dfl = DEFAULTS[a.arm]
    epochs = int(a.epochs or dfl["epochs"])
    lr = float(a.lr or dfl["lr"])
    band = I2.parse_band(a.band if a.band is not None else dfl["band"])
    name = "%s_s%d" % (a.arm, a.seed)
    out = os.path.join(a.run, "train", name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "DONE.json")):
        say("%s: done already" % name)
        return 0
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp  # noqa: F401
    IN.activate()
    IT._patch_tr()
    spec = Mo.layer_spec(ARCH, CIN, COUT)
    if a.arm == "W":
        P0, consts4, ex_spec, pm, psha = I2.parent_warm(a.parent, a.parent_sha, a.parent_zm_sha)
        meta = dict(consts=[np.asarray(consts4[0]).tolist(), np.asarray(consts4[1]).tolist()],
                    extra_inputs=dict(pm["extra_inputs"]), target_norm=dict(pm["target_norm"]))
        init = dict(kind="warm", parent=os.path.abspath(a.parent), weights_sha256=psha, zm_sha256=a.parent_zm_sha)
    else:
        S = C.load_scalars(a.run)
        meta = C.fit_meta(S["fit"][1])
        import v2_net as VN
        P0, _sp = VN.fresh(a.seed)
        psha = "fresh_seed%d" % a.seed
        init = dict(kind="fresh", rule="v2_net.fresh(seed): torch default rule, numpy default_rng(seed)")
    sigma = np.asarray(meta["target_norm"]["sigma"], np.float64)
    G, Gv, info = sets(a.run, meta, sigma)
    band_rec = I2.install_band(band, G[CIN][0])
    net = Mo.Net(spec, [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in P0],
                 dict(kind="N2", arch=ARCH, cin=CIN, cout=COUT, d=3, kernel=3, form=FORM), 3, FORM)
    IT.install_projected_selection(net)
    patience = epochs + 1
    prov = dict(arm=a.arm, seed=a.seed, init=init, epochs=epochs, lr=lr, band=band_rec, fit_loss="plain (unprojected)",
                wrule="base (multiplier 1)", batch=BATCH, weight_decay=WD,
                optimizer="Adam, torch semantics (ml3d/g7/train._adam_step via n2v2_train.fit_overlap)",
                schedule=dict(name="StepLR", step_size=max(epochs // 3, 1), gamma=0.3), patience=patience,
                patience_rule="epochs + 1: never stops the fit (the held-out loss is logged only)",
                kept="the LAST epoch's parameters (fit state), never the held-out best",
                loss="loss E: (w_q / wm) |e - c|_S^2 / |d_k|_S^2 (+ band term), w_q = min(1, max(q_k, 1e-2))",
                wm=info["wm"], n_fit=info["n_fit"], n_held=info["n_held"], meta=meta,
                present_job=dict(round5="il_train2 b8x64: lr 2e-4, 20 epochs, seed 0, band 8:64, plain, base, batch 32, "
                                        "wd 1e-6, last epoch (champ_r5_b8x64)", from_scratch="round 0: lr 2e-3"))
    wjson(os.path.join(out, "provenance.json"), prov)
    say("%s: fit %d held %d wm %.4g lr %g epochs %d band %s sigma %s" % (name, info["n_fit"], info["n_held"], info["wm"],
                                                                       lr, epochs, band_rec, sigma.tolist()))
    sp = os.path.join(out, "fit_state.pkl")
    t0 = time.time()
    with open(os.path.join(out, "fit.log"), "a") as log:
        res = TR.fit_overlap(net, G, Gv, epochs, lr=lr, wd=WD, batch=BATCH, patience=patience, seed=a.seed, log=log,
                             vchunk=a.vchunk, state_path=sp, parent_sha=psha, init_kind="t2_%s" % a.arm, loss_e=True,
                             digest=info["digest"], stop_after=a.stop_after)
    if res is None:                                      # only with --stop-after (tests): the state is on disk, no net
        say("%s: left after epoch %s (--stop-after); the fit state resumes on the next call" % (name, a.stop_after))
        return 9
    with open(sp, "rb") as fh:
        raw = fh.read()
    St = pickle.loads(raw)
    if int(St["next_ep"]) != epochs:
        raise SystemExit("t2_train: the fit state ended at epoch %s, not %d" % (St["next_ep"], epochs))
    from ml3d.g7 import train as T
    net.set_params(T._unflat([np.asarray(x) for x in St["P"]]))
    hist = [list(h) for h in St["hist"]]
    if not all(math.isfinite(x) for h in hist for x in h[1:]):
        raise SystemExit("t2_train: non-finite loss in the history")
    nd_ = os.path.join(a.run, "nets", name)
    m = dict(meta, name=name, params=2829, t2=dict(prov, state_sha256=hashlib.sha256(raw).hexdigest(), history=hist),
             complete=True)
    Mo.save_net(nd_, net, m)
    C.write_csv(os.path.join(out, "history.csv"),
                [dict(epoch=int(h[0]), train_lossE_with_band=float(h[1]), heldout_lossE_projected=float(h[2])) for h in hist])
    wjson(os.path.join(out, "DONE.json"), dict(net=nd_, weights_sha256=Mo.load_manifest(nd_).get("weights_sha256"),
                                              wall_s=time.time() - t0, last=hist[-1]))
    say("%s: done in %.0f s, last epoch train %.4e held-out %.4e -> %s" % (name, time.time() - t0, hist[-1][1],
                                                                          hist[-1][2], nd_))
    return 0


if __name__ == "__main__":
    sys.exit(main())
