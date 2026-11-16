"""test_il_train2.py -- CPU tests of the round-2 trainer against the REAL modules (il_train, il_net, n2v2_train, nzm,
ml3d.g7) on the toy records of test_il_train (imported, not edited).
    JAX_PLATFORMS=cpu python -B test_il_train2.py <work dir>
 (1) a round-1 trained toy net (il_train.train, 1 epoch: nonzero extra weights) is REFUSED by il_train.parent_of and
     ACCEPTED by parent_warm with its pins; a wrong pin / wrong _zm pin is refused;
 (2) RowCat == numpy concatenation for int / slice / shuffled index arrays;
 (3) weight rules: parse + multiplier values; unknown / non-positive terms refused;
 (4) base memmap REUSED read only (round 1's folder): every file byte-identical before / after; a mismatching setting
     is REFUSED and nothing is removed;
 (5) variant 'base' rule, no new records, select base: the epoch-0 selection value of the warm parent == round 1's
     best_val of that net (same params, same functional, same population) -- the warm start is exact;
 (6) prep + a variant with NEW records (round-2 group), rule fullk:3:4+qcap:3, select all: runs, saves model + _zm +
     il2_groups.json + DONE; train without prep refuses to build.
Exit 0 all ok; 1 a failure."""
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE1 = os.path.join(os.path.dirname(HERE), "code")
sys.path.insert(0, CODE1)
sys.path.insert(0, HERE)
import test_il_train as TT  # noqa: E402  (toy records, toy parent, toy solver weights)
import il_train as IT  # noqa: E402
import il_train2 as I2  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402

FAIL = []
SHA_C = "c" * 64


def check(name, cond, info=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAIL.append(name)


def tree_sha(d):
    h = {}
    for dp, _dn, fns in os.walk(d):
        for f in sorted(fns):
            p = os.path.join(dp, f)
            with open(p, "rb") as fh:
                h[os.path.relpath(p, d)] = hashlib.sha256(fh.read()).hexdigest()
    return h


def setenv(**kw):
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)


def main(work):
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    _p, r = TT.toy_parent(work)
    rng = np.random.default_rng(0)
    ro, rl = os.path.join(work, "rec_out"), os.path.join(work, "rec_loop")
    TT.make_set(ro, False, rng)
    TT.make_set(os.path.join(rl, "A"), True, rng, TT.SHA_A, steps=range(0, 10, 2))
    TT.make_set(os.path.join(rl, "B"), True, rng, TT.SHA_B, steps=range(1, 12, 2), done_layout=True)
    pins = TT.TL.weights_dir(os.path.join(work, "sw"), {"KHr_64": TT.TL.KH_W, "TGVL_64": TT.TL.TG_W})
    setenv(N2V2_SOLVER_WEIGHTS=os.path.join(work, "sw"), N2V2_SOLVER_WEIGHTS_SHA256=pins, N2V2_LOSS="E",
           IL_OOL_FILTER="none")
    # round 1 (the "60-epoch" stand-in): 2 epochs from the extended toy parent
    out1 = os.path.join(work, "r1")
    m1 = IT.train([ro], [rl], r["dir"], out1, "il1", 2, 3e-3, ool_filter="none", parent_sha=r["weights_sha256"])
    d1 = os.path.join(out1, "models", "il1")
    sha1 = m1["weights_sha256"]
    sha1z = Mo.load_manifest(d1 + "_zm")["weights_sha256"]
    check("0 round-1 net has nonzero extra weights", np.any(I2.IN.extra_weights(Mo.load_params(d1)) != 0))
    # (1) parents
    try:
        IT.parent_of(d1, sha1)
        check("1 il_train.parent_of refuses the trained net", False)
    except SystemExit:
        check("1 il_train.parent_of refuses the trained net", True)
    P, c4, ex, pm, got = I2.parent_warm(d1, sha1, sha1z)
    check("1 parent_warm accepts with pins; extra spec = the net's", got == sha1 and ex["mu"] == m1["extra_inputs"]["mu"])
    for nm, a, b in (("weights pin", "0" * 64, sha1z), ("_zm pin", sha1, "0" * 64)):
        try:
            I2.parent_warm(d1, a, b)
            check("1 refused: wrong %s" % nm, False)
        except SystemExit:
            check("1 refused: wrong %s" % nm, True)
    # (2) RowCat
    a = rng.standard_normal((7, 3, 2)).astype(np.float32)
    b = rng.standard_normal((5, 3, 2)).astype(np.float32)
    R = I2.RowCat([a, b])
    C = np.concatenate([a, b])
    idx = rng.permutation(12)[:9]
    check("2 RowCat == concatenate", np.array_equal(R[idx], C[idx]) and np.array_equal(R[3:11], C[3:11]) and
          np.array_equal(R[8], C[8]) and np.array_equal(R[-1], C[-1]) and len(R) == 12)
    # (3) rules
    rule = I2.parse_rule("fullk:3:4+qcap:3+new:2")
    full3 = dict(k=3, v2kind="att", q_clean=2.0, phase="out")
    piece2 = dict(k=2, v2kind="piece", q_clean=0.5, phase="out")
    check("3 multiplier full k3 q2 = 4 x 2", abs(I2.multiplier(full3, rule, "base") - 8.0) < 1e-12)
    check("3 multiplier piece k2 q0.5 new = 2", abs(I2.multiplier(piece2, rule, "new") - 2.0) < 1e-12)
    check("3 qflat: q 0.5 -> x2, q 2 -> x1", abs(I2.multiplier(piece2, I2.parse_rule("qflat"), "base") - 2.0) < 1e-12 and
          abs(I2.multiplier(full3, I2.parse_rule("qflat"), "base") - 1.0) < 1e-12)
    for bad in ("full", "kge:3", "qflat:2", "zzz:1", "full:-1", "full:nan"):
        try:
            I2.parse_rule(bad)
            check("3 refused rule %r" % bad, False)
        except SystemExit:
            check("3 refused rule %r" % bad, True)
    # (4)+(5) variant base, reuse round 1's memmap folder read only
    mm1 = os.path.join(out1, "_memmap", "il1")
    before = tree_sha(mm1)
    common = dict(IL2_PARENT=d1, IL2_PARENT_SHA256=sha1, IL2_PARENT_ZM_SHA256=sha1z, IL_RECORDS_OUT=ro,
                  IL_RECORDS_LOOP=rl, IL2_MEMMAP=os.path.join(work, "mm2"), IL2_MEMMAP_REUSE=mm1, IL_EPOCHS=2,
                  IL_LR=1e-4, IL2_SEED=0, IL_VCHUNK=4)
    setenv(**common, IL2_RECORDS_NEW=None, IL2_WRULE="base", IL2_SELECT="base", IL_OUT=os.path.join(work, "v_base"),
           IL_NAME="vb", IL_DONE=os.path.join(work, "v_base", "DONE.json"))
    mb = I2.train()
    check("5 warm start exact: parent epoch-0 selection == round 1 best_val", abs(mb["parent_val_epoch0"] -
          m1["best_val"]) <= 1e-6 * abs(m1["best_val"]), "%.9e vs %.9e" % (mb["parent_val_epoch0"], m1["best_val"]))
    check("4 reused memmap folder unchanged", tree_sha(mm1) == before)
    setenv(IL_SELECT_EVERY=4, IL_NAME="vbad", IL_DONE=None)               # another split = another record set
    try:
        I2.train()
        check("4 refused: reuse folder with another record set", False)
    except SystemExit as ex_:
        check("4 refused: reuse folder with another record set", True, str(ex_)[:120])
    check("4 reused memmap folder still unchanged after the refusal", tree_sha(mm1) == before)
    setenv(IL_SELECT_EVERY=5)
    # (6) new records, prep, variant
    rn = os.path.join(work, "rec_new")
    TT.make_set(os.path.join(rn, "C"), True, rng, SHA_C, steps=range(12, 17), done_layout=True)
    setenv(IL2_RECORDS_NEW=rn, IL2_WRULE="fullk:3:4+qcap:3", IL2_SELECT="all", IL_OUT=os.path.join(work, "v_new"),
           IL_NAME="vn", IL_DONE=os.path.join(work, "v_new", "DONE.json"))
    try:
        I2.train()
        check("6 train before prep refuses to build", False)
    except SystemExit:
        check("6 train before prep refuses to build", True)
    I2.main(["x", "prep"])
    mn = I2.train()
    dn = os.path.join(work, "v_new", "models", "vn")
    ok = (mn.get("complete") is True and os.path.isfile(os.path.join(dn, "il2_groups.json")) and
          os.path.isfile(os.path.join(work, "v_new", "DONE.json")) and I2.nzm.is_stamped(dn + "_zm"))
    check("6 new-records variant saved model, _zm, groups, DONE", ok)
    g = json.load(open(os.path.join(dn, "il2_groups.json")))
    check("6 group report covers base and new", any(k.endswith("|new") for k in g["best"]) and
          any(k.endswith("|base") for k in g["best"]), sorted(g["best"])[:3])
    sa = mn["il2"]["shares_after"]
    sb = mn["il2"]["shares_before"]
    kf = [k for k in sa if "|full|k3|" in k]
    kp = [k for k in sa if "|piece|k2|" in k]
    check("6 full k3 share up, piece k2 share down", all(sa[k]["share"] > sb[k]["share"] for k in kf) and
          all(sa[k]["share"] < sb[k]["share"] for k in kp), (kf[:1], kp[:1]))
    check("4 reused memmap folder unchanged at the end", tree_sha(mm1) == before)
    # (7) projected fit loss (round 3): unknown kind refused; same epoch-0 selection (projection idempotent there);
    #     the installed forward is mean-free per sample and field; the fit runs and records fit_loss
    try:
        I2.install_fit_loss("zzz")
        check("7 refused: unknown fit loss", False)
    except SystemExit:
        check("7 refused: unknown fit loss", True)
    setenv(IL2_RECORDS_NEW=None, IL2_WRULE="base", IL2_SELECT="base", IL2_FIT_LOSS="projected",
           IL_OUT=os.path.join(work, "v_proj"), IL_NAME="vp", IL_DONE=os.path.join(work, "v_proj", "DONE.json"))
    mp = I2.train()
    check("7 projected: epoch-0 selection == plain variant's (projection idempotent in the selection)",
          abs(mp["parent_val_epoch0"] - mb["parent_val_epoch0"]) <= 1e-6 * abs(mb["parent_val_epoch0"]),
          "%.9e vs %.9e" % (mp["parent_val_epoch0"], mb["parent_val_epoch0"]))
    check("7 projected: manifest records fit_loss", mp["il2"]["fit_loss"] == "projected")
    import jax.numpy as jnp
    net = Mo.load_net(d1)
    x = jnp.asarray(rng.standard_normal((2, 26, 8, 8, 8)), jnp.float32)
    y = np.asarray(Mo.forward(net.params, x, net.spec, net.d, net.form))
    check("7 projected forward is mean-free per (sample, field)", float(np.max(np.abs(y.mean(axis=(2, 3, 4))))) < 1e-6)
    check("7 train loss differs from the plain variant (different functional)",
          abs(mp["history"][0][1] - mb["history"][0][1]) > 1e-9 * abs(mb["history"][0][1]),
          (mp["history"][0][1], mb["history"][0][1]))
    # (8) band loss (round 4): the low-pass is a projector that keeps |k| < K0; the selection is unchanged; the fit
    #     loss changes; refusals.  (Run last: it rebinds models.forward / n2v2_train._to_dev in this process.)
    import jax.numpy as jnp
    lp = I2.lowpass_fn((8, 8, 8), 2)
    g = np.arange(8) * 2 * np.pi / 8
    c1 = np.cos(g)[:, None, None] * np.ones((1, 8, 8))
    c3 = np.cos(3 * g)[:, None, None] * np.ones((1, 8, 8))
    xx = jnp.asarray(np.stack([c1, c3])[None], jnp.float32)
    yy = np.asarray(lp(xx))
    check("8 low-pass keeps |k|=1, removes |k|=3, idempotent", np.allclose(yy[0, 0], c1, atol=1e-5) and
          np.allclose(yy[0, 1], 0, atol=1e-5) and np.allclose(np.asarray(lp(jnp.asarray(yy))), yy, atol=1e-6))
    for bad in ("8", "0:4", "8:0", "8:x"):
        try:
            I2.parse_band(bad)
            check("8 refused band %r" % bad, False)
        except SystemExit:
            check("8 refused band %r" % bad, True)
    setenv(IL2_FIT_LOSS="plain", IL2_BAND="2:4", IL_OUT=os.path.join(work, "v_band"), IL_NAME="vband",
           IL_DONE=os.path.join(work, "v_band", "DONE.json"))
    mband = I2.train()
    check("8 band: epoch-0 selection == the plain variant's (selection unchanged)",
          abs(mband["parent_val_epoch0"] - mb["parent_val_epoch0"]) <= 1e-5 * abs(mb["parent_val_epoch0"]),
          "%.9e vs %.9e" % (mband["parent_val_epoch0"], mb["parent_val_epoch0"]))
    check("8 band: manifest records the band", (mband["il2"]["band"] or {}).get("k0") == 2)
    check("8 band: saved net is the plain 5-output net", int(Mo.load_manifest(os.path.join(work, "v_band", "models", "vband"))["cout"]) == 5)
    # (9) checkpoints every 2 epochs of a 4-epoch fit (round 5): ep02 + ep04 dirs with DONE; ep04 == the fit's last
    #     state params; the chunked fit's history == an unchunked 4-epoch fit's (same cfg, resumed exactly)
    setenv(IL2_BAND="2:4", IL_EPOCHS=4, IL2_CKPT_EVERY=2, IL_OUT=os.path.join(work, "v_ck"), IL_NAME="vck",
           IL_DONE=os.path.join(work, "v_ck", "DONE.json"))
    mck = I2.train()
    setenv(IL2_CKPT_EVERY=0, IL_OUT=os.path.join(work, "v_nock"), IL_NAME="vnock", IL_DONE=os.path.join(work, "v_nock", "DONE.json"))
    mno = I2.train()
    okd = all(os.path.isfile(os.path.join(work, "v_ck", "vck_ep%02d" % e, "DONE.json")) for e in (2, 4))
    check("9 checkpoints ep02, ep04 written with DONE", okd)
    import pickle
    from ml3d.g7 import train as T
    S = pickle.load(open(os.path.join(work, "v_ck", "models", "vck", "state", "fit_state.pkl"), "rb"))
    P4 = [np.asarray(a) for a in T._flat(Mo.load_params(os.path.join(work, "v_ck", "models", "vck_ep04")))]
    check("9 ep04 == the final state params", all(np.array_equal(a, np.asarray(b)) for a, b in zip(P4, S["P"])))
    h1 = [round(h[2], 6) for h in mck["history"]]
    h2 = [round(h[2], 6) for h in mno["history"]]
    check("9 chunked history == unchunked (selection values, 6 digits)", h1 == h2, (h1, h2))
    print("== %s (%d failures: %s)" % ("ALL OK" if not FAIL else "FAILED", len(FAIL), FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.getcwd(), "_test_il_train2")))
