"""test_il_train.py -- laptop tests of il_net (extended net) and il_train (round-1 trainer).  Needs jax (CPU).
    JAX_PLATFORMS=cpu python -B test_il_train.py <work dir>
Records: the lead's il_fixture.make_records(root) when il_fixture is importable (the exact on-disk format), AND always a
local synthetic set in the n2d3 record format (record_arrays keys + record_scalars keys; out-of-loop records with no net
sha, in-loop records of two generating nets) so the split / merge invariants are exercised on several steps and nets.
 (1) extend: W[:, 23:26] == 0, every other array byte-equal; manifest cin 26 / macs / params / extra_inputs; the stamped
     _zm copy loads through nzm.load_net(zero_mean=True); the extended net's output == the parent's BIT FOR BIT (with
     il_net.activate) for any values of the 3 extra channels; without activate the plain 26-channel conv is recorded
     (informational: the reason activate exists).
 (2) extra inputs: full step [k, 0, 0]; piece at dt/2^j [k, 1, j] (= depth + 1); refusals (h != dt on a full step, a
     non-integer log2, depth mismatch, v2kind vs kind_v3).
 (3) split + merge: no step key in both sets; select steps all have step % 5 == 0, fit steps none; every pass of a step
     (full attempt + pieces) in one set; per-net counts keep 'none' + each generating sha; the memmap ids carry each
     row's sha; an out-of-loop record with a sha / an in-loop record without one is refused.
 (4) 1-epoch CPU smoke of il_train.train (loss E, toy solver weights): runs, saves <name> and <name>_zm; X26 rows ==
     il_net.x_of of the record; the parent's epoch-0 selection value == an independent float64 numpy evaluation of the
     PROJECTED loss E on the select set (rtol 1e-5); the unprojected value differs (the projection is in the functional);
     best val == min of the history.
Exit 0 all ok; 1 a failure."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import il_net as IN  # noqa: E402
import il_train as IT  # noqa: E402
import n2v2_names as NM  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402
import nzm  # noqa: E402

S5 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(S5, "nn2_retrain_v2", "code"))
import test_n2v2_lossE as TL  # noqa: E402  (toy solver-weights folder in hq_scheme's format)

FAIL = []
NG = 8
SHA_A, SHA_B = "a" * 64, "b" * 64
W_CASE = {"KHr_64": TL.KH_W, "TGVL_64": TL.TG_W}


def check(name, cond, info=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAIL.append(name)


# ------------------------------------------------------------------------------------------------ toy records
def write_record(d, j, sc, rng, loop, over=None):
    x19 = rng.standard_normal((19, NG, NG, NG)).astype(np.float32)
    x19[0:5] /= np.max(np.abs(x19[0:5]), axis=(1, 2, 3), keepdims=True)          # d / max|d_f|
    sd = 10.0 ** rng.uniform(-8, -5, 5)
    w = np.asarray(W_CASE[sc["case"]])
    nd = float(np.sqrt(np.sum(w * w * sd * sd * np.sum(x19[0:5].astype(np.float64).reshape(5, -1) ** 2, axis=1))))
    raw4 = rng.standard_normal(4)
    arrs = dict(x19=x19, raw4=raw4, raw4_clean=raw4, s=sd * 0.5, sd=sd, su=np.ones(5),
                y_fd_tight=(rng.standard_normal((5, NG, NG, NG)) + 0.3).astype(np.float32),
                y_fd=rng.standard_normal((5, NG, NG, NG)).astype(np.float32))
    if loop:
        arrs.update(d_k=(x19[0:5] * sd[:, None, None, None]).astype(np.float32), c_k=np.zeros((5, NG, NG, NG), np.float32))
        sc = dict(sc, nd=nd * 1.3)                                  # in loop the stored nd is |D| (never checked)
    else:
        sc = dict(sc, nd=nd)
    sc = dict(sc, nu=nd / 1e-3)
    if over:
        sc.update(over(sc))
    arrs["_scalars"] = np.array(json.dumps(sc))
    np.savez_compressed(os.path.join(d, "r_%d.npz" % j), **arrs)


def make_set(root, loop, rng, sha=None, steps=range(10), case_N=(("KHr_64", 80), ("TGVL_64", 65)), done_layout=False):
    """one folder per (case, N): per step a full attempt (k 2, 3) and pieces at dt/2 (depth 0) and dt/4 (depth 1);
    done_layout: stage 2's <flow>_N<NNN>/<solve>/ folder with a DONE.json record list instead of meta.json"""
    n = 0
    for case, N in case_N:
        d = (os.path.join(root, "%s_N%03d" % (case, N), "s00000_a0_p000") if done_layout else
             os.path.join(root, "in" if loop else "out", "x_loop" if loop else "train", case, "N%04d" % N))
        os.makedirs(d, exist_ok=True)
        j = 0
        dt = 0.01
        for st in steps:
            for kind, depth, k in (("full", 0, 2), ("full", 0, 3), ("piece", 0, 2), ("piece", 0, 3), ("piece", 1, 2)):
                h = dt if kind == "full" else dt / 2 ** (depth + 1)
                sc = dict(format=NM.FORMAT, usable=1, phase="in" if loop else "out",
                          split=("train_loop" if loop else "train"), case=case, N=N, third=st % 3, step=st, k=k,
                          v2kind="att" if kind == "full" else "piece", kind_v3=kind, depth=depth, h=h, dt=dt,
                          q_clean=0.5 + 0.03 * k, q_in_clean=0.5, q_gate=0.6 + 0.01 * st)
                if loop:
                    sc.update(net="/x/net", net_weights_sha256=sha, q_phi=sc["q_gate"], rho=0.7, cell={"third": st % 3})
                write_record(d, j, sc, rng, loop)
                j += 1
                n += 1
        if done_layout:                                           # stage-2 solve folder: DONE.json lists the records
            with open(os.path.join(d, "DONE.json"), "w") as fh:
                json.dump(dict(n_records=j, records=["r_%d.npz" % i for i in range(j)]), fh)
        else:
            with open(os.path.join(d, "meta.json"), "w") as fh:
                json.dump(dict(n_records=j), fh)
    return n


def toy_parent(work):
    """a complete toy 23-channel v2.1 net (dil2t_w8, sep) -> extended (il_net.extend)"""
    p = os.path.join(work, "parent")
    net = Mo.build("N2", "dil2t_w8", 23, 5, d=3, seed=5, name="parent")
    Mo.save_net(p, net, dict(complete=True, consts=[[0.1, -0.2, 0.0, 0.3], [1.0, 2.0, 0.5, 1.5]],
                             target_norm={"rule": "dmax", "sigma": [0.7, 1.1, 0.9, 1.3, 0.8]}, q_input="clean",
                             inputs={"preset": "g10p"}))
    return p, IN.extend(p, os.path.join(work, "parent_ext"))


# ------------------------------------------------------------------------------------------------ tests
def t1_extend(work):
    p, r = toy_parent(work)
    e = r["dir"]
    ok, why = IN.check_extended(e, p)
    check("1 extend: W[:,23:26]==0, other arrays equal", ok, why)
    m = Mo.load_manifest(e)
    check("1 manifest cin/macs/params/extra_inputs", m["cin"] == 26 and m["macs_per_point"] == Mo.macs_per_point(
        Mo.layer_spec("dil2t_w8", 26, 5), 3, "sep") and m["params"] == Mo.load_manifest(p)["params"] + 8 * 3 * 9 and
        m["extra_inputs"]["names"] == list(IN.EXTRA_NAMES), "macs %s params %s" % (m["macs_per_point"], m["params"]))
    zm = nzm.load_net(r["dir_zm"], zero_mean=True)
    check("1 stamped _zm loads (nzm)", isinstance(zm, nzm.ZeroMeanNet) and nzm.is_stamped(r["dir_zm"]))
    check("1 parent sha recorded", m["il_extend"]["parent_weights_sha256"] == Mo.load_manifest(p)["weights_sha256"])
    # bit identity, in a fresh subprocess each (activate on / off)
    for act in (1, 0):
        code = ("import sys,numpy as np; sys.path.insert(0,%r); import il_net as I; from ml3d.g7 import models as Mo\n"
                "%s\nn0=Mo.load_net(%r); n1=Mo.load_net(%r); rng=np.random.default_rng(1); ok=True; mx=0.0\n"
                "for N in (8,16):\n  x=rng.standard_normal((23,N,N,N))\n  for s in (0.0,1.0,-37.5):\n"
                "    ex=s+rng.standard_normal((3,N,N,N))\n    y0=n0.infer(x); y1=n1.infer(np.concatenate([x,ex]))\n"
                "    ok&=bool(np.array_equal(y0,y1)); mx=max(mx,float(np.abs(y0-y1).max()))\n"
                "  xb=rng.standard_normal((2,23,N,N,N)).astype(np.float32); eb=rng.standard_normal((2,3,N,N,N)).astype(np.float32)\n"
                "  import jax.numpy as jnp\n"
                "  yb0=np.asarray(Mo.forward([(jnp.asarray(W),jnp.asarray(b)) for W,b in n0.params],jnp.asarray(xb),n0.spec,3,'sep'))\n"
                "  yb1=np.asarray(Mo.forward([(jnp.asarray(W),jnp.asarray(b)) for W,b in n1.params],jnp.asarray(np.concatenate([xb,eb],1)),n1.spec,3,'sep'))\n"
                "  ok&=bool(np.array_equal(yb0,yb1)); mx=max(mx,float(np.abs(yb0-yb1).max()))\n"
                "print('RESULT', ok, mx)\n") % (HERE, "I.activate()" if act else "", p, e)
        out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        line = [x for x in out.stdout.splitlines() if x.startswith("RESULT")]
        if act:
            check("1 extended == parent bit for bit (activate; infer + batched forward)", bool(line) and
                  line[0].split()[1] == "True", line[0] if line else out.stderr[-400:])
        else:
            print("INFO 1 without activate (plain 26-channel conv): %s" % (line[0] if line else out.stderr[-300:]))
    try:
        IN.extend(r["dir_zm"], os.path.join(work, "bad"))
        check("1 extend refuses a marked source", False)
    except ValueError:
        check("1 extend refuses a marked source", True)
    return p, r


def t2_extra():
    check("2 full step", np.array_equal(IN.extra_raw(3, "att", 0.01, 0.01), [3, 0, 0]))
    check("2 piece dt/4", np.array_equal(IN.extra_raw(2, "piece", 0.01, 0.0025), [2, 1, 2]))
    sc = dict(k=4, v2kind="piece", kind_v3="piece", depth=2, dt=0.030676748412588127, h=0.003834593551573516)
    check("2 stored-record piece (KH N25 values, depth 2 -> 3)", np.array_equal(IN.extra_raw_of_scalars(sc), [4, 1, 3]))
    for lab, kw in (("h != dt on a full step", dict(k=2, v2kind="att", dt=0.01, h=0.005)),
                    ("non-integer log2", dict(k=2, v2kind="piece", dt=0.01, h=0.003)),
                    ("depth mismatch", dict(k=2, v2kind="piece", depth=0, dt=0.01, h=0.0025)),
                    ("v2kind vs kind_v3", dict(k=2, v2kind="att", kind_v3="piece", dt=0.01, h=0.01)),
                    ("missing h", dict(k=2, v2kind="att", dt=0.01))):
        try:
            IN.extra_raw_of_scalars(kw)
            check("2 refused: " + lab, False)
        except IN.ExtraRefused:
            check("2 refused: " + lab, True)


def t3_split(work, extra_roots_loop=()):
    rng = np.random.default_rng(0)
    ro, rl = os.path.join(work, "rec_out"), os.path.join(work, "rec_loop")
    n_out = make_set(ro, False, rng)
    n_a = make_set(os.path.join(rl, "A"), True, rng, SHA_A, steps=range(0, 10, 2))
    n_b = make_set(os.path.join(rl, "B"), True, rng, SHA_B, steps=range(1, 12, 2), done_layout=True)
    g = IT.gather([ro], [rl] + list(extra_roots_loop), NM.TARGET_COLUMN, 5, 0, "none")
    check("3 split invariants", not IT.check_split(g["fit"], g["stop"], 5, 0), IT.check_split(g["fit"], g["stop"], 5, 0))
    ks = set((s["il_source"],) + IT.step_key(s) for _f, s in g["stop"])
    check("3 select = every 5th step", all(k[3] % 5 == 0 for k in ks) and len(ks) > 0, sorted(ks)[:4])
    by = {}
    for part, L in (("fit", g["fit"]), ("stop", g["stop"])):
        for _f, s in L:
            by.setdefault(IT.step_key(s), set()).add(part)
    check("3 every pass of a step (full + pieces) in one set", all(len(v) == 1 for v in by.values()))
    pn = g["per_net"]
    check("3 merge keeps each sha", set(pn) >= {"none", SHA_A, SHA_B} and
          sum(v["fit"] + v["stop"] for k, v in pn.items() if k in ("none", SHA_A, SHA_B)) == n_out + n_a + n_b, pn)
    check("3 nothing excluded on the toy", not g["excluded"], g["excluded"])
    # refusals
    bad = os.path.join(work, "rec_bad", "in", "x", "KHr_64", "N0080")
    os.makedirs(bad, exist_ok=True)
    shutil.copy(os.path.join(rl, "A", "in", "x_loop", "KHr_64", "N0080", "r_0.npz"), os.path.join(bad, "r_0.npz"))
    with open(os.path.join(bad, "meta.json"), "w") as fh:
        json.dump(dict(n_records=1), fh)
    try:
        IT.gather([os.path.join(work, "rec_bad")], [], NM.TARGET_COLUMN)
        check("3 refused: a sha under the out-of-loop root", False)
    except SystemExit:
        check("3 refused: a sha under the out-of-loop root", True)
    try:
        IT.gather([], [ro], NM.TARGET_COLUMN)
        check("3 refused: no sha under an in-loop root", False)
    except SystemExit:
        check("3 refused: no sha under an in-loop root", True)
    bd = os.path.join(work, "rec_done_bad", "KHr_64_N080", "s00001_a0_p000")
    os.makedirs(bd, exist_ok=True)
    shutil.copy(os.path.join(rl, "B", "KHr_64_N080", "s00000_a0_p000", "r_0.npz"), os.path.join(bd, "r_0.npz"))
    with open(os.path.join(bd, "DONE.json"), "w") as fh:
        json.dump(dict(n_records=2, records=["r_0.npz", "r_1.npz"]), fh)
    try:
        IT.gather([], [os.path.join(work, "rec_done_bad")], NM.TARGET_COLUMN)
        check("3 refused: DONE.json list != the folder's records", False)
    except SystemExit:
        check("3 refused: DONE.json list != the folder's records", True)
    return ro, rl, g


def t3b_round1(work):
    """the round-1 filter on stored out-of-loop records: floor pre-test and member q_phi caps; per-cell drop counts;
    floors == rhem3.PRESETS['g10p']; in-loop records never filtered by it"""
    from integrators.scheme import rhem3 as R3
    pg = R3.PRESETS["g10p"]
    check("3b floors == rhem3 g10p newton_tol / piece_floor", IT.R1_FLOOR["full"] == float(pg["newton_tol"]) and
          IT.R1_FLOOR["piece"] == float(pg["piece_floor"]), (pg["newton_tol"], pg["piece_floor"]))
    rng = np.random.default_rng(7)
    root = os.path.join(work, "rec_r1")
    d = os.path.join(root, "out", "train", "KHr_64", "N0080")
    os.makedirs(d)
    base = dict(format=NM.FORMAT, usable=1, phase="out", split="train", case="KHr_64", N=80, third=1, step=3, q_in_clean=0.5)
    full = dict(base, k=2, v2kind="att", kind_v3="full", depth=0, h=0.01, dt=0.01)
    pc = dict(base, k=4, v2kind="piece", kind_v3="piece", depth=0, h=0.005, dt=0.01)
    cases = [(full, 0.6, None, ""), (full, 2.5, None, ""), (full, 2.6, None, "q_phi cap"), (full, 0.2, None, "q_phi cap"),
             (pc, 1.1, None, ""), (pc, 1.2, None, "q_phi cap"),
             (full, 0.6, 2.99e-10, "floor pre-test"), (pc, 0.6, 2.9e-10, "floor pre-test"), (pc, 0.6, 3.1e-10, ""),
             (dict(pc, h=0.000625, depth=3), 0.6, None, "")]                  # the dt/16 piece is kept
    for j, (sc, q, ratio, _w) in enumerate(cases):
        write_record(d, j, dict(sc, q_clean=q), rng, False,
                     over=(lambda s_, r_=ratio: dict(nu=s_["nd"] / r_)) if ratio else None)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(dict(n_records=len(cases)), fh)
    got = [IT.round1_drop(sc) for _f, sc in IT.list_dir_records(root)]
    check("3b round1 drop reasons", got == [w for *_x, w in cases], got)
    g = IT.gather([root], [], NM.TARGET_COLUMN, 5, 0, "round1")
    nd_ = sum(1 for *_x, w in cases if w)
    tot = sum(sum(v.values()) for v in g["dropped_per_cell"].values())
    check("3b per-cell drop counts sum to the drops", tot == nd_ and
          sum(v for k, v in g["excluded"].items() if "round1" in k) == nd_, g["dropped_per_cell"])
    check("3b cell labels", set(g["dropped_per_cell"]) == {"KHr_64|full|dt|k2|third1", "KHr_64|piece|dt/2|k>=4|third1"},
          sorted(g["dropped_per_cell"]))
    check("3b relative pre-test reported as not applied", "e_ref" in (g["round1_relative_pretest"] or ""))
    g0 = IT.gather([root], [], NM.TARGET_COLUMN, 5, 0, "none")
    check("3b filter none keeps all", len(g0["fit"]) + len(g0["stop"]) == len(cases))


def t5_stages(work, parent_ext, ro, rl):
    """stage 4a / 4b: one fit of E epochs; 4a = stop_after (snapshot of the best of epochs 0..s), 4b = resume to E;
    4b == an uninterrupted E-epoch fit (history + weights, CPU bitwise); a requeued 4a runs no extra epoch"""
    E, SA = 3, 0
    base = dict(parent_sha=parent_ext["weights_sha256"])
    os.environ["IL_STATE_DIR"] = os.path.join(work, "st_ref")
    os.environ["IL_MODEL_DIR"] = os.path.join(work, "ref_model")
    mr = IT.train([ro], [rl], parent_ext["dir"], os.path.join(work, "s4"), "fit", E, 1e-4, **base)
    os.environ["IL_STATE_DIR"] = os.path.join(work, "st")
    os.environ["IL_MODEL_DIR"] = os.path.join(work, "s4a", "model")
    ma = IT.train([ro], [rl], parent_ext["dir"], os.path.join(work, "s4"), "fit", E, 1e-4, stop_after=SA, snapshot=True,
                  **base)
    check("4a: snapshot model saved, complete, stamped", ma is not None and ma["complete"] is True and
          nzm.is_stamped(os.path.join(work, "s4a", "model_zm")) and ma["il_stage"]["epochs_run"] == SA + 1,
          ma and ma.get("il_stage"))
    check("4a: best == min of its epochs", ma["best_val"] == min(h[2] for h in ma["history"]) and
          len(ma["history"]) == SA + 1)
    shutil.rmtree(os.path.join(work, "s4a"))                     # requeue of 4a after the epochs, before the model
    ma2 = IT.train([ro], [rl], parent_ext["dir"], os.path.join(work, "s4"), "fit", E, 1e-4, stop_after=SA,
                   snapshot=True, **base)
    check("4a requeued: no extra epoch, same model", ma2["weights_sha256"] == ma["weights_sha256"] and
          IT._next_ep(os.path.join(work, "st", "fit_state.pkl")) == SA + 1)
    os.environ["IL_MODEL_DIR"] = os.path.join(work, "s4b", "model")
    mb = IT.train([ro], [rl], parent_ext["dir"], os.path.join(work, "s4"), "fit", E, 1e-4, **base)
    check("4b: resumed to E epochs == the uninterrupted fit (history, best, weights)",
          [tuple(h) for h in mb["history"]] == [tuple(h) for h in mr["history"]] and mb["best_val"] == mr["best_val"]
          and all(np.array_equal(a, b) for (a, _), (b, _) in zip(Mo.load_params(os.path.join(work, "s4b", "model")),
                                                                  Mo.load_params(os.path.join(work, "ref_model")))),
          (mb["history"], mr["history"]))
    for k in ("IL_STATE_DIR", "IL_MODEL_DIR"):
        del os.environ[k]


def t4_smoke(work, parent_ext, ro, rl):
    import jax.numpy as jnp
    pins = TL.weights_dir(os.path.join(work, "sw"), {"KHr_64": TL.KH_W, "TGVL_64": TL.TG_W})
    os.environ.update(N2V2_SOLVER_WEIGHTS=os.path.join(work, "sw"), N2V2_SOLVER_WEIGHTS_SHA256=pins)
    out = os.path.join(work, "train_out")
    m = IT.train([ro], [rl], parent_ext["dir"], out, "il1", 1, 1e-4, parent_sha=parent_ext["weights_sha256"])
    d = os.path.join(out, "models", "il1")
    check("4 smoke: saved model + _zm", m is not None and m.get("complete") is True and nzm.is_stamped(d + "_zm"))
    check("4 manifest: per-net counts + fitted extra inputs", set(m["data"]["per_net"]) >= {"none", SHA_A, SHA_B} and
          m["extra_inputs"]["standardise"].startswith("mean"), m["extra_inputs"]["mu"])
    shutil.rmtree(d + "_zm")                                      # resume after a kill between save and stamp
    os.makedirs(d + "_zm")
    m2 = IT.train([ro], [rl], parent_ext["dir"], out, "il1", 1, 1e-4, parent_sha=parent_ext["weights_sha256"])
    check("4 rerun of a complete model: no retrain, partial _zm redone", m2["weights_sha256"] == m["weights_sha256"] and
          nzm.is_stamped(d + "_zm"))
    check("4 best val == min of history", abs(m["best_val"] - min(h[2] for h in m["history"])) <= 1e-12 * abs(m["best_val"]))
    mm = os.path.join(out, "_memmap", "il1")
    with open(os.path.join(mm, "stop.json")) as fh:
        meta = json.load(fh)
    check("4 memmap ids carry each row's sha", all(i.rsplit("|", 1)[1] in ("none", SHA_A, SHA_B) for i in meta["ids"]))
    # independent selection value of the PARENT (projected loss E), float64 numpy
    g = IT.gather([ro], [rl], NM.TARGET_COLUMN, 5, 0, "none")
    pm = Mo.load_manifest(parent_ext["dir"])
    c4 = (np.asarray(pm["consts"][0]), np.asarray(pm["consts"][1]))
    ex = m["extra_inputs"]
    sig = np.asarray(pm["target_norm"]["sigma"])
    IN.activate()
    net = Mo.load_net(parent_ext["dir"])
    X, _Y, _w = IT.open_memmap(mm, "stop", meta)
    wq = np.array([IT.TR.weight_of(s) for _f, s in g["fit"]])
    wm = float(np.mean(wq))
    tot = totu = 0.0
    nel = 0
    same = True
    for i, (f, s) in enumerate(g["stop"]):
        with np.load(f) as z:
            x = IN.x_of(z, s, c4, "clean", ex)
            same &= bool(np.array_equal(x, X[i]))
            y = np.asarray(z[NM.TARGET_COLUMN], np.float64) / sig[:, None, None, None]
            kap, _, _ = IT.TR.loss_weights_of(s, z["x19"], z["sd"], W_CASE[s["case"]], sig)
        p = np.asarray(net.infer(x), np.float64)
        p = np.asarray(p, np.float32).astype(np.float64)
        pp = p - p.mean(axis=(1, 2, 3), keepdims=True)
        ww = IT.TR.weight_of(s) / wm * kap
        tot += float(np.sum(ww[:, None, None, None] * (pp - y.astype(np.float32).astype(np.float64)) ** 2))
        totu += float(np.sum(ww[:, None, None, None] * (p - y.astype(np.float32).astype(np.float64)) ** 2))
        nel += y.size
    check("4 X26 rows == il_net.x_of(record)", same)
    ind, indu = tot / nel, totu / nel
    pv0 = m["parent_val_epoch0"]
    check("4 parent epoch-0 selection == independent projected loss E", abs(pv0 - ind) <= 1e-5 * abs(ind),
          "%.9e vs %.9e (unprojected %.9e)" % (pv0, ind, indu))
    check("4 the projection is in the functional (unprojected differs)", abs(indu - ind) > 1e-3 * abs(ind))
    del jnp


def main(work):
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    _p, r = t1_extend(work)
    t2_extra()
    fx = []
    try:
        import il_fixture                                        # the lead's record contract (when published)
        fr = os.path.join(work, "fixture")
        il_fixture.make_records(fr)
        fx = [fr]
        print("INFO il_fixture.make_records -> %s" % fr)
    except ImportError:
        print("INFO il_fixture not importable: synthetic n2d3-format records only")
    ro, rl, _g = t3_split(work, fx)
    t3b_round1(work)
    t4_smoke(work, r, ro, rl)
    t5_stages(work, r, ro, rl)
    print("== %s (%d failures: %s)" % ("ALL OK" if not FAIL else "FAILED", len(FAIL), FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.getcwd(), "_test_il_train")))
