"""test_t2.py -- Test 2 checks against the REAL modules (one process at a time; 16^3 synthetic fields, a few MB).
Run: python test_t2.py   (the training / scoring steps run as child processes, one after the other)
(1) loss E: (1/5N) sum_f W_f sum_i (y - y_hat)^2 == (w_q/wm) |e - c|_S^2 / |d_k|_S^2, and kappa_f == n2v2_train.loss_weights_of
(2) Scaled target, split rule, band membership, first-pick filter
(3) the raw-then-standardise channels (prep + il_train.X26) == v2_unroll.pass_inputs with the network's meta, bit for bit
(4) end to end on synthetic arm-A-like records: plan -> write_case (the prep body, with a synthetic kappa field) ->
    t2_train arm W (warm from a stamped synthetic parent, pinned shas) and arm F (fresh), 2 epochs each -> the kept net
    is the LAST epoch's state -> t2_eval (Test 1 consistency join) -> t2_report; r_P of one record == the run time's
    v2_unroll.correction code path; a broken Test 1 table makes t2_eval STOP (rc 7); a missing Test 1 row stops plan"""
import csv
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import t2_core as C  # noqa: E402
import t2_prep as P  # noqa: E402

S5 = C.S5
for _d in (os.path.join(S5, "nn2_inloop1", "round2"), os.path.join(S5, "v2_trainer_20261122")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import il_train2 as I2  # noqa: E402

IT, IN, TR, Mo = I2.IT, I2.IN, I2.TR, I2.Mo
FAIL = []
N = 16
PY = sys.executable


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    if not ok:
        FAIL.append(name)


rng = np.random.default_rng(1)

# ------------------------------------------------------------------------------------------------ (1) loss E
w = rng.uniform(0.5, 2.0, 5)
sig = rng.uniform(0.05, 0.3, 5)
d = rng.standard_normal((5, N, N, N)) * rng.uniform(0.1, 3.0, (5, 1, 1, 1))
e = 0.4 * rng.standard_normal((5, N, N, N))
c = 0.3 * rng.standard_normal((5, N, N, N))
sd = np.max(np.abs(d), axis=(1, 2, 3))
nd = C.nrm(d, w.reshape(5, 1, 1, 1))
kap = C.kappa_e(w, sig, sd, nd, N ** 3)
y, yh = e / (sig * sd)[:, None, None, None], c / (sig * sd)[:, None, None, None]
lhs = np.sum(kap[:, None] * ((y - yh) ** 2).reshape(5, -1)) / (5.0 * N ** 3)
rhs = C.nrm(e - c, w.reshape(5, 1, 1, 1)) ** 2 / nd ** 2
check("loss E identity (1/5N) sum W (y - yhat)^2 == |e - c|_S^2 / |d|_S^2", abs(lhs / rhs - 1) < 1e-12)
k2, nd2, _ = TR.loss_weights_of({"phase": "in"}, (d / sd[:, None, None, None]).astype(np.float64), sd, w, sig)
check("kappa_f == n2v2_train.loss_weights_of", np.max(np.abs(k2 / kap - 1)) < 1e-12 and abs(nd2 / nd - 1) < 1e-12)
S_ = dict(q_k=np.array([0.3, 0.005, 2.0]), w=np.tile(w, (3, 1)), sd=np.tile(sd, (3, 1)), nd=np.full(3, nd),
          ncell=np.full(3, float(N ** 3)))
Wm, wm = C.loss_weights(S_, sig)
check("w_q = min(1, max(q, 1e-2)), wm = mean", abs(wm - (0.3 + 0.01 + 1.0) / 3) < 1e-15 and
      abs(Wm[1, 0] / kap[0] - 0.01 / wm) < 1e-12)

# ------------------------------------------------------------------------------------------------ (2) small pieces
t = rng.standard_normal((3, 5, 4, 4, 4))
Y = C.Scaled(t, 1.0 / sig)
check("Scaled: rows and batches = t / sigma (float32)", np.allclose(Y[1], (t[1] / sig[:, None, None, None]).astype(np.float32))
      and Y[[0, 2]].shape == (2, 5, 4, 4, 4) and Y[[0, 2]].dtype == np.float32)
check("split: n % 5 == 0 held", [C.split_of(n) for n in (0, 4, 5, 11, 15)] == ["held", "fit", "held", "fit", "held"])
check("bands", C.in_band(0.6, "0.6-1") and not C.in_band(1.0, "0.6-1") and C.in_band(0.65, "0.6-0.8")
      and C.in_band(0.5, "all") and not C.in_band(0.5, "0.6-1"))

# ------------------------------------------------------------------------------------------------ (3) channels
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import v2_unroll as U  # noqa: E402
from ml3d.fields3d import Fields, synthetic_state  # noqa: E402

FL = Fields.from_constants(1.4, 1.0, lambda T: 0.02 * T ** 2.5, (2 * np.pi / N,) * 3)
u = synthetic_state(N, seed=3, gamma=1.4)
dp_ = 1e-3 * rng.standard_normal((5, N, N, N))
un = u - 1e-2 * rng.standard_normal((5, N, N, N))
meta = dict(consts=[[-2.1, 1.3, 0.3, -0.19], [0.18, 0.17, 0.15, 0.11]], target_norm=dict(sigma=sig.tolist()),
            extra_inputs=dict(mu=[3.8, 0.75, 1.07], sd=[1.93, 0.43, 0.78]))
args = (jnp.asarray(d * 1e-3), jnp.asarray(dp_), jnp.asarray(u), jnp.asarray(un), FL.kappa(jnp.asarray(u)), 1.4, 1e-2,
        FL.dx, 0.63, 3, 1e-2)
ch_raw, s_raw, c4, e3 = (np.asarray(x) for x in U.pass_inputs(C.RAW_META, *args))
ch_net, s_net, _, _ = (np.asarray(x) for x in U.pass_inputs(meta, *args))
Cst = C.standardise(c4[None], e3[None], meta["consts"], meta["extra_inputs"])
x26 = IT.X26(ch_raw[None, 0:19].astype(np.float32), Cst)[0]
check("raw channels + standardise (X26) == pass_inputs(meta) cast float32, bit for bit",
      np.array_equal(x26, ch_net.astype(np.float32)))
check("s (sigma 1) == max|d|, s(meta) == sigma max|d|", np.allclose(s_raw, sd * 1e-3, rtol=0, atol=0) and
      np.allclose(s_net, sig * sd * 1e-3, rtol=1e-15))


# ------------------------------------------------------------------------------------------------ (4) end to end
def write_npz(p, **a):
    np.savez(p, **a)


def build_data(root):
    """2 cases x 6 steps (n 5, 6, 7, 10, 11, 12), first pick k = 2 + a later random pick; record_index, sel, Test 1"""
    os.makedirs(os.path.join(root, "steps"))
    os.makedirs(os.path.join(root, "recs"))
    idx, sel, t1 = [], [], []
    wv = rng.uniform(0.5, 2.0, 5)
    h = 1e-2
    for case_ in ("CA_16", "CB_16"):
        for n in (5, 6, 7, 10, 11, 12):
            uu = synthetic_state(N, seed=n + (0 if case_ == "CA_16" else 50), gamma=1.4)
            us = uu + 1e-3 * rng.standard_normal((5, N, N, N))
            sf = "steps/%s_N0100_s%05d.npz" % (case_, n)
            write_npz(os.path.join(root, sf), S_u=uu - 1e-2 * rng.standard_normal((5, N, N, N)), ustar=us, w=wv.reshape(5, 1, 1, 1),
                      h=np.float64(h), dt=np.float64(h))
            for k, pk in ((2, "first"), (4, "random")):
                ui = us - 2e-4 * rng.standard_normal((5, N, N, N))
                dd = 0.6 * (us - ui) + 1e-5 * rng.standard_normal((5, N, N, N))
                dpp = -1.3 * dd + 1e-5 * rng.standard_normal((5, N, N, N))
                Dpp = dpp * 1.01
                rf = "recs/%s_N0100_s%05d_k%02d.npz" % (case_, n, k)
                write_npz(os.path.join(root, rf), u=ui, d_tight=dd, d_dep=dd, d_prev=dpp, D_prev=Dpp)
                kp = FL.kappa(jnp.asarray(ui))
                cc = np.asarray(U.raw_consts_j(h, jnp.max(kp), U.axis_speeds_j(jnp.asarray(ui), 1.4), FL.dx, 0.5))
                qphi = float(C.nrm(dd, wv.reshape(5, 1, 1, 1)) / C.nrm(Dpp, wv.reshape(5, 1, 1, 1)))
                rid = "%s|100|%d|%d|netoff|0" % (case_, n, k)
                idx.append(dict(rid=rid, case=case_, rung=100, n=n, k=k, q_phi=qphi, step_file=sf, rec_file=rf,
                                ch19=cc[0], ch20=cc[1], ch21=cc[2], ch22=cc[3], ch23=float(k), ch24=0.0, ch25=0.0))
                sel.append(dict(case=case_, rung=100, n=n, k=k, pick=pk))
                ee = us - ui - dd
                o = P.C.TG.quantities(ee, dd, dpp, wv.reshape(5, 1, 1, 1))
                t1.append(dict(case=case_, N=100, step=n, k=k, first_gate_open=str(pk == "first"), r_1=o["r_1"],
                               r_10=o["r_10"], r_AA=o["r_AA"], r_AA5=o["r_AA5"],
                               r_lin=(0.05 if n % 5 == 0 else math.nan), r_lin_band=(0.05 if n % 5 == 0 else math.nan),
                               qhat=o["qhat"], norm_e=o["norm_e"]))
    C.write_csv(os.path.join(root, "record_index.csv"), idx)
    C.write_csv(os.path.join(root, "sel.csv"), sel)
    C.write_csv(os.path.join(root, "test1_records.csv"), t1)
    return wv


def parent(root, wv):
    """a stamped synthetic present network (cin 26, its own meta) -> (dir, sha, zm sha)"""
    import nzm
    spec = Mo.layer_spec("dil2t_w8", 26, 5)
    Pp = Mo.init_params(spec, 3, 7, "sep")
    Pp[-1] = (Pp[-1][0] * np.float32(40.0), Pp[-1][1] * np.float32(40.0))   # |c| ~ |e|: a sharp r comparison
    net = Mo.Net(spec, Pp, dict(kind="N2", arch="dil2t_w8", cin=26, cout=5, d=3, kernel=3, form="sep",
                                macs_per_point=Mo.macs_per_point(spec, 3, "sep")), 3, "sep")
    d_ = os.path.join(root, "champ", "model")
    Mo.save_net(d_, net, dict(consts=meta["consts"], target_norm=dict(rule="dmax", sigma=sig.tolist()),
                              extra_inputs=IN.extra_spec([2.0, 0.0, 0.0], [1.0, 1.0, 1.0]), complete=True))
    nzm.stamp_dir(d_, d_ + "_zm")
    return d_, Mo.load_manifest(d_)["weights_sha256"], Mo.load_manifest(d_ + "_zm")["weights_sha256"]


def child(args, log):
    with open(log, "a") as fh:
        return subprocess.call([PY, "-B"] + args, stdout=fh, stderr=subprocess.STDOUT,
                               env=dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1"))


tmp = tempfile.mkdtemp(prefix="t2test_")
try:
    data, run = os.path.join(tmp, "data"), os.path.join(tmp, "run")
    os.makedirs(data)
    wv = build_data(data)
    pdir, psha, pzsha = parent(tmp, wv)
    rc = P.main(["plan", "--run", run, "--data", data, "--sel", os.path.join(data, "sel.csv"), "--test1",
                 os.path.join(data, "test1_records.csv")])
    pl = json.load(open(os.path.join(run, "plan.json")))
    check("plan: first picks only, split by n %% 5 (fit 8, held 4): %s" % pl["n"], rc == 0 and pl["n"] == dict(fit=8, held=4))
    rows = C.read_csv(os.path.join(run, "index.csv"))
    for case_ in ("CA_16", "CB_16"):
        rc, n = P.write_case(run, data, case_, [r for r in rows if r["case"] == case_], wv, FL.kappa, 1.4, FL.dx)
        check("write_case %s: checks pass (w, ch19..21 = stored raw constants, ch23, ch25), %d rows" % (case_, n),
              rc == 0 and n == 6)
    S = C.load_scalars(run)
    check("prep q_in = q_gate (net-off: rhem3.g7_q_in uncapped secant)", np.allclose(S["fit"][1]["q_in"], S["fit"][1]["qg"]))
    # a wrong kappa field must be caught by the ch20 check
    bad_run = os.path.join(tmp, "bad")
    os.makedirs(bad_run)
    for f in ("index.csv",):
        shutil.copy(os.path.join(run, f), bad_run)
    for sp in ("fit", "held"):
        for nm, chn, dt_ in (("x19", 19, np.float32), ("t", 5, np.float64)):
            np.lib.format.open_memmap(os.path.join(bad_run, "%s_%s.npy" % (nm, sp)), mode="w+", dtype=dt_,
                                      shape=(pl["n"][sp], chn, N, N, N)).flush()
    rc, _ = P.write_case(bad_run, data, "CA_16", [r for r in rows if r["case"] == "CA_16"], wv,
                         lambda uu: 2.0 * FL.kappa(uu), 1.4, FL.dx)
    check("write_case STOPs (rc 6) on a wrong kappa field (ch20 check)", rc == 6)
    lg = os.path.join(tmp, "children.log")
    rcW = child([os.path.join(CODE, "t2_train.py"), "--run", run, "--arm", "W", "--seed", "0", "--epochs", "2",
                 "--parent", pdir, "--parent-sha", psha, "--parent-zm-sha", pzsha], lg)
    rcF = child([os.path.join(CODE, "t2_train.py"), "--run", run, "--arm", "F", "--seed", "1", "--epochs", "2"], lg)
    check("t2_train W (warm, pinned) and F (fresh) finish rc 0 (%s, %s)" % (rcW, rcF), rcW == 0 and rcF == 0)
    if rcW == 0:
        St = pickle.load(open(os.path.join(run, "train", "W_s0", "fit_state.pkl"), "rb"))
        Pk = Mo.load_params(os.path.join(run, "nets", "W_s0"))
        flat = [a for Wb in Pk for a in Wb]
        check("kept net = the LAST epoch's fit state (next_ep 2)", int(St["next_ep"]) == 2 and
              all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(flat, St["P"])))
        pv = json.load(open(os.path.join(run, "train", "W_s0", "provenance.json")))
        check("provenance: lr 2e-4, batch 32, wd 1e-6, band 8:64, patience > epochs", pv["lr"] == 2e-4 and pv["batch"] == 32
              and pv["weight_decay"] == 1e-6 and pv["band"]["k0"] == 8 and pv["band"]["lam"] == 64.0 and pv["patience"] == 3)
        mW = Mo.load_manifest(os.path.join(run, "nets", "W_s0"))
        check("W keeps the parent's normalisation", mW["consts"] == meta["consts"] and
              mW["target_norm"]["sigma"] == sig.tolist())
    rcE = child([os.path.join(CODE, "t2_eval.py"), "--run", run, "--test1", os.path.join(data, "test1_records.csv"),
                 "--net", "P=" + pdir, "--net", "W_s0=" + os.path.join(run, "nets", "W_s0"),
                 "--net", "F_s1=" + os.path.join(run, "nets", "F_s1")], lg)
    check("t2_eval rc 0 with Test 1 consistency (|e|_S, qhat) passing", rcE == 0)
    if rcE == 0:
        R = C.read_csv(os.path.join(run, "t2_records.csv"))
        r0 = [r for r in R if r["split"] == "held"][0]
        sc = np.load(os.path.join(data, "steps", os.path.basename([x for x in rows if x["rid"] == r0["rid"]][0]["step_file"])))
        rec = [x for x in rows if x["rid"] == r0["rid"]][0]
        z = np.load(os.path.join(data, rec["rec_file"]))
        IN.activate()
        net = Mo.load_net(pdir)
        mP = Mo.load_manifest(pdir)
        qg = C.nrm(z["d_tight"], wv.reshape(5, 1, 1, 1)) / C.nrm(z["D_prev"], wv.reshape(5, 1, 1, 1))
        cP, _ = U.correction([(jnp.asarray(a), jnp.asarray(b)) for a, b in net.params], net.spec, mP, jnp.asarray(z["d_tight"]),
                             jnp.asarray(z["d_prev"]), jnp.asarray(z["u"]), jnp.asarray(sc["S_u"]),
                             FL.kappa(jnp.asarray(z["u"])), 1.4, 1e-2, FL.dx, U.g7_q_in(2, 1.0, qg, False), 2, 1e-2)
        ee = sc["ustar"] - z["u"] - z["d_tight"]
        rP = C.nrm(ee - np.asarray(cP), wv.reshape(5, 1, 1, 1)) / C.nrm(ee, wv.reshape(5, 1, 1, 1))
        check("r_P of one record == the run time's v2_unroll.correction (%.9g vs %.9g)" % (float(r0["r_P"]), rP),
              abs(float(r0["r_P"]) / rP - 1) < 1e-6 and abs(rP - 1.0) > 0.05)
        check("rho = r qhat, sav = ln(1/r)/ln(1/qhat)", abs(float(r0["rho_P"]) - float(r0["r_P"]) * float(r0["qhat"])) < 1e-9
              and abs(float(r0["sav_P"]) - math.log(1 / float(r0["r_P"])) / math.log(1 / float(r0["qhat"]))) < 1e-6)
        rcR = child([os.path.join(CODE, "t2_report.py"), "--run", run], lg)
        rd = C.read_csv(os.path.join(run, "t2_reading.csv")) if rcR == 0 else []
        check("t2_report: by-band table and one reading row per network (%s)" % [x["net"] for x in rd],
              rcR == 0 and sorted(x["net"] for x in rd) == ["F_s1", "P", "W_s0"]
              and os.path.exists(os.path.join(run, "TEST2_REPORT.md")))
        # a Test 1 table that disagrees with Test 2's |e|_S must stop the scoring
        t1b = C.read_csv(os.path.join(data, "test1_records.csv"))
        t1b[0]["norm_e"] = str(float(t1b[0]["norm_e"]) * 1.001)
        C.write_csv(os.path.join(tmp, "t1_bad.csv"), t1b)
        rcB = child([os.path.join(CODE, "t2_eval.py"), "--run", run, "--test1", os.path.join(tmp, "t1_bad.csv"),
                     "--net", "P=" + pdir], lg)
        check("t2_eval STOPs (rc 7) when Test 1's |e|_S disagrees", rcB == 7)
    # plan refuses a record that Test 1 does not have
    t1m = [r for r in C.read_csv(os.path.join(data, "test1_records.csv"))][1:]
    C.write_csv(os.path.join(tmp, "t1_missing.csv"), t1m)
    try:
        P.main(["plan", "--run", os.path.join(tmp, "run2"), "--data", data, "--sel", os.path.join(data, "sel.csv"),
                "--test1", os.path.join(tmp, "t1_missing.csv")])
        ok = False
    except SystemExit as ex:
        ok = "STOP" in str(ex)
    check("plan STOPs when a record has no Test 1 row", ok)
    # the reading
    rows_ = [dict(net="x", split="held", band="0.6-1", case="all", n_records=10, r_net_median=0.1, r_AA_median=0.2,
                  r_lin_median=0.05, r_zm_floor_median=0.01, frac_net_lt_AA=0.9),
             dict(net="x", split="fit", band="0.6-1", case="all", n_records=40, r_net_median=0.05)]
    g = C.reading(rows_, "x")
    check("reading: pass when median r_net <= r_AA; gap = held / fit; flag above 1.25",
          g["passes_bar"] and not g["at_linear_ceiling"] and abs(g["gap_held_over_fit"] - 2.0) < 1e-12 and g["gap_flag"])
    if FAIL:
        print(open(lg).read()[-4000:] if os.path.exists(lg) else "")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not FAIL else "FAILED: %s" % FAIL)
sys.exit(1 if FAIL else 0)
