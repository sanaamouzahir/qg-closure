"""test_j4_nn.py -- laptop tests of NN-OOL (j4_nn.py) on the REAL modules (j4_sf, j4_cf, j4_data, j4_common) and the
synthetic night of test_j4_sf.make_night (five FIT cases, the two held-out cases, D1's two cases in D1's layout, the
merged index, J4a's A-L1 made by j4_cf's own fit).  Tiny, CPU only; jax (x64, CPU) only from test (3) on.
 (1) data and gate (b): j4_sf's held-out guard and counts; the cache holds only fit steps of the seven fit cases, every
     feature float32-exact; the linear layer in closed form from the cache on A-L1's records == J4a's A-L1 (<= 1e-12)
     and on all R-1 records == S-fit's own R-1 (j4_sf.fit_step on the same night, <= 1e-12); the cache's loss weights
     reproduce j4_cf.fit_chunk's normal equations
 (2) gate failures stop before any training: a count != EXPECTED -> exit 5; J4a's A-L1 changed by 1e-9 -> exit 5
     (nn_gate_FAILED.json, no train/ entry); the disk cap -> exit 2; the output-folder guard
 (3) the whole job (smoke lengths) end to end: gate (c) path check (device path == j4_cf.apply_direct, 1e-12); the
     trainings; NS at step 0 == R-1 on every eval record (1e-12); the network's r and r per field == an independent
     numpy forward; A-L1 here == J4a's rec csv; A10 rows against A-L1 and R-1 for every model on the held-out cases and
     the V steps of D1's cases; per-field tables; DONE
 (4) checkpoint / resume: a training stopped by the signal flag and resumed == the same training uninterrupted (bitwise)
 (6) L_log: the loss of the LP / LS arms on a tiny synthetic batch (8 records, every cell sampled) == j4_model.loss_of
     ('log', delta 0.02) on j4_model.r2_of, the J4b trainings' own code (1e-12), for both arms; the training records
     loss 'log' in DONE.json
 (5) the slurm: one L40S on mit_normal_gpu, <= 4 h, requeue, USR1, the 14-node exclude list, none of the forbidden
     names, output only NIGHT/$NN_SUB (default nn_ool), the unit-test line holds this file
 (7) the output sub-folder (1 Dec ~21:30): env NN_SUB picks NIGHT/<NN_SUB> in j4_nn.py (job_dir, out_guard) and in the
     slurm; a name that is not one plain folder is refused (exit 2) on both sides; the slurm's fresh-output guard, run
     verbatim in bash, refuses an existing non-empty folder that is not this job's (exit 2, nothing written), accepts a
     new or empty folder (writes done/JOB_ID) and the same job's requeue
     (NN_SUB is cleared for tests (1)-(6), so the slurm's exported NN_SUB does not move their folders)
 (8) the batch is gathered OUTSIDE the compiled step (2 Dec 2026; job 31272221 ran out of GPU memory on its first step,
     XLA asking for one full float32 copy of the cache inside jit_step_fn, FROM_LANE_087): on a toy cache of 37 records
     the lowered step's inputs (args_info) and its jaxpr's input variables have no array with leading size 37, and
     train_one passes batch_of(dev, idx), not dev["X"]; 2 training steps on the toy cache, all four arms, give the same
     losses and parameters as the old step (cache passed in, DX[idx] inside the jit), bitwise
    python -B test_j4_nn.py"""
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_nn as NN  # noqa: E402
import test_j4_sf as TSF  # noqa: E402
import numpy as np  # noqa: E402

SF, CF, JD, JC = NN.SF, NN.CF, NN.JD, NN.JC
assert "jax" not in sys.modules, "j4_nn imported jax at import"


def ns(night, **kw):
    d = dict(night=night, cf=None, cf2=None, workers=0, steps=0, max_eval=0, smoke=True, max_records=0, specs=None)
    d.update(kw)
    return types.SimpleNamespace(**d)


def tree_of(d):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else []


# ------------------------------------------------------------------------------------------------ (1)
def test_gate(root):
    night, data, specs, cfj = TSF.make_night(root)
    exp = TSF.synth_expected()
    a = ns(night)
    recs, sp, fitr, seeds, info = NN.universe_and_fit(a, exp)
    a.specs = sp
    assert len(fitr) == 112 and info["counts"]["al1_total"] == 80 and info["held_out_guard"]["n_problems"] == 0
    assert all(r["set"] == "fit" and r["step"] % 5 and r["case"] in SF.FIT7 and r["sp"] == "fit" for r in fitr)
    assert not {r["case"] for r in fitr} & set(JC.HSET)
    cache = NN.build_cache(a, fitr, sp, seeds)
    assert cache["X"].dtype == np.float32 and cache["X"].shape == (112, 1000, 70) and cache["T"].dtype == np.float64
    H = NN.job_dir(a)
    os.makedirs(os.path.join(H, "W"))
    os.makedirs(os.path.join(H, "done"))
    # S-fit's own R-1 on the same night (the reference for R-1 here)
    for s in ("done", "W", "log"):
        os.makedirs(os.path.join(night, "sfit", s), exist_ok=True)
    assert SF.fit_step(TSF.ns(night), expected=exp) == 0
    rc, Wj, Wr = NN.gate_step(a, H, cache, recs)
    g = json.load(open(os.path.join(H, "done", "nn_gate.json")))
    assert rc == 0 and g["ok"] and g["max_rel_dev"] <= 1e-12 and g["n_records"] == g["n_records_j4a"] == 80, g
    assert g["r1_vs_sfit"]["max_rel_dev"] <= 1e-12, g["r1_vs_sfit"]
    # the weights om reproduce j4_cf.fit_chunk's accumulators (the A-L1 task) record by record
    CF._init(sp, None, {}, seeds, [SF.task_of("x", CF._fit(), "")], None)
    acc = CF.fit_chunk([r for r in fitr if CF._fit()(r)])[0]["x"]
    sel = [i for i, r in enumerate(cache["recs"]) if CF._fit()(r)]
    Af = sum(cache["om"][i, f] * cache["A"][i] for i in sel for f in [0])
    assert np.max(np.abs(Af - acc[0][0])) <= 1e-12 * np.max(np.abs(acc[0][0]))
    bf = sum(cache["om"][i, 2] * cache["XT"][i, 2] for i in sel)
    assert np.max(np.abs(bf - acc[1][2])) <= 1e-12 * np.max(np.abs(acc[1][2]))
    rc2, _, Wr2 = NN.gate_step(a, H, cache, recs)                       # a second segment: R-1 identical
    assert rc2 == 0 and np.array_equal(Wr, Wr2)
    print("ok (1) data + gate (b): 112 fit records (80 of A-L1), no V / H / held-out record in the cache, features "
          "float32-exact; closed form from the cache: A-L1 %.1e, R-1 vs S-fit's fit_step %.1e (<= 1e-12); the loss "
          "weights == j4_cf.fit_chunk's normal equations; R-1 identical in a second segment"
          % (g["max_rel_dev"], g["r1_vs_sfit"]["max_rel_dev"]))
    shutil.rmtree(H)
    return night


# ------------------------------------------------------------------------------------------------ (2)
def test_gate_failures(root, night):
    exp = TSF.synth_expected()
    bad = dict(exp)
    bad[("TGVk0p4_64", "first")] = 9
    a = ns(night)
    assert NN.run_all(a, expected=bad) == 5
    H = NN.job_dir(a)
    f = json.load(open(os.path.join(H, "done", "nn_gate_FAILED.json")))
    assert "record counts" in f["why"] and not tree_of(os.path.join(H, "train"))
    shutil.rmtree(H)
    n2 = os.path.join(root, "night_bad")
    shutil.copytree(night, n2, ignore=shutil.ignore_patterns("sfit", "nn_ool"))
    p = os.path.join(n2, "j4a", "cf", "W", "A-L1.npz")
    z = dict(np.load(p))
    z["W"] = z["W"] * (1.0 + 1e-9)
    np.savez(p, **z)
    a2 = ns(n2)
    assert NN.run_all(a2, expected=exp) == 5
    g = json.load(open(os.path.join(NN.job_dir(a2), "done", "nn_gate_FAILED.json")))
    assert not g["ok"] and g["max_rel_dev"] > 1e-12 and not tree_of(os.path.join(NN.job_dir(a2), "train"))
    shutil.rmtree(n2)
    cap = NN.DISK_CAP
    try:
        NN.DISK_CAP = 1.0
        assert NN.run_all(ns(night), expected=exp) == 2
        b = json.load(open(os.path.join(NN.job_dir(a), "done", "nn_bytes.json")))
        assert not b["ok"] and b["planned_bytes"] > 1.0
    finally:
        NN.DISK_CAP = cap
    shutil.rmtree(NN.job_dir(a))
    for bad_out in (os.path.join(night, "sfit"), os.path.join(night, "other")):
        try:
            NN.out_guard(a, bad_out)
            raise AssertionError("out_guard accepted %s" % bad_out)
        except SystemExit as ex:
            assert ex.code == 2
    NN.out_guard(a, os.path.join(night, "nn_ool"))
    nb = NN.planned_bytes(2500, 8, 6, NN.STEPS)
    assert nb < NN.DISK_CAP
    print("ok (2) gate failures: a count != EXPECTED -> exit 5; A-L1 changed by 1e-9 -> exit 5 (%.1e), no training; "
          "disk cap -> exit 2; output folder must be NIGHT/nn_ool; planned bytes at full size %.2f GB (cap 10 GB)"
          % (g["max_rel_dev"], nb / 1e9))


# ------------------------------------------------------------------------------------------------ (3)
def np_forward(P, x):
    h = x.astype(np.float32)
    for W, b in P[:-1]:
        z = h @ W + b
        h = z / (1.0 + np.exp(-z))
    W, b = P[-1]
    return (h @ W + b).astype(np.float64)


def test_job(root, night):
    exp = TSF.synth_expected()
    a = ns(night)
    assert NN.run_all(a, expected=exp) == 0
    H = NN.job_dir(a)
    assert os.path.exists(os.path.join(H, "done", "DONE"))
    pc = json.load(open(os.path.join(H, "done", "nn_path_check.json")))
    assert pc["ok"] and len(pc["records"]) == 6 and max(r["max_dev"] for r in pc["records"]) <= 1e-12
    nms = NN.names(NN.SMOKE["seeds"])
    assert nms == ["NP_s0", "NS_s0", "LP_s0", "LS_s0"]
    for nm in nms:
        d = json.load(open(os.path.join(H, "train", nm, "DONE.json")))
        assert d["steps"] == NN.SMOKE["steps"] and d["params"] == NN.n_params() == 3493
        cv = JC.read_csv(os.path.join(H, "train", nm, "curve_train.csv"))
        assert len(cv) >= 2
    cv = JC.read_csv(os.path.join(H, "train", "NP_s0", "curve_train.csv"))
    assert float(cv[-1]["loss"]) < float(cv[0]["loss"])                 # the network alone learns from c = 0
    O = os.path.join(H, "offline")
    rows = {nm: {r["rid"]: r for r in JC.read_csv(os.path.join(O, "rec", "%s.csv" % nm))} for nm in ["A-L1", "R-1"] + nms}
    n = len(rows["A-L1"])
    assert n > 0 and all(len(v) == n for v in rows.values())
    recs, sp, _, _, _ = NN.universe_and_fit(a, exp)
    a.specs = sp
    NN.open_store(a)
    assert {rid for rid in rows["A-L1"]} == {r["rid"] for r in recs if r["set"] in ("V", "H")}
    # NS at step 0 == R-1, and the trained networks == an independent numpy forward, per field
    W_R1 = np.load(os.path.join(H, "W", "R-1_nn.npz"))["W1"]
    P0 = NN.init_params(0)
    zf = {nm: pickle.load(open(os.path.join(H, "train", nm, "params_final.pkl"), "rb")) for nm in nms}
    byrid = {r["rid"]: r for r in recs}
    mx0, mxn = 0.0, 0.0
    for rid in sorted(rows["A-L1"])[::3]:
        r = byrid[rid]
        F, e, _x, rms, _ = CF._fields(r)
        sc = CF.scales(r, rms)
        n3 = F.shape[1:]
        Xf = np.stack([CF.shifted(F, g, off).reshape(-1) for g in range(10) for off in NN.OFF7], axis=1)
        c_r1 = CF.apply_direct(SF.offline_task("R-1"), W_R1, sc, F)
        y0 = np_forward(P0, Xf) + Xf @ W_R1.T
        c0 = (sc["s"]["max"][:, None] * y0.T).reshape((5,) + n3)
        mx0 = max(mx0, float(np.max(np.abs(c0 - c_r1)) / np.max(np.abs(c_r1))))
        for nm in nms:
            y = np_forward(zf[nm]["P"], Xf) + (Xf @ W_R1.T if zf[nm]["skip"] else 0.0)
            c = (sc["s"]["max"][:, None] * y.T).reshape((5,) + n3)
            w2 = r["w"] ** 2
            res = np.array([np.sum((e[i] - c[i]) ** 2) for i in range(5)])
            e2 = np.array([np.sum(e[i] ** 2) for i in range(5)])
            rr = np.sqrt(np.sum(w2 * res) / np.sum(w2 * e2))
            mxn = max(mxn, abs(rr - float(rows[nm][rid]["r"])) / rr)
            for i in range(5):
                mxn = max(mxn, abs(np.sqrt(res[i] / e2[i]) - float(rows[nm][rid]["r_f%d" % i])) / np.sqrt(res[i] / e2[i]))
        assert abs(float(rows["R-1"][rid]["r"]) - TSF.TG.nrm(e - c_r1, r["w"]) / TSF.TG.nrm(e, r["w"])) < 1e-10
    assert mx0 <= 1e-12 and mxn <= 1e-5, (mx0, mxn)
    st = json.load(open(os.path.join(H, "done", "nn_status.json")))
    xc = st["cross_checks"]["A_L1_vs_j4a_rec"]
    assert st["ok"] and xc["ok"] and xc["n"] == xc["n_there"] > 0 and xc["max_abs_dev"] <= 1e-8, xc
    for ref in ("AL1", "R1"):
        a10 = JC.read_csv(os.path.join(O, "nn_offline_a10_vs%s.csv" % ref))
        want = {"A-L1", "R-1", "NP_s0", "NS_s0", "LP_s0", "LS_s0"} - {"A-L1" if ref == "AL1" else "R-1"}
        assert {r["task"] for r in a10} == want
        assert any(r["case"] == "KHk0p0336_64" and r["set"] == "H" and r["iteration"] == "first" and int(r["n"]) > 0
                   and r["rho_lo"] != "" for r in a10)
        assert any(r["case"] == "TGVk0p4_64" and r["set"] == "V" and int(r["n"]) > 0 for r in a10)
        assert {r["k_bin"] for r in a10} == set(JC.K_BINS)
        fl = JC.read_csv(os.path.join(O, "nn_offline_fields_vs%s.csv" % ref))
        self_ = [r for r in fl if r["stencil"] == ("A-L1" if ref == "AL1" else "R-1")]
        assert self_ and all(abs(float(r["rho_vs_%s_median" % ref]) - 1.0) < 1e-12 for r in self_ if r["rho_vs_%s_median" % ref])
        assert "rho_f4_vs_%s_median" % ref in fl[0]
    written = tree_of(H)
    assert all(p.startswith(os.path.abspath(H)) or p.startswith(H) for p in written)
    print("ok (3) job end to end (smoke lengths): gate (c) path %.1e; NP / NS trained (%d params); NS at step 0 == R-1 "
          "(%.1e); r and r per field == a numpy forward (%.1e); A-L1 == J4a's rec csv (%.1e); A10 + per-field tables "
          "against A-L1 and R-1 (held-out cases, D1's V steps, every k-bin); %d V + H records" % (
              max(r["max_dev"] for r in pc["records"]), NN.n_params(), mx0, mxn, xc["max_abs_dev"], n))
    return a


# ------------------------------------------------------------------------------------------------ (4)
def test_resume(root, night):
    import jax.numpy as jnp
    exp = TSF.synth_expected()
    a = ns(night)
    recs, sp, fitr, seeds, _ = NN.universe_and_fit(a, exp)
    a.specs = sp
    cache = NN.build_cache(a, fitr, sp, seeds)
    W_R1 = NN.closed_form(cache, range(len(fitr)))[0]
    dev = dict(X=jnp.asarray(cache["X"]), T=jnp.asarray(cache["T"]), om=jnp.asarray(cache["om"]), kq=jnp.asarray(cache["kq"]))
    cfg = dict(steps=30, val_every=10, ckpt_every=5, keep_every=10, log_every=5, val_n=0, seeds=(0,))
    H1, H2 = os.path.join(root, "r1"), os.path.join(root, "r2")
    assert NN.train_one(H1, "LS_s1", dev, W_R1, [], cfg) == "done"
    orig = NN.lr_at
    calls = {"n": 0}

    def lr_stop(step, total):
        calls["n"] += 1
        if calls["n"] == 13:
            NN.STOP["flag"] = True
        return orig(step, total)
    try:
        NN.lr_at = lr_stop
        assert NN.train_one(H2, "LS_s1", dev, W_R1, [], cfg) == "stopped"
    finally:
        NN.lr_at = orig
        NN.STOP["flag"] = False
    st = pickle.load(open(os.path.join(H2, "train", "LS_s1", "state.pkl"), "rb"))
    assert st["step"] == 13
    assert NN.train_one(H2, "LS_s1", dev, W_R1, [], cfg) == "done"
    p1 = pickle.load(open(os.path.join(H1, "train", "LS_s1", "params_final.pkl"), "rb"))["P"]
    p2 = pickle.load(open(os.path.join(H2, "train", "LS_s1", "params_final.pkl"), "rb"))["P"]
    assert all(np.array_equal(x, y) for (W1, b1), (W2, b2) in zip(p1, p2) for x, y in ((W1, W2), (b1, b2)))
    assert sorted(os.listdir(os.path.join(H2, "train", "LS_s1"))) == sorted(os.listdir(os.path.join(H1, "train", "LS_s1")))
    print("ok (4) checkpoint / resume (arm LS, L_log): stopped by the signal flag at step 13, resumed to 30 == uninterrupted (bitwise); "
          "kept parameters params_step10/20/30, state.pkl, curves, DONE.json")


# ------------------------------------------------------------------------------------------------ (6)
def test_llog(root, night):
    import jax.numpy as jnp
    import j4_model as M
    exp = TSF.synth_expected()
    a = ns(night)
    recs, sp, fitr, seeds, _ = NN.universe_and_fit(a, exp)
    a.specs = sp
    batch = fitr[::14][:8]
    cache = NN.build_cache(a, batch, sp, seeds)
    assert cache["X"].shape[:2] == (8, 1000) and np.allclose(cache["kq"], 1.0, rtol=1e-12, atol=0)   # every cell
    W_R1 = NN.closed_form(cache, range(8))[0]
    rng = np.random.default_rng(5)
    P = [(jnp.asarray(W + 0.1 * rng.normal(size=W.shape).astype(np.float32)), jnp.asarray(b)) for W, b in NN.init_params(3)]
    X, T = jnp.asarray(cache["X"]), jnp.asarray(cache["T"])
    om, kq = jnp.asarray(cache["om"]), jnp.asarray(cache["kq"])
    sd = jnp.asarray(np.stack([r["sd"] for r in batch]))
    w = jnp.asarray(np.stack([r["w"] for r in batch]))
    dv = []
    for skip in (False, True):
        y_of, loss = NN.make_fns(skip, W_R1, "log")
        L = float(loss(P, X, T, om, kq))
        y = y_of(P, X)                                              # (8, n, 5)
        e = jnp.transpose(T * sd[:, None, :], (0, 2, 1))[..., None, None]      # (8, 5, n, 1, 1)
        c = jnp.transpose(y * sd[:, None, :], (0, 2, 1))[..., None, None]
        res2, ne2 = M.r2_of(e, c, w)
        Lj = float(M.loss_of(dict(M.BASE), res2, ne2, None))
        assert M.BASE["loss"] == "log" and M.BASE["delta"] == NN.DELTA == 0.02
        dv.append(abs(L - Lj) / abs(Lj))
        _, lsq = NN.make_fns(skip, W_R1, "lsq")
        assert abs(float(lsq(P, X, T, om, kq)) - float(jnp.mean(res2 / ne2))) <= 1e-12 * float(jnp.mean(res2 / ne2))
    assert max(dv) <= 1e-12, dv
    H = NN.job_dir(a)
    for nm in ("LP_s0", "LS_s0"):
        d = json.load(open(os.path.join(H, "train", nm, "DONE.json")))
        assert d["loss"] == "log" and NN.loss_kind(nm) == "log" and d["skip"] == (nm == "LS_s0")
    assert json.load(open(os.path.join(H, "train", "NP_s0", "DONE.json")))["loss"] == "lsq"
    print("ok (6) L_log (LP / LS) == j4_model.loss_of('log', delta 0.02) on j4_model.r2_of (the J4b code) on 8 synthetic "
          "records, both arms, %.1e (<= 1e-12); the least-squares loss == mean r^2 on the same batch; DONE.json says the "
          "loss of each arm" % max(dv))


# ------------------------------------------------------------------------------------------------ (5)
def test_slurm():
    s = open(os.path.join(CODE, "j4_nn.slurm")).read()
    hdr = [x for x in s.splitlines() if x.startswith("#SBATCH")]
    assert "#SBATCH -p mit_normal_gpu" in hdr and "#SBATCH --gres=gpu:l40s:1" in hdr and "#SBATCH --requeue" in hdr
    t = [x for x in hdr if x.startswith("#SBATCH --time=")][0]
    h, m, _ = t.split("=")[1].split(":")
    assert int(h) * 60 + int(m) <= 240 and "#SBATCH --signal=B:USR1@600" in hdr
    ex = [x for x in hdr if x.startswith("#SBATCH --exclude=")][0].split("=")[1].split(",")
    assert len(ex) == 14 and len(set(ex)) == 14 and "node3006" in ex
    ref = open(os.path.join(CODE, "j4_sf.slurm")).read()
    assert [x for x in ref.splitlines() if x.startswith("#SBATCH --exclude=")][0] == "#SBATCH --exclude=" + ",".join(ex)
    for bad in ("MAIN", "D", "POOLR", "SCR", "LAD", "IL2_GUARD"):
        assert not re.search(r"(?<![A-Za-z0-9_])\$\{?%s\b" % bad, s), bad
        assert not re.search(r"(?m)^\s*(export\s+)?%s=" % bad, s), bad
    assert "NN_SUB=${NN_SUB:-nn_ool}" in s and "H=$NIGHT/$NN_SUB" in s and "export NN_SUB" in s
    code = "\n".join(x for x in s.splitlines() if not x.lstrip().startswith("#"))
    assert "nn_ool" not in code.replace("NN_SUB=${NN_SUB:-nn_ool}", "")    # no other hard-coded output folder
    assert "test_j4_nn.py" in s and "j4_nn.py all" in s
    assert "sha256sum $CF/W/A-L1.npz | grep -q ^084780b8" in s
    print("ok (5) slurm: mit_normal_gpu, one L40S, %s, requeue, USR1 600 s before the limit, the 14-node exclude list "
          "(= j4_sf.slurm's), none of MAIN / D / POOLR / SCR / LAD / IL2_GUARD, output NIGHT/$NN_SUB (default nn_ool), A-L1 sha guard, "
          "the unit-test line holds test_j4_nn.py" % t.split("=")[1])


# ------------------------------------------------------------------------------------------------ (7)
def _bash(script, env):
    e = dict(os.environ)
    e.update(env)
    r = subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_out_sub(root):
    night = os.path.join(root, "night_sub")
    os.makedirs(night)
    a = ns(night)
    try:
        assert NN.job_dir(a) == os.path.join(night, "nn_ool")
        os.environ["NN_SUB"] = "nn_ool_2"
        assert NN.job_dir(a) == os.path.join(night, "nn_ool_2")
        NN.out_guard(a, os.path.join(night, "nn_ool_2"))
        for bad_out in (os.path.join(night, "nn_ool"), os.path.join(night, "sfit")):
            try:
                NN.out_guard(a, bad_out)
                raise AssertionError("out_guard accepted %s with NN_SUB=nn_ool_2" % bad_out)
            except SystemExit as ex:
                assert ex.code == 2
        for bad in ("../nn_ool_2", "a/b", "..", ".x", "nn ool"):
            os.environ["NN_SUB"] = bad
            try:
                NN.job_dir(a)
                raise AssertionError("NN_SUB=%r accepted" % bad)
            except SystemExit as ex:
                assert ex.code == 2
    finally:
        os.environ.pop("NN_SUB", None)
    s = open(os.path.join(CODE, "j4_nn.slurm")).read()
    lines = s.splitlines()
    i0 = [i for i, x in enumerate(lines) if x.startswith("NN_SUB=${NN_SUB:-nn_ool}")][0]
    sub_block = "\n".join(lines[i0:i0 + 4])                     # default, name check, export, H=
    assert "H=$NIGHT/$NN_SUB" in sub_block
    for v, rc_want in (("nn_ool_2", 0), ("a/b", 2), ("../x", 2), ("", 0)):
        rc, out = _bash("set -u\n" + sub_block + '\necho "H=$H"', dict(NIGHT=night, NN_SUB=v))
        assert rc == rc_want, (v, rc, out)
        if rc == 0:
            assert ("H=%s/%s" % (night, v or "nn_ool")) in out, out
    m = re.search(r"(?ms)^# >>> fresh-output guard.*?^# <<< fresh-output guard$", s)
    assert m, "fresh-output guard block missing"
    guard = "set -u\n" + m.group(0)

    def run(H, job):
        return _bash(guard, dict(H=H, SLURM_JOB_ID=job))
    H = os.path.join(night, "nn_ool_2")                         # (i) new folder: accepted, JOB_ID written
    rc, out = run(H, "111")
    assert rc == 0 and open(os.path.join(H, "done", "JOB_ID")).read().strip() == "111", out
    open(os.path.join(H, "done", "unit_tests.ok"), "w").write("x\n")
    rc, out = run(H, "111")                                     # (ii) the same job's requeue: accepted
    assert rc == 0, out
    rc, out = run(H, "222")                                     # (iii) another job: refused
    assert rc == 2 and "not reused" in out, out
    old = os.path.join(night, "nn_ool")                         # (iv) the failed attempt's layout (no JOB_ID)
    os.makedirs(os.path.join(old, "done"))
    open(os.path.join(old, "done", "unit_tests.ok"), "w").write("x\n")
    before = tree_of(old)
    rc, out = run(old, "333")
    assert rc == 2 and "not reused" in out and tree_of(old) == before, out
    emp = os.path.join(night, "nn_empty")                       # (v) an existing empty folder: accepted
    os.makedirs(emp)
    rc, out = run(emp, "444")
    assert rc == 0 and open(os.path.join(emp, "done", "JOB_ID")).read().strip() == "444", out
    print("ok (7) output sub-folder: NN_SUB=nn_ool_2 -> NIGHT/nn_ool_2 in j4_nn.py and the slurm, default nn_ool, "
          "non-plain names refused (exit 2) on both sides; fresh-output guard (bash, verbatim): new / empty folder "
          "accepted (done/JOB_ID), same job's requeue accepted, another job's folder and the old no-JOB_ID folder "
          "refused (exit 2, nothing written)")


# ------------------------------------------------------------------------------------------------ (8)
def _old_step(loss):
    """the step of commit 5b3017b5, verbatim (the whole cache passed in, the batch gathered inside the jit)"""
    import jax
    import jax.numpy as jnp
    tm = jax.tree_util.tree_map
    B1, B2, EPS = NN.B1, NN.B2, NN.EPS

    @jax.jit
    def step_fn(P, m, v, t, lr, idx, DX, DT, DOM, DKQ):
        X, T, om, kq = DX[idx], DT[idx], DOM[idx], DKQ[idx]
        L, gr = jax.value_and_grad(loss)(P, X, T, om, kq)
        m = tm(lambda a_, b_: B1 * a_ + (1 - B1) * b_, m, gr)
        v = tm(lambda a_, b_: B2 * a_ + (1 - B2) * b_ * b_, v, gr)
        P = tm(lambda p_, a_, b_: p_ - (lr * (a_ / (1 - B1 ** t)) / (jnp.sqrt(b_ / (1 - B2 ** t)) + EPS)).astype(p_.dtype),
               P, m, v)
        return P, m, v, L
    return step_fn


def test_batch_outside_jit():
    import inspect
    import jax
    import jax.numpy as jnp
    R, n = 37, 50                                   # 37: no parameter or batch dimension has this size
    rng = np.random.default_rng(11)
    dev = dict(X=jnp.asarray(rng.normal(size=(R, n, NN.NFEAT)).astype(np.float32)),
               T=jnp.asarray(rng.normal(size=(R, n, 5))), om=jnp.asarray(rng.uniform(0.5, 2.0, size=(R, 5))),
               kq=jnp.asarray(rng.uniform(0.5, 2.0, size=R)))
    Wl = rng.normal(size=(5, NN.NFEAT)) * 0.1
    tm = jax.tree_util.tree_map
    # (a) the compiled step's inputs are batch-sized
    _, loss = NN.make_fns(True, Wl, "lsq")
    st = NN.make_step(loss)
    P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in NN.init_params(0)]
    idx = jnp.asarray(np.arange(NN.BATCH) % R)
    args = (P, tm(jnp.zeros_like, P), tm(jnp.zeros_like, P), 1.0, NN.LR0) + tuple(NN.batch_of(dev, idx))
    shapes = [tuple(getattr(x, "shape", ())) for x in jax.tree_util.tree_leaves(st.lower(*args).args_info)]
    shapes += [tuple(v.aval.shape) for v in jax.make_jaxpr(st)(*args).jaxpr.invars]
    big = [s_ for s_ in shapes if s_ and s_[0] == R]
    assert not big, "the compiled step takes cache-sized inputs: %s" % big
    assert max(s_[0] for s_ in shapes if s_) <= max(NN.BATCH, NN.NFEAT, max(NN.WIDTHS)), shapes
    src = inspect.getsource(NN.train_one)
    assert "*batch_of(dev, idx)" in src and 'dev["X"], dev["T"]' not in src and "DX[idx]" not in src
    # the old step does take the cache (the check above would have caught it)
    old_args = args[:5] + (idx, dev["X"], dev["T"], dev["om"], dev["kq"])
    old_shapes = [tuple(getattr(x, "shape", ())) for x in
                  jax.tree_util.tree_leaves(_old_step(loss).lower(*old_args).args_info)]
    assert any(s_ and s_[0] == R for s_ in old_shapes)
    # (b) 2 steps, all four arms: new == old, bitwise (same rng draws, same rows, same arithmetic)
    for skip in (False, True):
        for kind in ("lsq", "log"):
            _, loss = NN.make_fns(skip, Wl, kind)
            new, old = NN.make_step(loss), _old_step(loss)
            res = []
            for which in ("new", "old"):
                P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in NN.init_params(1)]
                if not skip:                         # a non-zero last layer so the step changes every layer
                    P[-1] = (P[-1][0] + 0.01, P[-1][1])
                m, v = tm(jnp.zeros_like, P), tm(jnp.zeros_like, P)
                r_ = np.random.default_rng([1, 20261201, 7])
                Ls = []
                for step in range(2):
                    ix = jnp.asarray(r_.integers(0, R, size=NN.BATCH))
                    lr = NN.lr_at(step, 2)
                    if which == "new":
                        P, m, v, L = new(P, m, v, float(step + 1), lr, *NN.batch_of(dev, ix))
                    else:
                        P, m, v, L = old(P, m, v, float(step + 1), lr, ix, dev["X"], dev["T"], dev["om"], dev["kq"])
                    Ls.append(float(L))
                res.append((Ls, [np.asarray(x) for x in jax.tree_util.tree_leaves(P)]))
            (Ln, Pn), (Lo, Po) = res
            assert Ln == Lo, (skip, kind, Ln, Lo)
            assert all(np.array_equal(a_, b_) for a_, b_ in zip(Pn, Po)), (skip, kind)
            assert Ln[0] != Ln[1]
    print("ok (8) batch gathered outside the compiled step: its inputs (args_info, jaxpr) have no leading size %d "
          "(the toy cache; the old step's do), train_one passes batch_of(dev, idx); 2 steps on the toy cache, NP / NS / "
          "LP / LS: losses and parameters == the old step, bitwise" % R)


def main():
    root = tempfile.mkdtemp(prefix="j4nn_test_")
    sub_env = os.environ.pop("NN_SUB", None)        # tests (1)-(6) use the default folder whatever the slurm exports
    try:
        test_slurm()
        night = test_gate(root)
        test_gate_failures(root, night)
        test_job(root, night)
        test_resume(root, night)
        test_llog(root, night)
        test_out_sub(root)
        test_batch_outside_jit()
        print("ALL OK")
    finally:
        if sub_env is not None:
            os.environ["NN_SUB"] = sub_env
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
