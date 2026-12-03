"""test_j4_iltr.py -- tests of in-loop training round 1 (j4_iltr.py, j4_iltr.slurm) on the REAL capture writer
(j4_cap.after_march with S-cap-T3's columns and label route, the every-fire capture of j4_capnet) fed with one real
record's fields (D1's KHk0p048_64 'first' held row 0: CAPNET_REC in the job, the laptop copy otherwise); jax on CPU in (4):
 (1) records and the count gate: run folders found by j4_cap.cap_run_dir; fit = fires of fit rungs at n % 5 != 0; V and
     held-out records table only; the plain pass kept for the table only; a fit rung with 0 fit records refuses; a rule-a
     label with residual / |e| > 0.01 dropped, <= 0.01 kept
 (2) the target: e_tight = u* - u - d_tight and e_dep from the stored arrays == the writer's inputs (fires); the plain
     pass after the first fire: u* - u_k from the iterate chain == the writer's input
 (3) the cache row (build_one_il): the 20,000 points of default_rng([20261124, seed0 + rank]); X == the 70 features by
     periodic rolls (A-L1's column order) at those points; T == e / max|d_k|; om, kq, A, XT by their formulas
 (4) the closed forms (closed_form_multi) == j4_nn.closed_form's loop on the same rows (<= 1e-12); weight 0 drops a part;
     score(): r of a linear map on an in-loop record == an independent numpy r (<= 1e-10)
 (6) STANDING STEP: the job's own cache-build path on ONE real input of EACH source (a cap_t3 and a cap_net_2 fire
     record, a D1 / R-1 record): NIGHT in the job, the laptop copy IL_real_inputs_20261203 otherwise (sha256-checked)
 (5) the shift column; the slurm (fresh output under bash, reads, unit-test line, 1:30, requeue, bash -n)
    python -B test_j4_iltr.py"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_iltr as IL  # noqa: E402
import j4_capt3 as CT  # noqa: E402
import numpy as np  # noqa: E402

CAP, HI, NN = CT.CAP, CT.HI, IL.NN
assert "jax" not in sys.modules
JOB_MODE = bool(os.environ.get("NIGHT"))
DL = [] if JOB_MODE else [p for p in ("/mnt/c/Users/mouza/Downloads", r"C:\Users\mouza\Downloads") if os.path.isdir(p)]


def real_record():
    rd = os.environ.get("CAPNET_REC") or ""
    if rd:
        xp, cp = os.path.join(rd, "x19_held.npy"), os.path.join(rd, "prep", "KHk0p048_64.csv")
    else:
        q = [os.path.join(d, "solver_job_results_20261130", "D1_KHk0p048_64_first_held_row0") for d in DL]
        q = [x for x in q if os.path.isdir(x)]
        assert q, "the real record was not found (CAPNET_REC)"
        xp, cp = os.path.join(q[0], "x19_held_row0_ch0-9.prefix"), os.path.join(q[0], "KHk0p048_64.csv")
    with open(xp, "rb") as fh:
        ver = np.lib.format.read_magic(fh)
        rd_ = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dt = rd_(fh)
        off = fh.tell()
    x = np.array(np.memmap(xp, dtype="<f4", mode="r", offset=off, shape=(10, 64, 64, 64)), np.float64)
    row = [r for r in csv.DictReader(open(cp)) if r["split"] == "held" and int(r["row"]) == 0][0]
    sd = np.array([float(row["sd%d" % i]) for i in range(5)])
    return x[:5] * sd[:, None, None, None], x[5:10] * sd[:, None, None, None]


def make_cap(d, dp, step, seed, two_fires=False):
    """one captured step in v2_rec's format: fires at k = 1 (and 3), the plain pass after the first fire"""
    rng = np.random.default_rng(seed)
    u1 = rng.normal(size=d.shape) * 1e-2
    c = 0.1 * d
    d2 = 0.3 * d + 1e-3 * rng.normal(size=d.shape) * float(np.std(d))
    P = [dict(k=0, net_on=False, nd=2.0, nds=2.0, q=0.6), dict(k=1, net_on=True, nd=1.0, nds=1.0, q=0.5),
         dict(k=2, net_on=False, nd=0.3, nds=0.3, q=0.3)]
    keep = {1: dict(u=u1, d=d, d_prev=dp, D_prev=dp, c=c), 2: dict(u=u1 + (d + c), d=d2, d_prev=d, D_prev=d + c, c=None)}
    u_last = u1 + (d + c) + d2   # the solver's update u + D, D = d + c
    if two_fires:
        d3 = 0.1 * d2
        P.append(dict(k=3, net_on=True, nd=0.1, nds=0.1, q=0.2))
        keep[3] = dict(u=u_last, d=d3, d_prev=d2, D_prev=d2, c=0.05 * d3)
        u_last = u_last + d3 + 0.05 * d3
    return dict(passes=P, keep=keep, outcome="accepted", h=0.01, dt=0.01, nu=1e-3, e_ref=1.0, w=np.ones(5) * 0.7,
                u0=u1 - dp, u_last=u_last, u_acc=u_last.copy(), n_step_call=step, attempt=0, reason=None, S={})


def write_run(night, arm, case, N, caps, rules):
    """a finished capture run folder (layout of j4_cap.cap_run_dir) written by the REAL writer; rules: {step: (rule,
    label residual over nu)}"""
    import hl_driver as D
    base = os.path.join(night, arm, "runs", IL.ARMS_IL[arm]["tag"], "a1_0_1")
    d = D.run_folder(base, HI.ARM, case, N)
    os.makedirs(os.path.join(d, "hl_records"), exist_ok=True)
    open(os.path.join(d, "hl_records", "runs.csv"), "w").write("x\n1\n")
    BOX = dict(caps=dict(caps), err=[], sch=object())

    def label(c):
        n = c["n_step_call"]
        rule, res = rules.get(n, ("newton_1e-11_root", 1e-11))
        us = c["u_last"] + 1e-4

        def present(c_):
            if rule == IL.RULE_LAST:
                c_.setdefault("_nk_calls", []).append(dict(src="present", status="maxit", its=20, maxit=20, res=5e-11, u=us))
                return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, cls="M", log={"newton": {}})
            return us, dict(method="newton", rule=rule, label_ok=True, res_over_nu=res, cls="M", log={"newton": {}})
        return CT.label_routes_t3(c, present, lambda c_, u: (None, {}), lambda c_, u: res, None)
    a = argparse.Namespace(case=case, N=N, arm="LIN_ALT_g0.4", child="sc", stencil="A-L1", held_out=(case == "KHk0p0336_64"),
                           exit="on", every=3, budget=os.path.join(night, arm + "_bud"), cap_gb=90.0)
    with CT.t3_columns():
        st = CAP.after_march(a, BOX, dict(err=[], kept=1), d, label_fn=label, tight_fn=lambda c_, u: 0.5 * np.asarray(u))
    assert st["ok"], st
    return d


# ------------------------------------------------------------------------------------------------ (1) + (2) + (3)
def setup(root, d, dp):
    night = os.path.join(root, "night")
    # step 3 fit (two fires), step 5 V, step 6 rule-a kept (fit), step 9 rule-a dropped
    caps = {3: make_cap(d, dp, 3, 1, True), 5: make_cap(d, dp, 5, 2), 6: make_cap(d, dp, 6, 3), 9: make_cap(d, dp, 9, 4)}
    nu = caps[3]["nu"]

    def res_for(ratio, cap):                             # residual / |u* - u_k| -> res_over_nu
        u = cap["keep"][1]["u"]
        return ratio * CAP.nrmS((cap["u_last"] + 1e-4) - u, cap["w"]) / nu
    rules = {6: (IL.RULE_LAST, res_for(0.005, caps[6])), 9: (IL.RULE_LAST, res_for(0.05, caps[9]))}
    dirs = {}
    for arm in IL.ARMS_IL:
        dirs[(arm, "KHr_64", 215)] = write_run(night, arm, "KHr_64", 215, caps, rules)
        dirs[(arm, "KHk0p0336_64", 192)] = write_run(night, arm, "KHk0p0336_64", 192, {3: make_cap(d, dp, 3, 7)}, {})
    return night, caps, dirs


def test_records(root, d, dp):
    night, caps, dirs = setup(root, d, dp)
    fr0 = IL.FIT_RUNGS
    try:
        info, il = IL.counts(night)
        assert not info["ok"] and all("0 fit records" in w for w in info["why"]), info["why"]   # TGV rungs absent
        IL.FIT_RUNGS = [("KHr_64", 215)]
        info, il = IL.counts(night)
        assert info["ok"], info["why"]
        for arm in IL.ARMS_IL:
            rr = il[arm]
            fit = sorted((r["step"], r["k"]) for r in rr if IL.fit_of(r))
            assert fit == [(3, 1), (3, 3), (6, 1)], fit                       # step 9 dropped (rule a 0.05), 5 is V
            assert sorted((r["step"], r["k"]) for r in rr if r["set"] == "ILV") == [(5, 1), (5, 2)]
            assert all(r["set"] == "ILH" for r in rr if r["case"] == "KHk0p0336_64")
            assert {r["kind"] for r in rr if r["k"] == 2} == {"plain_after"} and not any(IL.fit_of(r) for r in rr if r["k"] == 2)
            ai = info["arms"][arm]
            assert ai["dropped"] == 2 and ai["fit_total"] == 3 and ai["il_h_fires"] == 1, ai  # step 9: fire + plain
            assert any("rule-a" in w for w in ai["dropped_why"])
    finally:
        IL.FIT_RUNGS = fr0
    print("ok (1) records from the real writer's files: fit = fires at n %% 5 != 0 of fit rungs (3 per arm), V and H table "
          "only, plain pass table only; a rule-a label kept at 0.005, dropped at 0.05; a fit rung with 0 records refuses")
    return night, caps, il


def test_target(caps, il):
    r = [x for x in il["cap_t3"] if x["case"] == "KHr_64" and x["step"] == 3 and x["k"] == 3][0]
    F10, e_t, e_d, sd, w = IL.il_fields(r, "tight")
    cap = caps[3]
    us = cap["u_last"] + 1e-4
    kp = cap["keep"][3]
    want_t = np.asarray((us - kp["u"]).astype(np.float32), np.float64) - np.asarray((0.5 * kp["u"]).astype(np.float32), np.float64)
    assert np.allclose(e_t, want_t, rtol=0, atol=1e-12 * np.max(np.abs(want_t)))
    want_d = np.asarray((us - kp["u"]).astype(np.float32), np.float64) - kp["d"]
    assert np.allclose(e_d, want_d, rtol=0, atol=1e-12 * np.max(np.abs(want_d)))
    sd0 = np.max(np.abs(kp["d"]), axis=(1, 2, 3))
    assert np.array_equal(sd, sd0) and np.array_equal(F10[:5], kp["d"] / sd0[:, None, None, None])
    assert np.array_equal(F10[5:], kp["d_prev"] / sd0[:, None, None, None])
    e_alt = IL.il_fields(r, "dep")[1]
    assert np.array_equal(e_alt, e_d)
    p = [x for x in il["cap_t3"] if x["case"] == "KHr_64" and x["step"] == 3 and x["k"] == 2][0]
    _, e_tp, _, _, _ = IL.il_fields(p, "tight")
    k2 = cap["keep"][2]
    want = (np.asarray((us - cap["keep"][1]["u"]).astype(np.float32), np.float64) - cap["keep"][1]["d"]
            - np.asarray(cap["keep"][1]["c"].astype(np.float32), np.float64)) - np.asarray((0.5 * k2["u"]).astype(np.float32), np.float64)
    assert np.allclose(e_tp, want, rtol=0, atol=1e-12 * np.max(np.abs(want)))
    rel = float(np.max(np.abs(e_tp - (us - k2["u"] - 0.5 * k2["u"]))) / np.max(np.abs(e_tp)))
    assert rel < 1e-5, rel                                 # float32 storage of e, c
    print("ok (2) target from the stored arrays == the writer's inputs: e_tight = u* - u - d_tight, e_dep = u* - u - d "
          "(fires); the plain pass: u* - u_k by the iterate chain (vs exact %.1e, float32 storage)" % rel)


def test_cache(il):
    rr = il["cap_net_2"]
    ranks = IL.seed_ranks(rr, "cap_net_2")
    fit = sorted((r for r in rr if IL.fit_of(r)), key=lambda r: (r["case"], r["N"], r["step"], r["k"]))
    assert [ranks[r["rid"]] for r in fit] == [200000, 200001, 200002]
    r = fit[1]
    rid, X, T, om, A, XT, kq = IL.build_one_il((r, ranks[r["rid"]], True, "tight"))
    F10, e, _ed, sd, w = IL.il_fields(r, "tight")
    P = np.random.default_rng([20261124, 200001]).choice(64 ** 3, size=20000, replace=False)
    cols = [F10[g] if ax is None else np.roll(F10[g], -o, axis=ax) for g in range(10) for ax, o in NN.OFF7]
    Xr = np.stack([c_.reshape(-1)[P] for c_ in cols], axis=-1).astype(np.float32)
    assert np.array_equal(X, Xr)
    ef = e.reshape(5, -1)
    assert np.array_equal(T, (ef[:, P] / sd[:, None]).T)
    w2 = w ** 2
    E2 = float(np.sum(w2 * np.sum(ef * ef, axis=1)))
    assert np.allclose(om, w2 * sd * sd / E2, rtol=1e-13) and abs(kq - float(np.sum(w2 * np.sum(ef[:, P] ** 2, axis=1))) / E2) < 1e-13
    Xd = X.astype(np.float64)
    assert np.allclose(A, Xd.T @ Xd, rtol=1e-12) and np.allclose(XT, T.T @ Xd, rtol=1e-12)
    print("ok (3) cache row: points of default_rng([20261124, 200000 + rank]); X == the 70 rolled features (A-L1's order) "
          "at them, bitwise; T, om, kq, A, XT by their formulas")


# ------------------------------------------------------------------------------------------------ (4)
def test_fit_and_score(il):
    rng = np.random.default_rng(0)

    def cache(n):
        X = rng.normal(size=(n, 50, 70))
        T = rng.normal(size=(n, 50, 5))
        return dict(om=rng.uniform(0.5, 2, size=(n, 5)), A=np.einsum("rpi,rpj->rij", X, X), XT=np.einsum("rpf,rpj->rfj", T, X))
    c1, c2 = cache(6), cache(4)
    W1 = IL.closed_form_multi([(c1, 1.0), (c2, 1.0)])[0]
    both = dict(om=np.concatenate([c1["om"], c2["om"]]), A=np.concatenate([c1["A"], c2["A"]]),
                XT=np.concatenate([c1["XT"], c2["XT"]]))
    Wl = NN.closed_form(both, range(10))[0]
    assert IL.SF.rel_dev(W1, Wl) <= 1e-12, IL.SF.rel_dev(W1, Wl)
    assert IL.SF.rel_dev(IL.closed_form_multi([(c1, 1.0), (c2, 0.0)])[0], NN.closed_form(c1, range(6))[0]) <= 1e-12
    assert IL.SF.rel_dev(W1, NN.closed_form(c1, range(6))[0]) > 1e-3
    w2c = dict(om=np.concatenate([c1["om"], 2.0 * c2["om"]]), A=both["A"], XT=both["XT"])
    assert IL.SF.rel_dev(IL.closed_form_multi([(c1, 1.0), (c2, 2.0)])[0], NN.closed_form(w2c, range(10))[0]) <= 1e-12
    # score: a linear map on a real in-loop record vs an independent numpy r
    import jax
    jax.config.update("jax_enable_x64", True)
    r = [x for x in il["cap_t3"] if IL.fit_of(x)][0]
    F10, e, ea, sd, w = IL.il_fields(r, "tight")
    Wm = rng.normal(size=(5, 70)) * 1e-2
    rows = IL.score({"M": (NN.lin_y(Wm), None)}, dict(r), F10.astype(np.float32), e, ea, w, sd)
    F32 = F10.astype(np.float32).astype(np.float64)
    cols = [F32[g] if ax is None else np.roll(F32[g], -o, axis=ax) for g in range(10) for ax, o in NN.OFF7]
    X = np.stack([c_.reshape(-1) for c_ in cols], axis=-1)
    c = (sd[:, None] * (X @ Wm.T).T).reshape(e.shape)
    w2 = w ** 2
    rr = np.sqrt(np.sum(w2 * np.sum(((e - c).reshape(5, -1)) ** 2, axis=1)) / np.sum(w2 * np.sum((e.reshape(5, -1)) ** 2, axis=1)))
    ra = np.sqrt(np.sum(w2 * np.sum(((ea - c).reshape(5, -1)) ** 2, axis=1)) / np.sum(w2 * np.sum((ea.reshape(5, -1)) ** 2, axis=1)))
    assert abs(rows[0]["r"] - rr) <= 1e-10 * rr and abs(rows[0]["r_alt"] - ra) <= 1e-10 * ra, (rows[0]["r"], rr)
    assert rows[0]["src"] == "cap_t3" and rows[0]["set"] == "ILF"
    print("ok (4) closed_form_multi == j4_nn.closed_form's loop on the same rows (<= 1e-12); weight 0 drops a part; "
          "score() on a real-writer in-loop record == numpy r and r_alt (<= 1e-10)")


# ------------------------------------------------------------------------------------------------ (5)
def test_shift_and_slurm(root):
    by = {"M": [dict(src="HT", set="H", case="KHk0p0336_64", r=0.5), dict(src="HT", set="H", case="KHk0p0336_64", r=0.7),
                dict(src="cap_t3", set="ILH", case="KHk0p0336_64", r=1.2),
                dict(src="HT", set="V", case="KHr_64", r=0.4), dict(src="cap_t3", set="ILV", case="KHr_64", r=0.2)]}
    sh = {(x["capture"], x["set"], x["case"]): x for x in IL.shift_rows(by)}
    assert abs(sh[("cap_t3", "H", "KHk0p0336_64")]["shift"] - 1.2 / 0.6) < 1e-15
    assert abs(sh[("cap_t3", "V", "KHr_64")]["shift"] - 0.5) < 1e-15
    assert sh[("cap_net_2", "H", "KHk0p0336_64")]["shift"] is None
    sp = os.path.join(CODE, "j4_iltr.slurm")
    L = [ln.rstrip("\n") for ln in open(sp)]
    for k in ("#SBATCH -p mit_normal_gpu,mit_preemptable", "#SBATCH --requeue", "#SBATCH --signal=B:USR1@600",
              "#SBATCH --time=01:30:00", "#SBATCH --mem=160G", "#SBATCH --gres=gpu:l40s:1"):
        assert k in L, k
    txt = "\n".join(L)
    assert "test_j4_iltr.py" in txt and "test_j4_nn.py" in txt and "j4_iltr.py all" in txt
    for s in ("cap_t3", "cap_net_2", "nn_ool_4"):
        assert '"$NIGHT/%s"' % s in txt, s
    r = subprocess.run(["bash", "-n", sp], capture_output=True)
    assert r.returncode == 0, r.stderr
    i = next(k for k, ln in enumerate(L) if ln.startswith("# >>> output guard"))
    j = next(k for k, ln in enumerate(L) if ln.startswith("# <<< output guard"))
    block = "\n".join(L[i:j + 1]) + "\necho GUARD_PASSED\n"
    night = os.path.join(root, "n5")
    os.makedirs(night)

    def run(job, H):
        env = dict(os.environ, NIGHT=night, H=H, SLURM_JOB_ID=job, CF=os.path.join(night, "j4a", "cf"),
                   CF2=os.path.join(night, "af", "cf2"))
        x = subprocess.run(["bash", "-c", "set -u\n" + block], env=env, capture_output=True, text=True)
        return x.returncode, x.stdout + x.stderr
    H = os.path.join(night, "il_r1")
    assert run("70", H)[0] == 0 and run("70", H)[0] == 0 and run("71", H)[0] == 2
    rc, out = run("72", os.path.join(night, "cap_t3"))
    assert rc == 2 and "reads" in out, out
    print("ok (5) shift column (IL / HT medians per model, capture, case; None without records); the slurm: partitions, "
          "requeue, USR1, 1:30, 160G, the captures / S-net's weights as reads, both test files on the unit-test line; its "
          "output guard under bash (new taken, own requeue in, another job and cap_t3 refused); bash -n")


# ------------------------------------------------------------------------------------------------ (6) real inputs
REAL_DIR = "IL_real_inputs_20261203"                     # laptop copy: one real record per source (sha256-checked)


def real_night():
    """NIGHT in the job; otherwise the laptop copy holding ONE real input per source the job reads, in NIGHT's layout:
    cap_t3 and cap_net_2 KHr_64 N 215 (records.csv, steps.csv, cap_stat.json, runs.csv, step00003.npz) and D1's
    KHk0p048_64 'first' (prep csv + held row 0 of x19 / t, the real bytes)"""
    if JOB_MODE:
        return os.environ["NIGHT"]
    q = [os.path.join(d, "solver_job_results_20261130", REAL_DIR) for d in DL]
    q = [x for x in q if os.path.isdir(x)]
    assert q, "the real inputs were not found (%s)" % REAL_DIR
    return q[0]


def test_real_inputs():
    """STANDING STEP (4th time a laptop test passed and real data failed, job 31427015): the job's own cache-build path
    on ONE real input of EACH source it reads -- a cap_t3 fire record, a cap_net_2 fire record, an R-1 (D1) record.
    The in-loop rows go through j4_iltr.build_il_cache (the function that raised in the job), checked against an
    independent read: |e|_S from j4_cap.nrmS (the writer's own S-norm, any weight layout) == the writer's norm_e_tight in
    records.csv, and om_f == w_f^2 max|d_f|^2 / |e|_S^2 field by field; the R-1 row through j4_nn._build_one (its store,
    j4_cf._fields, the prep csv's |e| check)"""
    night = real_night()
    rows = {}
    for arm in IL.ARMS_IL:
        rr, _ = IL.il_records(night, arm)
        fit = [r for r in rr if IL.fit_of(r) and r["case"] == "KHr_64" and r["N"] == 215][:2]
        assert fit, "%s: no fit record with its npz under %s" % (arm, night)
        C = IL.build_il_cache(fit, IL.seed_ranks(fit, arm), keep_x=(arm == "cap_net_2"), target="tight")
        assert C["om"].shape == (len(fit), 5) and C["A"].shape == (len(fit), 70, 70) and C["XT"].shape == (len(fit), 5, 70)
        r = sorted(fit, key=lambda x: x["rid"])[0]
        z = np.load(r["npz"], allow_pickle=False)
        F10, e, _ea, sd, w = IL.il_fields(r, "tight", z)
        nE = CAP.nrmS(e, z["w"])
        rec = [x for x in HI._rcsv(os.path.join(os.path.dirname(r["npz"]), "records.csv"))
               if x.get("step") not in (None, "") and int(x["step"]) == r["step"] and int(x["k"]) == r["k"]][0]
        rel_n = abs(nE - float(rec["norm_e_tight"])) / float(rec["norm_e_tight"])
        assert rel_n < 1e-5, (arm, nE, rec["norm_e_tight"])          # the writer's float64 vs the stored float32 e, dt
        i = C["rids"].index(r["rid"])
        wf = np.asarray(z["w"], np.float64).reshape(-1)
        om = wf ** 2 * sd ** 2 / nE ** 2
        assert np.allclose(C["om"][i], om, rtol=1e-12, atol=0), (C["om"][i], om)
        assert np.all(np.isfinite(C["A"][i])) and np.all(np.isfinite(C["XT"][i])) and 0 < C["kq"][i] < 1
        rows[arm] = dict(rid=r["rid"], w_stored_shape=tuple(z["w"].shape), norm_rel=rel_n)
    SF = IL.SF
    SF.with_roles()
    run = os.path.join(night, "d1", "prep", "first", "KHk0p048_64")
    specs = [run + "=first"]
    recs = IL.JD.load(IL.JD.parse_sources(specs))
    r1 = [x for x in recs if x["sp"] == "held" and x["row"] == 0][0]
    IL.CF._init(specs, None, {}, {r1["rid"]: 0}, [], None)
    rid, X, T, om1, A1, XT1, kq1 = NN._build_one(r1)
    assert X.shape == (20000, 70) and om1.shape == (5,) and A1.shape == (70, 70) and XT1.shape == (5, 70)
    W = IL.closed_form_multi([(dict(om=om1[None], A=A1[None], XT=XT1[None]), 1.0), (C, 1.0)])[0]
    assert W.shape == (5, 70) and np.all(np.isfinite(W))
    print("ok (6) REAL INPUTS, one per source (%s): cap_t3 and cap_net_2 fire records through build_il_cache (stored w "
          "shape %s, om == w_f^2 sd_f^2 / |e|_S^2 with |e|_S from j4_cap.nrmS == records.csv's norm_e_tight to %.1e / "
          "%.1e); the D1 (R-1) record through j4_nn._build_one (%s); a pooled closed form over the three sources" % (
              night, rows["cap_t3"]["w_stored_shape"], rows["cap_t3"]["norm_rel"], rows["cap_net_2"]["norm_rel"], rid))


def main():
    root = tempfile.mkdtemp(prefix="j4iltr_test_")
    try:
        test_real_inputs()
        d, dp = real_record()
        night, caps, il = test_records(root, d, dp)
        test_target(caps, il)
        test_cache(il)
        test_shift_and_slurm(root)
        test_fit_and_score(il)
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
