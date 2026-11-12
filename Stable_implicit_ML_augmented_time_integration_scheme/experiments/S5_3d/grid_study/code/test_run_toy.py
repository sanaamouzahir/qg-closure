"""test_run_toy.py -- laptop tests of the grid-study RUN side (11 Nov late fixes), on the shared toy fixture.

    <python with jax> -B test_run_toy.py OLD_GRID_STUDY_PY SCRATCH_DIR
OLD_GRID_STUDY_PY: grid_study.py at 4fc44291 (git show 4fc44291:<path> > file), for the bit-identity proof.
Tests:
  1. bit identity: every OLD output (scalars except wall_s, every spectra.npz array, full fields, counters, GMRES summary)
     of the new code equals the old code's, bit for bit, on the toy (TGV 32^3 full, KH 64^3 full);
  2. resume: a run stopped after 7 steps and resumed equals the uninterrupted run bit for bit (scalars except wall_s,
     spectra, fields, checkpoint state) and has the same counters, ledger and labelled solves; 2 segments, wall cumulative;
  3. guard: --nan-at -> exit 3 + guard_stopped.json; a second call skips (exit 3, outputs untouched); --retry-guard runs;
  4. every new scalar and spectrum against an independent numpy computation on a toy field; Parseval; sol + dil = total;
     mode counts against a direct count; numpy path of the shared routine == the run's jax path; KH slab = row mean;
  5. check_outputs PASS on every completed toy run.
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
os.environ["GS_TREE"] = SI                                   # old and new code reuse THIS tree's ark3 / ledger3d
import toy_fixture as tf                                     # noqa: E402

OLD_SCALARS_SKIP = ("wall_s",)


def load_old(path):
    spec = importlib.util.spec_from_file_location("gs_old", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def same_run(d1, d2, old_only_keys=None, skip=OLD_SCALARS_SKIP):
    """bitwise comparison of two run dirs on the keys of d1 (or old_only_keys)"""
    r1, r2 = json.load(open(os.path.join(d1, "scalars.json"))), json.load(open(os.path.join(d2, "scalars.json")))
    assert len(r1) == len(r2), (len(r1), len(r2))
    for a, b in zip(r1, r2):
        for k, v in a.items():
            if k in skip:
                continue
            assert b[k] == v or (isinstance(v, float) and math.isnan(v) and math.isnan(b[k])), (d2, a["step"], k, v, b[k])
    s1, s2 = np.load(os.path.join(d1, "spectra.npz")), np.load(os.path.join(d2, "spectra.npz"))
    for k in s1.files:
        assert k in s2.files, k
        assert s1[k].shape == s2[k].shape and s1[k].tobytes() == s2[k].tobytes(), ("spectra differ", k)
    for f in sorted(os.listdir(d1)):
        if f.startswith("field_"):
            assert open(os.path.join(d1, f), "rb").read() == open(os.path.join(d2, f), "rb").read(), ("field differs", f)
    q1, q2 = json.load(open(os.path.join(d1, "result.json"))), json.load(open(os.path.join(d2, "result.json")))
    for k in ("status", "steps_done", "n_total", "complete", "solver_counters", "gmres_iters_per_solve"):
        assert q1[k] == q2[k], (k, q1[k], q2[k])
    return r1, r2, s1, s2, q1, q2


def test_bit_identity(old_py, root):
    gs = tf.install(tf.load_gs())
    go = tf.install(load_old(old_py))
    for case, N in (("TGV", 32), ("KH", 64)):
        assert tf.run_one(go, os.path.join(root, "old"), case, N) == 0
        assert tf.run_one(gs, os.path.join(root, "new"), case, N) == 0
        tag = "%s_N%d_dtx1" % (case, N)
        same_run(os.path.join(root, "old", tag), os.path.join(root, "new", tag))
    print("PASS 1 bit identity: old outputs unchanged (TGV 32^3, KH 64^3)")
    return gs


def test_resume(gs, root):
    a, b = os.path.join(root, "uninterrupted"), os.path.join(root, "resumed")
    assert tf.run_one(gs, a, "TGV", 32) == 0
    assert tf.run_one(gs, b, "TGV", 32, max_steps=7) == 0
    assert tf.run_one(gs, b, "TGV", 32) == 0
    da, db = os.path.join(a, "TGV_N32_dtx1"), os.path.join(b, "TGV_N32_dtx1")
    r1, r2, s1, s2, q1, q2 = same_run(da, db)
    assert np.load(os.path.join(da, "work", "ckpt.npy")).tobytes() == np.load(os.path.join(db, "work", "ckpt.npy")).tobytes()
    assert q1["ledger"]["counts"] == q2["ledger"]["counts"], "ledger differs after resume"
    assert json.load(open(os.path.join(da, "solves.json")))["rows"] == json.load(open(os.path.join(db, "solves.json")))["rows"]
    assert q1["n_segments"] == 1 and q2["n_segments"] == 2, (q1["n_segments"], q2["n_segments"])
    sg = q2["segments"]
    n = gs.schedule("TGV", 32)["n_total"]
    assert sg[0]["start_step"] == 0 and sg[0]["end_step"] == 7 and sg[1]["start_step"] == 7 and sg[1]["end_step"] == n, sg
    assert q2["wall_s"] >= sg[0]["wall_s"] + q2["wall_s_this_segment"] - 1e-6, "wall not cumulative"
    assert q2["profile"]["steps"] + 2 >= q1["profile"]["steps"], "profile sums not carried"   # 1 compile step / segment
    walls = [r["wall_s"] for r in r2]
    assert all(y >= x for x, y in zip(walls, walls[1:])), "scalars wall_s not monotone across the resume"
    led = q1["ledger"]
    assert led["totals_by_key"]["f"] == q1["solver_counters"]["n_f"] == 4 * n and led["totals_by_key"]["solve_r"] == 3 * n
    assert set(led["not_applicable"]) == {"picard_passes", "J_f", "accepted", "rejected", "pieces", "depth"}
    print("PASS 2 resume: bitwise equal to the uninterrupted run; counters, ledger, solves carried; 2 segments")


def test_guard(gs, root):
    g = os.path.join(root, "guard")
    assert tf.run_one(gs, g, "TGV", 32, nan_at=5) == 3
    d = os.path.join(g, "TGV_N32_dtx1")
    assert os.path.exists(os.path.join(d, "guard_stopped.json"))
    m0 = os.path.getmtime(os.path.join(d, "result.json"))
    assert tf.run_one(gs, g, "TGV", 32) == 3, "guard-stopped run was retried"
    assert os.path.getmtime(os.path.join(d, "result.json")) == m0
    assert tf.run_one(gs, g, "TGV", 32, retry_guard=True) == 0
    assert not os.path.exists(os.path.join(d, "guard_stopped.json"))
    print("PASS 3 guard: marker written, requeue skips, --retry-guard runs")


def _bin(e, N):
    """independent shell binning: explicit integer wavenumbers, numpy add.at"""
    k = np.array([i if i < N - N // 2 else i - N for i in range(N)])
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    sh = np.rint(np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)).astype(int)
    out = np.zeros(int(math.ceil(math.sqrt(3.0) * N / 2.0)) + 2)
    np.add.at(out, sh.ravel(), np.real(e).ravel())
    return out, (kx, ky, kz)


def test_new_quantities(gs):
    import jax.numpy as jnp
    g, R = tf.GAS
    for case, N in (("KH", 32), ("KH", 128)):
        cx, prob, _ = gs.build(case, N, None)
        scal, spec, meta = gs.make_diag(cx, case, N)
        u = np.asarray(cx.S.u)
        fu = np.asarray(prob._f(cx.S.u))
        s = {k: float(v) for k, v in scal(cx.S.u, 1e-3, prob._f(cx.S.u)).items()}
        p = {k: np.asarray(v) for k, v in spec(cx.S.u).items()}
        rho, v = u[0], u[1:4] / u[0]
        pr = (g - 1.0) * (u[4] - 0.5 * rho * np.sum(v * v, axis=0))
        T = pr / (rho * R)
        # A1
        for i, ax in enumerate("xyz"):
            assert abs(s["mom_mean_" + ax] - u[1 + i].mean()) <= 1e-14 * max(1.0, abs(u[1 + i]).mean()), ax
        lap = sum(np.roll(u, -1, axis=a) - 2 * u + np.roll(u, 1, axis=a) for a in (1, 2, 3)) * N ** 2
        assert abs(s["dmass_dt"] - tf.nu(N) * lap[0].mean()) <= 1e-12 and np.allclose(fu, tf.nu(N) * lap, rtol=1e-12, atol=1e-12)
        # B8 spectra: independent numpy
        F = lambda a: np.fft.fftn(a) / N ** 3                                            # noqa: E731
        vh = np.stack([F(v[i]) for i in range(3)])
        eu, (kx, ky, kz) = _bin(0.5 * np.sum(np.abs(vh) ** 2, axis=0), N)
        K = np.stack([kx, ky, kz]).astype(float)
        k2 = np.sum(K * K, axis=0)
        kdv = np.sum(K * vh, axis=0)
        vdil = np.where(k2 > 0, K * kdv / np.where(k2 > 0, k2, 1.0), 0.0)                # Helmholtz projection
        vsol = vh - vdil
        s_ent = (R / (g - 1.0)) * np.log(pr / rho ** g)
        ref = dict(E_u=eu, E_u_dil=_bin(0.5 * np.sum(np.abs(vdil) ** 2, axis=0), N)[0],
                   E_u_sol=_bin(0.5 * np.sum(np.abs(vsol) ** 2, axis=0), N)[0],
                   E_p=_bin(0.5 * np.abs(F(pr - pr.mean())) ** 2, N)[0],
                   E_entropy=_bin(0.5 * np.abs(F(s_ent - s_ent.mean())) ** 2, N)[0],
                   E_Etot=_bin(0.5 * np.abs(F(u[4] - u[4].mean())) ** 2, N)[0],
                   E_mom=_bin(0.5 * sum(np.abs(F(u[i])) ** 2 for i in (1, 2, 3)), N)[0])
        for k, r in ref.items():
            assert np.allclose(p[k], r, rtol=1e-11, atol=1e-13 * r.sum()), (k, N, np.max(np.abs(p[k] - r)))
        # enstrophy with spectral derivatives: curl in physical space after the inverse FFT (complex at Nyquist)
        dv = [[np.fft.ifftn(2j * np.pi * K[j] * vh[i]) * N ** 3 for j in range(3)] for i in range(3)]
        om = [dv[2][1] - dv[1][2], dv[0][2] - dv[2][0], dv[1][0] - dv[0][1]]
        ens = float(np.mean(sum(np.abs(o) ** 2 for o in om)))
        assert abs(p["enstrophy_spectral"] - ens) <= 1e-11 * ens, (p["enstrophy_spectral"], ens)
        # Parseval, sol + dil, mode counts
        assert abs(p["E_u"].sum() - 0.5 * np.mean(np.sum(v * v, axis=0))) <= 1e-12 * p["E_u"].sum()
        assert np.allclose(p["E_u_sol"] + p["E_u_dil"], p["E_u"], rtol=0, atol=1e-13 * p["E_u"].sum())
        mc = np.zeros_like(eu)
        for a_ in range(N):
            for b_ in range(N):
                for c_ in range(N) if N <= 32 else ():
                    ka = [x if x < N - N // 2 else x - N for x in (a_, b_, c_)]
                    mc[int(round(math.sqrt(sum(q * q for q in ka))))] += 1
        if N <= 32:
            assert np.array_equal(mc, np.asarray(meta["mode_count"])), "mode count != triple-loop count"
        assert int(np.asarray(meta["mode_count"]).sum()) == N ** 3
        # the numpy path of the shared routine (postprocess) == the run's jax path
        npsp = gs.shell_spectra(np, u, g, R, gs.shell_grid(np, N))
        for k in gs.SHELL_KEYS:
            assert np.allclose(npsp[k], p[k], rtol=1e-12, atol=1e-14 * max(1e-300, float(np.abs(p[k]).sum()))), k
        assert abs(npsp["enstrophy_spectral"] - p["enstrophy_spectral"]) <= 1e-12 * ens
        # B5 slab: the mean of the per-row 1-D spectra over the slab rows; bounds recorded
        for lab, j0, j1, tgt, cov in gs.kh_slab_rows(N):
            for nm, fld in (("u", v[0]), ("T", T)):
                rowsp = [np.mean(np.abs(np.fft.rfft(fld[:, j, :] - fld[:, j, :].mean(axis=0), axis=0) / N) ** 2, axis=1)
                         for j in range(j0, j1)]
                ref1 = np.mean(rowsp, axis=0)
                assert np.allclose(p["E1x_slab_%s_%s" % (nm, lab)], ref1, rtol=1e-12, atol=1e-14 * ref1.max())
            if N >= 64:
                assert abs(cov[0] - tgt[0]) < 1e-15 and abs(cov[1] - tgt[1]) < 1e-15, (N, tgt, cov)
            assert (j1 - j0) == max(1, N // 64), (N, j0, j1)
        assert np.array_equal(np.asarray(meta["kh_slab_rows"]), [[j0, j1] for _, j0, j1, _, _ in gs.kh_slab_rows(N)])
    print("PASS 4 new quantities vs independent numpy (A1, B8, enstrophy_spectral, Parseval, sol+dil, mode counts, "
          "numpy path == jax path, B5 slab)")


def test_checker(root):
    import check_outputs as co
    dirs = [os.path.join(dp) for dp, dn, fn in os.walk(root) if "result.json" in fn and
            json.load(open(os.path.join(dp, "result.json"))).get("complete") and "old" not in dp.split(os.sep)]
    bad = {d: co.check(d) for d in dirs}
    assert all(not b for b in bad.values()), {d: b for d, b in bad.items() if b}
    print("PASS 5 checker: %d completed toy runs" % len(dirs))


if __name__ == "__main__":
    old_py, root = sys.argv[1], sys.argv[2]
    os.makedirs(root, exist_ok=True)
    assert not os.listdir(root), "SCRATCH_DIR must be empty"
    gs = test_bit_identity(old_py, root)
    test_resume(gs, root)
    test_guard(gs, root)
    test_new_quantities(gs)
    test_checker(root)
    print("ALL RUN-SIDE TESTS PASS")
