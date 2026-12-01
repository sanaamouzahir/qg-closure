"""test_afg.py -- tiny CPU tests of job AFG (afg.py) against the real modules (j4_cf, j4_common, j4_data, t2_core,
t2_prep, v2_unroll.g7_q_in; with jax present also v2_unroll.pass_inputs and t2_prep.one_record).  Synthetic 10^3 data
made here: an arm-A-like data_r0 (record_index.csv, steps/, recs/ with u, d_tight, d_dep, d_prev, D_prev), a run_2-like
first gate-open folder (prep csvs + memmaps), and j4_cf's own fit and score on it (W/A-L1.npz, rec/A-L1.csv).
Stand-ins, in the test only: the engine (a LINEAR pass map Phi(u) = u* + A (u - u*) and numpy channels in place of the
case scheme + Ops3D + pass_inputs), the child launcher (threads in place of processes), v2_job.env_of.  Never run here:
afg.Engine (the real scheme build and phi_forward), afg.slurm.
    python test_afg.py"""
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import traceback

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
os.environ["AFG_TEST"] = "1"
import afg  # noqa: E402
import j4_cf as CF  # noqa: E402
import j4_common as JC  # noqa: E402
import j4_data as JD  # noqa: E402
import t2_core as C  # noqa: E402
import t2_prep as TP  # noqa: E402

sys.path.insert(0, afg.V2)
import v2_unroll as U  # noqa: E402  (numpy only at import)

TG = JC.TG
NG = 10
RUNGS = {"TGVL_64": [150], "TGVk0p1_64": [150], "TGVk0p2_64": [156, 165], "KHr_64": [215, 226], "TGVk0p8_64": [150],
         "TGVk0p252_64": [150], "KHk0p0336_64": [151]}
SEALED = "TGVk0p317_64"
H_, DT_ = 0.01, 0.01
CH = (math.log10(H_), 0.3, -0.2)                 # the stand-in's raw constants 19..21


def steps_of(case, N):
    return list(range(3, 20)) if (case, N) == ("TGVk0p2_64", 165) else list(range(3, 12))


def w_of(case):
    return np.random.default_rng(sum(map(ord, case))).uniform(0.5, 2.0, size=(5, 1, 1, 1))


def A_of(q, v):
    return q * (0.6 * v + 0.4 * np.roll(v, 1, axis=2))


class FakeEngine(object):
    """a linear pass map and numpy channels with the layout of v2_unroll.pass_inputs (0..4 d / max|d|, 5..9 d_prev /
    max|d|, 10..14 (u - u_n) / max, 15 conductivity, 16..18 wave speeds)"""
    kind = "fake"
    built = []

    def __init__(self, case):
        self.wp = w_of(case).reshape(-1)
        self.n_phi = 0
        self.build_s = 0.0
        FakeEngine.built.append(case)

    def set_step(self, s):
        self.us, self.q = np.asarray(s["ustar"], np.float64), float(s["q_true"])
        self.h, self.dt = float(s["h"]), float(s["dt"])

    def phi(self, u):
        self.n_phi += 1
        v = u - self.us
        return A_of(self.q, v) - v

    def q_in(self, k, qg, prev_net):
        return U.g7_q_in(k, 1.0, qg, prev_net)

    def channels(self, d, d_prev, u, un, q_in, k):
        sd = np.max(np.abs(d), axis=(1, 2, 3))
        su = np.maximum(np.max(np.abs(u - un), axis=(1, 2, 3)), 1e-300)
        b = lambda s: s[:, None, None, None]                              # noqa: E731
        ch = np.concatenate([d / b(sd), d_prev / b(sd), (u - un) / b(su), np.ones((1,) + u.shape[1:]),
                             0.5 * np.ones((3,) + u.shape[1:])], axis=0)
        c4 = np.array(list(CH) + [math.log10(max(float(q_in), 1e-3))])
        e3 = np.array([float(k), 0.0, float(round(math.log2(self.dt / self.h)))])
        return ch.astype(np.float32), sd, c4, e3

    def peak(self):
        return int(2.6e9)


def synth(root):
    """data_r0 + the run_2-like folder.  Per step: u_1 -> u_2 = u_1 + d_dep_1 (record k = 2, 'first') -> u_3 = u_2 +
    d_dep_2 (record k = 3, 'later', kept for odd n: the pairs of check a); d_dep = d_tight x (1 + 2e-3 noise)"""
    rng = np.random.default_rng(7)
    data, first = os.path.join(root, "data_r0"), os.path.join(root, "run_2")
    for d in (os.path.join(data, "steps"), os.path.join(data, "recs"), os.path.join(first, "prep")):
        os.makedirs(d)
    idx, firsts = [], []
    for case in sorted(RUNGS):
        k0 = 3 if case == "KHk0p0336_64" else 2
        eng = FakeEngine(case)
        for N in RUNGS[case]:
            for n in steps_of(case, N):
                us = 1.0 + 0.1 * rng.normal(size=(5, NG, NG, NG))
                q = float(rng.uniform(0.45, 0.9))
                sf = "steps/%s_N%04d_s%05d.npz" % (case, N, n)
                S = {"S_" + k: us * 0.99 for k in afg.HIST}
                np.savez(os.path.join(data, sf), ustar=us, w=w_of(case), h=H_, dt=DT_, S_t=0.1, q_true=q, **S)
                eng.set_step(dict(ustar=us, q_true=q, h=H_, dt=DT_))
                u = us + 1e-3 * rng.normal(size=us.shape)
                dprev = None
                for k in range(k0 - 1, k0 + 2):
                    dt_ = eng.phi(u)
                    dd = dt_ * (1.0 + 2e-3 * rng.normal(size=us.shape))
                    if k >= k0 and (k == k0 or n % 2 == 1):
                        rf = "recs/%s_N%04d_s%05d_k%02d.npz" % (case, N, n, k)
                        np.savez(os.path.join(data, rf), u=u, d_tight=dt_, d_dep=dd, d_prev=dprev, D_prev=dprev)
                        w = w_of(case)
                        r = dict(rid="%s|%d|%d|%d|netoff|0" % (case, N, n, k), case=case, rung=N, n=n, k=k,
                                 q_phi=C.nrm(dd, w) / C.nrm(dprev, w), step_file=sf, rec_file=rf, ch19=CH[0], ch20=CH[1],
                                 ch21=CH[2], ch22=0.0, ch23=float(k), ch24=0.0, ch25=0.0,
                                 c7_rel=afg.rel2(dt_, dd))
                        idx.append(r)
                        if k == k0:
                            firsts.append((r, eng.wp))
                    u, dprev = u + dd, dd
    for n in (3, 4):                                     # the sealed case: index rows whose files do NOT exist
        idx.append(dict(rid="%s|150|%d|2|netoff|0" % (SEALED, n), case=SEALED, rung=150, n=n, k=2, q_phi=0.5,
                        step_file="steps/%s_x.npz" % SEALED, rec_file="recs/%s_x.npz" % SEALED, ch19=0, ch20=0, ch21=0,
                        ch22=0, ch23=2.0, ch24=0.0, ch25=0.0, c7_rel=0.0))
    C.write_csv(os.path.join(data, "record_index.csv"), idx)
    with open(os.path.join(first, "prep", "%s.csv" % SEALED), "w") as fh:
        fh.write("THIS FILE MUST NEVER BE READ\n")
    cnt = {"fit": 0, "held": 0}
    for r, _ in firsts:
        r["_sp"] = C.split_of(r["n"])
        r["_row"] = cnt[r["_sp"]]
        cnt[r["_sp"]] += 1
    mm = {sp: (np.lib.format.open_memmap(os.path.join(first, "x19_%s.npy" % sp), "w+", np.float32, (n, 19, NG, NG, NG)),
               np.lib.format.open_memmap(os.path.join(first, "t_%s.npy" % sp), "w+", np.float64, (n, 5, NG, NG, NG)))
          for sp, n in cnt.items()}
    per = {}
    for r, wp in firsts:
        s, z = np.load(os.path.join(data, r["step_file"])), np.load(os.path.join(data, r["rec_file"]))
        eng = FakeEngine(r["case"])
        eng.set_step(s)
        u, d, dp, us, w = z["u"], z["d_tight"], z["d_prev"], s["ustar"], s["w"]
        nd, nDp = C.nrm(d, w), C.nrm(z["D_prev"], w)
        qg = nd / nDp
        x19, sd, c4, e3 = eng.channels(d, dp, u, s["S_u"], qg, r["k"])
        e = us - u - d
        t = e / sd[:, None, None, None]
        mm[r["_sp"]][0][r["_row"]] = x19
        mm[r["_sp"]][1][r["_row"]] = t
        o = dict(rid=r["rid"], case=r["case"], N=r["rung"], step=r["n"], k=r["k"], split=r["_sp"], row=r["_row"],
                 q_k=float(r["q_phi"]), band=TG.band_of(float(r["q_phi"])) or "", nd=nd, ne=C.nrm(e, w),
                 qhat=C.nrm(e, w) / C.nrm(e + d, w), ncell=float(NG ** 3), qg=qg, q_in=qg,
                 r_zm_floor=C.mean_floor(e, w), dev_ch19_21=0.0, w_rel=0.0)
        for n_, v in (("sd", sd), ("w", w.reshape(-1)), ("ss", np.sum(t.reshape(5, -1) ** 2, axis=1)), ("c4", c4),
                      ("e3", e3)):
            for i, x in enumerate(v):
                o["%s%d" % (n_, i)] = float(x)
        per.setdefault(r["case"], []).append(o)
    for a, b in mm.values():
        a.flush()
        b.flush()
    del mm
    for c, rs in per.items():
        C.write_csv(os.path.join(first, "prep", "%s.csv" % c), rs, TP.PREP_COLS)
    json.dump(dict(n=cnt, shape=[5, NG, NG, NG]), open(os.path.join(first, "plan.json"), "w"))
    FakeEngine.built = []
    return data, first, len(firsts)


class ThreadChild(object):
    """a child 'process' = afg.main(argv) in a thread (the engine is the stand-in)"""
    log = []

    def __init__(self, cmd, env, log):
        assert cmd[2].endswith("afg.py") and cmd[3] == "case", cmd
        assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false" and float(env["XLA_PYTHON_CLIENT_MEM_FRACTION"]) <= 0.92
        ThreadChild.log.append(cmd[3:])
        self.rc = None
        self.t = threading.Thread(target=self.run, args=(cmd[3:],))
        self.t.start()

    def run(self, argv):
        try:
            self.rc = afg.main(argv)
        except SystemExit as ex:
            self.rc = ex.code if isinstance(ex.code, int) else 1
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
            self.rc = 1

    def poll(self):
        return None if self.t.is_alive() else self.rc

    def terminate(self):
        pass


def ctx(root, sub, data, first, corr, update="dep"):
    return afg.Ctx(os.path.join(root, "night"), sub, first, data, corr, os.path.join(root, "no_config.json"), None, update)


def run_all(X):
    ThreadChild.log = []
    return afg.run_all(X, launch=ThreadChild, env_of=lambda X_, c: {}, poll=0.02,
                       limits=dict(card_bytes=46e9, cpus=16, mem=96e9))


def listing(d):
    out = []
    for r, _ds, fs in os.walk(d):
        out += [os.path.join(r, f) for f in fs]
    return sorted(out)


def main():
    root = tempfile.mkdtemp(prefix="afg_test_")
    try:
        return body(root)
    finally:                                             # the maps are released first (Windows keeps open files)
        import gc
        CF.G.clear()
        gc.collect()
        shutil.rmtree(root, ignore_errors=True)
        if os.path.isdir(root):
            print("NOTE: %s could not be removed" % root)


def body(root):
    afg.POLL_S = 0.02
    afg.make_engine = lambda X, case: FakeEngine(case)
    free0 = afg.free_bytes
    afg.free_bytes = lambda X: 232e12                    # the test must not depend on this machine's free space
    try:
        data, first, nfirst = synth(root)
        # ---- j4_cf's own fit and score on the first gate-open records: the corrector file and the file of check (b)
        cf = os.path.join(root, "night", "j4a", "cf")
        src = ["--src", first + "=first"]
        assert CF.main(["fit"] + src + ["--data", data, "--out", cf, "--workers", "0"]) == 0
        assert CF.main(["score"] + src + ["--out", cf, "--workers", "0"]) == 0
        corr_p = os.path.join(cf, "W", "A-L1.npz")
        bfile = JC.read_csv(os.path.join(cf, "rec", "A-L1.csv"))
        assert len(bfile) > 0 and {r["set"] for r in bfile} == {"V", "H"}

        # ---- 1. selection ranks and rows
        X = ctx(root, "afg", data, first, corr_p)
        P = afg.build_plan(X)
        assert len(P["recs"]) == nfirst and SEALED not in P["cases"] and P["sealed_not_read"] == [SEALED]
        assert sorted(P["cases"]) == sorted(RUNGS) and all(r["case"] != SEALED for r in P["recs"])
        for case, Ns in RUNGS.items():
            for N in Ns:
                g = sorted([r for r in P["recs"] if (r["case"], r["N"]) == (case, N)], key=lambda r: r["step"])
                assert [r["step"] for r in g] == steps_of(case, N) and [r["rank"] for r in g] == list(range(len(g)))
                assert [r["rank"] for r in g if r["sel_after2"]] == list(range(0, len(g), 2))
                assert [r["rank"] for r in g if r["sel_after1"]] == list(range(0, len(g), 8))
        for st in afg.STAGES:
            for sp in afg.SPLITS:
                rw = [r["row_" + st] for r in P["recs"] if r["sel_" + st] and r["split"] == sp]
                assert rw == list(range(P["cnt"][st][sp])), (st, sp)
                assert all((r["split"] == "held") == (r["step"] % 5 == 0) for r in P["recs"])
        assert P["n_arr"] == dict(after1=sum(math.ceil(len(steps_of(c, N)) / 8.0) for c in RUNGS for N in RUNGS[c]),
                                  after2=sum(math.ceil(len(steps_of(c, N)) / 2.0) for c in RUNGS for N in RUNGS[c]))
        assert P["need"] == sum(P["n_arr"].values()) * NG ** 3 * 116
        assert {r["set"] for r in P["recs"] if r["case"] == "TGVk0p252_64"} == {"H"}
        assert {r["set"] for r in P["recs"] if r["case"] == "KHr_64"} == {"fit", "V"}
        assert dict((c, N) for c, N, _a, _b in P["smoke"]).keys() == {"TGVk0p2_64", "KHr_64"}
        assert all(na >= 1 and nb >= 1 for _c, _N, na, nb in P["smoke"])
        # the real job's counts (run_2's prep csvs, laptop copy J4_inventory_20261130/run2_first): 1,402 + 380 arrays
        assert (1402 + 380) * 64 ** 3 * afg.REC_BYTES_PER_CELL == 54188310528 < afg.MAX_BYTES
        print("ok 1 selection: %d records, after1 %d, after2 %d; ranks 0, 8, 16 / 0, 2, 4; rows 0..n-1 per split; "
              "sealed case not read; smoke rungs %s" % (nfirst, P["n_arr"]["after1"], P["n_arr"]["after2"],
                                                        [(c, N) for c, N, _a, _b in P["smoke"]]))

        # ---- 2. the size rule, and refusal without a write
        ok, _ = afg.size_check(54.2e9, 232e12)
        assert ok
        assert not afg.size_check(55.1e9, 232e12)[0]                      # above 55 GB
        assert not afg.size_check(54.2e9, 104.9e9)[0]                     # free - 55 GB < 50 GB
        assert afg.size_check(54.2e9, 105.1e9)[0]
        assert afg.size_check(54.2e9, 60e9, on_disk=50e9)[0]              # a requeue: 5 GB still to write
        assert not afg.size_check(54.2e9, 54e9, on_disk=50e9)[0]
        mb = afg.MAX_BYTES
        afg.MAX_BYTES = 1e3
        Xr = ctx(root, "refused", data, first, corr_p)
        assert afg.main(["plan"] + Xr.args()) == afg.RC_SIZE and not os.path.exists(Xr.D)
        assert run_all(Xr) == afg.RC_SIZE and ThreadChild.log == []
        assert [f for f in listing(Xr.D) if not f.endswith(".log")] == [], listing(Xr.D)
        afg.MAX_BYTES = mb
        afg.free_bytes = lambda X: 104e9                 # free - 55 GB < 50 GB: refused as well, nothing written
        assert afg.main(["plan"] + Xr.args()) == afg.RC_SIZE and run_all(Xr) == afg.RC_SIZE and not os.path.exists(Xr.D)
        afg.free_bytes = lambda X: 232e12
        assert free0(Xr) > 0
        print("ok 2 size rule: > 55 GB refused, (free - 55 GB) < 50 GB refused, nothing written, no child started")

        # ---- 3. dry run: the plan printed, nothing written
        Xd = ctx(root, "dry", data, first, corr_p)
        assert afg.main(["dry"] + Xd.args()) == 0 and not os.path.exists(Xd.D)
        print("ok 3 dry: rc 0, no file")

        # ---- 4. sealed cases
        for bad in (SEALED, "HITpr0p01_64"):
            try:
                afg.case_cmd(X, bad)
                raise AssertionError("sealed case accepted")
            except SystemExit as ex:
                assert "sealed" in str(ex)
        try:
            afg.guard_path("steps/%s_N0150_s00003.npz" % SEALED)
            raise AssertionError("sealed path accepted")
        except SystemExit:
            pass
        try:
            afg.guard_case("NEWCASE_64")
            raise AssertionError("unknown case accepted")
        except SystemExit:
            pass
        print("ok 4 sealed: case / path refused; an unknown case stops (j4_common.role_of)")

        # ---- 5. the algebra on one record, linear Phi
        p = next(r for r in P["recs"] if r["case"] == "KHr_64" and r["next_rec_file"] and r["sel_after1"])
        ld = lambda f: np.load(os.path.join(data, f))                    # noqa: E731
        s, z, zn = ld(p["step_file"]), ld(p["rec_file"]), ld(p["next_rec_file"])
        eng = FakeEngine("KHr_64")
        none = afg.Corrector("none")
        row, out, why = afg.after_fire(eng, none, p, s, z, zn, "dep")
        assert not why, why
        # check (a) identity: c = 0 and the twin's own update give the stored record of pass k + 1 exactly
        assert row["a_dev_u"] == 0.0 and row["a_dev_d"] == 0.0 and row["a_dev_u_dep"] == 0.0, row
        assert row["a_dev_u_tight"] > 1e-8 and abs(row["r_fire"] - 1.0) < 1e-15
        f1 = out["after1"]
        us, w = s["ustar"], s["w"]
        assert np.array_equal(f1["t"], (us - zn["u"] - zn["d_tight"]) / f1["sd"][:, None, None, None])
        assert np.array_equal(f1["sd"], np.max(np.abs(zn["d_tight"]), axis=(1, 2, 3)))
        assert np.array_equal(f1["x19"][5:10], (z["d_dep"] / f1["sd"][:, None, None, None]).astype(np.float32))
        assert abs(row["qg_j1"] - C.nrm(zn["d_tight"], w) / C.nrm(z["d_dep"], w)) < 1e-15 and row["q_in_j1"] == row["qg_j1"]
        rowt, _o, _w = afg.after_fire(eng, none, p, s, z, zn, "tight")
        assert rowt["a_dev_u"] > 1e-8 and rowt["a_dev_u_over_d"] > 1e-4          # the tight update is NOT the twin's
        # with the corrector: the states, the targets, the rates, the secant
        corr = afg.Corrector(corr_p)
        assert corr.nch == 10 and len(corr.t["cols"]) == 70 and corr.t["a_in"] == "max" and corr.t["s_out"] == "max"
        for upd in ("dep", "tight"):
            row, out, why = afg.after_fire(eng, corr, p, s, z, zn, upd)
            assert not why, why
            u, dt_, dd = z["u"], z["d_tight"], z["d_dep"]
            du = dd if upd == "dep" else dt_
            sd = np.max(np.abs(dt_), axis=(1, 2, 3))
            x10 = TG.feat_fields(dt_, z["d_prev"], sd).astype(np.float32).astype(np.float64)
            Wz = np.load(corr_p)
            c = TG.apply_full(x10, _w190(Wz), Wz["sigma"][0] * sd)       # an independent route (t1_geom.apply_full)
            e0 = us - u - dt_
            assert abs(row["r_fire"] - C.nrm(e0 - c, w) / C.nrm(e0, w)) < 1e-12
            u1 = u + du + c
            eng.set_step(s)
            d1 = eng.phi(u1)
            u2 = u1 + d1
            d2 = eng.phi(u2)
            f1, f2 = out["after1"], out["after2"]
            b = lambda v: v[:, None, None, None]                         # noqa: E731
            assert np.allclose(f1["t"] * b(f1["sd"]), us - u1 - d1, rtol=0, atol=1e-15)
            assert np.allclose(f2["t"] * b(f2["sd"]), us - u2 - d2, rtol=0, atol=1e-15)
            assert np.allclose(f1["x19"][0:5], (d1 / b(f1["sd"])).astype(np.float32))
            assert np.allclose(f1["x19"][5:10], (du / b(f1["sd"])).astype(np.float32))
            assert np.allclose(f2["x19"][5:10], (d1 / b(f2["sd"])).astype(np.float32))
            assert abs(row["rate_j1"] - C.nrm(d1, w) / C.nrm(dt_, w)) < 1e-13
            assert abs(row["rate_j2"] - C.nrm(d2, w) / C.nrm(d1, w)) < 1e-13
            assert abs(row["qg_j1"] - C.nrm(d1 + c, w) / C.nrm(du + c, w)) < 1e-12
            assert row["q_in_j1"] == min(1.0, row["qg_j1"]) and row["q_in_j2"] == row["rate_j2"]
            assert f1["k"] == p["k"] + 1 and f2["k"] == p["k"] + 2 and f1["e3"][0] == p["k"] + 1
            if upd == "tight":                           # u_(k+1) - u* = -(e_k - c): e_(k+1) = A (e_k - c)
                assert abs(row["ne_j1"] - C.nrm(A_of(eng.q, e0 - c), w)) < 1e-12 * row["ne_j1"]
            assert abs(row["ne_j2"] - C.nrm(A_of(eng.q, us - u1 - d1), w)) < 1e-9 * row["ne_j2"]   # the plain map
            assert row["band_j2"] == afg.band_e(row["rate_j2"])
        assert [afg.band_e(q) for q in (0.39, 0.4, 0.59, 0.6, 0.99, 1.0, math.nan)] == \
            ["other", "0.4-0.6", "0.4-0.6", "0.6-1", "0.6-1", "other", "other"]
        print("ok 5 algebra: c = 0 with the twin's update reproduces the stored pass k + 1 record exactly (u and d); the "
              "tight update does not (u dev / |d| %.1e); states, targets, d_prev, rates, secant as specified for both "
              "updates; r at the fire equals an independent route" % rowt["a_dev_u_over_d"])

        # ---- 6. the whole job (threads for children): smoke first, then the rest, report
        opened = []
        mk0 = np.lib.format.open_memmap

        def mk(*a, **k):                                 # creations only (np.load's 'r' / 'r+' maps pass through)
            if k.get("mode", a[1] if len(a) > 1 else "r+") == "w+":
                opened.append(a[0])
            return mk0(*a, **k)
        np.lib.format.open_memmap = mk
        rungs_run = []
        dr0 = afg.do_rung

        def dr(X_, eng_, corr_, rows, *a, **k):
            rungs_run.append((rows[0]["case"], rows[0]["N"]))
            return dr0(X_, eng_, corr_, rows, *a, **k)
        afg.do_rung = dr
        assert run_all(X) == 0, "the job failed"
        assert len(opened) == 8 and os.path.exists(X.p("done", "DONE")), opened
        sm = dict((c, N) for c, N, _a, _b in P["smoke"])
        assert [(a[a.index("--case") + 1], int(a[a.index("--smoke-rung") + 1])) for a in ThreadChild.log[:2]] == \
            sorted(sm.items(), key=lambda x: [c for c, _ in afg.SX3].index(x[0]))
        assert set(rungs_run[:2]) == set(sm.items()), rungs_run[:4]       # the two smoke rungs before anything else
        assert sorted(rungs_run) == sorted((c, N) for c in RUNGS for N in RUNGS[c])
        chk = json.load(open(X.p("report", "checks.json")))
        nb = sum(1 for r in bfile if r["iteration"] == "first")
        npair = sum(1 for r in P["recs"] if r["next_rec_file"])
        assert chk["ok"] and chk["records"] == nfirst and chk["a"]["pairs"] == chk["a"]["compared"] == npair > 0
        assert chk["a"]["max_dev_u"] == 0.0 and chk["a"]["max_dev_d_rel_d"] == 0.0
        assert chk["b"]["compared"] == chk["b"]["rows_in_file_first"] == nb > 0 and chk["b"]["max_dev"] <= 1e-8, chk["b"]
        assert chk["c"]["arrays"] == sum(P["n_arr"].values()) and chk["c"]["max_ne_dev"] <= CF.NE_TOL
        assert chk["c"]["layout_rows"] == P["cnt"] and chk["n_flagged"] == 0 and chk["engines"] == ["fake"]
        sc = JC.read_csv(X.p("report", "afg_scalars.csv"))
        assert len(sc) == nfirst and all(r["corrector"] == corr_p and r["corrector_sha256"] == afg.sha_file(corr_p)
                                         and r["update"] == "dep" for r in sc)
        ref = {r["rid"]: float(r["r"]) for r in bfile}
        dev = max(abs(float(r["r_fire"]) - ref[r["rid"]]) for r in sc if r["rid"] in ref)
        assert dev <= 1e-8, dev
        for col in ("r_fire", "ne_fire", "r_j1", "ne_j1", "rate_j1", "r_j2", "ne_j2", "rate_j2", "q_k", "qhat_prep"):
            assert all(math.isfinite(float(r[col])) for r in sc), col
        assert max(float(r["ne_fire_prep_rel_dev"]) for r in sc) <= 1e-9
        pj = json.load(open(X.p("report", "processes.json")))
        assert pj["n"] == 7 and pj["by_cpu"] == 7 and pj["device_peak_bytes"] == int(2.6e9)
        print("ok 6 job: smoke rungs %s first, then all %d rungs; a pairs %d dev 0; b %d rows of j4_cf's A-L1.csv, largest "
              "|r - r_ref| %.1e; c %d arrays, largest |e|_S deviation %.1e" % (
                  sorted(sm.items()), len(rungs_run), npair, nb, dev, chk["c"]["arrays"], chk["c"]["max_ne_dev"]))

        # ---- 7. the memmap layout is Test 2's: read by j4_data / hn_data as they are
        for st, j in (("after1", 1), ("after2", 2)):
            run = X.p(st)
            assert sorted(f for f in os.listdir(run) if f.endswith(".npy")) == ["t_fit.npy", "t_held.npy", "x19_fit.npy",
                                                                               "x19_held.npy"]
            for sp in afg.SPLITS:
                a, b_ = np.load(os.path.join(run, "x19_%s.npy" % sp), mmap_mode="r"), np.load(
                    os.path.join(run, "t_%s.npy" % sp), mmap_mode="r")
                f0 = np.load(os.path.join(first, "x19_%s.npy" % sp), mmap_mode="r")
                assert a.dtype == np.float32 == f0.dtype and b_.dtype == np.float64
                assert a.shape == (P["cnt"][st][sp], 19, NG, NG, NG) and b_.shape == (P["cnt"][st][sp], 5, NG, NG, NG)
                assert a.shape[1:] == f0.shape[1:]
            hdr = open(os.path.join(run, "prep", "KHr_64.csv")).readline().strip().split(",")
            assert hdr[:len(TP.PREP_COLS)] == list(TP.PREP_COLS) == open(os.path.join(
                first, "prep", "KHr_64.csv")).readline().strip().split(",")
            recs = JD.load(JD.parse_sources([run + "=later"]))
            assert len(recs) == P["n_arr"][st] and {"fit", "H"} <= {r["set"] for r in recs} <= {"fit", "V", "H"}
            assert all(r["set"] == JC.set_of(r["case"], r["step"]) and (r["set"] == "H") == (r["case"] in JC.HSET)
                       for r in recs)
            store = JD.open_store(JD.parse_sources([run + "=later"]))
            by = {r["rid"]: r for r in sc}
            for r in recs:
                x19, t = store.fetch([r])
                e = np.asarray(t[0], np.float64) * r["sd"][:, None, None, None]
                CF._ne_check(r, float(np.sum(r["w"] ** 2 * np.einsum("fi,fi->f", e.reshape(5, -1), e.reshape(5, -1)))))
                src_ = by["%s|%d|%d|%d|netoff|0" % (r["case"], r["N"], r["step"], r["k"] - j)]
                assert abs(r["ne"] / float(src_["ne_j%d" % j]) - 1.0) < 1e-9 and r["e3"][0] == r["k"]
                assert np.all(np.isfinite(x19)) and float(np.max(np.abs(x19[0][:5]))) == 1.0
                # the corrector re-applied from the STORED channels gives the csv's r at j
                c = corr.apply(x19[0][:15], r["sd"], r["w"], r["nd"], r["q_k"])
                assert abs(C.nrm(e - c, r["w"]) / r["ne"] - float(src_["r_j%d" % j])) < 1e-8
            ix = JC.read_csv(os.path.join(run, "index.csv"))
            assert len(ix) == len(recs) and {r["rid"] for r in ix} == {r["rid"] for r in recs}
        print("ok 7 layout: x19 float32 (n, 19, ...), t float64 (n, 5, ...), prep columns = t2_prep.PREP_COLS; j4_data.load "
              "and the store read every record; |e|_S from the memmap passes j4_cf._ne_check; r at j = 1, 2 reproduced "
              "from the stored channels")

        # ---- 8. tables d and e against the scalars
        med = JC.read_csv(X.p("report", "afg_medians_d.csv"))
        m = next(r for r in med if r["kind"] == "case" and r["group"] == "KHr_64")
        g = [r for r in sc if r["case"] == "KHr_64"]
        for col in ("r_fire", "r_j1", "r_j2"):
            assert abs(float(m[col + "_median"]) - float(np.median([float(r[col]) for r in g]))) < 1e-12
        assert float(m["sx3_ref_fire"]) == 0.165 and float(m["sx3_ref_j1"]) == 4.37 and float(m["sx3_ref_j2"]) == 0.34
        assert sum(1 for r in med if r["kind"] == "S-X3 rung") == 6
        bd = JC.read_csv(X.p("report", "afg_bands_e.csv"))
        a_ = next(r for r in bd if r["group"] == "all" and r["records"] == "every record")
        for b_ in ("0.4-0.6", "0.6-1", "other"):
            assert int(a_["n_" + b_]) == sum(1 for r in sc if afg.band_e(float(r["rate_j2"])) == b_)
        assert int(a_["n"]) == nfirst
        print("ok 8 tables: medians per case and for the six S-X3 rungs beside 0.165 / 4.37 / 0.34; band shares of the "
              "j = 2 rate recounted")

        # ---- 9. requeue: done markers; the memmaps are not recreated; only the missing rung is redone
        os.remove(X.p("done", "DONE"))
        os.remove(afg.marker(X, "TGVL_64", 150))
        before = {f: os.path.getmtime(f) for f in listing(X.p("done", "gen"))}
        keep = np.array(np.load(X.p("after2", "t_fit.npy"), mmap_mode="r"))
        opened[:], rungs_run[:] = [], []
        assert run_all(X) == 0
        assert opened == [] and rungs_run == [("TGVL_64", 150)], (opened, rungs_run)
        assert [a[a.index("--case") + 1] for a in ThreadChild.log] == ["TGVL_64"]
        assert all(os.path.getmtime(f) == t for f, t in before.items())
        assert np.array_equal(keep, np.load(X.p("after2", "t_fit.npy"), mmap_mode="r"))
        assert run_all(X) == 0 and ThreadChild.log == []                  # DONE already
        # a start with another corrector / update in the same folder is refused (the plan differs)
        os.remove(X.p("done", "DONE"))
        assert run_all(ctx(root, "afg", data, first, corr_p, "tight")) == afg.RC_INPUT and ThreadChild.log == []
        print("ok 9 resume: one rung redone, markers of the others untouched, no memmap created, rows identical; "
              "another update in the same folder refused")

        # ---- 10. a failing smoke stops the job: the tight update is not the twin's (check a)
        Xt = ctx(root, "afg_tight", data, first, corr_p, "tight")
        rungs_run[:] = []
        assert run_all(Xt) == afg.RC_GATE
        assert set(rungs_run) <= set(sm.items()) and not os.path.exists(Xt.p("done", "DONE"))
        assert listing(Xt.p("done", "gen")) == [] and json.load(open(Xt.p("done", "smoke.json")))["ok"] is False
        assert not os.path.exists(Xt.p("done", "smoke_go.json"))
        f = json.load(open(listing(Xt.p("done", "gen_failed"))[0]))
        assert f["checks"]["a"]["ok"] is False and f["checks"]["b"]["ok"] and f["checks"]["c"]["ok"]
        # ... and check (b) fails when the per-record file is another stencil's
        Xb = afg.Ctx(os.path.join(root, "night"), "afg_wrongb", first, data, corr_p, "x", os.path.join(cf, "rec", "LIN5.csv"))
        assert run_all(Xb) == afg.RC_GATE and json.load(open(listing(Xb.p("done", "gen_failed"))[0]))["checks"]["b"]["ok"] is False
        print("ok 10 gates: smoke fails on check a (tight update) -> exit 5, only smoke rungs ran, no go, no DONE; a "
              "wrong per-record file fails check b")
        afg.do_rung = dr0
        np.lib.format.open_memmap = mk0

        # ---- 11. the process count rule (TO_LANE_016 changes 1 and 2)
        n, info = afg.n_procs(7, 2.6e9, 6e9, card_bytes=46e9, cpus=16, mem=96e9)
        assert n == 7 and info["by_cpu"] == 7 and info["by_card"] == 7
        assert afg.n_procs(7, 2.6e9, 6e9, card_bytes=46e9, cpus=6, mem=96e9)[0] == 4          # CPUs - 2
        assert afg.n_procs(7, 10e9, 6e9, card_bytes=46e9, cpus=16, mem=96e9)[0] == 3          # 3 x 10 x 1.2 <= 42.3
        assert afg.n_procs(7, 2.6e9, 6e9, card_bytes=46e9, cpus=16, mem=40e9)[0] == 4         # 4 x 6 x 1.2 + 8 <= 40
        print("ok 11 processes: CPUs - 2, card x 0.92 / (peak x 1.2), host memory rule")

        # ---- 12. with jax: afg.t2_channels is t2_prep.one_record's channel call, bit for bit
        try:
            import jax
            jax.config.update("jax_enable_x64", True)
        except ImportError:
            print("skipped 12 (no jax here): afg.t2_channels against t2_prep.one_record")
        else:
            rng = np.random.default_rng(3)
            n3 = (5, 8, 8, 8)
            u = np.zeros(n3)
            u[0] = 1.0 + 0.05 * rng.normal(size=n3[1:])
            u[1:4] = 0.1 * rng.normal(size=(3,) + n3[1:])
            u[4] = 2.5 + 0.05 * rng.normal(size=n3[1:])
            un = u + 1e-3 * rng.normal(size=n3)
            dp = 1e-4 * rng.normal(size=n3)
            d = -0.7 * dp + 1e-5 * rng.normal(size=n3)
            us = u + d + 1e-5 * rng.normal(size=n3)
            w = rng.uniform(0.5, 2.0, size=(5, 1, 1, 1))
            kap = lambda uu: 0.2 + 0.1 * uu[0]                            # noqa: E731
            gamma, dx, k = 5.0 / 3.0, (0.1, 0.1, 0.1), 3
            qg = C.nrm(d, w) / C.nrm(dp, w)
            x19, sk, c4, e3 = afg.t2_channels(kap, gamma, dx, d, dp, u, un, H_, qg, k, DT_)
            r = dict(rid="x", case="KHr_64", N=1, step=1, k=k, split="fit", row=0, q_k=qg, band="", ch19=c4[0],
                     ch20=c4[1], ch21=c4[2], ch23=float(k), ch25=e3[2])
            x19r, t, o, why = TP.one_record(r, dict(S_u=un, ustar=us, w=w, h=H_, dt=DT_),
                                            dict(u=u, d_tight=d, d_prev=dp, D_prev=dp), w.reshape(-1), kap, gamma, dx)
            assert why == [] and x19r.dtype == np.float32 and np.array_equal(x19r, x19) and x19.shape == (19, 8, 8, 8)
            sd = np.max(np.abs(d), axis=(1, 2, 3))
            assert np.array_equal(sk, sd) and np.allclose(x19[:10], TG.feat_fields(d, dp, sd).astype(np.float32),
                                                          rtol=0, atol=2e-7)

            class E2(FakeEngine):                         # the real channel call inside the record algebra
                def channels(self, d_, dp_, u_, un_, q_in, k_):
                    return afg.t2_channels(kap, gamma, dx, d_, dp_, u_, un_, self.h, q_in, k_, self.dt)
            eng2 = E2("KHr_64")
            eng2.wp = w.reshape(-1)
            eng2.set_step(dict(ustar=us, q_true=0.6, h=H_, dt=DT_))
            f0 = afg.stage_of(eng2, afg.Corrector(corr_p), us, un, w, u, d, dp, k, qg, qg)
            assert f0["ok"] and np.array_equal(f0["x19"], x19r) and np.array_equal(f0["t"], t)
            assert abs(f0["ne"] - o["ne"]) == 0.0 and abs(f0["qhat"] - o["qhat"]) == 0.0 and np.array_equal(
                f0["ss"], np.array([o["ss%d" % i] for i in range(5)]))
            print("ok 12 channels (jax %s): afg.t2_channels == t2_prep.one_record's x19 bit for bit; target, |e|_S, qhat, "
                  "ss equal" % jax.__version__)
        print("ALL OK")
        return 0
    finally:
        afg.free_bytes = free0


def _w190(Wz):
    """A-L1's W (5, 70: 10 channels x 7 offsets) placed in t1_geom's 190 columns (10 channels x 19 offsets), sigma-free
    as stored (W = W_1 / sigma): an independent route to c = sigma max|d_k| (W x) (t1_geom.apply_full)"""
    offs = [(None if a < 0 else int(a), int(o)) for a, o in Wz["offs"]]
    full = TG.offsets()
    W = np.zeros((5, 190))
    for g in range(10):
        for j, of in enumerate(offs):
            W[:, g * 19 + full.index(of)] = Wz["W"][0][:, g * len(offs) + j]
    return W


if __name__ == "__main__":
    sys.exit(main())
