"""test_afg.py -- tiny CPU tests of job AFG (afg.py) against the real modules (j4_cf, j4_common, j4_data, t2_core,
t2_prep, v2_unroll.g7_q_in; with jax present also v2_unroll.pass_inputs and t2_prep.one_record).  Synthetic 10^3 data
made here: an arm-A-like data_r0 (record_index.csv, steps/, recs/ with u, d_tight, d_dep, d_prev, D_prev), a run_2-like
first gate-open folder (prep csvs + memmaps), and j4_cf's own fit and score on it (W/A-L1.npz, rec/A-L1.csv).
Stand-ins, in the test only: the engine (a LINEAR pass map Phi(u) = u* + A (u - u*) and numpy channels in place of the
case scheme + Ops3D + pass_inputs), the child launcher (threads in place of processes), v2_job.env_of.  Never run here:
afg.Engine (the real scheme build and phi_forward), afg.slurm.
AFG2 (tests 13 to 17): the ladder's lin_W.npz is synthetic; the stand-in scheme of the exit rule holds theta and
newton_tol only; rhem3's RHEM3._v3_decide and hermlocked.exit_decide are the real ones.  Test 16 runs the AFG of
commit cca1d173 beside this one: its afg.py comes from AFG_BASE_PY (a file) or `git show cca1d173:./afg.py`, and its
sha256 is checked; without either the test is skipped (a stamped tree is not a git repository).
    python test_afg.py"""
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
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

try:                                                     # AFG2: the solver's own exit rule and rhem3's own decision
    if afg.SI not in sys.path:
        sys.path.append(afg.SI)
    from integrators.scheme import hermlocked as HL  # noqa: E402
    V3 = HL.R3.RHEM3._v3_decide
except Exception as _ex:                                 # noqa: BLE001
    HL, V3 = None, None
    print("NOTE: integrators.scheme.hermlocked not importable here (%s: %s): exit-rule tests skipped" % (
        type(_ex).__name__, _ex))

BASE_COMMIT = "cca1d173"
BASE_SHA256 = "c9a9674691df010ef14de3fbd0db7b78b83a689e19982c13cc4d7154f70325d5"      # afg.py of cca1d173 (LF bytes)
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


class FakeScheme(object):
    """what afg.ExitRule reads of a scheme: theta, o['newton_tol'] and the lock's two attributes.  Its own _v3_decide
    (a class override, as bn_gate's scheme class has) must NOT be called: the rule reads RHEM3._v3_decide"""
    theta = 0.1
    o = {"newton_tol": 3.0e-10}
    r4_exit_budget = 19
    r4_exit_act = True

    def _v3_decide(self, it, nd, nu, q, floor, e_ref=None):
        raise AssertionError("the scheme class's override of _v3_decide was called")


class FakeEngine(object):
    """a linear pass map and numpy channels with the layout of v2_unroll.pass_inputs (0..4 d / max|d|, 5..9 d_prev /
    max|d|, 10..14 (u - u_n) / max, 15 conductivity, 16..18 wave speeds)"""
    kind = "fake"
    built = []

    def __init__(self, case):
        self.wp = w_of(case).reshape(-1)
        self.n_phi = 0
        self.build_s = 0.0
        self.exit, self.exit_why = afg.make_exit(FakeScheme())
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
                u0 = 0.98 * us                           # AFG2: u0, nu = 1 + |u0|_S and e_ref, as v2_stageb stores them
                np.savez(os.path.join(data, sf), ustar=us, w=w_of(case), h=H_, dt=DT_, S_t=0.1, q_true=q, u0=u0,
                         nu=np.float64(1.0 + C.nrm(u0, w_of(case))), e_ref=np.float64((np.nan, 1e-12, 1e3)[n % 3]), **S)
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
    mod = afg

    def __init__(self, cmd, env, log):
        assert cmd[2].endswith("afg.py") and cmd[3] == "case", cmd
        assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false" and float(env["XLA_PYTHON_CLIENT_MEM_FRACTION"]) <= 0.92
        ThreadChild.log.append(cmd[3:])
        self.rc = None
        self.t = threading.Thread(target=self.run, args=(cmd[3:],))
        self.t.start()

    def run(self, argv):
        try:
            self.rc = self.mod.main(argv)
        except SystemExit as ex:
            self.rc = ex.code if isinstance(ex.code, int) else 1
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
            self.rc = 1

    def poll(self):
        return None if self.t.is_alive() else self.rc

    def terminate(self):
        pass


def ctx(root, sub, data, first, corr, update="dep", **kw):
    return afg.Ctx(os.path.join(root, "night"), sub, first, data, corr, os.path.join(root, "no_config.json"), None, update,
                   **kw)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def base_afg(root):
    """the afg.py of commit cca1d173 as a module of its own (None: neither AFG_BASE_PY nor git gives it)"""
    src = os.environ.get("AFG_BASE_PY")
    if not src:
        try:
            raw = subprocess.run(["git", "show", "%s:./afg.py" % BASE_COMMIT], cwd=CODE, capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return None, "no git"
        if raw.returncode != 0:
            return None, "git show failed here"
        os.makedirs(os.path.join(root, "base_" + BASE_COMMIT))
        src = os.path.join(root, "base_" + BASE_COMMIT, "afg.py")
        open(src, "wb").write(raw.stdout.replace(b"\r\n", b"\n"))
    got = hashlib.sha256(open(src, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    assert got == BASE_SHA256, "the base afg.py %s has sha256 %s, not cca1d173's" % (src, got)
    spec = importlib.util.spec_from_file_location("afg_" + BASE_COMMIT, src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, src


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
        # ---- AFG2: a synthetic ladder file (lin_fit's lin_W.npz: W_a, W_b (5, 190), sigma (5,))
        rl = np.random.default_rng(11)
        lin_p = os.path.join(root, "night", "lin", "lin_W.npz")
        os.makedirs(os.path.dirname(lin_p))
        W_a, W_b, sig_l = 0.02 * rl.normal(size=(5, 190)), 0.02 * rl.normal(size=(5, 190)), rl.uniform(0.5, 2.0, size=5)
        np.savez(lin_p, W_a=W_a, W_b=W_b, sigma=sig_l)
        lina_p = os.path.join(root, "night", "afg", "W", "LINa.npz")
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
        assert not os.path.exists(os.path.dirname(lina_p)), "a dry run (or a refused plan) wrote LINa"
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
        afg2_tests(root, data, first, nfirst, corr_p, cf, X, P, lin_p, lina_p, W_a, sig_l)
        print("ALL OK")
        return 0
    finally:
        afg.free_bytes = free0


def afg2_tests(root, data, first, nfirst, corr_p, cf, X, P, lin_p, lina_p, W_a, sig_l):
    ld = lambda f: np.load(os.path.join(data, f))                        # noqa: E731
    sc = JC.read_csv(X.p("report", "afg_scalars.csv"))
    by = {r["rid"]: r for r in sc}
    names = list(afg.SCORE_DEFAULT)
    hdr = open(X.p("report", "afg_scalars.csv")).readline().strip().split(",")
    assert hdr == afg.SCAL_COLS + afg.afg2_cols(names) and hdr[:len(afg.SCAL_COLS)] == afg.SCAL_COLS

    # ---- 13. LINa: the ladder's fit a in j4_cf's format, written once by the plan step
    with np.load(lina_p) as z_:
        z = {k_: z_[k_] for k_ in z_.files}
    zj = json.load(open(lina_p[:-4] + ".json"))
    assert z["W"].shape == (1, 5, 190) and np.array_equal(z["W"][0], W_a) and np.array_equal(z["sigma"][0], sig_l)
    assert [(None if a < 0 else int(a), int(o)) for a, o in z["offs"]] == TG.offsets() and z["offs"].dtype == np.int64
    assert str(z["a_in"]) == "max" and str(z["s_out"]) == "max"
    W1 = CF.load_fits(os.path.dirname(os.path.dirname(lina_p)), [dict(name="LINa")])["LINa"]
    assert len(W1) == 1 and np.array_equal(W1[0], W_a * sig_l[:, None])           # = j4_af.load_af0's W_a sigma
    assert zj["source"] == lin_p and zj["source_sha256"] == sha(lin_p) and zj["sha256"] == sha(lina_p) and zj["recipe"]
    pj = json.load(open(X.p("plan", "plan.json")))
    assert {x["name"]: x["sha256"] for x in pj["afg2"]["score"]} == pj["signature"]["afg2"]["score"] == dict(
        [(nm, sha(os.path.join(cf, "W", nm + ".npz"))) for nm in names[:3]] + [("LINa", sha(lina_p))])
    assert pj["signature"]["afg2"]["lin_sha256"] == sha(lin_p) and pj["signature"]["afg2"]["exit_budget"] == 19
    mt = os.path.getmtime(lina_p)
    assert afg.ensure_lina(X, True)["state"].startswith("present") and afg.main(["dry"] + X.args()) == 0
    assert os.path.getmtime(lina_p) == mt and sha(lina_p) == zj["sha256"]
    lin2 = os.path.join(root, "lin_other", "lin_W.npz")                   # another source: STOP, nothing written
    os.makedirs(os.path.dirname(lin2))
    np.savez(lin2, W_a=W_a * 1.0001, W_b=W_a, sigma=sig_l)
    Xo = ctx(root, "afg_otherlin", data, first, corr_p, lin=lin2)
    assert afg.main(["plan"] + Xo.args()) == afg.RC_INPUT and afg.main(["dry"] + Xo.args()) == afg.RC_INPUT
    assert run_all(Xo) == afg.RC_INPUT and ThreadChild.log == []
    assert [f for f in listing(Xo.D) if not f.endswith(".log")] == [] and sha(lina_p) == zj["sha256"]
    try:
        afg.lina_arrays(corr_p)
        raise AssertionError("a file without W_a accepted")
    except KeyError:
        pass
    print("ok 13 LINa: W, sigma, offsets = the ladder's fit a on t1_geom's 19 offsets; j4_cf.load_fits gives W_a sigma; "
          "json holds the source and file sha256; dry / refused plan write nothing; a second plan keeps the file; another "
          "source stops (exit 2)")

    # ---- 14. the new scalars against a direct numpy recomputation (t1_geom.apply_full for the stencils)
    corr = afg.Corrector(corr_p)
    scorers = [(nm, afg.Corrector(p_)) for nm, p_ in X.score_list()]
    Wz = {}
    for nm, p_ in X.score_list():
        with np.load(p_) as z_:
            Wz[nm] = dict(W=z_["W"], sigma=z_["sigma"])
    full = lambda nm, x10, sd: TG.apply_full(x10, Wz[nm]["W"][0], Wz[nm]["sigma"][0] * sd)    # noqa: E731
    f32 = lambda d, dp, sd: TG.feat_fields(d, dp, sd).astype(np.float32).astype(np.float64)   # noqa: E731
    picks = [r for r in P["recs"] if (r["case"], r["N"]) in (("KHr_64", 215), ("KHk0p0336_64", 151))][::3]
    assert len(picks) >= 5
    worst = 0.0
    import concurrent.futures as cfut
    for p in picks:
        s, zr = ld(p["step_file"]), ld(p["rec_file"])
        eng = FakeEngine(p["case"])
        eng.set_step(s)
        us, w, u, dt_, dd, dp = s["ustar"], s["w"], zr["u"], zr["d_tight"], zr["d_dep"], zr["d_prev"]
        sd = np.max(np.abs(dt_), axis=(1, 2, 3))
        c = TG.apply_full(f32(dt_, dp, sd), _w190(np.load(corr_p)), np.load(corr_p)["sigma"][0] * sd)
        e0 = us - u - dt_
        u1 = u + dd + c
        d1 = eng.phi(u1)
        u2 = u1 + d1
        d2 = eng.phi(u2)
        sd2 = np.max(np.abs(d2), axis=(1, 2, 3))
        e2 = us - u2 - d2
        c2 = TG.apply_full(f32(d2, d1, sd2), _w190(np.load(corr_p)), np.load(corr_p)["sigma"][0] * sd2)
        n1, ndp = C.nrm(d1, w), C.nrm(dp, w)
        want = dict(qD_fire=C.nrm(dd + c, w) / ndp, qD_oracle_fire=C.nrm(us - u, w) / ndp, qD_j2=C.nrm(d2 + c2, w) / n1,
                    nc_j2=C.nrm(c2, w), qD_oracle_j2=C.nrm(us - u2, w) / n1,
                    nu_step=float(s["nu"]), nu_dev=0.0, exit_it_j2=p["k"] + 2)
        assert abs(want["qD_oracle_j2"] - C.nrm(d2 + e2, w) / n1) < 1e-12           # d + e = u* - u
        for nm in names:
            cs, cs2 = full(nm, f32(dt_, dp, sd), sd), full(nm, f32(d2, d1, sd2), sd2)
            want.update({"r_%s_fire" % nm: C.nrm(e0 - cs, w) / C.nrm(e0, w), "r_%s_j2" % nm: C.nrm(e2 - cs2, w) / C.nrm(e2, w),
                         "qD_%s_j2" % nm: C.nrm(d2 + cs2, w) / n1, "nc_%s_j2" % nm: C.nrm(cs2, w)})
        got = by[p["rid"]]
        for k_, v in want.items():
            dev = abs(float(got[k_]) - v) / max(abs(v), 1.0)
            worst = max(worst, dev)
            assert dev < 1e-9, (p["rid"], k_, got[k_], v)
        assert math.isnan(float(got["e_ref_step"])) == (p["step"] % 3 == 0)
        # the function itself, one thread and several: the same numbers, and the csv's
        outs = []
        for pool in (None, cfut.ThreadPoolExecutor(3)):
            keep = {}
            eng.set_step(s)
            afg.after_fire(eng, corr, p, s, {x: np.asarray(zr[x], np.float64) for x in afg.REC_KEYS}, None, "dep", keep=keep)
            outs.append(afg.afg2_scalars(eng.exit, scorers, p, s, keep, pool))
            if pool is not None:
                pool.shutdown()
        same = lambda a, b_: a == b_ or (isinstance(a, float) and a != a and b_ != b_)       # noqa: E731
        assert set(outs[0]) == set(outs[1]) <= set(afg.afg2_cols(names))
        assert all(same(outs[0][k_], outs[1][k_]) for k_ in outs[0])
        for k_, v in outs[0].items():
            assert (got[k_] == v) if isinstance(v, str) else (float(got[k_]) == v or (v != v and got[k_] == "nan")), (k_, v)
    assert max(float(r["nu_dev"]) for r in sc) <= 1e-14 and all(r["afg2_why"] == "" for r in sc)
    chk = json.load(open(X.p("report", "checks.json")))
    assert chk["afg2"]["errors"] == 0 and chk["afg2"]["nu_dev_n"] == nfirst and chk["afg2"]["nu_dev_max"] <= 1e-14
    # a scoring stencil that IS the applied file: its columns equal the applied corrector's (and --rungs with arrays)
    Xs = ctx(root, "afg_self", data, first, corr_p, score=[corr_p, "LINa"], rungs=["KHr_64:215", "TGVk0p2_64:165"])
    assert run_all(Xs) == 0
    ss = JC.read_csv(Xs.p("report", "afg_scalars.csv"))
    assert {(r["case"], int(r["N"])) for r in ss} == {("KHr_64", 215), ("TGVk0p2_64", 165)} and len(ss) == 9 + 17
    for r in ss:
        assert r["r_A-L1_fire"] == r["r_fire"] and r["r_A-L1_j2"] == r["r_j2"] and r["qD_A-L1_j2"] == r["qD_j2"]
        assert r["nc_A-L1_j2"] == r["nc_j2"] and r["exit_rej_A-L1_j2"] == r["exit_rej_j2"] and r["v3_A-L1_j2"] == r["v3_j2"]
        for k_ in afg.SCAL_COLS[:-1] + afg.AFG2_FIXED + ["r_LINa_fire", "r_LINa_j2", "qD_LINa_j2", "nc_LINa_j2"]:
            if not k_.startswith(("row_", "rank", "sel_", "c_ne_dev")):
                assert r[k_] == by[r["rid"]][k_], (r["rid"], k_)          # the same records in the full run
    for st in afg.STAGES:                                                 # rows 0..n-1 of the filtered plan
        for sp in afg.SPLITS:
            assert np.load(Xs.p(st, "x19_%s.npy" % sp), mmap_mode="r").shape[0] == sum(
                1 for r in ss if r["sel_" + st] == "1" and r["split"] == sp)
    print("ok 14 scalars: qD_fire, qD_j2, nc_j2, qD_oracle_*, r_<s>_fire, r_<s>_j2, qD_<s>_j2, nc_<s>_j2 of %d records "
          "equal a direct numpy route (t1_geom.apply_full), largest deviation %.1e; 1 and 3 threads identical; nu "
          "deviation 0; the applied file as a scoring stencil reproduces r_fire, r_j2, qD_j2 exactly" % (len(picks), worst))

    # ---- 15. the exit rule's verdict: hermlocked.exit_decide on rhem3's own decision
    if HL is None:
        print("skipped 15 (integrators.scheme.hermlocked not importable here): the exit-rule verdict")
    else:
        ex = afg.ExitRule(FakeScheme())
        assert ex.decide is HL.exit_decide and ex.v3 is HL.R3.RHEM3._v3_decide and ex.budget == 19
        assert ex.theta == 0.1 and ex.floor == 3.0e-10 and ex.info()["budget_flag"] is False
        fl = 3.0e-10 * 100.0
        for q in (0.05, 0.1, 0.3, 0.45, 0.5, 0.6, 0.8, 0.97, 0.999):
            for it in (2, 4, 9):
                pn = HL.passes_needed(1e-2, q, HL.exit_target(fl, None, q, 0.1))
                assert ex.verdict(it, 1e-2, 100.0, q, None) == (int(it + pn > 19), "None:None"), (q, it, pn)
        pn = HL.passes_needed(1e-2, 0.8, fl)
        assert 4 + pn > 19 and ex.verdict(4, 1e-2, 100.0, 0.8, None) == (1, "None:None")       # over the budget
        pn = HL.passes_needed(1e-2, 0.1, fl)
        assert 4 + pn <= 19 and ex.verdict(4, 1e-2, 100.0, 0.1, None) == (0, "None:None")      # inside it
        assert ex.verdict(4, 1e-2, 100.0, 1.2, None) == (0, "reject:rate_gt1")                 # rhem3 decided: not the rule
        assert ex.verdict(4, 1e-2, 100.0, 0.8, 1e3) == (0, "stop:theta")
        assert ex.verdict(4, 1e-9, 100.0, 0.8, None) == (0, "stop:floor")
        s2 = FakeScheme()
        s2._v3_decide = lambda *a, **k: ("stop", "WRAPPED")              # the lock wraps the INSTANCE attribute
        assert ex.info()["scheme_class_defining_v3_decide"] == "FakeScheme" and ex.info()["v3"].endswith("RHEM3._v3_decide")
        s2.r4_exit_budget = 17
        e2_ = afg.ExitRule(s2)
        assert e2_.verdict(4, 1e-2, 100.0, 0.8, None) == (1, "None:None") and e2_.info()["budget_flag"] is True
        seen, sch = set(), FakeScheme()
        for r in sc:                                     # every record of the job, recomputed by the real functions
            st = ld(by[r["rid"]] and next(p_["step_file"] for p_ in P["recs"] if p_["rid"] == r["rid"]))
            er = float(st["e_ref"])
            er = er if math.isfinite(er) else None
            assert int(r["exit_it_j2"]) == int(r["k"]) + 2
            for lab in ["", "oracle_"] + [nm + "_" for nm in names]:
                q = float(r["qD_%sj2" % lab])
                nd = q * float(r["nd_j1"])
                res = V3(sch, int(r["k"]) + 2, nd, float(st["nu"]), q, 3.0e-10, er)
                new, _i = HL.exit_decide(res, int(r["k"]) + 2, nd, float(st["nu"]), q, 3.0e-10, er, 0.1, 19)
                assert r["v3_%sj2" % lab] == "%s:%s" % res, (r["rid"], lab)
                assert int(r["exit_rej_%sj2" % lab]) == int(new == ("reject", "pass_budget")), (r["rid"], lab)
                assert res == (None, None) or r["exit_rej_%sj2" % lab] == "0"
                seen.add((r["exit_rej_%sj2" % lab], r["v3_%sj2" % lab]))
        assert {("1", "None:None"), ("0", "None:None"), ("0", "stop:theta")} <= seen, seen
        st_ = json.load(open(afg.marker(X, "KHr_64", 215)))["afg2"]
        assert st_["exit"]["available"] and st_["exit"]["theta"] == 0.1 and st_["exit"]["newton_tol"] == 3.0e-10
        assert st_["exit"]["scheme_r4_exit_budget"] == 19 and st_["exit"]["budget"] == 19 and st_["errors"] == 0
        print("ok 15 exit rule: hermlocked.exit_decide on rhem3's RHEM3._v3_decide (an instance wrapper and a class "
              "override of the scheme are not called): it + passes_needed > 19 -> 1, <= 19 -> 0; a decision of rhem3 (reject:rate_gt1, stop:theta, "
              "stop:floor) -> 0 with its string; %d verdicts of the job recomputed; seen %s" % (
                  len(sc) * (2 + len(names)), sorted(seen)))

    # ---- 16. the base job writes what cca1d173 writes
    old, src = base_afg(root)
    if old is None:
        print("skipped 16 (%s; set AFG_BASE_PY to cca1d173's afg.py): base-run identity" % src)
    else:
        old.POLL_S = 0.02
        old.make_engine = lambda X_, case: FakeEngine(case)
        old.free_bytes = lambda X_: 232e12
        Xb0 = old.Ctx(os.path.join(root, "night"), "base_old", first, data, corr_p, os.path.join(root, "no_config.json"),
                      None, "dep")
        ThreadChild.mod, ThreadChild.log = old, []
        try:
            assert old.run_all(Xb0, launch=ThreadChild, env_of=lambda X_, c: {}, poll=0.02,
                               limits=dict(card_bytes=46e9, cpus=16, mem=96e9)) == 0
        finally:
            ThreadChild.mod = afg
        Xb1 = ctx(root, "base_new", data, first, corr_p)
        assert run_all(Xb1) == 0
        nfile = 0
        for st in afg.STAGES:
            fo = sorted(os.path.relpath(f, Xb0.p(st)) for f in listing(Xb0.p(st)) if "prep_parts" not in f)
            fn = sorted(os.path.relpath(f, Xb1.p(st)) for f in listing(Xb1.p(st)) if "prep_parts" not in f)
            assert fo == fn and len(fo) == 4 + 2 + len(RUNGS), (fo, fn)   # 4 npy, index.csv, plan.json, prep/<case>.csv
            for f in fo:
                assert open(Xb0.p(st, f), "rb").read() == open(Xb1.p(st, f), "rb").read(), (st, f)
                nfile += 1
        assert old.SCAL_COLS == afg.SCAL_COLS and old.PLAN_COLS == afg.PLAN_COLS
        so, sn = JC.read_csv(Xb0.p("report", "afg_scalars.csv")), JC.read_csv(Xb1.p("report", "afg_scalars.csv"))
        assert len(so) == len(sn) == nfirst and [r["rid"] for r in so] == [r["rid"] for r in sn]
        for a_, b_ in zip(so, sn):
            for k_ in old.SCAL_COLS:
                assert k_ == "wall_s" or a_[k_] == b_[k_], (a_["rid"], k_, a_[k_], b_[k_])
        assert open(Xb0.p("plan", "records.csv"), "rb").read() == open(Xb1.p("plan", "records.csv"), "rb").read()
        for f in ("afg_medians_d.csv", "afg_bands_e.csv"):
            assert open(Xb0.p("report", f), "rb").read() == open(Xb1.p("report", f), "rb").read(), f
        print("ok 16 base identity: against the afg.py of %s (sha256 %s...): %d files of after1 / after2 byte-equal "
              "(x19 / t npy, index.csv, plan.json, prep csvs), plan/records.csv and tables d, e byte-equal, the %d base "
              "columns of the scalars csv equal for %d records (wall_s aside)" % (
                  BASE_COMMIT, BASE_SHA256[:12], nfile, len(old.SCAL_COLS), nfirst))

    # ---- 17. the second run: LINa applied, scalars only, a few rungs
    X2 = afg.Ctx(os.path.join(root, "night"), "afg_lina", first, data, lina_p, os.path.join(root, "no_config.json"), "none",
                 "dep", None, None, ["KHr_64:215,226", "KHk0p0336_64:151,999"], True)
    assert afg.main(["dry"] + X2.args()) == 0 and not os.path.exists(X2.D)
    assert run_all(X2) == 0 and os.path.exists(X2.p("done", "DONE"))
    assert all("--smoke-rung" not in a and "--no-arrays" in a and a[a.index("--rec-csv") + 1] == "none"
               for a in ThreadChild.log) and sorted(a[a.index("--case") + 1] for a in ThreadChild.log) == [
                   "KHk0p0336_64", "KHr_64"]
    files = listing(X2.D)
    assert not [f for f in files if f.endswith(".npy")] and not os.path.exists(X2.p("after1")) and not os.path.exists(
        X2.p("after2")) and not [f for f in files if os.sep + "prep" in f]
    pr = JC.read_csv(X2.p("plan", "records.csv"))
    assert {(r["case"], int(r["N"])) for r in pr} == {("KHr_64", 215), ("KHr_64", 226), ("KHk0p0336_64", 151)}
    assert all(r["sel_after1"] == "0" and r["sel_after2"] == "0" for r in pr)
    p2 = json.load(open(X2.p("plan", "plan.json")))
    assert p2["afg2"]["rungs_without_records"] == [["KHk0p0336_64", 999]] and p2["afg2"]["no_arrays"] is True
    assert p2["corrector"]["sha256"] == sha(lina_p) and p2["arrays"] == dict(after1=0, after2=0)
    c2 = json.load(open(X2.p("report", "checks.json")))
    assert c2["ok"] and c2["complete"] and c2["records"] == len(pr) == 27 and c2["afg2"]["errors"] == 0
    for k_ in "abc":
        assert c2[k_]["applicable"] is False and c2[k_]["ok"] is None and c2[k_]["why"], k_
    for g in (("KHr_64", 215), ("KHk0p0336_64", 151)):
        m = json.load(open(afg.marker(X2, *g)))
        assert m["ok"] and all(m["checks"][k_]["applicable"] is False and m["checks"][k_]["ok"] is None for k_ in "abc")
        assert m["arrays"] == dict(after1=0, after2=0)
    md = open(X2.p("AFG_REPORT.md")).read()
    assert md.count("NOT APPLICABLE") == 3 and "| a | True" not in md and "| b | True" not in md and "| c | True" not in md
    assert "AFG2" in md and "afg_table_f.csv" in md and "KHk0p0336_64', 999" in md.replace('"', "'")
    s2 = JC.read_csv(X2.p("report", "afg_scalars.csv"))
    assert len(s2) == 27 and all(r["a_pair"] == "0" and r["a_dev_u"] == "" and r["b_dev"] == "" for r in s2)
    assert all(r["corrector"] == lina_p and r["r_LINa_fire"] == r["r_fire"] and r["qD_LINa_j2"] == r["qD_j2"] for r in s2)
    assert all(r["r_fire"] == by[r["rid"]]["r_LINa_fire"] for r in s2)   # fit a at the fire: the main run's score of it
    tf = JC.read_csv(X2.p("report", "afg_table_f.csv"))
    assert open(X2.p("report", "afg_table_f.csv")).readline().strip().split(",") == afg.TF_COLS
    assert len(tf) == 3 * (2 + len(names)) and {r["who"] for r in tf} == {"applied", "oracle"} | set(names)
    g = [r for r in s2 if (r["case"], r["N"]) == ("KHr_64", "226")]
    for who, col in (("applied", "qD_j2"), ("oracle", "qD_oracle_j2"), ("LIN5", "qD_LIN5_j2")):
        t = next(r for r in tf if (r["case"], r["N"], r["who"]) == ("KHr_64", "226", who))
        v = np.array([float(r[col]) for r in g])
        assert int(t["n"]) == len(g) == 9 and abs(float(t["qD_j2_median"]) - float(np.median(v))) < 1e-12
        assert abs(float(t["share_qD_j2_gt_0p7"]) - float(np.mean(v > 0.7))) < 1e-12
        ev = [r[col.replace("qD_", "exit_rej_")] for r in g]
        if HL is not None:
            assert int(t["exit_n"]) == 9 and int(t["exit_rej_n"]) == ev.count("1")
            assert abs(float(t["share_exit_rej_j2"]) - ev.count("1") / 9.0) < 1e-12
        else:
            assert int(t["exit_n"]) == 0 and ev == [""] * 9
    t = next(r for r in tf if (r["who"], r["case"], r["N"]) == ("oracle", "KHr_64", "226"))
    assert t["r_fire_median"] == "" and t["nc_j2_median"] == "" and t["scheap_source"] == ""
    assert next(r for r in tf if r["who"] == "LIN5")["qD_fire_median"] == ""
    assert len(JC.read_csv(X.p("report", "afg_table_f.csv"))) == sum(len(v) for v in RUNGS.values()) * (2 + len(names))
    fk = afg.table_f([dict(case="KHk0p0336_64", N=n_, qD_j2=0.8, exit_rej_j2=1, v3_j2="None:None") for n_ in
                      (192, 203, 215, 226)], [], "A-L1.npz")
    assert [[o.get(c) for c in afg.SCHEAP_COLS] for o in fk if o["who"] == "applied"] == [
        [21, 66, 65], [9, 68, 45], [3, 19, 22], [None, None, None]]
    assert all("FROM_LANE_043" in o["scheap_source"] for o in fk if o["N"] != 226) and fk[0]["exit_rej_n"] == 1
    ThreadChild.log = []
    assert run_all(X2) == 0 and ThreadChild.log == []                     # DONE already
    print("ok 17 second run (LINa applied, --no-arrays, --rungs, --rec-csv none): 27 records of 3 rungs (the rung without "
          "records named in the plan and the report), no npy / stage folder / prep csv, no smoke, checks a, b, c NOT "
          "APPLICABLE (not a pass), table f recounted, the solver's rejected counts beside KHk0p0336_64 N 192 / 203 / "
          "215, DONE")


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
