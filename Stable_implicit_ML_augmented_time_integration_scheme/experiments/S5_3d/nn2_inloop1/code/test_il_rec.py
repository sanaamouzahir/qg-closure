"""test_il_rec.py -- il_rec on the lock 2 toy (test_nzm_entries' (5,4,4,4) state; no jax).
    python -B experiments/S5_3d/nn2_inloop1/code/test_il_rec.py         (needs git for check 0)
(0) il_rec.est_bound is the text of replay_o4.est_bound at 823d7a68; NET_EVENT_KEYS = n2d3_core's.
(1) bit identity: nof's net arm (net + C2 projection + PassRecorder + nof_core.install) with il_rec installed (est ON,
    shadow scheme) == without il_rec: final state, counters, ledger, e_log, v3 / sub-step counters, full-step and piece
    pass sequences, accepted states, recorder pass rows.  Also the shadow's ledger moved (est ran) and the live did not.
(2) records written: one file per full attempt + per piece with net calls; n_rec = the recorder's net-on rows; shapes,
    dtypes; u_last == u_acc on accepted solves; rec_c per-field mean ~ 0 (the projection was applied before it).
(3) est_k and the would-fire pass vs an INDEPENDENT numpy evaluation (own f / J.f / L / norm of the toy's equation,
    ALPHA3 / EWom read from the weights json, |D_k| and rho from the saved iterates, F = rho / (1 - rho)).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from fractions import Fraction  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "beat_ark3_night", "code"), os.path.join(S5, "nn2_data_v3", "code"),
           os.path.join(S5, "nn2_netonoff", "code"), os.path.join(S5, "nn2_retrain_v2", "code"),
           os.path.join(S5, "nn2_lock2", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_nzm_entries as TE  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402
import nof_core as K  # noqa: E402
import il_rec  # noqa: E402

OK = []
REV = "823d7a68"


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def arm(nof, case, net, with_il, out, lead_shadow=False):
    TE.H._CUR["substep_net"] = nof.ARMS["net"]["substep_net"]
    TE.H._CUR["arm_opts"] = {"preset": nof.PRESET, "v3_net_stop_reads": nof.STOP_READS}
    sch = TE.NJf.scheme(case, pass_net=net)
    fops = K.FieldOps(np)
    rec = K.PassRecorder(sch, R3.g7_q_in, meta=dict(arm="net", case="TOY", N=8), fac_fn=R3.fac_g7, fops=fops)
    K.install_zero_mean(sch, fops, rec)
    K.install(sch, rec, block=None, guard_finite=lambda u: bool(np.all(np.isfinite(u))))
    il, shadow = None, None
    if with_il:
        if lead_shadow:                                      # il_gen's recipe: same raw problem, own counted problem
            shadow = R3.RHEM3(sch.prob_raw, fields=sch.fields, **dict(sch.o, substep_net="off"))
        else:
            TE.H._CUR["substep_net"] = "off"
            shadow = TE.NJf.scheme(TE.Case(case.shape))      # net-free, its own problem
            TE.H._CUR["substep_net"] = nof.ARMS["net"]["substep_net"]
        il = il_rec.install(sch, rec, out, dict(arm="net", flow="TOY", N=8, h_rk3=0.05, make_shadow=lambda: shadow,
                                                arm_checks={"x": dict(ok=True)}))
    return sch, rec, il, shadow


# ------------------------------------------------------------------------------------------------ the hand path
class Hand:
    """the toy's equation, written out (TB.ToyProb: u' = k D2 (u + 0.1 u^3) + 0.3 D1 (u^2), L = k D2 diag(1 + 0.3 u^2)),
    on the flattened state; ALPHA3 / EWom from the weights json; none of rhem3's or the problem's code"""

    def __init__(self, n, kappa):
        dx = 2 * math.pi / n
        I = np.eye(n)
        self.D2 = (np.roll(I, 1, 0) - 2 * I + np.roll(I, -1, 0)) / dx ** 2
        self.D1 = (np.roll(I, -1, 0) - np.roll(I, 1, 0)) / (2 * dx)
        self.k = kappa
        wd = os.path.join(SI, "integrators", "weights", "rhem3_Q23.json")
        co = json.load(open(wd, encoding="utf-8"))["coefficients"]
        self.A = [float(Fraction(x)) for x in co["ALPHA3"]]
        self.EWom0 = float(Fraction(co["EWom"][0]))

    def f(self, u):
        return self.k * self.D2 @ (u + 0.1 * u ** 3) + 0.3 * self.D1 @ (u * u)

    def jv(self, u, v):
        return self.k * self.D2 @ ((1 + 0.3 * u * u) * v) + 0.6 * self.D1 @ (u * v)

    def L(self, u, v):
        return self.k * self.D2 @ ((1 + 0.3 * u * u) * v)

    @staticmethod
    def norm(a):
        return math.sqrt(float(np.sum(a * a)))

    def jv_fd(self, u, v):
        """forward difference, eps = sqrt(eps_mach) (1 + |u|) / |v| (the scheme's rule, written out)"""
        nv = self.norm(v)
        if nv == 0.0:
            return 0.0 * v
        eps = math.sqrt(2.220446049250313e-16) * (1.0 + self.norm(u)) / nv
        return (self.f(u + eps * v) - self.f(u)) * (1.0 / eps)

    def est(self, Sx, u, h, fd=True):
        F = lambda a: a.reshape(-1)  # noqa: E731
        uq, um, un, fq, fm, fn, Jfn = (F(Sx[k]) for k in ("S_uq", "S_um", "S_u", "S_fq", "S_fm", "S_f", "S_Jf"))
        u = F(u)
        fu = self.f(u)
        Jfu = self.jv_fd(u, fu) if fd else self.jv(u, fu)
        a = self.A
        a_f = a[0] * fq + a[1] * fm + a[2] * fn + a[3] * h * Jfn + a[4] * fu + a[5] * h * Jfu
        a_u = a[0] * uq + a[1] * um + a[2] * un + a[3] * h * fn + a[4] * u + a[5] * h * fu
        return self.EWom0 * h * self.norm(a_f - self.L(u, a_u))


def main():
    # ---------------- (0) provenance
    src = subprocess.run(["git", "-C", SI, "show", "%s:./experiments/S5_3d/fullstep_replay_o4/replay_o4.py" % REV],
                         capture_output=True, check=True).stdout.decode("utf-8")
    seg = src[src.index("def est_bound("):src.index("\n\n\ndef replay_attempt")]
    mine = open(il_rec.__file__, encoding="utf-8").read()
    check("(0) il_rec.est_bound is replay_o4.est_bound of %s verbatim" % REV, seg in mine)
    import n2d3_core as NK
    check("(0) NET_EVENT_KEYS = n2d3_core.NET_EVENT_KEYS", tuple(NK.NET_EVENT_KEYS) == il_rec.NET_EVENT_KEYS)
    import nof
    R3.RHEM3 = TE.ToyNetRHEM3
    Net0 = Mo.Net.infer
    Mo.Net.infer = TE.stub_infer
    tmp = tempfile.mkdtemp(prefix="il_rec_")
    os.environ.pop("IL_DATA_ROOT", None)
    os.environ["IL_JOB"] = "toyjob"
    try:
        nd = os.path.join(tmp, "net")
        net = Mo.build("N2", arch="tiny", cin=23, cout=5, d=3, seed=0, name="dummy_v21")
        Mo.save_net(nd, net, dict(features_version=R3.G7_FEATURES_VERSION,
                                  target_norm={"rule": "dmax", "sigma": [1.0e-3] * 5},
                                  consts=[np.zeros(4).tolist(), np.ones(4).tolist()], inputs=dict(preset="g10p"),
                                  complete=True))
        net = Mo.load_net(nd)
        for shape, dt, n, lsh in ((TE.Prob5.SHAPE, 0.05, 8, False), (TE.Prob5.SHAPE, 0.12, 6, True)):
            tag = "%s dt %g shadow %s" % (shape, dt, "il_gen recipe" if lsh else "own problem")
            case = TE.Case(shape)
            sA, rA, _x, _y = arm(nof, case, net, False, None)
            ref = TE.march(sA, case, dt, n)
            out = os.path.join(tmp, "arm_%g" % dt)
            case = TE.Case(shape)
            sB, rB, il, shadow = arm(nof, case, net, True, out, lsh)
            led_sh0 = dict(shadow.led.counts)
            got = TE.march(sB, case, dt, n)
            rcf = il.finish(0)
            ok, why = TE.same(got, ref)
            rows_ok = TE.rec_rows(rA) == TE.rec_rows(rB)
            n_net = sum(int(r["net_on"]) for r in rB.passes)
            n_pc = len(sB.piece_log)
            check("(1) %s: with il_rec (est on) == without, bit for bit incl. ledger / counters %s; recorder rows equal "
                  "%s; %d net calls, %d pieces, %d steps" % (tag, why, rows_ok, n_net, n_pc, len(rB.steps)),
                  ok and rows_ok and n_net > 0)
            check("(1) %s: est ran on the shadow (its ledger moved: %s), %d estimates, no problems %s; finish rc %d" % (
                tag, dict(shadow.led.counts) != led_sh0, il.n_est, il.problems[:3], rcf),
                dict(shadow.led.counts) != led_sh0 and il.n_est > 0 and not il.problems and rcf == 0)
            # ---------------- (2) records
            run_dir = il.run_dir
            check("(2) %s: run_dir exposed = %s; %d files written by the writer thread" % (tag, run_dir, il.n_files),
                  run_dir == os.path.join(out, "il_stage1_job", "stage1", "runs", "TOY_N008") and il.n_files > 0)
            files = sorted(glob.glob(os.path.join(run_dir, "solves", "*.npz")))
            n_full = sum(1 for s in rB.solves if s["kind"] == "full")
            pcs_net = sum(1 for s in rB.solves if s["kind"] == "piece" and s["n_net"] > 0)
            n_rec = 0
            bad = []
            hand = Hand(320, case.prob.kappa)
            n_est_chk, max_est_rel, max_ex_rel, n_fire, n_fire_chk, fire_bad = 0, 0.0, 0.0, 0, 0, []
            for f in files:
                z = np.load(f)
                m = json.loads(str(z["_meta"]))
                n_rec += m["n_rec"]
                if m["n_rec"]:
                    for kk, dt_ in (("rec_d", np.float64), ("rec_dprev", np.float32), ("rec_c", np.float64)):
                        if z[kk].shape != (m["n_rec"],) + shape or z[kk].dtype != dt_:
                            bad.append("%s %s" % (os.path.basename(f), kk))
                    cm = np.abs(z["rec_c"].reshape(m["n_rec"], 5, -1).mean(axis=2)).max()
                    if cm > 1e-14 * max(1.0, float(np.abs(z["rec_c"]).max())):
                        bad.append("%s c mean %.2g" % (os.path.basename(f), cm))
                if m["end_ok"] and "u_acc" in z and not np.array_equal(z["u_acc"], z["u_last"]):
                    bad.append("%s u_last != u_acc" % os.path.basename(f))
                if m["kind"] == "piece":
                    if "u0" not in z or z["rec_u"].shape[0] != m["n_rec"]:
                        bad.append("%s piece arrays" % os.path.basename(f))
                    continue
                # ---------------- (3) full attempt: hand est and hand would-fire
                it = z["it_u"]
                if it.shape[0] != len(m["passes"]) or any(z[k].dtype != np.float64 for k in ("it_u", "S_u", "S_Jf")):
                    bad.append("%s it_u / S" % os.path.basename(f))
                h = float(m["h"])
                he = [hand.est(z, it[j], h) for j in range(it.shape[0])]
                hx = [hand.est(z, it[j], h, fd=False) for j in range(it.shape[0])]
                for j, p in enumerate(m["passes"]):
                    rel = abs(p["est"] - he[j]) / he[j]
                    max_est_rel = max(max_est_rel, rel)
                    max_ex_rel = max(max_ex_rel, abs(p["est"] - hx[j]) / hx[j])
                    n_est_chk += 1
                # |D_k| from the iterates (the last one from u_last), rho, F = rho / (1 - rho)
                us = [it[j].reshape(-1) for j in range(it.shape[0])] + ([z["u_last"].reshape(-1)] if "u_last" in z else [])
                nD = [Hand.norm(us[j + 1] - us[j]) for j in range(len(us) - 1)]
                hk = None
                for j in range(2, len(nD)):
                    rho = nD[j] / nD[j - 1]
                    if rho <= 1.0 and rho / (1.0 - rho) * nD[j] <= 0.1 * he[j]:
                        hk = j
                        break
                wf = m["would_fire"]
                n_fire += int(wf is not None)
                n_fire_chk += 1
                if (wf or {}).get("k") != hk:
                    fire_bad.append("%s: recorded %s, hand %s" % (os.path.basename(f), (wf or {}).get("k"), hk))
            check("(2) %s: %d files = %d full attempts + %d pieces with net calls; %d records = %d net-on recorder rows; "
                  "shapes / dtypes / u_last == u_acc / projected c ok %s" % (
                      tag, len(files), n_full, pcs_net, n_rec, n_net, bad[:4]),
                  len(files) == n_full + pcs_net and n_rec == n_net and not bad)
            check("(3) %s: est_k vs the hand evaluation (hand FD J.f, same eps rule) at %d full passes: max rel diff "
                  "%.2e (<= 1e-9); vs the hand with EXACT J.f: %.2e (<= 1e-3, the FD error inside alpha's cancellation)" % (
                      tag, n_est_chk, max_est_rel, max_ex_rel),
                  n_est_chk > 0 and max_est_rel <= 1e-9 and max_ex_rel <= 1e-3)
            check("(3) %s: would-fire pass vs the hand rule on %d full attempts (%d fire) %s" % (
                tag, n_fire_chk, n_fire, fire_bad[:3]), n_fire_chk > 0 and not fire_bad)
            st = json.load(open(os.path.join(run_dir, "RUN.json")))
            ss = glob.glob(os.path.join(run_dir, "steps", "step_*.npz"))
            check("(2) %s: StepSaver on every step: %d files for %d steps; RUN.json n_solves %d, %.0f bytes/step solves, "
                  "%.0f bytes/step StepSaver" % (tag, len(ss), len(rB.steps), st["n_solves"],
                                                  st["solves_bytes_per_step_mean"],
                                                  st["stepsaver_bytes_per_step_mean"] or -1),
                  len(ss) == len(rB.steps) and st["n_solves"] == len(files))
        d = il_rec.write_stage_done(os.path.join(tmp, "arm_0.05", "il_stage1_job"))
        check("(2) stage1/DONE.json written: %s" % d["n_records"], d["runs"] == ["TOY_N008"])
        keep = os.environ.get("IL_REC_KEEP")
        if keep:
            shutil.copytree(os.path.join(tmp, "arm_0.05", "il_stage1_job"), keep, dirs_exist_ok=True)
            shutil.copytree(os.path.join(tmp, "arm_0.12", "il_stage1_job"), keep + "_dt012", dirs_exist_ok=True)
            print("toy output kept at %s and %s_dt012" % (keep, keep))
    finally:
        Mo.Net.infer = Net0
        shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(1 for _n, v in OK if v)
    print("== test_il_rec: %d / %d %s" % (n_ok, len(OK), "ALL OK" if n_ok == len(OK) else "FAILURES"), flush=True)
    return 0 if n_ok == len(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
