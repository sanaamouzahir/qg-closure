"""test_il_gen.py -- the in-loop round-1 generation entry il_gen.py on the laptop toy (no jax): its hooks, the arm
registration, the scheme it builds, and the start-up checks it relies on, against the Lock 2 path as the reference.
    python -B experiments/S5_3d/nn2_inloop1/code/test_il_gen.py [--real-il-rec]
Harness = test_nzm_entries' toys ((24,) and (5,4,4,4), rhem3's production class with ONE test override of _nn2_corr,
a real ml3d.g7 checkpoint and its nzm-stamped copy, Net.infer stubbed in numpy, the nnj.scheme contract NJf).
il_rec (helper B) is replaced by a no-op stub unless --real-il-rec (then the real module, record only).
(1) IL1 / IL0 are registered in nof_core.DIAG_ARMS before nof builds ARMS; nof.ARMS has both; IL arms only.
(2) the first stamped-net load rebinds rhem4.RHEM4 -> rhem5.RHEM5 BEFORE nzm rebinds rhem3.RHEM3: RHEM5's MRO holds
    the toy RHEM3 and not nzm's installing subclass; nzm.install has C2's record hook.
(3) IL0 (every new switch off) through nof_core.build_scheme_class + nof_core.install (+ il_rec) == the Lock 2 path
    (rhem3.RHEM3 = nzm's subclass, plain net arm options, the original nof_core.install), bit for bit: states,
    counters, ledger, e_log, pass sequences, pieces, accepted states; the recorder's pass rows equal (walls excluded).
(4) IL1: RHEM5, projection installed once, il_gate on; with tight limits (0.8 / 0.5, to make the upper limit fire on
    the toy) il_checks.gate PASSES on the recorder's passes.csv and the upper limit fired; with the spec limits too.
(5) the shadow: net-free, its own counted problem / ledger, same options except substep_net; the live run is unchanged
    by building it (bit for bit vs (3)'s reference after a shadow build).
(6) il_gen's arm checks all ok on IL1 (class, projection, il_gate, pass_gate 0.2, plain-Phi pre-tests on/floor, stop
    reads D, piece floor reads D)."""
import os
import sys
import tempfile
import shutil
import types

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "nn2_lock2", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import test_nzm_entries as TE  # noqa: E402  (its own sys.path setup: tree first, nof / n2d3 / lock2 dirs)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402
import nzm  # noqa: E402
import nof_core as K  # noqa: E402

OK = TE.OK
check = TE.check
REAL_REC = "--real-il-rec" in sys.argv


class StubRec:
    def __init__(self):
        self.calls = []

    def install(self, sch, rec, arm_dir, meta):
        self.calls.append(dict(meta))
        return types.SimpleNamespace(finish=lambda rc: 0, run_dir=None)


def build(case, arm, net, kinstall, cls_of):
    import nof
    import il_gen
    il_gen.ST["arm"] = arm
    TE.H._CUR["substep_net"] = nof.ARMS[arm]["substep_net"]
    TE.H._CUR["arm_opts"] = K.diag_arm_opts(arm) if arm in K.DIAG_ARMS else {"preset": "g10p", "v3_net_stop_reads": "D"}
    if arm in K.DIAG_ARMS:
        sch = K.build_scheme_class(TE.NJf.scheme, cls_of(), R3, case, pass_net=net)
    else:
        sch = TE.NJf.scheme(case, pass_net=net)
    rec = K.PassRecorder(sch, R3.g7_q_in, meta=dict(arm=arm, case="TOY", N=0), fac_fn=R3.fac_g7, fops=K.FieldOps(np))
    kinstall(sch, rec, block=None, guard_finite=lambda u: bool(np.all(np.isfinite(u))))
    return sch, rec


def main():
    if REAL_REC:
        os.environ["IL_DATA_ROOT"] = tempfile.mkdtemp(prefix="il_data_")
        os.environ["IL_JOB"] = "."
    R3.RHEM3 = TE.ToyNetRHEM3                              # the one test override (test_nzm_entries)
    Net0 = Mo.Net.infer
    Mo.Net.infer = TE.stub_infer
    stub = StubRec()
    if not REAL_REC:
        sys.modules["il_rec"] = stub
    kinstall_orig = K.install
    import il_gen
    check("(1) IL1 / IL0 registered in nof_core.DIAG_ARMS", set(il_gen.IL_ARMS) <= set(K.DIAG_ARMS))
    il_gen.install_hooks()
    import nof
    check("(1) nof.ARMS carries IL1 / IL0 (registered before nof's import)", all(a in nof.ARMS for a in il_gen.IL_ARMS))
    check("(1) il_gen refuses a non-IL arm (rc 2)", il_gen.main(["run", "--arm", "net"]) == 2)
    tmp = tempfile.mkdtemp(prefix="il_gen_")
    try:
        src, dst = os.path.join(tmp, "net"), os.path.join(tmp, "net_zm")
        net = Mo.build("N2", arch="tiny", cin=23, cout=5, d=3, seed=0, name="dummy_v21")
        Mo.save_net(src, net, dict(features_version=R3.G7_FEATURES_VERSION, target_norm={"rule": "dmax",
                    "sigma": [1.0e-3] * 5}, consts=[np.zeros(4).tolist(), np.ones(4).tolist()],
                    inputs=dict(preset="g10p"), complete=True))
        nzm.stamp_dir(src, dst)
        nzm.activate()
        znet = Mo.load_net(dst)                            # first stamped load: il_gen's rebind, then nzm's patch
        from integrators.scheme import rhem4 as R4
        from integrators.scheme import rhem5 as R5
        mro = R5.RHEM5.__mro__
        check("(2) rhem4.RHEM4 -> RHEM5; RHEM5's MRO holds the toy RHEM3, not nzm's subclass; rhem3.RHEM3 = nzm's",
              R4.RHEM4 is R5.RHEM5 and TE.ToyNetRHEM3 in mro and R3.RHEM3 not in mro and
              R3.RHEM3.__bases__ == (TE.ToyNetRHEM3,) and isinstance(znet, nzm.ZeroMeanNet))
        for shape, dt, n in TE.GEN_CASES:
            # (3) reference: the Lock 2 path; then IL0 through il_gen's hooks
            ref_s, ref_r = build(TE.Case(shape), "net", znet, kinstall_orig, None)
            ref = TE.march(ref_s, TE.Case(shape), dt, n)
            nc0 = len(stub.calls)
            s0, r0 = build(TE.Case(shape), "IL0", znet, K.install, lambda: R4.RHEM4)
            got = TE.march(s0, TE.Case(shape), dt, n)
            ok, why = TE.same(got, ref)
            ra, rb = TE.rec_rows(r0), TE.rec_rows(ref_r)
            dcols = sorted(set(k for x, y in zip(ra, rb) for k in set(x) | set(y) if x.get(k) != y.get(k)))
            ZM_REC = {"c_mean_raw", "c_mean_after", "net_c_mean_raw", "arm"}   # record only: C2's note hook (IL) / none (Lock 2)
            rows = len(ra) == len(rb) and set(dcols) <= ZM_REC
            print("   differing recorder columns (allowed: projection record + arm):", dcols)
            check("(3) %s dt %g: IL0 == Lock 2 path bit for bit %s; recorder rows equal %s (%d rows, %d net calls); "
                  "RHEM5, projection once, il off" % (shape, dt, why, rows, len(TE.rec_rows(r0)),
                                                     s0.cnt.d.get("n_NN", 0)),
                  ok and rows and type(s0) is R5.RHEM5 and s0.nzm_installed and s0.il["il_gate"] == "off" and
                  s0.cnt.d.get("n_NN", 0) > 0 and (REAL_REC or len(stub.calls) == nc0 + 1))
            # (5) the shadow
            mk = il_gen.make_shadow_of(s0)
            sh = mk()
            dif = [k for k in s0.o if sh.o.get(k) != s0.o.get(k)]
            check("(5) %s: shadow net-free, own counted problem / ledger, options = live except %s" % (shape, dif),
                  sh.pass_net is None and sh.p is not s0.p and sh.led is not s0.led and dif == ["substep_net"])
            s0b, _r = build(TE.Case(shape), "IL0", znet, K.install, lambda: R4.RHEM4)
            il_gen.make_shadow_of(s0b)()
            ok, why = TE.same(TE.march(s0b, TE.Case(shape), dt, n), ref)
            check("(5) %s: building a shadow leaves the live run bit for bit %s" % (shape, why), ok)
            # (4) IL1
            for fmax, pmax in ((0.8, 0.5), (2.5, 1.1)):
                K.DIAG_ARMS["IL1"]["opts"].update(il_gate_full_max=fmax, il_gate_piece_max=pmax)
                K.DIAG_ARMS["IL1"]["il"].update(il_gate_full_max=fmax, il_gate_piece_max=pmax)
                s1, r1 = build(TE.Case(shape), "IL1", znet, K.install, lambda: R4.RHEM4)
                ac = il_gen._arm_checks(s1)
                TE.march(s1, TE.Case(shape), dt, n)
                r1.finish()
                if REAL_REC and fmax == 2.5:              # (7) the alpha start-up check through il_gen's own post step
                    il_gen.ST["arm_dir"] = os.path.join(tmp, "arm_%d" % len(shape))
                    rcf = il_gen.ST["il"].finish(0)
                    na = il_gen.alpha_post()
                    import il_checks as C
                    oka, ia = C.alpha(os.path.join(il_gen.ST["arm_dir"], "il", "alpha_check.json"))
                    check("(7) %s: il_rec finish rc %s; alpha check on the first full attempt: %s passes, max rel diff "
                          "%.2e (recorded est_bound vs independent hand path) %s" % (
                              shape, rcf, na, ia["max_rel_diff"], "PASS" if oka else "FAIL"), rcf == 0 and oka and na)
                d = os.path.join(tmp, "IL1_%d_%g" % (len(shape), fmax))
                os.makedirs(d)
                K.write_csv(os.path.join(d, "passes.csv"), r1.passes, K.PASS_COLS)
                import il_checks as C
                okg, info = C.gate(os.path.join(d, "passes.csv"), fmax, pmax, 0.2)
                check("(4) %s limits %s/%s: il_checks.gate %s (net calls %s, upper skips %s, ilcnt %s)" % (
                    shape, fmax, pmax, "PASS" if okg else "FAIL %s" % info["violations"][:2], info["n_net_calls"],
                    info["n_upper_skips"], s1.ilcnt), okg and s1.nzm_installed and s1.il["il_gate"] == "on" and
                    sum(info["n_net_calls"].values()) > 0)
                if fmax == 0.8:
                    check("(4) %s: the upper limit fired (%s)" % (shape, info["n_upper_skips"]),
                          sum(info["n_upper_skips"].values()) > 0)
                check("(6) %s: IL1 arm checks all ok %s" % (shape, {k: v["live"] for k, v in ac.items() if not v["ok"]}),
                      all(v["ok"] for v in ac.values()))
            K.DIAG_ARMS["IL1"]["opts"].update(il_gate_full_max=2.5, il_gate_piece_max=1.1)
            K.DIAG_ARMS["IL1"]["il"].update(il_gate_full_max=2.5, il_gate_piece_max=1.1)
    finally:
        Mo.Net.infer = Net0
        shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(1 for _n, v in OK if v)
    print("== test_il_gen: %d / %d %s" % (n_ok, len(OK), "ALL OK" if n_ok == len(OK) else "FAILURES"), flush=True)
    return 0 if n_ok == len(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
