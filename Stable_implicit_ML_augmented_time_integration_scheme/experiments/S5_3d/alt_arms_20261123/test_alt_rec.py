"""test_alt_rec.py -- laptop tests of the starting-guess net's records, inputs, loss and checkpoint on the REAL modules
(ml3d/features3d.pred_channels3, ml3d/g7/models, alt_rec, alt_train's numpy parts, alt_passes.load_guess); numpy, no jax.
python -B test_alt_rec.py
 (a) a record written from the real feature builder reads back; the target is formed in float64 and scaled before the cast
 (b) the algebra: y = t / sigma_t (a perfect net) gives u0 = u* to float32 accuracy and rho ~ 0; y = 0 gives u0 = u_Q and
     rho = 1 exactly; alt_train.log_rho_batch == alt_rec.rho2 (per-field and full-field weights)
 (c) inputs: cin 39 (F) / 45 (Fm); constants standardised; memory channels zero + flag 0 without memory
 (d) the fitted normalisation: sigma_t = rms of the FIT targets; the trainer's sample is O(1)
 (e) the checkpoint: fresh() shape + last layer x 0.01; save_net / load_net round trip keeps 'alt_norm';
     alt_passes.load_guess reads it through the environment and refuses a wrong kind
 (f) index() finds records by split / case / rung; need_bytes >= the file's size
 (g) the recorder (real feature builder) and the run-time guess build the SAME net input from the same history"""
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, SI)
sys.path.insert(1, HERE)
import numpy as np  # noqa: E402
from ml3d import features3d as F3  # noqa: E402
from ml3d.g7 import models as Mo  # noqa: E402
import alt_rec as AR  # noqa: E402
import alt_train as AT  # noqa: E402
import alt_passes as AP  # noqa: E402

NF = [0]
N = 8


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def state(rng, amp=1.0):
    g = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    u = np.stack([1.0 + 0.1 * np.sin(X + rng.uniform(0, 6)) * np.cos(Y), 0.2 * np.sin(Y + rng.uniform(0, 6)),
                  0.2 * np.cos(Z + rng.uniform(0, 6)), 0.1 * np.sin(X + Z), 2.5 + 0.2 * np.cos(X) * np.sin(Z)])
    return amp * u


def make(rng, h=0.01):
    un = state(rng)
    d1, d2 = 0.01 * state(rng), 0.001 * state(rng)
    um, uq = un - d1, un - 2 * d1 + d2
    fn, fm, fq = d1 / h, (d1 - 0.5 * d2) / h, (d1 - d2) / h
    kap, spd = 0.2 + 0.05 * un[0], np.abs(un[1]) + 1.0
    x, c, sQ = F3.pred_channels3(uq, um, un, fq, fm, fn, h, kap, spd, (0.1, 0.1, 0.1), consts=None, xp=np)
    uQ = F3.quintic_u(uq, um, un, fq, fm, fn, h)
    ustar = uQ + 1e-7 * state(rng)
    return dict(x=x, c=c, sQ=sQ, uQ=uQ, ustar=ustar, mem=0.9e-7 * state(rng),
                stash=dict(uq=uq, um=um, un=un, fq=fq, fm=fm, fn=fn, h=h, uQ=uQ))


class _Led(object):
    def __init__(self):
        self.keys = []

    def charge(self, key, k=1):
        self.keys.append((key, k))

    def suppress(self):
        import contextlib
        return contextlib.nullcontext()


def fake_sch():
    fl = types.SimpleNamespace(kappa=lambda u: 0.2 + 0.05 * u[0], speed=lambda u: np.abs(u[1]) + 1.0, dx=(0.1, 0.1, 0.1))
    return types.SimpleNamespace(p=types.SimpleNamespace(xp=np, norm=lambda a: float(np.linalg.norm(a)), w=None),
                                 fields=fl, led=_Led())


def main():
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp(prefix="alt_r_")
    try:
        w5 = np.array([1.0, 2.0, 2.0, 2.0, 0.5])
        recs = []
        for i in range(4):
            s = make(rng)
            b = s["sQ"].reshape(5, 1, 1, 1)
            t64 = (s["ustar"] - s["uQ"]) / b
            p = os.path.join(tmp, "fit" if i < 3 else "select", "CASE_64", "N0184", "rec_%04d.npz" % i)
            nb = AR.write(p, s["x"], s["mem"] / b if i % 2 else np.zeros_like(t64), t64,
                          AR.ws_of(w5 if i < 2 else np.broadcast_to(w5.reshape(5, 1, 1, 1), t64.shape), s["sQ"], t64.shape),
                          s["c"], s["sQ"], has_mem=i % 2, h=0.01, t1=0.1 * i, e0=1.0, e_mem=0.5, nu=2.0,
                          shadow_passes=9, shadow_nd=1e-13)
            recs.append((p, s, t64, nb))
        r = AR.read(recs[0][0])
        check("(a) record reads back: x %s float32, t float32, relative cast error %.1e (target ~1e-7 of the state)" % (
            r["x"].shape, float(np.max(np.abs(r["t"] - recs[0][2])) / np.max(np.abs(recs[0][2])))),
              r["x"].shape == (32, N, N, N) and r["x"].dtype == np.float32 and r["t"].dtype == np.float32
              and float(np.max(np.abs(r["t"] - recs[0][2])) / np.max(np.abs(recs[0][2]))) < 1e-6)
        idx = AR.index(tmp)
        check("(f) index: %d records, splits %s; need_bytes %d >= file %d" % (
            len(idx), sorted({x["split"] for x in idx}), AR.need_bytes((N, N, N)), recs[0][3]),
              len(idx) == 4 and {x["split"] for x in idx} == {"fit", "select"} and idx[0]["N"] == 184
              and AR.need_bytes((N, N, N)) >= recs[0][3])
        norm = AR.norm_meta("Fm", [x["path"] for x in idx if x["split"] == "fit"])
        rms = np.sqrt(np.mean([np.mean(AR.read(x["path"])["t"].astype(np.float64) ** 2, axis=(1, 2, 3))
                               for x in idx if x["split"] == "fit"], axis=0))
        check("(d) sigma_t == rms of the FIT targets; n_fit %d, with memory %d" % (norm["n_fit"], norm["n_fit_mem"]),
              np.allclose(norm["sigma_t"], rms, rtol=1e-12) and norm["n_fit"] == 3 and norm["n_fit_mem"] == 1)
        for kind, cin in (("F", 39), ("Fm", 45)):
            meta = dict(norm, kind=kind)
            for j, (p, s, t64, _) in enumerate(recs):
                d = AR.read(p)
                X, T, ws = AR.sample(d, meta)
                okc = X.shape == (cin, N, N, N) and X.dtype == np.float32
                cz = (s["c"] - np.asarray(norm["c_mu"])) / np.asarray(norm["c_sd"])
                okc = okc and np.allclose(X[32:39, 0, 0, 0], cz, rtol=1e-5, atol=1e-6) and np.all(X[32:39] == X[32:39, :1, :1, :1])
                if kind == "Fm":
                    okc = okc and float(X[44, 0, 0, 0]) == float(j % 2) and (j % 2 or not np.any(X[39:44]))
                if j in (0, 3):
                    check("(c) %s record %d: input %s, constants standardised, memory flag %s" % (
                        kind, j, X.shape, (float(X[44, 0, 0, 0]) if kind == "Fm" else "-")), bool(okc))
                # (b) perfect net and zero net
                u_perf = AR.start(s["uQ"], s["sQ"], T.astype(np.float64), meta, np)
                u_zero = AR.start(s["uQ"], s["sQ"], np.zeros_like(T, dtype=np.float64), meta, np)
                e0 = np.linalg.norm(s["ustar"] - s["uQ"])
                wsb = np.broadcast_to(ws.reshape(5, 1, 1, 1) if ws.ndim == 1 else ws, T.shape).astype(np.float64)
                lr0 = AT.log_rho_batch(np.zeros_like(T)[None], T[None], wsb[None], np)[0]
                lrh = AT.log_rho_batch(0.5 * T[None], T[None], wsb[None], np)[0]
                num, den = AR.rho2(T.astype(np.float64), 0.5 * T.astype(np.float64), ws, np)
                if j in (0, 3) and kind == "F":
                    check("(b) record %d: perfect net -> |u0 - u*| / |u_Q - u*| = %.1e; zero net -> u0 == u_Q; log rho(0) "
                          "= %.2e, log rho(T/2) = %.6f == ln 0.5, == alt_rec.rho2 %.6f" % (
                              j, np.linalg.norm(u_perf - s["ustar"]) / e0, lr0, lrh, AR.log_rho(num, den)),
                          np.linalg.norm(u_perf - s["ustar"]) / e0 < 1e-5 and np.array_equal(u_zero, s["uQ"])
                          and abs(lr0) < 1e-12 and abs(lrh - np.log(0.5)) < 1e-6
                          and abs(AR.log_rho(num, den) - lrh) < 1e-9)
            check("(d) %s trainer sample O(1): rms T %.3f" % (kind, float(np.sqrt(np.mean(T.astype(np.float64) ** 2)))),
                  0.05 < float(np.sqrt(np.mean(T.astype(np.float64) ** 2))) < 20.0)
        X, T, W = AT.batch_of([x for x in idx if x["split"] == "fit"], dict(norm, kind="Fm"))
        check("(d) batch: X %s T %s W %s float32, weights normalised to max 1" % (X.shape, T.shape, W.shape),
              X.shape == (3, 45, N, N, N) and T.shape == W.shape == (3, 5, N, N, N) and W.dtype == np.float32
              and np.allclose(W.reshape(3, -1).max(axis=1), 1.0))
        # (e) checkpoint
        for kind in ("F", "Fm"):
            P, sp = AT.fresh(kind, 0)
            P1, _ = AT.fresh(kind, 1)
            ref = Mo.init_params(sp, 3, 0, AR.FORM)
            out = os.path.join(tmp, "models", "%s_s0" % kind)
            m = dict(kind="P1alt", arch=AR.ARCH, cin=AR.cin(kind), cout=5, d=3, kernel=3, form=AR.FORM,
                     macs_per_point=Mo.macs_per_point(sp, 3, AR.FORM), name="%s_s0" % kind, framework=Mo.FRAMEWORK,
                     complete=True, alt_norm=dict(norm, kind=kind))
            Mo.save_net(out, Mo.Net(sp, P, m, 3, AR.FORM), m)
            net = Mo.load_net(out)
            check("(e) %s: cin %d, last layer x 0.01 (bias 0), seeds differ, round trip keeps alt_norm, MAC %d" % (
                kind, sp[0][0], net.meta["macs_per_point"]),
                  sp[0][0] == AR.cin(kind) and np.allclose(P[-1][0], 0.01 * ref[-1][0]) and not np.any(P[-1][1])
                  and np.array_equal(P[0][0], ref[0][0]) and not np.array_equal(P[0][0], P1[0][0])
                  and net.meta["alt_norm"]["kind"] == kind and np.array_equal(net.params[0][0], P[0][0]))
            os.environ["ALT_NN1_" + kind] = out
            g = AP.load_guess(types.SimpleNamespace(fields="FIELDS"), kind)
            check("(e) %s: load_guess reads the checkpoint (memory input %s)" % (kind, g.mem),
                  g.mem == (kind == "Fm") and g.fl == "FIELDS" and g.meta["kind"] == kind)
        os.environ["ALT_NN1_F"] = os.path.join(tmp, "models", "Fm_s0")
        try:
            AP.load_guess(types.SimpleNamespace(fields=None), "F")
            bad = True
        except ValueError:
            bad = False
        check("(e) a checkpoint of the other kind is refused", not bad)
        # (g) run time == training: the recorder's record (real builder) and the run-time guess see the SAME input
        s = make(rng)
        sch = fake_sch()
        rc = AP.Recorder(sch, 1, 5, out=os.path.join(tmp, "g", "fit", "C_64", "N0100"))
        pth = rc.write(sch, s["stash"], s["ustar"], dict(passes=7, nd_last=1e-13), s["mem"], 0.3)
        d = AR.read(pth)
        for kind in ("F", "Fm"):
            meta = dict(norm, kind=kind)
            Xt, Tt, _ = AR.sample(d, meta)
            seen = {}

            class Net(object):
                def infer(self, X, T=Tt):
                    seen["X"] = np.asarray(X)
                    return T.astype(np.float64)
            g = AP.NN1Guess(sch, types.SimpleNamespace(meta=dict(alt_norm=meta)))
            g.net = Net()
            u0 = g.guess(sch, s["stash"], s["mem"])
            check("(g) %s: run-time input == trainer input (max diff %.1e); a perfect net output gives u0 = u* (%.1e of "
                  "the predictor error); recorded e0 %.3e" % (
                      kind, float(np.max(np.abs(seen["X"] - Xt))),
                      np.linalg.norm(u0 - s["ustar"]) / np.linalg.norm(s["uQ"] - s["ustar"]), float(d["e0"])),
                  seen["X"].shape == Xt.shape and float(np.max(np.abs(seen["X"] - Xt))) < 1e-5
                  and np.linalg.norm(u0 - s["ustar"]) / np.linalg.norm(s["uQ"] - s["ustar"]) < 1e-5
                  and abs(float(d["e0"]) - np.linalg.norm(s["ustar"] - s["uQ"])) < 1e-18 and int(d["has_mem"]) == 1
                  and sch.led.keys[-2:] == [("feat[pred_channels3]", 1), ("nn[nn1_%s]" % kind, 1)])
        fs = AR.f_stats([1.0, 2.0, 4.0, None, float("nan")])
        check("(f) f statistics ignore missing values: n %d median %s" % (fs["n"], fs["median"]),
              fs["n"] == 3 and fs["median"] == 2.0)
    finally:
        for k in ("ALT_NN1_F", "ALT_NN1_Fm"):
            os.environ.pop(k, None)
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_alt_rec: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
