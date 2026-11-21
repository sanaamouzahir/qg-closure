"""hl_diag8.py -- DIAGNOSTIC / RECORD ONLY (Sanaa, 20 Nov: "Diagnose + deliver 15").  Item-7 run HERMES lock6, KHr_64
(kappa0 0.003), N 520 (job 29725053) returned nof rc 1: at step 109, attempt 0, pass 2 -- the run's FIRST net call --
the net correction c was NaN on every field (D, rate NaN); the lock rejected the attempt (rate_nonfinite) and fell back.
This file reruns that run into a NEW folder with a hook that changes NO arithmetic of the scheme or the net:
  * armed only by HL_DIAG_NET=1 (off by default: install() returns without touching the scheme);
  * wraps the scheme INSTANCE's _nn2_corr (outermost, around nzm's projection) and _nn (the net call) to OBSERVE their
    arguments and results; on the first net call, and on every call whose correction or net output is non-finite (at
    most HL_DIAG_MAX dumps, default 3), it writes <out>/diag/call_<i>.npz (u, u_n, d, d_prev, kappa, x = the net's real
    input, y = its real output, c = the returned correction) and call_<i>.json:
      - the input state: finite?, per-field min / max, rho min, p min (axis_speeds' formula), kappa min / max;
      - the feature build replayed STEP BY STEP in numpy float64 (ml3d/g7/features.py pass_channels, each operation
        tagged with its file:line): sd = max|d| per field (:78), su (:79), q (:80), sigma_f and s (target_norm, :83 /
        :111), rho (:51), v (:52), p (:53), c (:54), a_i (:55), vmax (:85), a/vmax (:86), kmax (:87), sig / cfl / C /
        the 4 logs (:64 / :67 / :68 / :69), the standardised constants (:89), d_prev/sd (:90), d/sd and (u-un)/su (:92);
        the FIRST operation that yields a non-finite value; the max |value| of every channel against the float32 range
        (the net runs in float32: ml3d/g7/models.py:130 casts x with jnp.asarray(x, float32));
      - the net's real input x: finite?, per-channel max |x|, channels beyond float32 max; the real output y: finite?;
        y re-inferred from the same x twice (determinism) on the device.
  * nothing is charged to the ledger by the hook (kappa through fields.kappa, numpy replica, net.inner.infer directly).
The run is the item-7 run exactly (hl_job8.run_one: the lock6 flag set, the declared overrides, the recorder), only
stopped after --max-steps counted steps (default 111: step 109 is inside).
    HL_DIAG_NET=1 python -B hl_diag8.py --hl HL9 --case KHr_64 --N 520 --arm hermes_lock6 --out-root HL9/run [--max-steps 111]"""
import argparse
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

F32_MAX = float(np.finfo(np.float32).max)


def _st(a):
    a = np.asarray(a, dtype=np.float64)
    fin = np.isfinite(a)
    return dict(finite=bool(fin.all()), n_nonfinite=int((~fin).sum()),
                min=(float(a[fin].min()) if fin.any() else None), max=(float(a[fin].max()) if fin.any() else None),
                absmax=(float(np.abs(a[fin]).max()) if fin.any() else None))


def _pf(a):
    """per field (axis 0)"""
    a = np.asarray(a, dtype=np.float64)
    return [_st(a[i]) for i in range(a.shape[0])]


def replay(d, d_prev, u, un, kap, gamma, h, dx, consts, q_in, target_norm):
    """pass_channels in numpy float64, op by op, every op's finiteness; -> (ops, first non-finite op or None)"""
    ops = []
    AX = (1, 2, 3)

    def rec(name, line, val):
        ops.append(dict(op=name, line=(line if isinstance(line, str) else "ml3d/g7/features.py:%s" % line), **_st(val)))
        return val
    with np.errstate(all="ignore"):
        for nm, z in (("input d (Picard increment)", d), ("input d_prev", d_prev), ("input u (iterate)", u),
                      ("input u_n", un), ("input kappa(u)", kap)):
            if z is not None:
                rec(nm, "integrators/scheme/rhem3.py:2495 (pass_channels arguments)", z)
        sd = rec("sd = max(max|d|, 1e-300) per field", 78, np.maximum(np.max(np.abs(d), axis=AX), 1e-300))
        su = rec("su = max(max|u-un|, 1e-300) per field", 79, np.maximum(np.max(np.abs(u - un), axis=AX), 1e-300))
        q = max(float(q_in), 1e-3)
        rec("q = max(rate, 1e-3)", 80, np.asarray([q]))
        if target_norm is not None:
            sig = np.asarray(target_norm["sigma"], dtype=np.float64)
            rec("sigma_f (manifest target_norm)", 108, sig)
            rec("s = sigma_f * sd", 111, sig * sd)
        else:
            rec("s = q * sd", 81, q * sd)
        rho = rec("rho = u[0]", 51, u[0])
        v = rec("v = u[1:4] / rho", 52, u[1:4] / rho)
        p = rec("p = (g-1)(E - rho|v|^2/2)", 53, (gamma - 1.0) * (u[4] - 0.5 * rho * np.sum(v * v, axis=0)))
        c = rec("c = sqrt(max(g p / rho, 0))", 54, np.sqrt(np.maximum(gamma * p / rho, 0.0)))
        vel = rec("a_i = |v_i| + c", 55, np.abs(v) + c)
        vmax = rec("vmax = max a_i", 85, np.max(np.abs(vel), axis=AX))
        rec("a_i / (vmax + 1e-300)", 86, np.abs(vel) / (vmax + 1e-300)[:, None, None, None])
        kmax = float(rec("kmax = max kappa", 87, np.asarray([np.max(kap)]))[0])
        sg = 0.0
        for dd in dx:
            sg = sg + 4.0 * h * kmax / float(dd) ** 2
        rec("sig = sum 4 h kmax / dx^2", 64, np.asarray([sg]))
        cfl = 0.0
        for i, dd in enumerate(dx):
            cfl = cfl + vel[i] * h / float(dd)
        rec("cfl = sum a_i h / dx_i", 67, cfl)
        C = float(np.max(cfl))
        rec("C = max cfl", 68, np.asarray([C]))
        raw = rec("raw consts [log10 h, log10(sig+1e-300), log10(C+1e-12), log10 q]", 69,
                  np.asarray([np.log10(h), np.log10(sg + 1e-300), np.log10(C + 1e-12), np.log10(q)]))
        if consts is not None:
            rec("standardised consts (c - mu) / sd", 89, (raw - np.asarray(consts[0])) / np.asarray(consts[1]))
        dp = np.zeros_like(d) if d_prev is None else d_prev / sd[:, None, None, None]
        rec("d_prev / sd", 90, dp)
        rec("d / sd", 92, d / sd[:, None, None, None])
        rec("(u - un) / su", 92, (u - un) / su[:, None, None, None])
        rec("kappa / (kmax + 1e-300)", 92, kap / (kmax + 1e-300))
        per = dict(d_over_sd=np.max(np.abs(d / sd[:, None, None, None]), axis=AX).tolist(),
                   dprev_over_sd=np.max(np.abs(dp), axis=AX).tolist(),
                   du_over_su=np.max(np.abs((u - un) / su[:, None, None, None]), axis=AX).tolist(),
                   sd=sd.tolist(), su=su.tolist(),
                   sd_prev=(np.max(np.abs(d_prev), axis=AX).tolist() if d_prev is not None else None))
    first = next((o for o in ops if not o["finite"]), None)
    over32 = [o for o in ops if o["absmax"] is not None and o["absmax"] > F32_MAX]
    return ops, first, over32, per


class Diag(object):
    def __init__(self, sch, out, max_dumps):
        self.sch, self.out, self.max_dumps = sch, out, max_dumps
        self.ncall, self.ndump, self.last = 0, 0, None
        os.makedirs(out, exist_ok=True)

    def nn(self, f):
        def _nn(net, *x):
            y = f(net, *x)
            self.last = (net, x, y)
            return y
        return _nn

    def corr(self, f):
        def _nn2_corr(d, d_prev, u, un, h, q_in, *a, **k):
            self.last = None
            c = f(d, d_prev, u, un, h, q_in, *a, **k)
            i = self.ncall
            self.ncall += 1
            try:
                bad = not bool(np.isfinite(np.asarray(c)).all())
                if self.ndump < self.max_dumps and (i == 0 or bad):
                    self.ndump += 1
                    self.dump(i, d, d_prev, u, un, h, q_in, c)
            except Exception as ex:                          # noqa: BLE001  the diagnostic never breaks the run
                with open(os.path.join(self.out, "call_%d_error.txt" % i), "w") as fh:
                    fh.write("%s: %s\n" % (type(ex).__name__, ex))
            return c
        return _nn2_corr

    def dump(self, i, d, d_prev, u, un, h, q_in, c):
        import jax.numpy as jnp
        sch = self.sch
        F = sch.fields
        net0 = sch.pass_net
        inner = getattr(net0, "inner", net0)
        U, UN, Dd = (np.asarray(z, dtype=np.float64) for z in (u, un, d))
        DP = None if d_prev is None else np.asarray(d_prev, dtype=np.float64)
        kap = np.asarray(F.kappa(u), dtype=np.float64)
        net, x, y = self.last if self.last else (None, None, None)
        X = None if x is None else np.asarray(x[0], dtype=np.float64)
        Y = None if y is None else np.asarray(y, dtype=np.float64)
        np.savez(os.path.join(self.out, "call_%d.npz" % i), u=U, un=UN, d=Dd, d_prev=(DP if DP is not None else
                                                                                         np.zeros(0)),
                 kappa=kap, x=(X if X is not None else np.zeros(0)), y=(Y if Y is not None else np.zeros(0)),
                 c=np.asarray(c, dtype=np.float64))
        meta = getattr(inner, "meta", {}) or {}
        ops, first, over32, per = replay(Dd, DP, U, UN, kap, float(F.g), float(h), [float(z) for z in F.dx],
                                         meta.get("consts"), float(q_in if not isinstance(q_in, (tuple, list))
                                                                   else q_in[0]), meta.get("target_norm"))
        rep = dict(call=i, h=float(h), q_in=(q_in if isinstance(q_in, (int, float)) else str(q_in)),
                   state=dict(u=_pf(U), un=_pf(UN), d=_pf(Dd), d_prev=(_pf(DP) if DP is not None else None),
                              kappa=_st(kap)),
                   replay=ops, first_nonfinite_op=first, ops_beyond_float32=[o["op"] for o in over32], per_field=per,
                   sigma_f=(meta.get("target_norm") or {}).get("sigma"), consts=meta.get("consts"),
                   net=dict(name=getattr(inner, "name", None), cin=meta.get("cin"), cout=meta.get("cout")),
                   correction_c=_pf(np.asarray(c, dtype=np.float64)))
        if X is not None:
            rep["x"] = dict(finite=bool(np.isfinite(X).all()), shape=list(X.shape),
                            absmax_per_channel=[(float(np.abs(X[j]).max()) if np.isfinite(X[j]).all() else None)
                                                for j in range(X.shape[0])],
                            nonfinite_channels=[j for j in range(X.shape[0]) if not np.isfinite(X[j]).all()],
                            beyond_float32_channels=[j for j in range(X.shape[0])
                                                     if np.isfinite(X[j]).all() and np.abs(X[j]).max() > F32_MAX],
                            x32_finite=bool(np.isfinite(X.astype(np.float32)).all()))
        if Y is not None:
            rep["y"] = dict(finite=bool(np.isfinite(Y).all()), per_field=_pf(Y))
            try:
                y1 = np.asarray(inner.infer(jnp.asarray(X)), dtype=np.float64)
                y2 = np.asarray(inner.infer(jnp.asarray(X)), dtype=np.float64)
                rep["y_reinfer"] = dict(finite1=bool(np.isfinite(y1).all()), finite2=bool(np.isfinite(y2).all()),
                                        equal12=bool(np.array_equal(y1, y2, equal_nan=True)),
                                        equal_to_run=bool(np.array_equal(y1, Y, equal_nan=True)))
            except Exception as ex:                          # noqa: BLE001
                rep["y_reinfer"] = "%s: %s" % (type(ex).__name__, ex)
        with open(os.path.join(self.out, "call_%d.json" % i), "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, default=str)


def install(sch, out, max_dumps=3):
    """arm the observation hook on one scheme instance -- ONLY when HL_DIAG_NET=1 (else nothing happens)"""
    if os.environ.get("HL_DIAG_NET") != "1":
        return None
    D = Diag(sch, out, max_dumps)
    sch._nn = D.nn(sch._nn)
    sch._nn2_corr = D.corr(sch._nn2_corr)
    sch.hl_diag = D
    return D


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="KHr_64")
    ap.add_argument("--N", type=int, default=520)
    ap.add_argument("--arm", default="hermes_lock6")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--max-steps", type=int, default=111)
    ap.add_argument("--hl", required=True, help="this diagnostic's own folder (net data root, provenance)")
    ap.add_argument("--run1", default=None, help="the conduction sweep's run_1 (TGVk0p1_64 only)")
    a = ap.parse_args(argv)
    if os.environ.get("HL_DIAG_NET") != "1":
        raise SystemExit("hl_diag8: HL_DIAG_NET=1 is required (the hook is off by default)")
    import hl_job8 as J8
    import hl_driver as D0
    # the item-7 child environment of this case / arm, exactly (hl_job8.case_env8: reference roots, in-run pricing off,
    # HERMES: the champion net + stop reads D), applied to this process (the run is in-process here)
    e = J8.case_env8(a.hl, a.run1 or J8.CS16, a.case, D0.who_of(a.arm), "diag_%s_%s_N%04d" % (a.case, a.arm, a.N))
    for k in [k for k in os.environ if k not in e]:
        del os.environ[k]
    os.environ.update(e)
    from integrators.scheme import hermlocked_rec as HR
    out = os.path.join(a.out_root, "diag")
    inst0 = HR.install
    md = int(os.environ.get("HL_DIAG_MAX", "3"))

    def install_rec_then_diag(sch, *aa, **kw):
        r = inst0(sch, *aa, **kw)
        install(sch, out, md)
        return r
    HR.install = install_rec_then_diag
    rc = J8.run_one(a)
    print("[hl_diag8] rc %s; dumps in %s: %s" % (rc, out, sorted(os.listdir(out)) if os.path.isdir(out) else None),
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
