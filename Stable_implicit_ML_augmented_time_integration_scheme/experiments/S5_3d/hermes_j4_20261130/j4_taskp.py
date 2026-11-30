"""j4_taskp.py -- J4a task P (TO_LANE_012 A7): the price of a fire.  Each map is evaluated on ONE 64^3 state, alone on
the card, timed as hn_inloop.time_lin times LIN (5 warm-ups, then the median of 30 blocked calls); the price in
right-hand-side evaluations is hn_inloop.price's rule (FROM_LANE_009): price_per_fire = (t_map / t_N2) x (the case's
measured N2 price of the V2 pricer) + 1 axpy.

Maps:
  A-L0 .. A-L6        the stencil as implemented now (hn_inloop.lin_c_fn's form: one periodic roll per feature), with
                      the offsets / coupling of the task
  A-L3_conv, A-L1_conv the same stencil written as ONE convolution per axis (10 -> 5 channels, zeros between the taps)
  N2, N2_w4, N2_w16, N2_d111   the network forward (ml3d.g7.models.forward, float32, the run time's call)
  LIN+N2, A-L1+N2     stencil (as implemented now) plus N2 in one call
Two commands, two processes (the pricer's import chain is the solver's: no jax before it):
    python j4_taskp.py time  --out DIR [--n 64]      (GPU, jax)  -> taskp_timing.json
    python j4_taskp.py price --out DIR               (no jax)    -> taskp.csv  (columns map, ms, ratio_to_N2,
                                                                   price_per_fire[_<case>], n2_price_<case>, axpy_<case>)"""
import argparse
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402

TG = JC.TG
PRICE_CASES = (("TGVk0p2_64", 165), ("KHr_64", 226))        # one J2-fast rung of each case (the price is the case's)
STENCILS = {"A-L0": (), "A-L1": (1,), "A-L2": (1, 4), "A-L3": (1, 4, 8), "A-L4": (1, 2, 4, 8), "A-L5": (1, 2, 3, 4)}


def offs_of(vals):
    return [(None, 0)] + [(ax, s * v) for ax in TG.AXES for v in vals for s in (1, -1)]


def roll_fn(offs, own=False):
    """c = (sigma max|d|) (W x), x = d / max|d|, d_prev / max|d| at the offsets: hn_inloop.lin_c_fn for any offset list.
    own: field f from its own two channels only (A-L6; W (5, 2 n_off))"""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def f(W, sigma, d, dp):
        sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)
        b = sd[:, None, None, None]
        x = jnp.concatenate([d / b, dp / b], axis=0)
        c = jnp.zeros_like(d)
        if own:
            cs = []
            for fi in range(5):
                acc, j = jnp.zeros_like(d[0]), 0
                for g in (fi, 5 + fi):
                    for ax, o in offs:
                        acc = acc + W[fi, j] * (x[g] if ax is None else jnp.roll(x[g], -o, axis=ax))
                        j += 1
                cs.append(acc)
            c = jnp.stack(cs)
        else:
            j = 0
            for g in range(10):
                for ax, o in offs:
                    xs = x[g] if ax is None else jnp.roll(x[g], -o, axis=ax)
                    c = c + W[:, j][:, None, None, None] * xs[None]
                    j += 1
        return (sigma * sd)[:, None, None, None] * c
    return f


def conv_kernels(W, vals):
    """W (5, 10 n_off) in the roll form's feature order -> three kernels (5, 10, width) (one per axis; the centre tap in
    axis 0's kernel), width = 2 max(vals) + 1; cross-correlation convention: out(i) = sum_t K[t] x(i + t - R)"""
    offs = offs_of(vals)
    R = max(vals) if vals else 0
    K = np.zeros((3, 5, 10, 2 * R + 1))
    W = np.asarray(W).reshape(5, 10, len(offs))
    for j, (ax, o) in enumerate(offs):
        K[0 if ax is None else ax, :, :, R + o] += W[:, :, j]
    return K, R


def conv_fn(vals):
    import jax
    import jax.numpy as jnp
    from jax import lax
    R = max(vals) if vals else 0

    @jax.jit
    def f(K, sigma, d, dp):
        sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)
        b = sd[:, None, None, None]
        x = jnp.concatenate([d / b, dp / b], axis=0)[None]
        c = 0.0
        for ax in range(3):
            pad = [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
            pad[2 + ax] = (R, R)
            ks = [1, 1, 1]
            ks[ax] = 2 * R + 1
            c = c + lax.conv_general_dilated(jnp.pad(x, pad, mode="wrap"), K[ax].reshape((5, 10) + tuple(ks)), (1, 1, 1),
                                             "VALID", dimension_numbers=("NCDHW", "OIDHW", "NCDHW"),
                                             precision=lax.Precision.HIGHEST)
        return (sigma * sd)[:, None, None, None] * c[0]
    return f


def med(f, warm=5, n=30):
    """hn_inloop.time_lin's rule"""
    for _ in range(warm):
        f().block_until_ready()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f().block_until_ready()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def timing(a):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    n = int(a.n)
    rng = np.random.default_rng(0)
    sig = jnp.asarray(rng.uniform(size=5))
    d, dp = (jnp.asarray(rng.normal(size=(5, n, n, n))) for _ in range(2))
    x = jnp.asarray(rng.normal(size=(1, 26, n, n, n)), jnp.float32)
    T, chk = {}, {}
    Ws = {}
    for nm, vals in STENCILS.items():
        offs = offs_of(vals)
        Ws[nm] = jnp.asarray(rng.normal(size=(5, 10 * len(offs))))
        fl = roll_fn(offs)
        T[nm] = med(lambda fl=fl, W=Ws[nm]: fl(W, sig, d, dp), a.warm, a.reps)
    W6 = jnp.asarray(rng.normal(size=(5, 38)))
    f6 = roll_fn(offs_of((1, 4, 8)), own=True)
    T["A-L6"] = med(lambda: f6(W6, sig, d, dp), a.warm, a.reps)
    for nm in ("A-L3", "A-L1"):
        K, _ = conv_kernels(np.asarray(Ws[nm]), STENCILS[nm])
        Kj = jnp.asarray(K)
        fc = conv_fn(STENCILS[nm])
        T[nm + "_conv"] = med(lambda fc=fc, Kj=Kj: fc(Kj, sig, d, dp), a.warm, a.reps)
        ref = roll_fn(offs_of(STENCILS[nm]))(Ws[nm], sig, d, dp)
        chk[nm + "_conv"] = float(jnp.max(jnp.abs(fc(Kj, sig, d, dp) - ref)) / jnp.max(jnp.abs(ref)))
    nets = {"N2": [(26, 8, 1), (8, 8, 4), (8, 5, 8)], "N2_w4": [(26, 4, 1), (4, 4, 4), (4, 5, 8)],
            "N2_w16": [(26, 16, 1), (16, 16, 4), (16, 5, 8)], "N2_d111": [(26, 8, 1), (8, 8, 1), (8, 5, 1)]}
    assert nets["N2"] == Mo.layer_spec("dil2t_w8", 26, 5)
    fns = {}
    for nm, spec in nets.items():
        P = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
        fn = jax.jit(lambda P_, x_, spec=spec: Mo.forward(P_, x_, spec, 3, "sep"))
        fns[nm] = (fn, P)
        T[nm] = med(lambda fn=fn, P=P: fn(P, x), a.warm, a.reps)
    fn, P = fns["N2"]
    for nm, st in (("LIN+N2", "A-L3"), ("A-L1+N2", "A-L1")):
        fl = roll_fn(offs_of(STENCILS[st]))
        both = jax.jit(lambda W, P_, st_=fl: st_(W, sig, d, dp) + (sig * 1.0)[:, None, None, None] * fn(P_, x)[0])
        T[nm] = med(lambda both=both, W=Ws[st]: both(W, P), a.warm, a.reps)
    out = dict(seconds=T, ratio_to_N2={k: v / T["N2"] for k, v in T.items()}, conv_vs_roll_max_rel_dev=chk, grid=n,
               device=str(jax.devices()[0]), rule="median of %d blocked calls after %d warm-ups, alone on the card "
               "(hn_inloop.time_lin)" % (a.reps, a.warm))
    JC.wjson(os.path.join(a.out, "taskp_timing.json"), out)
    JC.say("j4_taskp", "timing: %s" % {k: "%.3f ms" % (1e3 * v) for k, v in T.items()})
    return 0


def price(a):
    """no jax in this process.  The V2 pricer (hl_job8.price8 on the case's staged tables, as hn_inloop.price)"""
    tm = JC.rjson(os.path.join(a.out, "taskp_timing.json"))
    if not tm:
        raise SystemExit("j4_taskp price: no timing")
    for k in ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE"):     # bn_aprime.clean_parent_env: in-run pricing off
        os.environ.pop(k, None)
    pr, err = {}, {}
    try:
        import hn_inloop as HI                               # sets hl_job8.inputs_dir to the staged tables, read in place
        from integrators.tools import ledger3d as LG
        for case, N in PRICE_CASES:
            try:
                P_ = HI.J8.price8(None, case, N, None)
                pr[case] = dict(n2=float(getattr(P_, "net_price")), axpy=float(P_({("run", LG.vkey("axpy", HI.NVEC)): 1})))
            except Exception as ex:                          # noqa: BLE001  named in the report
                err[case] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    except Exception as ex:                                  # noqa: BLE001
        err["import"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    rows = []
    for m, t in tm["seconds"].items():
        row = dict(map=m, ms=1e3 * t, ratio_to_N2=tm["ratio_to_N2"][m])
        for i, (case, _) in enumerate(PRICE_CASES):
            if case in pr:
                v = tm["ratio_to_N2"][m] * pr[case]["n2"] + pr[case]["axpy"]
                row["price_per_fire_%s" % case] = v
                row["n2_price_%s" % case], row["axpy_%s" % case] = pr[case]["n2"], pr[case]["axpy"]
                if i == 0:
                    row["price_per_fire"] = v
        rows.append(row)
    cols = ["map", "ms", "ratio_to_N2", "price_per_fire"]
    for case, _ in PRICE_CASES:
        cols += ["price_per_fire_%s" % case, "n2_price_%s" % case, "axpy_%s" % case]
    JC.write_csv(os.path.join(a.out, "taskp.csv"), rows, cols)
    JC.wjson(os.path.join(a.out, "taskp_price.json"), dict(
        prices=pr, errors=err, rule="price_per_fire = (t_map / t_N2) x N2 price + 1 axpy (hn_inloop.price); the column "
        "price_per_fire is %s's" % PRICE_CASES[0][0], ok=not err))
    JC.say("j4_taskp", "price: %s; errors %s" % (pr, err))
    return 0 if not err else 8


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("time", "price"))
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--reps", type=int, default=30)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return timing(a) if a.cmd == "time" else price(a)


if __name__ == "__main__":
    sys.exit(main())
