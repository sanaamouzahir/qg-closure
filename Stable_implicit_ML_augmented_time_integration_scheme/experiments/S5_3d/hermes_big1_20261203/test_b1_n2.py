"""test_b1_n2.py -- the unit tests T1-T7 of the order (section 3.3), all of which must pass before any data work, plus
(J) the jax map == the numpy reference.  Run:  python -B test_b1_n2.py   (exit 0 = ALL OK; numpy, jax for (J) only)."""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
for _d in (os.path.join(S5, "hermes_j4_20261130"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import b1_n2 as N  # noqa: E402

RES = []


def check(name, ok, msg):
    RES.append((name, bool(ok)))
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, msg))


def rand_field(rng, nd, n, nf=1):
    return rng.normal(size=(nf,) + (n,) * nd)


def t1():
    """parameter count 281 for d = 1, 2, 3 (the same tensors serve every d; counted from the tensors used in a forward)"""
    P = N.init_params(0)
    got = []
    for nd, n in ((1, 32), (2, 16), (3, 8)):
        x = np.zeros((1, 2) + (n,) * nd)
        N.forward_np(P, x)
        got.append(N.n_params(P))
    check("T1", got == [281, 281, 281] and N.N_PARAMS == 281,
          "params d=1,2,3: %s (264 weights + 17 biases: %d + %d)" % (
              got, sum(np.size(W) for W, _ in P), sum(np.size(b) for _, b in P)))


def t2():
    """axis permutation: permuting the input axes permutes the output the same way, to round-off (float64)"""
    rng = np.random.default_rng(2)
    P = N.random_params(2)
    worst = 0.0
    for nd, n, perms in ((2, 24, [(1, 0)]), (3, 16, [(1, 0, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)])):
        x = rng.normal(size=(2, 2) + (n,) * nd)
        y = N.forward_np(P, x)
        for p in perms:
            xp = np.transpose(x, (0, 1) + tuple(2 + a for a in p))
            yp = N.forward_np(P, xp)
            worst = max(worst, float(np.max(np.abs(yp - np.transpose(y, (0,) + tuple(1 + a for a in p))))))
    check("T2", worst <= 1e-12, "max |N2(perm x) - perm N2(x)| = %.2e over d = 2 (1 perm), d = 3 (4 perms)" % worst)


def t3():
    """constant input: the output on a constant field is the same for d = 1, 2, 3"""
    P = N.random_params(3)
    vals = []
    for c0, c1 in ((0.7, -0.2), (-1.0, 0.5), (0.0, 0.0)):
        row = []
        for nd, n in ((1, 32), (2, 16), (3, 8)):
            x = np.empty((1, 2) + (n,) * nd)
            x[:, 0], x[:, 1] = c0, c1
            y = N.forward_np(P, x)
            if np.ptp(y) > 1e-14:
                row.append(np.nan)
            row.append(float(y.reshape(-1)[0]))
        vals.append(row)
    spread = max(max(r) - min(r) for r in vals)
    check("T3", np.isfinite(spread) and spread <= 1e-14,
          "outputs on 3 constant inputs, d = 1 / 2 / 3: %s; max spread %.1e" % (
              [["%.15f" % v for v in r] for r in vals], spread))


def t4():
    """receptive field: perturbing one cell changes the output within 27 cells per axis and no further; the changed set is
    exactly the reachable set (21 / 105 / 301 cells)"""
    rng = np.random.default_rng(4)
    P = N.random_params(4)
    msgs, ok = [], True
    for nd, n in ((1, 64), (2, 40), (3, 32)):
        x = rng.normal(size=(1, 2) + (n,) * nd)
        c = (n // 2,) * nd
        y0 = N.forward_np(P, x)
        x1 = x.copy()
        x1[(0, 0) + c] += 0.37
        x1[(0, 1) + c] -= 0.21
        ch = np.argwhere(N.forward_np(P, x1)[0] != y0[0])
        off = {tuple(int(v) for v in (r - np.array(c))) for r in ch}
        want = N.reach_set(nd)
        span = max(max(abs(v) for v in o) for o in off)
        ok &= off == want and span == N.HALF
        msgs.append("d=%d: %d cells changed (expected %d, equal sets %s), max |offset| per axis %d" % (
            nd, len(off), len(want), off == want, span))
    check("T4", ok, "; ".join(msgs) + " (27 = 2 x 13 + 1)")


def t5():
    """one weight tensor: the state dict holds no per-axis or per-field weight"""
    sd = N.state_dict(N.init_params(0))
    shapes = {k: tuple(np.shape(v)) for k, v in sd.items()}
    want = {"l0.W": (8, 2, 3), "l0.b": (8,), "l1.W": (8, 8, 3), "l1.b": (8,), "l2.W": (1, 8, 3), "l2.b": (1,)}
    bad = [k for k in sd if any(t in k.lower() for t in ("axis", "ax", "field", "f0", "x", "y", "z"))]
    check("T5", shapes == want and not bad and sum(int(np.prod(s)) for s in shapes.values()) == 281,
          "state dict %s; no axis / field key" % shapes)


def t6():
    """d_k = 0: the output times the scale is zero, so c_k = 0 (Prop. 4.1); also one field of several, base map on"""
    rng = np.random.default_rng(6)
    P = N.random_params(6)
    out = []
    for nd, n, nf in ((1, 64, 1), (2, 24, 4), (3, 12, 5)):
        dk = np.zeros((nf,) + (n,) * nd)
        dp = rng.normal(size=dk.shape)
        c = N.correction_np(P, dk, dp, base=lambda X: 5.0 + X[:, 1])
        out.append(float(np.max(np.abs(c))))
        if nf > 1:
            dk2 = rng.normal(size=dk.shape)
            dk2[1] = 0.0
            c2 = N.correction_np(P, dk2, dp, project=False)
            out.append(float(np.max(np.abs(c2[1]))))
    check("T6", max(out) == 0.0, "max |c_k| with d_k = 0 (d_(k-1) random, biases and base nonzero): %s" % out)


def t7():
    """d = 3 against today: the first layer folded into an equivalent dense map reads exactly A-L1's 70 values"""
    import j4_cf as CF
    import j4_sf as SF
    offs7 = SF.OFF7
    cols = np.asarray(SF.AL1_COLS)
    rng = np.random.default_rng(7)
    P = N.random_params(7)
    W0, b0 = P[0]
    D = N.fold_layer0_d3(W0, offs7)                       # (5, 8, 70) in A-L1's column order
    n = 10
    F = rng.normal(size=(10, n, n, n))                    # x19 channels 0..9: d_k / s (fields 0-4), d_(k-1) / s (fields 0-4)
    Pts = rng.choice(n ** 3, size=200, replace=False)
    X70 = CF.feats(F, Pts)[:, cols]                       # A-L1's own feature builder and column list
    worst = 0.0
    for f in range(5):
        x = np.stack([F[f], F[5 + f]])[None]              # field f's N2 input (1, 2, n, n, n)
        pre = N.layer_pre_np(x, W0, b0, N.DIL[0])[0].reshape(8, -1)[:, Pts]
        worst = max(worst, float(np.max(np.abs(D[f] @ X70.T + b0[:, None] - pre))))
    sup = [set(np.nonzero(np.any(D[f] != 0, axis=0))[0].tolist()) for f in range(5)]
    union = set().union(*sup)
    disjoint = sum(len(s) for s in sup) == len(union)
    n_vals = 2 * 5 * (1 + 2 * 3)
    check("T7", worst <= 1e-12 and union == set(range(70)) and disjoint and all(len(s) == 14 for s in sup)
          and len(cols) == n_vals == 70,
          "folded layer 0 vs conv pre-activation on A-L1's 70 features (j4_cf.feats, j4_sf.AL1_COLS): max dev %.1e; "
          "per-field supports %s columns, union %d = A-L1's %d, disjoint %s" % (
              worst, [len(s) for s in sup], len(union), len(cols), disjoint))


def tj():
    """the jax map (training / evaluation) == the numpy reference, float64, d = 1, 2, 3"""
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
    except ImportError:
        check("J", False, "jax not importable")
        return
    rng = np.random.default_rng(9)
    P = N.random_params(9)
    Pj = [(jnp.asarray(W), jnp.asarray(b)) for W, b in P]
    worst = 0.0
    for nd, n in ((1, 64), (2, 24), (3, 16)):
        x = rng.normal(size=(3, 2) + (n,) * nd)
        worst = max(worst, float(np.max(np.abs(np.asarray(N.forward_jax(Pj, jnp.asarray(x))) - N.forward_np(P, x)))))
    check("J", worst <= 1e-12, "max |jax - numpy| = %.1e (d = 1, 2, 3, float64)" % worst)


if __name__ == "__main__":
    for t in (t1, t2, t3, t4, t5, t6, t7):
        t()
    if "--no-jax" not in sys.argv:
        tj()
    bad = [n for n, ok in RES if not ok]
    print("ALL OK" if not bad else "FAILED: %s" % bad)
    sys.exit(0 if not bad else 1)
