"""test_b1_n2c.py -- stage 1c unit tests: T1-T7 for the field-coupled N2 (and the widened control), plus field-permutation
equivariance, n_f = 1 == an uncoupled N2, d_k = 0 => c_k = 0, and jax == numpy.   python -B test_b1_n2c.py [--no-jax]"""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
for _d in (os.path.join(S5, "hermes_j4_20261130"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import b1_n2 as N  # noqa: E402
import b1_n2c as C  # noqa: E402

RES = []
NF = {1: 1, 2: 4, 3: 5}


def check(name, ok, msg):
    RES.append((name, bool(ok)))
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, msg))


def t1():
    got = {}
    for arch in ("n2c", "n2w12"):
        P = C.init_params(0, arch)
        for nd, n in ((1, 32), (2, 16), (3, 8)):
            C.forward_np(P, np.zeros((1, NF[nd], 2) + (n,) * nd))
        got[arch] = C.n_params(P)
    check("T1c", got == {"n2c": 545, "n2w12": 565}, "parameters, every d and n_f: %s (N2 281)" % got)


def t2():
    rng = np.random.default_rng(2)
    P = C.random_params(2, "n2c")
    worst = 0.0
    for nd, n, perms in ((2, 20, [(1, 0)]), (3, 12, [(1, 0, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)])):
        x = rng.normal(size=(2, NF[nd], 2) + (n,) * nd)
        y = C.forward_np(P, x)
        for p in perms:
            yp = C.forward_np(P, np.transpose(x, (0, 1, 2) + tuple(3 + a for a in p)))
            worst = max(worst, float(np.max(np.abs(yp - np.transpose(y, (0, 1) + tuple(2 + a for a in p))))))
    check("T2c", worst <= 1e-12, "axis permutation: max dev %.2e" % worst)


def t3():
    P = C.random_params(3, "n2c")
    vals = []
    for c0, c1 in ((0.7, -0.2), (-1.0, 0.5)):
        row = []
        for nd, n in ((1, 32), (2, 16), (3, 8)):
            x = np.empty((1, 4, 2) + (n,) * nd)
            x[:, :, 0], x[:, :, 1] = c0, c1
            y = C.forward_np(P, x)
            row.append(float(y.reshape(-1)[0]) if np.ptp(y) <= 1e-14 else np.nan)
        vals.append(row)
    spread = max(max(r) - min(r) for r in vals)
    check("T3c", np.isfinite(spread) and spread <= 1e-14, "constant input (4 fields), d = 1 / 2 / 3: %s; spread %.1e" % (
        vals, spread))


def t4():
    rng = np.random.default_rng(4)
    P = C.random_params(4, "n2c")
    msgs, ok = [], True
    for nd, n in ((1, 64), (2, 40), (3, 32)):
        x = rng.normal(size=(1, NF[nd], 2) + (n,) * nd)
        c = (n // 2,) * nd
        y0 = C.forward_np(P, x)
        x1 = x.copy()
        x1[(0, 0, 0) + c] += 0.37                       # one cell of field 0 only
        d = C.forward_np(P, x1)[0] != y0[0]
        per_f = []
        for f in range(NF[nd]):
            off = {tuple(int(v) for v in (r - np.array(c))) for r in np.argwhere(d[f])}
            per_f.append(off == N.reach_set(nd))
        ok &= all(per_f)
        msgs.append("d=%d: changed set == N2's reach set (%d cells, +-13) in fields %s" % (nd, len(N.reach_set(nd)), per_f))
    check("T4c", ok, "; ".join(msgs) + " (a cell of field 0 reaches every field through the mean)")


def t5():
    sd = C.state_dict(C.init_params(0, "n2c"))
    shapes = {k: tuple(np.shape(v)) for k, v in sd.items()}
    want = {"l0.0": (8, 2, 3), "l0.1": (8, 2, 3), "l0.2": (8,), "l1.0": (8, 8, 3), "l1.1": (8, 8, 3), "l1.2": (8,),
            "l2.0": (1, 8, 3), "l2.1": (1, 8, 3), "l2.2": (1,)}
    check("T5c", shapes == want, "state dict (self, mix, bias per layer; no per-axis / per-field tensor): %s" % shapes)


def t6():
    """Prop 4.1 needs: d_k = 0 (every field) => c_k = 0.  It holds per field as well: c_f = s_f y_f and s_f = 0."""
    rng = np.random.default_rng(6)
    P = C.random_params(6, "n2c")
    out = []
    for nd, n in ((1, 64), (2, 20), (3, 10)):
        dk = np.zeros((NF[nd],) + (n,) * nd)
        dp = rng.normal(size=dk.shape)
        out.append(float(np.max(np.abs(C.correction_np(P, dk, dp)))))
        if NF[nd] > 1:
            dk2 = rng.normal(size=dk.shape)
            dk2[1] = 0.0
            out.append(float(np.max(np.abs(C.correction_np(P, dk2, dp)[1]))))
    check("T6c", max(out) == 0.0, "max |c| with d_k = 0 (all fields; and field 1 alone among nonzero fields): %s" % out)


def t7():
    """d = 3: the folded first layer of field f reads ALL 70 of A-L1's values (own 14 through W_self + W_mix / 5, the
    other fields' 56 through W_mix / 5) -- the coupling the hypothesis asks for"""
    import j4_cf as CF
    import j4_sf as SF
    offs7, cols = SF.OFF7, np.asarray(SF.AL1_COLS)
    rng = np.random.default_rng(7)
    P = C.random_params(7, "n2c")
    Ws, Wm, b0 = P[0]
    Dself, Dmix = N.fold_layer0_d3(Ws, offs7), N.fold_layer0_d3(Wm, offs7)
    n = 10
    F = rng.normal(size=(10, n, n, n))
    pts = rng.choice(n ** 3, size=200, replace=False)
    X70 = CF.feats(F, pts)[:, cols]
    X = np.stack([np.stack([F[f], F[5 + f]]) for f in range(5)])[None]          # (1, 5, 2, n, n, n)
    pre_conv = C._conv(np, X, Ws, 1, 3) + C._conv(np, X.mean(axis=1, keepdims=True), Wm, 1, 3) + b0.reshape(1, 1, -1, 1, 1, 1)
    worst, sup = 0.0, []
    for f in range(5):
        D = Dself[f] + sum(Dmix[g] for g in range(5)) / 5.0
        pre = pre_conv[0, f].reshape(8, -1)[:, pts]
        worst = max(worst, float(np.max(np.abs(D @ X70.T + b0[:, None] - pre))))
        sup.append(int(np.sum(np.any(D != 0, axis=0))))
    check("T7c", worst <= 1e-12 and sup == [70] * 5, "folded layer 0 vs conv on A-L1's features: max dev %.1e; columns read "
          "per field %s (uncoupled N2: 14)" % (worst, sup))


def t_perm():
    rng = np.random.default_rng(8)
    P = C.random_params(8, "n2c")
    worst = 0.0
    for nd, n in ((2, 16), (3, 10)):
        x = rng.normal(size=(2, NF[nd], 2) + (n,) * nd)
        y = C.forward_np(P, x)
        for _ in range(4):
            p = rng.permutation(NF[nd])
            worst = max(worst, float(np.max(np.abs(C.forward_np(P, x[:, p]) - y[:, p]))))
    check("P", worst <= 1e-12, "field-permutation equivariance (4 random permutations, n_f 4 and 5): max dev %.1e" % worst)


def t_nf1():
    rng = np.random.default_rng(9)
    P = C.random_params(9, "n2c")
    Pn = [(Ws + Wm, b) for Ws, Wm, b in P]                # N2 with W = W_self + W_mix
    worst = 0.0
    for nd, n in ((1, 64), (2, 20), (3, 10)):
        x = rng.normal(size=(3, 1, 2) + (n,) * nd)
        worst = max(worst, float(np.max(np.abs(C.forward_np(P, x)[:, 0] - N.forward_np(Pn, x[:, 0])))))
    Pu = N.random_params(5)                               # the uncoupled path of b1_n2c == b1_n2 itself
    x = rng.normal(size=(2, 4, 2, 16, 16))
    du = float(np.max(np.abs(C.forward_np(Pu, x) - N.forward_np(Pu, x.reshape((8, 2, 16, 16))).reshape(2, 4, 16, 16))))
    check("U", worst <= 1e-13 and du <= 1e-13, "n_f = 1: coupled == N2 with W_self + W_mix (max %.1e, d = 1, 2, 3); "
          "uncoupled layers == b1_n2 per field (max %.1e)" % (worst, du))


def t_jax():
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
    except ImportError:
        check("J", False, "jax not importable")
        return
    rng = np.random.default_rng(10)
    worst = 0.0
    for arch in ("n2c", "n2w12"):
        P = C.random_params(10, arch)
        Pj = [tuple(jnp.asarray(x) for x in layer) for layer in P]
        for nd, n in ((1, 64), (2, 20), (3, 12)):
            x = rng.normal(size=(2, NF[nd], 2) + (n,) * nd)
            worst = max(worst, float(np.max(np.abs(np.asarray(C.forward_jax(Pj, jnp.asarray(x))) - C.forward_np(P, x)))))
    check("J", worst <= 1e-12, "jax == numpy, n2c and n2w12, d = 1, 2, 3: max %.1e" % worst)


if __name__ == "__main__":
    for t in (t1, t2, t3, t4, t5, t6, t7, t_perm, t_nf1):
        t()
    if "--no-jax" not in sys.argv:
        t_jax()
    bad = [n for n, ok in RES if not ok]
    print("ALL OK" if not bad else "FAILED: %s" % bad)
    sys.exit(0 if not bad else 1)
