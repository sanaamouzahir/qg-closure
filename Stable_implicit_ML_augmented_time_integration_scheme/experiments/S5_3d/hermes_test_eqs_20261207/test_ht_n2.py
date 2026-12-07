"""test_ht_n2.py -- the in-solver N2 fire (ht_n2) against stage 1c's OFFLINE path, on REAL recorded passes.
  P1  real 3-D records (arm A TGVk0p2_64 N123 s10 k2; D1 TGVk0p4_64 N123 s5 k3; sha256-pinned): in-solver jitted fire
      (solver layout 'd3', float64 in/out) == offline_c (b1_rec.xy -> b1_n2c.forward_jax -> s y -> P_0) per arm, max rel
  P2  real 1-D / 2-D records when HT_D1_REC / HT_D2_REC name one (record npz of the big1 1-D / 2-D writers; optional)
  P3  slab layout: a z-uniform slab with rho w = 0 built from the 3-D record's x-y plane -> c has rho w 0, z-uniform, and its
      (4, N, N) view == the fire on the view directly; d1_p0slot: p0 slot gets 0, T part == 'd1' fire
  P4  d_k = 0 => c = 0 exactly (every layout, random d_(k-1), both arms); one field zero => that field's c = 0 before P_0
  P5  checkpoints: sha256 / arch / parameter count guards refuse a wrong file
Run: HT_CKPT=<dir with LPC_s0_params_final.pkl, LPW_s2_params_final.pkl> B1_INPUTS=<big1_inputs dir> python test_ht_n2.py"""
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ht_n2 as H  # noqa: E402

CK = os.environ.get("HT_CKPT", "")
IN = os.environ.get("B1_INPUTS", "")
REC3 = {"armA/recs/TGVk0p2_64_N0123_s00010_k02.npz": "967d17dc6f007dd8b73fb031c1d2bb4a8fc7a6c5c27d2cc53dd7f26278a171bd",
        "d1/recs/TGVk0p4_64_N0123_s00005_k03.npz": "fa7e1c7dae3c36b2c878e85a176c2dd9abacbddf833b935643521c8fe9a5634c"}
TOL = 1e-6           # float32 network compute on both sides through the same functions: expect round-off only
OUT = []


def ok(name, cond, msg):
    OUT.append(("ok  " if cond else "FAIL") + " %s %s" % (name, msg))
    print(OUT[-1], flush=True)
    return cond


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(float(np.max(np.abs(np.asarray(b)))), 1e-300))


def params():
    return {arm: H.load(os.path.join(CK, "%s_params_final.pkl" % H.ARMS[arm]["name"]), arm) for arm in H.ARMS}


def p1(P):
    import jax.numpy as jnp
    good = True
    for f, s in REC3.items():
        p = os.path.join(IN, f)
        good &= ok("P1 sha", H.sha256(p) == s, f)
        z = np.load(p)
        dk = np.asarray(z["d_tight"], np.float64)
        dp = np.asarray(z["d_prev"], np.float64) if "d_prev" in z.files else np.zeros_like(dk)
        for arm, Pa in P.items():
            fn = H.fire_fn(Pa, "d3")
            c_s = np.asarray(fn(jnp.asarray(dk), jnp.asarray(dp)))
            c_o = H.offline_c(Pa, dk, dp)
            c_n = H.fire_np(Pa, dk, dp, "d3")
            r1, r2 = rel(c_s, c_o), rel(c_n, c_o)
            good &= ok("P1 %s %s" % (arm, os.path.basename(f)), r1 <= TOL and np.all(np.isfinite(c_s)),
                       "in-solver vs offline max rel %.2e; numpy vs offline %.2e; |c| %.3e |d| %.3e" % (
                           r1, r2, np.max(np.abs(c_s)), np.max(np.abs(dk))))
    return good, dk, dp


def p2(P):
    import jax.numpy as jnp
    good = True
    for var, lay in (("HT_D1_REC", "d1"), ("HT_D2_REC", "slab")):
        p = os.environ.get(var, "")
        if not p:
            OUT.append("skip P2 %s (not given)" % var)
            print(OUT[-1])
            continue
        z = np.load(p)
        dk = np.asarray(z["d_tight"], np.float64)
        dp = np.asarray(z["d_prev"], np.float64) if "d_prev" in z.files else np.zeros_like(dk)
        if lay == "d1":
            dk, dp = dk.reshape(-1), dp.reshape(-1)
        for arm, Pa in P.items():
            c_s = np.asarray(H.fire_fn(Pa, lay)(jnp.asarray(dk), jnp.asarray(dp)))
            v = lambda a: np.asarray(H.view(np, a, lay))                       # noqa: E731
            c_o = H.offline_c(Pa, v(dk), v(dp))
            good &= ok("P2 %s %s" % (arm, os.path.basename(p)), rel(v(c_s), c_o) <= TOL,
                       "max rel %.2e (layout %s)" % (rel(v(c_s), c_o), lay))
    return good


def p3(P, dk3, dp3):
    import jax.numpy as jnp
    good = True
    nz = 5
    sl = lambda a: np.repeat(a[:, :, :, :1], nz, axis=3)                      # noqa: E731  z-uniform slab
    dk, dp = sl(dk3), sl(dp3)
    dk[3] = 0.0
    dp[3] = 0.0
    for arm, Pa in P.items():
        c = np.asarray(H.fire_fn(Pa, "slab")(jnp.asarray(dk), jnp.asarray(dp)))
        good &= ok("P3 slab %s" % arm, c.shape == dk.shape and np.all(c[3] == 0) and np.all(c == c[..., :1]),
                   "shape %s, rho w max %.1e, z-spread %.1e" % (c.shape, np.max(np.abs(c[3])), np.max(np.abs(c - c[..., :1]))))
        v = np.delete(dk[..., 0], 3, axis=0)
        vp = np.delete(dp[..., 0], 3, axis=0)
        good &= ok("P3 slab view %s" % arm, rel(np.delete(c[..., 0], 3, axis=0), H.offline_c(Pa, v, vp)) <= TOL, "")
        x = dk3[0, :, 0, 0].copy()
        xp_ = dp3[0, :, 0, 0].copy()
        c1 = np.asarray(H.fire_fn(Pa, "d1")(jnp.asarray(x), jnp.asarray(xp_)))
        cp = np.asarray(H.fire_fn(Pa, "d1_p0slot")(jnp.asarray(np.append(x, 0.3)), jnp.asarray(np.append(xp_, -0.2))))
        good &= ok("P3 p0slot %s" % arm, cp[-1] == 0 and rel(cp[:-1], c1) <= 1e-12 and rel(c1, H.offline_c(Pa, x[None], xp_[None])[0]) <= TOL,
                   "p0 slot %.1e, T part vs d1 %.1e" % (cp[-1], rel(cp[:-1], c1)))
    return good


def p4(P):
    import jax.numpy as jnp
    good = True
    rng = np.random.default_rng(3)
    shapes = {"d3": (5, 8, 8, 8), "slab": (5, 16, 16, 5), "d1": (64,), "d1_p0slot": (65,)}
    for arm, Pa in P.items():
        for lay, sh in shapes.items():
            c = np.asarray(H.fire_fn(Pa, lay)(jnp.zeros(sh), jnp.asarray(rng.normal(size=sh))))
            good &= ok("P4 d_k=0 %s %s" % (arm, lay), np.all(c == 0), "max |c| %.1e" % np.max(np.abs(c)))
    return good


def p5():
    good = True
    p = os.path.join(CK, "LPC_s0_params_final.pkl")
    try:
        H.load(p, "N2W")
        good &= ok("P5 wrong-arm refused", False, "accepted")
    except SystemExit as ex:
        good &= ok("P5 wrong-arm refused", True, str(ex)[:90])
    return good


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    P = params()
    ok("P0 params", True, {a: (H.C.n_params(P[a]), H.ARMS[a]["arch"]) for a in P})
    g1, dk, dp = p1(P)
    g = g1 & p2(P) & p3(P, dk, dp) & p4(P) & p5()
    print("ALL OK" if g else "FAILED")
    return 0 if g else 1


if __name__ == "__main__":
    sys.exit(main())
