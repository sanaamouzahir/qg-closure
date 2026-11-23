"""test_v2_unroll.py -- laptop tests of v2_unroll on the REAL rhem3 / hermlocked / eq_arms / ml3d.g7 modules (JAX CPU,
the 5-field toy of v2_toy).  python -B test_v2_unroll.py
 (a) phi_forward == rhem3.phi_increment (the scheme's own pass map, FD J.f, L at the iterate) to round-off
 (b) phi_vjp == jax.vjp of the fully traced pass map (dense jnp solves; complex pole included)
 (b2) the piecewise y VJP (one f / L application at a time) == jax.vjp of the whole y_of: rel <= 1e-12 without the FD
      J.f term; with it, within the FD cancellation round-off eps_mach / eps_FD
 (c) dot test: <lam, dPhi v> with dPhi v = v - A(v) of rhem3.pass_map_full (forward mode, an independent code path)
 (d) pass_inputs == ml3d.g7.features.pass_channels (target_norm) + il_net extra fields, and s
 (e) backward == jax.grad of a fully traced replay of the same tape (every loss term on), net and the head path
 (f) forward(net=None) = plain Picard passes with the lock's decisions: the stop pass equals the twin's own loop
     (rhem3._v3_decide + hermlocked exit rule) replayed by hand on the scheme's phi_increment
 (g) gate: no net pass at k < 2 or q_gate outside (0.4, 2.5] (eq_arms.gate_open, arm A); arm E opens at k = 1"""
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_unroll as U  # noqa: E402  (sets sys.path)
import v2_toy as VT  # noqa: E402
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
NF = [0]
H = 0.2


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def scheme(T):
    from integrators.scheme import rhem3 as R3
    o = dict(R3.RULES_G7); o.update(preset="g10p")
    return R3.RHEM3(T["Prob"](), **o)


def phi_full(T, C, S, h, u, eps):
    """the pass map fully traced (dense jnp solves with L(u) traced)"""
    y = U.y_of(VT.ops_of(T), C, S, h, u, eps)
    M = T["Lmat"](u)
    I = jnp.eye(M.shape[0])
    w1 = jnp.linalg.solve(I - C["G1"] * h * M, y.reshape(-1)).reshape(u.shape)
    w2 = jnp.linalg.solve((I - C["G2"] * h * M).astype(jnp.complex128), y.reshape(-1).astype(jnp.complex128))
    return C["C1"] * w1 + 2.0 * jnp.real(C["C2"] * w2.reshape(u.shape))


def make_net(seed=0):
    from ml3d.g7 import models as Mo
    sp = Mo.layer_spec("dil2t_w8", 26, 5)
    P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in Mo.init_params(sp, 3, seed, "sep")]
    P = [(W * 3.0, b) for W, b in P]                     # larger init: a visible correction on the toy
    meta = dict(consts=[[-1.0, 0.0, -1.0, -0.3], [1.0, 1.0, 1.0, 0.3]],
                target_norm=dict(rule="dmax", sigma=[0.2, 0.2, 0.2, 0.2, 0.2]),
                extra_inputs=dict(mu=[3.0, 0.0, 0.0], sd=[2.0, 1.0, 1.0]))
    return U.Net(P, sp, meta, head=[(jnp.asarray(a), jnp.asarray(b)) for a, b in U.head_init(0)])


def main():
    T = VT.make(adv=20.0)
    C = U.scheme_constants()
    ops = VT.ops_of(T)
    S = T["history"](H)
    sch = scheme(T)
    u = S["u"] + 0.01 * (S["u"] - S["um"]) + 1e-3 * T["state"](0.3)
    # (a)
    Phi, d, tp = U.phi_forward(ops, C, S, H, u)
    d_s = sch.phi_increment(S, H, u)[0]
    check("(a) phi_forward == rhem3.phi_increment (rel %.2e)" % rel(d, d_s), rel(d, d_s) < 1e-11)
    # (b)
    lam = jnp.asarray(np.random.default_rng(1).standard_normal(u.shape))
    _, vj = jax.vjp(lambda uu: phi_full(T, C, S, H, uu, tp["eps"]), u)
    g_ref = vj(lam)[0]
    g = U.phi_vjp(ops, C, S, H, u, tp, lam)
    check("(b) phi_vjp == jax.vjp of the traced map (rel %.2e)" % rel(g, g_ref), rel(g, g_ref) < 1e-10)
    # (b2) the piecewise y VJP == jax.vjp of the whole y_of (the memory fix of smoke 30118759)
    yb = jnp.asarray(np.random.default_rng(5).standard_normal(u.shape))
    g_whole0 = jax.vjp(lambda uu: U.y_of(ops, C, S, H, uu, None), u)[1](yb)[0]
    g_piece0 = U.y_vjp(ops, C, S, H, u, None, yb)
    check("(b2) piecewise y VJP == whole-y_of jax.vjp WITHOUT the FD J.f term (rel %.2e <= 1e-12)"
          % rel(g_piece0, g_whole0), rel(g_piece0, g_whole0) <= 1e-12)
    g_whole = jax.vjp(lambda uu: U.y_of(ops, C, S, H, uu, tp["eps"]), u)[1](yb)[0]
    g_piece = U.y_vjp(ops, C, S, H, u, tp["eps"], yb)
    # with J.f = (f(u + eps f) - f) / eps both reverse sweeps cancel O(1/eps) terms: their round-off gap is bounded by
    # eps_mach / eps_FD (~1.5e-8); two whole-y sweeps with the order of the two f VJPs swapped show the same scale
    bound = 2.220446049250313e-16 / 1.4901161193847656e-08
    check("(b2) with the FD J.f term: rel %.2e <= eps_mach / eps_FD = %.1e (FD cancellation round-off; no math change)"
          % (rel(g_piece, g_whole), bound), rel(g_piece, g_whole) <= bound)
    # (c)
    v = jnp.asarray(np.random.default_rng(2).standard_normal(u.shape))
    _, _, A = sch.pass_map_full(S, H, u)
    Jv = v - A(v)
    lhs, rhs = float(jnp.sum(lam * Jv)), float(jnp.sum(g * v))
    check("(c) dot test vs pass_map_full (%.10e vs %.10e)" % (lhs, rhs), abs(lhs - rhs) <= 1e-6 * abs(lhs))
    # (d)
    from ml3d.g7 import features as F
    sys.path.insert(1, os.path.join(U.S5, "nn2_inloop1", "code"))
    import il_net
    net = make_net()
    d_prev = 0.7 * d
    kap = T["kappa"](u)
    x, s, _, _ = U.pass_inputs(net.meta, d, d_prev, u, S["u"], kap, 1.4, H, T["dx"], 0.6, 3, H)
    x0, s0 = F.pass_channels(np.asarray(d), np.asarray(d_prev), np.asarray(u), np.asarray(S["u"]), np.asarray(kap), 1.4,
                             H, T["dx"], consts=net.meta["consts"], rate=0.6, xp=np, target_norm=net.meta["target_norm"])
    ex = il_net.extra_fields(il_net.extra_raw(3, "full", H, H), net.meta["extra_inputs"], x0.shape[1:], xp=np)
    x0 = np.concatenate([x0, ex], axis=0)
    check("(d) pass_inputs == pass_channels + extra (rel %.2e, s rel %.2e)" % (rel(x, x0), rel(s, s0)),
          rel(x, x0) < 1e-12 and rel(s, s0) < 1e-13 and x.shape == (26,) + u.shape[1:])
    # (e) a sample from pass 2 with a previous net pass; every term on
    prev = sch.phi_increment(S, H, u)[0]
    u2 = u + prev
    ust = u2
    for _ in range(60):
        ust = ust + sch.phi_increment(S, H, ust)[0]
    smp = U.Sample(S, H, H, ust, e_ref=1e-13, nu=1.0 + float(U.wnorm(u, None)), k0=2, u0=u2, d_prev=prev,
                   D_prev=prev * 1.05, prev_net=True, cls="L", budget=None)
    cfg = dict(band=dict(k0=2, lam=3.0))
    tape, summ = U.forward(net, smp, ops, cfg, arm="A", K=6, C=C)
    U.mark_reject_star(smp, tape)
    W = {"L_E": 1.0, "L_band": 0.5, "L_pass": 0.3, "L_noharm": 2.0, "L_reject": 1.5}
    gP, gH, terms, hl = U.backward(net, smp, ops, cfg, tape, W, C=C)
    print("     tape:", summ, {k: round(v, 6) for k, v in terms.items()}, "head", round(hl, 4))

    def replay(P):
        uu, dp, Dp, tot = smp.u0, smp.d_prev, smp.D_prev, 0.0
        for e in tape:
            dd = phi_full(T, C, S, H, uu, e["tp"]["eps"]) - uu
            un_, D, Tm = U._pass_terms(net, smp, ops, cfg, e, P, uu, dd, dp, Dp)
            tot = tot + sum(W[t] * v for t, v in Tm.items())
            uu, dp, Dp = un_, dd, D
        return tot
    gR = jax.grad(replay)(net.params)
    flat = lambda t: np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree_util.tree_leaves(t)])  # noqa
    r = rel(flat(gP), flat(gR))
    check("(e) backward == jax.grad of the traced replay over %d passes (rel %.2e; net passes %d, terms %s)"
          % (summ["n"], r, summ["net_passes"], sorted(k for k, v in terms.items() if v)), r < 1e-6 and summ["net_passes"] >= 2 and summ["n"] >= 4
          and all(terms[t] != 0 for t in ("L_E", "L_band", "L_pass")))
    check("(e) head gradient finite", gH is not None and all(np.all(np.isfinite(np.asarray(x)))
                                                             for x in jax.tree_util.tree_leaves(gH)))
    # (f) plain loop from pass 0 (u0 = a predictor stand-in) vs a hand replay of the scheme's map and the lock's rules
    from integrators.scheme import hermlocked as HL
    uP = S["u"] + (S["u"] - S["um"])
    nu = 1.0 + sch.p.norm(uP)
    smp0 = U.Sample(S, H, H, None, e_ref=1e-7, nu=nu, k0=0, u0=uP, cls="S", budget=19)
    tape0, s0 = U.forward(None, smp0, ops, {}, K=60, C=C)
    uu, ndp, k_end, act = uP, None, None, None
    for k in range(60):
        dd = sch.phi_increment(S, H, uu)[0]
        nd = sch.p.norm(dd)
        q = nd / ndp if ndp else None
        res = sch._v3_decide(k, nd, nu, q, 3.0e-10, 1e-7)
        res, _ = HL.exit_decide(res, k, nd, nu, q, 3.0e-10, 1e-7, 0.1, 19)
        if res[0] in ("stop", "reject"):
            k_end, act = k, res
            break
        uu, ndp = uu + dd, nd
    check("(f) plain loop == the twin's rules on phi_increment: end %s at k %s (unroll %s at %s, %s)"
          % (act, k_end, s0["end"], s0["k_last"], s0["why"]),
          (s0["end"], s0["k_last"], s0["why"]) == (act[0], k_end, act[1]))
    # (g)
    ks = [(e["k"], e["qg"]) for e in tape if e["net_on"]]
    check("(g) arm A net passes have k >= 2 and 0.4 < q_gate <= 2.5: %s" % ks,
          all(k >= 2 and 0.4 < q <= 2.5 for k, q in ks))
    from eq_arms import gate_open
    check("(g) arm E opens at k = 1 on q 0.5; arm A does not", gate_open("E", 1, 0.5) and not gate_open("A", 1, 0.5))
    print("%d failed" % NF[0])
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
