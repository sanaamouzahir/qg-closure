"""v2_unroll.py -- STAGE C core of the HERMES 3-D training v2 (rulings v2 section 3; spec HERMES_training_equal_error 2.4):
the losses on the UNROLLED LOCKED LOOP, K passes, in the stop norm S, with reverse-mode gradients through every pass.
New file beside the production code (rhem3.py, hermlocked.py, eq_passes.py, eq_arms.py are imported, never edited).

THE LOOP that is unrolled = the v2 HERMES full-step pass loop on the lock6 twin, as eq_passes.make_passes runs its oracle
(the same order of tests), with the net in place of the oracle:
  d_k  = Phi(u_k) - u_k, Phi the pass map with L re-formed at the iterate (rhem3 hist_ops G: f-form r + Horner H, two
         shifted solves, pole combination; J.f by the scheme's own forward difference, jf 'fd'), solves TIGHT (spec v1 9)
  gate = eq_arms.gate_open(arm, k, q_gate) (v2: full steps, k >= 2, 0.4 < q_gate <= 2.5; q_gate = the g7 secant)
  pre-tests (deployed v3_phi_pretest): |d_k| <= floor nu, or k >= 2 and F(q_gate) |d_k| <= theta e_ref -> stop, no net
  c_k  = s (y - mean_f y), y = net(26 channels), s = sigma max|d_k| per field (the run-time _nn2_corr + nzm projection)
  D_k  = d_k + c_k on a net pass, else d_k;  u_(k+1) = u_k + D_k
  stop / floor read |D_k|; rate test reads q_d after a net pass, q_D otherwise (v2 rate_test_after_net_reads 'q_d');
  rhem3._v3_decide's rules (floor, k >= 2: reject q > 1, theta stop) then the lock's exit rule (hermlocked.exit_decide,
  B 19, clipped target), exactly as hermlocked.install_exit_rule wraps _v3_decide on full steps.

GRADIENTS (hand-rolled reverse sweep; jax >= 0.5 traces vjp abstractly, so no host value may be read inside a traced
function -- every traced function below is pure jax, evaluated by jax.vjp at CONCRETE primals):
  phase 1  the loop forward, concrete, host decisions; tape = per pass (u_k, d_k, w1, w2, eps_fd, decisions)
  phase 2  backward over the tape: per pass jax.vjp of the pass-local function (net correction, loss terms, the update),
           then the pass map's VJP:  Phi(u) = C1 w1 + 2 Re(C2 w2),  w_i = (I - g_i h L(u))^-1 y(u):
              mu1 = (I - g1 h L^T)^-1 (C1 lam),  mu2 = (I - conj(g2) h L^T)^-1 (2 conj(C2) lam)        [host solves]
              ybar = mu1 + Re mu2;  ubar = vjp_y(ybar) + g1 h dL[.]w1^T mu1 + (dL[.]w2r^T Re z - dL[.]w2i^T Im z),
              z = conj(mu2) g2 h;  dL[.]w^T z = jax.vjp(lambda v: L(v) w)(z)
           (checked by the dot test against rhem3.pass_map_full's forward-mode tangent, an independent code path).
  Memory: one pass's VJP residuals at a time + K x (u, d, w1, w2) on the tape (measured by the stage-C smoke).

Truncation: the window is K passes from the record's pass k0 (truncated backpropagation, spec 2.4); passes before k0
are data (the twin's or the in-loop run's iterates); kappa (the L diffusivity channel) and q_in are run-time scalars /
host fields and enter as constants (stop-gradient), as the deployed solver computes them on the host.

LOSSES per unroll (all in the stop norm S, |a|_S^2 = sum (w a)^2, w the run's production weights):
  L_E     sum over net passes of w_q |e_k - c_k|^2 / |d_k|^2 / wm, e_k = u* - u_k - d_k, w_q = min(1, max(q_gate, 1e-2))
          (loss E of the round-5 champion; wm = the FIT mean w_q, set by the trainer)
  L_band  LAM x the same weights on P_K0 (e_k - c_k) (|k| < K0; round-5 champion b8x64: K0 8, LAM 64)
  L_pass  sum_k softplus(log(|D_k| / tau)), tau = theta e_ref + floor nu        (every pass of the window; classes M S L E)
  L_noharm sum over net passes relu(|D_k| - |d_k|)                              (every class)
  L_reject relu(rho_hat - 1), rho_hat = max over k >= 2 of the rate the reject test reads   (classes L, E)
  L_head  saving head: (s_hat - s*)^2 per net pass, s* = ln rho / ln q - 1 (T1b), rho = |e - c| / |e|, q = min(q_gate,
          0.999); s_hat = head(8 scalars); the run time fires the net only if s_hat >= c_n / c_p (rulings v2 R2a)
"""
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                        # integrators.* / ml3d.* from THIS tree first (bn_lock_run)
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "eqerr_20261122"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

AX = (1, 2, 3)
LOSS_TERMS = ("L_E", "L_band", "L_pass", "L_noharm", "L_reject")
PASS_CLASSES = ("M", "S", "L", "E")              # L_pass (DECISIONS: E = early budget exit, treated as L)
REJECT_CLASSES = ("L", "E")
Q_HEAD_CAP = 0.999
HEAD_IN = 8


# ------------------------------------------------------------------------------------------------ scheme constants
def scheme_constants():
    """the three-step scheme's coefficients and poles (rhem3 module constants, read, never copied)"""
    from integrators.scheme import rhem3 as R3
    H = R3.HEM3
    return dict(P=list(H["P"]), EW1=list(H["EW1"]), EW0=list(H["EW0"]), EWm1=list(H["EWm1"]), EWm2=list(H["EWm2"]),
                EWd=list(H["EWd"]), G1=float(R3.G1), G2=complex(R3.G2), C1=float(R3.C1), C2=complex(R3.C2),
                FD_EPS=float(R3.FD_EPS), PASS_CAP=int(R3.PASS_CAP))


def fac_g7(q):
    from integrators.scheme import rhem3 as R3
    return R3.fac_g7(q)


def g7_q_in(k, crate_p, qg, prev_net):
    from integrators.scheme import rhem3 as R3
    return R3.g7_q_in(k, crate_p, qg, prev_net)


# ------------------------------------------------------------------------------------------------ the pass-map ops
class Ops(object):
    """what the unroll needs of a problem.  f(u), jG(uP, v) = L(uP) v: pure jax; solve(g, uP, y, h) -> (I - g h L(uP))^-1 y
    and solve_T(gT, uP, b, h) -> (I - gT h L(uP)^T)^-1 b: host.  w: the stop-norm weights (broadcastable) or None.
    kappa(u): the net's diffusivity channel (host, constant).  gamma, dx: the features' gas ratio and spacings."""

    def __init__(self, f, jG, solve, solve_T, w=None, kappa=None, gamma=1.4, dx=(1.0, 1.0, 1.0)):
        self.f, self.jG, self.solve, self.solve_T = f, jG, solve, solve_T
        self.w, self.kappa, self.gamma, self.dx = w, kappa, gamma, tuple(float(x) for x in dx)


def wnorm(a, w=None):
    """|a|_S (jax): sqrt(sum (w a)^2) on the real part (Prob3D.norm's formula)"""
    import jax.numpy as jnp
    a = jnp.real(a)
    return jnp.sqrt(jnp.maximum(jnp.sum(a * a) if w is None else jnp.sum((w * w) * a * a), 0.0))


def _comb(terms):
    """rhem3._comb's arithmetic (c_i = sum scalar coeffs[i] vector, accumulated in term order), uncharged"""
    import jax.numpy as jnp
    d = max(len(c) for c, _, _ in terms)
    out = [None] * d
    for c, v, a in terms:
        for i, ci in enumerate(c):
            w = (a * ci) * v
            out[i] = w if out[i] is None else out[i] + w
    return [jnp.zeros_like(terms[0][1]) if o is None else o for o in out]


def _horner(h, cs, Lap):
    out = cs[-1]
    for c in reversed(cs[:-1]):
        out = h * Lap(out) + c
    return out


def fd_eps(ops, u, fu, C):
    """jf 'fd' step (rhem3._jvp_fd): FD_EPS (1 + |u|) / |f(u)|, host float (a constant of the linearisation)"""
    nf = float(wnorm(fu, ops.w))
    if nf == 0.0:
        return None
    return C["FD_EPS"] * (1.0 + float(wnorm(u, ops.w))) / nf


def y_of(ops, C, S, h, u, eps):
    """y(u) = r(u) + H(u) with L at u (hist_ops' setup(u) and G(u)), jax-pure given the constant eps"""
    Lap = lambda v: ops.jG(u, v)                                         # noqa: E731
    un, um, uq, fn, fm, fq = S["u"], S["um"], S["uq"], S["f"], S["fm"], S["fq"]
    fu = ops.f(u)
    Jfu = (ops.f(u + eps * fu) - fu) * (1.0 / eps) if eps is not None else 0.0 * fu
    cr = _comb([(C["P"], un, 1.0), (C["EW0"], fn, h), ([0.0] + C["EW0"], un, -1.0), (C["EWm1"], fm, h),
                ([0.0] + C["EWm1"], um, -1.0), (C["EWm2"], fq, h), ([0.0] + C["EWm2"], uq, -1.0)])
    cH = _comb([(C["EW1"], fu, h), ([0.0] + C["EW1"], u, -1.0), (C["EWd"], Jfu, h * h), ([0.0] + C["EWd"], fu, -h)])
    return _horner(h, cr, Lap) + _horner(h, cH, Lap)


def phi_forward(ops, C, S, h, u):
    """concrete Phi(u), d = Phi - u and the tape entries (eps, w1, w2)"""
    import jax.numpy as jnp
    fu = ops.f(u)
    eps = fd_eps(ops, u, fu, C)
    y = y_of(ops, C, S, h, u, eps)
    w1 = ops.solve(C["G1"], u, y, h)
    w2 = ops.solve(C["G2"], u, y, h)
    Phi = C["C1"] * w1 + 2.0 * jnp.real(C["C2"] * w2)
    return Phi, Phi - u, dict(eps=eps, w1=w1, w2=w2)


def _dLT(ops, u, w, z):
    """(d/du [L(u) w])^T z for real w, z (jax.vjp at concrete u)"""
    import jax
    return jax.vjp(lambda uu: ops.jG(uu, w), u)[1](z)[0]


def _horner_stages(h, cs, Lap):
    """the values fed into each L application of _horner (in application order) and the result"""
    out, st = cs[-1], []
    for c in reversed(cs[:-1]):
        st.append(out)
        out = h * Lap(out) + c
    return out, st


def y_vjp(ops, C, S, h, u, eps, ybar):
    """PIECEWISE (dy/du)^T ybar: the same derivative as jax.vjp of y_of, one f / L application at a time, so the peak is
    ONE application's VJP residuals (smoke 30118759: the whole-y_of VJP held them all).  Horner reverse: for
    out' = h L(u) o + c:  cbar += lam;  ubar += h (d/du [L(u) o])^T lam;  obar = h L(u)^T lam.  Then cH's linear
    combination, J.f = (f(u + eps f) - f) / eps (eps a constant) and f's own VJP."""
    import jax
    import jax.numpy as jnp
    Lap = lambda v: ops.jG(u, v)                                         # noqa: E731
    un, um, uq, fn, fm, fq = S["u"], S["um"], S["uq"], S["f"], S["fm"], S["fq"]
    fu = ops.f(u)
    w = u + eps * fu if eps is not None else None
    fw = ops.f(w) if eps is not None else None
    Jfu = (fw - fu) * (1.0 / eps) if eps is not None else 0.0 * fu
    cr = _comb([(C["P"], un, 1.0), (C["EW0"], fn, h), ([0.0] + C["EW0"], un, -1.0), (C["EWm1"], fm, h),
                ([0.0] + C["EWm1"], um, -1.0), (C["EWm2"], fq, h), ([0.0] + C["EWm2"], uq, -1.0)])

    def cH_of(fu_, u_, J_):
        return _comb([(C["EW1"], fu_, h), ([0.0] + C["EW1"], u_, -1.0), (C["EWd"], J_, h * h), ([0.0] + C["EWd"], fu_, -h)])
    cH = cH_of(fu, u, Jfu)
    ubar = jnp.zeros_like(u)

    def horner_back(cs, lam):
        nonlocal ubar
        _, st = _horner_stages(h, cs, Lap)
        cbar = [None] * len(cs)
        for j in range(len(st) - 1, -1, -1):             # application j produced out_(j+1) from st[j] and cs[-2 - j]
            cbar[len(cs) - 2 - j] = lam
            ubar = ubar + h * _dLT(ops, u, st[j], lam)
            lam = h * jax.vjp(lambda v: ops.jG(u, v), st[j])[1](lam)[0]
        cbar[-1] = lam
        return cbar
    horner_back(cr, ybar)                                # cr is u-free: only its L(u) dependence counts
    cbar = horner_back(cH, ybar)
    _, vjp_c = jax.vjp(cH_of, fu, u, Jfu)
    fub, ub, Jb = vjp_c([jnp.zeros_like(u) if c is None else c for c in cbar])
    ubar = ubar + ub
    if eps is not None:
        gw = jax.vjp(ops.f, w)[1](Jb * (1.0 / eps))[0]   # f(u + eps f(u)) / eps
        ubar = ubar + gw
        fub = fub + eps * gw - Jb * (1.0 / eps)
    ubar = ubar + jax.vjp(ops.f, u)[1](fub)[0]
    return ubar


def phi_vjp(ops, C, S, h, u, tape, lam):
    """(dPhi/du)^T lam at u (real lam); the solves' transposes on the host (module docstring); y's part piecewise"""
    import jax
    import jax.numpy as jnp
    eps, w1, w2 = tape["eps"], tape["w1"], tape["w2"]
    vjp_y = lambda yb: (y_vjp(ops, C, S, h, u, eps, yb),)                # noqa: E731
    g1, g2, c1, c2 = C["G1"], C["G2"], C["C1"], C["C2"]
    mu1 = ops.solve_T(g1, u, c1 * lam, h)
    mu2 = ops.solve_T(g2.conjugate(), u, (2.0 * c2.conjugate()) * lam.astype(jnp.complex128), h)
    ybar = jnp.real(mu1) + jnp.real(mu2)
    ub = vjp_y(ybar)[0]
    ub = ub + (g1 * h) * _dLT(ops, u, jnp.real(w1), jnp.real(mu1))
    z = jnp.conj(mu2) * (g2 * h)
    ub = ub + _dLT(ops, u, jnp.real(w2), jnp.real(z)) - _dLT(ops, u, jnp.imag(w2), jnp.imag(z))
    return ub


# ------------------------------------------------------------------------------------------------ net inputs (jax port)
def raw_consts_j(h, kmax, vel, dx, q):
    """ml3d.g7.features.raw_consts, jax, q a host float"""
    import jax.numpy as jnp
    sig = 0.0
    for d in dx:
        sig = sig + 4.0 * h * kmax / float(d) ** 2
    cfl = 0.0
    for i, d in enumerate(dx):
        cfl = cfl + vel[i] * h / float(d)
    C = jnp.max(cfl)
    return jnp.stack([jnp.asarray(np.log10(h)), jnp.log10(sig + 1e-300), jnp.log10(C + 1e-12), jnp.asarray(np.log10(q))])


def axis_speeds_j(u, gamma):
    import jax.numpy as jnp
    rho = u[0]
    v = u[1:4] / rho
    p = (gamma - 1.0) * (u[4] - 0.5 * rho * jnp.sum(v * v, axis=0))
    c = jnp.sqrt(jnp.maximum(gamma * p / rho, 0.0))
    return jnp.abs(v) + c


def pass_inputs(net_meta, d, d_prev, u, un, kappa, gamma, h, dx, q_in, k, dt):
    """(26 channels float64, s (5,)) = features.pass_channels(..., target_norm) + il_net extra fields, jax-pure in
    (d, d_prev, u); kappa and q_in host constants.  The same formulas (tested against the numpy originals)"""
    import jax.numpy as jnp
    b = lambda s: s[:, None, None, None]                                 # noqa: E731
    sd = jnp.maximum(jnp.max(jnp.abs(d), axis=AX), 1e-300)
    su = jnp.maximum(jnp.max(jnp.abs(u - un), axis=AX), 1e-300)
    q = max(float(q_in), 1e-3)
    s = jnp.asarray(np.asarray(net_meta["target_norm"]["sigma"], dtype=np.float64)) * sd
    vel = axis_speeds_j(u, gamma)
    vmax = jnp.max(jnp.abs(vel), axis=AX)
    v = jnp.abs(vel) / b(vmax + 1e-300)
    kappa = jnp.asarray(kappa)
    kmax = jnp.max(kappa)
    c = raw_consts_j(float(h), kmax, vel, dx, q)
    mu, sdc = net_meta["consts"]
    c = (c - jnp.asarray(mu)) / jnp.asarray(sdc)
    dp = jnp.zeros_like(d) if d_prev is None else d_prev / b(sd)
    one = jnp.ones(u.shape[1:], dtype=u.dtype)
    ex = net_meta["extra_inputs"]
    raw = np.array([float(k), 0.0, float(round(math.log2(float(dt) / float(h))))], dtype=np.float64)
    e = (raw - np.asarray(ex["mu"], dtype=np.float64)) / np.asarray(ex["sd"], dtype=np.float64)
    ch = jnp.concatenate([d / b(sd), dp, (u - un) / b(su), (kappa / (kmax + 1e-300))[None], v,
                          jnp.stack([one * c[0], one * c[1], one * c[2], one * c[3]]),
                          jnp.stack([one * e[0], one * e[1], one * e[2]])], axis=0)
    return ch, s, c, e


def net_forward(params, spec, x):
    """the run-time net (ml3d.g7.models.forward, sep, float32 in / out as Net.infer) on one sample"""
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    y = Mo.forward(params, x[None].astype(jnp.float32), spec, 3, "sep")[0]
    return y.astype(jnp.float64)


def correction(params, spec, net_meta, d, d_prev, u, un, kappa, gamma, h, dx, q_in, k, dt):
    """c_k = s (y - mean_f y) (the zero-mean projection of the deployed net) and the head's scalar inputs"""
    import jax.numpy as jnp
    x, s, c4, e3 = pass_inputs(net_meta, d, d_prev, u, un, kappa, gamma, h, dx, q_in, k, dt)
    y = net_forward(params, spec, x)
    y = y - jnp.mean(y.reshape(y.shape[0], -1), axis=1)[:, None, None, None]
    return s[:, None, None, None] * y, jnp.concatenate([c4, jnp.asarray(e3)])


# ------------------------------------------------------------------------------------------------ the saving head
def head_init(seed=0, hidden=16):
    rng = np.random.default_rng(seed)
    b1 = 1.0 / math.sqrt(HEAD_IN)
    b2 = 1.0 / math.sqrt(hidden)
    return [(rng.uniform(-b1, b1, (hidden, HEAD_IN)), rng.uniform(-b1, b1, (hidden,))),
            (rng.uniform(-b2, b2, (1, hidden)), np.zeros((1,)))]


def head_apply(hp, z):
    import jax.numpy as jnp
    (W1, b1), (W2, b2) = hp
    return (W2 @ jnp.tanh(W1 @ z + b1) + b2)[0]


def head_inputs(c7, nd, floor_nu):
    """8 scalars: the 7 standardised scalar inputs (channels 19..25) and log10(|d_k| / (floor nu))"""
    import jax.numpy as jnp
    return jnp.concatenate([jnp.asarray(c7, dtype=jnp.float64),
                            jnp.asarray([math.log10(max(float(nd), 1e-300) / float(floor_nu))])])


def head_label(rho, q):
    """s* = ln rho / ln q - 1 (passes saved by one corrected pass, T1b), q capped at Q_HEAD_CAP; rho floored at 1e-12"""
    q = min(max(float(q), 1e-6), Q_HEAD_CAP)
    rho = max(float(rho), 1e-12)
    return math.log(rho) / math.log(q) - 1.0


# ------------------------------------------------------------------------------------------------ band projection
_BAND = {}


def band_project(a, k0):
    """P_K0 a: keep the integer Fourier modes |k| < k0 over the last 3 axes (il_train2.install_band's rule)"""
    import jax.numpy as jnp
    shp = tuple(a.shape[-3:])
    key = (shp, int(k0))
    if key not in _BAND:
        ks = [np.fft.fftfreq(n) * n for n in shp]
        K = np.sqrt(ks[0][:, None, None] ** 2 + ks[1][None, :, None] ** 2 + ks[2][None, None, :] ** 2)
        _BAND[key] = jnp.asarray((K < k0).astype(np.float64))
    return jnp.real(jnp.fft.ifftn(jnp.fft.fftn(a, axes=(-3, -2, -1)) * _BAND[key], axes=(-3, -2, -1)))


# ------------------------------------------------------------------------------------------------ one sample
class Sample(object):
    """one unroll start: the step (history S, h, dt, u*, e_ref, nu, floor, theta, budget, case, class) and the start
    iterate u_k0 with the previous pass's d / D / flags (None at k0 = 0)"""

    def __init__(self, S, h, dt, ustar, e_ref, nu, k0, u0, d_prev=None, D_prev=None, prev_net=False, cls="S",
                 floor=3.0e-10, theta=0.1, budget=19, wm=1.0, rid=None):
        self.S, self.h, self.dt, self.ustar, self.e_ref, self.nu = S, float(h), float(dt), ustar, e_ref, float(nu)
        self.k0, self.u0, self.d_prev, self.D_prev, self.prev_net = int(k0), u0, d_prev, D_prev, bool(prev_net)
        self.cls, self.floor, self.theta, self.budget, self.wm, self.rid = cls, float(floor), float(theta), budget, \
            float(wm), rid


def _decide(it, nds, nu, qs, floor, e_ref, theta, budget):
    """rhem3._v3_decide (pure copy of its rules) then hermlocked.exit_decide (the lock's, imported)"""
    from integrators.scheme import hermlocked as HL
    res = (None, None)
    if nds <= floor * nu:
        res = ("stop", "floor")
    elif qs is not None and it >= 2:
        if qs > 1.0:
            res = ("reject", "rate_gt1")
        elif e_ref is not None and fac_g7(qs) * nds <= theta * float(e_ref):
            res = ("stop", "theta")
    if budget is None:
        return res
    new, _info = HL.exit_decide(res, it, nds, nu, qs, floor, e_ref, theta, budget)
    return new


class Net(object):
    """the trained objects: params (list of (W, b)), spec, meta (consts, target_norm, extra_inputs), head params"""

    def __init__(self, params, spec, meta, head=None):
        self.params, self.spec, self.meta, self.head = params, spec, meta, head


def forward(net, smp, ops, cfg, arm="A", K=8, C=None, head_gate=False, cn_over_cp=None, force=False):
    """phase 1: the loop, concrete.  Returns (tape, summary).  net None = plain HERM passes (the twin).  force: the
    memory probe only -- stop / reject decisions are recorded but do not end the window (non-finite still does)"""
    import jax.numpy as jnp
    from eq_arms import gate_open
    C = C or scheme_constants()
    w = ops.w
    nrm = lambda a: float(wnorm(a, w))                                   # noqa: E731
    u = smp.u0
    un = smp.S["u"]
    floor_nu = smp.floor * smp.nu
    d_prev, D_prev, prev_net = smp.d_prev, smp.D_prev, smp.prev_net
    nD_prev = None if D_prev is None else nrm(D_prev)
    nd_prev_d = None if d_prev is None else nrm(d_prev)
    tape = []
    end = None
    for j in range(int(K)):
        k = smp.k0 + j
        Phi, d, tp = phi_forward(ops, C, smp.S, smp.h, u)
        nd = nrm(d)
        q_d = (nd / nd_prev_d) if (nd_prev_d is not None and nd_prev_d > 0) else None
        qg = None
        if k > 0 and nD_prev is not None:
            qg = (nrm(d - d_prev + D_prev) / max(nD_prev, 1e-300)) if prev_net else (nd / nD_prev if nD_prev > 0 else 1.0)
        open_ = (net is not None and qg is not None and math.isfinite(qg) and math.isfinite(nd)
                 and gate_open(arm, k, qg, "full"))
        pre = None
        if open_:
            if nd <= floor_nu:
                pre = "phi_pre_floor"
            elif k >= 2 and smp.e_ref is not None and fac_g7(qg) * nd <= smp.theta * float(smp.e_ref):
                pre = "phi_pre_theta"
        ent = dict(k=k, u=u, d=d, nd=nd, q_d=q_d, qg=qg, open=bool(open_), pre=pre, net_on=False, tp=tp,
                   d_prev=d_prev, D_prev=D_prev, prev_net=prev_net, kappa=None, q_in=None, head=None)
        D, nD = d, nd
        if open_ and pre is None:
            q_in = g7_q_in(k, 1.0, qg, prev_net)
            kap = ops.kappa(u)
            c, z7 = correction(net.params, net.spec, net.meta, d, d_prev, u, un, kap, ops.gamma, smp.h, ops.dx, q_in, k,
                               smp.dt)
            hz = head_inputs(z7, nd, floor_nu)
            sh = None if net.head is None else float(head_apply(net.head, hz))
            fire = (not head_gate) or (sh is not None and cn_over_cp is not None and sh >= cn_over_cp)
            ent.update(kappa=kap, q_in=q_in, head=sh, head_z=hz, head_fire=bool(fire), c=c)
            if fire:
                D = d + c
                nD = nrm(D)
                ent.update(net_on=True)
        q = (nD / nD_prev) if (nD_prev is not None and nD_prev > 0) else None
        nds = nd if pre else nD
        qs = qg if pre else (q_d if prev_net else q)
        ent.update(D=D, nD=nD, q_D=q, nds=nds, qs=qs, qs_kind=("qg" if pre else ("q_d" if prev_net else "q_D")))
        if not math.isfinite(nD):
            ent.update(act="reject", why="rate_nonfinite")
            tape.append(ent)
            end = "reject"
            break
        act, why = ("stop", pre) if pre else _decide(k, nds, smp.nu, qs, smp.floor, smp.e_ref, smp.theta, smp.budget)
        ent.update(act=act, why=why)
        tape.append(ent)
        if act in ("stop", "reject") and not force:
            end = act
            break
        u = u + D
        if not bool(jnp.all(jnp.isfinite(u))):
            ent.update(act="reject", why="diverged")
            end = "reject"
            break
        d_prev, D_prev, prev_net = d, D, bool(ent["net_on"])
        nD_prev, nd_prev_d = nD, nd
    return tape, dict(end=end, n=len(tape), net_passes=sum(int(e["net_on"]) for e in tape),
                      k_last=tape[-1]["k"] if tape else None, why=tape[-1].get("why") if tape else None)


def _pass_terms(net, smp, ops, cfg, ent, params, u, d, d_prev, D_prev):
    """the pass-local jax function: (u_next, D, terms dict) with c recomputed from params (net passes)"""
    import jax.numpy as jnp
    w = ops.w
    if ent["net_on"]:
        c, _ = correction(params, net.spec, net.meta, d, d_prev, u, smp.S["u"], ent["kappa"], ops.gamma, smp.h, ops.dx,
                          ent["q_in"], ent["k"], smp.dt)
        D = d + c
    else:
        c, D = None, d
    nD = wnorm(D, w)
    nd = wnorm(d, w)
    T = {}
    if ent["net_on"]:
        wq = min(1.0, max(float(ent["qg"]), 1e-2)) / smp.wm
        e = smp.ustar - u - d
        T["L_E"] = wq * wnorm(e - c, w) ** 2 / nd ** 2
        bd = cfg.get("band")
        if bd:
            T["L_band"] = float(bd["lam"]) * wq * wnorm(band_project(e - c, bd["k0"]), w) ** 2 / nd ** 2
        T["L_noharm"] = jnp.maximum(nD - nd, 0.0)
        if cfg.get("loss_rho"):                          # arm B (eq_arms.loss_rho): log |e - c|_S / |e|_S
            T["L_rho"] = jnp.log(jnp.maximum(wnorm(e - c, w), 1e-300) / jnp.maximum(wnorm(e, w), 1e-300))
    if smp.cls in PASS_CLASSES:
        tau = smp.theta * (float(smp.e_ref) if smp.e_ref is not None else 0.0) + smp.floor * smp.nu
        T["L_pass"] = jnp.logaddexp(0.0, jnp.log(nD / tau))
    if ent.get("rej_star"):
        kind = ent["qs_kind"]
        if kind == "q_D":
            rho = nD / wnorm(D_prev, w)
        elif kind == "q_d":
            rho = nd / wnorm(d_prev, w)
        else:
            rho = jnp.asarray(float(ent["qg"]))
        T["L_reject"] = jnp.maximum(rho - 1.0, 0.0)
    return u + D, D, T


def mark_reject_star(smp, tape):
    """L_reject on classes L / E: the pass with the largest reject-test rate (k >= 2) carries relu(rho_hat - 1)"""
    if smp.cls not in REJECT_CLASSES:
        return None
    best, jb = -math.inf, None
    for j, e in enumerate(tape):
        if e["k"] >= 2 and e["qs"] is not None and math.isfinite(e["qs"]) and e["qs"] > best and \
                (e["qs_kind"] != "q_D" or e["D_prev"] is not None) and (e["qs_kind"] != "q_d" or e["d_prev"] is not None):
            best, jb = e["qs"], j
    if jb is not None:
        tape[jb]["rej_star"] = True
    return jb


def terms_value(net, smp, ops, cfg, tape):
    """the loss terms of a forward tape (no gradient): {term: value}, counts"""
    out = {t: 0.0 for t in LOSS_TERMS + (("L_rho",) if cfg.get("loss_rho") else ())}
    params = None if net is None else net.params
    for e in tape:
        if net is None and smp.cls not in PASS_CLASSES and not e.get("rej_star"):
            continue
        _, _, T = _pass_terms(net, smp, ops, cfg, e, params, e["u"], e["d"], e["d_prev"], e["D_prev"])
        for t, v in T.items():
            out[t] += float(v)
    return out


def backward(net, smp, ops, cfg, tape, weights, C=None, with_head=True):
    """phase 2: the reverse sweep.  weights {term: w}.  Returns (grad params (list of (gW, gb)), grad head or None,
    terms {term: value}, head loss)"""
    import jax
    import jax.numpy as jnp
    C = C or scheme_constants()
    params = net.params
    gP = jax.tree_util.tree_map(lambda a: jnp.zeros_like(jnp.asarray(a)), params)
    terms = {t: 0.0 for t in LOSS_TERMS + (("L_rho",) if cfg.get("loss_rho") else ())}
    ub, Db, db_next = None, None, None                  # cotangents of u_(j+1), D_j (as D_prev of j+1), d_j (d_prev)
    for j in range(len(tape) - 1, -1, -1):
        e = tape[j]
        last = j == len(tape) - 1

        def fn(P, u, d, d_prev, D_prev, e=e):
            un_, D, T = _pass_terms(net, smp, ops, cfg, e, P, u, d, d_prev, D_prev)
            L = sum(float(weights.get(t, 0.0)) * v for t, v in T.items())
            return (un_, D, L), T
        dp = e["d_prev"] if e["d_prev"] is not None else jnp.zeros_like(e["d"])
        Dp = e["D_prev"] if e["D_prev"] is not None else jnp.zeros_like(e["d"])
        (un_, D, L), vjp, T = jax.vjp(lambda P, u, d, a, b: fn(P, u, d, a if e["d_prev"] is not None else None,
                                                               b if e["D_prev"] is not None else None),
                                      params, e["u"], e["d"], dp, Dp, has_aux=True)
        for t, v in T.items():
            terms[t] += float(v)
        cu = jnp.zeros_like(un_) if (last or ub is None) else ub
        cD = jnp.zeros_like(D) if (last or Db is None) else Db
        gp, gu, gd, gdp, gDp = vjp((cu, cD, jnp.asarray(1.0, dtype=jnp.result_type(L))))
        gP = jax.tree_util.tree_map(lambda a, b: a + b, gP, gp)
        if db_next is not None and not last:
            gd = gd + db_next
        ub = gu + phi_vjp(ops, C, smp.S, smp.h, e["u"], e["tp"], gd) - gd
        Db, db_next = gDp, gdp
    hl, gH = 0.0, None
    if with_head and net.head is not None:
        hl, gH = head_grad(net, smp, ops, tape)
    return gP, gH, terms, hl


def head_grad(net, smp, ops, tape):
    """the saving head's regression on the net passes of the tape (labels from the tape, stop-gradient)"""
    import jax
    import jax.numpy as jnp
    zs, ys = [], []
    for e in tape:
        if e.get("head_z") is None or e.get("c") is None or e.get("qg") is None:
            continue
        ee = smp.ustar - e["u"] - e["d"]
        ne = float(wnorm(ee, ops.w))
        if not ne > 0:
            continue
        rho = float(wnorm(ee - e["c"], ops.w)) / ne
        zs.append(e["head_z"])
        ys.append(head_label(rho, e["qg"]))
    if not zs:
        return 0.0, None
    Z, Y = jnp.stack(zs), jnp.asarray(ys)

    def loss(hp):
        p = jax.vmap(lambda z: head_apply(hp, z))(Z)
        return jnp.mean((p - Y) ** 2)
    v, g = jax.value_and_grad(loss)(net.head)
    return float(v), g


# ------------------------------------------------------------------------------------------------ memory
def device_peak_bytes():
    """the device's peak bytes in use since process start (None on CPU / unknown)"""
    try:
        import jax
        st = jax.devices()[0].memory_stats() or {}
        return st.get("peak_bytes_in_use")
    except Exception:                                    # noqa: BLE001
        return None
