"""E13 PART_A: in-memory switch to a FLOORED WENO5-Z smoothness parameter (declared change of the spatial operator).

Production mirror: alpha_k = d_k (1 + |b0 - b2| / (b_k + 1e-40)).  Near a flat characteristic field every b_k is a
round-off square (~1e-32 |v|^2), so the weights are ratios of round-off: not a smooth function of u.
Floored:          alpha_k = d_k (1 + |b0 - b2| / (b_k + eps)),  eps = EPS_REL * mean(v0^2..v4^2) + 1e-40
(v = the 5 characteristic-primitive stencil values; O(1) for these gases, so eps ~ EPS_REL in absolute terms).
Below b ~ eps the weights go smoothly to the linear weights (5th-order upwind); above it they are WENO5-Z's.
EPS_REL = 1e-6 chosen once: (i) FD-product / iterate perturbations (relative 1e-7 -> b ~ 1e-14 |v|^2) stay far below
eps, so the residual is smooth in the FD and Newton sense; (ii) resolved steep features keep their nonlinear weights
(steep spot b ~ 1e-3..1e-2 >> 1e-6).  Same magnitude as Jiang & Shu's (1996) eps = 1e-6 for O(1) fields.
install(eps_rel) patches, in memory only (as the weight sets are switched):
  EU.weno5z_left (used by Step1D.recon and by the companion symbols), EU.f_euler (default recon -> floored; EU.rk3
  then uses it), SF._zweights (weights_at -> floored weights; f_frozen is unchanged: it takes weights as input).
Self-test at install: eps_rel = 0 reproduces the production functions bitwise (asserted on a random state)."""
import numpy as np

import remedies as R

EU, SF = R.EU, R.SF
_ORIG = {"weno": EU.weno5z_left, "f": EU.f_euler, "zw": SF._zweights}
STATE = {"eps_rel": None}


def _beta(v0, v1, v2, v3, v4):
    b0 = 13.0 / 12.0 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = 13.0 / 12.0 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = 13.0 / 12.0 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
    return b0, b1, b2


def make(eps_rel, smooth_abs=False):
    """smooth_abs (suffix '_fs<k>', a SECOND declared operator change on top of the floor): tau5 = |b0 - b2| replaced
    by sqrt((b0 - b2)^2 + eps^2) - eps (removes WENO-Z's kink at b0 = b2; equals |b0 - b2| - eps + O(eps^2/|.|))."""
    def tau(b0, b2, ep):
        return np.sqrt((b0 - b2) ** 2 + ep * ep) - ep if smooth_abs else np.abs(b0 - b2)

    def eps_of(v0, v1, v2, v3, v4):
        return eps_rel * (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4) / 5.0 + EU.EPS_W

    def zweights(v0, v1, v2, v3, v4):
        b0, b1, b2 = _beta(v0, v1, v2, v3, v4)
        ep = eps_of(v0, v1, v2, v3, v4)
        t5 = tau(b0, b2, ep)
        a = np.stack([0.1 * (1.0 + t5 / (b0 + ep)), 0.6 * (1.0 + t5 / (b1 + ep)), 0.3 * (1.0 + t5 / (b2 + ep))])
        return a / a.sum(axis=0)

    def weno(v0, v1, v2, v3, v4):
        q0 = (2 * v0 - 7 * v1 + 11 * v2) / 6.0
        q1 = (-v1 + 5 * v2 + 2 * v3) / 6.0
        q2 = (2 * v2 + 5 * v3 - v4) / 6.0
        b0, b1, b2 = _beta(v0, v1, v2, v3, v4)
        ep = eps_of(v0, v1, v2, v3, v4)
        t5 = tau(b0, b2, ep)
        a0 = 0.1 * (1.0 + t5 / (b0 + ep))
        a1 = 0.6 * (1.0 + t5 / (b1 + ep))
        a2 = 0.3 * (1.0 + t5 / (b2 + ep))
        return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2)

    def f_euler(U, dx, recon=None):
        return _ORIG["f"](U, dx, weno if recon is None or recon is _ORIG["weno"] else recon)
    return weno, f_euler, zweights


def _selftest():
    rng = np.random.default_rng(0)
    U = EU.cons(1 + 0.1 * rng.standard_normal(32), 0.1 * rng.standard_normal(32), 0.6 + 0.05 * rng.standard_normal(32))
    w0, f0, z0 = make(0.0)
    assert np.array_equal(f0(U, 1 / 32), _ORIG["f"](U, 1 / 32)), "eps_rel=0 must reproduce f_euler bitwise"
    v = [rng.standard_normal(32) for _ in range(5)]
    assert np.array_equal(z0(*v), _ORIG["zw"](*v)), "eps_rel=0 must reproduce the weights bitwise"
    wl, wr = SF.weights_at(U)
    assert np.allclose(SF.f_frozen(U, 1 / 32, (wl, wr)), _ORIG["f"](U, 1 / 32), rtol=0, atol=1e-11)


def install(eps_rel, smooth_abs=False):
    _selftest()
    weno, f, zw = make(eps_rel, smooth_abs)
    EU.weno5z_left, EU.f_euler, SF._zweights = weno, f, zw
    STATE["eps_rel"] = eps_rel
    STATE["smooth_abs"] = smooth_abs
    # consistency: frozen flux with the floored weights at U == floored f at U
    rng = np.random.default_rng(1)
    U = EU.cons(1 + 0.1 * rng.standard_normal(32), 0.1 * rng.standard_normal(32), 0.6 + 0.05 * rng.standard_normal(32))
    assert np.allclose(SF.f_frozen(U, 1 / 32, SF.weights_at(U)), EU.f_euler(U, 1 / 32), rtol=0, atol=1e-11)
    return eps_rel


def flsuffix(name):
    """'<base>_fl<k>' -> (base, 10**-k); otherwise (name, None).  Floored WENO5-Z eps, code/A/flswitch.py."""
    import re
    m = re.match(r"^(.*)_f[ls](\d+)$", name)
    return (m.group(1), 10.0 ** -int(m.group(2))) if m else (name, None)


def flinstall(name):
    base, eps = flsuffix(name)
    if eps is not None:
        import flswitch
        flswitch.install(eps, smooth_abs=name[len(base):].startswith("_fs"))
    return base, eps
