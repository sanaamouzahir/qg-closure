"""Sedov-Taylor point-blast reference for P2 lane S (P2_SPEC.md sec. 8.5).  Pure numpy/scipy, NO jax.

    from sedov_ref import sedov_profile, validate
    d = sedov_profile(r, t, E0, rho0=1.0, gamma=5/3, geometry=3)
        -> dict(rho, p, u, r_shock, xi0, alpha, source, ...)

Convention (the one used by Kamm & Timmes 2007, LA-UR-07-2849, and by ExactPack):
    E0 = alpha * rho0 * r_s^5 / t^2,   r_s = xi0 * (E0/rho0)^(1/5) * t^(2/5),   xi0 = alpha^(-1/5).
For gamma = 5/3 (spherical, omega = 0): alpha = 0.4936, xi0 = 1.1517 (the 1.152 in P2_SPEC is xi0, not alpha).
Ambient state: rho0 uniform, u = 0, p = 0 (strong-shock limit).

Two implementations:
  (1) "kamm-timmes-own": self-contained closed-form (parametric) Sedov solution of the standard case
      (omega = 0, geometry = 3), written in the Landau-Lifshitz sec. 106 parametrisation with the
      similarity velocity V (u = (2/5)(r/t) V) -- a different parametrisation from ExactPack's
      Kamm-Timmes code, so the cross-check compares two independently written solvers (L008).
      The free variable is s = gamma*V - 1 in log space, which keeps the centre resolvable in double
      precision (at r/r_s = 1e-3, s ~ 1e-20: V itself would round to 1/gamma).
      alpha by quadrature of the energy integral in the similarity variable; validate() re-derives it
      by an independent quadrature of the inverted profile in r, and checks mass conservation.
  (2) "exactpack@9bacc47": exactpack.solvers.sedov.Sedov (pure-python Doebling/Timmes solver) when importable.
Default source: ExactPack when importable AND its cross-check against (1) passes (max rel diff < 1e-3 of
rho, p, u over 0.05 r_s < r < 0.999 r_s); otherwise (1).  Both outcomes are recorded in validate().
"""
import math

import numpy as np
from scipy import integrate, optimize

CROSS_TOL = 1.0e-3
CROSS_RANGE = (0.05, 0.999)          # in units of r_s (brief)
N_CROSS = 400
_DECISION = {}                       # gamma -> cross-check dict (computed once per gamma)


# ============================================================================ own implementation
class _OwnSedov:
    """Standard spherical Sedov (omega = 0) in the Landau-Lifshitz parametrisation, free variable s = gamma V - 1.

    xi^5 = A^-2 B^nu1 C^nu2,   G = rho/rho2 = C^nu3 B^nu4 D^nu5,   Z = gamma(gamma-1)(1-V) V^2 / (2 s),
    A = (g+1)V/2, B = (g+1)/(7-g) (5-(3g-1)V), C = (g+1)/(g-1) s, D = (g+1)/(g-1) (1-V),
    nu1 = -(13g^2-7g+12)/((3g-1)(2g+1)), nu2 = 5(g-1)/(2g+1), nu3 = 3/(2g+1), nu4 = -nu1/(2-g), nu5 = -2/(2-g),
    u = (2/5)(r/t) V, c^2 = (4/25)(r/t)^2 Z, p = rho c^2 / g.   A = B = C = D = 1 at the shock V = 2/(g+1).
    Valid for the standard case 1 < gamma < 7 with V_centre = 1/gamma < V_shock = 2/(gamma+1).
    """

    def __init__(self, gamma):
        g = float(gamma)
        if not (1.0 < g < 2.0):
            raise NotImplementedError(f"own Sedov implemented for 1 < gamma < 2 (standard case); got {g}")
        self.g = g
        self.nu1 = -(13 * g * g - 7 * g + 12) / ((3 * g - 1) * (2 * g + 1))
        self.nu2 = 5 * (g - 1) / (2 * g + 1)
        self.nu3 = 3 / (2 * g + 1)
        self.nu4 = -self.nu1 / (2 - g)
        self.nu5 = -2 / (2 - g)
        self.s_sh = (g - 1) / (g + 1)                 # s at the shock (V = 2/(g+1))
        self.u_sh = math.log(self.s_sh)
        self.alpha = self._alpha_similarity()
        self.xi0 = self.alpha ** (-0.2)

    # --- similarity functions of u = ln s (vectorised) ---
    def _parts(self, u):
        g = self.g
        s = np.exp(u)
        V = (1 + s) / g
        lnA = np.log((g + 1) * V / 2)
        lnB = np.log((g + 1) / (7 - g) * (5 - (3 * g - 1) * V))
        lnC = np.log((g + 1) / (g - 1)) + u
        lnD = np.log((g + 1) / (g - 1) * (1 - V))
        lnxi = 0.2 * (-2 * lnA + self.nu1 * lnB + self.nu2 * lnC)
        lnG = self.nu3 * lnC + self.nu4 * lnB + self.nu5 * lnD
        lnZ = math.log(g * (g - 1) / 2) + np.log(1 - V) + 2 * np.log(V) - u
        return s, V, lnxi, lnG, lnZ

    def lnxi(self, u):
        return self._parts(u)[2]

    def dlnxi_du(self, u):
        g = self.g
        s = np.exp(u)
        V = (1 + s) / g
        dA = (g + 1) / (2 * g) / ((g + 1) * V / 2)
        dB = -(3 * g - 1) / g / (5 - (3 * g - 1) * V)
        return s * 0.2 * (-2 * dA + self.nu1 * dB + self.nu2 / s)

    def _alpha_similarity(self):
        """alpha = 4 pi (g+1)/(g-1) (4/25) int_0^1 xi^4 G [V^2/2 + Z/(g(g-1))] dxi, integrated in u = ln s."""
        g = self.g

        def f(u):
            _, V, lnxi, lnG, lnZ = self._parts(u)
            xi = np.exp(lnxi)
            return xi ** 5 * np.exp(lnG) * (V * V / 2 + np.exp(lnZ) / (g * (g - 1))) * self.dlnxi_du(u)

        # the integrand ~ exp(nu2 (1 + 3/(g-1)... ) u) -> 0 as u -> -inf; -200 is far past double resolution
        val = integrate.quad(f, -200.0, self.u_sh, limit=400, epsabs=0.0, epsrel=1e-13)[0]
        return 4 * math.pi * (g + 1) / (g - 1) * (4.0 / 25.0) * val

    def u_of_xi(self, xi):
        """Invert xi(u) (monotone increasing; checked in validate) by brentq in u = ln s."""
        xi = np.atleast_1d(np.asarray(xi, dtype=np.float64))
        out = np.full(xi.shape, np.nan)
        for i, x in enumerate(xi):
            if x >= 1.0:
                out[i] = self.u_sh
                continue
            if x <= 0.0:
                out[i] = -np.inf
                continue
            lx = math.log(x)
            if lx >= self.lnxi(self.u_sh):          # within round-off of the shock
                out[i] = self.u_sh
                continue
            lo = -50.0
            while self.lnxi(lo) > lx:
                lo *= 2.0
                if lo < -1e5:
                    raise RuntimeError(f"cannot bracket xi={x}")
            out[i] = optimize.brentq(lambda u: self.lnxi(u) - lx, lo, self.u_sh, xtol=1e-15, rtol=1e-15,
                                     maxiter=500)
        return out

    def profile(self, r, t, E0, rho0):
        g = self.g
        r = np.asarray(r, dtype=np.float64)
        r_s = self.xi0 * (E0 / rho0) ** 0.2 * t ** 0.4
        xi = r / r_s
        rho = np.full(r.shape, rho0, dtype=np.float64)
        p = np.zeros(r.shape)
        uu = np.zeros(r.shape)
        inside = xi < 1.0
        if np.any(inside):
            xin = np.maximum(xi[inside], 0.0)
            uv = self.u_of_xi(xin)
            centre = ~np.isfinite(uv)                 # r == 0 exactly
            uv_eval = np.where(centre, -600.0, uv)    # s = e^-600: the converged r -> 0 limit of p
            _, V, lnxi, lnG, lnZ = self._parts(uv_eval)
            xi_eval = np.exp(lnxi)
            rho_in = rho0 * (g + 1) / (g - 1) * np.exp(lnG)
            u_in = 0.4 * (xi_eval * r_s / t) * V
            # p = rho c^2/g with c^2 = (4/25)(xi r_s/t)^2 Z -- assembled in logs (G -> 0, Z -> inf at the centre)
            lnp = (math.log(rho0 * (g + 1) / (g - 1)) + lnG + math.log(4.0 / 25.0)
                   + 2 * (lnxi + math.log(r_s / t)) + lnZ - math.log(g))
            p_in = np.exp(lnp)
            rho_in = np.where(centre, 0.0, rho_in)
            u_in = np.where(centre, 0.0, u_in)
            rho[inside], uu[inside], p[inside] = rho_in, u_in, p_in
        return {"rho": rho, "p": p, "u": uu, "r_shock": r_s, "xi0": self.xi0, "alpha": self.alpha}


_OWN = {}


def _own(gamma):
    key = round(float(gamma), 14)
    if key not in _OWN:
        _OWN[key] = _OwnSedov(gamma)
    return _OWN[key]


def own_profile(r, t, E0, rho0=1.0, gamma=5.0 / 3.0):
    d = _own(gamma).profile(r, t, E0, rho0)
    d["source"] = "kamm-timmes-own"
    return d


# ============================================================================ ExactPack wrapper
def exactpack_profile(r, t, E0, rho0=1.0, gamma=5.0 / 3.0):
    """ExactPack Sedov (API read from the pinned source 9bacc47, exactpack/solvers/sedov/sedov.py):
    Sedov(geometry, gamma, rho0, omega, eblast); solver(r, t) -> recarray with .density .pressure .velocity;
    solver.r2 = shock radius, solver.alpha = energy integral (same convention as above). Raises ImportError."""
    from exactpack.solvers.sedov import Sedov
    s = Sedov(geometry=3, gamma=float(gamma), eblast=float(E0), rho0=float(rho0), omega=0.0)
    r = np.asarray(r, dtype=np.float64)
    sol = s(r, float(t))
    return {"rho": np.asarray(sol.density, dtype=np.float64), "p": np.asarray(sol.pressure, dtype=np.float64),
            "u": np.asarray(sol.velocity, dtype=np.float64), "r_shock": float(s.r2), "alpha": float(s.alpha),
            "xi0": float(s.alpha) ** (-0.2), "source": "exactpack@9bacc47"}


def _exactpack_info():
    try:
        import exactpack
        return {"importable": True, "version": getattr(exactpack, "__version__", "?"),
                "file": getattr(exactpack, "__file__", "?")}
    except Exception as e:  # noqa: BLE001
        return {"importable": False, "error": f"{type(e).__name__}: {e}"}


def cross_check(gamma=5.0 / 3.0):
    """Max pointwise relative difference own vs ExactPack over CROSS_RANGE*r_s (E0 = rho0 = t = 1;
    the solution is self-similar, so the relative differences do not depend on E0, rho0, t)."""
    info = _exactpack_info()
    out = {"gamma": float(gamma), "exactpack": info, "range_in_r_s": list(CROSS_RANGE), "n_points": N_CROSS,
           "tol": CROSS_TOL}
    if not info["importable"]:
        out["passed"] = False
        out["reason"] = "exactpack not importable"
        return out
    try:
        own = _own(gamma)
        r_s = own.xi0
        r = np.linspace(CROSS_RANGE[0], CROSS_RANGE[1], N_CROSS) * r_s
        a = own_profile(r, 1.0, 1.0, 1.0, gamma)
        b = exactpack_profile(r, 1.0, 1.0, 1.0, gamma)
        rel = {}
        for k in ("rho", "p", "u"):
            d = np.abs(a[k] - b[k]) / np.abs(b[k])
            rel[k] = float(np.max(d))
            rel[k + "_argmax_r_over_rs"] = float(r[int(np.argmax(d))] / r_s)
        out["max_rel_diff"] = rel
        # informational: where the two agree in rho (ExactPack interpolates rho linearly to the origin once its
        # similarity variable stops changing -- documented in its sedov.py docstring)
        xr = r / r_s
        drho = np.abs(a["rho"] - b["rho"]) / np.abs(b["rho"])
        out["max_rel_diff_rho_for_r_over_rs_ge"] = {f"{lo:g}": float(np.max(drho[xr >= lo]))
                                                    for lo in (0.05, 0.1, 0.2, 0.3, 0.5)}
        out["alpha_own"], out["alpha_exactpack"] = own.alpha, b["alpha"]
        out["alpha_rel_diff"] = abs(own.alpha - b["alpha"]) / b["alpha"]
        out["r_shock_rel_diff"] = abs(a["r_shock"] - b["r_shock"]) / b["r_shock"]
        vals = [rel["rho"], rel["p"], rel["u"], out["alpha_rel_diff"]]
        out["passed"] = bool(all(np.isfinite(v) and v < CROSS_TOL for v in vals))
        if not out["passed"]:
            out["reason"] = "max rel diff >= tol or non-finite"
    except Exception as e:  # noqa: BLE001
        out["passed"] = False
        out["reason"] = f"exactpack call failed: {type(e).__name__}: {e}"
    return out


def _decision(gamma):
    key = round(float(gamma), 14)
    if key not in _DECISION:
        _DECISION[key] = cross_check(gamma)
    return _DECISION[key]


def sedov_profile(r, t, E0, rho0=1.0, gamma=5.0 / 3.0, geometry=3):
    """Sedov profile at radii r (any shape), time t > 0, blast energy E0, ambient density rho0.
    Returns dict(rho, p, u, r_shock, xi0, alpha, source, cross_check_passed)."""
    if geometry != 3:
        raise NotImplementedError("only the spherical case (geometry=3) is implemented/validated")
    if not (t > 0 and E0 > 0 and rho0 > 0):
        raise ValueError(f"need t, E0, rho0 > 0 (got {t}, {E0}, {rho0})")
    dec = _decision(gamma)
    if dec["passed"]:
        d = exactpack_profile(r, t, E0, rho0, gamma)
    else:
        d = own_profile(r, t, E0, rho0, gamma)
    d["cross_check_passed"] = bool(dec["passed"])
    return d


# ============================================================================ validation
def _central_exponent(own, lo=1e-3, hi=1e-2):
    xi = np.geomspace(lo, hi, 20)
    d = own.profile(xi * own.xi0, 1.0, 1.0, 1.0)
    return float(np.polyfit(np.log(xi), np.log(d["rho"]), 1)[0])


def _validate_gamma(g, alpha_ref, xi0_ref, tol):
    own = _own(g)
    res = {"gamma": g, "alpha": own.alpha, "xi0": own.xi0, "alpha_ref": alpha_ref, "xi0_ref": xi0_ref}
    assert abs(own.alpha - alpha_ref) < tol, (g, own.alpha, alpha_ref)
    assert abs(own.xi0 - xi0_ref) < tol, (g, own.xi0, xi0_ref)
    # monotone xi(u) (the inversion's premise)
    uu = np.linspace(-80.0, own.u_sh, 4000)
    assert np.all(np.diff(own.lnxi(uu)) > 0), "xi(s) not monotone"
    # post-shock jump conditions at r -> r_s^-  (t = 1, E0 = rho0 = 1)
    r_s = own.xi0
    rdot = 0.4 * r_s
    d = own.profile(np.array([r_s * (1 - 1e-12)]), 1.0, 1.0, 1.0)
    jump = {"rho2": float(d["rho"][0]), "rho2_ref": (g + 1) / (g - 1),
            "u2": float(d["u"][0]), "u2_ref": 2 * rdot / (g + 1),
            "p2": float(d["p"][0]), "p2_ref": 2 * rdot ** 2 / (g + 1)}
    for k in ("rho2", "u2", "p2"):
        jump[k + "_rel_err"] = abs(jump[k] - jump[k + "_ref"]) / jump[k + "_ref"]
        assert jump[k + "_rel_err"] < 1e-8, (k, jump)
    res["jump"] = jump
    # independent quadratures of the inverted profile in r: energy (-> alpha) and mass (-> 4/3 pi)
    xg = np.unique(np.concatenate([np.geomspace(1e-6, 0.9, 1500), 1 - np.geomspace(0.1, 1e-10, 1500)]))
    dd = own.profile(xg * r_s, 1.0, 1.0, 1.0)
    e_dens = 0.5 * dd["rho"] * dd["u"] ** 2 + dd["p"] / (g - 1)
    E_r = integrate.simpson(4 * np.pi * (xg * r_s) ** 2 * e_dens, x=xg * r_s)
    M_r = integrate.simpson(4 * np.pi * (xg * r_s) ** 2 * dd["rho"], x=xg * r_s)
    res["energy_quadrature_in_r"] = float(E_r)            # must equal E0 = 1
    res["mass_quadrature_in_r_over_4pi3_rs3"] = float(M_r / (4 / 3 * np.pi * r_s ** 3))   # must equal 1
    assert abs(E_r - 1.0) < 1e-5, E_r
    assert abs(res["mass_quadrature_in_r_over_4pi3_rs3"] - 1.0) < 1e-5, res
    # central behaviour: rho ~ r^(3/(g-1)), finite central pressure
    res["central_rho_exponent_fit_1e-3_1e-2"] = _central_exponent(own)
    res["central_rho_exponent_theory"] = 3 / (g - 1)
    assert abs(res["central_rho_exponent_fit_1e-3_1e-2"] - 3 / (g - 1)) < 1e-2, res
    dc = own.profile(np.array([0.0, 1e-4 * r_s]), 1.0, 1.0, 1.0)
    res["p_centre_over_p2"] = float(dc["p"][0] / jump["p2_ref"])
    res["p_1e-4rs_over_p2"] = float(dc["p"][1] / jump["p2_ref"])
    dh = own.profile(np.array([0.5 * r_s]), 1.0, 1.0, 1.0)
    res["half_radius_over_post_shock"] = {"rho": float(dh["rho"][0] / jump["rho2_ref"]),
                                          "p": float(dh["p"][0] / jump["p2_ref"]),
                                          "u": float(dh["u"][0] / jump["u2_ref"])}
    return res


def validate():
    """Assert the own solver on the Kamm-Timmes tabulation and identities; cross-check against ExactPack.
    Returns a dict (raises AssertionError on failure of the own solver)."""
    out = {"convention": "E0 = alpha rho0 r_s^5 / t^2, xi0 = alpha^(-1/5)",
           "gamma_5_3": _validate_gamma(5.0 / 3.0, 0.4936, 1.1517, 5e-4),
           "gamma_1_4": _validate_gamma(1.4, 0.851072, 1.0328, 5e-4)}
    out["cross_check_gamma_5_3"] = _decision(5.0 / 3.0)
    out["cross_check_gamma_1_4"] = _decision(1.4)
    out["source_used_gamma_5_3"] = "exactpack@9bacc47" if out["cross_check_gamma_5_3"]["passed"] \
        else "kamm-timmes-own"
    if out["cross_check_gamma_5_3"].get("max_rel_diff") is not None:
        # the same check on ExactPack's centre-pressure ratio (its density at small r is interpolated, see its docs)
        try:
            b = exactpack_profile(np.array([0.0, 0.5 * _own(5 / 3).xi0]), 1.0, 1.0, 1.0, 5 / 3)
            p2 = 2 * (0.4 * _own(5 / 3).xi0) ** 2 / (8 / 3)
            out["exactpack_p_centre_over_p2_gamma_5_3"] = float(b["p"][0] / p2)
        except Exception as e:  # noqa: BLE001
            out["exactpack_p_centre_over_p2_gamma_5_3"] = f"failed: {e}"
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(validate(), indent=1, default=float))
