"""L-O1 arm (c): the kink-count instrument (1D and 3D) and the 1D smooth-dissipation control.

1D, provenance (lesson L011): the HLLC internals are taken from the PRODUCTION source.  hllc_parts() is E13 euler1dh.hllc
compiled from its own source text (inspect.getsource) with the single return line replaced by `return locals()`, in the
euler1dh namespace; so S_L, S_R, S*, the star-state function and every flux are the production expressions.  Identity
check (lo1_checks): the flux rebuilt from the parts by the production np.where selection equals euler1dh.hllc bit for bit.

Branch code per face (same convention as E31's 3D HLLC hook, e31_run._install_hllc_capture):
    0 F_L (S* > 0, S_L >= 0), 1 F*_L (S* > 0, S_L < 0), 2 F*_R (S* < 0, S_R > 0), 3 F_R (S* < 0, S_R <= 0), 4 S* = 0.
Upwind eigenvalues per face: lambda in {u - c, u, u + c} of the face average of the two adjacent cell averages
(arithmetic means of u_n and c; free: no f call), 3D per direction with the face-normal velocity.
Counts between the accepted states at t_n and t_{n+1} of every step:
    hllc_or_sstar = faces whose branch code changed OR whose sign(S*) changed
    eig_sign      = faces where any of the three upwind eigenvalues changed sign
    (also: branch-only, S*-only, per-eigenvalue).

1D smooth-dissipation control (switch, OFF by default; one change): the production HLLC flux written in its exact
absolute-value form (identity with HLLC's own jump relations F*_L = F_L + S_L (U*_L - U_L), F*_R = F_R + S_R (U*_R - U_R),
F*_R - F*_L = S* (U*_R - U*_L)):
    F = (F_L + F_R)/2 - (|S_L| (U*_L - U_L) + |S*| (U*_R - U*_L) + |S_R| (U_R - U*_R)) / 2
with every |lambda| -> sqrt(lambda^2 + delta^2), delta = 1e-3 c, c = (c_L + c_R)/2 (the face's sound speed).
Check (lo1_checks): with delta = 0 the form reproduces euler1dh.hllc to round-off (identity of the form); with the switch
off, and with the switch on at delta = 0, euler1dh.hllc is the production function object itself (bitwise base).
ORDERS (Sanaa 14 Oct): delta = 1e-3 c (null control), 1e-2 c and 1e-1 c, one arm each; each arm's reference is RK4 of the
same smoothed flux.
"""
import inspect
import textwrap

import numpy as np

SMOOTH = {"on": False, "delta_frac": 1e-3, "orig": None}


def _parts_fn(EH):
    prod = SMOOTH["orig"] if SMOOTH["orig"] is not None else EH.hllc     # always the PRODUCTION hllc, never the control
    assert not hasattr(prod, "_lo1_smooth")
    src = textwrap.dedent(inspect.getsource(prod))
    lines = src.splitlines()
    ret = [i for i, l in enumerate(lines) if l.strip().startswith("return np.where(SL >= 0")]
    assert len(ret) == 1, "euler1dh.hllc source changed: the instrument must be re-derived"
    i = ret[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    lines[i] = indent + "return locals()"
    lines[0] = lines[0].replace("def hllc(", "def hllc_parts_(")
    ns = dict(vars(EH))
    exec(compile("\n".join(lines) + "\n", "<euler1dh.hllc parts>", "exec"), ns)
    return ns["hllc_parts_"]


_PARTS = {}


def hllc_parts(EH, WL, WR):
    if "f" not in _PARTS:
        _PARTS["f"] = _parts_fn(EH)
    return _PARTS["f"](WL, WR)


def parts_flux(p):
    """The production selection applied to the parts (identity check)."""
    return np.where(p["SL"] >= 0, p["FL"], np.where(p["Ss"] >= 0, p["FsL"], np.where(p["SR"] > 0, p["FsR"], p["FR"])))


def branch_code(sl, ss, sr):
    return np.where(ss > 0, np.where(sl >= 0, 0, 1), np.where(ss < 0, np.where(sr <= 0, 3, 2), 4)).astype(np.int8)


def smooth_flux_from_parts(EH, p, delta_frac):
    rL, uL, pL, EL, SL = p["rL"], p["uL"], p["pL"], p["EL"], p["SL"]
    rR, uR, pR, ER, SR = p["rR"], p["uR"], p["pR"], p["ER"], p["SR"]
    Ss, UL, UR, FL, FR = p["Ss"], p["UL"], p["UR"], p["FL"], p["FR"]
    usL = p["ustar"](rL, uL, pL, EL, SL)
    usR = p["ustar"](rR, uR, pR, ER, SR)
    if delta_frac == 0.0:
        a = np.abs
    else:
        d2 = (delta_frac * 0.5 * (p["cL"] + p["cR"])) ** 2
        a = lambda s: np.sqrt(s * s + d2)  # noqa: E731
    return 0.5 * (FL + FR) - 0.5 * (a(SL) * (usL - UL) + a(Ss) * (usR - usL) + a(SR) * (UR - usR))


def install_smooth(EH, on, delta_frac=1e-3):
    """Switch the 1D smooth-dissipation control on/off (process-local replacement of euler1dh.hllc, looked up by
    f_euler at call time).  Off restores the production function object."""
    if SMOOTH["orig"] is None:
        SMOOTH["orig"] = EH.hllc
    if "f" not in _PARTS:
        _PARTS["f"] = _parts_fn(EH)
    if on and delta_frac == 0.0:
        EH.hllc = SMOOTH["orig"]        # delta = 0: the switch is the identity (production object; ORDERS check)
    elif on:
        orig = SMOOTH["orig"]

        def hllc_smooth(WL, WR):
            return smooth_flux_from_parts(EH, hllc_parts(EH, WL, WR), delta_frac)
        hllc_smooth._lo1_smooth = delta_frac
        hllc_smooth._lo1_orig = orig
        EH.hllc = hllc_smooth
    else:
        EH.hllc = SMOOTH["orig"]
    SMOOTH.update(on=bool(on), delta_frac=delta_frac)
    return EH.hllc


# ---------------------------------------------------------------------------------------------------------- 1D codes
def faces1d(EH, U):
    """(branch code, sign S*, eigenvalue signs (3, N)) at every face i+1/2 of the 1D state U (linear weights)."""
    WL, WR = EH.reconstruct(U, EH.linear5_left)
    p = hllc_parts(EH, WL, WR)
    code = branch_code(p["SL"], p["Ss"], p["SR"])
    rho, u, pr = EH.prim(U)
    c = np.sqrt(EH.GAM * pr / rho)
    uf = 0.5 * (u + np.roll(u, -1))
    cf = 0.5 * (c + np.roll(c, -1))
    eig = np.sign(np.stack([uf - cf, uf, uf + cf])).astype(np.int8)
    return code, np.sign(p["Ss"]).astype(np.int8), eig


def counts(a, b):
    """a, b = (code, sstar_sign, eig) tuples (any shapes, per direction lists allowed) -> count dict."""
    ca, sa, ea = a
    cb, sb, eb = b
    ca, sa, cb, sb = (np.asarray(x) for x in (ca, sa, cb, sb))
    ea, eb = np.asarray(ea), np.asarray(eb)
    br = ca != cb
    ss = sa != sb
    eg = np.any(ea != eb, axis=0)
    return {"hllc_or_sstar": int(np.sum(br | ss)), "hllc_branch": int(np.sum(br)), "sstar_sign": int(np.sum(ss)),
            "eig_sign": int(np.sum(eg)), "eig_sign_each": [int(np.sum(ea[k] != eb[k])) for k in range(ea.shape[0])],
            "faces": int(ca.size)}


# ---------------------------------------------------------------------------------------------------------- 3D codes
class Faces3D:
    """3D codes: the HLLC branch by E31's production hook (e31_run._install_hllc_capture: wraps the live Riemann
    solver's s_star, transparent when the capture flag is off), captured in ONE jitted diagnostic f call per state
    (not counted in the step's f, outside every solve); S* sign from the same captured code (code 4 = S* = 0, codes
    0/1 = S* > 0, 2/3 = S* < 0); eigenvalue signs from cell averages per direction."""

    def __init__(self, cx, gas):
        import jax
        import jax.numpy as jnp
        import e31_run as E31
        if getattr(E31.Z, "jnp", None) is None:
            E31.Z.jnp = jnp
        self.info = E31._install_hllc_capture(cx)
        self.ok = bool(self.info.get("hllc_selection"))
        self.gas = gas
        CAPW = E31.CAPW
        RC = cx.ops.RC

        def g(u):
            CAPW.update(on=True, list=[], bs=[], hc=[], hc_err=None)
            try:
                RC.f(u)
                res = tuple(CAPW["hc"])
            finally:
                CAPW["on"] = False
            return res
        self.g = jax.jit(g) if self.ok else None
        self.jnp = jnp
        self.E31 = E31

    def codes(self, u):
        jnp = self.jnp
        if self.ok:
            hcs = [np.asarray(h) for h in self.g(u)]
            code = np.concatenate([h.ravel() for h in hcs])
            ss = np.where(code == 4, 0, np.where(code <= 1, 1, -1)).astype(np.int8)
        else:
            code = ss = np.zeros(1, np.int8)
        rho, vel, p = self.gas.prim(u)
        c = jnp.sqrt(self.gas.gamma * p / rho)
        eigs = []
        for d in range(3):
            ud = vel[d]
            uf = 0.5 * (ud + jnp.roll(ud, -1, axis=d))
            cf = 0.5 * (c + jnp.roll(c, -1, axis=d))
            eigs.append(np.sign(np.asarray(jnp.stack([uf - cf, uf, uf + cf]))).astype(np.int8).reshape(3, -1))
        return code, ss, np.concatenate(eigs, axis=1)
