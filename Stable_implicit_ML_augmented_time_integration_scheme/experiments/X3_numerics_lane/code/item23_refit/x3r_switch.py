"""X3 items 3 + 2(b): the +x3r runner switch (OFF by default; imported by e31_run.run_entry ONLY when '+x3r' is in the
entry id).  One change: the weight set pe_pfloor -> pe_x3r (the constrained-Remez denominator, its polynomial-exact
numerators; built by x3_remez.py).  Everything downstream follows the set through the existing production path
(o1_gpu.install_set: W8 swap + heat-factor preconditioner rebuilt from the set's poles); nothing else is replaced.

select(opts, setname, starter) is the whole install: it refuses the combinations it cannot honour, verifies the set
(byte identity of the deployed json with the lane copy, the properties below) and returns the set name.
Pre-checks (pure numpy, < 1 s; the analog of the runner's per-set prechecks e31_run.py:2852 / 3010, which are
Hermite-starter checks and therefore do not apply: +x3r refuses the Hermite starters):
  (a) o1_gpu.taylor_checks pass (done again by install_set);
  (b) |P/E(iy)| <= 1 + 1e-12 on a dense y scan, poles in Re > 0;
  (c) cubic exactness through the PRODUCTION formulas (e8_formulas F8 / Lhs8 with W swapped, restored after):
      u' = lam u + N(t), u = t^J, J = 0..3, x in {0, -1, -10, -100, -1000}, exact history: the implied error of
      u_{n+1} (residual / dG/du) <= 1e-12 relative.
Pure python + numpy at import (no jax).
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SET = "pe_x3r"
LANE_COPY = os.path.join(HERE, "sets", SET + ".json")
INFO = {}


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def prechecks(d, FMl=None):
    import numpy as np
    out = {}
    E = np.array(d["E"], float)
    P = np.array(d["P"], float)
    y = np.concatenate([np.linspace(0, 60, 600001), np.logspace(np.log10(60), 8, 20001)])
    R = np.abs(np.polyval(P[::-1], 1j * y) / np.polyval(E[::-1], 1j * y))
    out["max_R_iy"] = float(np.max(R))
    out["min_pole_re"] = float(min(a for a, b in d["poles"]))
    assert np.all(np.isfinite(R)) and out["max_R_iy"] <= 1 + 1e-12 and out["min_pole_re"] > 0, out
    if FMl is not None:
        W = FMl.W
        keys = ("ECO", "PCO", "WNP1", "WN", "WNM1", "WD")
        old = {k: getattr(W, k) for k in keys}
        try:
            W.ECO, W.PCO = tuple(d["E"]), tuple(d["P"])
            W.WNP1, W.WN, W.WNM1, W.WD = tuple(d["Wnp1"]), tuple(d["Wn"]), tuple(d["Wnm1"]), tuple(d["Wd"])
            worst = 0.0
            for x in (0.0, -1.0, -10.0, -100.0, -1000.0):
                for J in range(4):
                    dt, t0 = 0.37, 0.6
                    lam = x / dt
                    L = (lambda v, lam=lam: lam * v)
                    u = lambda t, J=J: t ** J
                    du = lambda t, J=J: J * t ** (J - 1) if J else 0.0
                    d2u = lambda t, J=J: J * (J - 1) * t ** (J - 2) if J > 1 else 0.0
                    N = lambda t: du(t) - lam * u(t)
                    dN = lambda t: d2u(t) - lam * du(t)
                    un, um, u1 = u(t0), u(t0 - dt), u(t0 + dt)
                    F = FMl.F8(L, dt, un, N(t0), N(t0 - dt))
                    lhs = FMl.Lhs8(L, dt, u1, N(t0 + dt), dN(t0 + dt))
                    # residual -> solution error: G is affine in u_{n+1} for this linear problem; divide by dG/du
                    # (|G| itself carries Horner round-off ~ eps |x|^5 |c_5|, ~1e-11 relative at x = -1000)
                    dG = FMl.Lhs8(L, dt, u1 + 1.0, N(t0 + dt) - lam, dN(t0 + dt) - lam * lam) - lhs
                    worst = max(worst, abs(lhs - F) / abs(dG) / max(1.0, abs(u1)))
            out["cubic_exact_production_formulas"] = worst
            assert worst <= 1e-12, worst
        finally:
            for k, v in old.items():
                setattr(W, k, v)
    return out


def _formulas():
    """The production step formulas module (one copy in the tree: E8 code/e8_formulas.py; jax-free)."""
    import sys
    if "e8_formulas" not in sys.modules:
        e8c = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "E8_implicit_slope_first_march",
                           "code")
        if e8c not in sys.path:
            sys.path.append(e8c)                          # appended: never shadows a runner module
    import e8_formulas
    return e8_formulas


def select(opts, setname, starter, sets_dir=None):
    """Return 'pe_x3r' after the checks; refuse +x3r with +perun (two denominators) and with the Hermite starters
    (their numerators exist only for pe_pfloor / pe_run)."""
    assert "x3r" in opts, opts
    assert "perun" not in opts, ("+x3r and +perun are alternative denominators", opts)
    assert starter not in ("hermite", "herm2"), ("+x3r has no Hermite numerators", starter)
    assert sets_dir is not None
    dep = os.path.join(sets_dir, SET + ".json")
    assert os.path.exists(dep), ("pe_x3r.json not deployed to the sets directory", dep)
    assert _sha(dep) == _sha(LANE_COPY), "deployed pe_x3r.json differs from the X3 lane copy"
    d = json.load(open(dep))
    FMl = _formulas()
    INFO.update({"set": SET, "replaces": setname, "sha256": _sha(dep), "prechecks": prechecks(d, FMl),
                 "e8_formulas": FMl.__file__,
                 "switch_sha256": _sha(os.path.abspath(__file__))})
    return SET
