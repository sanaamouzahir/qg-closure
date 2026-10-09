"""E13 PART_E task E5 = digest U3: at-rest factor cost, E9 part C (19/61/159/288; heater+heat 293/297/287/300) vs E9
part E-a (19/60/171/235-240; 277/303/303/307), same operator, N = 256, CG tol 1e-3, cost = 3 + (n_CG + 1)(2.3 + heat).
(1) Operator identity: part C builds lac1d.Acoustic(Background(rho, 0, p, dx, kappa), heat); part E-a builds
    EulerLin(bg).pre = lac1d.Acoustic(Background(rho, 0*u, p, dx, kappa), heat) from a background WITH velocity u (dropped).
    Check S(e) identical bit for bit and the Jacobi diagonal identical.
(2) Reproduce both scripts' right-hand sides exactly (their rng streams: part C default_rng(0), one standard_normal((3, N))
    per (background, heat in none/sym/prod, N in 64/128/256, theta CFL); part E-a default_rng(3), one (3, 128) draw for
    its operator check, then one (3, N) per (background, heat, Mach, N, theta CFL)) and rerun BOTH codes on both sets of
    RHS: same RHS -> same count?
(3) RHS scatter: 200 random standard-normal RHS per cell (seeds 1000..1199): n_CG min / median / max, and the cost.
Writes results/E/e5_u3.json."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baseE"))
sys.path.insert(1, os.path.join(HERE, "..", "base"))
import euler_lin as EL  # noqa: E402
import lac1d as LA  # noqa: E402
import euler1d as EU  # noqa: E402

TCS = (1.0, 5.0, 20.0, 50.0)


def prof(kind, N, heat):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    if kind == "uniform":
        rho, p = np.ones(N), 0.6 * np.ones(N)
    else:
        T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
        p = 6e-4 * np.ones(N); rho = p / (EU.RGAS * T)
    kap = (lambda T: 0.216 * T ** 3) if heat else None
    return rho, p, dx, kap


def acC(kind, N, heat):                 # part C construction
    rho, p, dx, kap = prof(kind, N, heat)
    return LA.Acoustic(LA.Background(rho, 0 * rho, p, dx, kap), heat)


def acE(kind, N, heat, Ma):             # part E-a construction (background with velocity, pre drops it)
    rho, p, dx, kap = prof(kind, N, heat)
    cl = np.sqrt(EU.GAM * p / rho)
    bg = LA.Background(rho, Ma * cl.min() * np.ones(N), p, dx, kap)
    return EL.EulerLin(bg, heat).pre


def cost(n, heat):
    return 3.0 + (n + 1) * (2.3 + (1.0 if heat else 0.0))


def g_of(ac, tc):
    return tc * ac.bg.dx / float(np.sqrt(ac.bg.c2.max()))


# (2) the two scripts' rhs streams
rhsC = {}
rng = np.random.default_rng(0)
for kind in ("uniform", "heater"):
    for heat in (None, "sym", "prod"):
        for N in (64, 128, 256):
            for tc in TCS:
                rhsC[(kind, heat, N, tc)] = rng.standard_normal((3, N))
rhsE = {}
rng = np.random.default_rng(3)
rng.standard_normal((3, 128))
for kind in ("uniform", "heater"):
    for heat in ((None,) if kind == "uniform" else (None, "sym")):
        for Ma in (0.05, 0.3, 0.9):
            for N in (128, 256):
                for tc in TCS:
                    rhsE[(kind, heat, Ma, N, tc)] = rng.standard_normal((3, N))

out = {"doc": __doc__, "identity": [], "reproduce": [], "scatter": []}
N = 256
cells = (("uniform", None), ("heater", None), ("heater", "sym"))
for kind, heat in cells:
    for tc in TCS:
        a, b = acC(kind, N, heat), acE(kind, N, heat, 0.3)
        g = g_of(a, tc)
        assert g == g_of(b, tc)
        e = np.random.default_rng(5).standard_normal(N)
        out["identity"].append({"background": kind, "heat": heat, "tc": tc,
                                "S_maxdiff": float(np.max(np.abs(a.S(e, g) - b.S(e, g)))),
                                "diag_maxdiff": float(np.max(np.abs(a.Sdiag(g) - b.Sdiag(g))))})
        row = {"background": kind, "heat": heat or "none", "theta_CFL": tc}
        rC = rhsC[(kind, heat, N, tc)]
        _, iC = a.factor_solve(rC, g, tol=1e-3)
        _, iCb = b.factor_solve(rC, g, tol=1e-3)
        row["partC_rhs: C code n_CG"], row["partC_rhs: E code n_CG"] = iC["cg_its"], iCb["cg_its"]
        row["partC_rhs cost"] = cost(iC["cg_its"], heat)
        for Ma in (0.05, 0.3, 0.9):
            if kind == "uniform" or True:
                key = (kind, heat, Ma, N, tc)
                if key in rhsE:
                    rE = rhsE[key]
                    _, jE = b.factor_solve(rE, g, tol=1e-3)
                    _, jC = a.factor_solve(rE, g, tol=1e-3)
                    row["partE_rhs Ma%g: E code n_CG" % Ma], row["partE_rhs Ma%g: C code n_CG" % Ma] = jE["cg_its"], jC["cg_its"]
                    row["partE_rhs Ma%g cost" % Ma] = cost(jE["cg_its"], heat)
        out["reproduce"].append(row)
        ns = []
        for sd in range(1000, 1200):
            r = np.random.default_rng(sd).standard_normal((3, N))
            _, i = a.factor_solve(r, g, tol=1e-3)
            ns.append(i["cg_its"])
        ns = np.array(ns)
        out["scatter"].append({"background": kind, "heat": heat or "none", "theta_CFL": tc, "n_rhs": len(ns),
                               "n_CG_min": int(ns.min()), "n_CG_p5": float(np.percentile(ns, 5)),
                               "n_CG_median": float(np.median(ns)), "n_CG_p95": float(np.percentile(ns, 95)),
                               "n_CG_max": int(ns.max()), "cost_min": cost(ns.min(), heat),
                               "cost_median": cost(np.median(ns), heat), "cost_max": cost(ns.max(), heat)})
        print(json.dumps(row), json.dumps(out["scatter"][-1]), flush=True)
json.dump(out, open(os.path.join(HERE, "..", "..", "results", "E", "e5_u3.json"), "w"), indent=1, default=str)
