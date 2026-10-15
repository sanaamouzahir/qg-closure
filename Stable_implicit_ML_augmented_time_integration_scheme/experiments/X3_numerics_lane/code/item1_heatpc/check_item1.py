"""X3 item 1 laptop checks (numpy twin; JAX does not run on this laptop, spec 0.7).

  python check_item1.py u2  [--grid N]      twin correctness: S4 / diag / kappa vs the PRODUCTION source (e6_core
                                            _poly_B, ScalarAny.Lk / kappa_faces / diagK, jacobi_diag extracted by ast and
                                            executed with numpy), transfer adjointness, V-cycle symmetry
  python check_item1.py spd [--grid 32]     V-cycle SPD (real shifts): symmetry + extreme eigenvalues by Lanczos (eigsh)
  python check_item1.py u1  [--grid N] [--Ms ...] [--methods ...]
                                            CG iterations / operator applications / wall vs M for every shift, Jacobi vs
                                            MG vs Cheb vs FFT, random and realistic right sides; MG-vs-Jacobi solution
                                            agreement.  Writes out/u1_<grid>.json (appended per row) + prints rows.
State: the real strong-heater state H1_128 (E35 cost_step_count_run_stats/states/H1_128, t = 1.1000020 = E31 t0);
--grid < 128 restricts the CONSERVED variables by 2^3 block means (stated in the output).  float64.
"""
import argparse
import ast
import json
import math
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x3_heatpc as X  # noqa: E402

EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E6C = os.path.join(EXP, "E8_implicit_slope_first_march", "code", "e6_core.py")
SDIR = os.path.join(EXP, "E35_robustness_cost_arms", "data", "exp", "cost_step_count_run_stats", "states", "H1_128")
OUT = os.path.join(HERE, "out")
H_RK3 = 2.802058165838502e-06            # E31 entries OURS|H1_128|x*: row h_unit (= state.json h_RK3)
POLES = {"r4.157": complex(4.157020644472195, 0.0), "p1.113+5.139i": complex(1.112756461670451, 5.139273716300031),
         "p3.450+2.505i": complex(3.449532353441982, 2.5053971978458396)}       # pe_pfloor (one per conjugate pair)
GAMMA_SPLIT = 1.0 - 1.0 / math.sqrt(2.0)
TAU = 1e-3
TAU_SPLIT = 1e-10
MAXIT = 3000                              # e6_core INNER_MAXIT


# ----------------------------------------------------------------------------------------------- production source
def _prod_funcs():
    """Production e6_core functions, extracted from the source text by ast and executed with numpy as jnp."""
    src = open(E6C, encoding="utf-8").read()
    tree = ast.parse(src)
    mod = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScalarAny"][0]
    init = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"][0]
    nested = {n.name: n for n in init.body if isinstance(n, ast.FunctionDef)}
    return src, mod, nested


def prod_namespace(dx, kap, clamp, g, R):
    src, mod, nested = _prod_funcs()
    ns = {"jnp": np, "np": np, "dx": list(dx), "kap": kap, "clamp": clamp, "g": g, "R": R}
    for nm in ("temperature", "face_T", "grad4", "kappa_faces", "Lk", "diagK"):
        exec(compile(ast.Module(body=[nested[nm]], type_ignores=[]), E6C, "exec"), ns)
    for nm in ("_poly_B", "jacobi_diag"):
        exec(compile(ast.Module(body=[mod[nm]], type_ignores=[]), E6C, "exec"), ns)
    return ns


# ----------------------------------------------------------------------------------------------- state
def load_state(grid):
    case = json.load(open(os.path.join(SDIR, "setup", "case.json")))
    mp = case["material_properties"]
    g = float(mp["equation_of_state"]["specific_heat_ratio"])
    R = float(mp["equation_of_state"]["specific_gas_constant"])
    ksrc = mp["transport"]["thermal_conductivity"]["value"]
    assert ksrc == "lambda T: 0.216 * T**3", ksrc
    kap = eval(ksrc, {"np": np})
    u = np.load(os.path.join(SDIR, "output", "state.npy"))
    assert u.shape == (5, 128, 128, 128) and u.dtype == np.float64
    n = 128
    while n > grid:
        u = u.reshape(5, n // 2, 2, n // 2, 2, n // 2, 2).mean(axis=(2, 4, 6))
        n //= 2
    L = [float(case["domain"][a]["range"][1]) - float(case["domain"][a]["range"][0]) for a in "xyz"]
    dx = tuple(L[a] / n for a in range(3))
    clamp = float(np.finfo(np.float64).eps)          # e6_core fallback (jaxfluids precision eps = float64 eps)
    ns = prod_namespace(dx, kap, clamp, g, R)
    T = ns["temperature"](u)
    kf = tuple(ns["kappa_faces"](T))
    cv = R / (g - 1.0)
    D = u[0] * cv
    info = {"grid": n, "restricted_from_128": n != 128, "dx": dx, "gamma": g, "R": R, "kappa": ksrc,
            "T_min": float(T.min()), "T_max": float(T.max()), "kf_min": float(min(k.min() for k in kf)),
            "kf_max": float(max(k.max() for k in kf)), "D_min": float(D.min()), "D_max": float(D.max())}
    info["kappa_contrast"] = info["kf_max"] / info["kf_min"]
    return u, T, kf, D, dx, ns, info


def shifts():
    out = []
    for nm, p in POLES.items():
        c1 = -1.0 / p
        out.append((nm, 1.0, c1.real if p.imag == 0.0 else c1, 1.0, TAU))
    out.append(("pred2/3", 1.0, -2.0 / 3.0, 1.0, TAU))
    out.append(("splitgamma", 1.0, -GAMMA_SPLIT, 0.5, TAU_SPLIT))   # hc = dt/2 (Strang half step, upper bound)
    return out


def nrm(a):
    return math.sqrt(float(np.real(np.vdot(a, a))))


def bil(a, b):
    return complex(np.sum(a * b))


# ----------------------------------------------------------------------------------------------- U2
def run_u2(grid):
    u, T, kf, D, dx, ns, info = load_state(grid)
    rng = np.random.default_rng(1)
    out = {"state": info}
    y = rng.standard_normal(D.shape)
    yc = y + 1j * rng.standard_normal(D.shape)
    dt = 1000 * H_RK3
    rows = []
    for nm, c0, c1, hf, _ in shifts():
        c = np.asarray([c0, c1])
        for lab, v in (("real", y), ("complex", yc)) if isinstance(c1, complex) else (("real", y),):
            prod = ns["_poly_B"](lambda Pm, w: ns["Lk"](Pm[0], w), (kf, D), c, dt * hf, D * v)
            twin = X.S4_np(kf, D, dx, c0, c1 * dt * hf, v)
            rows.append({"shift": nm, "vec": lab, "S4_twin_vs_poly_B_rel": nrm(twin - prod) / nrm(prod)})
        er = types.SimpleNamespace(dK=ns["diagK"](kf), D=D)
        jd = ns["jacobi_diag"](er, c, dt * hf)
        jt = X.jacobi_diag_np(kf, D, dx, c0, c1 * dt * hf)
        rows[-1]["jacobi_diag_twin_rel"] = nrm(jt - jd) / nrm(jd)
    out["operator_twin"] = rows
    out["K4_twin_vs_Lk_rel"] = nrm(X.K4(np, kf, dx, y) - ns["Lk"](kf, y)) / nrm(ns["Lk"](kf, y))
    out["K4diag_twin_vs_diagK_rel"] = nrm(X.K4diag(np, kf, dx) - ns["diagK"](kf)) / nrm(ns["diagK"](kf))
    x2 = rng.standard_normal(D.shape)
    out["K4_asymmetry_rel"] = abs(np.sum(x2 * X.K4(np, kf, dx, y)) - np.sum(y * X.K4(np, kf, dx, x2))) / \
        abs(np.sum(x2 * X.K4(np, kf, dx, y)))
    out["K2_asymmetry_rel"] = abs(np.sum(x2 * X.K2(np, kf, dx, y)) - np.sum(y * X.K2(np, kf, dx, x2))) / \
        abs(np.sum(x2 * X.K2(np, kf, dx, y)))
    cgrid = rng.standard_normal(tuple(m // 2 for m in D.shape))
    lhs = np.sum(X.restrict(np, y) * cgrid)
    rhs = np.sum(y * X.prolong(np, cgrid)) / 8.0
    out["R_eq_PT_over_8_rel"] = abs(lhs - rhs) / abs(lhs)
    out["P_const_exact"] = nrm(X.prolong(np, np.ones_like(cgrid)) - 1.0)
    out["R_const_exact"] = nrm(X.restrict(np, np.ones_like(y)) - 1.0)
    sym = []
    for nm, c0, c1, hf, _ in shifts():
        for fop in ("S2", "S4"):
            M, levs, st = X.mg_vcycle_np(kf, D, dx, c0, c1 * dt * hf, fine_op=fop)
            a, b = (yc, x2 + 1j * y) if isinstance(c1, complex) else (y, x2)
            l, r = bil(a, M(b)), bil(M(a), b)
            sym.append({"shift": nm, "fine_op": fop, "levels": len(levs), "sym_rel": abs(l - r) / abs(l)})
    out["vcycle_symmetry"] = sym
    return out


# ----------------------------------------------------------------------------------------------- SPD
def run_spd(grid):
    """Real shifts: grid <= 16 -> the V-cycle as a dense matrix (N <= 4096): ||M - M^T|| / ||M|| and the full
    spectrum (eigvalsh of the symmetric part + min real part of eig(M)); grid > 16 -> Lanczos (eigsh) for lam_max(M) and
    lam_min(M) via lam_max(sigma I - M), sigma = 1.01 lam_max, plus 20 random quadratic forms.  MG_NC is set to grid/4
    for grid <= 16 so that the hierarchy has 3 levels (8 -> 4 coarsening would give 2)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    u, T, kf, D, dx, ns, info = load_state(grid)
    N = D.size
    rows = []
    rng = np.random.default_rng(2)
    nc = max(2, grid // 4) if grid <= 16 else None
    for M_ in (10, 450, 2600):
        dt = M_ * H_RK3
        for nm, c0, c1, hf, _ in shifts():
            if isinstance(c1, complex):
                continue
            for fop in ("S2", "S4"):
                Mv, levs, st = X.mg_vcycle_np(kf, D, dx, c0, c1 * dt * hf, fine_op=fop, nc=nc)
                row = {"M": M_, "shift": nm, "fine_op": fop, "levels": len(levs), "grid": grid}
                if grid <= 16:
                    A = np.stack([Mv(e.reshape(D.shape)).reshape(-1) for e in np.eye(N)], axis=1)
                    row["sym_rel"] = float(np.linalg.norm(A - A.T) / np.linalg.norm(A))
                    ev = np.linalg.eigvalsh(0.5 * (A + A.T))
                    row["lam_min"], row["lam_max"] = float(ev[0]), float(ev[-1])
                    row["min_re_eig_M"] = float(np.min(np.linalg.eigvals(A).real))
                else:
                    op = LinearOperator((N, N), matvec=lambda v: Mv(v.reshape(D.shape)).reshape(-1), dtype=np.float64)
                    lmax = float(eigsh(op, k=1, which="LA", return_eigenvectors=False, tol=1e-8, ncv=40)[0])
                    sig = 1.01 * lmax
                    op2 = LinearOperator((N, N), matvec=lambda v: sig * v - Mv(v.reshape(D.shape)).reshape(-1),
                                         dtype=np.float64)
                    l2 = float(eigsh(op2, k=1, which="LA", return_eigenvectors=False, tol=1e-8, ncv=40)[0])
                    row["lam_max"], row["lam_min"] = lmax, sig - l2
                    a, b = rng.standard_normal(D.shape), rng.standard_normal(D.shape)
                    row["sym_rel"] = float(abs(np.sum(a * Mv(b)) - np.sum(b * Mv(a))) / abs(np.sum(a * Mv(b))))
                    qf = [float(np.sum(v * Mv(v))) for v in (rng.standard_normal(D.shape) for _ in range(20))]
                    row["min_quadform"] = min(q for q in qf if np.isfinite(q))
                row["SPD"] = bool(np.isfinite(row["lam_min"]) and row["lam_min"] > 0.0 and row["sym_rel"] <= 1e-12)
                rows.append(row)
                print(json.dumps(row), flush=True)
    return {"state": info, "rows": rows}


# ----------------------------------------------------------------------------------------------- U1
def solve(method, kf, D, dx, c0, c1dt, b, tol):
    S = lambda y: X.S4_np(kf, D, dx, c0, c1dt, y)          # noqa: E731
    dS = X.jacobi_diag_np(kf, D, dx, c0, c1dt)
    t0 = time.perf_counter()
    extra = {}
    if method == "jacobi":
        M = lambda r: r / dS                                 # noqa: E731
        cost_M = 0.0
    elif method.startswith("mg"):
        fop = "S4" if method.endswith("S4") else "S2"
        coarse = "exact" if "exact" in method else "jacobi"
        avg = "harm" if "harm" in method else "arith"
        M, levs, st = X.mg_vcycle_np(kf, D, dx, c0, c1dt, fine_op=fop, coarse=coarse, avg=avg)
        cost_M = X.vcycle_cost(len(levs), coarse=coarse)
        extra["levels"] = len(levs)
    elif method in ("cheb", "chebpow"):
        if method == "chebpow":
            hi = X.cheb_hi(np, S, dS, D.shape, np.result_type(D.dtype, type(c1dt)))
            extra["cheb_setup_S"] = X.CHEB_POWER_ITS
        else:
            hi = X.cheb_hi_gershgorin(np, kf, D, dx, c0, c1dt, dS)
            extra["cheb_setup_S"] = 0
        lo = hi / X.CHEB_LO_DIV
        M = lambda r: X.cheb_apply(np, S, dS, r, lo, hi)     # noqa: E731
        cost_M = float(X.CHEB_DEG)
        extra.update(cheb_lo=complex(lo).real, cheb_hi=complex(hi).real)
    elif method == "fft":
        M = X.fft_pc_np(kf, D, dx, c0, c1dt, dS)
        cost_M = 0.0
    else:
        raise ValueError(method)
    tsetup = time.perf_counter() - t0
    y, its, rel, nM = X.pcg_np(S, M, b, np.zeros_like(b), tol, MAXIT)
    wall = time.perf_counter() - t0
    # true residual (independent of the recursion)
    true_rel = nrm(b - S(y)) / nrm(b)
    return y, dict(extra, its=int(its), rel=float(rel), true_rel=float(true_rel), n_M=int(nM),
                   S_apps=int(its) + 1, op_equiv=float(int(its) + 1 + nM * cost_M + extra.get("cheb_setup_S", 0)),
                   cost_M_in_S_units=cost_M, wall_s=wall, setup_s=tsetup,
                   converged=bool(np.isfinite(rel) and rel <= tol))


def run_u1(grid, Ms, methods, rhs_kinds, tag="", shift_sel=None):
    u, T, kf, D, dx, ns, info = load_state(grid)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "u1_%d%s.json" % (grid, tag))
    res = {"state": info, "H_RK3": H_RK3, "tau": TAU, "tau_split": TAU_SPLIT, "constants": X.constants(),
           "x3_heatpc_sha256": X.sha_self(), "rows": []}
    rng = np.random.default_rng(3)
    # unit walls: one S4 application vs one V-cycle (real shift, M = 1000)
    c1dt = -1.0 / POLES["r4.157"].real * 1000 * H_RK3
    yv = rng.standard_normal(D.shape)
    t0 = time.perf_counter()
    for _ in range(3):
        X.S4_np(kf, D, dx, 1.0, c1dt, yv)
    tS = (time.perf_counter() - t0) / 3
    Mv, levs, st = X.mg_vcycle_np(kf, D, dx, 1.0, c1dt)
    t0 = time.perf_counter()
    for _ in range(3):
        Mv(yv)
    tV = (time.perf_counter() - t0) / 3
    res["unit_wall"] = {"S4_apply_s": tS, "vcycle_s": tV, "vcycle_over_S4": tV / tS,
                        "vcycle_cost_model_S_units": X.vcycle_cost(len(levs))}
    print(json.dumps(res["unit_wall"]), flush=True)
    H = ns["Lk"](kf, T)                                     # realistic right side: the heat term of the state
    bR = rng.standard_normal(D.shape)
    for M_ in Ms:
        dt = M_ * H_RK3
        for nm, c0, c1, hf, tol in shifts():
            if shift_sel and nm not in shift_sel:
                continue
            cplx = isinstance(c1, complex)
            for rk in rhs_kinds:
                b = (bR if rk == "random" else H).astype(np.complex128 if cplx else np.float64)
                sols = {}
                for m in methods:
                    if m.startswith("cheb") and cplx and X.CHEB_COMPLEX == "jacobi":
                        res["rows"].append(dict(M=M_, shift=nm, rhs=rk, method=m, skipped="complex factor: Jacobi kept "
                                                "(CHEB_COMPLEX; real-interval Chebyshev unsound, 32^3 runs hit maxit)"))
                        continue
                    y, r = solve(m, kf, D, dx, c0, c1 * dt * hf, b, tol)
                    sols[m] = y
                    row = dict(r, M=M_, shift=nm, rhs=rk, method=m, tol=tol, z_max=None)
                    if "jacobi" in sols and m != "jacobi":
                        row["rel_diff_vs_jacobi"] = nrm(y - sols["jacobi"]) / nrm(sols["jacobi"])
                    res["rows"].append(row)
                    print(json.dumps({k: row[k] for k in ("M", "shift", "rhs", "method", "its", "op_equiv", "wall_s",
                                                          "converged", "true_rel") + (("rel_diff_vs_jacobi",)
                                                          if "rel_diff_vs_jacobi" in row else ())}), flush=True)
                    with open(path + ".tmp", "w") as fh:
                        json.dump(res, fh, default=str)
                    os.replace(path + ".tmp", path)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("u2", "spd", "u1"))
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--Ms", type=int, nargs="+", default=[10, 50, 450, 1000, 2600])
    ap.add_argument("--methods", nargs="+", default=["jacobi", "mg", "mgS4", "cheb", "fft"])
    ap.add_argument("--rhs", nargs="+", default=["random", "heat"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--shifts", nargs="+", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.part == "u2":
        g = a.grid or 128
        r = run_u2(g)
        json.dump(r, open(os.path.join(OUT, "u2_%d.json" % g), "w"), indent=1, default=str)
        print(json.dumps(r, indent=1, default=str))
    elif a.part == "spd":
        g = a.grid or 16
        r = run_spd(g)
        json.dump(r, open(os.path.join(OUT, "spd_%d.json" % g), "w"), indent=1, default=str)
    else:
        run_u1(a.grid or 128, a.Ms, a.methods, a.rhs, a.tag, a.shifts)


if __name__ == "__main__":
    main()
