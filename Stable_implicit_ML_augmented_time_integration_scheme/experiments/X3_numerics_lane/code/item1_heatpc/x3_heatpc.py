"""X3 item 1 (spec X3_spec_v1 section 2): heat-factor preconditioners with Delta-t-independent iteration counts.

Operator (production, e6_core.Kernels.cg, picard = frozen-kappa EnergyRow, T-form unknown y):
    S y = _poly_B(K, Pm, c, dt, D y) = c0 D y + c1 dt K4 y,     K4 y = Lk(kf, y) = sum_a dm_a(kf_a G4_a y) / dx_a
    G4 = (y_{i-1} - 27 y_i + 27 y_{i+1} - y_{i+2}) / (24 dx),  dm_a = backward difference,  Pm = (kf, D),
    c = (1, -1/p) per pole p (real: CG; complex: COCG, bilinear products).  K4 is NOT symmetric for variable kf
    (measured 3e-3 relative on random e-fold kf; check_item1.py U2); S2 below is symmetric for any kf.
NB (deviation from the spec's printed formula, declared in DONE): the spec writes the level operator as
c0 D y + c1 dt sum dm(kappa dp(D y)); the code (_poly_B with w = D y, then K(acc / D)) applies K to y, not to D y.
The level operators here follow the CODE: A_l y = c0 D_l y + c1 dt K2_l y.

Arms (entry tokens; OFF by default; this module is imported only when a token is present):
  +mgpc    geometric multigrid V-cycle preconditioner inside the SAME CG / COCG (stop rule, tau, maxit, Richardson,
           factor order, partial fractions unchanged).  Hierarchy N, N/2, ..., MG_NC; coarse operators re-discretised
           2nd-order 7-point flux form K2 (same y unknown and scaling); D_l = 8-cell mean, coarse face kappa = mean of
           the 4 fine faces on the coarse face (MG_FACE_AVG 'arith' | 'harm'); trilinear P = 8 R^T, full weighting R
           (27-point, periodic); damped Jacobi MG_OMEGA, MG_NU pre = post sweeps; coarsest MG_COARSE_SWEEPS damped-Jacobi
           sweeps (fixed count) or the dense exact inverse (MG_COARSE = 'exact', diagnostic option).
           MG_FINE_OP: the operator the finest-level smoother/residual uses: 'S4' (the true factor operator, spec
           wording; the V-cycle is then NOT exactly symmetric because K4 is not) or 'S2' (the symmetric surrogate on
           every level: the V-cycle is a fixed (complex-)symmetric linear map, as CG/COCG theory requires).
  +chebpc  Chebyshev-Jacobi polynomial preconditioner of fixed degree CHEB_DEG on dS^-1 S over [hi/CHEB_LO_DIV, hi],
           hi = CHEB_HI_SAFETY x (CHEB_POWER_ITS power iterations of dS^-1 S from a fixed deterministic start vector).
           Recursion = Saad Alg. 12.1 (the form of e6_core Kernels.cheb, which itself cannot be reused: it has no
           Jacobi scaling and acts on B w, not S y).  Cuts CG iterations ~CHEB_DEG x, NOT operator applications.
           Complex factors: CHEB_COMPLEX ('jacobi' keeps production Jacobi on complex pairs; 'cheb' applies it).
  +mgpcp   the SBDF2 predictor's inner Jacobi-CG of (I - 2/3 dt L_kappa) (e8_step.pred_exactL_pc) -> MG-PCG.
  Split comparator (E31 DH runner, SPL|<case>|x<M>|mgpc / |chebpc): e19_gpu.make_cond_nl's kp.cg -> MG-/Cheb-PCG
           (tolerance 1e-10 and everything else unchanged).
Backend-generic core: every array function takes the array module xp (numpy twin / jax.numpy), so the laptop twin and
the GPU kernel run the same arithmetic.  float64 (complex128); no clipping.  Pure python at import (no jax import).
"""
import hashlib
import math
import os

# ------------------------------------------------------------------------------------------------- named constants
MG_OMEGA = 0.8              # damped-Jacobi weight (spec 2.1)
MG_NU = 2                   # pre = post smoothing sweeps (spec 2.1)
MG_NC = 8                   # coarsest grid size (spec 2.1: 128^3 -> 5 levels, 64^3 -> 4)
MG_COARSE = "jacobi"        # 'jacobi' (spec: MG_COARSE_SWEEPS sweeps) | 'exact' (dense inverse; diagnostic)
MG_COARSE_SWEEPS = 20       # spec 2.1
MG_FACE_AVG = "arith"       # 'arith' (spec default) | 'harm' (logged fallback)
MG_FINE_OP = "S2"           # 'S2' (symmetric V-cycle; default after U2, see DONE) | 'S4' (spec wording)
CHEB_DEG = 4                # spec 2.1
CHEB_BOUND = "gershgorin"   # 'gershgorin' (guaranteed upper bound, no matvecs) | 'power' (spec wording; measured
                            # unreliable: 10 its from a fixed start give 1.24 vs 2.06 converged at M = 2600, see DONE)
CHEB_POWER_ITS = 10         # spec 2.1 (CHEB_BOUND = 'power')
CHEB_HI_SAFETY = 1.05       # spec 2.1 (CHEB_BOUND = 'power')
CHEB_LO_DIV = 30.0          # spec 2.1 (lambda_lo = lambda_hi / 30)
CHEB_COMPLEX = "jacobi"     # decided by check_item1.py U1 (see DONE)
ARMS = ("mgpc", "chebpc", "mgpcp", "pslog")
EXCLUSIVE = ("mgpc", "chebpc", "fftpc")
# '+pslog' (Sanaa 2026-10-15, "record CG iterations and operator applications per step"): the production Jacobi
# preconditioner UNCHANGED, only the per-step operator-count record below is installed (the Jacobi comparison arm of the
# +mgpc / +chebpc cells, and SPL|<case>|x<M>|pslog for the split).  Every X3 arm writes the same per-step record.


def constants():
    return {k: v for k, v in globals().items() if k.startswith(("MG_", "CHEB_"))}


def sha_self():
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ------------------------------------------------------------------------------------------------- operators
def K4(xp, kf, dx, y):
    """Independent rewrite of e6_core ScalarAny.Lk (frozen kappa, 4th-order face gradient, FV flux difference)."""
    acc = 0.0
    for a in range(3):
        g = (xp.roll(y, 1, a) - 27.0 * y + 27.0 * xp.roll(y, -1, a) - xp.roll(y, -2, a)) / (24.0 * dx[a])
        fl = kf[a] * g
        acc = acc + (fl - xp.roll(fl, 1, a)) / dx[a]
    return acc


def K4diag(xp, kf, dx):
    """diag(K4) = -(27/24) sum_a (kf_a(i+1/2) + kf_a(i-1/2)) / dx_a^2 (= e6_core diagK)."""
    acc = 0.0
    for a in range(3):
        acc = acc + (kf[a] + xp.roll(kf[a], 1, a)) / dx[a] ** 2
    return -(27.0 / 24.0) * acc


def K2(xp, kf, dx, y):
    """Compact 2nd-order flux form sum_a dm_a(kf_a dp_a y) / dx_a^2 (symmetric for any kf)."""
    acc = 0.0
    for a in range(3):
        fl = kf[a] * (xp.roll(y, -1, a) - y) / dx[a]
        acc = acc + (fl - xp.roll(fl, 1, a)) / dx[a]
    return acc


def K2diag(xp, kf, dx):
    acc = 0.0
    for a in range(3):
        acc = acc - (kf[a] + xp.roll(kf[a], 1, a)) / dx[a] ** 2
    return acc


def S4_np(kf, D, dx, c0, c1dt, y):
    """Numpy twin of the production factor operator (independent of _poly_B; compared to it in U2)."""
    import numpy as np
    return c0 * D * y + c1dt * K4(np, kf, dx, y)


def jacobi_diag_np(kf, D, dx, c0, c1dt):
    """Twin of e6_core.jacobi_diag for a degree-1 factor: c0 D + c1 dt diagK."""
    import numpy as np
    return c0 * D + c1dt * K4diag(np, kf, dx)


# ------------------------------------------------------------------------------------------------- transfers
def _sl(a, start):
    s = [slice(None)] * 3
    s[a] = slice(start, None, 2)
    return tuple(s)


def restrict1(xp, f, a):
    """Per-axis cell-centred full weighting (1, 3, 3, 1)/8 (= P1^T / 2); 3D product = 27-point, R = P^T / 8."""
    fe, fo = f[_sl(a, 0)], f[_sl(a, 1)]
    return (3.0 * (fe + fo) + xp.roll(fo, 1, a) + xp.roll(fe, -1, a)) / 8.0


def prolong1(xp, c, a):
    """Per-axis cell-centred linear interpolation: fine 2I = (3 c_I + c_{I-1})/4, fine 2I+1 = (3 c_I + c_{I+1})/4."""
    e = 0.75 * c + 0.25 * xp.roll(c, 1, a)
    o = 0.75 * c + 0.25 * xp.roll(c, -1, a)
    sh = list(c.shape)
    sh[a] = 2 * sh[a]
    return xp.stack([e, o], axis=a + 1).reshape(sh)


def restrict(xp, f):
    for a in range(3):
        f = restrict1(xp, f, a)
    return f


def prolong(xp, c):
    for a in range(3):
        c = prolong1(xp, c, a)
    return c


def coarsen_cell(xp, D):
    n = D.shape
    return D.reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).mean(axis=(1, 3, 5))


def coarsen_face(xp, k, a, avg):
    """Coarse face I+1/2 (axis a) = fine face 2I+1 (axis a); combine the 2x2 transverse fine faces on it."""
    k = k[_sl(a, 1)]
    for b in range(3):
        if b != a:
            k0, k1 = k[_sl(b, 0)], k[_sl(b, 1)]
            k = 0.5 * (k0 + k1) if avg == "arith" else 2.0 * k0 * k1 / (k0 + k1)
    return k


# ------------------------------------------------------------------------------------------------- multigrid
def build_levels(xp, kf, D, dx, nc=None, avg=None):
    nc = MG_NC if nc is None else nc
    avg = MG_FACE_AVG if avg is None else avg
    assert avg in ("arith", "harm"), avg
    n = tuple(D.shape)
    assert len(n) == 3 and n[0] == n[1] == n[2], ("x3 MG: cubic periodic grid required", n)
    m = n[0]
    while m > nc:
        assert m % 2 == 0, ("x3 MG: N must halve down to MG_NC", n, nc)
        m //= 2
    assert m == nc, ("x3 MG: N / 2^k must equal MG_NC", n, nc)
    levs = [{"kf": tuple(kf), "D": D, "dx": tuple(float(d) for d in dx)}]
    while levs[-1]["D"].shape[0] > nc:
        L = levs[-1]
        levs.append({"kf": tuple(coarsen_face(xp, L["kf"][a], a, avg) for a in range(3)),
                     "D": coarsen_cell(xp, L["D"]), "dx": tuple(2.0 * d for d in L["dx"])})
    return levs


def A2(xp, L, c0, c1dt, y):
    return c0 * L["D"] * y + c1dt * K2(xp, L["kf"], L["dx"], y)


def A2diag(xp, L, c0, c1dt):
    return c0 * L["D"] + c1dt * K2diag(xp, L["kf"], L["dx"])


def coarse_exact_inverse(xp, L, c0, c1dt):
    n = L["D"].shape
    N = n[0] * n[1] * n[2]
    eye = xp.eye(N)
    cols = [A2(xp, L, c0, c1dt, eye[j].reshape(n)).reshape(N) for j in range(N)]
    return xp.linalg.inv(xp.stack(cols, axis=1))


def mg_setup(xp, levs, c0, c1dt, fine_S=None, fine_diag=None, fine_op=None, coarse=None):
    """Per-shift V-cycle data.  fine_S / fine_diag: the true factor operator and its Jacobi diagonal (used on level 0
    when fine_op == 'S4')."""
    fine_op = MG_FINE_OP if fine_op is None else fine_op
    coarse = MG_COARSE if coarse is None else coarse
    assert fine_op in ("S2", "S4") and coarse in ("jacobi", "exact"), (fine_op, coarse)
    ops = [(lambda y, L=L: A2(xp, L, c0, c1dt, y)) for L in levs]
    diags = [A2diag(xp, L, c0, c1dt) for L in levs]
    if fine_op == "S4":
        assert fine_S is not None and fine_diag is not None
        ops[0], diags[0] = fine_S, fine_diag
    st = {"ops": ops, "diag": diags, "coarse": coarse, "fine_op": fine_op}
    if coarse == "exact":
        st["Ainv"] = coarse_exact_inverse(xp, levs[-1], c0, c1dt)
    return st


def vcycle(xp, st, r, l=0, omega=None, nu=None, sweeps=None):
    """One V-cycle for A_l x = r from x = 0.  Linear in r, no inner products, no data-dependent branch: a FIXED
    preconditioner.  Pre-smoothing nu damped-Jacobi sweeps (the first from x = 0), coarse correction, post-smoothing
    nu sweeps (identical), so with symmetric level operators the map is (complex-)symmetric."""
    omega = MG_OMEGA if omega is None else omega
    nu = MG_NU if nu is None else nu
    sweeps = MG_COARSE_SWEEPS if sweeps is None else sweeps
    A, d = st["ops"][l], st["diag"][l]
    if l == len(st["ops"]) - 1:
        if st["coarse"] == "exact":
            return (st["Ainv"] @ r.reshape(-1)).reshape(r.shape)
        x = omega * r / d
        for _ in range(sweeps - 1):
            x = x + omega * (r - A(x)) / d
        return x
    x = omega * r / d
    for _ in range(nu - 1):
        x = x + omega * (r - A(x)) / d
    x = x + prolong(xp, vcycle(xp, st, restrict(xp, r - A(x)), l + 1, omega, nu, sweeps))
    for _ in range(nu):
        x = x + omega * (r - A(x)) / d
    return x


def vcycle_cost(nlev, nu=None, sweeps=None, coarse=None):
    """Operator applications per V-cycle in fine-level units (level l costs 8^-l): level < last: (nu - 1) pre +
    1 residual + nu post; last: sweeps - 1 (Jacobi) or 0 (exact)."""
    nu = MG_NU if nu is None else nu
    sweeps = MG_COARSE_SWEEPS if sweeps is None else sweeps
    coarse = MG_COARSE if coarse is None else coarse
    c = sum((2 * nu) / 8.0 ** l for l in range(nlev - 1))
    return c + ((sweeps - 1) if coarse == "jacobi" else 0) / 8.0 ** (nlev - 1)


# ------------------------------------------------------------------------------------------------- per-step counts
# Sanaa 2026-10-15: "record CG iterations and operator applications per step".  Pure-python bookkeeping of integers the
# kernels already return (its) and of the FIXED structure of each preconditioner; no array is read, written or
# synchronised by it, so the numerics cannot change (bit-identity logging on / off: x3_check_perstep.py, PERSTEP_LOGGING_OK).
# Exact counts per (CO)CG solve with its iterations (e6_core Kernels.cg, and pcg() below, same loop):
#   heat-operator applications by the CG itself  S_cg = its + 1   (initial residual b - S y0, one S p per iteration;
#                                                                  S = _poly_B of a degree-1 factor = ONE Lk call)
#   preconditioner applications                  pc_apps = its + 1 (M r0 before the loop, one M r per iteration)
# Cost of ONE preconditioner application:
#   jacobi  r / dS (pointwise)                    0 operator applications
#   cheb    cheb_apply                            CHEB_DEG applications of the fine S (the production _poly_B)
#   mg      vcycle                                vcycle_level_apps(nlev) level-operator applications per level; in
#                                                 fine-matvec equivalents sum_l n_l / 8^l (grid-point ratio; the level
#                                                 operator A2 is the 7-point flux form, S4 the 13-point one, so this
#                                                 weighting counts points, not stencil width: the per-level integers
#                                                 are recorded so any other weighting can be applied).  Restriction /
#                                                 prolongation (one each per level transition) are NOT operator
#                                                 applications and are not counted.  1/8^l is exact in binary floating
#                                                 point, so the fine-eq sums are exact.
# Verified by an INDEPENDENT count (L008): x3_check_perstep.py wraps e6_core._poly_B and x3_heatpc.A2 with a
# jax.debug.callback counter (runtime count of every execution inside the jitted while loops) and compares it with
# these formulas on real solves and on one full runner step (results in PERSTEP_LOGGING_OK).
PERSTEP = {"on": True}      # production: always on.  False only in x3_check_perstep.py (the logging-off identity run)
STEP = {"active": False}    # the current step's buffers (reset at every run_one_step; warm-up steps are discarded)
SPLIT = {"subs": []}        # the split comparator's substep records since the last split_take()


def vcycle_level_apps(nlev, nu=None, sweeps=None, coarse=None):
    """Exact level-operator applications of ONE vcycle() call per level (0 = fine).  Level < last: (nu - 1) pre-sweeps
    with a residual (the first pre-sweep starts from x = 0: omega r / d, no operator) + 1 residual for the restriction
    + nu post-sweeps = 2 nu.  Last level: sweeps - 1 (damped Jacobi from x = 0) or 0 ('exact').  Same count as
    vcycle_cost (which sums these with weight 8^-l); verified against a wrapped A2 counter in x3_check_perstep.py."""
    nu = MG_NU if nu is None else nu
    sweeps = MG_COARSE_SWEEPS if sweeps is None else sweeps
    coarse = MG_COARSE if coarse is None else coarse
    return [2 * nu] * (nlev - 1) + [(sweeps - 1) if coarse == "jacobi" else 0]


def mg_nlev(n):
    m, k = int(n), 1
    while m > MG_NC:
        m //= 2
        k += 1
    return k


def solve_counts(its, pc, n=None):
    """Exact per-solve counts (formulas in the block comment above).  n = grid size (mg only)."""
    its = int(its)
    napp = its + 1
    d = {"its": its, "pc": pc, "S_cg": napp, "pc_apps": napp, "S_pc": 0, "mg_level_apps": None, "pc_fine_eq": 0.0}
    if pc == "cheb":
        d["S_pc"] = CHEB_DEG * napp
        d["pc_fine_eq"] = float(d["S_pc"])
    elif pc == "mg":
        lv = vcycle_level_apps(mg_nlev(n))
        d["mg_level_apps"] = [napp * x for x in lv]
        d["pc_fine_eq"] = float(sum(x / 8.0 ** l for l, x in enumerate(d["mg_level_apps"])))
        d["mg_fine_op"] = MG_FINE_OP          # 'S4': level-0 applications are applications of the true S
    else:
        assert pc == "jacobi", pc
    d["S_total"] = d["S_cg"] + d["S_pc"]
    d["fine_eq_total"] = float(d["S_cg"]) + d["pc_fine_eq"]
    return d


SUMK = ("its", "S_cg", "pc_apps", "S_pc", "pc_fine_eq", "S_total", "fine_eq_total")


def sum_counts(rows):
    out = {k: 0 for k in SUMK}
    out["pc_fine_eq"] = out["fine_eq_total"] = 0.0
    lv = None
    for r in rows:
        for k in SUMK:
            out[k] += r[k]
        if r.get("mg_level_apps") is not None:
            lv = list(r["mg_level_apps"]) if lv is None else [a + b for a, b in zip(lv, r["mg_level_apps"])]
    out["n_solves"] = len(rows)
    out["mg_level_apps"] = lv
    out["cg_its"] = out.pop("its")
    return out


def step_begin(dt, j, M, h):
    STEP.clear()
    STEP.update(active=True, dt=float(dt), j=j, M=M, h=float(h), heat=[], pred=[], objs={})


def step_record(rec, ramp):
    """The per-step record (rec['x3_perstep']) from this step's buffers and the production step record."""
    heat = list(STEP.get("heat") or [])
    hs = sum_counts(heat)
    hs["n_Minv_applies"] = sum(len(v) for v in (STEP.get("objs") or {}).values())
    hs["cheb_bounds_S"] = int(STEP.get("cheb_bounds_S", 0))       # power-iteration bounds only (gershgorin: 0)
    hs["S_total"] += hs["cheb_bounds_S"]
    hs["fine_eq_total"] += float(hs["cheb_bounds_S"])
    pred = list(STEP.get("pred") or [])
    psol = [s for p in pred for s in p["solves"]]
    ps = sum_counts(psol)
    ps.update(n_calls=len(pred), fgmres_its=[p.get("fgmres_its") for p in pred], n_B=[p.get("n_B") for p in pred],
              solves=psol)
    ipp = [int(x or 0) for x in (rec.get("inner_its_per_pass") or [])]
    out = {"schema": "x3_perstep v1", "j": STEP.get("j"), "ramp": bool(ramp), "dt": STEP.get("dt"),
           "dt_over_h": (STEP["dt"] / STEP["h"]) if STEP.get("h") else None, "M_rung": STEP.get("M"),
           "newton_passes": rec.get("passes"), "outer_krylov_its_per_pass": ipp, "outer_krylov_its": sum(ipp),
           "n_A_krylov_operator": rec.get("n_A"), "n_Minv": rec.get("n_Minv"),
           "jvp": {"n_L_exact": rec.get("n_L"), "n_L_exact_in_prec": rec.get("n_L_exact_prec"),
                   "n_Lk_frozen": rec.get("n_Lk"), "n_tan_exact_tangent": rec.get("n_tan"),
                   "n_jvp_exact": rec.get("n_jvp_exact"), "n_f": rec.get("n_f")},
           "heat": dict(hs, solves=heat), "pred": ps}
    # consistency with the production counters of the same step (same source for its: NOT the L008 independent check,
    # which is x3_check_perstep.py's runtime callback count; here only the bookkeeping is reconciled)
    prod_its = rec.get("cg_its_heat")
    out["consistency"] = {"cg_its_heat_production": prod_its,
                          "cg_its_equal": (prod_its == hs["cg_its"]) if prod_its is not None else None,
                          "n_Minv_equal": (rec.get("n_Minv") == hs["n_Minv_applies"]) if rec.get("n_Minv") is not None
                          else None,
                          "n_Lk_production": rec.get("n_Lk"),
                          "n_Lk_equals_S_cg_heat_plus_pred": (rec.get("n_Lk") == hs["S_cg"] + ps["S_cg"])
                          if rec.get("n_Lk") is not None else None}
    return out


def _rec_solve(mh, c, its, rel, pc):
    """Called from the (wrapped) MHeat _solve: one record per partial-fraction solve of this step."""
    if not (PERSTEP["on"] and STEP.get("active")):
        return
    objs = STEP["objs"]
    if id(mh) not in objs:
        objs[id(mh)] = mh.log                     # MHeatR2.log: one entry per apply (appended after the apply)
    oi = list(objs).index(id(mh))
    fac, pole = None, None
    for i, f in enumerate(mh.fr):
        if f[0] is c:
            fac, pole = "real%d" % i, 1.0 / complex(f[2])
    for i, f in enumerate(mh.fp):
        if f[0] is c:
            fac, pole = "pair%d" % i, 1.0 / complex(f[2])
        elif len(f) > 4 and f[4] is c:
            fac, pole = "pair%d_conj" % i, 1.0 / complex(f[6])
    a = len(mh.log)
    stage = sum(1 for r in STEP["heat"] if r["obj"] == oi and r["apply"] == a and r["factor"] == fac)
    d = solve_counts(its, pc, mh.er.D.shape[0])
    d.update(obj=oi, apply=a, factor=fac, pole=str(pole), stage=stage, cplx=bool(fac is not None and "pair" in fac),
             rel=float(rel))
    STEP["heat"].append(d)


def _wrap_runner(R31, pred_pc):
    """Per-step hooks on the runner module (installed only with an X3 token): run_one_step opens the step buffers,
    post_step writes rec['x3_perstep'] (also kept on ramp / start steps: KEEP_RAMP gets the key), the SBDF2 predictor
    call is recorded (its inner CG solves)."""
    if not PERSTEP["on"]:
        return
    orig_one, orig_post = R31.run_one_step, R31.post_step

    def run_one_step(S, cx, hist, dt, mem, e_hist, j, M):
        step_begin(dt, j, M, cx.S.h_rk3)
        return orig_one(S, cx, hist, dt, mem, e_hist, j, M)

    def post_step(S, st, rec, fam, ramp=False):
        out = orig_post(S, st, rec, fam, ramp)
        rec["x3_perstep"] = step_record(rec, ramp)
        STEP["active"] = False
        return out
    R31.run_one_step, R31.post_step = run_one_step, post_step
    if "x3_perstep" not in R31.KEEP_RAMP:
        R31.KEEP_RAMP = tuple(R31.KEEP_RAMP) + ("x3_perstep",)
    S8m = R31.F.R.S8
    origp = S8m.pred_exactL_pc

    def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        out = origp(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
        if STEP.get("active"):
            info = out[1] or {}
            n = int(un.shape[1])
            STEP["pred"].append({"fgmres_its": info.get("fgmres_its"), "n_B": info.get("n_A"),
                                 "solves": [solve_counts(i, pred_pc, n) for i in (info.get("pc_cg_its") or [])]})
        return out
    S8m.pred_exactL_pc = pred


def split_sub_record(its_list, dt_sub, pic, nk, pc, n):
    rows = [solve_counts(i, pc, n) for i in its_list]
    d = sum_counts(rows)
    d.update(dt_sub=float(dt_sub), solve_its=[int(i) for i in its_list], picard=list(pic), kappa_evals=int(nk))
    return d


def split_take(cgl, nsub=None, M=None, h=None):
    """DH runner, once per split step (after its substeps): the per-substep and per-step records since the last call;
    cgl = the runner's own solve list for the step (reconciled, same source).  cgl None: discard (warm-up)."""
    subs, SPLIT["subs"] = SPLIT["subs"], []
    if cgl is None:
        return None
    flat = [i for s in subs for i in s["solve_its"]]
    tot = sum_counts([dict(s, its=s["cg_its"]) for s in subs])
    tot.pop("n_solves")
    tot["n_solves"] = sum(s["n_solves"] for s in subs)
    return {"schema": "x3_perstep_split v1", "dt_over_h": M, "n_substeps": len(subs), "n_substeps_runner": nsub,
            "substeps": subs, "step": tot, "consistency": {"solve_its_equal_runner": flat == [int(i) for i in cgl]}}


# ------------------------------------------------------------------------------------------------- Chebyshev
def _v0(xp, shape, dtype):
    """Deterministic start vector (identical formula on both backends)."""
    i = xp.arange(shape[0]).reshape(-1, 1, 1) * 1.0
    j = xp.arange(shape[1]).reshape(1, -1, 1) * 1.0
    k = xp.arange(shape[2]).reshape(1, 1, -1) * 1.0
    return (xp.cos(2.1 * i + 3.7 * j + 5.3 * k + 0.5) + 0.0 * xp.zeros(shape)).astype(dtype)


def cheb_hi(xp, S, dS, shape, dtype, its=None):
    """lambda_hi of dS^-1 S: |.| of CHEB_POWER_ITS power iterations (no inner tolerance), x CHEB_HI_SAFETY."""
    its = CHEB_POWER_ITS if its is None else its
    v = _v0(xp, shape, dtype)
    v = v / xp.sqrt(xp.real(xp.vdot(v, v)))
    lam = 0.0
    for _ in range(its):
        w = S(v) / dS
        lam = xp.sqrt(xp.real(xp.vdot(w, w)))
        v = w / lam
    return CHEB_HI_SAFETY * lam


def cheb_hi_gershgorin(xp, kf, D, dx, c0, c1dt, dS):
    """Gershgorin upper bound of dS^-1 S4 (unit diagonal): max_i 1 + |c1 dt| off_i / |dS_i|, off_i = sum_a (29/24)
    (kf_a(i+1/2) + kf_a(i-1/2)) / dx_a^2 = the absolute off-diagonal row sum of K4 (stencil -1, 1+27, -27-27, 27+1, -1
    over 24, i.e. off-diagonal |.| sum 29/24 per face)."""
    off = 0.0
    for a in range(3):
        off = off + (29.0 / 24.0) * (kf[a] + xp.roll(kf[a], 1, a)) / dx[a] ** 2
    return xp.max(1.0 + xp.abs(c1dt) * off / xp.abs(dS))


def cheb_apply(xp, S, dS, r, lo, hi, deg=None):
    """Chebyshev semi-iteration (Saad Alg. 12.1) for dS^-1 S x = dS^-1 r on [lo, hi], x0 = 0: x1 = dS^-1 r / theta,
    then deg residual updates -> exactly deg applications of S.  Fixed linear map."""
    deg = CHEB_DEG if deg is None else deg
    theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
    sigma = theta / delta
    rho = 1.0 / sigma
    dv = (r / dS) / theta
    x = dv
    for _ in range(deg):
        res = (r - S(x)) / dS
        rho2 = 1.0 / (2.0 * sigma - rho)
        dv = rho2 * rho * dv + (2.0 * rho2 / delta) * res
        x = x + dv
        rho = rho2
    return x


# ------------------------------------------------------------------------------------------------- numpy twins
def pcg_np(S, M, b, y0, tol, maxit):
    """Numpy twin of e6_core Kernels.cg with a general preconditioner M (COCG for complex: bilinear products).
    Stop ||r|| <= tol ||b|| (recursive residual) or maxit or non-finite.  Returns (y, its, ||r||/||b||, n_M)."""
    import numpy as np
    bn = math.sqrt(float(np.real(np.vdot(b, b))))
    y = y0.copy()
    r = b - S(y)
    z = M(r)
    nM = 1
    p = z
    rz = np.sum(r * z)
    rn = math.sqrt(float(np.real(np.vdot(r, r))))
    k = 0
    while k < maxit and rn > tol * bn and np.isfinite(rn):
        q = S(p)
        alpha = rz / np.sum(p * q)
        y = y + alpha * p
        r = r - alpha * q
        z = M(r)
        nM += 1
        rz2 = np.sum(r * z)
        p = z + (rz2 / rz) * p
        rz = rz2
        rn = math.sqrt(float(np.real(np.vdot(r, r))))
        k += 1
    return y, k, rn / bn, nM


cocg_np = pcg_np


def mg_vcycle_np(kf, D, dx, c0, c1dt, fine_op=None, coarse=None, avg=None, nc=None):
    """Returns (M, levels, setup) for the numpy twin."""
    import numpy as np
    levs = build_levels(np, kf, D, dx, nc=nc, avg=avg)
    st = mg_setup(np, levs, c0, c1dt, fine_S=lambda y: S4_np(kf, D, dx, c0, c1dt, y),
                  fine_diag=jacobi_diag_np(kf, D, dx, c0, c1dt), fine_op=fine_op, coarse=coarse)
    return (lambda r: vcycle(np, st, r)), levs, st


def fft_pc_np(kf, D, dx, c0, c1dt, dS):
    """Numpy twin of the X1 '+fftpc' preconditioner (x1_run.py _lam_grid / _pc / M): Wh^-1 A^-1 Wh^-1 with A the
    constant-coefficient 4th-order operator at the mean face kappa and mean D, Wh = sqrt(dS / a0)."""
    import numpy as np
    n = D.shape
    lam = 0.0
    for a in range(3):
        th = 2.0 * np.pi * np.fft.fftfreq(n[a])
        g = (np.exp(-1j * th) - 27.0 + 27.0 * np.exp(1j * th) - np.exp(2j * th)) / 24.0
        la = (g * (1.0 - np.exp(-1j * th))).real / dx[a] ** 2
        sh = [1, 1, 1]
        sh[a] = n[a]
        lam = lam + la.reshape(sh)
    kb = float(sum(np.mean(k) for k in kf) / 3.0)
    Db = float(np.mean(D))
    dx2 = float(sum(1.0 / d ** 2 for d in dx))
    a0 = c0 * Db + c1dt * (-(27.0 / 12.0) * kb * dx2)
    sig = c0 * Db + c1dt * kb * lam
    wh = np.sqrt(dS / a0)
    real = not (np.iscomplexobj(dS) or isinstance(c1dt, complex))

    def M(r):
        z = np.fft.ifftn(np.fft.fftn(r / wh) / sig) / wh
        return np.real(z) if (real and not np.iscomplexobj(r)) else z
    return M


# ------------------------------------------------------------------------------------------------- JAX kernels
_JK = {}


def jax_kernels(K, dx):
    """Jitted kernels with the e6_core Kernels.cg signature (Pm, c, dt, b, y0, tol, maxit, dS, use_M) -> (y, its, rel).
    K: the EnergyRow K (picard: K(Pm, y) = Lk(Pm[0], y)); Pm = (kf, D).  The fine operator is the PRODUCTION
    _poly_B(K, Pm, c, dt, D y); the V-cycle levels are built from Pm inside the kernel (loop-invariant)."""
    key = tuple(float(d) for d in dx)                # picard K closures are equivalent (Lk_pure); cache per grid
    if key in _JK:
        return _JK[key]
    import jax
    import jax.numpy as jnp
    from jax import lax
    import e6_core as C
    dxs = tuple(float(d) for d in dx)

    def pcg(S, M, b, y0, tol, maxit):
        """Verbatim e6_core Kernels.cg loop with M(r) replaced."""
        def dot(a, bb):
            return jnp.sum(a * bb)
        bn = jnp.sqrt(jnp.real(jnp.vdot(b, b)))
        r = b - S(y0)
        z = M(r)
        p = z
        rz = dot(r, z)
        rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))

        def cond(st):
            y, r, z, p, rz, rn, k = st
            return (k < maxit) & (rn > tol * bn) & jnp.isfinite(rn)

        def body(st):
            y, r, z, p, rz, rn, k = st
            q = S(p)
            alpha = rz / dot(p, q)
            y = y + alpha * p
            r = r - alpha * q
            z = M(r)
            rz2 = dot(r, z)
            p = z + (rz2 / rz) * p
            rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))
            return (y, r, z, p, rz2, rn, k + 1)
        y, r, z, p, rz, rn, k = lax.while_loop(cond, body, (y0, r, z, p, rz, rn, jnp.asarray(0)))
        return y, k, rn / bn

    def fineS(Pm, c, dt):
        D = Pm[1]
        return lambda y: C._poly_B(K, Pm, c, dt, D * y)

    def mg_M(Pm, c, dt, dS):
        kf, D = Pm
        levs = build_levels(jnp, kf, D, dxs)
        st = mg_setup(jnp, levs, c[0], c[1] * dt, fine_S=fineS(Pm, c, dt), fine_diag=dS)
        return lambda r: vcycle(jnp, st, r)

    def mg_cg(Pm, c, dt, b, y0, tol, maxit, dS, use_M):
        return pcg(fineS(Pm, c, dt), mg_M(Pm, c, dt, dS), b, y0, tol, maxit)

    def mg_apply(Pm, c, dt, dS, r):
        return mg_M(Pm, c, dt, dS)(r)

    def cheb_bounds(Pm, c, dt, dS, b):
        if CHEB_BOUND == "gershgorin":
            hi = cheb_hi_gershgorin(jnp, Pm[0], Pm[1], dxs, c[0], c[1] * dt, dS)
        else:
            hi = cheb_hi(jnp, fineS(Pm, c, dt), dS, b.shape, b.dtype)
        return hi / CHEB_LO_DIV, hi

    def cheb_cg_lh(Pm, c, dt, b, y0, tol, maxit, dS, lo, hi):
        S = fineS(Pm, c, dt)
        return pcg(S, lambda r: cheb_apply(jnp, S, dS, r, lo, hi), b, y0, tol, maxit)

    def cheb_cg(Pm, c, dt, b, y0, tol, maxit, dS, use_M):
        lo, hi = cheb_bounds(Pm, c, dt, dS, b)
        return cheb_cg_lh(Pm, c, dt, b, y0, tol, maxit, dS, lo, hi)
    out = {"mg_cg": jax.jit(mg_cg), "mg_apply": jax.jit(mg_apply), "cheb_bounds": jax.jit(cheb_bounds),
           "cheb_cg_lh": jax.jit(cheb_cg_lh), "cheb_cg": jax.jit(cheb_cg)}
    _JK[key] = out
    return out


class KernProxy:
    """Stands in for an e6_core.Kernels object inside a scoped swap: .cg -> the X3 kernel, every other attribute
    delegated to the production object (if one exists)."""

    def __init__(self, base, cg, counter):
        self._base, self._cg, self._counter = base, cg, counter

    def cg(self, Pm, c, dt, b, y0, tol, maxit, dS, use_M):
        y, its, rel = self._cg(Pm, c, dt, b, y0, tol, maxit, dS, use_M)
        self._counter["solves"] += 1
        self._counter["pc_apps"] += int(its) + 1
        return y, its, rel

    def __getattr__(self, k):
        if self._base is None:
            raise AttributeError(k)
        return getattr(self._base, k)


def _swap_kern(KERN, kernel, counter):
    """Context: KERN['kern_picard'] -> KernProxy for the duration of one call (restored, absent stays absent)."""
    class _Ctx:
        def __enter__(self):
            self.had = "kern_picard" in KERN
            self.old = KERN.get("kern_picard")
            KERN["kern_picard"] = KernProxy(self.old, kernel, counter)

        def __exit__(self, *a):
            if self.had:
                KERN["kern_picard"] = self.old
            else:
                KERN.pop("kern_picard", None)
    return _Ctx()


# ------------------------------------------------------------------------------------------------- tokens / install
def split_opts(opts, others=()):
    """(X3 arms in canonical order, other options).  +mgpc / +chebpc / +fftpc mutually exclusive (others = options
    already split off by the runner, e.g. the WINS arms, which hold +fftpc)."""
    x = [o for o in opts if o in ARMS]
    assert len(x) == len(set(x)), ("X3: repeated arm", opts)
    assert "pslog" not in x or x == ["pslog"], ("X3: +pslog is the logging-only Jacobi arm; every other X3 arm already "
                                                 "writes the per-step record", opts)
    allo = list(opts) + list(others)
    assert sum(1 for o in allo if o in EXCLUSIVE) <= 1, ("X3: +mgpc, +chebpc, +fftpc are mutually exclusive", allo)
    return [a for a in ARMS if a in x], [o for o in opts if o not in ARMS]


COUNT = {"pc_apps": 0, "solves": 0, "cheb_complex_jacobi_solves": 0, "pred": {"solves": 0, "pc_apps": 0},
         "split": {"solves": 0, "pc_apps": 0}}
SELF = {"done": False}
SELF_TOL_M = 1e-12          # JAX M(r) vs numpy twin (spec U3)
SELF_TOL_SOL = 1e-10        # JAX PCG solution vs numpy twin (spec U3)
SELF_CG_TOL = 1e-12         # both PCG solves of the comparison run to this relative residual
SELF_MAXIT = 3000


def self_check(kern, Pm, dx, shifts_, arm):
    """GPU self-check (spec U3), run in-process at the first use of an X3 kernel in EVERY entry that uses one; raises
    AssertionError on failure, so no X3 cell continues past a failed check.  shifts_ = [(c, dS, dt)] (the production
    arrays).  Full grid: the production K closure captures the fine dx, so a restricted grid cannot use the production
    operator (declared deviation from 'a 32^3 restriction').  Records into SELF (written into the entry)."""
    import numpy as np
    import jax.numpy as jnp
    kf = tuple(np.asarray(k) for k in Pm[0])
    D = np.asarray(Pm[1])
    rng = np.random.default_rng(0)
    rows = []
    for c, dS, dt in shifts_:
        cn = np.asarray(c)
        cplx = bool(np.iscomplexobj(cn))
        c0, c1dt = (complex(cn[0]), complex(cn[1]) * float(dt)) if cplx else (float(cn[0]), float(cn[1]) * float(dt))
        r = rng.standard_normal(D.shape) + (1j * rng.standard_normal(D.shape) if cplx else 0.0)
        rj = jnp.asarray(r)
        dSn = np.asarray(dS)
        S = (lambda y: S4_np(kf, D, dx, c0, c1dt, y))
        row = {"c": [str(x) for x in cn], "dt": float(dt), "arm": arm}
        if arm == "mgpc":
            levs = build_levels(np, kf, D, dx)
            st = mg_setup(np, levs, c0, c1dt, fine_S=S, fine_diag=dSn)
            Mn = (lambda q: vcycle(np, st, q))
            zj = np.asarray(kern["mg_apply"](Pm, c, dt, dS, rj))
            zn = Mn(r)
            row["M_rel"] = float(np.linalg.norm(zj - zn) / np.linalg.norm(zn))
            yj, itj, _ = kern["mg_cg"](Pm, c, dt, rj, jnp.zeros_like(rj), jnp.asarray(SELF_CG_TOL),
                                       jnp.asarray(SELF_MAXIT), dS, jnp.asarray(True))
        else:
            if cplx and CHEB_COMPLEX == "jacobi":
                continue
            lo, hi = kern["cheb_bounds"](Pm, c, dt, dS, rj)
            hin = (cheb_hi_gershgorin(np, kf, D, dx, c0, c1dt, dSn) if CHEB_BOUND == "gershgorin"
                   else cheb_hi(np, S, dSn, D.shape, r.dtype))
            row["M_rel"] = float(abs(complex(hi) - complex(hin)) / abs(complex(hin)))      # the bound itself
            Mn = (lambda q: cheb_apply(np, S, dSn, q, hin / CHEB_LO_DIV, hin))
            yj, itj, _ = kern["cheb_cg_lh"](Pm, c, dt, rj, jnp.zeros_like(rj), jnp.asarray(SELF_CG_TOL),
                                            jnp.asarray(SELF_MAXIT), dS, lo, hi)
        yn, itn, reln, _ = pcg_np(S, Mn, r, np.zeros_like(r), SELF_CG_TOL, SELF_MAXIT)
        yj = np.asarray(yj)
        row.update(sol_rel=float(np.linalg.norm(yj - yn) / np.linalg.norm(yn)), its_jax=int(itj), its_np=int(itn),
                   rel_np=float(reln))
        row["pass"] = bool(np.isfinite(row["M_rel"]) and row["M_rel"] <= SELF_TOL_M and np.isfinite(row["sol_rel"])
                           and row["sol_rel"] <= SELF_TOL_SOL)
        rows.append(row)
    SELF.setdefault("runs", []).append(rows)
    SELF["done"] = True
    ok = bool(rows) and all(r_["pass"] for r_ in rows)
    SELF["pass"] = bool(ok and SELF.get("pass", True))
    assert ok, ("X3 GPU self-check FAILED: refusing to run this cell", rows)
    return rows


def install(R31, arms):
    """Runner install (e31_run, after the WINS install, before O.install_set): wraps O.make_mheat_r2 (+mgpc /
    +chebpc) and / or e8_step.pred_exactL_pc (+mgpcp).  Returns the description recorded in the entry."""
    arms, rest = split_opts(list(arms))
    assert arms and not rest, arms
    O, F = R31.O, R31.F
    jnp = R31.Z.jnp
    import e6_core as C
    desc = {"opts": arms, "constants": constants(), "x3_heatpc_sha256": sha_self(), "counters": COUNT,
            "self_check": SELF, "perstep": {"on": PERSTEP["on"], "key": "x3_perstep (every step record; ramp too)",
                                            "schema": "x3_perstep v1 (x3_heatpc.py step_record / solve_counts)"}}
    heat = [a for a in arms if a in ("mgpc", "chebpc")]
    _wrap_runner(R31, "mg" if "mgpcp" in arms else "jacobi")
    if not heat and PERSTEP["on"]:                  # +pslog / +mgpcp alone: production _solve, recorded per solve
        origj = O.make_mheat_r2

        def mkj(Base, poles):
            cls = origj(Base, poles)

            class MHeatLog(cls):
                def _solve(self, z, c, dS, rec):
                    n0 = len(rec)
                    out = cls._solve(self, z, c, dS, rec)          # production code path, unchanged
                    _rec_solve(self, c, rec[n0][0], rec[n0][1], "jacobi")
                    return out
            MHeatLog.arm = getattr(cls, "arm", None)
            MHeatLog.rich = getattr(cls, "rich", None)
            return MHeatLog
        O.make_mheat_r2 = mkj
        desc["heat"] = "jacobi (production, logged)"
    if heat:
        arm = heat[0]
        orig = O.make_mheat_r2

        def mk(Base, poles):
            cls = orig(Base, poles)

            class MHeatX3(cls):
                def __init__(self, *a, **k):
                    cls.__init__(self, *a, **k)
                    er = self.er
                    assert er.mode == "picard" and er.kf is not None, er.mode
                    self._x3k = jax_kernels(er._K, er.ops.sc.dx)
                    self._x3b = {}
                    self.pc_apps = 0
                    if not SELF["done"]:                            # first factor build of this entry (process)
                        sh = [(f[0], f[1], self.dt) for f in self.fr][:1] + [(f[0], f[1], self.dt) for f in self.fp][:1]
                        self_check(self._x3k, er.params, er.ops.sc.dx, sh, arm)

                def _solve(self, z, c, dS, rec):
                    cplx = jnp.iscomplexobj(c)
                    rhs = z[4].astype(jnp.complex128) if cplx else z[4]
                    args = (self.er.params, c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(self.tau),
                            jnp.asarray(C.INNER_MAXIT), dS)
                    if arm == "mgpc":
                        y, its, rel = self._x3k["mg_cg"](*args, jnp.asarray(True))
                        napp = int(its) + 1
                        pck = "mg"
                    elif cplx and CHEB_COMPLEX == "jacobi":
                        y, its, rel = self.kern.cg(*args, jnp.asarray(True))      # production Jacobi (logged)
                        COUNT["cheb_complex_jacobi_solves"] += 1
                        napp = 0
                        pck = "jacobi"
                    else:
                        kb = id(dS)
                        if kb not in self._x3b:                                  # bounds once per factor build
                            self._x3b[kb] = self._x3k["cheb_bounds"](self.er.params, c, self.dt, dS, rhs)
                            if CHEB_BOUND == "power" and STEP.get("active"):     # gershgorin: no operator application
                                STEP["cheb_bounds_S"] = STEP.get("cheb_bounds_S", 0) + CHEB_POWER_ITS
                        lo, hi = self._x3b[kb]
                        y, its, rel = self._x3k["cheb_cg_lh"](*args, lo, hi)
                        napp = int(its) + 1
                        pck = "cheb"
                    its = int(its)
                    rec.append([its, R31.Z.S6.f_(rel)])                         # o1_gpu MHeatR2._solve bookkeeping
                    _rec_solve(self, c, its, rel, pck)                         # per-step record (pure python)
                    self.pc_apps += napp
                    COUNT["pc_apps"] += napp
                    COUNT["solves"] += 1
                    if cplx:
                        self.n_cplx += 1
                        self.cplx_its += its
                        z = z.astype(jnp.complex128)
                    else:
                        self.n_real += 1
                        self.real_its += its
                    return z.at[4].set(self.er.D * y)
            MHeatX3.arm = getattr(cls, "arm", None)
            MHeatX3.rich = getattr(cls, "rich", None)
            return MHeatX3
        O.make_mheat_r2 = mk
        desc["heat"] = arm
    if "mgpcp" in arms:
        S8m = F.R.S8
        origp = S8m.pred_exactL_pc
        KERN = S8m._KERN
        state = {"k": None}

        def pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
            if state["k"] is None:
                import numpy as np
                erp = C.EnergyRow(ops, un, "picard")
                kk = jax_kernels(erp._K, ops.sc.dx)
                if not SELF["done"]:
                    cn = np.asarray([1.0, -2.0 / 3.0])
                    self_check(kk, erp.params, ops.sc.dx,
                               [(jnp.asarray(cn), jnp.asarray(C.jacobi_diag(erp, cn, float(dt))), float(dt))], "mgpc")
                state["k"] = kk["mg_cg"]
            with _swap_kern(KERN, state["k"], COUNT["pred"]):
                return origp(ops, un, un1, Nn, Nn1, dt, tau, tau_cg)
        S8m.pred_exactL_pc = pred
        desc["pred"] = "mgpcp: e8_step.pred_exactL_pc inner Jacobi-CG -> MG-PCG (scoped kern_picard swap)"
    return desc


def install_split(Z, arm):
    """DH runner (SPL|<case>|x<M>|<arm>): wrap e19_gpu.make_cond_nl so its kp.cg is the X3 kernel (scoped swap of
    S6._KERN['kern_picard'] during each conduction call).  Tolerance 1e-10 and everything else unchanged.
    arm 'pslog': no kernel swap (production Jacobi-CG), only the per-substep record.  Every arm records per substep
    (wrapped F.split_substep; the solve list is the one make_cond_nl appends to) -> split_take() per step."""
    assert arm in ("mgpc", "chebpc", "pslog"), arm
    Y19 = Z.Y19
    orig = Y19.make_cond_nl
    pc = {"mgpc": "mg", "chebpc": "cheb", "pslog": "jacobi"}[arm]

    def make_cond_nl(cxa, cg_its, pic, kev):
        cond0 = orig(cxa, cg_its, pic, kev)
        SPLIT["lists"] = (cg_its, pic, kev)                         # the lists this conduction appends to
        if arm == "pslog":
            return cond0
        import numpy as np
        import jax.numpy as jnp
        import e6_core as C
        er = C.EnergyRow(cxa.ops, cxa.S.u, "picard")
        kk = jax_kernels(er._K, cxa.ops.sc.dx)
        k = kk["mg_cg" if arm == "mgpc" else "cheb_cg"]
        if not SELF["done"]:
            gs = 1.0 - 1.0 / math.sqrt(2.0)
            hc = 0.5 * float(cxa.S.h_rk3)
            cn = np.asarray([1.0, -gs])
            self_check(kk, er.params, cxa.ops.sc.dx, [(jnp.asarray(cn), jnp.asarray(C.jacobi_diag(er, cn, hc)), hc)],
                       arm)

        def cond(u, hc):
            with _swap_kern(Y19.S6._KERN, k, COUNT["split"]):      # the dict make_cond_nl reads
                return cond0(u, hc)
        return cond
    Y19.make_cond_nl = make_cond_nl
    if PERSTEP["on"]:
        Fm = Z.F
        origs = Fm.split_substep

        def split_substep(rk3f, cond, u, dt):
            L = SPLIT.get("lists")
            i0, p0, k0 = (len(L[0]), len(L[1]), L[2][0]) if L else (0, 0, 0)
            out = origs(rk3f, cond, u, dt)
            if L:                                                    # pure python: list slices of returned ints
                SPLIT["subs"].append(split_sub_record(L[0][i0:], dt, L[1][p0:], L[2][0] - k0, pc, int(u.shape[1])))
            return out
        Fm.split_substep = split_substep
    return {"split_arm": arm, "constants": constants(), "x3_heatpc_sha256": sha_self(), "counters": COUNT,
            "self_check": SELF, "perstep": {"on": PERSTEP["on"], "key": "rows[j].x3_perstep (per substep + per step)",
                                            "schema": "x3_perstep_split v1 (x3_heatpc.py split_take)"}}
