"""E13 PART_W: search for a weight set that works for BOTH stiff heat and moving gas.

Family (exact, linear constraints built into the parametrisation, w_lin.FamilyQ0):
  joint 4th-order conditions (ewlib.conditions)  AND  q(x) = (E - P)/x + n1 + nn + nm == 0  (steady-state preserving:
  with L rebuilt at u_n the stiff-heat feedback -q(X) dt K vanishes; PART_C C5 / PART_E SxL0).
  Numerator degree deg (4, 5, 6); gamma_E fixed (production) or free; optional free P5 (x^5 term of P, declared: it
  changes R = P/E and R(-inf) = P5/E5, so the step is no longer L-stable when P5 != 0).
OBJECTIVE = the all-bin moving-gas limit itself (w_lin.allbin: 6x6 companion on the exact 3x3 Fourier symbols of the
  1D discretisation, linear-weight flux, N = 64, all 32 bins; K term zero because q == 0):
  per Mach in MS, CFL*(Mach) = first acoustic CFL where (max_bins rho > 1 + 1e-9) or (min_bins Re eig(A M^-1) <= 0),
  located by a coarse scan (y step DY) + 7 bisection steps; M*(Mach) = CFL* (1 + Mach) / 0.9 (h_RK3 units).
  score = min_{Mach > 0} M* + 0.1 mean_{Mach > 0} M*  (maximised).
HARD BARRIER (score = -1e3 - violation if any fails):
  W_d < 0 and no growing-mode pole on x in [-1e6, 0) (stricter than the spec [-100, 0]: the heater reaches x ~ 1e4);
  rho <= 1 + 1e-9 on the real axis & left sector (z_L, z_N real <= 0);
  heat axis: rho <= 1 + 1e-9 for z_L = x in [-1e4, 0], z_N in the left sector |z_N| <= 3 (|arg| within 45 deg of pi);
  scalar box with heat: rho <= 1 + 1e-9 for z_L = x_h + i y, x_h in {-0.5 .. -100}, y in [0, 100], |z_N| <= 2 both signs;
  at rest: CFL*(0) >= 8.4 (no worse than option B's dissipation limit);
  local error (9 small-z points, ratio to option B) mean <= ERRMAX (default 1.5).
Start population: PART_C's q == 0 set (results/C/weights_ssp_R2_d4.json) projected into the family, option B, the
relaxed set projected, plus random points in a box around the PART_C set.  DE (scipy) + Nelder-Mead polish, wall limit,
JSON checkpoint every generation (results/W/search_<tag>.json).
Usage: python w_search.py <deg> <gamma_free 0/1> <P5 free 0/1> [wall=<s>] [errmax=<x>] [pop=<n>] [seed=<n>] [box=<x>]"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

import w_lin as WL

L = WL.L
DEGSPEC = sys.argv[1]            # "4" | "5" | "6" (all numerators) | "5p" = production-compatible (n1 5, nn 4, nm 4, nd 5)
deg = int(DEGSPEC[0])
DEGS = (5, 4, 4, 5) if DEGSPEC == "5p" else None
fg, fp = bool(int(sys.argv[2])), bool(int(sys.argv[3]))
FL = dict(a.split("=") for a in sys.argv[4:] if "=" in a)
WALLS = float(FL.get("wall", 2400))
ERRMAX = float(FL.get("errmax", 1.5))
POP = int(FL.get("pop", 8))
SEED = int(FL.get("seed", 2))
BOX = float(FL.get("box", 0.01))
OBJ = FL.get("obj", "min")   # "min": min_Mach M* + 0.1 mean; "ratio": min_Mach CFL*/REF (REF = elementwise max of the
#                              relaxed set's and PART_C q==0 set's usable all-bin CFL, Mach .05 .1 .2 .3 .5 .7 .9) + 0.01 mean
REF = np.array([9.68, 8.69, 4.87, 4.33, 3.23, 2.04, 1.53])
USE_MU = bool(int(FL.get("mu", 1)))      # mu=0: ignore the inner-operator test for Mach > 0 (rho only); at rest always kept
TAG = "d%s_g%d_p%d%s%s" % (DEGSPEC, int(fg), int(fp), "" if FL.get("mu", "1") == "1" else "_rhoonly", ("_" + FL["obj"]) if "obj" in FL else "") + FL.get("tag", "")
G0 = WL.G0
SYM = WL.build_symbols()
MS_IDX = [0, 1, 2, 3, 4, 6, 8, 10]           # Mach 0, .05, .1, .2, .3, .5, .7, .9
MS = [WL.MACHS_ALL[i] for i in MS_IDX]
DY, YMAX = 0.2, 8.0                           # coarse scan, y <= 8 (acoustic CFL <= 20.4)
YC = np.arange(DY, YMAX + 1e-9, DY)
SCALE = float(FL.get("scale", 0.3))
fam = WL.FamilyQ0(deg, q0=True, scale=SCALE, degs=DEGS)
_cache = {}


def basis(g, P5):
    k = (round(g, 13), round(P5, 15))
    if k not in _cache:
        if len(_cache) > 64:
            _cache.clear()
        _cache[k] = fam.basis(g, P5)[:2]
    return _cache[k]


def wset(p):
    i = 0
    g = G0
    P5 = 0.0
    nf = len(p) - int(fg) - int(fp)
    t = np.asarray(p[:nf])
    if fg:
        g = float(p[nf]); i += 1
    if fp:
        P5 = float(p[nf + i])
    cp, Nb = basis(g, P5)
    return WL.unpack(cp + Nb @ t, deg, g, P5)


# ------------------------------------------------------------------ scalar barrier sets
XPOLE = -np.concatenate([np.linspace(1e-3, 100, 20000), np.geomspace(100.01, 1e6, 3000)])   # stricter than spec ([-100, 0]): stiff heat reaches x ~ 1e4
ZLAX = -np.geomspace(1e-2, 100, 40)[:, None].astype(complex)
ZNAX = (-np.geomspace(1e-2, 50, 20))[None, :].astype(complex)
XH = -np.concatenate([[0.0], np.geomspace(1e-3, 1e4, 200)])
ZNH = (np.linspace(0.01, 3, 15)[:, None] * np.exp(1j * np.linspace(0.75 * np.pi, 1.25 * np.pi, 9))[None, :]).ravel()
_xh = np.array([-0.5, -1.0, -2.0, -5.0, -10.0, -30.0, -100.0])
_yy = np.concatenate([[0], np.geomspace(0.01, 100, 50)])
ZLB = (_xh[:, None] + 1j * _yy[None, :]).ravel()[:, None]
ZNB = (np.geomspace(0.01, 2.0, 10)[:, None] * np.exp(1j * np.linspace(np.pi / 2, 1.5 * np.pi, 13))[None, :]).ravel()[None, :]
SZL = np.array([-0.25, -0.5, -0.1, 0.25j, 0.5j, -0.25 + 0.25j, 0.0, 0.0, -0.1 + 0.4j])
SZN = np.array([-0.125, -0.25, 0.3j, -0.15j, 0.2j, -0.1, -0.3, 0.3j, -0.1 - 0.2j])


def roots_s(ws, zL, zN):
    c = WL.pack(ws, deg)
    g = ws["gamma"]
    w = L.weights(c, g, deg, zL)
    E, P = WL.EP(ws)
    R = L.pv(P, zL) / L.pv(E, zL)
    a = 1.0 - w["n1"] * zN - w["nd"] * zN * (zL + zN)
    b = R + w["nn"] * zN
    cc = w["nm"] * zN
    d = np.sqrt(b * b + 4 * a * cc)
    return (b + d) / (2 * a), (b - d) / (2 * a)


def rho_s(ws, zL, zN):
    r1, r2 = roots_s(ws, zL, zN)
    return np.maximum(np.abs(r1), np.abs(r2))


def local_err(ws):
    r1, r2 = roots_s(ws, SZL, SZN)
    ex = np.exp(SZL + SZN)
    return np.minimum(np.abs(r1 - ex), np.abs(r2 - ex))


LE_B = local_err(WL.load_set("B") | {"gamma": G0, "P5": 0.0}) if deg >= 4 else None


def scalar_viol(ws):
    c = WL.pack(ws, deg)
    g = ws["gamma"]
    v = 0.0
    w = L.weights(c, g, deg, XPOLE)
    Wd, Wp = w["nd"].real, w["n1"].real
    if np.any(Wd >= 0):
        v += 1.0 + float(np.max(Wd))
    bq = Wp + Wd * XPOLE
    disc = bq * bq + 4 * Wd
    bad = (bq > 0) & (disc >= 0) & (Wd < 0)
    if bad.any():
        v += 1.0 + float(np.max(disc[bad]))
    for zl, zn in ((ZLAX, ZNAX), (XH[:, None].astype(complex), ZNH[None, :]), (ZLB, ZNB)):
        r = rho_s(ws, zl, zn)
        m = float(np.nanmax(r)) if np.all(np.isfinite(r)) else np.inf
        if m > 1 + 1e-9:
            v += min(m - 1.0, 1e3)
    le = float(np.mean(local_err(ws) / LE_B))
    if le > ERRMAX:
        v += le - ERRMAX
    return v, le


# ------------------------------------------------------------------ all-bin objective
def gfail(ws, ys, mi):
    o = WL.allbin(ws, SYM, ys, mi)
    g = o["rho"] - 1.0 - 1e-9
    use = np.array([USE_MU or WL.MACHS_ALL[i] == 0.0 for i in mi])[:, None]
    return np.where(use, np.maximum(g, -o["mu"]), g)          # (m, y) > 0 -> fail


def cfl_star(ws):
    g = gfail(ws, YC, MS_IDX)
    out = []
    for j, im in enumerate(MS_IDX):
        bad = np.nonzero(g[j] > 0)[0]
        if bad.size == 0:
            out.append(YMAX / WL.S6)
            continue
        i = bad[0]
        lo, hi = (YC[i - 1] if i > 0 else 0.0), YC[i]
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            if gfail(ws, [mid], [im])[0, 0] > 0:
                hi = mid
            else:
                lo = mid
        out.append(lo / WL.S6)
    return np.array(out)


def score_detail(ws):
    v, le = scalar_viol(ws)
    if v > 0:
        return -1e3 - v, None, le
    cs = cfl_star(ws)
    if cs[0] < 8.4:
        return -1e3 - (8.4 - cs[0]), cs, le
    if OBJ == "ratio":
        r = cs[1:] / REF
        return float(r.min() + 0.01 * r.mean()), cs, le
    Ms = cs[1:] * (1 + np.array(MS[1:])) / 0.9
    return float(Ms.min() + 0.1 * Ms.mean()), cs, le


def obj(p):
    try:
        ws = wset(p)
        s, _, _ = score_detail(ws)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return 1e6
    return -s if np.isfinite(s) else 1e6


# ------------------------------------------------------------------ start points
def project(ws_full, g=G0, P5=0.0):
    cp, Nb = basis(g, P5)
    return np.linalg.lstsq(Nb, WL.pack(ws_full, deg) - cp, rcond=None)[0]   # Nb not orthonormal when scaled


def pad(ws):
    return {k: (list(ws[k]) + [0.0] * (deg + 1))[:deg + 1] for k in ("n1", "nn", "nm", "nd")}


ssp = WL.load_set(os.path.join(WL.E13, "results", "C", "weights_ssp_R2_d4.json"))
tC = project(pad(ssp))
assert np.max(np.abs(WL.pack(wset(np.concatenate([tC, [G0] if fg else [], [0.0] if fp else []])), deg) - WL.pack(pad(ssp), deg))) < 1e-12,     "projection round trip failed (incident 2026-10-08: Nb.T used as inverse of a non-orthonormal basis)"
tB = project(pad(WL.load_set("B")))
tR = project(pad(WL.load_set("relaxed")))
nfree = basis(G0, 0.0)[1].shape[1]
extra_b = ([(0.22, 0.34)] if fg else []) + ([(-0.0016, 0.0016)] if fp else [])
extra_0 = ([G0] if fg else []) + ([0.0] if fp else [])
p_C = np.concatenate([tC, extra_0])
T0 = time.time()


def repair(p0, maxfev=1500):
    """Nelder-Mead on the barrier violation alone, from p0, until a feasible point (v == 0) is found."""
    class Done(Exception):
        pass
    best = {"p": None}

    def fv(p):
        try:
            v = scalar_viol(wset(p))[0]
        except Exception:
            return 1e6
        if v == 0:
            best["p"] = np.array(p)
            raise Done
        return v
    try:
        minimize(fv, p0, method="Nelder-Mead", options={"maxfev": maxfev, "adaptive": True})
    except Done:
        pass
    return best["p"]


s_C = score_detail(wset(p_C))
REPAIRED = None
center = p_C
if s_C[0] < -900:
    rp = repair(p_C)
    if rp is not None:
        REPAIRED = {"dist_scaled": float(np.max(np.abs(rp - p_C))), "score": score_detail(wset(rp))[0], "x": rp.tolist()}
        center = rp
        print("repaired PART_C start:", REPAIRED["dist_scaled"], REPAIRED["score"], flush=True)
bounds = [(float(c - BOX), float(c + BOX)) for c in center[:nfree]] + extra_b
rng = np.random.default_rng(SEED)
npop = POP * len(bounds)
init = np.array([[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(npop)])
init[0] = center
for j, t in enumerate((p_C, np.concatenate([tB, extra_0]), np.concatenate([tR, extra_0])), start=1):
    init[j] = np.clip(t, [b[0] for b in bounds], [b[1] for b in bounds])
s0 = score_detail(wset(center))[0]
state = {"best": center.copy(), "fun": -s0, "gen": 0, "hist": []}
CK = "search_%s.json" % TAG


def save(status, extra=None):
    ws = wset(state["best"])
    out = {"doc": __doc__, "tag": TAG, "deg": deg, "gamma_free": fg, "P5_free": fp, "ERRMAX": ERRMAX, "status": status,
           "nfree": nfree, "start_score_PART_C_set": s_C[0], "repaired_start": REPAIRED, "start_cfl_PART_C_set": None if s_C[1] is None else s_C[1].tolist(),
           "best_score": -state["fun"], "generations": state["gen"], "wall_s": time.time() - T0,
           "best_x": list(map(float, state["best"])), "best_set": ws, "MS": MS, "hist": state["hist"]}
    if extra:
        out.update(extra)
    WL.dump(CK, out)


def cb(xk, convergence=None):
    state["gen"] += 1
    f = obj(xk)
    if f < state["fun"]:
        state["fun"], state["best"] = f, np.array(xk)
    state["hist"].append([state["gen"], -state["fun"], round(time.time() - T0)])
    save("running")
    print("gen", state["gen"], "best", -state["fun"], "t", round(time.time() - T0), flush=True)
    return time.time() - T0 > 0.8 * WALLS


print("start: PART_C set score", s_C[0], "CFL*", s_C[1], "nfree", nfree, flush=True)
res = differential_evolution(obj, bounds, seed=SEED, popsize=POP, maxiter=1000, tol=1e-10, polish=False, init=init,
                             updating="immediate", callback=cb)
if res.fun < state["fun"]:
    state["fun"], state["best"] = res.fun, res.x
left = max(0.1 * WALLS, WALLS - (time.time() - T0))
nm_t0 = time.time()


def obj_nm(p):
    if time.time() - nm_t0 > left:
        raise StopIteration
    return obj(p)


try:
    pol = minimize(obj_nm, state["best"], method="Nelder-Mead",
                   options={"maxfev": 3000, "xatol": 1e-10, "fatol": 1e-6, "adaptive": True})
    if pol.fun < state["fun"]:
        state["fun"], state["best"] = pol.fun, pol.x
except StopIteration:
    pass
ws = wset(state["best"])
s, cs, le = score_detail(ws)
q = WL.q_coeffs(ws)
WL.assert_set(ws, need_q0=True)
save("done", {"final_cfl_star_per_MS": None if cs is None else cs.tolist(), "final_local_err_ratio_mean": le,
              "final_q": q.tolist(), "final_order_residual": WL.order_residual(ws)})
WL.dump("weights_%s.json" % TAG, dict(ws, name="W_" + TAG, doc="PART_W q==0 weight set from w_search.py " + " ".join(sys.argv[1:]),
                                       score=s, cfl_star_per_MS=None if cs is None else cs.tolist(), MS=MS))
print("done", TAG, "score", s, "cfl*", cs, "le", le, flush=True)
