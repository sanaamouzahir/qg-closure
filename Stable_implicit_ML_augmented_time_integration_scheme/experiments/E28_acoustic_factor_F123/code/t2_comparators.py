"""E28 stream T2: the comparators on the SAME linear-weight f as our scheme's arms (1D, E13 PART_E mirror), and the
reference solutions.  float64 throughout; no positivity clipping anywhere.

f (canonical, used for every COSTED run): EH.f_full(U, dx, kap0, EH.linear5_left) = 1D Euler, characteristic-primitive
  reconstruction with the LINEAR (optimal) WENO5 weights d = (1/10, 6/10, 3/10), HLLC with Einfeldt speeds, plus the
  energy-row heat term div(kap0 T^3 grad T) (E13 production heat stencil).  E27's linear-recon path, the same as T1's lib.
f_fast (references ONLY, never costed): the same f with the characteristic projection removed.  With linear weights the
  reconstruction is linear, so R L recon(W) = recon(W) exactly in exact arithmetic (R L = I per face); verified to
  round-off (check_fast()).  Used to make the RK3 h/4 references affordable (the 1D f costs ~1 ms in numpy).

Comparators
  RK3    SSP-RK3 on f, 3 f per step.  At its own stable step h_RK3 = min(0.9 dx/max(c+|u|), 0.9*2.51/|lambda_heat|max)
         (E13 convention) and at the ladder steps (recorded finite / non-finite; no stability claim from finiteness alone).
  SPLIT  the CORRECTED split (E19 arm ii, used by E23 and E26 = E11 ALL_RUNS rows 226-230 "kappa per SDIRK2 stage,
         CG 1e-10"), ported to 1D here (no 1D version existed):
           Strang: conduction dt/2 - RK3 on f - f_heat at dt - conduction dt/2.
           Conduction: L-stable SDIRK2 (gamma = 1 - 1/sqrt 2) on the internal energy e = E - m^2/(2 rho), rho and m (so
           the kinetic energy) fixed, unknown T (e = rho c_v T);  stage solve (rho c_v - gamma hc K(kappa)) T = rhs,
           K = the production heat stencil Lk(kappa_faces, .).  kappa and the Jacobi diagonal re-evaluated from the stage
           temperature at every stage: first solve with the latest kappa (stage 1: kappa(T_n); stage 2: kappa(T of stage
           1)), then <= 3 fixed-point updates (new face kappa + diagonal + one Jacobi-CG), stop at |dT|/|T| <= 1e-10;
           Jacobi-CG to tau_CG = 1e-10 per solve (E19 make_cond_nl, logic mirrored line by line).
           Flow: RK3 on f_euler (= f - f_heat) at the substep.  Macro step = the ladder dt when dt <= the acoustic max
           0.9 dx / max(c+|u|) (one substep; E19/E23 subdivision logic otherwise, but E26 records cells above the
           acoustic max as not_run - we do the same), and 'own max' = acoustic CFL 0.9 recomputed every step.
Reference: RK3 on f_fast at hb = min(h_RK3/4, dt(CFL 1/32)) and 2 hb in lockstep to the last checkpoint; e_ref = |u_{h/2} - u_{h/4}| / 7
  (order-3 Richardson); checkpoints are the cell end times.  Error metric = problems.rel_err (E13/E18): sqrt(mean over
  the 3 fields of |u - uref|^2 / |uref - mean uref|^2), population = all N cells.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
EXP = os.path.dirname(E28)
E13C = os.path.join(EXP, "E13_sound_in_L_team", "code")
for _p in (os.path.join(E13C, "E"), os.path.join(E13C, "base")):
    if _p not in sys.path:
        sys.path.append(_p)
import euler1dh as EH  # noqa: E402  (read-only)
import problems as PB  # noqa: E402  (read-only)

GAM, CV = EH.GAM, EH.CV
GS = 1.0 - 1.0 / math.sqrt(2.0)
TAU_CG, PIC_MAX, PIC_TOL, CG_MAXIT = 1e-10, 3, 1e-10, 5000
rel_err = PB.rel_err


class Counter:
    def __init__(self):
        self.c = {"f": 0, "f_flow": 0, "Lk": 0, "cg_solves": 0, "cg_its": 0, "kappa_evals": 0, "cond_half": 0,
                  "substeps": 0, "cg_nonconv": 0}
        self.wall = 0.0

    def add(self, k, n=1):
        self.c[k] += n


def f_lin(U, dx, kap0, cnt=None):
    if cnt is not None:
        cnt.add("f")
    return EH.f_full(U, dx, kap0, EH.linear5_left)


def f_flow(U, dx, cnt=None):
    if cnt is not None:
        cnt.add("f_flow")
    return EH.f_euler(U, dx, EH.linear5_left)


# ------------------------------------------------------------------------------------------------ fast f (refs only)
def f_fast(U, dx, kap0):
    """Same f as f_lin to round-off (verified by check_fast): primitive linear reconstruction (R L = I with linear
    weights), periodic padding by slicing instead of np.roll, faces -1/2 .. N-1/2 computed once; HLLC = EH.hllc."""
    N = U.shape[1]
    rho = U[0]
    u = U[1] / rho
    ein = U[2] - 0.5 * U[1] * u
    W = np.empty((3, N + 6))
    W[0, 3:-3] = rho; W[1, 3:-3] = u; W[2, 3:-3] = (GAM - 1.0) * ein
    W[:, :3] = W[:, N:N + 3]; W[:, -3:] = W[:, 3:6]
    a, b, c, d, e, f = (W[:, 2 + k:3 + k + N] for k in (-2, -1, 0, 1, 2, 3))   # face i+1/2, i = -1..N-1
    WL = (2 * a - 13 * b + 47 * c + 27 * d - 3 * e) / 60.0
    WR = (2 * f - 13 * e + 47 * d + 27 * c - 3 * b) / 60.0
    F = EH.hllc(WL, WR)
    out = -(F[:, 1:] - F[:, :-1]) / dx
    if kap0 != 0.0:
        T = ein / (rho * CV)
        Tp = np.concatenate([T[-2:], T, T[:3]])          # Tp[j] = T[j - 2]
        t0, t1, t2, t3 = Tp[0:N + 1], Tp[1:N + 2], Tp[2:N + 3], Tp[3:N + 4]   # T[i-1], T[i], T[i+1], T[i+2]
        tf = (-t0 + 9.0 * t1 + 9.0 * t2 - t3) / 16.0
        tf = np.where(tf > 0.0, tf, EH.CLAMP)
        fl = kap0 * tf ** 3 * (t0 - 27.0 * t1 + 27.0 * t2 - t3) / (24.0 * dx)
        out[2] = out[2] + (fl[1:] - fl[:-1]) / dx
    return out


def check_fast(U, dx, kap0):
    a, b = f_lin(U, dx, kap0), f_fast(U, dx, kap0)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300))


# ------------------------------------------------------------------------------------------------ RK3
def rk3_step(U, dt, dx, kap0, cnt=None, fast=False):
    f = (lambda V: f_fast(V, dx, kap0)) if fast else (lambda V: f_lin(V, dx, kap0, cnt))
    u1 = U + dt * f(U)
    u2 = 0.75 * U + 0.25 * (u1 + dt * f(u1))
    return U / 3.0 + 2.0 / 3.0 * (u2 + dt * f(u2))


def smax(U):
    return PB.smax(U)


def dt_ac(U, dx):
    return 0.9 * dx / smax(U)


# ------------------------------------------------------------------------------------------------ corrected split
def _kfaces(T, kap0):
    kf, _, _ = EH.kfaces(T, kap0)
    return kf


def _cg(D, kf, g, dx, rhs, y0, cnt):
    """Jacobi-CG on S y = D y - g Lk(kf, y) = rhs (the production energy-row CG; E13 cg_heat logic), tol TAU_CG."""
    dS = D - g * (-(27.0 / 24.0) * (kf + np.roll(kf, 1)) / dx ** 2)      # lac1d.diagLk

    def S(y):
        cnt.add("Lk")
        return D * y - g * EH.Lk(kf, y, dx)
    y = y0.copy()
    bn = np.linalg.norm(rhs)
    r = rhs - S(y)
    z = r / dS
    p = z.copy()
    rz = r @ z
    rn = np.linalg.norm(r)
    k = 0
    while k < CG_MAXIT and rn > TAU_CG * bn and np.isfinite(rn):
        q = S(p)
        al = rz / (p @ q)
        y = y + al * p
        r = r - al * q
        z = r / dS
        rz2 = r @ z
        p = z + (rz2 / rz) * p
        rz = rz2
        rn = np.linalg.norm(r)
        k += 1
    cnt.add("cg_solves"); cnt.add("cg_its", k)
    if rn > TAU_CG * bn:
        cnt.add("cg_nonconv")
    return y


def _stage(D, kf, g, dx, kap0, rhs, cnt, rec):
    y = _cg(D, kf, g, dx, rhs, np.zeros_like(rhs), cnt)
    n, rel = 0, None
    for _ in range(PIC_MAX):
        kf = _kfaces(y, kap0)
        cnt.add("kappa_evals")
        yn = _cg(D, kf, g, dx, rhs, y, cnt)
        rel = float(np.linalg.norm(yn - y)) / max(float(np.linalg.norm(yn)), 1e-300)
        y, n = yn, n + 1
        if rel <= PIC_TOL:
            break
    rec.append(n)
    return y


def cond_half(U, hc, dx, kap0, cnt, rec):
    """Arm-ii conduction over hc: SDIRK2 on e = E - ke (rho, m fixed), kappa per stage + Picard (see module doc)."""
    cnt.add("cond_half")
    if kap0 == 0.0:
        return U
    rho, m, E = U
    D = rho * CV
    ke = 0.5 * m * m / rho
    en = E - ke
    T0 = en / D
    kf0 = _kfaces(T0, kap0)
    cnt.add("kappa_evals")
    g = GS * hc
    y1 = _stage(D, kf0, g, dx, kap0, en, cnt, rec)
    e1 = D * y1
    kf1 = _kfaces(y1, kap0)
    cnt.add("kappa_evals")
    y2 = _stage(D, kf1, g, dx, kap0, en + ((1.0 - GS) / GS) * (e1 - en), cnt, rec)
    out = U.copy()
    out[2] = D * y2 + ke
    return out


def rk3_flow(U, dt, dx, cnt):
    f = lambda V: f_flow(V, dx, cnt)
    u1 = U + dt * f(U)
    u2 = 0.75 * U + 0.25 * (u1 + dt * f(u1))
    return U / 3.0 + 2.0 / 3.0 * (u2 + dt * f(u2))


def split_substep(U, dt, dx, kap0, cnt, rec):
    cnt.add("substeps")
    U = cond_half(U, 0.5 * dt, dx, kap0, cnt, rec)
    U = rk3_flow(U, dt, dx, cnt)
    return cond_half(U, 0.5 * dt, dx, kap0, cnt, rec)


# ------------------------------------------------------------------------------------------------ runners
def _finite(u):
    return bool(np.all(np.isfinite(u)))


def run_fixed(method, U0, dt, n_steps, dx, kap0, checkpoints=None, refs=None, wall_cap=None):
    """March `method` ('rk3' | 'split') at a fixed step dt for n_steps from U0 (t = 0 of the run).
    checkpoints: {step_index: key}; refs: {key: uref} -> errors at the checkpoints.  Returns a record dict."""
    cnt = Counter()
    rec = []
    u = U0.copy()
    errs = {}
    status = "ok"
    t0 = time.perf_counter()
    for k in range(1, n_steps + 1):
        if method == "rk3":
            u = rk3_step(u, dt, dx, kap0, cnt)
        elif method == "split":
            u = split_substep(u, dt, dx, kap0, cnt, rec)
        else:
            raise ValueError(method)
        if not _finite(u):
            status = "nonfinite at step %d" % k
            break
        if checkpoints and k in checkpoints:
            key = checkpoints[k]
            errs[key] = {"err": rel_err(u, refs[key]) if refs is not None else None, "step": k,
                         "wall_cum": time.perf_counter() - t0, "counts_cum": dict(cnt.c)}
        if wall_cap is not None and time.perf_counter() - t0 > wall_cap:
            status = "wall cap after step %d" % k
            break
    wall = time.perf_counter() - t0
    return {"method": method, "dt": dt, "n_steps": n_steps, "status": status, "errs": errs, "counts": dict(cnt.c),
            "wall_s": wall, "picard_updates_hist": {str(i): rec.count(i) for i in range(PIC_MAX + 1)} if rec else None,
            "u_end": u}


def run_rk3_own(U0, h, dx, kap0, checkpoints_t, refs=None, wall_cap=None):
    """RK3 at its own step h (= h_RK3) landing exactly on every checkpoint time (the last step before a checkpoint is
    shortened; E15 run_splitfree logic).  checkpoints_t: {time: key}; refs: {key: uref}."""
    cnt = Counter()
    u = U0.copy()
    t = 0.0
    errs = {}
    status = "ok"
    nst = 0
    t0 = time.perf_counter()
    for tc, key in sorted(checkpoints_t.items()):
        while t < tc * (1 - 1e-14):
            d = min(h, tc - t)
            if d < 1e-9 * h:
                break
            u = rk3_step(u, d, dx, kap0, cnt)
            t += d
            nst += 1
            if not _finite(u):
                status = "nonfinite at step %d" % nst
                break
            if wall_cap is not None and time.perf_counter() - t0 > wall_cap:
                status = "wall cap after step %d" % nst
                break
        if status != "ok":
            break
        errs[key] = {"err": rel_err(u, refs[key]) if refs is not None else None, "step": nst, "t": t,
                     "wall_cum": time.perf_counter() - t0, "counts_cum": dict(cnt.c)}
    return {"method": "rk3_own", "h": h, "n_steps": nst, "status": status, "errs": errs, "counts": dict(cnt.c),
            "wall_s": time.perf_counter() - t0}


def run_split_own(U0, T, dx, kap0, checkpoints_t=None, refs=None, wall_cap=None):
    """Corrected split at its own max step: acoustic CFL 0.9 recomputed every step, landing exactly on each checkpoint
    time (E15 run_splitfree logic: the last step before a checkpoint is shortened to land on it)."""
    cnt = Counter()
    rec = []
    u = U0.copy()
    t = 0.0
    cps = sorted(checkpoints_t.items()) if checkpoints_t else [(T, "end")]
    errs = {}
    status = "ok"
    nst = 0
    dts = []
    t0 = time.perf_counter()
    for tc, key in cps:
        while t < tc * (1 - 1e-14):
            d = min(dt_ac(u, dx), tc - t)
            if d < 1e-9 * dt_ac(u, dx):
                break
            u = split_substep(u, d, dx, kap0, cnt, rec)
            t += d
            nst += 1
            dts.append(d)
            if not _finite(u):
                status = "nonfinite at step %d" % nst
                break
            if wall_cap is not None and time.perf_counter() - t0 > wall_cap:
                status = "wall cap after step %d" % nst
                break
        if status != "ok":
            break
        errs[key] = {"err": rel_err(u, refs[key]) if refs is not None else None, "step": nst,
                     "wall_cum": time.perf_counter() - t0, "counts_cum": dict(cnt.c)}
    wall = time.perf_counter() - t0
    return {"method": "split_own", "n_steps": nst, "dt_mean": float(np.mean(dts)) if dts else None,
            "dt_min": float(np.min(dts)) if dts else None, "status": status, "errs": errs, "counts": dict(cnt.c),
            "wall_s": wall, "picard_updates_hist": {str(i): rec.count(i) for i in range(PIC_MAX + 1)} if rec else None}


def base_step(t_unit, h_max, even=False):
    """Largest step <= h_max that divides t_unit an integer number of times (even count if asked)."""
    n0 = int(math.ceil(t_unit / h_max - 1e-9))
    if even:
        n0 += n0 % 2
    return t_unit / n0, n0


def reference(U0, dx, kap0, h_rk3, t_unit, mults, cache=None, log=print):
    """RK3 (f_fast) at hb <= h_RK3/4 and 2 hb in lockstep; checkpoints at t = m * t_unit for every integer m in mults
    (hb divides t_unit, an even number of times).  e_ref = rel_err(u_{2hb}, u_{hb}) / 7 (order-3 Richardson).
    Returns ({m: (u_hb, e_ref)}, meta); cached to `cache` (.npz) and re-used only if t_unit, mults, h_rk3, kap0 match."""
    mults = sorted(set(int(m) for m in mults))
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        meta = d["meta"].item()
        if meta["mults"] == mults and meta["t_unit"] == t_unit and meta["h_rk3"] == h_rk3 and meta["kap0"] == kap0:
            return {m: (d["u_%d" % m], float(meta["e_ref"][str(m)])) for m in mults}, meta
    hb, n0 = base_step(t_unit, min(0.25 * h_rk3, t_unit / 8.0), even=True)     # <= h_RK3/4 and <= CFL 1/32
    idx = {m * n0: m for m in mults}
    nmax = max(idx)
    u4 = U0.copy(); u2 = U0.copy()
    out = {}
    t0 = time.perf_counter()
    for k in range(1, nmax + 1):
        u4 = rk3_step(u4, hb, dx, kap0, fast=True)
        if k % 2 == 0:
            u2 = rk3_step(u2, 2 * hb, dx, kap0, fast=True)
        if k in idx:
            out[idx[k]] = (u4.copy(), rel_err(u2, u4) / 7.0)
        if k % 500000 == 0:
            log("reference step %d / %d (%.0f s)" % (k, nmax, time.perf_counter() - t0))
            if not (_finite(u4) and _finite(u2)):
                raise FloatingPointError("reference non-finite at step %d" % k)
    meta = {"mults": mults, "t_unit": t_unit, "h_rk3": h_rk3, "kap0": kap0, "h_base": hb, "h_base_over_hrk3": hb / h_rk3,
            "n_base_steps": nmax, "e_ref": {str(m): out[m][1] for m in mults}, "wall_s": time.perf_counter() - t0,
            "f": "f_fast (refs only; = canonical f to round-off)", "fast_vs_canonical_relmax": check_fast(U0, dx, kap0)}
    if cache:
        np.savez(cache, meta=np.array(meta, dtype=object), **{"u_%d" % m: out[m][0] for m in mults})
    return out, meta
