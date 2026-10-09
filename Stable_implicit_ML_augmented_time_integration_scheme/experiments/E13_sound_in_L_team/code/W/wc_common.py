"""E13 PART_W copy of PART_C code/C/c_common.py (sha 70cd7a7d...): results -> results/W, log tag PART_W, set_weights
also accepts P5 (x^5 term of P) and ASSERTS q == 0 for every set except the relaxed one (PART_W machine check).
E13 PART_C common: paths, weight-set switching (in memory only), generic 1D wave/spot marches with a pluggable
L operator, and the linear prediction on the 3x3 Fourier symbols.

Builds on code/base (read-only): stepF (frozen-weight step variants), c4_step (Step1D, S0Rule, fgmres, Norm),
partC4 (symbols, companion, wave_state: exec'd from its source like partF_run does), lac1d (L_ac + elimination),
euler1d (WENO5-Z + HLLC f).  Production weights/formulas imported read-only from E8 via bc_common.

Weight sets (switched in memory in the imported production module e8_weights, never edited on disk):
  'B'       = option B (production), snapshot taken at import
  'relaxed' = E9 part-E degree-4 set (code/base/partE_res/partE_b4_4_0.json)
  dict      = {'n1','nn','nm','nd': coefficient lists, optional 'gamma'} (gamma changes E, P and the factor theta)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E13 = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = os.path.join(E13, "code", "base")
BASEE = os.path.join(E13, "code", "baseE")
for p in (BASE, BASEE):
    if p not in sys.path:
        sys.path.insert(0, p)
RES = os.path.join(E13, "results", "W")
os.makedirs(RES, exist_ok=True)

import stepF as SF  # noqa: E402
import lac1d as LA  # noqa: E402
sys.path.insert(0, os.path.join(E13, "code", "tools"))
import stop_rule  # noqa: E402

# USER RULING 2026-10-07 (binding): floor over passes only, accept on floor only if floor <= 1e-3 |G0|, else the step
# fails and the march ends.  Installed for every PART_C march.
SF.CS.S0Rule = stop_rule.RulingRule
STOP_RULE = "ruling 2026-10-07 (stop_rule.RulingRule)"

CS, EU, B = SF.CS, SF.EU, SF.B
W = B.W
_src = open(os.path.join(BASE, "partC4.py")).read().split("def march_wave")[0]
_ns = {"__file__": os.path.join(BASE, "partC4.py")}
exec(compile(_src, "partC4.py", "exec"), _ns)
wave_state, symbols, companion, pm = _ns["wave_state"], _ns["symbols"], _ns["companion"], _ns["pm"]
assert _ns["B"] is B

OPTB = {"n1": tuple(W.WNP1), "nn": tuple(W.WN), "nm": tuple(W.WNM1), "nd": tuple(W.WD), "gamma": float(W.GAMMA),
        "ECO": tuple(W.ECO), "PCO": tuple(W.PCO)}
RELAXED = {k: tuple(v) for k, v in json.load(open(os.path.join(BASE, "partE_res", "partE_b4_4_0.json")))["coeffs"].items()}
CURRENT = {"name": "B"}


def _E_P(g):
    E = [math.comb(5, k) * (-g) ** k for k in range(6)]
    ex = [1.0 / math.factorial(j) for j in range(12)]
    P = np.convolve(E, ex)[:5]
    return tuple(E), tuple(float(x) for x in P)


def set_weights(ws):
    """Install a weight set into the imported production weights module (memory only)."""
    if ws == "B":
        d, name = OPTB, "B"
    elif ws == "relaxed":
        d, name = dict(RELAXED, gamma=OPTB["gamma"]), "relaxed"
    else:
        d, name = ws, ws.get("name", "custom")
    g = float(d.get("gamma", OPTB["gamma"]))
    if abs(g - OPTB["gamma"]) < 1e-15:
        ECO, PCO = OPTB["ECO"], OPTB["PCO"]
    else:
        ECO, PCO = _E_P(g)
    W.WNP1, W.WN, W.WNM1, W.WD = (tuple(float(x) for x in d[k]) for k in ("n1", "nn", "nm", "nd"))
    P5 = float(d.get("P5", 0.0)) if isinstance(d, dict) else 0.0
    if P5 != 0.0:
        PCO = tuple(PCO) + (P5,)
    W.ECO, W.PCO = ECO, PCO
    B.GAMMA_W = g                     # theta of the five factor solves in M (Step1D.Minv reads B.GAMMA_W)
    CURRENT["name"] = name
    # self-check: joint order conditions with the installed set (lesson: weights switched in memory must be verified)
    chk = order_residual()
    assert chk < 1e-12, ("installed weights violate the joint order conditions", name, chk)
    if name != "relaxed":            # PART_W: every non-relaxed set used here must be steady-state preserving
        assert float(np.max(np.abs(q_poly()))) < 1e-12, ("q != 0 for weight set", name, q_poly().tolist())
    return name


def order_residual():
    import ewlib as L
    g = B.GAMMA_W
    deg = max(len(W.WNP1), len(W.WN), len(W.WNM1), len(W.WD)) - 1
    Lp = deg + 1
    c = np.zeros(4 * Lp)
    for i, cs in enumerate((W.WNP1, W.WN, W.WNM1, W.WD)):
        c[i * Lp:i * Lp + len(cs)] = cs
    A, b = L.conditions(g, deg)
    return float(np.max(np.abs(A @ c - b)))


def scalar_rho(zL, zN):
    r1, r2 = B.FM.scalar_roots(zL, zN)
    return np.maximum(np.abs(r1), np.abs(r2))


# ------------------------------------------------------------------------------------------- step with pluggable L
def make_step(base_cls, op_factory=None, name=None):
    """Subclass of a Step1D-derived class whose L operator (and its factor solve) comes from op_factory(bg)."""
    if op_factory is None:
        return base_cls

    class S(base_cls):
        def __init__(self, un, un1, fn, fn1, dt, dx, **k):
            super().__init__(un, un1, fn, fn1, dt, dx, **k)
            rho, u, p = EU.prim(un)
            self.ac = op_factory(LA.Background(rho, u, p, dx))
            self.L = self.ac.L
    S.__name__ = name or (base_cls.__name__ + "_op")
    return S


def step_frozen_un():
    return SF.make_step_g("un")


def s6_of(n_per):
    th = 2 * np.pi / n_per
    return (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0


def count_stops(rows):
    out = {"S0_rel1e-6": 0, "S0fix_10x_floor": 0, "S0fix_FAIL_floor": 0, "cap_hit": 0, "nonfinite": 0}
    for r in rows:
        out[r["stop"]] = out.get(r["stop"], 0) + 1
    return out


def summarise(rows):
    inner = [i for r in rows for i in r["inner_its_per_pass"]]
    return {"steps_done": len(rows),
            "inner_its_per_pass_mean": float(np.mean(inner)) if inner else None,
            "inner_its_per_pass_max": int(max(inner)) if inner else None,
            "passes_mean": float(np.mean([r["passes"] for r in rows])) if rows else None,
            "capped_steps": int(sum(r["capped"] for r in rows)), "stops": count_stops(rows),
            "final_G_over_G0_max": float(max(r["outer"][-1]["G_over_G0"] for r in rows if r["outer"])) if rows else None,
            "f_evals_per_step": float(np.mean([r["n_f"] for r in rows])) if rows else None,
            "f_calls_per_step_incl_FD_products": float(np.mean([r["n_f"] + r.get("nAf", 0) for r in rows])) if rows else None,
            "cg_its_mean_per_factor": float(np.mean([r["cg_its_mean_per_factor"] for r in rows])) if rows else None}


def march_wave(Step, y, Mach=0.0, direction=+1, n_per=16, N=64, amp=1e-4, nstep=20, wall=240, mfloor=1.0,
               op_factory=None, keep_vectors=False, pred_recon=EU.weno5z_left, k0=5, step_kw=None):
    """Sound wave (n_per cells per wavelength) travelling with (+1) or against (-1) a uniform flow at Mach `Mach`.
    y = c sigma6 dt/dx (acoustic y, the at-rest |z_L|), acoustic CFL = y / sigma6.  Doppler z_N ~ -i Mach y (against).
    Linear prediction: companion of the same step on the 3x3 Fourier symbols at the wave's bin, J from FD of the
    1D f with recon=pred_recon, L-hat from the operator in use."""
    dx = 1.0 / N
    c0 = 1.0
    s6 = s6_of(n_per)
    dt = y / s6 * dx / c0
    Uf = Mach * c0
    Ubg = EU.cons(np.ones(N), Uf * np.ones(N), 0.6 * np.ones(N))
    un1 = wave_state(N, dx, -dt, Uf, direction, amp, n_per)
    un = wave_state(N, dx, 0.0, Uf, direction, amp, n_per)
    kb = N // n_per
    rho, u, p = EU.prim(Ubg)
    bg = LA.Background(rho, u, p, dx)
    op = LA.Acoustic(bg) if op_factory is None else op_factory(bg)
    J, Lh = symbols(Ubg, dx, kb, op, amp=amp, recon=pred_recon)
    C = companion(J, Lh, dt)
    CKm = companion_K(J, Lh, Ksym(Ubg, dx, kb, op_factory), dt)
    vec0 = np.concatenate([np.fft.fft(un - Ubg, axis=1)[:, kb], np.fft.fft(un1 - Ubg, axis=1)[:, kb]])
    vec = vec0.copy()
    pa = [np.linalg.norm(vec[:3])]
    for _ in range(nstep):
        vec = C @ vec
        pa.append(np.linalg.norm(vec[:3]))
    pa = np.array(pa)
    vk = vec0.copy()
    pk = [np.linalg.norm(vk[:3])]
    for _ in range(nstep):
        vk = CKm @ vk
        pk.append(np.linalg.norm(vk[:3]))
    pk = np.array(pk)
    S = make_step(Step, op_factory)
    fn1, fn = EU.f_euler(un1, dx), EU.f_euler(un, dx)
    rows, amps, status, vecs = [], [np.linalg.norm(np.fft.fft(un - Ubg, axis=1)[:, kb])], "ok", []
    if keep_vectors:
        vecs.append(vec0.tolist())
    t0 = time.time()
    for n in range(nstep):
        if time.time() - t0 > wall:
            status = "wall limit after %d steps" % n
            break
        s = S(un, un1, fn, fn1, dt, dx, mfloor=mfloor, **(step_kw or {}))
        try:
            u1, f1, info = s.run()
        except Exception as ex:          # e.g. LinAlgError on a nonfinite Hessenberg
            status = "error at step %d: %r" % (n + 1, ex)
            break
        info["nAf"] = int(getattr(s, "nAf", 0))
        rows.append(info)
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (n + 1)
            break
        if info["stop"] == "S0fix_FAIL_floor":
            status = "failed_stop_rule at step %d" % (n + 1)
            break
        a = np.linalg.norm(np.fft.fft(u1 - Ubg, axis=1)[:, kb])
        amps.append(a)
        if keep_vectors:
            vecs.append(np.concatenate([np.fft.fft(u1 - Ubg, axis=1)[:, kb], np.fft.fft(un - Ubg, axis=1)[:, kb]]).tolist())
        if a > 1e3 * amps[0]:
            status = "grew > 1e3x at step %d" % (n + 1)
            break
        un1, fn1, un, fn = un, fn, u1, f1
    out = summarise(rows)
    out["wall_s"] = time.time() - t0
    out["f_evals_total"] = int(sum(r["n_f"] + r.get("nAf", 0) for r in rows))
    rat = np.array(amps[1:]) / np.array(amps[:-1])
    prat = pa[1:] / pa[:-1]
    xi = np.linalg.eigvals(C)
    out.update({"y": y, "Mach": Mach, "direction": "with" if direction > 0 else "against", "n_per": n_per, "N": N,
                "amp": amp, "dt": dt, "CFL_ac": y / s6, "CFL_conv": Uf * dt / dx, "Doppler_zN_abs": Mach * y,
                "status": status, "stop_rule": STOP_RULE, "absR_iy": float(abs(B.weights(1j * y)["R"])),
                "ratio_mean": float(np.mean(rat[k0:])) if len(rat) > k0 else None,
                "pred_ratio_mean": float(np.mean(prat[k0:len(rat)])) if len(rat) > k0 else float(np.mean(prat[k0:])),
                "pred_ratio_mean_full": float(np.mean(prat[k0:])),
                "companion_rho": float(np.max(np.abs(xi))), "weights": CURRENT["name"],
                "predK_ratio_mean": float(np.mean((pk[1:] / pk[:-1])[k0:max(len(rat), k0 + 1)])),
                "companionK_rho": float(np.max(np.abs(np.linalg.eigvals(CKm)))), "q4": float(q_poly()[4]),
                "ratios": rat.tolist(), "pred_ratios": prat.tolist()})
    out["ratio_vs_pred_rel"] = (out["ratio_mean"] / out["pred_ratio_mean"] - 1.0) if out["ratio_mean"] else None
    out["ratio_vs_predK_rel"] = (out["ratio_mean"] / out["predK_ratio_mean"] - 1.0) if out["ratio_mean"] else None
    # PASS uses the corrected (K-including) linear prediction; the E9 criterion (2% of the K-free one) also recorded
    out["PASS"] = bool(status == "ok" and out["capped_steps"] == 0 and out["ratio_vs_predK_rel"] is not None
                       and abs(out["ratio_vs_predK_rel"]) <= 0.02)
    out["PASS_E9_criterion"] = bool(status == "ok" and out["capped_steps"] == 0 and out["ratio_vs_pred_rel"] is not None
                                    and abs(out["ratio_vs_pred_rel"]) <= 0.02)
    if keep_vectors:
        out["vectors"] = [[[z.real, z.imag] for z in v] for v in np.array(vecs)]
        out["companion"] = [[[z.real, z.imag] for z in row] for row in C]
    return out


def spot_state(N, Mach, t, amp=0.2, w=0.05):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    U = Mach
    xx = (x - U * t) % 1.0
    d = np.minimum(np.abs(xx - 0.5), 1 - np.abs(xx - 0.5))
    return EU.cons(1 + amp * np.exp(-(d / w) ** 2), U * np.ones(N), 0.6 * np.ones(N))


def march_spot(Step, cfl_conv, Mach=0.3, N=128, nstep=20, wall=240, mfloor=1.0, op_factory=None, step_kw=None):
    dx = 1.0 / N
    dt = cfl_conv * dx / Mach
    un1, un = spot_state(N, Mach, -dt), spot_state(N, Mach, 0.0)
    S = make_step(Step, op_factory)
    fn1, fn = EU.f_euler(un1, dx), EU.f_euler(un, dx)
    rows, status = [], "ok"
    t0 = time.time()
    for n in range(nstep):
        if time.time() - t0 > wall:
            status = "wall limit after %d steps" % n
            break
        s = S(un, un1, fn, fn1, dt, dx, mfloor=mfloor, **(step_kw or {}))
        try:
            u1, f1, info = s.run()
        except Exception as ex:
            status = "error at step %d: %r" % (n + 1, ex)
            break
        info["nAf"] = int(getattr(s, "nAf", 0))
        rows.append(info)
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (n + 1)
            break
        if info["stop"] == "S0fix_FAIL_floor":
            status = "failed_stop_rule at step %d" % (n + 1)
            break
        un1, fn1, un, fn = un, fn, u1, f1
    out = summarise(rows)
    out["wall_s"] = time.time() - t0
    out["f_evals_total"] = int(sum(r["n_f"] + r.get("nAf", 0) for r in rows))
    out.update({"CFL_conv": cfl_conv, "Mach": Mach, "CFL_ac": cfl_conv / Mach, "dt": dt, "status": status, "stop_rule": STOP_RULE,
                "weights": CURRENT["name"]})
    if status == "ok":
        ex = spot_state(N, Mach, nstep * dt)
        r_, u_, p_ = EU.prim(un)
        out["rho_err_rel"] = float(np.linalg.norm(un[0] - ex[0]) / np.linalg.norm(ex[0] - 1))
        out["max_abs_p_minus_p0_over_p0"] = float(np.max(np.abs(p_ - 0.6)) / 0.6)
    out["PASS"] = bool(status == "ok" and out["capped_steps"] == 0)
    return out


# ------------------------------------------------------------------- the L(u_n) U term (U5 resolution, PART_C)
def q_poly():
    """q(x) = (E(x) - P(x))/x + n1(x) + nn(x) + nm(x) for the installed weights.  q == 0 means the step preserves any
    state U with f(U) = 0 exactly whatever L U is (option B: q == 0 identically).  Its coefficients 0..3 vanish by the
    m = 0 order conditions; q_4 is the steady-state defect."""
    n = 8
    E, P, q = np.zeros(n), np.zeros(n), np.zeros(n)
    E[:len(W.ECO)] = W.ECO
    P[:len(W.PCO)] = W.PCO
    q[:n - 1] = (E - P)[1:]
    for cs in (W.WNP1, W.WN, W.WNM1):
        q[:len(cs)] += cs
    return q


def Ksym(Ubg, dx, kb, op_factory=None, eps=1e-6):
    """Fourier symbol of K: delta -> d/d eps [ L_{U + eps delta} U ] at bin kb (L rebuilt at the perturbed state,
    applied to the fixed background U).  Zero at rest; O(Mach) in a moving gas."""
    N = Ubg.shape[1]
    x = (np.arange(N) + 0.5) * dx
    cosk = np.cos(2 * np.pi * kb * x)
    den = np.fft.fft(cosk)[kb]
    rho0, u0, p0 = EU.prim(Ubg)
    op0 = LA.Acoustic(LA.Background(rho0, u0, p0, dx)) if op_factory is None else op_factory(LA.Background(rho0, u0, p0, dx))
    L0U = op0.L(Ubg)
    K = np.zeros((3, 3), complex)
    for j in range(3):
        e = np.zeros((3, N)); e[j] = cosk
        r, u, p = EU.prim(Ubg + eps * e)
        bg = LA.Background(r, u, p, dx)
        op = LA.Acoustic(bg) if op_factory is None else op_factory(bg)
        K[:, j] = np.fft.fft((op.L(Ubg) - L0U) / eps, axis=1)[:, kb] / den
    return K


def companion_K(J, Lh, K, dt):
    """6x6 companion of the step INCLUDING the L(u_n) U term: rhs gains -q(X) dt K delta_n."""
    X, ZN, ZJ = dt * Lh, dt * (J - Lh), dt * J
    lhs = pm(W.ECO, X) - pm(W.WNP1, X) @ ZN - pm(W.WD, X) @ ZN @ ZJ
    A1 = np.linalg.solve(lhs, pm(W.PCO, X) + pm(W.WN, X) @ ZN - pm(list(q_poly()), X) @ (dt * K))
    A2 = np.linalg.solve(lhs, pm(W.WNM1, X) @ ZN)
    return np.block([[A1, A2], [np.eye(3), np.zeros((3, 3))]])


def dump(name, obj):
    p = os.path.join(RES, name)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    for attempt in range(20):          # Windows: the target can be briefly locked (indexer/AV) -> retry, never crash
        try:
            os.replace(tmp, p)
            return p
        except PermissionError:
            time.sleep(0.5 * (attempt + 1))
    raise PermissionError("dump: could not replace %s after 20 attempts" % p)


def log(text):
    with open(os.path.join(E13, "LOG.md"), "a", encoding="utf-8") as fh:
        fh.write("[%s] [PART_W] %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), text))
