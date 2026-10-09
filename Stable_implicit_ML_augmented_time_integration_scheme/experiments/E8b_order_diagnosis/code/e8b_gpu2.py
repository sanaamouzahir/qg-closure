"""E8b GPU job 2 (SPEC.md "Addendum 2, 2026-10-06", Parts 1-4).  Imports jax -> Slurm GPU jobs only, NEVER the login
node (--remaining / --groups import no jax).
    python e8b_gpu2.py --group <G>  |  --remaining  |  --groups
Imports READ-ONLY: E8 production code (via e8b_gpu._jax_imports, which redirects E8's module-level output paths to E8b
in memory), e8b_gpu (helpers, the FD slope variant = production Step8 unchanged), E9 Part A (e9a_gpu: its built sound
waves in E9 results/partA/states, its build entries and its per-step summariser; nothing is written into E9).

Part 1a  RK3 alone on the weak heater 128^3 (kappa0/100, original h_RK3): dt = 1, 2, 4, 8 h to t0 + 64 h; one-step RK3
         from u_n = E8b reference at t0 + 64 h.  References: plain RK3 at h/16 with Kahan (TwoSum) summation, and the E8b
         Richardson reference (compensated RK3 h/8 vs h/4, cached in results/refcache, A_j*.npy); their difference.
Part 1b  limiters OFF (clean switch: e2_wrapper.numerical_setup_for(limiters="off") pops the lane's positivity block,
         e2_wrapper.py:43-45; set through State.lane_limiters, e6_state.py:73 / :82, by an in-memory State subclass
         here).  New scheme (FD slope, |G| <= 1e-9 |G0|, cap 50) M = 1, 2, 4, 8 to t0 + 64 h + one-step; RK3 as in 1a;
         its own references (Kahan h/16; Richardson h/8 vs h/4 with estB against h/4 vs h/2), all with limiters off.
Part 2   Taylor-Green 128^3, M = 2, new scheme (production config, stop |G| <= 1e-9 |G0|, outer cap 50), 50 steps,
         twice (two processes); E8's march driver (accumulated RK3 reference at h_RK3).  RK3's own error: RK3 at h_RK3
         from the same u_n vs Kahan RK3 h/4 Richardson against h/2, at the scheme's step times.
Part 3   E9 sound waves (16 and 4 cells per wavelength, kappa0 = 0, 64^3, amplitude 1e-4), y = 0.35, 0.7, 1.5, 3,
         20 steps: chord-matrix products by forward-mode AD (J v = jvp(f, u_n, v), J(J v) = jvp(f, u_n, J v)) vs FD
         (production).  FD cells taken from E9's entries when they exist at the same y, else run here.
Part 4   conduction bump on a hot background (64^3): T_bg = max T of the stored weak-heater 64^3 state, p = its median,
         Gaussian bump peak 4 T_bg, sigma = 6 cells, rest gas, heater kappa, heater source off; RK3 conduction and
         acoustic steps; if conduction is not the smaller, stop; else M = 20, 30, 50, 100 x h_cond, 50 steps, S0.
"""
import argparse
import copy
import gc
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e8b_gpu as G                                         # read-only import of the first E8b job's helpers

E8B = G.E8B
EXPS = os.path.dirname(E8B)
E9A_CODE = os.path.join(EXPS, "E9_sound_in_L", "code", "partA")
E9A_STATES = os.path.join(EXPS, "E9_sound_in_L", "results", "partA", "states")
E9A_ENT = os.path.join(EXPS, "E9_sound_in_L", "results", "partA", "entries")
STATES2 = os.path.join(G.RES, "states")
CACHE = G.CACHE

P1_M = (1, 2, 4, 8)
P1A_LOCAL_M = (1, 2, 4, 8, 16, 32, 64)
P1B_LOCAL_M = (1, 2, 4, 8)
JN = 64
P3_NS = (16, 4)
P3_Y = (0.35, 0.7, 1.5, 3.0)
P3_STEPS = 20
P4_M = (20, 30, 50, 100)
P4_STEPS = 50
P2_STEPS = 50


def ytag(y):
    return ("%g" % y).replace(".", "p")


def plan():
    g = [("P1a", ["P1a|ref16", "P1a|rk3"]),
         ("P1b", ["P1b|ref", "P1b|rk3", "P1b|local|FD"] + ["P1b|FD|M%d" % m for m in P1_M]),
         ("P2r1", ["P2|run1"]), ("P2r2", ["P2|run2"]), ("P2rk", ["P2|rk3own"])]
    for n in P3_NS:
        g.append(("P3_n%d" % n, ["P3|n%d|%s|y%s" % (n, v, ytag(y)) for y in P3_Y for v in ("EX", "FD")]))
    g.append(("P4", ["P4|build"] + ["P4|M%d" % m for m in P4_M]))
    return g


def remaining():
    return sum(0 if G.done(e) else 1 for _, ents in plan() for e in ents)


def _imports():
    global np, P, C, S6, S8, WK, E, jax, jnp, f_, _n2, ST, E9A, E8_STATES_ORIG
    G._jax_imports()
    np, P, C, S6, S8, WK, E, jax, jnp, f_, _n2 = (G.np, G.P, G.C, G.S6, G.S8, G.WK, G.E, G.jax, G.jnp, G.f_, G._n2)
    import e6_state as ST
    E8_STATES_ORIG = P.E8_STATES
    sys.path.insert(0, E9A_CODE)
    import e9a_gpu as E9A                                   # only summarise_march and constants are used (no writes)
    for n in P3_NS:
        ST.STATES["WAVEn%d" % n] = {"source": "e8", "limiters": "on", "heater": False}
    ST.STATES["HOTCOND"] = {"source": "e8", "limiters": "on", "heater": False}


# ------------------------------------------------------------------------------------------------ helpers
def kmarch(cx, u0, nh, h, k, keep):
    """Compensated SSP-RK3 at h/k from u0 over nh h; host copies at j in keep (j counted in h from u0)."""
    f = cx.ops.RC.f

    def step(hi, lo, dt):
        k0 = f(hi + lo)
        k1 = f(hi + (lo + dt * k0))
        k2 = f(hi + (lo + 0.25 * dt * (k0 + k1)))
        inc = (dt / 6.0) * (k0 + k1 + 4.0 * k2)
        s = hi + inc
        bb = s - hi
        err = (hi - (s - bb)) + (inc - bb)
        lo = lo + err
        s2 = s + lo
        lo = lo - (s2 - s)
        return s2, lo
    stepj = jax.jit(step)
    hi, lo = u0, jnp.zeros_like(u0)
    out = {0: np.asarray(u0)} if 0 in keep else {}
    for j in range(1, nh + 1):
        for _ in range(k):
            hi, lo = stepj(hi, lo, h / k)
        if j in keep:
            out[j] = np.asarray(S6.sync(hi + lo))
            if not np.isfinite(out[j]).all():
                raise FloatingPointError("Kahan march non-finite at j=%d (h/%d)" % (j, k))
    return out


def save(tag, j, arr):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "%s_j%04d.npy" % (tag, j))
    np.save(p + ".tmp.npy", arr)
    os.replace(p + ".tmp.npy", p)


def ld(tag, j):
    return jnp.asarray(np.load(os.path.join(CACHE, "%s_j%04d.npy" % (tag, j))))


def slopes(errs, Ms):
    return [math.log(b / a) / math.log(mb / ma) if (a and b and a > 0 and b > 0) else None
            for a, b, ma, mb in zip(errs[:-1], errs[1:], Ms[:-1], Ms[1:])]


def ctx_limiters_off(state, grid, variant):
    """WK.Ctx with State.lane_limiters = 'off' (in-memory State subclass; e2_wrapper pops the positivity block)."""
    orig = ST.State

    class OffState(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.lane_limiters_registry = self.lane_limiters
            self.lane_limiters = "off"
    ST.State = OffState
    try:
        cx = WK.Ctx(state, grid, variant)
    finally:
        ST.State = orig
    from e2_wrapper import positivity_readback
    try:
        rb = positivity_readback(cx.ops.RC)
    except Exception as ex:
        rb = "readback failed: %s" % ex
    cx.limiter_info = {"lane_limiters": cx.S.lane_limiters, "registry": cx.S.lane_limiters_registry,
                       "positivity_readback_as_parsed": rb,
                       "switch": "e2_wrapper.py:43-45 numerical_setup_for(limiters='off') pops conservatives.positivity; "
                                 "value passed by e6_state.py:82 (State.residual) from State.lane_limiters (e6_state.py:73),"
                                 " set to 'off' by e8b_gpu2.ctx_limiters_off"}
    return cx


def rk3_tests(cx, refs, local_refs, Ms_local, jn):
    """RK3 alone (production cx.rk3, plain summation): global dt = M h from u0 to t0 + 64 h; one step from u_n."""
    h, u0 = cx.S.h_rk3, cx.S.u
    glob = {}
    for M in P1_M:
        u = cx.march_rk3(u0, 64 // M, M * h)
        d = {"steps": 64 // M, "finite": bool(S6._isfin(u))}
        for nm, R in refs.items():
            d["err_vs_" + nm] = S6.Norm(R)(u - R) if d["finite"] else None
        glob[str(M)] = d
    loc = {}
    un = local_refs["start"]
    for M in Ms_local:
        u1 = cx.rk3(un, M * h)
        d = {"finite": bool(S6._isfin(u1))}
        for nm, Rf in local_refs["targets"].items():
            R = Rf(jn + M)
            d["err_vs_" + nm] = S6.Norm(R)(u1 - R) if d["finite"] else None
        loc[str(M)] = d
    out = {"global": glob, "local": loc}
    for nm in refs:
        out["global_slopes_vs_" + nm] = slopes([glob[str(m)]["err_vs_" + nm] for m in P1_M], P1_M)
    for nm in local_refs["targets"]:
        out["local_slopes_vs_" + nm] = slopes([loc[str(m)]["err_vs_" + nm] for m in Ms_local], list(Ms_local))
    return out


# ------------------------------------------------------------------------------------------------ Part 1a
def run_P1a_ref16(cx):
    h, u0 = cx.S.h_rk3, cx.S.u
    t0 = time.perf_counter()
    g = kmarch(cx, u0, 64, h, 16, {64})
    save("P1a16", 64, g[64])
    uA = ld("A", JN)                                          # E8b reference at t0 + 64 h (start of the one-step test)
    keep = {m for m in P1A_LOCAL_M}
    l = kmarch(cx, uA, max(P1A_LOCAL_M), h, 16, keep)
    for m in keep:
        save("P1aL16", JN + m, l[m])
    diff = {}
    for j, arr in [(64, g[64])] + [(JN + m, l[m]) for m in sorted(keep)]:
        RA = ld("A", j)
        diff[str(j)] = S6.Norm(RA)(jnp.asarray(arr) - RA)
    estA = {str(j): v for j, v in json.load(open(G.epath("A|ref")))["row"]["est"].items()}
    return {"status": "ok", "reference": "plain RK3 at h/16 with Kahan (TwoSum) summation; global from u0, one-step "
            "from the E8b reference at t0 + 64 h", "diff_vs_E8b_richardson_scheme_norm": diff,
            "E8b_richardson_est": {j: estA.get(j) for j in diff}, "h_rk3": h, "wall_s": time.perf_counter() - t0,
            "t_f_ms": cx.t_f}


def run_P1a_rk3(cx):
    refs = {"kahan16": ld("P1a16", 64), "richardson": ld("A", 64)}
    local = {"start": ld("A", JN), "targets": {"kahan16": lambda j: ld("P1aL16", j), "richardson": lambda j: ld("A", j)}}
    out = rk3_tests(cx, refs, local, P1A_LOCAL_M, JN)
    out.update({"status": "ok", "t_f_ms": cx.t_f, "h_rk3": cx.S.h_rk3,
                "max_abs_lambda_L_E8b": json.load(open(G.epath("A|ref")))["row"]["max_abs_lambda_L"]})
    return out


# ------------------------------------------------------------------------------------------------ Part 1b
def run_P1b_ref(cx):
    h, u0 = cx.S.h_rk3, cx.S.u
    t0 = time.perf_counter()
    keep = {0, 64} | set(P1_M) | {JN + s * m for m in P1B_LOCAL_M for s in (-1, 1)}
    mk = {k: kmarch(cx, u0, JN + max(P1B_LOCAL_M), h, k, keep) for k in (16, 8, 4, 2)}
    est = {}
    for j in sorted(keep):
        f8, f4, f2, f16 = mk[8][j], mk[4][j], mk[2][j], mk[16][j]
        R = f8 + (f8 - f4) / 7.0
        R4 = f4 + (f4 - f2) / 7.0
        save("P1b", j, R)
        save("P1b16", j, f16)
        nrm = S6.Norm(jnp.asarray(R))
        est[str(j)] = {"estA": nrm(jnp.asarray((f8 - f4) / 7.0)), "estB": nrm(jnp.asarray(R - R4)),
                       "kahan16_minus_richardson": nrm(jnp.asarray(f16 - R))}
    spec = {}
    for nm, j in (("t0", 0), ("t_end", JN + max(P1B_LOCAL_M))):
        u = ld("P1b", j)
        r = WK._arnoldi_ritz(lambda v: cx.ops._jG(u, v), u, 40, 7001)
        spec[nm] = {k: r[k] for k in ("extreme", "extreme_abs", "extreme_rel_residual")}
    return {"status": "ok", "limiters": cx.limiter_info, "est": est, "L_spectrum_arnoldi40": spec,
            "max_abs_lambda_L": max(spec[n]["extreme_abs"] for n in spec), "h_rk3": h,
            "reference": "compensated RK3 h/8 Richardson p=3 vs h/4 (estB vs h/4,h/2) and Kahan RK3 h/16; limiters off",
            "wall_s": time.perf_counter() - t0, "t_f_ms": cx.t_f, "unit": cx.unit}


def run_P1b_rk3(cx):
    refs = {"kahan16": ld("P1b16", 64), "richardson": ld("P1b", 64)}
    local = {"start": ld("P1b", JN), "targets": {"kahan16": lambda j: ld("P1b16", j), "richardson": lambda j: ld("P1b", j)}}
    out = rk3_tests(cx, refs, local, P1B_LOCAL_M, JN)
    out.update({"status": "ok", "limiters": cx.limiter_info, "t_f_ms": cx.t_f})
    return out


def ref_est_P1b(j):
    return json.load(open(G.epath("P1b|ref")))["row"]["est"][str(j)]


def run_P1b_global(cx, M):
    h, u0 = cx.S.h_rk3, cx.S.u
    cls = G.make_variant("FD")
    cfg = P.cfg(P.NEW, arm="T9", outer_cap=50)
    hist = cx.start_hist(u0, ld("P1b", M))
    Rend = ld("P1b", 64)
    nref = S6.Norm(Rend)
    steps, u = [], None
    nst = 64 // M - 1
    t0 = time.perf_counter()
    for _ in range(nst):
        u1, f1, info, st = G.one_step(cx, cls, hist, M * h, cfg)
        steps.append(dict(G.step_summary(info, st), phys=info.get("phys_u_next")))
        if not bool(S6._isfin(u1)):
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1, "fn": f1}
        u = u1
        gc.collect()
    fin = u is not None and len(steps) == nst
    es = ref_est_P1b(64)
    lam = json.load(open(G.epath("P1b|ref")))["row"]["max_abs_lambda_L"]
    return {"status": "ok" if fin else "nonfinite", "slope": "FD", "M": M, "steps_after_start": nst,
            "err_end": nref(u - Rend) if fin else None, "ref_estA": es["estA"], "ref_estB": es["estB"],
            "max_x": lam * M * h, "passes": [s["passes"] for s in steps],
            "passes_mean": float(np.mean([s["passes"] for s in steps])) if steps else None,
            "n_capped": sum(s["capped"] for s in steps), "n_stalled": sum(s["stalled"] for s in steps),
            "n_not_ok": sum(s["status"] != "ok" for s in steps),
            "n_nonfinite": sum(s["status"] == "nonfinite" for s in steps) + (0 if fin else 1),
            "max_G_final_over_G0": max((s["G_final_over_G0"] or 0) for s in steps) if steps else None,
            "steps": steps, "limiters": cx.limiter_info, "wall_s": time.perf_counter() - t0}


def run_P1b_local(cx):
    h = cx.S.h_rk3
    cls = G.make_variant("FD")
    cfg = P.cfg(P.NEW, arm="T9", outer_cap=50)
    per = {}
    for M in P1B_LOCAL_M:
        hist = cx.start_hist(ld("P1b", JN - M), ld("P1b", JN))
        u1, _, info, st = G.one_step(cx, cls, hist, M * h, cfg)
        R = ld("P1b", JN + M)
        es = ref_est_P1b(JN + M)
        per[str(M)] = dict(G.step_summary(info, st), err=S6.Norm(R)(u1 - R) if bool(S6._isfin(u1)) else None,
                           ref_estA=es["estA"], ref_estB=es["estB"])
    return {"status": "ok", "per_M": per, "slopes": slopes([per[str(m)]["err"] for m in P1B_LOCAL_M], P1B_LOCAL_M),
            "t_n_over_h": JN, "limiters": cx.limiter_info}


# ------------------------------------------------------------------------------------------------ Part 2
def run_P2(cx, tag):
    e = {"entry_id": "E8b2|P2|%s" % tag, "kind": "MARCH", "h_mult": 2.0, "nsteps": P2_STEPS,
         "cfg": P.cfg(P.NEW, arm="T9", outer_cap=50), "section": "E8b addendum 2, part 2", "label": "TGVr_128 M=2 T9"}
    row, extra = WK.run_march(cx, e)
    keep = ("step", "finite", "status", "stop_fired", "passes", "inner_its_per_pass", "capped", "stalled",
            "G_final_over_G0", "step_err", "step_err_refnorm", "err_ratio", "rk3_ref_err_est", "n_f", "t_step_s")
    row["per_step"] = [{k: s.get(k) for k in keep} for s in row.get("steps", [])]
    row["extra"] = extra
    row["host"] = os.uname().nodename if hasattr(os, "uname") else None
    row["device"] = str(jax.devices()[0].device_kind)
    return row


def run_P2_rk3own(cx):
    M, h = 2, cx.S.h_rk3
    un = cx.march_rk3(cx.S.u, 2, h)                           # the same u_n as E8's march driver (ns = 2, hs = h)
    nh = M * P2_STEPS
    keep = set(range(M, nh + 1, M))
    f4 = kmarch(cx, un, nh, h, 4, keep)
    f2 = kmarch(cx, un, nh, h, 2, keep)
    u = un
    per = []
    for k in range(1, P2_STEPS + 1):
        u = cx.march_rk3(u, M, h)
        j = M * k
        R = f4[j] + (f4[j] - f2[j]) / 7.0
        nR = S6.Norm(jnp.asarray(R))
        per.append({"step": k, "rk3_err_refnorm": nR(u - jnp.asarray(R)),
                    "ref_estA": nR(jnp.asarray((f4[j] - f2[j]) / 7.0))})
    for a, b in zip(per[:-1], per[1:]):
        b["rk3_err_ratio"] = b["rk3_err_refnorm"] / a["rk3_err_refnorm"] if a["rk3_err_refnorm"] else None
    return {"status": "ok", "per_step": per, "reference": "Kahan RK3 h/4, Richardson p=3 vs h/2, from the same u_n",
            "t_f_ms": cx.t_f}


# ------------------------------------------------------------------------------------------------ Part 3
def make_exact_products():
    base = S8.Step8

    class Step8ExactA(base):
        """Production Step8 (FD slope) with the chord-matrix products by forward-mode AD at u_n: J v = jvp(f, u_n, v);
        A then forms J(J v) = jvp(f, u_n, J v) through the same method.  Only jfd_n changes."""
        nj = 0

        def jfd_n(self, v):
            self.nj += 1
            return self.ops._jC(self.un, v)
    return Step8ExactA


def e9_fd_entry(n, y):
    p = os.path.join(E9A_ENT, "A1__n%d__y%s.json" % (n, ytag(y)))
    if os.path.exists(p):
        r = json.load(open(p))["row"]
        if r.get("status") in ("ok", "not_converged", "nonfinite") and r.get("per_step"):
            return p, r
    return None, None


def run_P3(cx, n, var, y):
    b = json.load(open(os.path.join(E9A_ENT, "A1__build__n%d.json" % n)))["row"]
    M = y / b["y1_arnoldi"]
    if var == "FD":
        p, r = e9_fd_entry(n, y)
        if r is not None:
            return {"status": "from_E9", "source": p, "n": n, "y": y, "M": r.get("M"), "per_step": r["per_step"],
                    "n_steps_done": r.get("n_steps_done"), "run_status": r.get("status"), "fail_flag": r.get("fail_flag")}
    e = {"entry_id": "E8b2|P3|n%d|%s|y%s" % (n, var, ytag(y)), "kind": "MARCH", "h_mult": M, "cfg": P.cfg(P.NEW),
         "nsteps": P3_STEPS, "wave": True, "section": "E8b addendum 2, part 3", "label": "wave n=%d y=%g %s" % (n, y, var)}
    orig = S8.Step8
    if var == "EX":
        S8.Step8 = make_exact_products()
    try:
        row, extra = WK.run_march(cx, e)
    finally:
        S8.Step8 = orig
    per = E9A.summarise_march(row, b["p0"])
    row.update({"n": n, "y": y, "M": M, "y1_arnoldi": b["y1_arnoldi"], "products": "jvp (AD)" if var == "EX" else "FD",
                "per_step": per, "extra": extra,
                "fail_flag": bool(any(q["capped"] or q["over50"] or not q["finite"] for q in per) or len(per) < P3_STEPS)})
    return row


# ------------------------------------------------------------------------------------------------ Part 4
def build_hotcond():
    """Copy of e8_worker.build_one, 'COND' branch (E8 sha in PROVENANCE), with T_bg = max T (core) of the base state
    instead of its median, written to E8b results/states (P.E8_STATES redirected in memory)."""
    P.E8_STATES = E8_STATES_ORIG
    B = ST.State("Q1a", 64)
    P.E8_STATES = STATES2
    name, grid = "HOTCOND", 64
    case, num = copy.deepcopy(B.case), copy.deepcopy(B.num)
    eos = case["material_properties"]["equation_of_state"]
    g, R = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    ub = np.asarray(B.u)
    rho_b, _, p_b, T_b = (np.asarray(x) for x in WK._prims(ub, g, R))
    xs, dxs, Ls = zip(*[WK._centers(case, ax, grid) for ax in ("x", "y", "z")])
    changes = {}
    Tbg, pbg = float(np.max(T_b)), float(np.median(p_b))
    sig = 6.0 * dxs[0]
    cx_ = [float(xx[0] - 0.5 * d + 0.5 * L) for xx, d, L in zip(xs, dxs, Ls)]
    r2 = ((xs[0] - cx_[0]) ** 2)[:, None, None] + ((xs[1] - cx_[1]) ** 2)[None, :, None] + \
        ((xs[2] - cx_[2]) ** 2)[None, None, :]
    T = Tbg * (1.0 + 3.0 * np.exp(-r2 / (2.0 * sig ** 2)))
    rho = pbg / (R * T)
    u = np.stack([rho, 0 * rho, 0 * rho, 0 * rho, pbg / (g - 1.0) + 0 * rho])
    af = num.get("active_forcings")
    if isinstance(af, dict):
        changes["active_forcings_original"] = copy.deepcopy(af)
        for kk, vv in af.items():
            if vv is True:
                af[kk] = False
    desc = {"T_background": Tbg, "T_background_rule": "max T of Q1a_64 (core)", "T_median_base": float(np.median(T_b)),
            "p_uniform": pbg, "p_rule": "median p of Q1a_64", "peak_over_background": 4.0, "sigma_cells": 6.0,
            "center": cx_, "kappa": case["material_properties"]["transport"]["thermal_conductivity"]}
    rho_, vel_, p_, T_ = WK._prims(u, g, R)
    cmax = float(np.max(np.sqrt(g * p_ / rho_) + np.max(np.abs(vel_), axis=0)))
    h_ac = 0.9 * min(dxs) / cmax
    meta0 = {"t": 0.0, "h_RK3": h_ac, "lane_limiters": B.meta.get("lane_limiters"), "synthetic": name,
             "base_state": "Q1a_64", "desc": desc, "changes": changes}
    WK._write_state(name, grid, u, case, num, meta0)
    S = ST.State(name, grid)
    ops = C.Ops(S)
    assert ops.sc is not None, ops.scalar_error
    uj = S.u
    pw = C.K2.power_iteration(lambda v: ops._jG(uj, v), E.random_unit(uj.shape, 5903), rtol=1e-3, maxit=300)
    lam = pw.get("lambda")
    lam_re = lam.get("re") if isinstance(lam, dict) else pw.get("rq")
    h_cond = 0.9 * 2.51 / abs(float(lam_re))
    srcs = {"acoustic_CFL0.9": h_ac, "cmax": cmax, "lambda_max_JG": lam_re, "conduction_RK3_0.9x2.51/|lambda|": h_cond,
            "power_status": pw.get("status"), "power_its": pw.get("its")}
    cond_smaller = bool(h_cond < h_ac)
    h = h_cond if cond_smaller else h_ac
    meta = dict(meta0, h_RK3=h, h_RK3_sources=srcs)
    WK._write_state(name, grid, u, case, num, meta)
    S = ST.State(name, grid)
    ops = C.Ops(S)
    uj = S.u
    fC = S6.sync(ops._f(uj))
    d = ST.state_dir(name, grid)
    pf = os.path.join(d, "output", "f_C_lane.npy")
    np.save(pf + ".tmp.npy", np.asarray(fC))
    os.replace(pf + ".tmp.npy", pf)
    out = {"status": "ok" if cond_smaller else "stopped:conduction_step_not_smaller", "h_cond": h_cond, "h_ac": h_ac,
           "h_RK3_used": h, "h_sources": srcs, "desc": desc, "changes": changes, "dir": d}
    if cond_smaller:
        unl2 = f_(_n2(uj))
        g0 = S6.sync(ops._fG(uj))
        rL = WK._arnoldi_ritz(lambda v: ops._jG(uj, v), uj, 40, 7001)
        rN = WK._arnoldi_ritz(lambda v: WK.fd_prod(ops._f, uj, fC, v, unl2) - WK.fd_prod(ops._fG, uj, g0, v, unl2),
                              uj, 40, 7001)
        out["lambda_L"] = {k: rL[k] for k in ("extreme", "extreme_abs", "extreme_rel_residual")}
        out["lambda_N"] = {k: rN[k] for k in ("extreme", "extreme_abs", "extreme_rel_residual")}
        out["z_at_M"] = {str(m): {"z_L": [m * h * rL["extreme"][0], m * h * rL["extreme"][1]],
                                  "abs_z_N_max": m * h * rN["extreme_abs"]} for m in P4_M}
    return out


def run_P4(cx, M):
    e = {"entry_id": "E8b2|P4|M%d" % M, "kind": "MARCH", "h_mult": float(M), "cfg": P.cfg(P.NEW), "nsteps": P4_STEPS,
         "section": "E8b addendum 2, part 4", "label": "hot conduction bump M=%d" % M}
    row, extra = WK.run_march(cx, e)
    keep = ("step", "finite", "status", "stop_fired", "passes", "inner_its_per_pass", "capped", "stalled",
            "G_final_over_G0", "step_err", "step_err_refnorm", "err_ratio", "rk3_ref_err_est", "phys_u_next")
    row["per_step"] = [{k: s.get(k) for k in keep} for s in row.get("steps", [])]
    row["extra"] = extra
    b = json.load(open(G.epath("P4|build")))["row"]
    row["z_at_M"] = b.get("z_at_M", {}).get(str(M))
    return row


# ------------------------------------------------------------------------------------------------ groups
def run_group(g):
    ents = dict(plan())[g]
    if all(G.done(e) for e in ents):
        return
    guard = float(os.environ.get("E8B_GUARD_S", "19800"))
    tj = float(os.environ.get("E8B_JOB_T0", time.time()))
    _imports()
    E.assert_l40s()
    try:
        if g == "P1a":
            cx = WK.Ctx("Q1a", 128, "kappa/100")
        elif g == "P1b":
            cx = ctx_limiters_off("Q1a", 128, "kappa/100")
        elif g.startswith("P2"):
            cx = WK.Ctx("TGVr", 128)
        elif g.startswith("P3_n"):
            P.E8_STATES = E9A_STATES                         # read-only: E9's built waves
            cx = WK.Ctx("WAVEn%d" % int(g[4:]), 64)
        elif g == "P4":
            cx = None
        else:
            raise ValueError(g)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not G.done(e):
                G.write(e, {"status": "error:context:%s" % type(ex).__name__, "error": E.short_error(ex),
                            "traceback": tb[-3000:]})
        return
    for e in ents:
        if G.done(e):
            continue
        if time.time() - tj > guard:
            G.log("guard reached before %s: leaving it to the successor job" % e)
            return
        G.log("start %s" % e)
        p = e.split("|")
        if e == "P1a|ref16":
            row = G.guarded(run_P1a_ref16, cx)
        elif e == "P1a|rk3":
            row = G.guarded(run_P1a_rk3, cx)
        elif e == "P1b|ref":
            row = G.guarded(run_P1b_ref, cx)
        elif p[0] == "P1b":
            if not G.ref_ok("P1b"):
                row = {"status": "not_run:reference_missing"}
            elif e == "P1b|rk3":
                row = G.guarded(run_P1b_rk3, cx)
            elif e == "P1b|local|FD":
                row = G.guarded(run_P1b_local, cx)
            else:
                row = G.guarded(run_P1b_global, cx, int(p[2][1:]))
        elif e in ("P2|run1", "P2|run2"):
            row = G.guarded(run_P2, cx, p[1])
        elif e == "P2|rk3own":
            row = G.guarded(run_P2_rk3own, cx)
        elif p[0] == "P3":
            row = G.guarded(run_P3, cx, int(p[1][1:]), p[2], float(p[3][1:].replace("p", ".")))
        elif e == "P4|build":
            P.E8_STATES = STATES2
            row = G.guarded(build_hotcond)
        elif p[0] == "P4":
            b = json.load(open(G.epath("P4|build")))["row"] if G.done("P4|build") else {}
            if b.get("status") != "ok":
                row = {"status": "not_run:%s" % b.get("status", "build_missing")}
            else:
                if cx is None:
                    P.E8_STATES = STATES2
                    cx = WK.Ctx("HOTCOND", 64)
                row = G.guarded(run_P4, cx, int(p[1][1:]))
        else:
            raise ValueError(e)
        if cx is not None:
            row.setdefault("unit", cx.unit)
        G.write(e, row)
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
        return
    if a.groups:
        print(" ".join(g for g, _ in plan()))
        return
    run_group(a.group)


if __name__ == "__main__":
    main()
