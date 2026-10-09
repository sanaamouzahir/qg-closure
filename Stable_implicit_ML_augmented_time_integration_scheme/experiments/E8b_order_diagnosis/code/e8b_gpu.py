"""E8b GPU job (SPEC.md "Addendum, 2026-10-06", Parts A-D).  Imports jax -> Slurm GPU jobs only, NEVER the login node.
    python e8b_gpu.py --group <G>        run every unrecorded entry of group G (one Ctx per group)
    python e8b_gpu.py --remaining        number of unrecorded entries (no jax import)
Groups (run in this order by e8b_chain.slurm): D_Q1a_128 D_H1_128 D_TGVr_128 D_B2_64 D_B2_128 C A B A2.

E8 code is imported READ-ONLY from ../../E8_implicit_slope_first_march/code (production Step8, Ctx, helpers).  The E8
module-level output paths are redirected IN MEMORY to E8b (nothing is ever written into E8's folders).

Slope variants: a subclass of e8_step.Step8 that overrides ONLY the J f(u) line of Step8.Geval (e8_step.py:186-188):
  FD  production: e = 1e-7 (1 + |u|_2)/|f(u)|_2, J f = (f(u + e f) - f(u))/e        (2 f per residual)
  EX  exact: J f = ops._jC(u, f(u)) = jax.jvp of f with the stable WENO tangent    (f + JVP per residual)
  CD  central: e = 1e-5 (1 + |u|_2)/|f(u)|_2, J f = (f(u + e f) - f(u - e f))/(2e)   (3 f per residual)
  The chord-matrix products (Step8.jfd_n / A) stay FD (production) in every variant.
Reference for Parts A and B: RK3 (the e6_core.make_rk3 SSP-RK3, written u + dt/6 (k0 + k1 + 4 k2)) at h/8, Richardson
p = 3 against h/4, the state accumulated with compensated (TwoSum / Kahan) summation.  Its own error in the scheme norm
(Norm(u_ref): RMS over the 5 fields of RMS over cells of x / max|u_ref,field|):
  estA = |fine(h/8) - coarse(h/4)| / 7       (error of the un-extrapolated fine march; conservative)
  estB = |R(h/8,h/4) - R(h/4,h/2)|            (error of the coarser Richardson value; bounds R's error)
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E8B = os.path.dirname(HERE)
E8_CODE = os.path.join(os.path.dirname(E8B), "E8_implicit_slope_first_march", "code")
RES = os.path.join(E8B, "results")
ENT = os.path.join(RES, "entries")
CACHE = os.path.join(RES, "refcache")
LOGS = os.path.join(E8B, "logs")

A1_M, A2_M, B_M, C_M = (1, 2, 4, 8), (8, 16, 32, 64), (1, 2, 4, 8), (10, 20, 30)
A_LOCAL_M = (1, 2, 4, 8, 16, 32, 64)
A_JN, B_JN = 64, 8
D_STATES = (("Q1a", 128, 20.0), ("H1", 128, 20.0), ("TGVr", 128, 1.0), ("B2", 64, 1.0), ("B2", 128, 1.0))


def plan():
    g = []
    for st, gr, M in D_STATES:
        g.append(("D_%s_%d" % (st, gr), ["D|%s_%d" % (st, gr)]))
    g.append(("C", ["C|M%d" % m for m in C_M]))
    g.append(("A", ["A|ref", "A|local|EX", "A|local|FD"] + ["A1|%s|M%d" % (v, m) for v in ("EX", "FD") for m in A1_M]))
    g.append(("B", ["B|ref", "B|local|EX", "B|local|FD"] + ["B|%s|M%d" % (v, m) for v in ("EX", "FD") for m in B_M]))
    g.append(("A2", ["A|ref"] + ["A2|%s|M%d" % (v, m) for v in ("EX", "FD") for m in A2_M]))
    return g


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    seen = set()
    n = 0
    for _, ents in plan():
        for e in ents:
            if e not in seen:
                seen.add(e)
                n += 0 if done(e) else 1
    return n


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


# ================================================================================================ jax part
def _jax_imports():
    global np, P, C, S6, S8, WK, E, jax, jnp, FM, f_, _n2
    sys.path.insert(0, E8_CODE)
    import numpy as np
    import e8_paths as P
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", ENT), ("HIST_DIR", os.path.join(RES, "histories")),
                 ("STEPS_DIR", os.path.join(RES, "steps")), ("ATTEMPTS_DIR", os.path.join(RES, "attempts")),
                 ("CLAIMS_DIR", os.path.join(RES, "claims")), ("LOGS_DIR", LOGS),
                 ("PROGRESS_LOG", os.path.join(LOGS, "e8_redirect.log")), ("REPORT_DIR", os.path.join(E8B, "report")),
                 ("STOP_FILE", os.path.join(RES, "STOP"))):
        setattr(P, k, v)                                   # in-memory redirect: E8 files never written
    import e6_core as C
    import e8_scheme as S6
    import e8_step as S8
    import e8_worker as WK
    import e8_formulas as FM
    from e8_scheme import f_, _n2
    import jax
    import jax.numpy as jnp
    E = C.E


def write(eid, row):
    os.makedirs(ENT, exist_ok=True)
    rec = {"entry_id": eid, "row": WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now()}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def make_variant(slope):
    class StepV(S8.Step8):
        """Production Step8; ONLY the J f(u) line of Geval differs (see module doc)."""
        nj = 0

        def slope_pieces(self, u):
            fu = self.f(u)
            nfu = f_(_n2(fu))
            unl = f_(_n2(u))
            if slope == "FD":
                e = S8.EPS_C * (1.0 + unl) / nfu if nfu > 0 else 0.0
                Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
            elif slope == "EX":
                e = S8.EPS_C * (1.0 + unl) / nfu if nfu > 0 else 0.0          # kept only for the S2 floor formula
                self.nj += 1
                Jfu = self.ops._jC(u, fu)
            elif slope == "CD":
                e = 1e-5 * (1.0 + unl) / nfu if nfu > 0 else 0.0
                Jfu = (self.f(u + e * fu) - self.f(u - e * fu)) / (2.0 * e) if e > 0 else jnp.zeros_like(fu)
            else:
                raise ValueError(slope)
            return fu, Jfu, e

        def Geval(self, u, F):
            fu, Jfu, e = self.slope_pieces(u)
            N, Nd = FM.NNd(self.L, u, fu, Jfu)
            lhs = FM.Lhs8(self.L, self.dt, u, N, Nd)
            return F - lhs, {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e}
    StepV.__name__ = "Step8_%s" % slope
    return StepV


def one_step(cx, cls, hist, dt, cfg):
    st = cls(cx, hist, dt, cfg)
    u1, f1, _, info = st.run(phase_diag=False)
    return u1, f1, info, st


def step_summary(info, st):
    return {"status": info["status"], "stop": info["stop_fired"], "passes": info["m_outer"],
            "capped": bool(info.get("capped")), "stalled": bool(info.get("stalled")),
            "G0": info["G0"], "G_final_over_G0": info["G_final_over_G0"], "n_f": info["n_f"], "n_jvp": st.nj,
            "fgmres_its": info.get("fgmres_its_total"), "t_step_s": info["t_step_s"]}


# ------------------------------------------------------------------------------------------------ reference
def kahan_marches(cx, u0, T, h, keep):
    """Compensated SSP-RK3 marches at h/8, h/4, h/2 from u0; returns {k: {j: host array}} for j in keep."""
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
    out = {}
    for kk in (8, 4, 2):
        hi, lo = u0, jnp.zeros_like(u0)
        out[kk] = {0: np.asarray(u0)}
        t0 = time.perf_counter()
        for j in range(1, T + 1):
            for _ in range(kk):
                hi, lo = stepj(hi, lo, h / kk)
            if j in keep:
                out[kk][j] = np.asarray(S6.sync(hi + lo))
                if not np.isfinite(out[kk][j]).all():
                    raise FloatingPointError("reference non-finite at j=%d k=%d" % (j, kk))
        log("   ref march h/%d to %d h done in %.0f s" % (kk, T, time.perf_counter() - t0))
    return out


def build_ref(cx, tag, T, keep):
    h, u0 = cx.S.h_rk3, cx.S.u
    t0 = time.perf_counter()
    mk = kahan_marches(cx, u0, T, h, set(keep))
    os.makedirs(CACHE, exist_ok=True)
    est = {}
    for j in sorted(keep):
        f8, f4, f2 = mk[8][j], mk[4][j], mk[2][j]
        R = f8 + (f8 - f4) / 7.0
        R4 = f4 + (f4 - f2) / 7.0
        nrm = S6.Norm(jnp.asarray(R))
        est[str(j)] = {"estA": nrm(jnp.asarray((f8 - f4) / 7.0)), "estB": nrm(jnp.asarray(R - R4))}
        p = os.path.join(CACHE, "%s_j%04d.npy" % (tag, j))
        np.save(p + ".tmp.npy", R)
        os.replace(p + ".tmp.npy", p)
    spec = {}
    for nm, j in (("t0", 0), ("t_end", T)):
        u = jnp.asarray(np.load(os.path.join(CACHE, "%s_j%04d.npy" % (tag, j)))) if j else u0
        r = WK._arnoldi_ritz(lambda v: cx.ops._jG(u, v), u, 40, 7001)
        spec[nm] = {k: r[k] for k in ("extreme", "extreme_abs", "extreme_residual", "extreme_rel_residual", "steps")}
    return {"status": "ok", "reference": "compensated RK3 h/8, Richardson p=3 vs h/4; estB vs Richardson(h/4,h/2)",
            "T_over_h": T, "h_rk3": h, "t_state": cx.S.t, "est": est, "L_spectrum_arnoldi40": spec,
            "max_abs_lambda_L": max(spec[n]["extreme_abs"] for n in spec), "wall_s": time.perf_counter() - t0,
            "t_f_ms": cx.t_f, "unit": cx.unit}


def ref_ok(tag):
    return done("%s|ref" % tag) and json.load(open(epath("%s|ref" % tag)))["row"].get("status") == "ok"


def R_at(tag, j):
    return jnp.asarray(np.load(os.path.join(CACHE, "%s_j%04d.npy" % (tag, j))))


def ref_est(eid_ref, j):
    d = json.load(open(epath(eid_ref)))["row"]
    return d["est"][str(j)]


def max_x(eid_ref, M, h):
    lam = json.load(open(epath(eid_ref)))["row"]["max_abs_lambda_L"]
    return lam * M * h


# ------------------------------------------------------------------------------------------------ parts A, B
def run_global(cx, tag, eid_ref, slope, M, T):
    h, u0 = cx.S.h_rk3, cx.S.u
    cls = make_variant(slope)
    cfg = P.cfg(P.NEW, arm="T9", outer_cap=50)
    hist = cx.start_hist(u0, R_at(tag, M))
    Rend = R_at(tag, T)
    nref = S6.Norm(Rend)
    steps, u = [], None
    nst = T // M - 1
    t0 = time.perf_counter()
    for k in range(nst):
        u1, f1, info, st = one_step(cx, cls, hist, M * h, cfg)
        steps.append(step_summary(info, st))
        if not bool(S6._isfin(u1)):
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1, "fn": f1}
        u = u1
        gc.collect()
    fin = u is not None and len(steps) == nst
    es = ref_est(eid_ref, T)
    return {"status": "ok" if fin else "nonfinite", "slope": slope, "M": M, "dt": M * h, "T_over_h": T,
            "steps_after_start": nst, "err_end": nref(u - Rend) if fin else None, "ref_estA": es["estA"],
            "ref_estB": es["estB"], "max_x": max_x(eid_ref, M, h),
            "passes": [s["passes"] for s in steps], "passes_mean": float(np.mean([s["passes"] for s in steps])),
            "n_capped": sum(s["capped"] for s in steps), "n_stalled": sum(s["stalled"] for s in steps),
            "n_not_ok": sum(s["status"] != "ok" for s in steps),
            "n_nonfinite": sum(s["status"] == "nonfinite" for s in steps) + (0 if fin else 1),
            "max_G_final_over_G0": max((s["G_final_over_G0"] or 0) for s in steps) if steps else None,
            "steps": steps, "wall_s": time.perf_counter() - t0, "t_f_ms": cx.t_f}


def run_local(cx, tag, eid_ref, slope, Ms, jn):
    h = cx.S.h_rk3
    cls = make_variant(slope)
    cfg = P.cfg(P.NEW, arm="T9", outer_cap=50)
    per = {}
    for M in Ms:
        hist = cx.start_hist(R_at(tag, jn - M), R_at(tag, jn))
        u1, _, info, st = one_step(cx, cls, hist, M * h, cfg)
        R = R_at(tag, jn + M)
        es = ref_est(eid_ref, jn + M)
        per[str(M)] = dict(step_summary(info, st), err=S6.Norm(R)(u1 - R) if bool(S6._isfin(u1)) else None,
                           ref_estA=es["estA"], ref_estB=es["estB"], max_x=max_x(eid_ref, M, h))
        gc.collect()
    errs = [per[str(m)]["err"] for m in Ms]
    sl = [math.log(b / a) / math.log(mb / ma) if (a and b) else None
          for a, b, ma, mb in zip(errs[:-1], errs[1:], Ms[:-1], Ms[1:])]
    return {"status": "ok", "slope": slope, "t_n_over_h": jn, "per_M": per, "slopes": sl, "t_f_ms": cx.t_f}


# ------------------------------------------------------------------------------------------------ part C
def run_C(cx, M):
    h = cx.S.h_rk3
    dt = M * h
    un1 = cx.S.u
    ns = WK.nsub_of(M)
    un = cx.march_rk3(un1, ns, dt / ns)
    hist = cx.start_hist(un1, un)
    uref = cx.march_rk3(un, ns, dt / ns)                 # RK3 at h_RK3 from the same u_n over the same dt
    uref2 = cx.march_rk3(un, 2 * ns, dt / (2 * ns))      # half-step march: the reference's own error
    nrm = S6.Norm(un)                                    # E8 march step_err convention (scales of u_n)
    nrmR = S6.Norm(uref)
    out = {"status": "ok", "M": M, "dt": dt, "h_rk3": h, "t_f_ms": cx.t_f,
           "reference": "RK3 at h_RK3 (%d substeps) from the same u_n over the same dt: TRUE one-step error" % ns,
           "ref_err_est_norm_un": nrm(uref - uref2), "ref_err_est_refnorm": nrmR(uref - uref2), "runs": {}}
    cfg = P.cfg(P.NEW)                                    # S0 (E8 instructions 0.5), outer cap 10
    for slope in ("FD", "EX", "CD"):
        cls = make_variant(slope)
        one_step(cx, cls, hist, dt, cfg)                  # untimed warm-up (compilation), discarded
        tst = cls(cx, hist, dt, cfg)
        rr, _ = E.time_callable(lambda: tst.slope_pieces(un)[1], ntimed=10)
        u1, _, info, st = one_step(cx, cls, hist, dt, cfg)
        ph = info["phases_s"]
        tf = cx.t_f / 1e3
        i_solve = ph.get("i_solve", 0.0)
        split = {"predictor": ph.get("a_history", 0.0) + ph.get("b_predictor", 0.0),
                 "residual_evals": ph.get("h_G0", 0.0) + ph.get("k_G", 0.0),
                 "chord_products": info["A_s"], "preconditioner_CG": info["Minv_s"],
                 "other": ph.get("c_F", 0.0) + ph.get("e_hist", 0.0) + ph.get("e_est2", 0.0) + ph.get("g_build", 0.0)
                          + max(i_solve - info["A_s"] - info["Minv_s"], 0.0)}
        out["runs"][slope] = dict(step_summary(info, st), err=nrm(u1 - uref) if bool(S6._isfin(u1)) else None,
                                  err_refnorm=nrmR(u1 - uref) if bool(S6._isfin(u1)) else None,
                                  residual_eval_ms=rr["mean_ms"], residual_eval_std_ms=rr["std_ms"],
                                  residual_eval_tf=rr["mean_ms"] / cx.t_f,
                                  step_cost_tf=info["t_step_s"] / tf,
                                  split_tf={k: v / tf for k, v in split.items()},
                                  n_A=info["n_A"], n_Minv=info["n_Minv"], n_L=info["n_L"], n_Lk=info["n_Lk"],
                                  inner_its_per_pass=[o.get("fgmres_its") for o in info["outer"]],
                                  phases_s=ph)
        gc.collect()
    return out


# ------------------------------------------------------------------------------------------------ part D
def run_D(cx, M):
    u = cx.S.u
    ops = cx.ops
    unl2 = f_(_n2(u))
    f0 = S6.sync(ops._f(u))
    v = f0 / f_(_n2(f0))
    jfd = WK.fd_prod(ops._f, u, f0, v, unl2)              # c = 1e-7 (S8.EPS_C), as in the scheme
    jad = ops._jC(u, v)
    gated = WK.rel_l2(jfd, jad)
    rep, _ = WK.run_G_FD(cx, {"h_mult": M})                # reported: 5 random directions, J(Jv), additivity of A
    return {"status": "pass" if gated <= 1e-6 else "fail", "gated_along_f_rel_l2": gated, "gate": "<= 1e-6",
            "eps": "1e-7 (1 + |u|_2)/|v|_2, |v| = 1", "reported_random": rep, "chord_A_at_M": M, "t_f_ms": cx.t_f,
            "unit": cx.unit}


# ------------------------------------------------------------------------------------------------ groups
def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        row = {"status": "OOM" if E.classify(ex) == "OOM" else "error:%s" % type(ex).__name__,
               "error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def run_group(g):
    ents = dict(plan())[g]
    if all(done(e) for e in ents):
        return
    guard = float(os.environ.get("E8B_GUARD_S", "19800"))
    tj = float(os.environ.get("E8B_JOB_T0", time.time()))
    _jax_imports()
    if g.startswith("D_"):
        st, gr = g[2:].rsplit("_", 1)
        cx = WK.Ctx(st, int(gr))
    elif g == "C":
        cx = WK.Ctx("Q1a", 128)
    elif g in ("A", "A2"):
        cx = WK.Ctx("Q1a", 128, "kappa/100")
    elif g == "B":
        cx = WK.Ctx("TGVr", 128)
    else:
        raise ValueError(g)
    for e in ents:
        if done(e):
            continue
        if time.time() - tj > guard:
            log("guard reached before %s: leaving it to the successor job" % e)
            return
        log("start %s" % e)
        p = e.split("|")
        if p[0] == "D":
            M = dict(("%s_%d" % (s, gg), m) for s, gg, m in D_STATES)[p[1]]
            row = guarded(run_D, cx, M)
        elif p[0] == "C":
            row = guarded(run_C, cx, int(p[1][1:]))
        elif e == "A|ref":
            keep = {0, 512} | set(A1_M) | set(A2_M) | {A_JN + s * m for m in A_LOCAL_M for s in (-1, 0, 1)}
            row = guarded(build_ref, cx, "A", 512, sorted(keep))
        elif e == "B|ref":
            keep = {0, 64} | set(B_M) | {B_JN + s * m for m in B_M for s in (-1, 0, 1)}
            row = guarded(build_ref, cx, "B", 64, sorted(keep))
        elif p[1] == "local":
            tag = p[0]
            if not ref_ok(tag):
                row = {"status": "not_run:reference_missing"}
            else:
                Ms, jn = (A_LOCAL_M, A_JN) if tag == "A" else (B_M, B_JN)
                row = guarded(run_local, cx, tag, "%s|ref" % tag, p[2], Ms, jn)
        else:
            tag = "A" if p[0] in ("A1", "A2") else "B"
            T = {"A1": 64, "A2": 512, "B": 64}[p[0]]
            if not ref_ok(tag):
                row = {"status": "not_run:reference_missing"}
            else:
                row = guarded(run_global, cx, tag, "%s|ref" % tag, p[1], int(p[2][1:]), T)
        write(e, row)
        gc.collect()


def provenance():
    out = {}
    for d, fs in ((HERE, sorted(os.listdir(HERE))), (E8_CODE, sorted(os.listdir(E8_CODE)))):
        for f in fs:
            if f.endswith((".py", ".json", ".slurm", ".sh")):
                out[os.path.relpath(os.path.join(d, f), os.path.dirname(E8B))] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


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
