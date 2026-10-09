"""E7 worker (copy of E6b's e6b_worker.py, sha in PROVENANCE.txt).  E7 changes: imports e7_paths / e7_scheme; every
march step additionally records the E7 step log (rec["E7"]: u^P phys + |u^P - u_ref|/|u_ref|, per outer pass |G|/|G0|,
e_est, threshold, FGMRES its, CG its, phys of u^k, first non-finite with its stage) and writes it at once to
results/steps/<entry>/step_NN.json (atomic), so a run killed mid-march keeps every finished step.
    python e7_worker.py --group 'E7C|Q1a_128'
E6b worker (copy of E6's e6_worker.py, sha in PROVENANCE.txt; E6b entries SPEC, P0, T3X, J1 diagnostics added).
E6 worker: one plan group in a fresh process.  Imports jax -> Slurm GPU jobs only, never the login node.

    python e6_worker.py --group GATE
    python e6_worker.py --group 'T1|Q1a_64|x20'

Every entry is written the moment it is measured (results/entries/<id>.json, atomic rename); recorded entries are
skipped on resume.  t_f is re-measured at the start of every worker process; every cost carries the t_f of its own
process.  Status whitelist (H8b): every status this code emits is accepted by record().
"""
import argparse
import gc
import hashlib
import json
import os
import time
import traceback
from datetime import datetime, timezone
from fractions import Fraction as Fr

import numpy as np

import e7_paths as P
import e6_weights as W
import e6_core as C            # jax, x64, read-only KB/E2/E4/E3 imports + signature pins (L012)
import e6_state as ST
import e7_scheme as S6
import jax
import jax.numpy as jnp

E = C.E
EPS = float(np.finfo(np.float64).eps)
NTIMED = 10
T3_STEPS = (1, 10)
STATUSES = ("ok", "pass", "fail", "not_converged", "nonfinite", "OOM", "wall_limit", "solve_failed", "cap_hit",
            "partial")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _py(x):
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _py(x.tolist())
    if isinstance(x, complex):
        return [x.real, x.imag]
    if isinstance(x, jax.Array):
        return _py(np.asarray(x).tolist())
    return x


REUSED = [(P.KB_CODE, f) for f in ("m_tarm.py", "kb_common.py", "kb_paths.py")] + \
         [(P.E2_CODE, f) for f in ("e2_common.py", "e2_krylov.py", "e2_wrapper.py", "e2_paths.py", "e2_weno_tangent.py")] + \
         [(P.E1_CODE, "e1_wrapper.py"), (P.E1_CODE, "e1_ad.py"), (P.E4_CODE, "e4_krylov.py"), (P.E3_CODE, "e3_common.py")]


def reused_shas():
    out = {}
    for d, f in REUSED:
        try:
            out[os.path.relpath(os.path.join(d, f), P.EXPERIMENTS)] = hashlib.sha256(
                open(os.path.join(d, f), "rb").read()).hexdigest()
        except Exception as ex:
            out[f] = "unreadable: %s" % ex
    for f in sorted(os.listdir(P.HERE)):
        if f.endswith(".py") or f.endswith(".json"):
            out["E7/code/" + f] = hashlib.sha256(open(os.path.join(P.HERE, f), "rb").read()).hexdigest()
    return out


def progress(msg):
    os.makedirs(P.LOGS_DIR, exist_ok=True)
    with open(P.PROGRESS_LOG, "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))


def is_recorded(eid):
    return os.path.exists(P.entry_path(eid))


def record(entry, row, extra, ctx, hist=None):
    eid = entry["entry_id"]
    p = P.entry_path(eid)
    if os.path.exists(p):
        raise FileExistsError("entry already recorded: %s" % eid)
    st = str(row.get("status"))
    if not (st in STATUSES or st.startswith("error:") or st.startswith("not_run") or st.startswith("not_applicable")):
        extra = dict(extra, unlisted_status=st)             # H8(b): never crash on a status; keep it, flag it
        row = dict(row, status="error:unlisted_status:%s" % st)
    rec = {"entry": _py(entry), "row": _py(row), "extra": _py(extra), "job_id": os.environ.get("SLURM_JOB_ID"),
           "finished_utc": _now(), "env": (ctx or {}).get("env_short"), "reused_sha256": (ctx or {}).get("reused"),
           "complete": True}
    if hist is not None:
        os.makedirs(P.HIST_DIR, exist_ok=True)               # H8(a)
        hp = P.hist_path(eid)
        tmp = hp + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as fh:
            json.dump(_py(hist), fh, default=str)
        os.replace(tmp, hp)
        rec["histories_path"] = hp
    os.makedirs(P.ENTRIES_DIR, exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    progress("%s %s" % (eid, row.get("status")))
    print("   recorded %s status=%s" % (eid, row.get("status")), flush=True)


# ---------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, state, grid):
        self.state, self.grid = state, grid
        self.ctx = {"reused": reused_shas()}
        kind = E.assert_l40s()
        env = E.env_info()
        self.ctx["env_short"] = {k: env.get(k) for k in ("device_kind", "jax", "jaxlib", "jaxfluids", "jaxfluids_commit",
                                                          "hostname", "slurm_job_id", "x64_enabled")}
        print("== E6 %s_%d on %s (job %s)" % (state, grid, kind, os.environ.get("SLURM_JOB_ID")), flush=True)
        allow = (state, grid) == ("TGVr", 128) and P.tgv128_verified() is True        # E5 VSTEP (I13)
        self.S = ST.State(state, grid, allow_unverified=allow)
        self.ops = C.Ops(self.S)
        assert self.ops.sc is not None, ("scalar heat term required (M_heat, frozen L)", self.ops.scalar_error)
        C.install_temperature_jvp(self.ops.sc)
        self.gas = (self.ops.sc.g, self.ops.sc.R)
        self.rk3 = C.make_rk3(self.ops)
        u = self.S.u
        r_tf, fC = E.time_jitted(self.ops.RC.f, (u,), ntimed=NTIMED, keep=True, xla=False)
        assert r_tf["status"] == "ok", r_tf
        fref = self.S.check_f_ref(fC)
        assert np.isfinite(fref) and fref <= 1e-12, ("f_C(u) vs stored f_C_lane", fref)
        self.t_f = float(r_tf["mean_ms"])
        v = E.random_unit(u.shape, 5501)
        rL, _ = E.time_callable(lambda: self.ops._jG(u, v), ntimed=NTIMED)
        Lf = S6.Lop(self.ops, u, "frozen")
        rLf, _ = E.time_callable(lambda: Lf(v), ntimed=NTIMED)
        self.unit = {"t_f_ms": self.t_f, "t_f_std_ms": r_tf["std_ms"], "t_L_exact_ms": rL["mean_ms"],
                     "t_L_frozen_ms": rLf["mean_ms"], "f_vs_stored_f_C_lane": fref, "jvp_rule": self.ops.jvp_rule,
                     "limiters": self.S.lane_limiters, "heater": self.S.has_heater, "h_rk3": self.S.h_rk3,
                     "t_state": self.S.t, "scalar_kappa": self.ops.sc.kappa_src, "allow_unverified": allow,
                     "job": os.environ.get("SLURM_JOB_ID")}
        print("   t_f %.3f ms  t_L %.3f ms  t_L(frozen) %.3f ms" % (self.t_f, rL["mean_ms"], rLf["mean_ms"]), flush=True)
        del fC
        self._ad = None

    def march_rk3(self, u, nsteps, h):
        for _ in range(int(nsteps)):
            u = self.rk3(u, h)
        return S6.sync(u)

    def start_hist(self, m, h=None):
        """u_{n-1} = saved state (t0 - dt), u_n = RK3 at h_RK3 over dt = m h_RK3 (spec 2.2)."""
        h = self.S.h_rk3 if h is None else h
        un1 = self.S.u
        un = self.march_rk3(un1, m, h)
        if not E.finite(un):
            raise FloatingPointError("history: non-finite RK3 state")
        return {"un1": un1, "un": un, "fn1": S6.sync(self.ops._f(un1)), "fn": S6.sync(self.ops._f(un))}

    def ad(self):
        """E1/E3 nested-JVP ladder on the stable-tangent full residual (H1 primary truth)."""
        if self._ad is None:
            import e1_ad as AD
            ad = AD.make_ad(self.ops.RC.f)
            self._ad = jax.jit(ad["ladder"])
        return self._ad


# ---------------------------------------------------------------------------------------------- gate entries
def run_W0(e):
    return W.run_W0()


def state_marks():
    """(z_L, z_N) per case, grid at 10x/20x from the E2/E4 M4 entries (READ-ONLY); 30x = 1.5 x 20x (E5 D16)."""
    out = {}
    for case, s in P.CASE_STATE.items():
        src = P.STATE_SOURCE[s]
        if src == "e2":
            base, pre = P.E2_ENTRIES, ""
        else:
            base = os.path.join(P.E4_ROOT, "results", "L7" if src == "e4L7" else "L4", "entries")
            pre = "L7__" if src == "e4L7" else "L4__"
        for g in P.GRIDS:
            got = {}
            for m in (10, 20):
                rec = {}
                try:
                    pL = os.path.join(base, "%sM4__%s__%d__G__on__zL__%d.json" % (pre, s, g, m))
                    pN = os.path.join(base, "%sM4__%s__%d__E__on__zN_stable_tangent__%d.json" % (pre, s, g, m))
                    rec["z_L"] = float(json.load(open(pL))["row"]["count_detail"]["z_re"])
                    z10 = json.load(open(pN))["row"]["count_detail"]["z10"]
                    zz = max((complex(a, b) for a, b in z10), key=abs)
                    rec["z_N"] = [zz.real, zz.imag]
                    rec["src"] = [pL, pN]
                except Exception as ex:
                    rec["missing"] = str(ex)[:160]
                got[m] = rec
                out["%s_%s_%d_x%d" % (case, s, g, m)] = rec
            r20 = got[20]
            if "z_N" in r20:
                out["%s_%s_%d_x30" % (case, s, g)] = {"z_L": 1.5 * r20["z_L"], "z_N": [1.5 * r20["z_N"][0],
                                                                                    1.5 * r20["z_N"][1]],
                                                      "src": "1.5 x the 20x value (exact scaling, E5 D16)"}
            else:
                out["%s_%s_%d_x30" % (case, s, g)] = {"missing": "no 20x entry"}
    return out


def run_W3(e):
    return W.run_W3(state_marks(), os.path.join(P.FIG_DIR, "W3_stability_regions.png"))


def run_W1(cx, e):
    """Spec 3 W1 + H3.  (a) dt = 1e-3 h_RK3: first FGMRES solve converges in <= 2 iterations; (b) |u_{n+1} - RK3|
    / |u_n| <= max(dt^4 |u4| / |u_n|, 10 eps sum |F terms| / |u_n|) (spec 2.9 norm); (c) L = 0: every numerator
    polynomial reduces to its x^0 coefficient (29/48, 5/12, -1/48, -1/8, 7/1440; E = P = 1) on a random vector, and
    G evaluated by Horner with L = 0 equals the direct L = 0 formula (term-scale criterion, E5 deviation 18)."""
    Lmode = e.get("L", "exact")
    h0 = cx.S.h_rk3
    dt0 = 1e-3 * h0
    un1 = cx.S.u
    un = cx.march_rk3(un1, 1, dt0)
    hist = {"un1": un1, "un": un, "fn1": cx.ops._f(un1), "fn": cx.ops._f(un)}
    st = S6.Step6(cx, hist, dt0, P.cfg(L=Lmode))
    u1, f1, info, I = st.run(keep=True)
    urk = cx.march_rk3(un, 1, dt0)
    nrm = st.norm
    diff, unn = nrm(u1 - urk), nrm(un)
    trunc = dt0 ** 4 * nrm(I["u4"])
    floor = (info["F_terms"] or {}).get("roundoff_floor_10eps_sum", 0.0)
    crit = max(trunc, floor)
    its1 = info["outer"][0]["fgmres_its"] if info["outer"] else None
    ok_a = its1 is not None and its1 <= 2
    ok_b = bool(np.isfinite(diff) and diff <= crit)
    # (c) L = 0
    v = E.random_unit(un.shape, 6101)
    Lz = S6.Lop(cx.ops, un, "zero")
    c0 = {}
    worst_poly = 0.0
    for k, cs in (("E", W.ECO), ("P", W.PCO), ("Wnp1", W.WNP1), ("Wn", W.WN), ("Wnm1", W.WNM1), ("Wd", W.WD),
                  ("W4", W.W4)):
        pvv = S6.horner(Lz, [x * v for x in cs], 1.0)
        exp_ = float(W.L0[k]) if k in W.L0 else 1.0
        rel = S6.f_(S6._n2(pvv - exp_ * v)) / abs(exp_)
        c0[k] = {"applied_coefficient": S6.f_(jnp.vdot(pvv, v)), "expected": exp_, "rel": rel}
        worst_poly = max(worst_poly, rel)
    histz = cx.start_hist(1)
    dtz = h0
    stz = S6.Step6(cx, histz, dtz, P.cfg(L="zero"))
    uz, fz, infz, Iz = stz.run(keep=True)
    Gh = S6.Gpoly(Lz, dtz, uz, fz, Iz["F"])
    unz = histz["un"]
    Nn, Nn1 = histz["fn"], histz["fn1"]
    terms = [uz, dtz * (29 / 48) * fz, unz, dtz * (5 / 12) * Nn, dtz * (1 / 48) * Nn1, dtz ** 2 * (1 / 8) * Iz["Nd"],
             dtz ** 5 * (7 / 1440) * Iz["N4"]]
    Gd = -terms[0] + terms[1] + terms[2] + terms[3] - terms[4] - terms[5] + terms[6]
    nz = stz.norm
    gdiff = nz(Gh - Gd)
    tscale = sum(nz(t) for t in terms)
    ok_c = bool(worst_poly <= 1e-15 and gdiff <= 10 * EPS * tscale)
    ok = bool(ok_a and ok_b and ok_c)
    row = {"status": "pass" if ok else "fail", "L": Lmode, "dt": dt0, "a_first_fgmres_its": its1, "a_ok": ok_a,
           "b_rel_diff_vs_rk3": diff / unn, "b_criterion_rel": crit / unn, "b_trunc_dt4_u4_rel": trunc / unn,
           "b_roundoff_floor_rel": floor / unn, "b_ok": ok_b, "c_poly_worst_rel": worst_poly, "c_poly": c0,
           "c_G_horner_vs_direct": gdiff, "c_term_scale": tscale, "c_ok": ok_c,
           "outer_m": info["m_outer"], "outer_status": info["status"], "stop_fired": info["stop_fired"],
           "G_norms": info["G_norms"], "e_est": info["e_est"], "fgmres_its_per_outer": [o["fgmres_its"] for o in info["outer"]],
           "L0_step_outer_status": infz["status"], "L0_step_m": infz["m_outer"]}
    return row, {"criterion": run_W1.__doc__, "H3": "criterion relative to |u_n| with the round-off floor "
                 "10 eps sum |terms of F| (E5 deviation 18)", "outer_note": "at dt = 1e-3 h_RK3 the stopping "
                 "threshold eta e_est lies below the round-off floor, so the outer loop runs to its cap; recorded, "
                 "not part of the W1 criterion (spec W1 states A ~ I and the agreement with RK3)", "unit": cx.unit}


def refined_history(cx, m, sub=8):
    """W2 reference (H2): u_{n-1} = saved state; u_n, u_ref = RK3 at h_RK3/sub over m and 2m h_RK3, Richardson p = 3
    with the h_RK3/(sub/2) march (E3, E5d E3); f at the levels from the corrected states."""
    h = cx.S.h_rk3

    def march(nsub):
        u = cx.S.u
        lv = []
        for _ in range(2):
            u = cx.march_rk3(u, m * nsub, h / nsub)
            lv.append(u)
        return lv
    fine, coarse = march(sub), march(sub // 2)
    corr = [f_ + (f_ - c_) / 7.0 for f_, c_ in zip(fine, coarse)]
    hist = {"un1": cx.S.u, "un": corr[0], "uref": corr[1], "fn1": cx.ops._f(cx.S.u), "fn": cx.ops._f(corr[0])}
    return hist, {"ref_richardson_correction_abs_l2": S6.f_(S6._n2(corr[1] - fine[1])),
                  "ref_rel_l2": S6.f_(S6._n2(corr[1] - fine[1])) / S6.f_(S6._n2(corr[1]))}


def run_W2(cx, e):
    errs, det = {}, {}
    for m in P.W2_MULTS:
        hist, est = refined_history(cx, m)
        st = S6.Step6(cx, hist, m * cx.S.h_rk3, P.cfg(stop="tight", outer_cap=50))
        u1, f1, info, _ = st.run(phase_diag=False)
        errs[m] = st.norm(u1 - hist["uref"])
        det[m] = {"step_error": errs[m], "outer_status": info["status"], "m_outer": info["m_outer"],
                  "G_final_over_G0": info["G_norms"][-1] / info["G0"] if info["G0"] else None,
                  "ref_estimate": est, "ref_estimate_norm29": st.norm(hist["uref"]) * est["ref_rel_l2"]}
    ms = list(P.W2_MULTS)
    orders = [float(np.log(errs[ms[i + 1]] / errs[ms[i]]) / np.log(ms[i + 1] / ms[i])) for i in range(len(ms) - 1)]
    stall = {m: det[m]["G_final_over_G0"] for m in det}
    return {"status": "ok", "orders": orders, "errors": errs, "stall_G_over_G0": stall, "detail": det,
            "E6_W2": (P.load_entry_e6("W2|%s" % P.sg(cx.state, 64)) or {}).get("row", {}).get("orders")}, {
        "reference": "RK3 at h_RK3/8, Richardson p = 3 with h_RK3/4 (H2)", "solve": "tight |G| <= 1e-10 |G(u0)|, "
        "outer cap 50", "expected": "local order 5 (global 4), R = 0 error also local order 5", "unit": cx.unit}


# ---------------------------------------------------------------------------------------------- marches
def _fd_weights(k, offs=(-3, -2, -1, 0, 1, 2, 3)):
    """Exact rational weights w_j with sum_j w_j g(j H) = H^k g^(k)(0) + O(H^7)."""
    n = len(offs)
    A = [[Fr(o) ** i for o in offs] for i in range(n)]
    b = [Fr(0)] * n
    fk = 1
    for i in range(2, k + 1):
        fk *= i
    b[k] = Fr(fk)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]           # Gauss-Jordan in rationals
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [a - fac * c for a, c in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def t3_checks(cx, st, I, info, hist, un_new, uref_np1, uref_nm1, m, c, is_blast):
    """Spec T3 at one step (H1 truths).  Returns a dict of numbers; every sub-check is fail-soft (recorded error)."""
    ops, L, nrm = cx.ops, I["L"], I["norm"]
    uP, fP, h = I["uP"], I["fP"], cx.S.h_rk3
    out = {"predictor_err": nrm(uP - uref_np1)}
    rel = lambda a, b: (nrm(a - b) / nrm(b)) if nrm(b) > 0 else None
    rel2 = lambda a, b: S6.f_(S6._n2(a - b)) / max(S6.f_(S6._n2(b)), 1e-300)

    def sub(name, fn):
        try:
            out[name] = fn()
        except Exception as ex:
            out[name] = {"status": E.classify(ex), "error": E.short_error(ex)}
            gc.collect()
    ops.uP = uP

    def _slope():
        ex = ops._jC(uP, fP) - L(fP)
        r = {}
        for eps in (1e-6, 1e-7, 1e-8):
            fd = st.jfd(fP, eps)[0] - L(fP)
            r["eps%g" % eps] = {"rel_norm29": rel(fd, ex), "rel_l2": rel2(fd, ex)}
        return r
    sub("slope", _slope)

    def _switch():
        e1 = 1e-7 * (1 + st.uPn) / S6.f_(S6._n2(fP))
        e2 = 1e-5 * (1 + st.uPn) / S6.f_(S6._n2(fP))
        j1 = (cx.ops._f(uP + e1 * fP) - fP) / e1
        j2 = (cx.ops._f(uP + e2 * fP) - cx.ops._f(uP - e2 * fP)) / (2 * e2)
        thr = 100 * EPS * S6.f_(jnp.max(jnp.abs(fP))) / e1
        return {"n_switch_cells": int(jnp.sum(jnp.any(jnp.abs(j1 - j2) > thr, axis=0))), "threshold": thr,
                "proxy": "E5f deviation 1 (one-sided 1e-7 vs central 1e-5 disagreement)"}
    sub("switch_cells", _switch)

    def _ad():
        u1, n1, n2, n3, n4 = cx.ad()(uref_np1)
        N2t, N3t, N4t = n2 - L(n1), n3 - L(n2), n4 - L(n3)
        r = {"N2_FD_vs_AD": rel(I["N2"], N2t), "N3_FD_vs_AD": rel(I["N3"], N3t), "N4_R0_vs_AD": rel(I["N4"], N4t),
             "missing_R_norm29": nrm(N4t - I["N4"]), "N4_true_norm29": nrm(N4t),
             "non_smooth": bool(is_blast), "truth": "nested-JVP ladder (E1 make_ad, as E3 e3_ad) at u_ref(t_{n+1})"}
        if is_blast:
            r["note"] = "blast: AD through limiters/WENO switches not meaningful (H1) -- rows flagged non-smooth"
        return r
    sub("rungs_AD", _ad)

    def _fd7():
        H = 4 * h
        nstart = 2 * m - 12
        assert nstart >= 0
        u = cx.march_rk3(uref_nm1, nstart, h)
        Ns = []
        for j in range(7):
            if j > 0:
                u = cx.march_rk3(u, 4, h)
            Ns.append(cx.ops._f(u) - L(u))
        res = {}
        for k, key in ((2, "N2"), (3, "N3"), (4, "N4")):
            wts = _fd_weights(k)
            d = sum(float(wt) * Nj for wt, Nj in zip(wts, Ns)) / H ** k
            nN = nrm(Ns[3])
            res[key] = {"FD_vs_FD7": rel(I[key], d), "roundoff_est_norm29": EPS * nN / H ** k,
                        "roundoff_est_sumw_norm29": EPS * nN * sum(abs(float(x)) for x in wts) / H ** k,
                        "FD7_norm29": nrm(d), "weights": [str(x) for x in wts]}
        res["center_check_rel"] = rel(Ns[3], cx.ops._f(uref_np1) - L(uref_np1))
        return res
    sub("rungs_FD7_4h", _fd7)

    def _top():
        ex = ops._jC(uP, I["u4"])
        fd = st.jfd(I["u4"])[0]
        return {"JFD_u4_vs_JVP_rel": rel(fd, ex), "JFD_u4_vs_JVP_rel_l2": rel2(fd, ex)}
    sub("top_rung_J", _top)

    def _Av():
        r = {}
        vs = ([("delta1", I["delta1"])] if I["delta1"] is not None else []) + \
             [("krylov%d" % (i + 1), v) for i, v in enumerate(I["krylov3"])]
        for nm, v in vs:
            ex = ops._jC(uP, v)
            fd = st.jfd(v)[0]
            r[nm] = {"rel_norm29": rel(fd, ex), "rel_l2": rel2(fd, ex)}
        return r
    sub("Av_J", _Av)

    def _Mh():
        if I["Mh"] is None:
            return "no M_heat in this configuration"
        a = I["Mh"].apply(I["G0"], tau=1e-3)
        b = I["Mh"].apply(I["G0"], tau=1e-10)
        return {"rel_norm29": rel(a, b), "rel_l2": rel2(a, b), "cg_its_1e-3": I["Mh"].log[-2],
                "cg_its_1e-10": I["Mh"].log[-1]}
    sub("Mheat_tol", _Mh)

    def _tight():
        stt = S6.Step6(cx, hist, st.dt, dict(c, stop="tight", outer_cap=50))
        ut, _, it, _ = stt.run(phase_diag=False)
        return {"solve_err": nrm(un_new - ut), "scheme_err": nrm(ut - uref_np1), "tight_status": it["status"],
                "tight_m": it["m_outer"], "tight_G_over_G0": it["G_norms"][-1] / it["G0"] if it["G0"] else None}
    sub("tight", _tight)
    base_err = nrm(un_new - uref_np1)
    sw = {}
    for s in ("slope_exact", "top_exact", "A_exact", "Mheat_tight"):
        try:
            sts = S6.Step6(cx, hist, st.dt, dict(c, swap=s))
            us, _, iw, _ = sts.run(phase_diag=False)
            sw[s] = {"change_in_u": nrm(us - un_new), "step_err_swapped": nrm(us - uref_np1), "step_err_base": base_err,
                     "status": iw["status"], "m_outer": iw["m_outer"]}
        except Exception as ex:
            sw[s] = {"status": E.classify(ex), "error": E.short_error(ex)}
            gc.collect()
    out["swap"] = sw
    return out


def run_march(cx, e, t3=False):
    m, c, nst = int(e["h_mult"]), e["cfg"], int(e["nsteps"])
    h = cx.S.h_rk3
    dt = m * h
    hist0 = cx.start_hist(m)
    # untimed warm-up step (compilation), discarded
    S6.Step6(cx, hist0, dt, c).run(phase_diag=False)
    hist = dict(hist0)
    uref_nm1, uref = cx.S.u, hist0["un"]
    ur2 = cx.march_rk3(cx.S.u, 2 * m, h / 2)
    p0 = S6.phys(hist0["un"], *cx.gas)
    steps, hsteps = [], []
    status = "ok"
    n_nc = 0
    is_blast = e.get("case") == "blast"
    for k in range(1, nst + 1):
        st = S6.Step6(cx, hist, dt, c)
        keep = t3 and k in T3_STEPS
        un_new, fn_new, info, I = st.run(keep=keep)
        uref_new = cx.march_rk3(uref, m, h)
        ur2 = cx.march_rk3(ur2, 2 * m, h / 2)
        nrm = st.norm
        fin = bool(S6._isfin(un_new)) and info["status"] != "nonfinite"      # NaN anywhere in the step = non-finite
        err = nrm(un_new - uref_new) if bool(S6._isfin(un_new)) else None
        refest = nrm(uref_new - ur2)
        ph = S6.phys(un_new, *cx.gas) if bool(S6._isfin(un_new)) else None
        phr = S6.phys(uref_new, *cx.gas)
        rec = {"step": k, "status": info["status"], "stop_fired": info["stop_fired"], "m_outer": info["m_outer"],
               "fgmres_its": [o["fgmres_its"] for o in info["outer"]],
               "fgmres_restarts": [o["fgmres_restarts"] for o in info["outer"]],
               "fgmres_cap_hit": [o["fgmres_cap_hit"] for o in info["outer"]],
               "inner_total": sum((o["fgmres_its"] or 0) for o in info["outer"]),
               "cg_its_per_Minv_mean": (float(np.mean([x[0] for o in info["outer"] for app in (o["cg_its"] or [])
                                                       for x in app])) if any(o["cg_its"] for o in info["outer"]) else None),
               "G_norms": info["G_norms"], "contraction": [o["ratio"] for o in info["outer"]],
               "e_est": info["e_est"], "step_err": err, "err_over_e_est": (err / info["e_est"]) if (err and info["e_est"]) else None,
               "rk3_ref_err_est": refest, "rk3_ref_err_est_richardson": refest * 8 / 7,
               "dist_uP": info["dist_uP"], "delta_norms": info["delta_norms"], "lin_err": info["lin_err"],
               "F_terms": info["F_terms"], "t_step_s": info["t_step_s"], "t_step_over_tf": info["t_step_s"] * 1e3 / cx.t_f,
               "phases_tf": {kk: v * 1e3 / cx.t_f for kk, v in info["phases_s"].items()},
               "A_tf": info["A_s"] * 1e3 / cx.t_f, "Minv_tf": info["Minv_s"] * 1e3 / cx.t_f,
               "n_f": info["n_f"], "n_L": info["n_L"], "n_A": info["n_A"], "n_Minv": info["n_Minv"],
               "u_norm_l2": S6.f_(S6._n2(un_new)) if fin else None, "u_norm_rms": C.rms_fields(un_new) if fin else None,
               "phys": ph, "phys_ref": phr,
               "mass_drift": ((ph["mass"] - p0["mass"]) / p0["mass"]) if ph else None,
               "energy_drift": ((ph["energy"] - p0["energy"]) / p0["energy"]) if ph else None,
               "mass_drift_ref": (phr["mass"] - p0["mass"]) / p0["mass"],
               "energy_drift_ref": (phr["energy"] - p0["energy"]) / p0["energy"],
               "first_nonfinite": info["first_nonfinite"], "peak_mem_GB": (E.peak_bytes() or 0) / 1e9,
               "flow_factor_GB": (info["flow_factor_bytes"] or 0) / 1e9}
        rec["J1"] = j1_diag(cx, st, info, hist, uref_new)
        rec["E7"] = e7_step_log(cx, st, info, uref_new, err, k)
        write_step(e, k, rec)
        if keep and fin:
            try:
                rec["T3"] = t3_checks(cx, st, I, info, hist, un_new, uref_new, uref_nm1, m, c, is_blast)
            except Exception as ex:
                rec["T3"] = {"status": E.classify(ex), "error": E.short_error(ex), "traceback": traceback.format_exc()[-2000:]}
        steps.append(rec)
        hsteps.append({"step": k, "outer": info["outer"], "phase_diag": info["phase_diag"], "phases_s": info["phases_s"]})
        del I
        if not fin:
            status = "nonfinite"
            break
        if info["status"] != "ok":
            n_nc += 1
        hist = {"un1": hist["un"], "un": un_new, "fn1": hist["fn"], "fn": fn_new}
        uref_nm1, uref = uref, uref_new
        gc.collect()
    if status == "ok" and n_nc:
        status = "not_converged"
    row = {"status": status, "case": e.get("case"), "state": cx.state, "grid": cx.grid, "h_mult": m, "dt": dt,
           "cfg": c, "cfg_name": P.cfg_name(c), "n_steps_done": len(steps), "n_steps_not_converged": n_nc,
           "nonfinite_at_step": next((s["step"] for s in steps if s["status"] == "nonfinite" or s["step_err"] is None), None),
           "t_f_job_ms": cx.t_f, "steps": steps, "peak_mem_GB": (E.peak_bytes() or 0) / 1e9, "role": e.get("role"),
           "flag": e.get("flag"), "j9_config": e.get("j9_config"), "run": e.get("run"), "label": e.get("label"),
           "ref_entry": e.get("ref_entry"), "n_steps_cap_bound": sum(1 for s_ in steps if s_["E7"].get("cap_bound")),
           "prec_label": "heat" if c.get("prec") == "heat" else ("heat x flow" if c.get("prec") == "both" else c.get("prec")),
           "stop_rule": e.get("stop_rule") or (c.get("stop") if str(c.get("stop")).startswith("rel") else "eest")}
    return row, {"unit": cx.unit, "note": "one untimed warm-up step (compilation) precedes step 1; timers wrap scheme "
                 "work only; reference RK3 at h_RK3 from the same state, with the h/2 march for its own error (H2)"}, \
        {"steps": hsteps}


# ---------------------------------------------------------------------------------------------- T2
def run_T2(cx, e):
    m, c = int(e["h_mult"]), e["cfg"]
    dt = m * cx.S.h_rk3
    hist = cx.start_hist(m)
    S6.Step6(cx, hist, dt, c).run(phase_diag=False)                       # warm-up (compile)
    st = S6.Step6(cx, hist, dt, c)
    un1n, fn1n, info, I = st.run(keep=True, phase_diag=False)             # the measured step
    L = I["L"]
    un, un1, fn, fn1 = hist["un"], hist["un1"], hist["fn"], hist["fn1"]
    uP, fP, NP, Nd, u4, N4 = I["uP"], I["fP"], I["NP"], I["Nd"], I["u4"], I["N4"]
    Nn, Nn1, F = I["Nn"], I["Nn1"], I["F"]
    v = I["delta1"] if I["delta1"] is not None else I["G0"]
    tf = cx.t_f
    parts = {}

    def tm(name, call):
        row, _ = E.time_callable(call, ntimed=NTIMED)
        parts[name] = {"mean_tf": (row["mean_ms"] / tf) if row.get("mean_ms") else None,
                       "std_tf": (row["std_ms"] / tf) if row.get("std_ms") is not None else None,
                       "status": row["status"]}
    tm("history_update", lambda: (fn - L(un), fn1 - L(un1)))
    def _pred_ab2():                                                     # E6's AB2 u^P, f^P, N^P (reference)
        up = un + dt * (1.5 * fn - 0.5 * fn1)
        fp = cx.ops._f(up)
        return up, fp, fp - L(up)
    tm("predictor_AB2_E6", _pred_ab2)
    plog = []

    def _pred_solve():                                                   # E6b: the SBDF2 solve alone (own part)
        Lk = S6.Lop(cx.ops, un, "frozen")
        pr = S6.Pred(cx.ops, un, dt)
        rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * (fn - Lk(un)) - (fn1 - Lk(un1)))
        up, its, rel = pr.solve((2.0 / 3.0) * rhs, c["tau_P"])
        plog.append((its, rel))
        return up
    tm("predictor_solve_SBDF2", _pred_solve)
    parts["predictor_solve_SBDF2"]["cg_its"] = plog[-1][0] if plog else None
    parts["predictor_solve_SBDF2"]["cg_rel"] = plog[-1][1] if plog else None

    def _pred():                                                         # E6b predictor phase: solve + f^P + N^P
        up = _pred_solve()
        fp = cx.ops._f(up)
        return up, fp, fp - L(up)
    tm("predictor", _pred)
    tm("slope", lambda: st.jfd(fP)[0] - L(fP))

    def _rungs():
        N2 = (-3.5 * NP + 4.0 * Nn - 0.5 * Nn1) / dt ** 2 + 3.0 * Nd / dt
        N3 = (-4.5 * NP + 6.0 * Nn - 1.5 * Nn1) / dt ** 3 + 3.0 * Nd / dt ** 2
        a2 = L(fP) + Nd
        a3 = L(a2) + N2
        return N2, N3, a2, a3, L(a3) + N3
    tm("rungs_ladder", _rungs)
    tm("top_rung", lambda: st.jfd(u4)[0] - L(u4))
    w4 = S6.W4_CONST if c.get("w4", "const") == "const" else None
    tm("fixed_part_F", lambda: S6.Fpoly(L, dt, un, Nn, Nn1, Nd, N4, w4))
    tm("e_est", lambda: S6.Eest_vec(L, dt, N4, w4))
    tm("one_Av", lambda: S6.Apoly(L, dt, v, st.jfd(v)[0]))
    mh, mf = I["Mh"], I["Mf"]
    if mh is not None:
        n0 = len(mh.log)
        tm("one_Mheat", lambda: mh.apply(v))
        parts["one_Mheat"]["cg_its_per_factor"] = mh.log[-1]
        parts["one_Mheat"]["cg_its_per_factor_all_runs_mean"] = [float(np.mean([r[i][0] for r in mh.log[n0:]]))
                                                                 for i in range(5)]
    if mf is not None:
        tm("one_Mflow", lambda: mf.apply(v))

    def _build():
        a = S6.MHeat(cx.ops, un, dt, c["tau_cg"]) if c["prec"] in ("both", "heat") else None
        b = S6.MFlow(cx.ops, cx.S, un, uP, dt) if c["prec"] in ("both", "flow") else None
        return (a.dS if a else jnp.zeros(1)), (b.m7.flow_facs if b else jnp.zeros(1))
    tm("precond_build", _build)
    tm("G_polys", lambda: S6.Gpoly(L, dt, un1n, fn1n, F))
    tm("f", lambda: cx.ops._f(un1n))
    parts["one_G_evaluation"] = {"mean_tf": (parts["G_polys"]["mean_tf"] or 0) + (parts["f"]["mean_tf"] or 0),
                                 "note": "= f + G polynomials (timed separately)"}
    its = sum((o["fgmres_its"] or 0) for o in info["outer"])
    book = sum(o["book_s"] for o in info["outer"])
    parts["fgmres_bookkeeping_per_iteration"] = {"mean_tf": (book / its * 1e3 / tf) if its else None,
                                                 "source": "measured step: solve wall - A - M^-1, per iteration"}
    # sum check: isolated parts x the measured step's counts vs the measured step
    g = lambda k: (parts.get(k) or {}).get("mean_tf") or 0.0
    Mcost = g("one_Mheat") + g("one_Mflow")
    pred = (g("history_update") + g("predictor") + g("slope") + g("rungs_ladder") + g("top_rung") + g("fixed_part_F")
            + g("e_est") + g("precond_build") + g("G_polys"))
    for o in info["outer"]:
        pred += (o["n_A"] or 0) * g("one_Av") + (o["n_Minv"] or 0) * Mcost + (o["fgmres_its"] or 0) * \
            g("fgmres_bookkeeping_per_iteration") + g("f") + g("G_polys")
    meas = info["t_step_s"] * 1e3 / tf
    e6t2 = (P.load_entry_e6("T2|%s|x%d" % (P.sg(cx.state, cx.grid), m)) or {}).get("row", {})
    row = {"status": "ok", "case": e.get("case"), "state": cx.state, "grid": cx.grid, "h_mult": m, "t_f_job_ms": tf,
           "E6_old_step_measured_tf": e6t2.get("measured_step_tf"), "parts_tf": parts, "measured_step_tf": meas, "measured_phases_tf": {k: v * 1e3 / tf for k, v in info["phases_s"].items()},
           "sum_of_parts_tf": pred, "sum_over_measured": pred / meas if meas else None,
           "counts": {"m_outer": info["m_outer"], "n_A": info["n_A"], "n_Minv": info["n_Minv"], "fgmres_its": its,
                      "n_f": info["n_f"], "n_L": info["n_L"]}, "step_status": info["status"]}
    return row, {"unit": cx.unit, "timing": "1 warm-up + %d timed calls each (E2 time_callable), block_until_ready; "
                 "vector v for A v / M^-1 = the measured step's first delta" % NTIMED}


# ---------------------------------------------------------------------------------------------- smoke (H8c)
def run_SMK(cx, e):
    m, c = int(e["h_mult"]), e["cfg"]
    dt = m * cx.S.h_rk3
    hist = cx.start_hist(m)
    b0 = E.bytes_in_use()
    st = S6.Step6(cx, hist, dt, c)
    u1, f1, info, I = st.run(keep=False, phase_diag=True)
    fin = bool(S6._isfin(u1))
    return {"status": "ok", "finite": fin, "step_status": info["status"], "m_outer": info["m_outer"],
            "fgmres_its": [o["fgmres_its"] for o in info["outer"]], "t_step_tf": info["t_step_s"] * 1e3 / cx.t_f,
            "peak_mem_GB": (E.peak_bytes() or 0) / 1e9, "bytes_in_use_before_GB": (b0 or 0) / 1e9,
            "flow_factor_GB": (info["flow_factor_bytes"] or 0) / 1e9, "state_GB": int(np.prod(u1.shape)) * 8 / 1e9,
            "fgmres_V_Z_GB": 21 * int(np.prod(u1.shape)) * 8 / 1e9, "first_nonfinite": info["first_nonfinite"]}, {
        "memory_plan": "FGMRES restart 10 (V 11 + Z 10 vectors on device); raw Rusanov blocks released after "
                       "factorisation (only the cyclic block-tridiagonal factors kept); one 128^3 step per case "
                       "with the baseline configuration (includes compilation); status ok = completed without OOM/error",
        "unit": cx.unit}


# ---------------------------------------------------------------------------------------------- dispatch
def run_one(cx, e):
    k = e["kind"]
    if k == "W1":
        return run_W1(cx, e) + (None,)
    if k == "W2":
        return run_W2(cx, e) + (None,)
    if k == "MARCH":
        return run_march(cx, e)
    if k == "T3":
        return run_march(cx, e, t3=True)
    if k == "T2":
        return run_T2(cx, e) + (None,)
    if k == "SMK":
        return run_SMK(cx, e) + (None,)
    if k == "SPEC":
        return run_SPEC(cx, e) + (None,)
    if k == "P0":
        return run_P0(cx, e) + (None,)
    if k == "T3X":
        return run_T3X(cx, e) + (None,)
    raise KeyError(k)


def guarded(fn, *a):
    t0 = time.perf_counter()
    hist = None
    try:
        out = fn(*a)
        row, extra = out[0], out[1]
        hist = out[2] if len(out) > 2 else None
    except Exception as ex:
        st = E.classify(ex)
        tb = traceback.format_exc()
        print("== entry raised:\n%s" % tb, flush=True)
        if st == "OOM":
            row = {"status": "OOM"}
        elif isinstance(ex, FloatingPointError):
            row = {"status": "nonfinite"}
        else:
            row = {"status": "error:%s" % type(ex).__name__}
        extra = {"error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row, extra, hist


def run_group(gid, params, ents):
    if params.get("kind") == "NOTRUN":
        for e in ents:
            if not is_recorded(e["entry_id"]):
                record(e, {"status": params["reason"]}, {"note": "dependency check failed; recorded, not run"}, None)
        return
    stateless = [e for e in ents if e.get("state") is None]
    for e in stateless:
        if is_recorded(e["entry_id"]):
            continue
        fn = {"W0": run_W0, "W3": run_W3, "ZSPEC": run_ZSPEC}[e["kind"]]
        row, extra, hist = guarded(fn, e)
        record(e, row, extra, {"reused": reused_shas()}, hist=hist)
    order, by = [], {}
    for e in ents:
        if e.get("state") is None:
            continue
        q = (e["state"], e["grid"])
        if q not in by:
            order.append(q)
            by[q] = []
        by[q].append(e)
    for q in order:
        todo = [e for e in by[q] if not is_recorded(e["entry_id"])]
        if not todo:
            continue
        cx = Ctx(*q)
        for e in todo:
            row, extra, hist = guarded(run_one, cx, e)
            extra.setdefault("unit", cx.unit)
            record(e, row, extra, cx.ctx, hist=hist)
            gc.collect()
        del cx
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    a = ap.parse_args()
    os.makedirs(P.HIST_DIR, exist_ok=True)                   # H8(a)
    groups = {g: (p, ents) for g, p, ents in P.plan()}
    params, ents = groups[a.group]
    t0 = time.perf_counter()
    try:
        run_group(a.group, params, ents)
    except Exception:
        print("== E6 group %s raised:\n%s" % (a.group, traceback.format_exc()), flush=True)
        progress("%s worker raised: %s" % (a.group, traceback.format_exc().strip().splitlines()[-1]))
        raise
    print("== E6 group %s done in %.1f s, peak %.2f GB" % (a.group, time.perf_counter() - t0,
                                                            (E.peak_bytes() or 0) / 1e9), flush=True)



# ---------------------------------------------------------------------------------------------- E6b additions
def _neg_frac(u, g, R):
    rho = u[0]
    p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
    T = p / (rho * R)
    neg = (rho < 0) | (p < 0) | (T < 0)
    n = int(jnp.sum(neg))
    locs = [[int(v) for v in x] for x in np.argwhere(np.asarray(neg))[:5]] if n else []
    return n / float(np.prod(rho.shape)), locs


def pred_metrics(cx, uP, un, uref, nrm):
    fin = bool(S6._isfin(uP))
    out = {"finite_uP": fin, "uP_over_un": nrm(uP) / nrm(un), "uP_over_uref": nrm(uP) / nrm(uref),
           "uP_err_vs_ref": nrm(uP - uref), "uP_over_un_l2": S6.f_(S6._n2(uP)) / S6.f_(S6._n2(un))}
    if fin:
        out.update(S6.phys(uP, *cx.gas))
        out["neg_fraction"], out["neg_locations_first5"] = _neg_frac(uP, *cx.gas)
        out["f_uP_finite"] = bool(S6._isfin(cx.ops._f(uP)))
    return out


def j1_diag(cx, st, info, hist, uref_new):
    """J1 stand-in diagnostics for every step (outside the timers)."""
    try:
        nrm = st.norm
        d = {"pred": pred_metrics(cx, st.uP, hist["un"], uref_new, nrm), "pred_cg": info.get("pred"),
             "e_est_new_W4": info["e_est"]}
        d["ab2_comparison"] = {k: v for k, v in pred_metrics(cx, st.uP_ab2, hist["un"], uref_new, nrm).items()
                               if k in ("uP_over_un", "uP_over_uref", "uP_err_vs_ref", "min_rho", "min_p", "min_T",
                                        "neg_fraction", "finite_uP", "f_uP_finite")}
        return d
    except Exception as ex:
        return {"status": E.classify(ex), "error": E.short_error(ex)}


def _sbdf2(cx, hist, dt, tau):
    un, un1, fn, fn1 = hist["un"], hist["un1"], hist["fn"], hist["fn1"]
    Lk = S6.Lop(cx.ops, un, "frozen")
    pr = S6.Pred(cx.ops, un, dt)
    rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * (fn - Lk(un)) - (fn1 - Lk(un1)))
    return pr.solve((2.0 / 3.0) * rhs, tau)


def run_P0(cx, e):
    """E6b P0 (J5): one predictor from the same history, AB2 vs SBDF2, at 10x/20x/30x."""
    out, ratios = {}, []
    for m in P.MULTS:
        dt = m * cx.S.h_rk3
        hist = cx.start_hist(m)
        un = hist["un"]
        uref = cx.march_rk3(un, m, cx.S.h_rk3)
        nrm = S6.Norm(un)
        uab = un + dt * (1.5 * hist["fn"] - 0.5 * hist["fn1"])
        usb, its, rel = _sbdf2(cx, hist, dt, P.BASE["tau_P"])
        rec = {"SBDF2": pred_metrics(cx, usb, un, uref, nrm), "AB2": pred_metrics(cx, uab, un, uref, nrm),
               "ref_over_un": nrm(uref) / nrm(un), "SBDF2_cg_its": its, "SBDF2_cg_rel": rel}
        out[m] = rec
        ratios.append(rec["SBDF2"]["uP_over_uref"])
    ok1 = all(np.isfinite(r) and r <= 1.1 for r in ratios)
    mono = all(ratios[i + 1] > ratios[i] for i in range(len(ratios) - 1))
    ok2 = not (mono and ratios[-1] > 1.1 * ratios[0])
    ok = bool(ok1 and ok2)
    pos = {m: (out[m]["SBDF2"].get("neg_fraction") or 0.0) for m in out}
    return {"status": "pass" if ok else "fail", "SBDF2_uP_over_uref": ratios, "le_1.1": ok1,
            "no_monotone_growth_gt_10pct": ok2, "SBDF2_neg_fraction": pos,
            "expected_to_fail_on_positivity": any(v > 0 for v in pos.values()), "per_mult": out}, {
        "criterion": "J5: SBDF2 |u^P|/|u_ref(t_{n+1})| <= 1.1 at every multiple and not monotonically increasing "
                     "10x -> 30x by more than 10%; AB2 reported alongside; positivity reported (spec P0)",
        "unit": cx.unit}


def run_SPEC(cx, e):
    """J4: missing spectra by the E2 M4 recipe -- power iteration on J_G (heat) for z_L, 60-step Arnoldi on J_E
    (convection + viscosity, stable tangent) for the top-10 Ritz values; z = m h_RK3 lambda at 10x/20x/30x."""
    K2 = C.K2
    u = cx.S.u
    rec = K2.power_iteration(lambda v: cx.ops._jG(u, v), E.random_unit(u.shape, 5903), rtol=1e-3, maxit=300)
    lam = rec.get("lambda")
    lam_re = lam.get("re") if isinstance(lam, dict) else None
    if lam_re is None:
        lam_re = rec.get("rq")
    RE = cx.S.residual("E", True)
    fE = RE.f
    jE = jax.jit(lambda x, v: jax.jvp(fE, (x,), (v,))[1])
    H, ainfo = K2.arnoldi(lambda v: jE(u, v), E.random_unit(u.shape, 7001), 60)
    k = ainfo["steps"]
    top = K2.top_by_abs(K2.ritz(H, k), 10) if k >= 10 else None
    if top is None or lam_re is None:
        return {"status": "error:spectra_incomplete", "power": {kk: v for kk, v in rec.items() if kk != "history"},
                "arnoldi": ainfo}, {}
    hh = cx.S.h_rk3
    z = {str(m): {"z_L": float(m * hh * lam_re),
                  "z_N": [[float((m * hh * t).real), float((m * hh * t).imag)] for t in top]} for m in (10, 20, 30)}
    return {"status": "ok", "lambda_JG_re": float(lam_re), "power_status": rec.get("status"), "arnoldi_steps": k,
            "arnoldi_orth_loss": ainfo.get("orth_loss"), "z": z}, {
        "recipe": "E2 m_linalg M4: power iteration (rtol 1e-3) on J_G; 60-step MGS-x2 Arnoldi on J_E stable tangent, "
                  "top 10 Ritz by |.|", "unit": cx.unit}


def run_T3X(cx, e):
    """E6b T3 additions: predictor error AB2 vs SBDF2 at 1x, 2x, 10x, 20x; one-step error of the old (AB2, poly W4)
    and new step at 1x and 2x (same history; RK3 reference at h_RK3 and its h/2 estimate)."""
    out = {}
    for m in (1, 2, 10, 20):
        dt = m * cx.S.h_rk3
        hist = cx.start_hist(m)
        un = hist["un"]
        uref = cx.march_rk3(un, m, cx.S.h_rk3)
        nrm = S6.Norm(un)
        uab = un + dt * (1.5 * hist["fn"] - 0.5 * hist["fn1"])
        usb, its, rel = _sbdf2(cx, hist, dt, P.BASE["tau_P"])
        rec = {"pred_err_AB2": nrm(uab - uref), "pred_err_SBDF2": nrm(usb - uref), "SBDF2_cg_its": its}
        if m in (1, 2):
            u2 = cx.march_rk3(un, 2 * m, cx.S.h_rk3 / 2)
            rec["rk3_ref_err_est"] = nrm(uref - u2)
            for nm, cc in (("new", P.cfg()), ("old", P.cfg(pred="ab2", w4="poly"))):
                st = S6.Step6(cx, hist, dt, cc)
                u1, _, info, _ = st.run(phase_diag=False)
                rec["step_err_%s" % nm] = nrm(u1 - uref) if bool(S6._isfin(u1)) else None
                rec["status_%s" % nm] = info["status"]
        out[m] = rec
    return {"status": "ok", "per_mult": out}, {"unit": cx.unit}



# ---------------------------------------------------------------------------------------------- E7 additions
_PH_KEYS = ("min_rho", "argmin_rho", "min_p", "argmin_p", "min_T", "argmin_T")


def _phys_of(pdiag, phase):
    for d in pdiag:
        if d.get("phase") == phase:
            if not d.get("finite"):
                return {"finite": False, "first_nonfinite": d.get("first_nonfinite")}
            return dict({k: d.get(k) for k in _PH_KEYS}, finite=True)
    return None


def e7_step_log(cx, st, info, uref_new, err, k):
    """E7 SPEC step logging (outside the timers).  Fail-soft: an exception is recorded, never raised."""
    try:
        nrm = st.norm
        uP = st.uP
        nref = nrm(uref_new)
        pdiag = info.get("phase_diag") or []
        passes = []
        for o in info["outer"]:
            kk = o["k"]
            cg = o.get("cg_its") or []
            flat = [x[0] for app in cg for x in app]
            passes.append({"k": kk, "G_over_G0": o.get("G_over_G0"), "G_norm": o.get("G_norm"), "e_est": o.get("e_est"),
                           "threshold": o.get("threshold"), "fgmres_its": o.get("fgmres_its"),
                           "fgmres_status": o.get("fgmres_status"), "n_Minv": len(cg), "cg_its_total": int(sum(flat)),
                           "cg_its_mean_per_factor": (float(np.mean(flat)) if flat else None),
                           "u_k": _phys_of(pdiag, "u^%d" % kk), "contraction": o.get("ratio")})
        fin_uP = bool(S6._isfin(uP))
        return {"step": k, "status": info["status"], "stop_fired": info["stop_fired"],
                "threshold_kind": info["threshold_kind"], "threshold": info["threshold"],
                "outer_cap": info.get("outer_cap"), "cap_bound": info.get("cap_bound"), "m_outer": info["m_outer"],
                "e_est": info["e_est"], "G0": info["G0"], "step_err": err,
                "uP_rel_err_vs_ref": (nrm(uP - uref_new) / nref) if (fin_uP and nref > 0) else None,
                "uP_err_vs_ref": nrm(uP - uref_new) if fin_uP else None,
                "u_P": _phys_of(pdiag, "u^P"), "f_uP": _phys_of(pdiag, "f^P") if not fin_uP else
                {"finite": bool(S6._isfin(st.fP))}, "passes": passes, "first_nonfinite": info["first_nonfinite"],
                "first_nonfinite_any_stage": info.get("first_nonfinite_any"),
                "first_nonfinite_krylov": info.get("first_nonfinite_krylov"),
                "pred": info.get("pred")}
    except Exception as ex:
        return {"status": E.classify(ex), "error": E.short_error(ex), "traceback": traceback.format_exc()[-1500:]}


def _zstats(lams, h, mults):
    out = {}
    for m in mults:
        z = [m * h * complex(a, b) for a, b in lams]
        if not z:
            continue
        mz = max(abs(x) for x in z)
        mi = max(abs(x.imag) for x in z)
        mr = min(x.real for x in z)
        out[str(m)] = {"max_abs_z": mz, "max_abs_im_z": mi, "min_re_z": mr, "max_abs_z_over_3": mz / 3.0,
                       "max_abs_z_over_5": mz / 5.0, "max_abs_im_z_over_3": mi / 3.0, "max_abs_im_z_over_5": mi / 5.0}
    return out


def run_ZSPEC(e):
    """E7 task C.  At the saved state u of the case: z_N = dt (J - L) and z_L = dt L, J = Jacobian of the full f (lane
    limiters, heater), L = heat Jacobian, both at u.  Products by one-sided finite differences of f and of the heat
    residual f_G, eps = 1e-7 (1 + |u|_2) / |v|_2 (the scheme's FD convention); cross-check route: AD JVPs (stable tangent
    for f, as the earlier measured spectra).  Per operator: K-step Arnoldi (MGS, reorthogonalised; E2 K2.arnoldi) ->
    Ritz values, top 30 by modulus + top 10 by |Im|; power iteration (E2 K2.power_iteration, 2x2 Ritz end);
    shift check on the extreme imaginary part: power iteration on (A - sigma I), sigma = Re of the Ritz value with the
    largest |Im|, eigenvalue estimate = result + sigma.  z = m h_RK3 lambda for m in mults (h_RK3 = the state's)."""
    import e2_krylov as K2  # noqa: read-only E2 import (path set by e6_core)
    st, g = e["zstate"], int(e["grid"])
    kind = E.assert_l40s()
    allow = (st, g) == ("TGVr", 128) and P.tgv128_verified() is True
    S = ST.State(st, g, allow_unverified=allow)
    ops = C.Ops(S)
    u = S.u
    h = S.h_rk3
    mults = [int(m) for m in e.get("mults", (20, 30))]
    K = int(e.get("arnoldi_steps", 60))
    un = S6.f_(S6._n2(u))
    f0, g0 = S6.sync(ops._f(u)), S6.sync(ops._fG(u))

    def fd(fun, base, v):
        nv = S6.f_(S6._n2(v))
        ep = 1e-7 * (1.0 + un) / nv
        return (fun(u + ep * v) - base) / ep
    ops_ = {"N_fd": lambda v: fd(ops._f, f0, v) - fd(ops._fG, g0, v),
            "L_fd": lambda v: fd(ops._fG, g0, v),
            "N_jvp": lambda v: ops._jC(u, v) - ops._jG(u, v)}
    v = E.random_unit(u.shape, 7101)
    a_fd, a_jv = ops_["N_fd"](v), ops_["N_jvp"](v)
    l_fd, l_jv = ops_["L_fd"](v), ops._jG(u, v)
    cross = {"N_fd_vs_jvp_rel_l2": S6.f_(S6._n2(a_fd - a_jv)) / max(S6.f_(S6._n2(a_jv)), 1e-300),
             "L_fd_vs_jvp_rel_l2": S6.f_(S6._n2(l_fd - l_jv)) / max(S6.f_(S6._n2(l_jv)), 1e-300)}
    res = {}
    for name, A in ops_.items():
        t0 = time.perf_counter()
        r = {}
        try:
            H, info = K2.arnoldi(A, E.random_unit(u.shape, 7001), K)
            k = int(info["steps"])
            rz = K2.ritz(H, k)
            top = K2.top_by_abs(rz, 30)
            topim = rz[np.argsort(-np.abs(rz.imag), kind="stable")][:10]
            r["arnoldi"] = {"steps": k, "orth_loss": info.get("orth_loss"), "status": info.get("status"),
                            "top30_by_abs": [[float(x.real), float(x.imag)] for x in top],
                            "top10_by_abs_im": [[float(x.real), float(x.imag)] for x in topim],
                            "all_ritz": [[float(x.real), float(x.imag)] for x in rz]}
            r["z_from_all_ritz"] = _zstats(r["arnoldi"]["all_ritz"], h, mults)
        except Exception as ex:
            r["arnoldi"] = {"status": E.classify(ex), "error": E.short_error(ex)}
            gc.collect()
        try:
            pw = K2.power_iteration(A, E.random_unit(u.shape, 5903), rtol=1e-3, maxit=300)
            r["power"] = {kk: vv for kk, vv in pw.items() if kk != "history"}
        except Exception as ex:
            r["power"] = {"status": E.classify(ex), "error": E.short_error(ex)}
        if name.startswith("N") and "top10_by_abs_im" in r.get("arnoldi", {}):
            try:
                zs = r["arnoldi"]["top10_by_abs_im"][0]
                sig = float(zs[0])
                ps = K2.power_iteration(lambda x: A(x) - sig * x, E.random_unit(u.shape, 6007), rtol=1e-3, maxit=300)
                lam = {"re": ps.get("lambda_re"), "im": ps.get("lambda_im"), "abs": ps.get("lambda_abs")}
                r["shift_check"] = {"sigma": sig, "target_ritz": zs, "status": ps.get("status"), "its": ps.get("its"),
                                    "lambda_shifted": lam, "lambda_estimate": [(lam.get("re") or 0.0) + sig,
                                                                               lam.get("im")]}
            except Exception as ex:
                r["shift_check"] = {"status": E.classify(ex), "error": E.short_error(ex)}
        r["wall_s"] = time.perf_counter() - t0
        res[name] = r
        gc.collect()
    return {"status": "ok", "state": st, "grid": g, "desc": e.get("desc"), "h_rk3": h, "t_state": S.t, "mults": mults,
            "device": kind, "cross_check_random_vector": cross, "ops": res,
            "summary": {nm: res[nm].get("z_from_all_ritz") for nm in res}}, {
        "recipe": run_ZSPEC.__doc__, "state_files": S.files}


def write_step(e, k, rec):
    d = P.steps_dir(e["entry_id"])
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "step_%02d.json" % k)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(_py({"entry_id": e["entry_id"], "run": e.get("run"), "label": e.get("label"), "step": k,
                       "job_id": os.environ.get("SLURM_JOB_ID"), "written_utc": _now(), "rec": rec}), fh, indent=1,
                  default=str)
    os.replace(tmp, p)
    progress("%s step %d %s err=%s" % (e["entry_id"], k, rec.get("status"), rec.get("step_err")))


if __name__ == "__main__":
    main()
