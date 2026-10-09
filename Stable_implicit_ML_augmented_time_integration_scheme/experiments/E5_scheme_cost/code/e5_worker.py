"""E5 worker: one group in a fresh process.  Imports jax -> Slurm GPU jobs only, never the login node.

    python e5_worker.py --group 'C1|H1_64|x5'          # production plan group
    python e5_worker.py --checks 'CHK|H1_64'            # first-job checks group (e5_paths.checks_plan)

Every entry is written the moment it is measured (results/entries/<id>.json, atomic rename); recorded entries are
skipped on resume.  t_f, t_L, t_J are re-measured at the start of every worker process and every cost entry carries
the t_f of its own process (spec 3).  Conventions: COORDINATOR_DECISIONS I2-I12.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

import e5_paths as P
import e5_core as C            # jax, x64, read-only imports + signature pins
import e5_state as ST
import jax
import jax.numpy as jnp

E = C.E
MK = None
NTIMED = 10
LONG_RUN_S, TIMED_BUDGET_S = 180.0, 1800.0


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
    assert st in ("ok", "not_converged", "nonfinite", "OOM", "wall_limit", "fail", "pass") or \
        st.startswith("error:") or st.startswith("not_run") or st.startswith("not_applicable"), st
    rec = {"entry": _py(entry), "row": _py(row), "extra": _py(extra), "job_id": os.environ.get("SLURM_JOB_ID"),
           "finished_utc": _now(), "env": ctx.get("env_short"), "reused_sha256": ctx.get("reused"),
           "complete": True}
    if hist is not None:
        os.makedirs(P.HIST_DIR, exist_ok=True)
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
    progress("%s %s" % (eid, st))
    print("   recorded %s status=%s" % (eid, st), flush=True)


def time_call(call, ntimed=NTIMED):
    """1 warm-up (excluded) + ntimed timed calls, block_until_ready (E2 time_callable)."""
    row, out = E.time_callable(lambda: call(), ntimed=ntimed)
    return row, out


def tval(row):
    return {"mean_ms": row.get("mean_ms"), "std_ms": row.get("std_ms"), "min_ms": row.get("min_ms"),
            "status": row.get("status"), "warmup_s": row.get("compile_s")}


# ---------------------------------------------------------------------------------------------- E2/E4 eigenvalues
def e2e4_z(state, grid, m, lim):
    """z_L, z_N at h = m h_RK3 from the E2/E4 M4 entries (READ-ONLY): zL (|z| of J_G) and zN (|z|max of J_E)."""
    src = P.STATE_SOURCE[state]
    if src == "e2":
        base, pre = P.E2_ENTRIES, ""
    elif src == "e4L7":
        base, pre = os.path.join(P.E4_ROOT, "results", "L7", "entries"), "L7__"
    else:
        base, pre = os.path.join(P.E4_ROOT, "results", "L4", "entries"), "L4__"
    out = {}
    for key, fname in (("z_L", "%sM4__%s__%d__G__%s__zL__%d.json" % (pre, state, grid, lim, m)),
                       ("z_N", "%sM4__%s__%d__E__%s__zN_stable_tangent__%d.json" % (pre, state, grid, lim, m)),
                       ("power_JG", "%sM4__%s__%d__G__%s__power_JG__-.json" % (pre, state, grid, lim))):
        p = os.path.join(base, fname)
        try:
            d = json.load(open(p))
            cd = d["row"].get("count_detail") or {}
            if key == "z_L":
                out["z_L"] = cd.get("z_abs")
            elif key == "z_N":
                out["z_N"] = cd.get("z_abs_max")
            else:
                out["lambda_JG_abs"] = cd.get("abs")
            out[key + "_src"] = p
        except Exception as ex:
            out[key + "_err"] = "%s: %s" % (fname, ex)
    return out


# ---------------------------------------------------------------------------------------------- worker context
class Ctx:
    def __init__(self, state, grid):
        self.state, self.grid = state, grid
        self.ctx = {"reused": reused_shas()}
        kind = E.assert_l40s()
        env = E.env_info()
        self.ctx["env_short"] = {k: env.get(k) for k in ("device_kind", "jax", "jaxlib", "jaxfluids", "jaxfluids_commit",
                                                          "hostname", "slurm_job_id", "x64_enabled", "nvidia_smi")}
        print("== E5 %s_%d on %s (job %s)" % (state, grid, kind, os.environ.get("SLURM_JOB_ID")), flush=True)
        allow = (state, grid) == ("TGVr", 128) and P.tgv128_verified() is True    # VSTEP gate (D10/D11)
        self.S = ST.State(state, grid, allow_unverified=allow)
        self.ops = C.Ops(self.S)
        if self.ops.sc is not None:
            C.install_temperature_jvp(self.ops.sc)
        self.lim = self.S.lane_limiters
        self.rk3 = C.make_rk3(self.ops)
        self.hists = {}
        self.ers = {}
        self.kerns = {}
        # job-level unit times (spec 3: the unit of every cost in this process)
        u = self.S.u
        r_tf, fC = E.time_jitted(self.ops.RC.f, (u,), ntimed=NTIMED, keep=True, xla=False)
        assert r_tf["status"] == "ok", r_tf
        fref = self.S.check_f_ref(fC)
        assert np.isfinite(fref) and fref <= 1e-12, ("f_C(u) vs stored f_C_lane", fref)
        self.t_f = float(r_tf["mean_ms"])
        v = E.random_unit(u.shape, 5501)
        rL, _ = time_call(lambda: self.ops._jG(u, v))
        rJ, _ = time_call(lambda: self.ops._jC(u, v))
        self.t_L, self.t_J = rL["mean_ms"], rJ["mean_ms"]
        self.unit = {"t_f_ms": self.t_f, "t_f_std_ms": r_tf["std_ms"], "t_L_ms": self.t_L, "t_J_ms": self.t_J,
                     "f_vs_stored_f_C_lane": fref, "jvp_rule": self.ops.jvp_rule, "limiters": self.lim,
                     "heater": self.S.has_heater, "scalar_kappa": getattr(self.ops.sc, "kappa_src", None),
                     "scalar_error": self.ops.scalar_error, "job": os.environ.get("SLURM_JOB_ID")}
        print("   t_f %.3f ms  t_L %.3f ms  t_J %.3f ms" % (self.t_f, self.t_L, self.t_J), flush=True)
        del fC

    def hist(self, m, levels=4):
        key = (m, levels)
        if key not in self.hists:
            h, info = C.build_history(self.ops, self.rk3, m, levels, self.S.h_rk3)
            info["un_sha256"] = hashlib.sha256(np.asarray(h["un"]).tobytes()).hexdigest()
            info["levels"] = levels
            self.hists[key] = (h, info)
        return self.hists[key]

    def drop_hists_except(self, m):
        for k in list(self.hists):
            if k[0] != m:
                del self.hists[k]
        for k in list(self.ers):
            if k[0] != m:
                del self.ers[k]
        gc.collect()

    def er(self, m, family, levels=4):
        key = (m, family, levels)
        if key not in self.ers:
            h, _ = self.hist(m, levels)
            er = C.EnergyRow(self.ops, h["un"], family)
            fk = (family, er.mode)
            if fk not in self.kerns:
                self.kerns[fk] = C.Kernels(er)
            else:
                self.kerns[fk].er = er
            self.ers[key] = (er, self.kerns[fk])
        return self.ers[key]

    @property
    def e5d_cache(self):
        if not hasattr(self, "_e5d_cache"):
            self._e5d_cache = {}
        return self._e5d_cache

    @property
    def e5c_cache(self):
        if not hasattr(self, "_e5c_cache"):
            self._e5c_cache = {}
        return self._e5c_cache

    def e5c_N4(self, m, sch):
        k = ("N4", m)
        if k not in self.e5c_cache:
            h, _ = self.hist(m, 4)
            uP, _ = sch.predictor("ext3")
            fP = self.ops.f(uP)
            self.ops.uP = uP
            N4, _ = sch.toprung(uP, fP, "ext3")
            self.e5c_cache[k] = (N4, uP, fP)
        return self.e5c_cache[k][0]

    def e5c_floor(self, m):
        k = ("floor", m)
        if k not in self.e5c_cache:
            W = _e5c()
            h, _ = self.hist(m, 4)
            self.ops.un = h["un"]
            sch = C.Scheme(self.ops, h, m * self.S.h_rk3)
            N4 = self.e5c_N4(m, sch)
            _, uP, fP = self.e5c_cache[("N4", m)]
            fl, tot = W.floor_C5(sch, uP, fP, N4)
            self.e5c_cache[k] = fl
        return self.e5c_cache[k]

    def z(self, m):
        out = e2e4_z(self.state, self.grid, m, self.lim)
        if out.get("z_L") is None:                       # no E2/E4 M4 entry (e.g. TGVr_128): in-worker power iteration
            if not hasattr(self, "_lamG"):
                rec = C.K2.power_iteration(lambda v: self.ops._jG(self.S.u, v), E.random_unit(self.S.u.shape, 5903),
                                           rtol=1e-3, maxit=300)
                self._lamG = (rec.get("lambda") or {}).get("abs") if isinstance(rec.get("lambda"), dict) else None
                if self._lamG is None:
                    self._lamG = abs(rec.get("rq") or 0.0)
                self._lamG_rec = {k: v for k, v in rec.items() if k != "history"}
            out["z_L"] = m * self.S.h_rk3 * self._lamG
            out["z_L_src"] = "E5 power iteration on J_G at the saved state (no E2/E4 M4 entry)"
            out["power_JG_rec"] = self._lamG_rec
        return out


# ---------------------------------------------------------------------------------------------- unit entries
def run_U1(cx, e):
    item = e["item"]
    ts = {"tf_C": ("C", True), "tf_E": ("E", True), "tf_G": ("G", False)}[item]
    R = cx.ops.RC if item == "tf_C" else (cx.ops.RG if item == "tf_G" else cx.S.residual("E", True))
    row, _ = E.time_jitted(R.f, (cx.S.u,), ntimed=NTIMED, keep=False, xla=False)
    return {"status": "ok" if row["status"] == "ok" else row["status"], "time": tval(row),
            "over_t_f": (row["mean_ms"] / cx.t_f) if row.get("mean_ms") else None, "t_f_job_ms": cx.t_f}, \
        {"term_set": ts[0], "stable_tangent": ts[1], "heater_in_f": bool(getattr(R, "heater", False))}


def run_U2(cx, e):
    item, u, ops = e["item"], cx.S.u, cx.ops
    v = E.random_unit(u.shape, 5501)
    extra = {}
    if item == "tL":
        row, _ = time_call(lambda: ops._jG(u, v))
    elif item == "tJ":
        row, _ = time_call(lambda: ops._jC(u, v))
    elif item in ("op_exact", "op_picard", "diag_apply"):
        fam = "exact" if item == "op_exact" else "picard"
        try:
            er = C.EnergyRow(ops, u, fam)
        except RuntimeError as ex:
            return {"status": "not_applicable:%s" % ex}, {}
        kern = C.Kernels(er)
        w = E.random_unit(u.shape[1:], 5502)
        if item == "diag_apply":
            dS = C.jacobi_diag(er, np.asarray([1.0, -1.0]), cx.S.h_rk3)
            fn = jax.jit(lambda r, d: r / d)
            row, _ = time_call(lambda: fn(w, dS))
        else:
            c = jnp.asarray([0.0, 1.0])
            row, _ = time_call(lambda: kern.B(er.params, c, 1.0, w))        # = L_EE w (one operator application)
        extra["mode"] = er.mode
    else:
        raise KeyError(item)
    return {"status": row["status"], "time": tval(row), "over_t_f": (row["mean_ms"] / cx.t_f) if row.get("mean_ms") else None,
            "t_f_job_ms": cx.t_f}, extra


def run_U3(cx, e):
    item, u = e["item"], cx.S.u
    vs = [E.random_unit(u.shape, 5600 + i) for i in range(8)]
    fns = {"axpy": (jax.jit(lambda a, x, y: a * x + y), (0.3, vs[0], vs[1])),
           "dot": (jax.jit(lambda x, y: jnp.vdot(x, y)), (vs[0], vs[1])),
           "norm": (jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x))), (vs[0],)),
           "comb4": (jax.jit(lambda a, b, c, d: 0.1 * a + 0.2 * b - 0.3 * c + 0.4 * d), tuple(vs[:4])),
           "comb7": (jax.jit(lambda a, b, c, d, e_, f_, g: 0.1 * a + 0.2 * b - 0.3 * c + 0.4 * d - 0.5 * e_ + 0.6 * f_
                             - 0.7 * g), tuple(vs[:7])),
           "predictor": (jax.jit(lambda a, b, c: 3.0 * a - 3.0 * b + c), tuple(vs[:3])),
           "rungs": (jax.jit(lambda uP, un, un1, un2, fP, fn, fn1, fn2, dt: (
               ((11 / 6) * uP - 3 * un + 1.5 * un1 - un2 / 3) / dt, (2 * uP - 5 * un + 4 * un1 - un2) / dt ** 2,
               (fP - 3 * fn + 3 * fn1 - fn2) / dt ** 3)), tuple(vs[:8]) + (cx.S.h_rk3,))}
    if item == "rk3_step":                       # one TVD-RK3 step (3 f) at h_RK3: the explicit baseline of report 9
        fn, args = cx.rk3, (u, cx.S.h_rk3)
    else:
        fn, args = fns[item]
    row, _ = time_call(lambda: fn(*args))
    return {"status": row["status"], "time": tval(row), "over_t_f": (row["mean_ms"] / cx.t_f) if row.get("mean_ms") else None,
            "t_f_job_ms": cx.t_f}, {"vector": "five-field (5, N, N, N) float64"}


def run_VAL(cx, e):
    ops, u = cx.ops, cx.S.u
    if ops.sc is None:
        return {"status": "fail", "reason": ops.scalar_error}, {}
    sc = ops.sc
    fG = C.sync(ops._fG(u))
    T0 = sc.temperature(u)
    if e["item"] == "scalar_heat":
        HT = sc.H(T0)
        ref = fG[4]
        d = C._f(C._norm(HT - ref)) / C._f(C._norm(ref))
        fs = sc.flux_scale(T0)
        dfs = C._f(jnp.max(jnp.abs(HT - ref) / jnp.maximum(fs, 1e-300)))
        mm = C._f(C._norm(fG[0:4])) / C._f(C._norm(ref))
        ok = bool((np.isfinite(d) and d <= 1e-12 or np.isfinite(dfs) and dfs <= 1e-13) and mm == 0.0)
        return {"status": "pass" if ok else "fail", "H_vs_fG_E_rel_l2": d, "max_cell_diff_over_flux_scale": dfs,
                "fG_mass_mom_over_fG_E": mm}, {"kappa": sc.kappa_src, "criterion": "KB tarm_val: rel-l2 <= 1e-12 OR "
                                               "per-cell/flux-scale <= 1e-13, and mass/momentum rows exactly 0"}
    # lee_vs_5field: scalar exact energy-row operator vs the five-field heat JVP's energy row; Picard identity
    worst = scalar_gate(cx)
    mm = []
    for s in (5701, 5702, 5703):
        w = E.random_unit(u.shape[1:], s)
        b = ops._jG(u, jnp.zeros_like(u).at[4].set(w))
        mm.append(C._f(C._norm(b[0:4])))
    kf = sc.kappa_faces(T0)
    ident = C._f(C._norm(sc.Lk(kf, T0) - sc.H(T0))) / C._f(C._norm(sc.H(T0)))
    ok = bool(worst is not None and worst <= GATE_TOL and ident <= 1e-14)
    return {"status": "pass" if ok else "fail", "lee_exact_vs_5field_rel_max": worst, "picard_identity_rel": ident,
            "fivefield_mass_mom_rows_norm": mm}, {
        "gate": "rel <= 1e-10 (the same gate decides, in every worker, whether the exact family uses the scalar "
                "operator or the five-field heat JVP restricted to the energy row); L_k(kf(T)) T = H(T) <= 1e-14",
        "mode_in_this_worker": cx.unit.get("exact_energy_row_mode")}


def run_D2(cx, e):
    ops, u, m = cx.ops, cx.S.u, int(e["h_mult"])
    dt = m * cx.S.h_rk3
    res = {}
    for fam in ("exact", "picard"):
        try:
            er = C.EnergyRow(ops, u, fam)
        except RuntimeError as ex:
            res[fam] = "not_applicable: %s" % ex
            continue
        D, K = er.D, er._K
        Kj = jax.jit(lambda Pm, y: K(Pm, y))
        vals = {"S_eq_D_minus_dtK": [], "K_alone": []}
        for sx, sy in ((5801, 5802), (5803, 5804), (5805, 5806)):
            x = E.random_unit(u.shape[1:], sx)
            y = E.random_unit(u.shape[1:], sy)
            Kx, Ky = Kj(er.params, x), Kj(er.params, y)
            for name, (Ax, Ay) in (("S_eq_D_minus_dtK", (D * x - dt * Kx, D * y - dt * Ky)), ("K_alone", (Kx, Ky))):
                a = abs(C._f(jnp.vdot(x, Ay)) - C._f(jnp.vdot(Ax, y))) / (C._f(C._norm(x)) * C._f(C._norm(Ay)))
                vals[name].append(a)
        res[fam] = {k: max(v) for k, v in vals.items()}
        res[fam]["all"] = vals
        res[fam]["mode"] = er.mode
    return {"status": "ok", "asymmetry": res, "h": dt}, {
        "measure": "|<x,Ay> - <Ax,y>| / (||x|| ||Ay||), max over 3 random probe pairs, at the saved state u; "
                   "S = D - dt K is the symmetric (D-scaled) form of the energy-row factor I - dt L_EE (c = 1, I3)"}


def run_EIG(cx, e):
    ops, u = cx.ops, cx.S.u
    out = {"e2e4": {m: cx.z(m) for m in P.H_MULTS}}
    try:
        er = C.EnergyRow(ops, u, "exact")
        kern = C.Kernels(er)
        c = jnp.asarray([0.0, 1.0])
        rec = C.K2.power_iteration(lambda w: kern.B(er.params, c, 1.0, w), E.random_unit(u.shape[1:], 5901),
                                   rtol=1e-3, maxit=300)
        out["power_LEE_exact_at_saved_state"] = {k: v for k, v in rec.items() if k != "history"}
    except Exception as ex:
        out["power_LEE_error"] = C.E.short_error(ex)
    ops.uP = u
    ops.un = u
    rec = C.K2.power_iteration(lambda v: ops.Nprime(v), E.random_unit(u.shape, 5902), rtol=1e-3, maxit=300)
    out["power_Nprime_at_saved_state"] = {k: v for k, v in rec.items() if k != "history"}
    return {"status": "ok", "eig": out, "h_RK3": cx.S.h_rk3}, {"note": "z = m h_RK3 |lambda|; E2/E4 values read "
                                                                     "from their M4 entries (zL, zN_stable_tangent)"}


def run_HIST(cx, e):
    m = int(e["h_mult"])
    h, info = cx.hist(m, 4)
    row = {"status": "ok", "info": info, "norms": {k: C._f(C._norm(v)) for k, v in h.items()},
           "uref_minus_un_rel": C._f(C._norm(h["uref"] - h["un"])) / C._f(C._norm(h["un"])), "t_f_job_ms": cx.t_f}
    return row, {"rule": "I9: TVD-RK3 Shu-Osher on the E2 stage residual (set C), fixed step h_RK3"}


def scheme_inputs(cx, m, levels=4):
    h, info = cx.hist(m, levels)
    dt = m * cx.S.h_rk3
    ops = cx.ops
    ops.un = h["un"]
    sch = C.Scheme(ops, h, dt)
    uP, _ = sch.predictor("ext3")
    fP = C.sync(ops.f(uP))
    ops.uP = uP
    N4, _ = sch.toprung(uP, fP, "ext3")
    return h, info, dt, sch, uP, fP, N4


def run_U4(cx, e):
    m = int(e["h_mult"])
    h, info, dt, sch, uP, fP, N4 = scheme_inputs(cx, m)
    rh, r1 = time_call(lambda: sch.rhs_horner(uP, fP, N4))
    rt, r2 = time_call(lambda: sch.rhs_term(uP, fP, N4))
    dabs = C._f(C._norm(r1 - r2))
    nr, nun = C._f(C._norm(r2)), C._f(C._norm(h["un"]))
    # r is a near-cancellation of O(||u||) terms: agreement relative to ||r|| is bounded by ~eps ||u|| / ||r||; the
    # check is made relative to the term scale ||u_n|| (deviation 18), both numbers recorded
    return {"status": "ok", "horner": tval(rh), "term_by_term": tval(rt), "rel_diff": dabs / nr,
            "rel_diff_over_un": dabs / nun, "r_over_un": nr / nun, "eps_un_over_r": C.EPS * nun / nr,
            "horner_over_t_f": rh["mean_ms"] / cx.t_f, "term_over_t_f": rt["mean_ms"] / cx.t_f, "t_f_job_ms": cx.t_f,
            "pass_1e-13_of_un": bool(dabs / nun <= 1e-13)}, \
        {"h": dt, "L_applications": {"horner": 4, "term_by_term": 23},
         "criterion": "||r_Horner - r_term|| / ||u_n|| <= 1e-13 (term scale; relative-to-||r|| value also recorded)"}


def run_U5(cx, e):
    m = int(e["h_mult"])
    h, info, dt, sch, uP, fP, N4 = scheme_inputs(cx, m)
    r = sch.rhs_horner(uP, fP, N4)
    out = {"status": "ok", "t_f_job_ms": cx.t_f}
    for vname, v in (("random_unit", E.random_unit(uP.shape, 6001)), ("r", r / C._f(C._norm(r)))):
        rh, a1 = time_call(lambda: sch.A_horner(v))
        ra, a2 = time_call(lambda: sch.A_alt4(v))
        rt, a3 = time_call(lambda: sch.A_term(v))
        n3 = C._f(C._norm(a3))
        out[vname] = {"horner": tval(rh), "alt4": tval(ra), "term_by_term": tval(rt),
                      "horner_vs_term": C._f(C._norm(a1 - a3)) / n3, "alt4_vs_term": C._f(C._norm(a2 - a3)) / n3,
                      "horner_over_t_f": rh["mean_ms"] / cx.t_f, "alt4_over_t_f": ra["mean_ms"] / cx.t_f}
    out["pass_1e-12"] = bool(max(out[k]["horner_vs_term"] for k in ("random_unit", "r")) <= 1e-12 and
                             max(out[k]["alt4_vs_term"] for k in ("random_unit", "r")) <= 1e-12)
    return out, {"h": dt, "applications": {"horner": "5 L + N' (= 6 L + 1 J)", "alt4": "4 L + 1 J",
                                          "term_by_term": "10 L + 1 J"}}


def make_precond(cx, m, cfg, sch, levels=4):
    fam = cfg["family"]
    er = kern = None
    if fam in ("exact", "picard"):
        er, kern = cx.er(m, fam, levels)
    zL = None
    if cfg["precond"] == "M4":
        zz = cx.z(m)
        zL = zz.get("z_L")
        if zL is None:
            raise RuntimeError("M4 needs z_L (E2/E4 M4 entry missing: %s)" % zz)
    A = sch.A_heat_only if cfg.get("matrix") == "heat_only" else sch.A_horner
    return C.Precond(cx.ops, cfg, sch.dt, er, kern, zL, A_apply=A)


def run_U6(cx, e):
    m = int(e["h_mult"])
    p, fam, g, d, inner, tol = e["item"]
    cfg = P.base_cfg(precond=p, family=fam, gamma=g, degree=d, inner=inner, inner_tol=tol if tol else 1e-6)
    h, info, dt, sch, uP, fP, N4 = scheme_inputs(cx, m)
    r = sch.rhs_horner(uP, fP, N4)
    try:
        M = make_precond(cx, m, cfg, sch)
    except RuntimeError as ex:
        return {"status": "not_applicable:%s" % ex}, {}
    cx.ops.reset_counts()
    if M.fs is not None:
        M.fs.log = []
    t0 = time.perf_counter()
    z = C.sync(M.apply(r))
    first = time.perf_counter() - t0
    log = list(M.fs.log) if M.fs is not None else []
    counts = cx.ops.counts()
    statuses = [rr.get("status") for rr in log]
    row, _ = time_call(lambda: M.apply(r))
    fin = E.finite(z)
    ok = fin and all(s in ("ok", "fixed_degree") for s in statuses)
    return {"status": "ok" if ok else ("nonfinite" if not fin else "not_converged"), "time": tval(row),
            "over_t_f": row["mean_ms"] / cx.t_f if row.get("mean_ms") else None, "t_f_job_ms": cx.t_f,
            "first_call_s": first, "inner_iters_per_factor": [rr.get("its") for rr in log],
            "inner_status_per_factor": statuses, "inner_rel_residual_per_factor": [rr.get("rel_residual") for rr in log],
            "counts_one_application": counts, "imag_leak": M.imag_leak, "M6_setup_s": M.setup_s,
            "energy_row_mode": getattr(M.fs.er, "mode", None) if M.fs else None}, {"h": dt, "input": "r (the step's right side)"}


def run_S1(cx, e):
    """Coefficients at 1x (from U4/U5 of this state, recomputed here) + the dt -> 0 limit (10^-3 h_RK3)."""
    out = {}
    r4, _ = run_U4(cx, {"h_mult": 1})
    r5, _ = run_U5(cx, {"h_mult": 1})
    out["rhs_horner_vs_term_over_r"] = r4["rel_diff"]
    out["rhs_horner_vs_term"] = r4["rel_diff_over_un"]           # term scale (deviation 18)
    out["r_over_un"] = r4["r_over_un"]
    out["A_horner_vs_term"] = max(r5[k]["horner_vs_term"] for k in ("random_unit", "r"))
    out["A_alt4_vs_term"] = max(r5[k]["alt4_vs_term"] for k in ("random_unit", "r"))
    # dt -> 0: history at dt0 = 1e-3 h_RK3 (1 RK3 step per level)
    ops = cx.ops
    dt0 = 1e-3 * cx.S.h_rk3
    h, info = C.build_history(ops, cx.rk3, 1, 4, cx.S.h_rk3, dt_override=dt0)
    ops.un = h["un"]
    sch = C.Scheme(ops, h, dt0)
    uP, _ = sch.predictor("ext3")
    fP = ops.f(uP)
    ops.uP = uP
    N4, _ = sch.toprung(uP, fP, "ext3")
    r = sch.rhs_horner(uP, fP, N4)
    cfg = P.base_cfg(precond="M3", family="picard", gamma=0.357, inner="cg_diag", inner_tol=1e-12, outer_tol=1e-12)
    er = C.EnergyRow(ops, h["un"], "picard")
    kern = C.Kernels(er)
    M = C.Precond(ops, cfg, dt0, er, kern)
    delta, orec = C.K4.fgmres(sch.A_horner, M.apply, r, restart=20, tol=1e-12, maxiter=200, wall_limit_s=600.0,
                              warmup=False)
    out["dt0_over_h_RK3"] = 1e-3
    out["delta_rel_u"] = C._f(C._norm(delta)) / C._f(C._norm(uP))
    out["r_rel_u"] = C._f(C._norm(r)) / C._f(C._norm(uP))
    out["outer_status"] = orec.get("status")
    out["outer_its"] = orec.get("its")
    ok = bool(out["rhs_horner_vs_term"] <= 1e-13 and out["A_horner_vs_term"] <= 1e-12 and out["A_alt4_vs_term"] <= 1e-12
              and out["delta_rel_u"] <= 1e-13)
    return {"status": "pass" if ok else "fail", **out}, {
        "criteria": "A forms agree to 1e-12 (relative to ||A v||); r forms agree to 1e-13 relative to ||u_n|| (r is a "
                    "cancellation, deviation 18); ||delta||/||u|| <= 1e-13 at dt = 1e-3 h_RK3 (round-off level)"}


def run_S2(cx, e):
    m = int(e["h_mult"])
    h, info, dt, sch, uP, fP, N4 = scheme_inputs(cx, m)
    ops = cx.ops
    er, kern = cx.er(m, "exact")
    fs = C.FactorSolver(ops, er, kern, dt)
    b = E.random_unit(uP.shape, 6101)
    out = {}
    worst = 0.0
    for name, c in (("gamma1_real", C.G1), ("gamma23_complex", C.G23)):
        z, w, rec = fs.solve(b, (1.0, -c), "gmres10", 1e-13)
        bb = b.astype(jnp.complex128) if isinstance(c, complex) else b
        op5 = (lambda v, _c=c: v - _c * dt * ops.L(v))
        z5, r5 = C.K4.gmres(op5, bb, restart=30, tol=1e-13, maxiter=3000, wall_limit_s=900.0, warmup=False)
        d = C._f(C._norm(z - z5)) / C._f(C._norm(z5))
        mm_exact = bool(np.array_equal(np.asarray(z[0:4]), np.asarray(bb[0:4])))
        mm5 = C._f(C._norm(z5[0:4] - bb[0:4])) / C._f(C._norm(bb[0:4]))
        out[name] = {"energy_row_vs_5field_rel": d, "energy_row_mass_mom_equal_b_exactly": mm_exact,
                     "fivefield_mass_mom_vs_b_rel": mm5, "inner": rec, "fivefield_status": r5.get("status"),
                     "fivefield_its": r5.get("its")}
        worst = max(worst, d)
    ok = bool(worst <= 1e-10 and all(out[k]["energy_row_mass_mom_equal_b_exactly"] for k in out))
    return {"status": "pass" if ok else "fail", "max_rel": worst, **out}, {
        "h": dt, "criterion": "agreement <= 1e-10 (both solves to 1e-13 relative residual); mass/momentum of the "
                              "energy-row solution equal b bitwise"}


def run_S3(cx, e):
    m = int(e["h_mult"])
    h, info = cx.hist(m, 4)
    ops = cx.ops
    ops.un = h["un"]
    dt = m * cx.S.h_rk3
    out = {}
    worst = 0.0
    for s in (6201, 6202):
        v = E.random_unit(h["un"].shape, s)
        t5 = C._poly5(ops.L, C.T5NEG, v, dt)
        z = v.astype(jnp.complex128)
        for g in (C.G1, C.G23, C.G23.conjugate(), C.G45, C.G45.conjugate()):
            z = z - g * dt * ops.L(z)
        d1 = C._f(C._norm(jnp.real(z) - t5)) / C._f(C._norm(t5))
        im1 = C._f(C._imagnorm(z)) / C._f(C._norm(t5))
        y = v - C.G1 * dt * ops.L(v)
        for q in (C.Q23, C.Q45):
            y = C._poly5(ops.L, q, y, dt)
        d2 = C._f(C._norm(y - t5)) / C._f(C._norm(t5))
        out["seed%d" % s] = {"M1_vs_T5": d1, "M1_imag_over_T5": im1, "M2_vs_T5": d2}
        worst = max(worst, d1, d2, im1)
    return {"status": "pass" if worst <= 1e-12 else "fail", "max_rel": worst, **out,
            "M2_quadratics_used": [C.Q23, C.Q45]}, {"h": dt, "note": "products applied forward (no solves); M2 built "
                                                                    "from the computed pairs (deviation 1)"}


# ---------------------------------------------------------------------------------------------- solve entries
def one_step(cx, m, cfg, levels, keep_log=False, R=None):
    """One full step (predictor -> f(u_{n+1})) with phase timers.  Returns (u_next, info)."""
    ops = cx.ops
    h, hinfo = cx.hist(m, levels)
    dt = m * cx.S.h_rk3
    ops.un = h["un"]
    ops.reset_counts()
    sch = C.Scheme(ops, h, dt)
    tm = {"predictor": 0.0, "toprung": 0.0, "rhs": 0.0, "Minv_setup": 0.0, "Minv": 0.0, "Av": 0.0, "final_f": 0.0,
          "outer_solve": 0.0, "Minv_final": 0.0, "update": 0.0}
    final = [False]
    nA, nM = [0], [0]
    T0 = time.perf_counter()
    t = time.perf_counter()
    pinner = cx.er(m, "exact", levels) if cfg["predictor"] == "sbdf4" else None
    uP, pinfo = sch.predictor(cfg["predictor"], pinner)
    fP = C.sync(ops.f(uP))
    ops.uP = uP
    tm["predictor"] = time.perf_counter() - t
    t = time.perf_counter()
    N4, tinfo = sch.toprung(uP, fP, cfg["predictor"], R=R)
    N4 = C.sync(N4)
    tm["toprung"] = time.perf_counter() - t
    t = time.perf_counter()
    r = C.sync(sch.rhs_horner(uP, fP, N4))
    tm["rhs"] = time.perf_counter() - t
    eest = None
    if cfg.get("eta") is not None:                      # E5c Change B: e_est (2 heat JVPs) timed as its own phase
        t = time.perf_counter()
        eest = C._f(C._norm(_e5c().top_partial(sch, N4)))
        tm["e_est"] = time.perf_counter() - t
    Aop = sch.A_heat_only if cfg.get("matrix") == "heat_only" else sch.A_horner

    def A_t(v):
        t1 = time.perf_counter()
        out = C.sync(Aop(v))
        tm["Av"] += time.perf_counter() - t1
        nA[0] += 1
        return out
    t = time.perf_counter()
    M = make_precond(cx, m, cfg, sch, levels)
    tm["Minv_setup"] = time.perf_counter() - t
    if M.fs is not None:
        M.fs.keep_log = keep_log
        M.fs.log = []

    def M_t(v):
        t1 = time.perf_counter()
        out = C.sync(M.apply(v))
        dtm = time.perf_counter() - t1
        tm["Minv"] += dtm
        if final[0]:
            tm["Minv_final"] += dtm
        nM[0] += 1
        return out
    outer, tol = cfg["outer"], float(cfg["outer_tol"])
    thr = None
    if eest is not None:
        fl = cx.e5c_floor(m)
        thr = max(float(cfg["eta"]) * eest, fl)
        tol = thr / C._f(C._norm(r))
    t = time.perf_counter()
    if outer == "fgmres":
        delta, orec = C.K4.fgmres(A_t, M_t, r, restart=int(cfg["restart"]), tol=tol, maxiter=C.OUTER_MAXIT,
                                  wall_limit_s=C.OUTER_WALL, warmup=False)
        delta = C.sync(delta)
        tm["outer_solve"] = time.perf_counter() - t
    elif outer in ("gmres", "bicgstab"):
        if outer == "gmres":
            y, orec = C.K2.gmres(lambda yy: A_t(M_t(yy)), r, restart=int(cfg["restart"]), tol=tol,
                                 maxiter=C.OUTER_MAXIT, wall_limit_s=C.OUTER_WALL, warmup=False)
        else:
            y, orec = C.K4.bicgstab(lambda yy: A_t(M_t(yy)), r, tol=tol, maxiter=C.OUTER_MAXIT,
                                    wall_limit_s=C.OUTER_WALL, warmup=False)
        y = C.sync(y)
        tm["outer_solve"] = time.perf_counter() - t
        final[0] = True
        delta = M_t(y)                                   # the final M^-1 (delta = M^-1 y), timed as its own phase
        final[0] = False
    else:
        raise ValueError(outer)
    t = time.perf_counter()
    un1 = C.sync(C._add(uP, delta))
    tm["update"] = time.perf_counter() - t
    t = time.perf_counter()
    fn1 = C.sync(ops.f(un1))
    tm["final_f"] = time.perf_counter() - t
    t_step = time.perf_counter() - T0
    info = {"e_est": eest, "threshold_abs": thr, "tol_rel_used": tol, "t_step_s": t_step, "phases_s": dict(tm), "n_A_applications": nA[0], "n_Minv_applications": nM[0],
            "counts": ops.counts(), "outer": orec, "pinfo": pinfo, "tinfo": tinfo, "M_setup_A_applications":
            M.setup_A_applications, "imag_leak": M.imag_leak,
            "inner_log": (list(M.fs.log) if (M.fs is not None and keep_log) else None),
            "energy_row_mode": (M.fs.er.mode if M.fs is not None else None), "hist_info": hinfo}
    return (un1, fn1, uP, r, delta, sch), info


def summarize_inner(log):
    by_slot = {}
    for rr in log or []:
        by_slot.setdefault(rr.get("slot"), []).append(rr.get("its"))
    return {str(k): v for k, v in by_slot.items()}


def run_solve(cx, e):
    cfg, m = e["cfg"], int(e["h_mult"])
    levels = 5 if cfg["predictor"] in ("ext3h4", "ext4", "sbdf4") else 4
    try:
        (un1, fn1, uP, r, delta, sch), info = one_step(cx, m, cfg, levels, keep_log=True)
    except RuntimeError as ex:
        if str(ex).startswith("not_applicable") or "needs z_L" in str(ex):
            return {"status": "not_applicable:%s" % ex}, {}, None
        raise
    h, _ = cx.hist(m, levels)
    Aop = sch.A_heat_only if cfg.get("matrix") == "heat_only" else sch.A_horner
    tr = C._f(C._norm(r - Aop(delta))) / C._f(C._norm(r))                 # recomputed, outside the timed step
    delta_file = None
    if e.get("phase") == "C3":                                            # S4: solve-error constant vs the 1e-12 entry
        dd = os.path.join(P.POOL, "deltas")
        os.makedirs(dd, exist_ok=True)
        delta_file = os.path.join(dd, P.safe_name(e["entry_id"]) + ".npy")
        tmp = delta_file + ".tmp.%d.npy" % os.getpid()
        np.save(tmp, np.asarray(delta))
        os.replace(tmp, delta_file)
        delta_file = {"path": delta_file, "sha256": E.sha256_file(delta_file), "r_l2": C._f(C._norm(r)),
                      "delta_l2": C._f(C._norm(delta))}
    fin = E.finite(un1)
    se = C.step_error(un1, h["uref"]) if fin else None
    pe = C.step_error(uP, h["uref"])
    orec = info["outer"]
    tol = float(cfg["outer_tol"])
    if not fin:
        status = "nonfinite"
    elif np.isfinite(tr) and tr <= tol:
        status = "ok"
    else:
        status = orec.get("status") if orec.get("status") in ("wall_limit", "nonfinite") else "not_converged"
    walls, phases = [], []
    n_timed = 0
    if status == "ok":
        nt = NTIMED if info["t_step_s"] <= LONG_RUN_S else max(2, int(TIMED_BUDGET_S // info["t_step_s"]))
        for _ in range(nt):
            _, inf2 = one_step(cx, m, cfg, levels, keep_log=False)
            walls.append(inf2["t_step_s"] * 1e3)
            phases.append(inf2["phases_s"])
        n_timed = nt
    w = np.asarray(walls) if walls else None
    ph_mean = {k: float(np.mean([p[k] for p in phases])) * 1e3 for k in phases[0]} if phases else \
        {k: v * 1e3 for k, v in info["phases_s"].items()}
    t_step = float(w.mean()) if w is not None else None
    # D10 point 5 split: (a) predictor + f(u^P), (b) top rung, (c) right side, (d) k x (M^-1 + A v + bookkeeping) =
    # the outer-solve wall, (e) final M^-1, (f) f(u_{n+1}); the u^P + delta update and M^-1 set-up are listed too
    ph_sum = sum(ph_mean.get(k, 0.0) for k in ("predictor", "toprung", "rhs", "e_est", "Minv_setup", "outer_solve",
                                               "Minv_final", "update", "final_f"))
    k_out = info["outer"].get("its") or 0
    minv_loop = ph_mean["Minv"] - ph_mean["Minv_final"]
    book_loop = ph_mean["outer_solve"] - minv_loop - ph_mean["Av"]
    split = {"a_predictor_plus_fP": ph_mean["predictor"], "b_toprung": ph_mean["toprung"], "c_rhs": ph_mean["rhs"],
             "d_outer_solve_total": ph_mean["outer_solve"], "d_Minv_in_loop": minv_loop, "d_Av_in_loop": ph_mean["Av"],
             "d_bookkeeping_in_loop": book_loop, "e_final_Minv": ph_mean["Minv_final"], "f_final_f": ph_mean["final_f"],
             "Minv_setup": ph_mean["Minv_setup"], "update_uP_plus_delta": ph_mean["update"],
             "c2_e_est": ph_mean.get("e_est", 0.0),
             "k_outer": k_out, "n_Minv_in_loop": info["n_Minv_applications"] - (1 if cfg["outer"] != "fgmres" else 0),
             "n_Av_in_loop": info["n_A_applications"],
             "per_iteration": {"Minv": (minv_loop / k_out) if k_out else None,
                               "Av": (ph_mean["Av"] / k_out) if k_out else None,
                               "bookkeeping": (book_loop / k_out) if k_out else None},
             "sum_of_phases": ph_sum, "t_step": t_step if t_step is not None else info["t_step_s"] * 1e3}
    split["sum_minus_t_step"] = split["sum_of_phases"] - split["t_step"]
    split["sum_over_t_step"] = split["sum_of_phases"] / split["t_step"] if split["t_step"] else None
    split["in_t_f"] = {kk: (vv / cx.t_f if isinstance(vv, float) else vv) for kk, vv in split.items()
                       if kk not in ("per_iteration", "k_outer", "n_Minv_in_loop", "n_Av_in_loop", "sum_over_t_step")}
    split["per_iteration_in_t_f"] = {kk: (vv / cx.t_f if vv is not None else None)
                                     for kk, vv in split["per_iteration"].items()}
    zz = cx.z(m)
    cnt = info["counts"]
    row = {"state": cx.state, "grid": cx.grid, "h_mult": m, "z_L": zz.get("z_L"), "z_N": zz.get("z_N"),
           "predictor": cfg["predictor"], "precond": cfg["precond"] + ("-P" if cfg["family"] == "picard" else ""),
           "gamma_or_degree": cfg.get("degree") if cfg.get("degree") is not None else cfg.get("gamma"),
           "inner_solver": cfg["inner"], "inner_tol": cfg["inner_tol"], "warm_start": cfg["warm"],
           "outer_solver": cfg["outer"], "restart": cfg.get("restart"), "outer_tol": tol,
           "k_outer": orec.get("its"), "inner_iters_per_factor": summarize_inner(info["inner_log"]),
           "n_f": cnt["f"], "n_heat_jvp": cnt["heat_jvp"], "n_energy_row_ops": cnt["energy_row_ops"],
           "n_full_jvp": cnt["full_jvp"], "n_vector_ops": cnt["vector_ops"], "n_temp_jvp": cnt["temp_jvp"],
           "t_predictor": ph_mean["predictor"], "t_rhs": ph_mean["rhs"], "t_toprung": ph_mean["toprung"],
           "t_Minv_setup": ph_mean["Minv_setup"], "t_Minv_total": ph_mean["Minv"], "t_Av_total": ph_mean["Av"],
           "t_final_f": ph_mean["final_f"],
           "t_bookkeeping": book_loop, "t_outside_phases": (t_step - ph_sum) if t_step is not None else
           (info["t_step_s"] * 1e3 - ph_sum), "cost_split": split,
           "t_step": t_step, "t_step_mean_ms": t_step, "t_step_std_ms": float(w.std()) if w is not None else None,
           "t_step_min_ms": float(w.min()) if w is not None else None, "t_step_all_ms": walls, "n_timed": n_timed,
           "t_step_warmup_ms_incl_compile": info["t_step_s"] * 1e3,
           "t_f_job": cx.t_f, "t_step_over_tf": (t_step / cx.t_f) if t_step is not None else None,
           "true_residual": tr, "outer_status": orec.get("status"), "outer_true_final_residual":
               orec.get("true_final_residual"),
           "step_error_abs_E": se["abs_rms"]["E"] if se else None, "step_error_abs": se["abs_rms"] if se else None,
           "step_error_rel": se["rel_l2"] if se else None, "predictor_error": pe["rel_l2"],
           "predictor_error_abs": pe["abs_rms"], "n_A_applications": info["n_A_applications"],
           "n_Minv_applications": info["n_Minv_applications"], "M_setup_A_applications": info["M_setup_A_applications"],
           "imag_leak": info["imag_leak"], "energy_row_mode": info["energy_row_mode"],
           "peak_mem_GB": (E.peak_bytes() or 0) / 1e9, "status": status,
           "inner_statuses": sorted(set(str(rr.get("status")) for rr in (info["inner_log"] or []))),
           "rk3_steps_history": info["hist_info"]["rk3_steps"], "un_sha256": info["hist_info"]["un_sha256"],
           "pinfo": info["pinfo"], "tinfo": info["tinfo"], "delta_file": delta_file,
           "m7": ({k_: cfg.get(k_) for k_ in ("m7kind", "heat", "stencil", "flux", "order")}
                  if cfg["precond"] == "M7" else None), "role": e.get("role")}
    if str(e.get("phase", "")).startswith("E5c") and fin:
        row["e5c"] = e5c_extras(cx, m, cfg, sch, un1, h)
    hist = {"outer_history": orec.get("history"), "outer_true_residuals": orec.get("true_residuals"),
            "inner": info["inner_log"]}
    extra = {"cfg": cfg, "h": m * cx.S.h_rk3, "h_RK3": cx.S.h_rk3, "z_src": zz, "unit": cx.unit,
             "timing_rule": "I8: warm-up run (untimed, compile, counts, errors) + n_timed full steps; failures: n_timed=0"}
    return row, extra, hist


def run_notrun(cx, e):
    return {"status": "not_run:%s" % e["why"]}, {"rule": "I10"}


def run_S5(cx, e):
    import e1_ad as AD
    m, cfg = int(e["h_mult"]), e["cfg"]
    ops = cx.ops
    h, info, dt, sch, uP, fP, N4 = scheme_inputs(cx, m)
    Rs = cx.S.residual("C", False)                                       # stock residual for nested AD (E1/E3)
    ad = AD.make_ad(Rs.f)
    u1, u2 = sch.rungs12(uP)
    Rfun = jax.jit(lambda u, a, b: 3.0 * ad["d2"](u, b, b) + 6.0 * ad["d3"](u, a, a, b) + ad["d4"](u, a, a, a, a))
    rowR, Rv = time_call(lambda: Rfun(uP, u1, u2), ntimed=3)
    out = {"status": "ok", "R_time": tval(rowR), "R_over_t_f": rowR["mean_ms"] / cx.t_f if rowR.get("mean_ms") else None,
           "R_norm": C._f(C._norm(Rv)), "N4_norm_R0": C._f(C._norm(N4)), "t_f_job_ms": cx.t_f}
    Wc = _e5c()                                         # E5c C2: e_R and e_R / e_est where R is computed exactly
    ops.un, ops.uP = h["un"], uP
    e_est = C._f(C._norm(Wc.top_partial(sch, N4)))
    e_R = C._f(C._norm(Wc.top_partial(sch, Rv)))
    out.update(e_est=e_est, e_R=e_R, e_R_over_e_est=(e_R / e_est) if e_est > 0 else None)
    res = {}
    for name, R in (("R0", None), ("R_exact", Rv)):
        (un1, fn1, uPP, r, delta, sch2), inf = one_step(cx, m, cfg, 4, R=R)
        tr = C._f(C._norm(r - sch2.A_horner(delta))) / C._f(C._norm(r))
        se = C.step_error(un1, h["uref"])
        res[name] = {"true_residual": tr, "step_error_rel": se["rel_l2"], "step_error_abs": se["abs_rms"],
                     "k_outer": inf["outer"].get("its"), "t_step_untimed_ms": inf["t_step_s"] * 1e3}
    out["steps"] = res
    out["step_error_ratio_Rexact_over_R0"] = res["R_exact"]["step_error_rel"] / res["R0"]["step_error_rel"]
    return out, {"cfg": cfg, "from": e.get("from"), "R": "3 f''[u2,u2] + 6 f'''[u1,u1,u2] + f''''[u1,u1,u1,u1] at u^P, "
                                                         "nested jax.jvp of the stock (non-stable-tangent) residual"}


VSTEP_TOL_C = 1e-11          # E4's wrapper-vs-stepper rel-l2 threshold (TOL_STEPPER), kept for set C
VSTEP_CELL = 1e-13           # KB/E4 round-off class rule: per-cell |diff| / (dt x stencil-magnitude scale)


def run_vstep(e):
    """D10/D11: wrapper vs one JAX-Fluids EULER stepper stage, as E2/E4 verify states, for term sets C and G with the
    lane limiters.  Set C: E4's criterion rel-l2 <= 1e-11.  Set G (the check TGVr_128 failed in E4 at 1.45e-11 with a
    1.65e-11 rounding floor): the round-off-aware criterion of the same class as KB tarm_val / E4 deviation 14 -- every
    cell |u_new - u - dt f_G| <= 1e-13 dt S_heat + 4 ulp(u_new), S_heat the per-cell stencil-magnitude scale of the
    CENTRAL4 heat term (ScalarAny.flux_scale); mass/momentum rows within 4 ulp.  TGVr_64 (E4-verified) is the control:
    the verdict for TGVr_128 is pass only if the control passes the same criteria."""
    import e2_wrapper as W
    from e1_wrapper import Residual
    g = int(e["grid"])
    ctx = {"reused": reused_shas()}
    E.assert_l40s()
    S = ST.State("TGVr", g, allow_unverified=True)
    case_rs = json.load(open(S.files["case_restart"]))
    sc = C.ScalarAny(S)
    u = S.u
    out = {"builder_verified": S.builder_verified, "h_RK3": S.h_rk3, "t": S.t}
    ok = True
    for ts in ("C", "G"):
        RE = Residual(case_rs, W.numerical_setup_for(S.num, ts, S.lane_limiters, integrator="EULER"))
        u0 = RE.state()
        restore = C._f(C._norm(u0 - u)) / C._f(C._norm(u))
        dt = float(RE.dt)
        u1 = C.sync(RE.advance(1))
        R = W.build_residual(S.case, S.num, ts, S.lane_limiters, False, S.t, dt)
        f = C.sync(jax.jit(R.f)(u))
        d = np.asarray(u1) - (np.asarray(u) + dt * np.asarray(f))
        a1 = np.asarray(u1)
        ulp4 = 4.0 * np.spacing(np.abs(a1))
        rel_l2 = float(np.linalg.norm(d) / max(np.linalg.norm(dt * np.asarray(f)), 1e-300))
        rec = {"dt": dt, "dt_eq_h_RK3_rel": abs(dt - S.h_rk3) / S.h_rk3, "restore_vs_state_rel": restore,
               "rel_l2_vs_dt_f": rel_l2, "finite": bool(np.all(np.isfinite(d)))}
        if ts == "C":
            rec["pass"] = bool(rel_l2 <= VSTEP_TOL_C and rec["finite"] and restore <= 1e-14)
            rec["criterion"] = "rel-l2 ||u_new - u - dt f|| / ||dt f|| <= 1e-11 (E4 TOL_STEPPER)"
        else:
            T0 = sc.temperature(u)
            Sh = np.asarray(sc.flux_scale(T0))
            lim_E = VSTEP_CELL * dt * Sh + ulp4[4]
            ratio_E = np.abs(d[4]) / lim_E
            ratio_m = np.abs(d[0:4]) / np.maximum(ulp4[0:4], 1e-300)
            rec.update({"max_cell_ratio_E": float(ratio_E.max()), "n_cells_E_above": int((ratio_E > 1.0).sum()),
                        "max_cell_ratio_mass_mom_over_4ulp": float(ratio_m.max()),
                        "max_abs_d_E": float(np.abs(d[4]).max()), "max_dt_S_heat": float((dt * Sh).max()),
                        "e4_style_rel_l2": rel_l2})
            rec["pass"] = bool(rec["finite"] and ratio_E.max() <= 1.0 and ratio_m.max() <= 1.0 and restore <= 1e-14)
            rec["criterion"] = ("every cell |d_E| <= 1e-13 dt S_heat + 4 ulp(u_new_E); |d_rho,m| <= 4 ulp(u_new); "
                                "S_heat = CENTRAL4 heat-term stencil-magnitude scale (KB tarm_val class)")
        out[ts] = rec
        ok = ok and rec["pass"]
        del RE, R, f, u1, d
        gc.collect()
    row = {"status": "pass" if ok else "fail", **out}
    return row, {"rule": "D10/D11 TGVr_128 inclusion gate; TGVr_64 = control"}, ctx


def run_vstep_group(entries):
    res = {}
    for e in sorted(entries, key=lambda z: z["grid"]):              # control (64) first
        if is_recorded(e["entry_id"]):
            d = P.load_entry(e["entry_id"])
            res[e["grid"]] = d["row"]["status"]
            continue
        row, extra, ctx = run_vstep(e)
        if e["grid"] == 128:
            ctrl = res.get(64)
            row["control_TGVr_64"] = ctrl
            if ctrl != "pass" and row["status"] == "pass":
                row["status"] = "fail"
                row["reason"] = "control TGVr_64 did not pass the same criteria"
        res[e["grid"]] = row["status"]
        record(e, row, extra, ctx)
        gc.collect()


def _e5c():
    if P.E5C_CODE not in sys.path:
        sys.path.insert(0, P.E5C_CODE)
    import e5c_work
    return e5c_work


def e5c_extras(cx, m, cfg, sch, un1, h):
    """C1/C2/2.3: e_est (stacked 2-norm, energy row, per-field RMS), threshold, the converged (1e-12) step of the same
    configuration (untimed, cached per configuration) and the solve-induced error with its ratios."""
    W = _e5c()
    ops = cx.ops
    ops.un, ops.uP = h["un"], sch.ops.uP
    N4 = cx.e5c_cache.get(("N4", m))
    ev = W.top_partial(sch, cx.e5c_N4(m, sch))
    out = {"e_est": C._f(C._norm(ev)), "e_est_E": C._f(C._norm(ev[4])), "e_est_rms": C.rms_fields(ev),
           "floor_C5": cx.e5c_floor(m)}
    key = P.cfg_name(dict(cfg, eta=None, outer_tol=1e-12))
    if key not in cx.e5c_cache:
        c12 = dict(cfg, eta=None, outer_tol=1e-12)
        (u12, _, _, _, _, _), inf12 = one_step(cx, m, c12, 4, keep_log=False)
        cx.e5c_cache[key] = (u12, inf12["outer"].get("its"), inf12["outer"].get("status"))
    u12, k12, st12 = cx.e5c_cache[key]
    d = un1 - u12
    sie = C._f(C._norm(d))
    se_abs = C._f(C._norm(un1 - h["uref"]))
    se12 = C.step_error(u12, h["uref"])
    out.update({"solve_induced_l2": sie, "solve_induced_E": C._f(C._norm(d[4])), "solve_induced_rms": C.rms_fields(d),
                "step_error_abs_l2": se_abs, "converged_step_error_rel": se12["rel_l2"],
                "converged_step_error_abs": se12["abs_rms"], "converged_k": k12, "converged_status": st12,
                "solve_induced_over_e_est": sie / out["e_est"] if out["e_est"] > 0 else None,
                "solve_induced_over_step_error": sie / se_abs if se_abs > 0 else None})
    return out


def _e5b():
    if P.E5B_CODE not in sys.path:
        sys.path.insert(0, P.E5B_CODE)
    import e5b_work
    return e5b_work


def run_e5b_kind(cx, e):
    W = _e5b()
    k = e["kind"]
    if k == "BMARCH":
        return W.run_BMARCH(cx, e, P, one_step)
    if k in ("CA", "EEST"):
        Wc = _e5c()
        return {"CA": Wc.run_CA, "EEST": Wc.run_EEST}[k](cx, e)
    if k == "CMARCH":
        _e5c()
        return W.run_BMARCH(cx, e, P, one_step)
    return {"BSELF": W.run_BSELF, "P1": W.run_P1, "P2": W.run_P2, "P3": W.run_P3, "P4": W.run_P4,
            "BU": W.run_BU}[k](cx, e)


def _mods():
    for d in (P.E5B_CODE, P.E5C_CODE, P.E5E_CODE, P.E5F_CODE, P.E5D_CODE):
        if d not in sys.path:
            sys.path.insert(0, d)
    import e5d_work
    import e5e_work
    import e5f_work
    return e5d_work, e5e_work, e5f_work


def run_d_kind(cx, e):
    DW, EW, FW = _mods()
    k = e["kind"]
    if k == "SMK":
        return EW.run_SMK(cx, e)
    table = {"C1": DW.run_C1, "C2": DW.run_C2, "C3": DW.run_C3, "C4": DW.run_C4, "C5": DW.run_C5, "C6": DW.run_C6,
             "C7": DW.run_C7, "C8": DW.run_C8, "EESTD": DW.run_EESTD, "CAD": DW.run_CAD, "KVAL": DW.run_KVAL,
             "DSOLVE": DW.run_DSOLVE, "DMARCH": DW.run_DMARCH, "ES1": EW.run_S1, "ES2": EW.run_S2, "ES3": EW.run_S3,
             "OM": EW.run_OM, "D1": EW.run_D1, "D3": EW.run_D3, "F1": FW.run_F1, "F2": FW.run_F2}
    return table[k](cx, e)


def run_multi_group(entries):
    """Groups whose entries belong to several states (E5b / E5d checks): one Ctx per state, in entry order."""
    import re as _re
    order, bystate = [], {}
    for e in entries:
        parts = e["entry_id"].split("|")
        q = next((x for x in parts[1:] if _re.fullmatch(r"[A-Za-z0-9]+_(64|128)", x)), P.sg(*P.D_CHK_STATE))
        if q not in bystate:
            order.append(q)
            bystate[q] = []
        bystate[q].append(e)
    for q in order:
        st, g = q.rsplit("_", 1)
        run_entries(st, int(g), bystate[q])


def run_bchk_group(entries):
    """E5b checks: entries for several states; one Ctx per state (fresh process already)."""
    bystate = {}
    for e in entries:
        q = e["entry_id"].split("|")[2] if e["kind"] != "BSELF" else P.sg(*P.E5B_CHK[0])
        bystate.setdefault(q, []).append(e)
    for q, ents in bystate.items():
        st, g = q.rsplit("_", 1)
        run_entries(st, int(g), ents)


DISPATCH = {"U1": run_U1, "U2": run_U2, "U3": run_U3, "VAL": run_VAL, "D2": run_D2, "EIG": run_EIG, "HIST": run_HIST,
            "U4": run_U4, "U5": run_U5, "U6": run_U6, "S1": run_S1, "S2": run_S2, "S3": run_S3, "notrun": run_notrun,
            "S5": run_S5, "BSELF": run_e5b_kind, "P1": run_e5b_kind, "P2": run_e5b_kind, "P3": run_e5b_kind,
            "P4": run_e5b_kind, "BU": run_e5b_kind, "BMARCH": run_e5b_kind, "CA": run_e5b_kind,
            "EEST": run_e5b_kind, "CMARCH": run_e5b_kind}
for _k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "EESTD", "CAD", "KVAL", "DSOLVE", "DMARCH", "ES1", "ES2",
           "ES3", "OM", "D1", "D3", "F1", "F2", "SMK"):
    DISPATCH[_k] = run_d_kind


def scalar_gate(cx):
    """I2 gate: the scalar exact energy-row operator d_E G_E w = H'(T)[w/(rho c_v)] vs the five-field heat JVP's energy
    row, 3 random w at the saved state.  Returns the max relative difference (None if there is no scalar operator)."""
    ops, u = cx.ops, cx.S.u
    sc = ops.sc
    if sc is None:
        return None
    T0 = sc.temperature(u)
    D = u[0] * sc.cv
    jH = jax.jit(lambda T, y: jax.jvp(sc.H_pure, (T,), (y,))[1])
    worst = 0.0
    for s in (5701, 5702, 5703):
        w = E.random_unit(u.shape[1:], s)
        a = jH(T0, w / D)
        b = ops._jG(u, jnp.zeros_like(u).at[4].set(w))[4]
        worst = max(worst, C._f(C._norm(a - b)) / C._f(C._norm(b)))
    return worst


GATE_TOL = 1e-10


def run_entries(state, grid, entries):
    cx = Ctx(state, grid)
    g = scalar_gate(cx)
    cx.unit["scalar_gate_rel"] = g
    if g is None or not (np.isfinite(g) and g <= GATE_TOL):
        cx.ops.force_exact_5field = True              # exact family -> five-field heat JVP restricted to the row (I2)
    cx.unit["exact_energy_row_mode"] = "exact_5field" if cx.ops.force_exact_5field else "exact_scalar"
    print("   gate: scalar exact energy-row operator vs five-field heat JVP rel %s -> %s" %
          (g, cx.unit["exact_energy_row_mode"]), flush=True)
    order = sorted(entries, key=lambda z: (z.get("h_mult") or 0))
    cur_m = None
    for e in order:
        eid = e["entry_id"]
        if is_recorded(eid):
            continue
        m = e.get("h_mult")
        if m is not None and m != cur_m:
            cx.drop_hists_except(m)
            cur_m = m
        t0 = time.perf_counter()
        hist = None
        try:
            if e["kind"] == "solve":
                row, extra, hist = run_solve(cx, e)
            else:
                row, extra = DISPATCH[e["kind"]](cx, e)
        except Exception as ex:
            st = E.classify(ex)
            if st == "OOM":
                row, extra = {"status": "OOM"}, {"error": E.short_error(ex)}
            elif isinstance(ex, FloatingPointError):
                row, extra = {"status": "nonfinite"}, {"error": str(ex)}
            else:                                                     # unattended: record the failure, continue (I17)
                tb = traceback.format_exc()
                print("== entry %s raised:\n%s" % (eid, tb), flush=True)
                row = {"status": "error:%s" % type(ex).__name__}
                extra = {"error": E.short_error(ex), "traceback": tb[-3000:]}
            gc.collect()
        row.setdefault("entry_wall_s", time.perf_counter() - t0)
        extra.setdefault("unit", cx.unit)
        record(e, row, extra, cx.ctx, hist=hist)
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--checks")
    a = ap.parse_args()
    if a.checks:
        groups = {g: (p, ents) for g, p, ents in P.checks_plan()}
        params, ents = groups[a.checks]
        gid = a.checks
    else:
        groups = {g: (p, ents) for g, p, ents in P.plan()}
        params, ents = groups[a.group]
        gid = a.group
    t0 = time.perf_counter()
    try:
        if params["kind"] == "VSTEP":
            run_vstep_group(ents)
        elif params["kind"] == "BCHK":
            run_bchk_group(ents)
        elif params["kind"] == "MULTI":
            run_multi_group(ents)
        else:
            run_entries(params["state"], params["grid"], ents)
    except Exception:
        print("== E5 group %s raised:\n%s" % (gid, traceback.format_exc()), flush=True)
        progress("%s worker raised: %s" % (gid, traceback.format_exc().strip().splitlines()[-1]))
        raise
    print("== E5 group %s done in %.1f s, peak %.2f GB" % (gid, time.perf_counter() - t0,
                                                            (E.peak_bytes() or 0) / 1e9), flush=True)


if __name__ == "__main__":
    main()
