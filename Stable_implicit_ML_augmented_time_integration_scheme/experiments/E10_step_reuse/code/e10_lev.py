"""E10 Addendum 2 (user, 2026-10-06): cost levers, each measured alone.  Imports jax only in run_entry -> Slurm GPU only.
    python e10_lev.py --stage L1|L3 --entries | --remaining      (no jax)
    python e10_lev.py --entry <id with | as __>
Results: results/levers/entries.  Base: the per-case reuse combination (items 1+2+3+5 on the weak heater, item 1 alone on
Taylor-Green and the blast), e10_reuse.StepR, S0 stop; heat preconditioner = env E10_PREC (an e10_ab arm name; default
"cg1e-3" = production, used when Block A had not reported at submission).
Lockstep per cell (10 steps): the FIRST arm marches; every arm starts each step from its history; answer check =
|u_arm - u_first| / (first arm's one-step error at step 1 vs RK3 at dt/ceil(M) from the same u_n) <= 0.1.

Lever 1: tau_in in {1e-3 (first), 3e-3, 1e-2, 3e-2}; no code change (cfg tau_in).
Lever 3: the chord matrix A's products only (the residual G keeps the full double-precision f):
  3a "frozen": J_n v = jax.jvp of f with the WENO5-Z nonlinear weights FROZEN at u_n (linear in v).  Built WITHOUT
     editing JAX-Fluids: a SEPARATE residual instance (same case / heater / t / dt / limiters) whose reconstruction
     stencil's bound method reconstruct_xi is wrapped by a jax.custom_jvp (primal = the original method unchanged;
     tangent = sum_k omega_k(u) dp_k, i.e. the stable-tangent formula of e2_weno_tangent WITHOUT the d omega terms) --
     the same in-memory instance patch the production stable tangent uses.
  3b "fp32": J_n v = (f32(u_n + e v) - f32(u_n))/e with f32 = the same residual traced in float32 under
     jax.enable_x64(False) (state cast to float32; result cast back), e = 1e-3 (1 + |u_n|_2)/|v|_2; f32(u_n) once/step.
  Probe at step 1 (outside the timers): product error of 3a and 3b against the double-precision FD product (c = 1e-7)
  and against the stable-tangent JVP, on 3 random unit vectors and 3 solver vectors (the first preconditioned Krylov
  vectors of the step); 3a linearity |J(v+w) - Jv - Jw| / |Jv + Jw|; f32 output dtype; t_f32 / t_f and t_jvp / t_f.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e10_gpu as G  # noqa: E402

LV = os.path.join(G.RES, "levers")
ENT_LV = os.path.join(LV, "entries")
NSTEPS = 10
EPS32_C = 1e-3
L1_ARMS = [("tin1e-3", {"tau_in": 1e-3}, None), ("tin3e-3", {"tau_in": 3e-3}, None),
           ("tin1e-2", {"tau_in": 1e-2}, None), ("tin3e-2", {"tau_in": 3e-2}, None)]
L3_ARMS = [("base", {}, None), ("frozen_weno", {}, "frozen"), ("fp32", {}, "fp32")]
CELLS = {"L1": [("Q1a", 128, 20.0, "V1235"), ("TGVr", 64, 2.0, "V1")],
         "L3": [("Q1a", 128, 20.0, "V1235"), ("TGVr", 64, 2.0, "V1"), ("B2", 64, 1.0, "V1")]}
CELLS["L3r"] = list(CELLS["L3"])   # rerun of L3 after the 2026-10-07 float32-trace crash (L3 entries kept as recorded)
CELLS["L3s"] = list(CELLS["L3"])   # 3a only (float32 arm disabled) after L3r failed the same way (state pollution)


def mt(M):
    return ("%g" % M).replace(".", "p")


def entries(stage):
    return ["%s|%s_%d|x%s" % (stage, st, g, mt(M)) for st, g, M, _ in CELLS[stage]]


def epath(eid):
    return os.path.join(ENT_LV, eid.replace("|", "__") + ".json")


def remaining(stage):
    return sum(0 if os.path.exists(epath(e)) else 1 for e in entries(stage))


# ================================================================================================ jax part
def patch_frozen(rs):
    """custom_jvp on ONE WENO5Z instance: primal unchanged, tangent with the nonlinear weights frozen."""
    jax, jnp = G.jax, G.jnp
    assert type(rs).__name__ == "WENO5Z", type(rs).__name__
    orig = rs.reconstruct_xi
    dr, eps, cr = rs._dr, rs.eps, rs._cr
    cache = {}

    def build(axis, j):
        S_ = rs.s_[j][axis]

        @jax.custom_jvp
        def rec(buf):
            return orig(buf, axis, j)

        @rec.defjvp
        def rec_jvp(primals, tangents):
            (b,), (db,) = primals, tangents
            y = rec(b)
            u0, u1, u2, u3, u4 = [b[s] for s in S_]
            d0, d1, d2, d3, d4 = [db[s] for s in S_]
            A = ((u0 - 2 * u1 + u2, u0 - 4 * u1 + 3 * u2), (u1 - 2 * u2 + u3, u1 - u3),
                 (u2 - 2 * u3 + u4, 3 * u2 - 4 * u3 + u4))
            beta = [13.0 / 12.0 * jnp.square(p) + 1.0 / 4.0 * jnp.square(q) for p, q in A]
            tau = jnp.abs(beta[0] - beta[2])
            al = [dr[k] * (1.0 + tau / (beta[k] + eps)) for k in range(3)]
            S = al[0] + al[1] + al[2]
            om = [al[k] / S for k in range(3)]
            dp = [cr[0][0] * d0 + cr[0][1] * d1 + cr[0][2] * d2,
                  cr[1][0] * d1 + cr[1][1] * d2 + cr[1][2] * d3,
                  cr[2][0] * d2 + cr[2][1] * d3 + cr[2][2] * d4]
            return y, om[0] * dp[0] + om[1] * dp[1] + om[2] * dp[2]
        return rec

    def new(buffer, axis, j, dx=None, **kwargs):
        k = (axis, j)
        if k not in cache:
            cache[k] = build(axis, j)
        return cache[k](buffer)
    new._e10_frozen_weights = True
    rs.reconstruct_xi = new
    return orig


class ProductModes:
    """Per-Ctx compiled alternative products."""

    def __init__(self, cx, fp32=False):
        """fp32 = False (default since 2026-10-07): the float32 product is NOT built.  A float32 trace of a JAX-Fluids
        residual object pollutes that object (it fails with an int32/int64 index clash and leaves cached index arrays
        behind; observed on the production residual cx.ops.RC, after which every double-precision f evaluation failed,
        jobs 25113617 and 25106436).  A genuine float32 product is deferred (coordinator 2026-10-07)."""
        jax, jnp = G.jax, G.jnp
        self.cx = cx
        self.notes = {}
        # 3a
        try:
            Rf = cx.S.residual("C", False)
            rs = Rf.ss.convective_flux_solver.reconstruction_stencil
            patch_frozen(rs)
            self.jvp_frozen = jax.jit(lambda u, v: jax.jvp(Rf.f, (u,), (v,))[1])
            y = self.jvp_frozen(cx.S.u, cx.S.u)                       # self-validation: compiles and runs once
            assert bool(jnp.all(jnp.isfinite(y))), "frozen-weight JVP not finite"
            self.notes["frozen"] = "ok: WENO5Z instance patched (separate residual object)"
        except Exception as ex:
            self.jvp_frozen = None
            self.notes["frozen"] = "skipped: %s" % G.E.short_error(ex)
        # 3b: disabled unless fp32=True; then ONLY on its own residual instance, never the production one
        self.f32 = None
        if not fp32:
            self.notes["fp32"] = "not built (deferred; a float32 trace pollutes the residual object it runs through)"
            return
        R32 = cx.S.residual("C", True)
        assert R32 is not cx.ops.RC and R32.ss is not cx.ops.RC.ss, "float32 trace must not touch the production residual"
        fC = R32.f
        try:
            with jax.enable_x64(False):
                self._f32j = jax.jit(fC)

            def f32(u):
                u32 = u.astype(jnp.float32)
                with jax.enable_x64(False):
                    y = self._f32j(u32)
                return y
            y = f32(cx.S.u)
            assert bool(jnp.all(jnp.isfinite(y))), "float32 f not finite"
            self.f32 = f32
            self.notes["fp32"] = "ok"
            self.notes["fp32_output_dtype"] = str(y.dtype)
        except Exception as ex:
            self.f32 = None
            self.notes["fp32"] = ("skipped: float32 trace of the x64-built JAX-Fluids residual failed (%s); true single "
                                  "precision would need a residual built in a float32 process (JAX-Fluids precision is "
                                  "process-global), not attempted" % G.E.short_error(ex))

    def timings(self):
        E, cx, jnp = G.E, self.cx, G.jnp
        u = cx.S.u
        v = E.random_unit(u.shape, 991)
        out = {}
        if self.f32 is not None:
            r, _ = E.time_callable(lambda: self.f32(u), ntimed=10)
            out["t_f32_over_tf"] = r["mean_ms"] / cx.t_f if r.get("mean_ms") else None
        if self.jvp_frozen is not None:
            r, _ = E.time_callable(lambda: self.jvp_frozen(u, v), ntimed=10)
            out["t_jvp_frozen_over_tf"] = r["mean_ms"] / cx.t_f if r.get("mean_ms") else None
        r, _ = E.time_callable(lambda: cx.ops._jC(u, v), ntimed=10)
        out["t_jvp_stable_over_tf"] = r["mean_ms"] / cx.t_f if r.get("mean_ms") else None
        return out


def make_step_class(modes, mode_box):
    R, S8, jnp = G.R, G.S8, G.jnp

    class StepL(R.StepR):
        n_alt = 0
        _b32 = None

        def jfd(self, v, cat, diag=False):
            m = mode_box["mode"]
            if m is None:
                return R.StepR.jfd(self, v, cat, diag)
            nv = G.f_(G._n2(v))
            if nv == 0.0:
                return jnp.zeros_like(v)
            self.n_alt += 1
            if not diag:
                self.cat[cat] += 1                        # counted as a product evaluation (not an f64 f)
            if m == "frozen":
                return modes.jvp_frozen(self.un, v)
            if self._b32 is None:
                self._b32 = modes.f32(self.un)
            e = EPS32_C * (1.0 + self.unl2) / nv
            return ((modes.f32(self.un + e * v) - self._b32) / e).astype(jnp.float64)
    return StepL


def probe(cx, modes, hist, dt, solver_vecs):
    """Product errors at u_n (outside every timer)."""
    E, WK, jnp = G.E, G.WK, G.jnp
    un = hist["un"]
    fn = hist["fn"]
    unl2 = G.f_(G._n2(un))
    b32 = modes.f32(un) if modes.f32 is not None else None
    vs = [("random%d" % i, E.random_unit(un.shape, 7700 + i)) for i in range(3)] + \
         [("solver%d" % i, v) for i, v in enumerate(solver_vecs[:3])]
    out = []
    for nm, v in vs:
        nv = G.f_(G._n2(v))
        fd = WK.fd_prod(cx.ops._f, un, fn, v, unl2)
        st = cx.ops._jC(un, v)
        e = EPS32_C * (1.0 + unl2) / nv
        r = {"vector": nm, "fd64_vs_stableJVP": WK.rel_l2(fd, st), "eps_fp32": e}
        if b32 is not None:
            p32 = ((modes.f32(un + e * v) - b32) / e).astype(jnp.float64)
            r.update(fp32_vs_fd64=WK.rel_l2(p32, fd), fp32_vs_stableJVP=WK.rel_l2(p32, st))
        if modes.jvp_frozen is not None:
            fz = modes.jvp_frozen(un, v)
            r.update(frozen_vs_fd64=WK.rel_l2(fz, fd), frozen_vs_stableJVP=WK.rel_l2(fz, st))
        out.append(r)
    lin = None
    if modes.jvp_frozen is not None:
        a, b = vs[0][1], vs[1][1]
        Ja, Jb, Jab = modes.jvp_frozen(un, a), modes.jvp_frozen(un, b), modes.jvp_frozen(un, a + b)
        lin = WK.rel_l2(Jab, Ja + Jb)
    return {"per_vector": out, "frozen_linearity": lin, "eps_fp32_formula": "1e-3 (1 + |u_n|_2)/|v|_2",
            "u_n_l2": unl2}


def run_cell(cx, eid, stage, M, vname):
    S6, R, WK = G.S6, G.R, G.WK
    prec = os.environ.get("E10_PREC", "cg1e-3")
    if prec != "cg1e-3":
        import e10_ab as AB
        MH = AB.make_arm_mheat(S6, G.jnp, G.C)
        MH.arm = [a for a in AB.ARMS if a[0] == prec][0]
        R.MHeat = MH
    arms = L1_ARMS if stage == "L1" else [a for a in L3_ARMS if not (stage == "L3s" and a[2] == "fp32")]
    modes = ProductModes(cx) if stage != "L1" else None
    box = {"mode": None}
    StepL = make_step_class(modes, box)
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    t0 = time.perf_counter()
    hist0 = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, hs))
    v = G.VARIANTS[vname]
    vcfg = {"items": v["items"], "rec": v.get("rec")}
    if modes is not None:
        arms = [a for a in arms if not (a[2] == "frozen" and modes.jvp_frozen is None)
                and not (a[2] == "fp32" and modes.f32 is None)]
    svec = []

    def hook_maker(st):
        def hook(d):
            svec.extend([z / st.norm.w for z in d["Z"][:3]])
        return hook

    def step(arm, hist, mem, hook=False):
        box["mode"] = arm[2]
        c = G.P.cfg(G.P.NEW, **arm[1])
        st = StepL(cx, hist, dt, c, vcfg)
        if hook:
            st.hook = hook_maker(st)
        u, f, q, info, mo = st.run(mem)
        return u, f, info, mo, st
    for arm in arms:                                       # warm-up (compilation), discarded
        step(arm, hist0, G.init_mem(vname, hist0))
        gc.collect()
    extra = {}
    if modes is not None:
        extra["product_modes"] = modes.notes
        extra["timings"] = modes.timings()
    mems = {a[0]: G.init_mem(vname, hist0) for a in arms}
    hist, uref = dict(hist0), hist0["un"]
    tL = float(cx.unit.get("t_L_exact_ms") or 0.0)
    steps, err1, status = [], None, "ok"
    for k in range(1, NSTEPS + 1):
        uref_new = cx.march_rk3(uref, ns, hs)
        rec = {"step": k, "arms": {}}
        u0 = f0 = None
        for arm in arms:
            u, f, info, mo, st = step(arm, hist, mems[arm[0]], hook=(k == 1 and arm is arms[0] and modes is not None))
            mems[arm[0]] = mo
            nrm = st.norm
            nv = max(info["new_vectors_total"], 1)
            isolve = info["phases_s"].get("i_solve", 0.0)
            r = {"status": info["status"], "passes": info["m_outer"], "capped": info.get("capped"),
                 "stalled": info.get("stalled"), "new_vectors_per_pass": info["new_vectors_per_pass"],
                 "new_vectors": info["new_vectors_total"], "n_f": info["n_f"], "n_alt_products": st.n_alt,
                 "n_L": info["n_L"], "cg_its_step": info["cg_its_heat"], "t_step_tf": info["t_step_s"] * 1e3 / cx.t_f,
                 "per_vector_tf": {"products_incl_their_L": info["A_s"] * 1e3 / cx.t_f / nv,
                                   "CG": info["Minv_s"] * 1e3 / cx.t_f / nv,
                                   "orth_and_bookkeeping": max(isolve - info["A_s"] - info["Minv_s"], 0.0) * 1e3 / cx.t_f / nv,
                                   "L_all_est": info["n_L"] * tL / cx.t_f / nv},
                 "contraction_per_pass": [o.get("contraction_true") for o in info["outer"]],
                 "chord_defect_per_pass": [o.get("chord_defect") for o in info["outer"]],
                 "G_true": info["G_norms_true"], "G_final_over_G0": info["G_final_over_G0"],
                 "err": nrm(u - uref_new)}
            if arm is arms[0]:
                u0, f0 = u, f
                if k == 1:
                    err1 = nrm(u - uref_new)
            else:
                d = nrm(u - u0)
                r["diff_vs_first"] = d
                r["answer_ratio"] = d / err1 if err1 else None
                r["answer_pass"] = bool(err1 and d <= 0.1 * err1)
                del u, f
            rec["arms"][arm[0]] = r
            gc.collect()
        if k == 1 and modes is not None:
            rec["probe"] = probe(cx, modes, hist, dt, svec)
            extra["probe_step1"] = rec["probe"]
        steps.append(rec)
        G.write_step(eid, k, rec, os.path.join(LV, "steps"))
        G.log("%s step %d: %s" % (eid, k, {a: (rr["passes"], rr["new_vectors"], round(rr["t_step_tf"], 1),
                                               rr.get("answer_ratio")) for a, rr in rec["arms"].items()}))
        if not bool(S6._isfin(u0)):
            status = "nonfinite_first_arm"
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u0, "fn": f0}
        uref = uref_new
    summ = {}
    import numpy as np
    for a in arms:
        rs = [s["arms"][a[0]] for s in steps]
        mean = lambda key: float(np.mean([x[key] for x in rs]))
        con = [c for x in rs for c in x["contraction_per_pass"] if c]
        chd = [c for x in rs for c in x["chord_defect_per_pass"] if c]
        summ[a[0]] = {"passes": mean("passes"), "new_vectors": mean("new_vectors"), "t_step_tf": mean("t_step_tf"),
                      "n_f": mean("n_f"), "n_capped": sum(1 for x in rs if x["capped"]),
                      "per_vector_tf": {kk: float(np.mean([x["per_vector_tf"][kk] for x in rs]))
                                        for kk in rs[0]["per_vector_tf"]},
                      "contraction_median": float(np.median(con)) if con else None,
                      "chord_defect_median": float(np.median(chd)) if chd else None,
                      "tau_in": a[1].get("tau_in", 1e-3),
                      "answer_max": None if a is arms[0] else max(x["answer_ratio"] for x in rs),
                      "answer_all_pass": True if a is arms[0] else all(x["answer_pass"] for x in rs),
                      "status_all_ok": all(x["status"] == "ok" for x in rs)}
        s = summ[a[0]]
        s["pred_rho_chord_plus_tau_in"] = (s["chord_defect_median"] + s["tau_in"]) if s["chord_defect_median"] else None
    return dict({"status": status, "stage": stage, "M": M, "dt": dt, "variant": vname, "items": v["items"],
                 "preconditioner": prec, "arms": [a[0] for a in arms], "steps": steps, "summary": summ,
                 "err1_first": err1, "t_f_ms": cx.t_f, "unit": cx.unit, "wall_s": time.perf_counter() - t0,
                 "slope": "FD (c = 1e-7), production"}, **extra)


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    G._jax_imports()
    stage, sg, mx = eid.split("|")
    st, gr = sg.rsplit("_", 1)
    cell = [c for c in CELLS[stage] if c[0] == st and c[1] == int(gr) and mt(c[2]) == mx[1:]][0]
    G.log("start %s" % eid)
    cx = G.WK.Ctx(st, int(gr))
    row = G.guarded(run_cell, cx, eid, stage, cell[2], cell[3])
    G.write(eid, row, ENT_LV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="L1")
    ap.add_argument("--entry")
    ap.add_argument("--entries", action="store_true")
    ap.add_argument("--remaining", action="store_true")
    a = ap.parse_args()
    if a.entries:
        print(" ".join(e.replace("|", "__") for e in entries(a.stage)))
        return
    if a.remaining:
        print(remaining(a.stage))
        return
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
