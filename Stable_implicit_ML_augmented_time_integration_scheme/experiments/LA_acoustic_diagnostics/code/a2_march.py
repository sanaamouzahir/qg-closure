"""L-A2 section 2/3 marches on the Taylor-Green copies (laptop CPU, deterministic, float64).

Protocol (E29 fixed window, E31 interim ramp start, E31 Table-1 stop rule):
  window   common end time t0 + 24 dt(CFL 1) for every CFL in {1, 2, 3, 4, 6, 8} (integer interval counts 24/12/8/6/4/3)
  start    E31 spec 4.2 ramp: sizes h_r, h_r, 2h_r, ..., dt/2, h_r = dt/2^K, K = ceil(log2(M/8)) >= 1; first ramp step
           from the ts1 history at size h_r (u_-1 = u0 - h_r f0, f_-1 = f0 - h_r Jf0); later ramp steps (u0, f0) as
           N_{n-1}; then the march at dt from t0 + dt.  No RK3 start.
  step     E29 Step29 (production pieces imported read-only), FD chord, predictor SBDF2 exact L, GCRO(10) kept space,
           tau_in 3e-3, caps 10 passes / 100 inner, true-residual monitor
  stop     E1 + guard (E25, c = 1e-3, TGV), floor band OFF, stall2g (E31 stall2g_install logic, verbatim port)
  arms     H   heat-only, temperature form (E29 AcPrec 'HT', k = 1, heat CG 1e-3)
           P   product, at-rest heat-consistent B_P (E29 'AC', k = 1, COCG 1e-6)
           P2  boosted product (E29 'AC', bp = 'f2k')
           X   per-mode exact inverse of the chord at the volume-mean state of u_n (rebuilt per step: 10 JVPs at the
               uniform state + one 5x5 inverse per mode)
           X3  L-A3 hybrid: z = X r + X (r - A X r)   (one chord product = 2 f per application)
           XR  (v1.2 section 2b) X + chord rebuilt every pass (refresh at the latest iterate, f reused, kept cleared)
           HR  (v1.2 section 2b control) H + chord rebuilt every pass
  error    vs RK3 at h_RK3/4 from the same t0 (reference cached in results/A2/ref)
  cost     counted f per step (true residuals, chord products, start) + M^-1 applications; FFT-apply unit cost measured
           against one f (a2_units.py)
Usage: python a2_march.py N ks CFL arm [wname]   (arm in H, P, P2, X, X3, XR, HR)  -> results/A2/march/N<N>_cfl<C>_<arm>_<w>.json (resumable)"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a1_lib as AL  # noqa: E402
import jax.numpy as jnp  # noqa: E402

ST, O = AL.ST, AL.O
S8, S6, R = ST.S8, ST.S6, ST.R
OUT = os.path.join(os.path.dirname(HERE), "results", "A2")
os.makedirs(os.path.join(OUT, "march"), exist_ok=True)
os.makedirs(os.path.join(OUT, "ref"), exist_ok=True)
H_RAMP = 8.0
WINDOW_CFL1_INTERVALS = 24
STALL = {}


def install_rules():
    """guarded E1 (band OFF) + stall2g, once per process."""
    F_, GD = ST._rules()
    GD.install(F_, "TGV", band=False)
    base = F_.E1Rule
    if getattr(base, "_la_stall2g", False):
        return F_
    if "FAIL_divergence_guard" not in tuple(getattr(F_, "FAIL_KINDS", ())):
        F_.FAIL_KINDS = tuple(getattr(F_, "FAIL_KINDS", ())) + ("FAIL_divergence_guard",)

    class Stall2Rule(base):                 # E31 e31_run.stall2g_install logic (= E27 c1_gate / o2_cg make_stall2(guard))
        _la_stall2g = True

        def __init__(self, g0, st):
            super().__init__(g0, st)
            self._o2_run = 0

        def update(self, g):
            if not math.isfinite(g) or g > 10.0 * self.g0:
                acc, kind, thr = super().update(g)
                if self.log:
                    self.log[-1]["clause_base"] = kind
                    self.log[-1]["clause"] = "FAIL_divergence_guard"
                return True, "FAIL_divergence_guard", thr
            prev = self.hist[-1]
            defer = False
            if self.floor is None and math.isfinite(g) and math.isfinite(prev) and g >= 0.9 * prev:
                self._o2_run += 1
                defer = self._o2_run < 2
            else:
                self._o2_run = 0
            if not defer:
                return super().update(g)
            self.hist.append(float("inf"))
            try:
                out = super().update(g)
            finally:
                del self.hist[-2]
            STALL["deferred"] = STALL.get("deferred", 0) + 1
            return out
    F_.E1Rule = Stall2Rule
    return F_


def ramp_sizes(M, dt):
    K = max(1, int(math.ceil(math.log2(max(M / H_RAMP, 1.0000001)))))
    hr = dt / 2.0 ** K
    sizes = [hr] + [hr * 2.0 ** k for k in range(K)]
    assert abs(sum(sizes) - dt) <= 1e-12 * dt
    return K, sizes


class Arm:
    def __init__(self, name, st, gas):
        self.name, self.st, self.gas = name, st, gas
        self.n_apply, self.n_fft, self.n_chord = 0, 0, 0
        ops, un, dt = st.ops, st.un, st.dt
        if name in ("H", "P", "P2"):
            mh = ST.heat_block_class()(ops, un, dt, st.c["tau_cg"])
            po = {"H": ("HT", {}), "P": ("AC", {}), "P2": ("AC", {"bp": "f2k"})}[name]
            self.pc = ST.AcPrec(st, mh, po[0], k=1, **po[1])
            self.mh = mh
            self.f = self.pc.apply
        else:
            N = un.shape[1]
            ctx = {"N": N, "dt": dt, "ops": ops, "gas": gas, "ws": st.ws, "un": un,
                   "smax": float(jnp.max(jnp.sqrt(gas.gamma * gas.prim(un)[2] / gas.prim(un)[0])))}
            sy = AL.symbols(ctx)
            self.Xi = AL.X_apply(np.linalg.inv(sy["Ah"]), N)
            if name == "X":
                self.f = self._x
            elif name == "X3":
                self.f = self._x3
            else:
                raise ValueError(name)

    def _x(self, v):
        self.n_fft += 1
        return self.Xi(v)

    def _x3(self, v):
        z0 = self._x(v)
        self.n_chord += 1
        return z0 + self._x(v - self.st.A(z0))

    def apply(self, v):
        self.n_apply += 1
        return self.f(v)

    def counters(self):
        out = {"Minv": self.n_apply, "fft_apply": self.n_fft, "chord_in_prec": self.n_chord}
        if hasattr(self, "pc"):
            out.update({k: v for k, v in self.pc.counters().items() if k in ("heat_blocks", "shift_solves", "S_matvecs",
                                                                            "heat_cg_its", "cocg_breakdown")})
        return out


REBUILD_ARMS = {"XR": "X", "HR": "H"}          # spec L-A2 v1.2 section 2b: chord rebuilt every pass (one change)


def run_step(cx, hist, dt, ws, arm_name, gas, F_, rebuild=None, probe=None):
    """rebuild: None -> True for the 2b arms (XR, HR), False otherwise; can be forced (identity check).
    2b (E12 arm b / E31 K-family logic): before EVERY GCRO solve, including pass 1 (at the predictor), the chord
    linearisation point moves to the latest iterate u^k with f(u^k) reused from its residual (no extra f; the heat
    Jacobian L stays at u_n), and the kept Krylov space is cleared.  probe: optional dict filled with per-pass checks."""
    if rebuild is None:
        rebuild = arm_name in REBUILD_ARMS
    arm_name = REBUILD_ARMS.get(arm_name, arm_name)
    """One implicit-slope step (Step29.run logic, band OFF + stall2g, arm-provided M^-1).  Returns (u, fu, q, info)."""
    st = ST.Step29(cx, hist, dt, ws, "TGV")
    ops = cx.ops
    ops.un = hist["un"]
    c, h, L, nrm = st.c, st.h, st.L, st.norm
    w = nrm.w
    un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
    nf0 = st.nf
    t0 = time.perf_counter()
    Nn, Nn1 = fn - L(un), fn1 - L(un1)
    uP, pinfo, _ = S8.pred_exactL_pc(ops, un, un1, Nn, Nn1, dt, c["tau_P"], c["tau_cg_pred"])
    F = ST.F8w(ws, L, dt, un, Nn, Nn1)
    arm = Arm(arm_name, st, gas)
    As = lambda zs: (S8._sync_tree(st.A(zs / w) * w), None, None)  # noqa
    Ms = lambda vs: S8._sync_tree(arm.apply(vs / w) * w)  # noqa
    G0, _ = st.Geval(uP, F)
    g0 = nrm(G0)
    rule = F_.E1Rule(g0, st)
    solver = ST.GCROTrue(As, Ms, c["restart"], c["tau_in"], c["inner_cap"], 200)
    kept = R.Kept()
    outer, status, fired = [], "not_converged", "cap_hit"
    u, r = uP, G0
    ok0 = math.isfinite(g0) and bool(S6._isfin(G0))
    if not ok0:
        status, fired = "nonfinite", "nonfinite_before_solve"
    k = 0
    n_refresh = 0
    u_last, fu_last = uP, st._lastGd["fu"]
    while ok0 and k < c["outer_cap"]:
        if rebuild:
            st.refresh_A(u_last, fu_last)
            kept = R.Kept()
            n_refresh += 1
            assert kept.n == 0
            if probe is not None:                     # identity: FD chord product at the refreshed point vs exact JVP
                v = jnp.asarray(np.random.default_rng(k).standard_normal(u_last.shape)) * w ** -1 * 1e-3
                Jfd = st.jfd_n(v)
                Jex = ops._jC(u_last, v)
                probe.setdefault("chord_rel_err", []).append(float(S6.f_(S6._n2(Jfd - Jex)) / S6.f_(S6._n2(Jex))))
                probe.setdefault("kept_at_solve", []).append(kept.n)
        dS, rS, _, _, srec = solver.solve(r * w, kept)
        d = S8._sync_tree(dS / w)
        st._e1_d.append(float(nrm(d)))
        u = u + d
        G1, Gd1 = st.Geval(u, F)
        u_last, fu_last = u, Gd1["fu"]
        g1 = nrm(G1)
        st0, kind, thr = rule.update(g1)
        outer.append({"k": k + 1, "its": srec["new"], "status": srec["status"], "G_over_G0": g1 / g0, "clause": kind})
        k += 1
        if not bool(S6._isfin(u)) or not math.isfinite(g1):
            status, fired = "nonfinite", "nonfinite"
            break
        if st0:
            status, fired = ("failed_stop_rule" if kind.startswith("FAIL") else "ok"), kind
            break
        r = G1
    if fired == "cap_hit":
        status = "failed_stop_rule"
    Gd = st._lastGd
    info = {"status": status, "stop": fired, "passes": len(outer), "rebuild": bool(rebuild), "n_refresh": n_refresh, "inner_its": [o["its"] for o in outer],
            "inner_total": sum(o["its"] for o in outer), "G_over_G0": [o["G_over_G0"] for o in outer],
            "inner_cap_hit": any(o["its"] >= c["inner_cap"] and o["status"] != "ok" for o in outer),
            "n_f": st.nf - nf0, "n_L": L.n, "prec": arm.counters(), "pred_its": pinfo.get("fgmres_its"),
            "wall_s": time.perf_counter() - t0, "dt": dt}
    return u, Gd["fu"], Gd["Jfu"], info


def reference(S, ops, t_ends, tag):
    """RK3 at h_RK3/4 from S.u to the sorted end times (cached in results/A2/ref)."""
    out, need = {}, []
    for te in sorted(set(t_ends)):
        fn = os.path.join(OUT, "ref", "%s_%.10f.npz" % (tag, te))
        if os.path.exists(fn):
            out[te] = jnp.asarray(np.load(fn)["u"])
        else:
            need.append(te)
    if not need:
        return out
    hb = S.h_rk3 / 4.0
    u, t = S.u, S.t
    for te in sorted(set(t_ends)):
        n = int(math.ceil((te - t) / hb - 1e-9))
        if n > 0:
            u = ST.rk3(ops, u, (te - t) / n, n)
            t = te
        if te in need:
            np.savez(os.path.join(OUT, "ref", "%s_%.10f.npz" % (tag, te)), u=np.asarray(u), t=te)
        out[te] = u
    return out


def main():
    N, ks, cfl, arm = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    wn = sys.argv[5] if len(sys.argv) > 5 else "pe_pfloor"
    fn = os.path.join(OUT, "march", "N%d_cfl%g_%s_%s.json" % (N, cfl, arm, wn))
    if os.path.exists(fn):
        return
    F_ = install_rules()
    ws = AL.weights(wn)
    S = AL.JX.developed_state("TGV", N, ks) if os.path.exists(os.path.join(AL.RES, "states", "TGV_%d_ks%g_t1.2.npz" % (N, ks))) \
        else _e29_state(N, ks)
    ops = AL.JX.make_ops(S)
    cx = ST.Cx(S, ops)
    gas = O.Gas(*cx.gas)
    cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3)
    M = cfl / cfl_h
    dt = M * S.h_rk3
    M1 = 1.0 / cfl_h
    nint = int(round(WINDOW_CFL1_INTERVALS / cfl))
    assert abs(nint * cfl - WINDOW_CFL1_INTERVALS) < 1e-9, (cfl, nint)
    t_end = S.t + WINDOW_CFL1_INTERVALS * M1 * S.h_rk3
    ref = reference(S, ops, [t_end], "TGV_%d_ks%g" % (N, ks))[t_end]
    nrm_ref = S6.Norm(ref)
    row = {"N": N, "ks": ks, "cfl": cfl, "M": M, "dt": dt, "arm": arm, "weights": wn, "n_intervals": nint,
           "t_end": t_end, "steps": [], "ramp": []}
    u0 = S.u
    f0 = ops._f(u0)
    e = S8.EPS_C * (1.0 + S6.f_(S6._n2(u0))) / S6.f_(S6._n2(f0))
    Jf0 = (ops._f(u0 + e * f0) - f0) / e
    K, sizes = ramp_sizes(M, dt)
    row["ramp_K"], row["f_start_hist"] = K, 3
    hist = {"un1": u0 - sizes[0] * f0, "fn1": f0 - sizes[0] * Jf0, "un": u0, "fn": f0, "Jfn": Jf0}
    status = "ok"
    u = None
    for kk, sk in enumerate(sizes):
        if kk > 0:
            hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu, "Jfn": q}
        u, fu, q, info = run_step(cx, hist, sk, ws, arm, gas, F_)
        info["size_over_dt"] = sk / dt
        row["ramp"].append(info)
        print("ramp %d/%d %s passes %d inner %s nf %d" % (kk + 1, len(sizes), info["stop"], info["passes"], info["inner_its"], info["n_f"]), flush=True)
        if info["status"] != "ok":
            status = "failed_ramp"
            break
    if status == "ok":
        hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu, "Jfn": q}
        for j in range(2, nint + 1):
            un_prev = hist
            u, fu, q, info = run_step(cx, hist, dt, ws, arm, gas, F_)
            info["j"] = j
            row["steps"].append(info)
            print("j=%d %s passes %d inner %s nf %d" % (j, info["stop"], info["passes"], info["inner_its"], info["n_f"]), flush=True)
            if info["status"] != "ok":
                status = "failed_step"
                break
            hist = {"un2": un_prev["un1"], "fn2": un_prev["fn1"], "un1": un_prev["un"], "fn1": un_prev["fn"], "un": u, "fn": fu}
    row["status"] = status
    row["completed_steps"] = len([s for s in row["steps"] if s["status"] == "ok"]) + (1 if all(r["status"] == "ok" for r in row["ramp"]) else 0)
    if status == "ok":
        row["err_end"] = float(nrm_ref(u - ref))
    row["f_total"] = row["f_start_hist"] + sum(r["n_f"] for r in row["ramp"]) + sum(s["n_f"] for s in row["steps"])
    row["inner_per_pass_median"] = float(np.median([i for s in row["steps"] for i in s["inner_its"]])) if row["steps"] else None
    json.dump(AL.jsonable(row), open(fn, "w"))
    print("DONE", N, cfl, arm, status, row.get("err_end"), row["f_total"], flush=True)


def _e29_state(N, ks):
    AL.JX.STATES = os.path.join(AL.EXP, "E29_acoustic_factor_3D", "results", "states")
    S = AL.JX.developed_state("TGV", N, ks)
    AL.JX.STATES = os.path.join(AL.RES, "states")
    return S


if __name__ == "__main__":
    main()
