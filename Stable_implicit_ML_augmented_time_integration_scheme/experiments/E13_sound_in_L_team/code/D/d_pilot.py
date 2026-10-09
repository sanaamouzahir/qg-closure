"""E9 Part D GPU pilot driver -- PREPARED, NOT SUBMITTED.  Imports jax only inside run_entry (Slurm GPU job), never
on the login node.  The SAME run_cell is exercised on the laptop toy:  python e9_pilot.py --toy  (CPU jax venv).
    python e9_pilot.py --entries | --remaining          (no jax)
    python e9_pilot.py --entry "<id>"                   (one fresh process per entry; skipped if recorded)
Scheme under test = e9_step.Step9: production implicit-slope step (E8) + sound in L (L_ac, 6th-order central) +
acoustic+heat elimination preconditioner (five factors) + exact-L_tot predictor preconditioned by the elimination +
relaxed option-2 weights + residual 'Glin' (linearised frozen-WENO-weight flux about u^P; the frozen-weight JVP is
the E10 lever-3a patch, imported read-only from ../../../E10_step_reuse/code/e10_lev.py) + floored momentum norm.
The slope stays the production FD (c = 1e-7) of the residual's f (exact for the affine f_G).  Control = production
E8 step (Step8, option-B weights, full residual).  Cells (spec Part D):
  D2  factor-solve diagnostic on the weak-heater and Taylor-Green states: elimination residual, CG its, cost (t_f),
      theta CFL_ac in {1, 5, 20, 50}
  D4  Taylor-Green 64^3, M = 2, 4, 8, 16, 20 steps (+ control at M = 2, 4)
  D5  weak heater 128^3, 20x, 10 steps (+ control)
  D6  shocked blast 64^3, M = 1, 2, 10 steps
Per step: passes, inner its, CG its per factor, capped flag, chord defect per pass, phys (min rho, p), cost split;
step-1 error vs RK3 at dt/ceil(M) from the same u_n (E8/E10 reference convention).  Logged diagnostics of the spec
addendum (checkerboard energy of p and rho; low-Mach pressure spread vs RK3) are computed per step.
Entries -> results/partD/entries/<id>.json (atomic)."""
import argparse
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(E9)
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
E10_CODE = os.path.join(EXP, "E10_step_reuse", "code")
RES = os.path.join(E9, "results", "partD")
ENT = os.path.join(RES, "entries")

CFG9 = {"resid": "Glin", "weights": "relaxed", "mfloor": True}
CELLS = [("D2|Q1a_128", "Q1a", 128, None, 0, "factor"), ("D2|TGVr_64", "TGVr", 64, None, 0, "factor")] + \
        [("D4|TGVr_64|x%g" % M, "TGVr", 64, M, 20, "E9") for M in (2, 4, 8, 16)] + \
        [("D4c|TGVr_64|x%g" % M, "TGVr", 64, M, 20, "control") for M in (2, 4)] + \
        [("D5|Q1a_128|x20", "Q1a", 128, 20.0, 10, "E9"), ("D5c|Q1a_128|x20", "Q1a", 128, 20.0, 10, "control")] + \
        [("D6|B2_64|x%g" % M, "B2", 64, M, 10, "E9") for M in (1, 2)]


def entries():
    return [c[0] for c in CELLS]


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def remaining():
    return sum(0 if os.path.exists(epath(e)) else 1 for e in entries())


def write(eid, row):
    os.makedirs(ENT, exist_ok=True)
    tmp = epath(eid) + ".tmp"
    json.dump(row, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, epath(eid))


# ------------------------------------------------------------------------------------------- jax part
def _imports(redirect=True):
    for p in (E8_CODE, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import e8_paths as P
    if redirect:
        for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                     ("HIST_DIR", os.path.join(RES, "e8_redirect_histories")),
                     ("STEPS_DIR", os.path.join(RES, "e8_redirect_steps")), ("ATTEMPTS_DIR", os.path.join(RES, "attempts")),
                     ("CLAIMS_DIR", os.path.join(RES, "claims")), ("LOGS_DIR", os.path.join(E9, "logs")),
                     ("PROGRESS_LOG", os.path.join(E9, "logs", "e8_redirect.log")),
                     ("STOP_FILE", os.path.join(RES, "STOP"))):
            setattr(P, k, v)                       # in-memory redirect: E8 files are never written
    import e8_step as S8
    import e8_scheme as S6
    import e8_worker as WK
    import e9_step as ST
    return P, S8, S6, WK, ST


def frozen_jvp_for(cx):
    """Lever-3a frozen-weight JVP on a separate residual instance (E10 patch_frozen, imported read-only)."""
    if hasattr(cx, "jvp_frozen"):
        return cx.jvp_frozen                         # toy context supplies its own
    if E10_CODE not in sys.path:
        sys.path.append(E10_CODE)
    import e10_lev as LV
    import jax
    LV.G._jax_imports(redirect=False)
    Rf = cx.S.residual("C", False)
    LV.patch_frozen(Rf.ss.convective_flux_solver.reconstruction_stencil)
    return jax.jit(lambda u, v: jax.jvp(Rf.f, (u,), (v,))[1])


def checkerboard_energy(q):
    import numpy as np
    q = np.asarray(q)
    q = q - q.mean()
    out = []
    for a in range(q.ndim):
        sgn = (-1.0) ** np.arange(q.shape[a])
        shape = [1] * q.ndim
        shape[a] = -1
        out.append(abs(np.sum(q * sgn.reshape(shape))) / q.size)
    rms = float(np.sqrt(np.mean(q * q)))
    return float(np.sqrt(np.mean(np.square(out)))) / rms if rms > 0 else 0.0


def run_cell(cx, eid, M, nsteps, kind, ST, S8, S6, WK, P):
    import numpy as np
    import jax.numpy as jnp
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    u0 = cx.S.u
    hist = cx.start_hist(u0, cx.march_rk3(u0, ns, dt / ns))
    cfg = dict(P.NEW)
    Step9 = ST.make_step_class()
    if kind == "E9":
        cx.jvp_frozen = frozen_jvp_for(cx)
    rows, status = [], "ok"
    g, R = cx.gas
    for k in range(nsteps):
        un = hist["un"]
        t0 = time.perf_counter()
        if kind == "control":
            st = S8.Step8(cx, hist, dt, cfg)
        else:
            st = Step9(cx, hist, dt, dict(cfg, **CFG9))
        u1, f1, _, info = st.run()
        wall = time.perf_counter() - t0
        row = {"k": k + 1, "wall_s": wall, "status": info["status"], "stop": info["stop_fired"], "passes": info["m_outer"],
               "inner": [o["fgmres_its"] for o in info["outer"]], "capped": info["capped"],
               "G_over_G0": [o["G_over_G0"] for o in info["outer"]], "n_f": info["n_f"], "n_Lk": info.get("n_Lk"),
               "pred_its": info["pred"].get("fgmres_its"), "e9": info.get("e9"), "phys_u_next": info.get("phys_u_next"),
               "cost_split_s": info.get("cost_split_s")}
        g_ = [1.0] + row["G_over_G0"]
        row["chord_defect_per_pass"] = [g_[i + 1] / g_[i] for i in range(len(g_) - 1) if g_[i] > 0]
        if k == 0:
            uref = cx.march_rk3(un, ns, dt / ns)
            row["step1_err_vs_rk3_rel"] = float(jnp.linalg.norm(u1 - uref) / jnp.linalg.norm(uref))
        if info["status"] == "nonfinite" or not bool(S6._isfin(u1)):
            rows.append(row)
            status = "nonfinite at step %d" % (k + 1)
            break
        rho = u1[0]
        p = (g - 1.0) * (u1[4] - 0.5 * (u1[1] ** 2 + u1[2] ** 2 + u1[3] ** 2) / rho)
        row["checkerboard_p"] = checkerboard_energy(p)
        row["checkerboard_rho"] = checkerboard_energy(rho)
        row["p_spread"] = float(jnp.sqrt(jnp.mean((p - p.mean()) ** 2)) / p.mean())
        rows.append(row)
        hist = {"un1": hist["un"], "un": u1, "fn1": hist["fn"], "fn": f1, "Jfn": cx.jf(u1, f1)}
    return {"id": eid, "kind": kind, "M": M, "dt": dt, "status": status, "steps": rows, "cfg9": CFG9 if kind == "E9" else None}


def run_factor_diag(cx, eid, ST):
    import numpy as np
    import jax.numpy as jnp
    import e9_ac as AC
    un = cx.S.u
    ac = AC.AcFactor(cx.ops, un, float(cx.gas[0]))
    rho, p, h = AC.background(un, float(cx.gas[0]))
    cmax = float(jnp.max(jnp.sqrt(cx.gas[0] * p / rho)))
    dx = float(min(cx.ops.sc.dx)) if cx.ops.sc is not None else 1.0 / cx.grid
    out = []
    v = jnp.asarray(np.random.default_rng(0).standard_normal(un.shape))
    for tc in (1.0, 5.0, 20.0, 50.0):
        g = tc * dx / cmax
        t0 = time.perf_counter()
        x, its, rel = ac.solve(v, g, 1e-3)
        x.block_until_ready()
        t1 = time.perf_counter() - t0
        # residual of the full factor (I - g (L_ac + K_E)) x - v (K_E only on the E row)
        Lx = ac.L(x)
        KE = jnp.zeros_like(x)
        if cx.ops.sc is not None:
            KE = KE.at[4].set(cx.ops.sc.Lk(ac.kf, x[4] / ac.sD) / ac.sD)
        r = x - g * (Lx + KE) - v
        out.append({"theta_CFL_ac": tc, "cg_its": its, "cg_rel": rel, "factor_rel_residual": float(jnp.linalg.norm(r) /
                    jnp.linalg.norm(v)), "wall_s": t1})
    return {"id": eid, "kind": "factor", "rows": out}


def run_entry(eid):
    if os.path.exists(epath(eid)):
        return
    P, S8, S6, WK, ST = _imports()
    c = [c for c in CELLS if c[0] == eid][0]
    cx = WK.Ctx(c[1], c[2])
    try:
        row = run_factor_diag(cx, eid, ST) if c[5] == "factor" else run_cell(cx, eid, c[3], c[4], c[5], ST, S8, S6, WK, P)
    except Exception as ex:
        row = {"id": eid, "status": "error", "error": repr(ex), "trace": traceback.format_exc()}
    write(eid, row)


def run_toy():
    """Laptop: the same run_cell / run_factor_diag on the e9 toy context (CPU jax)."""
    import e9_toy as TOYE
    P, S8, S6, WK, ST = TOYE.P, TOYE.S8, TOYE.S6, TOYE.WK, TOYE.ST
    out = {}
    cx = TOYE.ToyCtx(N=16, kcoef=0.05)
    out["factor_diag"] = run_factor_diag(cx, "toy|factor", ST)
    for kind, M in (("control", 20.0), ("E9", 20.0), ("E9", 60.0)):
        cx = TOYE.ToyCtx(N=16, kcoef=1e-6)
        out["%s_x%g" % (kind, M)] = run_cell(cx, "toy|%s|x%g" % (kind, M), M, 3, kind, ST, S8, S6, WK, P)
    os.makedirs(os.path.join(E9, "results", "partD_pilot"), exist_ok=True)
    json.dump(out, open(os.path.join(E9, "results", "partD_pilot", "e9_pilot_toy.json"), "w"), indent=1, default=str)
    for k, v in out.items():
        if k == "factor_diag":
            print(k, v["rows"])
        else:
            print(k, v["status"], [(r["passes"], r["inner"], r["capped"], round(r.get("checkerboard_p", -1), 4))
                                   for r in v["steps"]], v["steps"][0].get("step1_err_vs_rk3_rel"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", action="store_true")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--entry")
    ap.add_argument("--toy", action="store_true")
    a = ap.parse_args()
    if a.entries:
        print("\n".join(entries()))
    elif a.remaining:
        print(remaining())
    elif a.entry:
        run_entry(a.entry)
    elif a.toy:
        run_toy()


if __name__ == "__main__":
    main()
