"""vortpre.py -- the missing start of the long SSP-RK3 movie runs: RK3 from t = 0 to the window start t0 of the long run
(long_rk3_flow/code/lrf.py), with the long run's solver, step and frame writer, so the movies can start at t = 0.

Number path (the long run's, statement for statement; nothing numerical is written here):
  case   s5_run.Case(name, refs=False): the E31 context (UPWIND5 linear weights, JAX-Fluids HLLC / positivity lane f,
         gas, lambda(T), mu, heater source), h = h_RK3.  Its u0 (the stored window-start state) is NOT used as the start.
  u(0)   ic_t0.build(name): the case JSON's analytic initial condition at the cell centres (laptop test: equal to the
         archived run's t = 0 snapshot to rel 1e-16 for Kelvin-Helmholtz / Taylor-Green; recorded again here).
  step   integrators/baseline/rk3.make_rk3(case.prob._f, jit=jax.jit).  Outer grid (frames, step numbers, the renderer's
         contract) = the long run's: n_full = floor(t0 / dt) steps of dt = h_RK3/4, then ONE shortened step
         dt_last = t0 - n_full dt so the run ends exactly at t0.  Each outer step of size H is taken as m equal RK3
         sub-steps H/m, m = ceil(H / dt_stab(u)) from the state at the start of that outer step (10 Nov fix, job
         28546431: KH at t = 0 has diffusion number 4.02 at h_RK3/4 -> NaN at step 20; h_RK3 is the WINDOW state's
         JAX-Fluids step, not the t = 0 state's):  dt_stab = min(dt_jxf, DN_CAP / (max kappa/(rho c_v) sum_d 4/dx_d^2)),
         dt_jxf = JAX-Fluids' own rule (time_integration/time_step_size.py, 0.2.1) at CFL 0.5 (the archived runs'
         numerical_setup): CFL min(dx_min / max sum_i(|u_i| + c), 3/14 dx_min^2 / max(mu/rho),
         0.1 dx_min^2 / max(lambda(T)/(rho c_p))).  m = 1 wherever h_RK3/4 is already stable.
  CFL    at every saved frame, at the SUB-step actually taken: JH.acoustic_cfl(case.smax, ...) (canonical),
         max(|u| + c) dt / dx, the diffusion number; printed and stored in meta.json frame_extras (+ m, dt_stab).
Continuity (record, never a stop): the state at t0 vs the stored window-start state of the long run
(run_lrf/<case>/frames/u_0000000.npy), relative l2 and max abs per field; written to continuity.json, and, for scale,
the long run's own change over one frame (u_0000000 vs its next frame) in the same norm.

    <jax python> -B vortpre.py run --case C --out OUT --lrf RUN_LRF [--frame-every K] [--scalar-every S]
    python -B vortpre.py plan                                           (no jax)
Outputs OUT/<case>/: frames/u_<step:07d>.npy (state at step*dt; the last file, step n_full + 1, is the state AT t0),
scalars.jsonl, meta.json, continuity.json, DONE.json | FAILED.json.  Every frame is the resume checkpoint.
Exit 0 done; 2 refused; 3 the guard fired."""
import argparse
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
LRFC = os.path.join(S5, "long_rk3_flow", "code")
for _d in (os.path.join(S5, "code"), LRFC, CODE, SI):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import lrf as LRF  # noqa: E402  (pure python at import; its helpers: frames, rows, json, resume)

# the long run's window starts (run_lrf/<case>/meta.json t0, = the E31 case t0) and its frame cadence; the weak heater's
# pre-window cadence is coarsened 4 -> 12 steps (4 would give 6475 frames > 3000)
CASES = {"KHr_64": dict(t0=1.6003562338377446, fe=200, se=10),
         "TGVL_64": dict(t0=1.200002502511097, fe=200, se=10),
         "Q1a_64": dict(t0=0.6000233500242771, fe=12, se=4)}
STORED_T0 = {   # the archived runs' own t = 0 snapshots, in the main tree (S5_EXPERIMENTS); record: rebuilt u(0) vs them
    "KHr_64": "P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N64_t2.0/snapshots/"
              "cons_t0.000000.npy",
    "TGVL_64": "P3_physics_variety/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/snapshots/"
               "cons_t0.000000.npy",
    "Q1a_64": None}                      # the P2 run folder is gone: no stored t = 0 state
H_RK3 = {"KHr_64": 0.0003834593551573516, "TGVL_64": 0.00040801502738578, "Q1a_64": 9.26772636030474e-05}
say = LRF.say
CFL_JXF = 0.5          # JAX-Fluids' CFL of the archived runs (numerical_setup.json conservatives.time_integration.CFL)
DN_CAP = 1.0           # diffusion number cap, dt kappa/(rho c_v) sum_d 4/dx_d^2 (= the JAX-Fluids heat rule at CFL 0.5
                       # for gamma 5/3 on a cubic grid: 0.5 * 0.1 * gamma * 12 = 1.0; RK3 real-axis limit ~2.5 / (4/3) for
                       # the CENTRAL4 heat stencil ~ 1.9)
DT_RULE = "sub-steps m = ceil(H / dt_stab(u)), dt_stab = min(JAX-Fluids CFL %.2g rule, DN cap %.2g)" % (CFL_JXF, DN_CAP)


def stab_limits(u, g, R, kappa_fn, mu, dx, xp, clamp=1e-30):
    """the stability step limits of the state u (5, N, N, N) as JAX-Fluids computes them (time_step_size.py), CFL = 1:
    [dt_acoustic, dt_viscous, dt_heat, max kappa/(rho c_v)] (array module xp: numpy or jax.numpy; jit-able).
    T = (g - 1)(E - ke) / (rho R), clamped as ml3d.Fields.temperature; c_v = R/(g - 1), c_p = g c_v."""
    rho = u[0]
    vel = [u[i] / rho for i in (1, 2, 3)]
    ke = 0.5 * rho * (vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
    p = (g - 1.0) * (u[4] - ke)
    T = xp.where(p <= 0.0, clamp, p / (rho * R))
    c = xp.sqrt(xp.maximum(g * p / rho, 0.0))
    h = min(float(d) for d in dx)
    cv = R / (g - 1.0)
    lam = kappa_fn(T)
    dt_a = h / xp.max(xp.abs(vel[0]) + xp.abs(vel[1]) + xp.abs(vel[2]) + 3.0 * c)
    dt_v = (3.0 / 14.0) * h * h / xp.max(mu / rho)
    dt_h = 0.1 * h * h / xp.max(lam / (rho * g * cv))
    return xp.stack([dt_a, dt_v, dt_h, xp.max(lam / (rho * cv))])


def stable_dt(lim, dx, cfl=CFL_JXF, dn_cap=DN_CAP):
    """dt_stab from stab_limits' output (host floats): min(cfl * min(dt_a, dt_v, dt_h), dn_cap / (kmax sum_d 4/dx_d^2))"""
    dt_a, dt_v, dt_h, kmax = (float(x) for x in lim)
    sig = sum(4.0 / float(d) ** 2 for d in dx)              # = ml3d.features3d.sigma_sum
    return min(cfl * min(dt_a, dt_v, dt_h), dn_cap / (kmax * sig))


def n_sub(H, dts):
    """the number m of equal sub-steps of an outer step H so that H / m <= dts (a non-finite dts -- a state already
    non-finite -- gives m = 1; the scalar guard then fires as before)"""
    if not (math.isfinite(dts) and dts > 0.0):
        return 1
    m = max(1, int(math.ceil(H / dts)))
    while H / m > dts:
        m += 1
    return m


def case_mu(case):
    """the case JSON's constant dynamic viscosity (CUSTOM value), from the same setup JSON as u(0)"""
    import ic_t0
    return float(ic_t0.load_setup(case)["material_properties"]["transport"]["dynamic_viscosity"]["value"])


def schedule(case, h):
    """(dt, n_full, dt_last, t_end): n_full steps of h/4, then one step dt_last landing exactly on the window start"""
    t_end = CASES[case]["t0"]
    dt = h / 4
    n = int(math.floor(t_end / dt))
    dt_last = t_end - n * dt
    assert 0.0 < dt_last <= dt, (case, n, dt_last, dt)
    return dt, n, dt_last, t_end


def plan(_a=None):
    for c, s in CASES.items():
        dt, n, dl, te = schedule(c, H_RK3[c])
        nf = n // s["fe"] + 2
        print("%s: t 0 -> %.10g, dt %.6g (h_RK3/4), %d full steps + 1 step of %.4g dt; frames every %d steps "
              "(frame_dt %.4g): %d saved states (%.2f GB)" % (c, te, dt, n, dl / dt, s["fe"], s["fe"] * dt, nf,
                                                              nf * 5 * 64 ** 3 * 8 / 1e9))
    return 0


def run(a):
    import s5_run as S5R                     # FIRST: e31ctx imports the E31 runner before jax (its assert)
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    from integrators.rhs import jaxfluids_heat as JH
    from ml3d.fields3d import Fields
    from ml3d.features3d import sigma_sum
    import lrf_ops as O
    import ic_t0

    if a.case not in CASES:
        say("unknown case %s" % a.case)
        return 2
    fe = int(a.frame_every or CASES[a.case]["fe"])
    se = int(a.scalar_every or CASES[a.case]["se"])
    if fe % se:
        say("refused: frame-every %d must be a multiple of scalar-every %d" % (fe, se))
        return 2
    cdir = os.path.join(a.out, a.case)
    os.makedirs(cdir, exist_ok=True)
    if os.path.exists(os.path.join(cdir, "DONE.json")):
        say("%s: DONE.json present, nothing to do" % a.case)
        return 0
    if os.path.exists(os.path.join(cdir, "FAILED.json")):
        say("%s: FAILED.json present (%s): not rerun" % (a.case, LRF.rjson(os.path.join(cdir, "FAILED.json")).get("reason")))
        return 3
    if not S5R.e31ctx.deterministic_flag_ok():
        say("refused: XLA deterministic flag missing")
        return 2
    case = S5R.Case(a.case, refs=False)
    h = case.h
    if float(h) != H_RK3[a.case] or abs(float(case.t0) - CASES[a.case]["t0"]) > 1e-12:
        say("refused: case h %r / t0 %r differ from the long run's %r / %r" % (h, case.t0, H_RK3[a.case],
                                                                             CASES[a.case]["t0"]))
        return 2
    lmeta = LRF.rjson(os.path.join(a.lrf, a.case, "meta.json"))
    if float(lmeta["dt"]) != float(h) / 4 or float(lmeta["t0"]) != float(case.t0):
        say("refused: run_lrf meta dt %r / t0 %r differ from this case's %r / %r" % (lmeta["dt"], lmeta["t0"], h / 4,
                                                                                   case.t0))
        return 2
    dt, n_full, dt_last, t_end = schedule(a.case, float(h))
    dt = h / 4                                           # the long run's expression, unchanged (same float)
    nsteps = n_full + 1                                  # the last step is the shortened one
    U0, icinfo = ic_t0.build(a.case)
    u0 = jnp.asarray(U0)
    if u0.dtype != jnp.float64 or u0.shape != case.u0.shape:
        say("refused: u(0) is %s %s, the case state %s %s" % (u0.dtype, u0.shape, case.u0.dtype, case.u0.shape))
        return 2
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    F = Fields.from_context(case.cx, case.prob.w)
    dx = tuple(float(x) for x in case.dx)
    scal = jax.jit(lambda u: O.scalars(u, dx, F, jnp))
    mu = case_mu(a.case)
    lim_fn = jax.jit(lambda u: stab_limits(u, F.g, F.R, F.kappa_fn, mu, dx, jnp, clamp=F.clamp))
    mp = os.path.join(cdir, "meta.json")
    meta = LRF.rjson(mp) if os.path.exists(mp) else {}
    if meta and (int(meta.get("frame_every", -1)) != fe or int(meta.get("scalar_every", -1)) != se
                 or float(meta.get("h_rk3", -1.0)) != float(h) or int(meta.get("n_full", -1)) != n_full
                 or meta.get("dt_rule") != DT_RULE):
        say("refused: meta.json was written for another configuration")
        return 2
    if not meta:
        rec_t0 = None
        if STORED_T0[a.case]:
            p = os.path.join(os.environ.get("S5_EXPERIMENTS") or os.path.join(SI, "experiments"), STORED_T0[a.case])
            rec_t0 = dict(path=p, sha256=LRF.sha256_file(p), cmp=ic_t0.compare(U0, np.load(p)))
        meta = dict(case=a.case, h_rk3=float(h), dt=float(dt), dt_over_h_rk3=0.25, n_full=n_full,
                    dt_last=float(dt_last), dt_last_over_dt=float(dt_last / dt), t_start=0.0, t_end=t_end,
                    nsteps=nsteps, dt_rule=DT_RULE, cfl_jxf=CFL_JXF, dn_cap=DN_CAP, mu=mu, frame_every=fe, scalar_every=se, frame_dt=fe * float(dt), N=int(u0.shape[-1]),
                    dx=list(dx), shape=list(u0.shape), fields=["rho", "rho_u", "rho_v", "rho_w", "E"], axes="(x, y, z)",
                    gas=F.describe(), scalar_names=list(O.SCALAR_NAMES), info=S5R.jsonable(case.info),
                    ic=icinfo, ic_vs_stored_t0=rec_t0,
                    rule="SSP-RK3 (integrators/baseline/rk3.make_rk3, jitted) on case.prob._f from the rebuilt u(0): "
                         "outer grid dt = h_RK3/4, n_full steps, then one step of dt_last to land on the window start; "
                         "each outer step in m equal sub-steps, m from the state's stability limits (dt_rule); float64, "
                         "XLA deterministic ops (= long_rk3_flow/code/lrf.py except the start state, the sub-steps and "
                         "the last step)",
                    xla_flags=os.environ.get("XLA_FLAGS"),
                    device="%s:%s" % (jax.devices()[0].platform, jax.devices()[0].device_kind),
                    long_run=dict(meta=os.path.join(a.lrf, a.case, "meta.json"), t0=lmeta["t0"], dt=lmeta["dt"],
                                  frame_every=lmeta["frame_every"], frame_dt=lmeta["frame_dt"]),
                    restarts=[], job=os.environ.get("SLURM_JOB_ID"))
        say("%s: u(0) rebuilt from %s%s" % (a.case, icinfo["setup"], "" if rec_t0 is None else
                                            "; vs the stored t = 0 snapshot: rel l2 %.3g, max abs %.3g" % (
                                                rec_t0["cmp"]["all"]["rel_l2"], rec_t0["cmp"]["all"]["max_abs"])))
    meta["restarts"].append(dict(job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
                                 host=os.uname().nodename if hasattr(os, "uname") else None,
                                 utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))

    def t_of(k):
        return t_end if k == nsteps else k * float(dt)

    def row_of(k, v, dtk):
        r = dict(step=k, t=t_of(k))
        r.update({n: float(x) for n, x in zip(O.SCALAR_NAMES, v)})
        r["acfl_wave"] = r["max_wave_speed"] * float(dtk) / min(dx)
        return r

    def bad(r):
        return (not all(LRF.fin(r[n]) for n in O.SCALAR_NAMES)) or r["rho_min"] <= 0.0 or r["p_min"] <= 0.0

    def frame_extras(k, uu, dtk, m=1, dts=None):
        ex = dict(step=k, t=t_of(k), dt=float(dtk), n_sub=int(m), dt_stab=dts)
        try:
            ex["acfl_canonical"] = float(JH.acoustic_cfl(case.smax, uu, dtk, case.dx))
        except Exception as e:                                   # noqa: BLE001
            ex["acfl_canonical_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        try:
            ex["diffusion_number"] = float(dtk) * float(jnp.max(F.kappa(uu))) * sigma_sum(dx)
        except Exception as e:                                   # noqa: BLE001
            ex["diffusion_number_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        return ex

    def log_frame(ex, r):
        say("%s: frame step %d  t %.6g  sub-steps %d of %.4g  acoustic CFL %.4g (max(|u|+c) dt/dx %.4g)  diffusion "
            "number %.4g  KE %.6g  T [%.4g, %.4g]  p_min %.4g" % (
                a.case, ex["step"], ex["t"], ex.get("n_sub", 1), ex["dt"], ex.get("acfl_canonical", float("nan")),
                r["acfl_wave"], ex.get("diffusion_number", float("nan")),
                                            r["kinetic_energy"], r["T_min"], r["T_max"], r["p_min"]))

    k0 = LRF.last_frame(cdir, u0.shape, nsteps)
    sp = os.path.join(cdir, "scalars.jsonl")
    fx = meta.setdefault("frame_extras", [])
    pending = []
    if k0 is None:
        k0, u = 0, u0
        LRF.load_rows(sp, -1)
        lim0 = np.asarray(lim_fn(u))
        dts0 = stable_dt(lim0, dx)
        m0 = n_sub(float(dt), dts0)
        r = row_of(0, np.asarray(scal(u)), float(dt) / m0)
        if bad(r):
            LRF.wjson(os.path.join(cdir, "FAILED.json"), dict(reason="u(0) fails the guard", row=r))
            return 3
        with open(sp, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        LRF.save_npy(LRF.frame_path(cdir, 0), u)
        fx[:] = [frame_extras(0, u, float(dt) / m0, m0, dts0)]
        say("%s: t = 0 limits (CFL 1) acoustic %.4g, viscous %.4g, heat %.4g, max kappa/(rho c_v) %.4g -> dt_stab %.4g, "
            "%d sub-steps per h_RK3/4" % ((a.case,) + tuple(float(x) for x in lim0) + (dts0, m0)))
        log_frame(fx[-1], r)
    else:
        u = jnp.asarray(np.load(LRF.frame_path(cdir, k0)))
        LRF.load_rows(sp, k0)
        fx[:] = [e for e in fx if e["step"] <= k0]
        if not any(e["step"] == k0 for e in fx):
            fx.append(frame_extras(k0, u, dt))
        say("%s: resume from frame %d (t = %.6g)" % (a.case, k0, t_of(k0)))
    LRF.wjson(mp, meta)
    u_clean, k_clean = u, k0
    tw, k_w = time.perf_counter(), k0
    say("%s: steps %d..%d at dt %.6g (h_RK3 %.6g / 4; last step %.6g), t %.6g -> %.10g; frames every %d, scalars every "
        "%d" % (a.case, k0 + 1, nsteps, dt, h, dt_last, t_of(k0), t_end, fe, se))
    n_rk3 = int(meta.get("progress", {}).get("rk3_steps", 0)) if k0 > 0 else 0
    m_max = int(meta.get("progress", {}).get("max_sub", 1)) if k0 > 0 else 1
    for k in range(k0 + 1, nsteps + 1):
        H = float(dt) if k <= n_full else float(dt_last)
        dts = stable_dt(np.asarray(lim_fn(u)), dx)            # the limits of the state at the start of this outer step
        m = n_sub(H, dts)
        dtk = H / m
        for _ in range(m):
            u = step(u, dtk)
        n_rk3 += m
        m_max = max(m_max, m)
        last = k == nsteps
        if k % se == 0 or last:
            r = row_of(k, np.asarray(scal(u)), dtk)
            if bad(r):
                pc = os.path.join(cdir, "last_clean_%07d.npy" % k_clean)
                LRF.save_npy(pc, u_clean)
                with open(sp, "a", encoding="utf-8") as fh:
                    for rr in pending + [r]:
                        fh.write(json.dumps(rr) + "\n")
                LRF.wjson(os.path.join(cdir, "FAILED.json"), dict(
                    reason="guard: non-finite or non-admissible scalars at step %d (t %.6g)" % (k, r["t"]), row=r,
                    last_clean_step=k_clean, last_clean_file=pc, job=os.environ.get("SLURM_JOB_ID")))
                LRF.wjson(mp, meta)
                say("%s: GUARD FIRED at step %d (t %.6g); last clean state step %d -> %s" % (a.case, k, r["t"], k_clean,
                                                                                           pc))
                return 3
            pending.append(r)
            u_clean, k_clean = u, k
        if k % fe == 0 or last:
            with open(sp, "a", encoding="utf-8") as fh:
                for rr in pending:
                    fh.write(json.dumps(rr) + "\n")
            pending = []
            LRF.save_npy(LRF.frame_path(cdir, k), u)
            fx.append(frame_extras(k, u, dtk, m, dts))
            log_frame(fx[-1], r)
            wall = time.perf_counter() - tw
            meta["progress"] = dict(step=k, t=t_of(k), ms_per_step=1e3 * wall / max(k - k_w, 1), rk3_steps=n_rk3,
                                    max_sub=m_max,
                                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            LRF.wjson(mp, meta)
    jax.block_until_ready(u)
    # ---- continuity at the window start (record)
    U = np.asarray(u)
    ps = os.path.join(a.lrf, a.case, "frames", "u_%07d.npy" % 0)
    pn = os.path.join(a.lrf, a.case, "frames", "u_%07d.npy" % int(lmeta["frame_every"]))
    st, nx = np.load(ps), np.load(pn)
    import ic_t0 as IC
    cont = dict(case=a.case, t=t_end, new_state_file=LRF.frame_path(cdir, nsteps), stored_window_start=ps,
                stored_sha256=LRF.sha256_file(ps), new_vs_stored=IC.compare(U, st),
                scale_one_frame=dict(note="the long run's own change over its first frame interval (t0 -> t0 + "
                                          "%.4g), same norm" % float(lmeta["frame_dt"]), file=pn,
                                     cmp=IC.compare(nx, st)),
                note="record only: the stored window-start state was cut from the archived JAX-Fluids run (WENO5-Z, "
                     "its own CFL steps); the new run uses the long run's solver (UPWIND5 linear weights, RK3 h/4) from t = 0")
    LRF.wjson(os.path.join(cdir, "continuity.json"), cont)
    names = ("rho", "rho_u", "rho_v", "rho_w", "E")
    say("%s: CONTINUITY at t0 = %.10g, new vs stored window start, rel l2 per field: %s  (one long-run frame: %s)" % (
        a.case, t_end, ", ".join("%s %.3g" % (n, cont["new_vs_stored"][n]["rel_l2"] or 0.0) for n in names),
        ", ".join("%s %.3g" % (n, cont["scale_one_frame"]["cmp"][n]["rel_l2"] or 0.0) for n in names)))
    rows = LRF.load_rows(sp, nsteps)
    m0, e0 = rows[0]["mass"], rows[0]["total_energy"]
    done = dict(case=a.case, nsteps=nsteps, n_full=n_full, dt_last=float(dt_last), t_end=t_end, dt_rule=DT_RULE,
                rk3_steps=n_rk3, max_sub_steps=m_max,
                frames=len([f for f in os.listdir(os.path.join(cdir, "frames")) if f.startswith("u_")]),
                scalar_rows=len(rows), max_rel_mass_drift=max(abs(r["mass"] / m0 - 1.0) for r in rows),
                max_acfl_wave=max(r["acfl_wave"] for r in rows),
                max_acfl_canonical=max(e.get("acfl_canonical", float("nan")) for e in fx),
                max_diffusion_number=max(e.get("diffusion_number", float("nan")) for e in fx),
                total_energy_change=rows[-1]["total_energy"] / e0 - 1.0,
                continuity_rel_l2_all=cont["new_vs_stored"]["all"]["rel_l2"], job=os.environ.get("SLURM_JOB_ID"),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    LRF.wjson(mp, meta)
    LRF.wjson(os.path.join(cdir, "DONE.json"), done)
    say("%s: DONE %s" % (a.case, json.dumps(done)))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("plan", "run"))
    p.add_argument("--case")
    p.add_argument("--out")
    p.add_argument("--lrf", default="/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf")
    p.add_argument("--frame-every", type=int, default=None)
    p.add_argument("--scalar-every", type=int, default=None)
    a = p.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    if not a.case or not a.out:
        say("run needs --case and --out")
        return 2
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
