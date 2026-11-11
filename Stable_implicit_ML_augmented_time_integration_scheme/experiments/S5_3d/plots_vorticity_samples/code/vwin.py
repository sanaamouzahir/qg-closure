"""NOT USED -- dropped by Sanaa's order (10 Nov): no job runs this; the weak heater keeps its joined output.

vwin.py -- the weak-heater movie window re-run from the pre-run's OWN state (11 Nov fix; incident: the movie joined
the pre-run onto the stored window, whose start state came from the archived WENO5-Z run: seam rho_u rel l2 0.22 vs a
one-frame change of 1e-3).  One solver for the whole movie: the pre-run's (= the long run's production numerics).

Number path (vortpre.py's, statement for statement; nothing numerical is written here):
  case   s5_run.Case("Q1a_64", refs=False): the E31 context (UPWIND5 linear weights, HLLC / positivity lane), h = h_RK3.
         Its u0 (the stored window-start state) is NOT used.
  start  PRE/Q1a_64/frames/u_<nsteps:07d>.npy: the pre-run's own landing state AT t0 = 0.6000233500242771 (its DONE.json
         t_end must equal the case t0 and the stored window's meta t0 exactly).
  step   integrators/baseline/rk3.make_rk3(case.prob._f, jit=jax.jit) at dt = h_RK3/4 (the stored window's dt), each step
         split into m = ceil(dt / dt_stab(u)) equal sub-steps by vortpre's rule (m = 1 wherever h_RK3/4 is stable; the
         pre-run's last frames had diffusion number 0.08 at its step).
  grid   EXACTLY the stored window's: nsteps = 4040 steps, frames every 4 steps (1011 frames), t = t0 + k dt, the same
         float expressions as long_rk3_flow/code/lrf.py (meta.json / scalars.jsonl / frames layout of run_lrf/<case>,
         so the renderer reads this folder in place of run_lrf).
Continuity GATE (seam_gate.gate, factor 10): the pre-run's landing file vs this run's frame 0 (bit-equal by construction)
against this run's own one-frame change; a refused gate -> FAILED.json, exit 3.  continuity.json is always written.
Record only (never rendered): this window's last state vs the stored window's last frame.

    <jax python> -B vwin.py run --out OUT [--pre PRE_ROOT] [--lrf RUN_LRF] [--max-steps K]   (smoke: no DONE.json)
    python -B vwin.py plan [--pre ..] [--lrf ..]                     (no jax)
Outputs OUT/Q1a_64/: frames/u_<step:07d>.npy, scalars.jsonl, meta.json, continuity.json, DONE.json | FAILED.json.
Every frame is the resume checkpoint.  Exit 0 done; 2 refused; 3 guard / gate."""
import argparse
import json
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

import lrf as LRF  # noqa: E402  (pure python at import)
import vortpre as VP  # noqa: E402  (pure python at import: the stability sub-step rule)
import seam_gate as SG  # noqa: E402

CASE = "Q1a_64"
PRE_DEF = "/orcd/pool/005/sanaamz/S5_3d/vorticity_movies_from_t0_20261109/pre_runs"
LRF_DEF = "/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf"
say = LRF.say


def grid(pre, lrf):
    """the window grid from the stored window's meta and the pre-run's landing: dict, or raise SystemExit (refused)"""
    lm = LRF.rjson(os.path.join(lrf, CASE, "meta.json"))
    pd = LRF.rjson(os.path.join(pre, CASE, "DONE.json"))
    t0 = float(lm["t0"])
    if float(pd["t_end"]) != t0 or float(VP.CASES[CASE]["t0"]) != t0:
        raise SystemExit("refused: pre-run t_end %r / vortpre t0 %r / stored window t0 %r differ" % (
            pd["t_end"], VP.CASES[CASE]["t0"], t0))
    if float(lm["dt"]) != float(lm["h_rk3"]) / 4 or float(lm["h_rk3"]) != VP.H_RK3[CASE]:
        raise SystemExit("refused: stored window dt %r / h_rk3 %r" % (lm["dt"], lm["h_rk3"]))
    fe, se, n = int(lm["frame_every"]), int(lm["scalar_every"]), int(lm["nsteps"])
    if n % fe or fe % se:
        raise SystemExit("refused: nsteps %d / frame_every %d / scalar_every %d" % (n, fe, se))
    return dict(t0=t0, dt=float(lm["dt"]), h=float(lm["h_rk3"]), fe=fe, se=se, nsteps=n, T_end=float(lm["T_end"]),
                start=os.path.join(pre, CASE, "frames", "u_%07d.npy" % int(pd["nsteps"])), pre_nsteps=int(pd["nsteps"]),
                stored_meta=os.path.join(lrf, CASE, "meta.json"))


def plan(a):
    g = grid(a.pre, a.lrf)
    print(json.dumps(dict(case=CASE, t0=g["t0"], T_end=g["T_end"], dt=g["dt"], nsteps=g["nsteps"],
                          frames=g["nsteps"] // g["fe"] + 1, start=g["start"],
                          frames_gb=(g["nsteps"] // g["fe"] + 1) * 5 * 64 ** 3 * 8 / 1e9)))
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
    import ic_t0 as IC

    cdir = os.path.join(a.out, CASE)
    os.makedirs(cdir, exist_ok=True)
    for f, rc in (("DONE.json", 0), ("FAILED.json", 3)):
        if os.path.exists(os.path.join(cdir, f)):
            say("%s: %s present, nothing to do" % (CASE, f))
            return rc
    if not S5R.e31ctx.deterministic_flag_ok():
        say("refused: XLA deterministic flag missing")
        return 2
    try:
        g = grid(a.pre, a.lrf)
    except SystemExit as e:
        say(str(e))
        return 2
    case = S5R.Case(CASE, refs=False)
    h = case.h
    if float(h) != g["h"] or float(case.t0) != g["t0"]:
        say("refused: case h %r / t0 %r vs stored window %r / %r" % (h, case.t0, g["h"], g["t0"]))
        return 2
    dt = case.h / 4                                      # the long run's expression, unchanged (same float)
    if float(dt) != g["dt"]:
        say("refused: h/4 %r != stored dt %r" % (dt, g["dt"]))
        return 2
    nsteps, fe, se, t0 = g["nsteps"], g["fe"], g["se"], g["t0"]
    U0 = np.load(g["start"])
    u0 = jnp.asarray(U0)
    if u0.dtype != jnp.float64 or u0.shape != case.u0.shape or not bool(np.all(np.isfinite(U0))):
        say("refused: start state %s %s (finite %s)" % (u0.dtype, u0.shape, bool(np.all(np.isfinite(U0)))))
        return 2
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    F = Fields.from_context(case.cx, case.prob.w)
    dx = tuple(float(x) for x in case.dx)
    scal = jax.jit(lambda u: O.scalars(u, dx, F, jnp))
    mu = VP.case_mu(CASE)
    lim_fn = jax.jit(lambda u: VP.stab_limits(u, F.g, F.R, F.kappa_fn, mu, dx, jnp, clamp=F.clamp))
    mp = os.path.join(cdir, "meta.json")
    meta = LRF.rjson(mp) if os.path.exists(mp) else {}
    if meta and (int(meta.get("frame_every", -1)) != fe or int(meta.get("nsteps", -1)) != nsteps
                 or float(meta.get("dt", -1.0)) != float(dt) or meta.get("start") != g["start"]):
        say("refused: meta.json was written for another configuration")
        return 2
    if not meta:
        meta = dict(case=CASE, words="weak heater 64^3, window re-run from the pre-run's own state", h_rk3=float(h),
                    dt=float(dt), dt_over_h_rk3=0.25, t0=t0, window_h_rk3=nsteps // 4, nsteps=nsteps, T_end=g["T_end"],
                    frame_every=fe, scalar_every=se, frame_dt=fe * float(dt), N=int(u0.shape[-1]), dx=list(dx),
                    shape=list(u0.shape), fields=["rho", "rho_u", "rho_v", "rho_w", "E"], axes="(x, y, z)",
                    gas=F.describe(), scalar_names=list(O.SCALAR_NAMES), info=S5R.jsonable(case.info),
                    start=g["start"], start_sha256=LRF.sha256_file(g["start"]), stored_window_meta=g["stored_meta"],
                    dt_rule=VP.DT_RULE, mu=mu,
                    rule="SSP-RK3 (integrators/baseline/rk3.make_rk3, jitted) on case.prob._f at dt = h_RK3/4 from the "
                         "pre-run's own state at t0 (vortpre.py, same solver); each step in m equal sub-steps by "
                         "vortpre's stability rule; float64, XLA deterministic ops",
                    xla_flags=os.environ.get("XLA_FLAGS"),
                    device="%s:%s" % (jax.devices()[0].platform, jax.devices()[0].device_kind), restarts=[],
                    job=os.environ.get("SLURM_JOB_ID"))
    meta["restarts"].append(dict(job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
                                 utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))

    def row_of(k, v, dtk):
        r = dict(step=k, c=k / 4.0, t=t0 + k * float(dt))
        r.update({n: float(x) for n, x in zip(O.SCALAR_NAMES, v)})
        r["acfl_wave"] = r["max_wave_speed"] * float(dtk) / min(dx)
        return r

    def bad(r):
        return (not all(LRF.fin(r[n]) for n in O.SCALAR_NAMES)) or r["rho_min"] <= 0.0 or r["p_min"] <= 0.0

    def frame_extras(k, uu, dtk, m=1, dts=None):
        ex = dict(step=k, t=t0 + k * float(dt), dt=float(dtk), n_sub=int(m), dt_stab=dts)
        try:
            ex["acfl_canonical"] = float(JH.acoustic_cfl(case.smax, uu, dtk, case.dx))
        except Exception as e:                                   # noqa: BLE001
            ex["acfl_canonical_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        try:
            ex["diffusion_number"] = float(dtk) * float(jnp.max(F.kappa(uu))) * sigma_sum(dx)
        except Exception as e:                                   # noqa: BLE001
            ex["diffusion_number_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        return ex

    k0 = LRF.last_frame(cdir, u0.shape, nsteps)
    sp = os.path.join(cdir, "scalars.jsonl")
    fx = meta.setdefault("frame_extras", [])
    if k0 is None:
        k0, u = 0, u0
        LRF.load_rows(sp, -1)
        r = row_of(0, np.asarray(scal(u)), dt)
        if bad(r):
            LRF.wjson(os.path.join(cdir, "FAILED.json"), dict(reason="start state fails the guard", row=r))
            return 3
        with open(sp, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        LRF.save_npy(LRF.frame_path(cdir, 0), u)
        fx[:] = [frame_extras(0, u, dt)]
    else:
        u = jnp.asarray(np.load(LRF.frame_path(cdir, k0)))
        LRF.load_rows(sp, k0)
        fx[:] = [e for e in fx if e["step"] <= k0]
        say("%s: resume from frame %d (t = %.6g)" % (CASE, k0, t0 + k0 * dt))
    LRF.wjson(mp, meta)
    say("%s: steps %d..%d at dt %.6g from %s (t %.10g -> %.10g); frames every %d" % (CASE, k0 + 1, nsteps, dt, g["start"],
                                                                                    t0, g["T_end"], fe))
    pending, u_clean, k_clean = [], u, k0
    tw, k_w = time.perf_counter(), k0
    n_rk3 = int(meta.get("progress", {}).get("rk3_steps", 0)) if k0 > 0 else 0
    m_max = int(meta.get("progress", {}).get("max_sub", 1)) if k0 > 0 else 1
    for k in range(k0 + 1, nsteps + 1):
        dts = VP.stable_dt(np.asarray(lim_fn(u)), dx)
        m = VP.n_sub(float(dt), dts)
        dtk = float(dt) / m
        if m == 1:
            u = step(u, dt)                                 # the long run's call, unchanged
        else:
            for _ in range(m):
                u = step(u, dtk)
        n_rk3 += m
        m_max = max(m_max, m)
        if k % se == 0:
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
                say("%s: GUARD FIRED at step %d" % (CASE, k))
                return 3
            pending.append(r)
            u_clean, k_clean = u, k
        if k % fe == 0:
            with open(sp, "a", encoding="utf-8") as fh:
                for rr in pending:
                    fh.write(json.dumps(rr) + "\n")
            pending = []
            LRF.save_npy(LRF.frame_path(cdir, k), u)
            fx.append(frame_extras(k, u, dtk, m, dts))
            wall = time.perf_counter() - tw
            meta["progress"] = dict(step=k, t=t0 + k * float(dt), ms_per_step=1e3 * wall / max(k - k_w, 1),
                                    rk3_steps=n_rk3, max_sub=m_max, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            LRF.wjson(mp, meta)
            if a.max_steps and k - k_w >= a.max_steps:
                say("%s: SMOKE stop at step %d (t %.10g, sub-steps %d, %.1f ms/step); no DONE.json" % (
                    CASE, k, t0 + k * float(dt), m, meta["progress"]["ms_per_step"]))
                return 0
            if (k // fe) % 100 == 0:
                say("%s: step %d / %d  t %.6g  KE %.6g  T [%.4g, %.4g]  sub-steps %d  %.2f ms/step" % (
                    CASE, k, nsteps, r["t"], r["kinetic_energy"], r["T_min"], r["T_max"], m,
                    meta["progress"]["ms_per_step"]))
    jax.block_until_ready(u)
    # ---- the continuity GATE at the join (pre-run landing -> this window's frame 0) + the record vs the stored window
    land = np.load(g["start"])
    f0, f1 = np.load(LRF.frame_path(cdir, 0)), np.load(LRF.frame_path(cdir, fe))
    ok, grec = SG.gate(land, f0, f1, t_landing=float(LRF.rjson(os.path.join(a.pre, CASE, "DONE.json"))["t_end"]),
                       t_first=t0)
    st_end = os.path.join(a.lrf, CASE, "frames", "u_%07d.npy" % nsteps)
    cont = dict(case=CASE, gate=grec, landing_file=g["start"], first_frame=LRF.frame_path(cdir, 0),
                next_frame=LRF.frame_path(cdir, fe),
                record_only_vs_stored_window_end=dict(file=st_end, cmp=IC.compare(np.asarray(u), np.load(st_end))),
                note="the window starts from the pre-run's own landing state: one solver from t = 0 to the end; the stored "
                     "window (started from the archived WENO5-Z state) is not joined and not shown")
    LRF.wjson(os.path.join(cdir, "continuity.json"), cont)
    say("%s: continuity GATE %s: max seam / one-frame ratio %.3g (bit-equal start %s); end vs stored window (record) rel "
        "l2 %.3g" % (CASE, "PASS" if ok else "REFUSED", grec["max_ratio"], grec["bit_equal"],
                     cont["record_only_vs_stored_window_end"]["cmp"]["all"]["rel_l2"]))
    if not ok:
        LRF.wjson(os.path.join(cdir, "FAILED.json"), dict(reason="continuity gate refused", gate=grec,
                                                          job=os.environ.get("SLURM_JOB_ID")))
        return 3
    rows = LRF.load_rows(sp, nsteps)
    m0 = rows[0]["mass"]
    done = dict(case=CASE, nsteps=nsteps, T_end=g["T_end"], frames=nsteps // fe + 1, scalar_rows=len(rows),
                rk3_steps=n_rk3, max_sub_steps=m_max, max_rel_mass_drift=max(abs(r["mass"] / m0 - 1.0) for r in rows),
                gate_max_ratio=grec["max_ratio"], job=os.environ.get("SLURM_JOB_ID"),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    LRF.wjson(mp, meta)
    LRF.wjson(os.path.join(cdir, "DONE.json"), done)
    say("%s: DONE %s" % (CASE, json.dumps(done)))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("plan", "run"))
    p.add_argument("--out")
    p.add_argument("--pre", default=PRE_DEF)
    p.add_argument("--lrf", default=LRF_DEF)
    p.add_argument("--max-steps", type=int, default=0, help="smoke: stop at the first frame after this many steps")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    if not a.out:
        say("run needs --out")
        return 2
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
