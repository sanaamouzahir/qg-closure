"""tgvh_run.py -- ONE run of the high-Re TGV campaign (spec REPRO_3D_TGV_highRe_DFGY2007_spec.md) with JAX-Fluids
819edcd, unmodified.  The loop and plumbing are the 15 Nov repro_run ones (imported, not edited): exact output times
by shortening the step, on-device diagnostics, rolling scratch restart state, SIGUSR1/SIGTERM -> checkpoint, exit 99.

    <py> -B tgvh_run.py run   --run TH1 --out ROOT [--t-stop T] [--ckpt-s 1800] [--retry]
    <py> -B tgvh_run.py probe --run TH1 --out ROOT [--warm 3] [--steps 20]

Additions over repro_run (lessons of 15 Nov): the probe discards --warm steps (two compiles) before timing; a guard
abort also writes the clean scalar rows so far (<run>_scalars_partial.csv); a FINAL restart state is written at
t = t_end (work/ckpt.npz, scratch only) so a run can later be extended past t = 20 bit for bit.
Exit: 0 done, 3 guard (FAILED.json), 98 --t-stop, 99 signal.
"""
import argparse
import json
import os
import signal
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for _p in (HERE, PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import repro_run as RR            # noqa: E402  (helpers only; its run() is not used)
import tgvh_cases as TC           # noqa: E402

_SIG = {"flag": None}
say = RR.say


def _on_signal(signum, frame):
    _SIG["flag"] = signum
    say("signal %d received: checkpoint at the end of this step" % signum)


def run_dir(root, rid):
    return os.path.join(root, "TGVH", rid)


def prefix(rid):
    return "TGVH_%s" % rid


def build(rid, rdir):
    from jaxfluids import InputManager, InitializationManager, SimulationManager
    work = os.path.join(rdir, "work")
    os.makedirs(work, exist_ok=True)
    case = TC.case_json(rid, os.path.join(work, "jxf_unused"))
    num = TC.numerical_setup(rid)
    RR.jdump(case, os.path.join(rdir, "case.json"))
    RR.jdump(num, os.path.join(rdir, "numerical_setup.json"))
    im = InputManager(case, num)
    assert not im.numerical_setup.conservatives.time_integration.fixed_timestep
    init = InitializationManager(im)
    sm = SimulationManager(im)
    jxf = init.initialization()
    ei = sm.equation_information
    assert ei.ids_mass == 0 and tuple(ei.ids_velocity) == (1, 2, 3) and ei.ids_energy == 4
    return case, num, sm, jxf


def make_diag(sm, rid):
    import jax
    import jax.numpy as jnp
    import repro_diag as D
    import tgvh_diag as H
    r = TC.run_spec(rid)
    N = int(r["N"])
    h = TC.RC.TWO_PI / N
    g = TC.GAMMA
    nhx, nhy, nhz = sm.domain_information.domain_slices_conservatives
    m = min(TC.SNAP_M, N)

    def inner(P):
        return P[:, nhx, nhy, nhz]
    return dict(N=N, h=h, msnap=m,
                scalars=jax.jit(lambda P: H.scalars(jnp, inner(P), h, g, 1.0)),
                spectra=jax.jit(lambda P: D.spectra(jnp, inner(P), "TGV")),
                planes=jax.jit(lambda P: H.planes(jnp, inner(P), h)),
                snap64=jax.jit(lambda P: jnp.stack([D.block_mean(jnp, inner(P)[i], m) for i in range(5)])))


COLS = ["t", "step", "dt", "K", "K_norm", "dKdt", "eps_num", "enstrophy", "enstrophy_rho", "omega_max", "theta_rms",
        "pwork", "mach_max", "mach_mean", "u_rms", "mass", "momx", "momy", "momz", "Etot", "rho_min", "rho_max",
        "p_min", "p_max", "T_min", "T_max", "p_mean", "n_interp_lim_cum", "n_flux_lim_cum", "wall_s"]
SPEC_COLS = ("E_u", "E_sqrtrho_u", "E_uc", "E_us", "E_rho", "E_p")


def do_events(rid, rdir, D, prim, k, t, names, host):
    import numpy as np
    import jax
    tk = TC.tkey(k * TC.DT_OUT)
    if "spectra" in names:
        s = jax.device_get(D["spectra"](prim))
        nk = D["N"] // 2 + 1
        for kk in range(nk):
            host["spec_rows"].append(dict({"t": t, "k": kk}, **{c: float(s[c][kk]) for c in SPEC_COLS}))
        e = dict(sum_shells_0_to_N2=float(np.sum(s["E_u"][:nk])), corner_remainder=float(np.sum(s["E_u"][nk:])),
                 volume_average=float(s["parseval_u"]))
        e["rel_err_total"] = (e["sum_shells_0_to_N2"] + e["corner_remainder"] - e["volume_average"]) / e["volume_average"]
        host["parseval"].append(dict(t=t, E_u=e))
    if "planes" in names:
        pl = jax.device_get(D["planes"](prim))
        for kk, v in pl.items():
            RR.save_part(rdir, "%s_planes.npz" % prefix(rid), "%s_%s" % (kk, tk), v)
    if "snap64" in names:
        sn = jax.device_get(D["snap64"](prim))
        for i, nm in enumerate(("rho", "u", "v", "w", "p")):
            RR.save_part(rdir, "%s_snap64.npz" % prefix(rid), "%s_%s" % (nm, tk), sn[i])


def t0_checks(rid, sc):
    r = TC.run_spec(rid)
    return dict(K_t0=sc["K"], K_expected=0.125, mach_max_t0=sc["mach_max"], Ms=r["Ms"],
                mach_rel_dev=(sc["mach_max"] - r["Ms"]) / r["Ms"], p_mean_t0=sc["p_mean"], p0=r["p0"],
                gamma=TC.GAMMA, rho_min_t0=sc["rho_min"], rho_max_t0=sc["rho_max"])


def finalize_rows(rows):
    import numpy as np
    rows = sorted({round(r["t"], 6): r for r in rows}.values(), key=lambda r: r["t"])
    K = np.array([r["K"] for r in rows])
    tt = np.array([r["t"] for r in rows])
    dK = np.gradient(K, tt) if len(rows) > 1 else np.zeros(len(rows))
    for r, d in zip(rows, dK):
        r["K_norm"] = r["K"] / rows[0]["K"]
        r["dKdt"] = float(d)
        r["eps_num"] = -float(d)
    return rows


HDR = ["high-Re TGV (spec REPRO_3D_TGV_highRe_DFGY2007 v1), JAX-Fluids 819edcd, Euler; units L = 1, u0 = 1, rho0 = 1",
       "averages <.> unweighted over all N^3 cells; gradients " + "CENTRAL4 (periodic, 4th order)",
       "K = <rho|u|^2/2>; K_norm = K/K(0); dKdt by numpy.gradient on the 0.01 grid (centred; 2nd-order one-sided at "
       "the ends); eps_num = -dKdt (positive = decay, as plotted in Goffrey Fig. 9)",
       "enstrophy = <|w|^2>/2, enstrophy_rho = <rho|w|^2>/2; u_rms = (<|u|^2>/3)^1/2; box totals = sum x h^3; T = p/rho",
       "t hit exactly (step shortened before each output); n_*_lim_cum: positivity limiter counts (cumulative)"]


def finalize(rid, rdir, D, host, partial=False):
    import numpy as np
    rows = finalize_rows(host["rows"])
    name = "%s_scalars%s.csv" % (prefix(rid), "_partial" if partial else "")
    RR.write_csv(os.path.join(rdir, name), HDR, COLS, rows)
    if partial:
        return
    sp = sorted({(round(r["t"], 6), r["k"]): r for r in host["spec_rows"]}.values(), key=lambda r: (r["t"], r["k"]))
    ph = ["shell spectra as the 15 Nov spec 6.2: f^(k)=N^-3 sum f e^{-ik.x}, integer k, shells k-1/2<=|k|<k+1/2, "
          "k=0..N/2; Helmholtz u^_c = k(k.u^)/|k|^2, k=0 in u^_s; no mean subtraction", "Parseval per time:"]
    for p in sorted({round(q["t"], 6): q for q in host["parseval"]}.values(), key=lambda q: q["t"]):
        e = p["E_u"]
        ph.append("t=%.2f sum_k E_u(k<=N/2)=%.12e corner=%.3e <|u|^2>/2=%.12e rel_err=%.2e" % (
            p["t"], e["sum_shells_0_to_N2"], e["corner_remainder"], e["volume_average"], e["rel_err_total"]))
    RR.write_csv(os.path.join(rdir, "%s_spectra.csv" % prefix(rid)), ph, ["t", "k"] + list(SPEC_COLS), sp)
    xs = RR.centres(TC.RC.TWO_PI, D["N"], 0.0)
    attrs = np.array(["x = pi: mean of cell layers N/2-1 and N/2 (a cell face); arrays [y, z]",
                      "z = pi/2: mean of layers N/4-1 and N/4 (a cell face); arrays [x, y]",
                      "z = 0: the periodic face, mean of layers N-1 and 0; arrays [x, y]",
                      "umag=|u|, omag=|omega|, omz=omega_z (CENTRAL4), rho, p; float32; t2p0 = t 2.0"])
    if rid in TC.PLANE_RUNS:
        RR.assemble_npz(rdir, "%s_planes.npz" % prefix(rid), dict(x=xs, y=xs, z=xs, attrs=attrs))
    RR.assemble_npz(rdir, "%s_snap64.npz" % prefix(rid),
                    dict(x=RR.centres(TC.RC.TWO_PI, D["msnap"], 0.0),
                         attrs=np.array(["primitives rho,u,v,w,p averaged over %d^3 blocks of the %d^3 grid" % (
                             D["N"] // D["msnap"], D["N"]), "float32"])))


def run(a):
    import numpy as np
    import jax
    import jax.numpy as jnp
    assert jax.config.read("jax_enable_x64"), "float64 required"
    rid = a.run
    r = TC.run_spec(rid)
    rdir = run_dir(a.out, rid)
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "DONE.json")):
        say("SKIP %s: DONE.json exists" % rid)
        return 0
    if os.path.exists(os.path.join(rdir, "FAILED.json")) and not a.retry:
        say("SKIP %s: FAILED.json exists; --retry to run again" % rid)
        return 3
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    t_wall0 = time.perf_counter()
    case, num, sm, jxf = build(rid, rdir)
    step = RR.make_step(sm)
    D = make_diag(sm, rid)
    sched = TC.schedule(rid)
    K = max(sched)
    ck = os.path.join(rdir, "work", "ckpt.npz")
    seg = dict(slurm_job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
               host=socket.gethostname(), device=str(jax.devices()[0]), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if os.path.exists(ck):
        jxf, host = RR.load_ckpt(ck, jxf)
        say("%s RESUME at k=%d t=%.6f step %d" % (rid, host["k_done"], host["t"], host["steps"]))
    else:
        host = dict(k_done=-1, t=0.0, steps=0, rows=[], spec_rows=[], parseval=[], dt_used_min=None, dt_used_max=None,
                    dt_cfl_min=None, dt_cfl_max=None, n_short=0, lim_i=0, lim_f=0, wall_cum=0.0, segments=[],
                    t0_checks=None)
        RR.jdump(dict(run=rid, spec=r, numerics_diff_vs_truth=TC.numerics_diff(rid),
                      driver_commit=os.environ.get("REPRO_COMMIT"), jaxfluids_commit=os.environ.get("JXF_COMMIT"),
                      driver_sha256={f: RR.sha_file(os.path.join(d, f)) for d, f in (
                          (HERE, "tgvh_run.py"), (HERE, "tgvh_diag.py"), (HERE, "tgvh_cases.py"),
                          (PARENT, "repro_run.py"), (PARENT, "repro_diag.py"), (PARENT, "repro_cases.py"))},
                      jax_version=jax.__version__, gradient_stencil=TC.RC and __import__("repro_diag").C4,
                      env={k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_MEM_FRACTION",
                                                            "XLA_PYTHON_CLIENT_PREALLOCATE", "CUDA_VISIBLE_DEVICES",
                                                            "SLURM_JOB_ID")}),
                 os.path.join(rdir, "run_info.json"))
    lim_i_dev, lim_f_dev = jnp.zeros((), jnp.int64), jnp.zeros((), jnp.int64)
    seg_t0 = time.perf_counter()
    seg.update(setup_s=seg_t0 - t_wall0, start_k=host["k_done"] + 1, start_step=host["steps"])
    last_ck = time.perf_counter()
    t_stop_k = None if a.t_stop is None else TC.kidx(a.t_stop)
    st = dict(compile_s=None, t_first=None)

    def emit(k, t, prim, dt_last):
        nonlocal lim_i_dev, lim_f_dev
        sc = {kk: float(v) for kk, v in jax.device_get(D["scalars"](prim)).items()}
        li, lf = jax.device_get((lim_i_dev, lim_f_dev))
        host["lim_i"] += int(li)
        host["lim_f"] += int(lf)
        lim_i_dev, lim_f_dev = jnp.zeros((), jnp.int64), jnp.zeros((), jnp.int64)
        ok = all(np.isfinite(v) for v in sc.values()) and sc["rho_min"] > 0.0 and sc["p_min"] > 0.0
        if not ok:
            return False, sc
        host["rows"].append(dict(sc, t=t, step=host["steps"], dt=dt_last, n_interp_lim_cum=host["lim_i"],
                                 n_flux_lim_cum=host["lim_f"],
                                 wall_s=host["wall_cum"] + (time.perf_counter() - seg_t0)))
        if k == 0 and host["t0_checks"] is None:
            host["t0_checks"] = t0_checks(rid, sc)
            say("%s t=0 checks: %s" % (rid, json.dumps(host["t0_checks"], default=float)))
        do_events(rid, rdir, D, prim, k, t, sched[k], host)
        return True, sc

    def checkpoint():
        host["t"] = float(jxf.time_control_variables.physical_simulation_time)
        RR.save_ckpt(ck, jxf, dict(host, wall_cum=host["wall_cum"] + (time.perf_counter() - seg_t0),
                                   segments=host["segments"] + [dict(seg, end_k=host["k_done"],
                                                                     wall_s=time.perf_counter() - t_wall0)]))

    def fail(msg):
        RR.jdump(dict(run=rid, status=msg, k_done=host["k_done"], t=host["t"], steps=host["steps"],
                      slurm_job=os.environ.get("SLURM_JOB_ID")), os.path.join(rdir, "FAILED.json"))
        try:
            finalize(rid, rdir, D, host, partial=True)       # the clean rows up to the abort
        except Exception as ex:                              # noqa: BLE001
            say("partial scalars not written: %r" % ex)
        say("GUARD %s: %s" % (rid, msg))
        return 3

    if host["k_done"] < 0:
        ok, sc = emit(0, 0.0, jxf.simulation_buffers.material_fields.primitives, 0.0)
        if not ok:
            return fail("non-finite or inadmissible at t = 0")
        host["k_done"] = 0
    t_dev, dt_dev = jax.device_get((jxf.time_control_variables.physical_simulation_time,
                                    jxf.time_control_variables.physical_timestep_size))
    t, dtc = float(t_dev), float(dt_dev)
    k_next = host["k_done"] + 1
    n_seg = 0
    last_dt = 0.0
    rate_mark = None                                  # (steps, wall) at the last t = integer line: steady rate
    while k_next <= K:
        Tn = k_next / 100.0
        rem = Tn - t
        hit = rem <= dtc * (1.0 + 1e-12)
        if rem <= 1e-10 * dtc:
            jxf = RR.set_tcv(jxf, physical_simulation_time=Tn)
            t = Tn
        else:
            dt = rem if hit else dtc
            jin = RR.set_tcv(jxf, physical_timestep_size=dt) if dt != dtc else jxf
            host["dt_cfl_min"] = dtc if host["dt_cfl_min"] is None else min(host["dt_cfl_min"], dtc)
            host["dt_cfl_max"] = dtc if host["dt_cfl_max"] is None else max(host["dt_cfl_max"], dtc)
            jxf = step(jin)
            li, lf = RR.lim_sum(jxf)
            lim_i_dev, lim_f_dev = lim_i_dev + li, lim_f_dev + lf
            host["steps"] += 1
            n_seg += 1
            if dt != dtc:
                host["n_short"] += 1
            host["dt_used_min"] = dt if host["dt_used_min"] is None else min(host["dt_used_min"], dt)
            host["dt_used_max"] = dt if host["dt_used_max"] is None else max(host["dt_used_max"], dt)
            if hit:
                jxf = RR.set_tcv(jxf, physical_simulation_time=Tn)
            t_dev, dt_dev = jax.device_get((jxf.time_control_variables.physical_simulation_time,
                                            jxf.time_control_variables.physical_timestep_size))
            t, dtc = float(t_dev), float(dt_dev)
            if st["compile_s"] is None:
                st["compile_s"] = time.perf_counter() - seg_t0
                st["t_first"] = time.perf_counter()
                seg["compile_first_step_s"] = st["compile_s"]
            if not (np.isfinite(t) and np.isfinite(dtc) and dtc > 0.0):
                return fail("non-finite t / dt at step %d: t=%r dt_next=%r" % (host["steps"], t, dtc))
            last_dt = dt
        if hit:
            ok, sc = emit(k_next, Tn, jxf.simulation_buffers.material_fields.primitives, last_dt)
            if not ok:
                return fail("non-finite or inadmissible at t = %.2f: rho_min %r p_min %r" % (
                    Tn, sc.get("rho_min"), sc.get("p_min")))
            host["k_done"] = k_next
            if k_next % 100 == 0:
                now = time.perf_counter()
                steady = None if rate_mark is None else (now - rate_mark[1]) / max(1, host["steps"] - rate_mark[0])
                rate_mark = (host["steps"], now)
                say("%s t=%.2f step %d dt %.3e  steady %s s/step  lim(i,f)=(%d,%d)" % (
                    rid, Tn, host["steps"], dtc, "%.4f" % steady if steady else "n/a", host["lim_i"], host["lim_f"]))
            k_next += 1
            if t_stop_k is not None and host["k_done"] >= t_stop_k and k_next <= K:
                checkpoint()
                say("%s stopped at --t-stop %.2f (checkpointed)" % (rid, Tn))
                return 98
        if _SIG["flag"] is not None:
            checkpoint()
            say("%s checkpointed at k=%d t=%.4f on signal; exit 99" % (rid, host["k_done"], t))
            return 99
        if hit and time.perf_counter() - last_ck > a.ckpt_s:
            checkpoint()
            last_ck = time.perf_counter()
    checkpoint()                                       # FINAL restart state at t_end (extension past t = 20)
    pk, lim = RR.peak_bytes()
    wall = host["wall_cum"] + (time.perf_counter() - seg_t0)
    seg.update(end_k=host["k_done"], wall_s=time.perf_counter() - t_wall0, steps=n_seg, peak_bytes_in_use=pk,
               bytes_limit=lim)
    segs = host["segments"] + [seg]
    finalize(rid, rdir, D, host)
    peaks = [s.get("peak_bytes_in_use") for s in segs if s.get("peak_bytes_in_use")]
    done = dict(run=rid, status="ok", wall_s=wall, peak_bytes_in_use=max(peaks) if peaks else None,
                peak_GB=(max(peaks) / 1e9) if peaks else None, steps=host["steps"], n_shortened_steps=host["n_short"],
                dt_min=host["dt_used_min"], dt_max=host["dt_used_max"], dt_cfl_min=host["dt_cfl_min"],
                dt_cfl_max=host["dt_cfl_max"], final_t=t, segments=segs, t0_checks=host["t0_checks"],
                gamma=TC.GAMMA, p0=r["p0"], Ms=r["Ms"], CFL=r["CFL"],
                limiter_totals=dict(interpolation=host["lim_i"], flux=host["lim_f"]),
                restart_state="work/ckpt.npz at t_end (scratch only; extension past t = 20 resumes from it)",
                driver_commit=os.environ.get("REPRO_COMMIT"), jaxfluids_commit=os.environ.get("JXF_COMMIT"),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    RR.jdump(done, os.path.join(rdir, "DONE.json"))
    say("DONE %s: %d steps, wall %.0f s, peak %.2f GB" % (rid, host["steps"], wall, done["peak_GB"] or 0))
    return 0


def probe(a):
    import jax
    rid = a.run
    pdir = os.path.join(a.out, "probes", "%s_N%d" % (rid, TC.RUNS[rid]["N"]))
    os.makedirs(pdir, exist_ok=True)
    case, num, sm, jxf = build(rid, pdir)
    step = RR.make_step(sm)
    D = make_diag(sm, rid)
    prim = jxf.simulation_buffers.material_fields.primitives
    host = dict(spec_rows=[], parseval=[])
    do_events(rid, pdir, D, prim, 0, 0.0, {"spectra", "planes", "snap64"}, host)
    jax.block_until_ready(D["scalars"](prim))
    tw = time.perf_counter()
    for _ in range(int(a.warm)):                       # two compiles happen here (lesson of 15 Nov)
        jxf = step(jxf)
        float(jxf.time_control_variables.physical_timestep_size)
    warm_s = time.perf_counter() - tw
    ts = time.perf_counter()
    for _ in range(int(a.steps)):
        jxf = step(jxf)
        float(jxf.time_control_variables.physical_timestep_size)
    step_s = (time.perf_counter() - ts) / int(a.steps)
    prim = jxf.simulation_buffers.material_fields.primitives
    td = time.perf_counter()
    jax.block_until_ready(D["scalars"](prim))
    do_events(rid, pdir, D, prim, 0, 0.0, {"spectra", "planes", "snap64"}, host)
    diag_s = time.perf_counter() - td
    pk, lim = RR.peak_bytes()
    out = dict(run=rid, N=TC.RUNS[rid]["N"], device=str(jax.devices()[0]), warm_steps=int(a.warm), warm_s=warm_s,
               steady_step_s=step_s, steps_timed=int(a.steps), dt0=float(jxf.time_control_variables.physical_timestep_size),
               all_products_s=diag_s, peak_bytes_in_use=pk, peak_GB=(pk / 1e9) if pk else None, bytes_limit=lim,
               env={k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE")})
    RR.jdump(out, os.path.join(pdir, "PROBE.json"))
    say("PROBE %s" % json.dumps(out, default=float))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", required=True, choices=sorted(TC.RUNS))
    r.add_argument("--out", required=True)
    r.add_argument("--t-stop", type=float, default=None)
    r.add_argument("--ckpt-s", type=float, default=1800.0)
    r.add_argument("--retry", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--run", required=True, choices=sorted(TC.RUNS))
    p.add_argument("--out", required=True)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--steps", type=int, default=20)
    a = ap.parse_args(argv)
    say("START %s %s host %s pid %d" % (a.cmd, a.run, socket.gethostname(), os.getpid()))
    import jax
    jax.config.update("jax_enable_x64", True)
    return run(a) if a.cmd == "run" else probe(a)


if __name__ == "__main__":
    sys.exit(main())
