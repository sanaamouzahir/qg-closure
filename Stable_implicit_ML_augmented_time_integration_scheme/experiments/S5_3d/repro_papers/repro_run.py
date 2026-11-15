"""repro_run.py -- ONE run of the paper-reproduction campaign with JAX-Fluids (819edcd, unmodified).

    <py> -B repro_run.py run   --run TP1 --out ROOT [--t-stop T] [--ckpt-s 1800]
    <py> -B repro_run.py probe --run TP1 --out ROOT --steps 20      (dry-run probe: per-step time, peak memory)

Stepping: our loop around JAX-Fluids' own SimulationManager.do_integration_step (as E3's e3_ladder / e1_wrapper), so
every output time t_k = k/100 is hit EXACTLY (spec 1.5): the step size is the solver's CFL step (computed by JAX-Fluids
from the post-step state, time_step_size.py) unless it would pass t_k; then the step is shortened to t_k - t (written
into time_control_variables.physical_timestep_size, the leaf the RK stages read) and t is set to t_k after it.
TP7: JAX-Fluids' native fixed_timestep = 5e-4 (same leaf), shortened only by the same rule (never: 0.01/5e-4 = 20).

Diagnostics (repro_diag) run jitted on the device at each output; only the listed reduced arrays go to the host.
Products: <CASE>_<run>_scalars.csv, _spectra.csv, (TGV) _planes.npz, (KH) _fields.npz, _spectra_transverse.csv, _sf.csv,
_snap64.npz (listed runs), case.json, numerical_setup.json, run_info.json (t = 0 checks, provenance), DONE.json.
Restart (declared deviation from spec 1.4, see LOG): ONE rolling scratch-only state work/ckpt.npz (padded JAX-Fluids
buffers + time control, bitwise continuation) overwritten in place every --ckpt-s seconds of wall and on SIGUSR1 /
SIGTERM (then exit 99 = 'checkpointed, requeue me').  Never downloaded; kept after DONE (never delete needed data).
Exit: 0 done (or already done), 3 guard (non-finite / rho or p <= 0; FAILED.json), 98 stopped at --t-stop, 99 signal.
"""
import argparse
import csv
import hashlib
import json
import os
import signal
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import repro_cases as RC        # noqa: E402

_SIG = {"flag": None}


def say(msg):
    print("[repro_run %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def _on_signal(signum, frame):
    _SIG["flag"] = signum
    say("signal %d received: checkpoint at the end of this step" % signum)


def run_dir(root, rid):
    sub = "TGV_PengYang2018" if RC.RUNS[rid]["case"] == "TGV" else "KH_SanMaulik2018"
    return os.path.join(root, sub, rid)


def prefix(rid):
    return "%s_%s" % (RC.RUNS[rid]["case"], rid)


# ------------------------------------------------------------------------------------------------ JAX-Fluids plumbing
def build(rid, rdir):
    import jax.numpy as jnp
    from jaxfluids import InputManager, InitializationManager, SimulationManager
    work = os.path.join(rdir, "work")
    os.makedirs(work, exist_ok=True)
    case = RC.case_json(rid, os.path.join(work, "jxf_unused"))
    num = RC.numerical_setup(rid)
    jdump(case, os.path.join(rdir, "case.json"))
    jdump(num, os.path.join(rdir, "numerical_setup.json"))
    im = InputManager(case, num)
    fx = im.numerical_setup.conservatives.time_integration.fixed_timestep
    r = RC.run_spec(rid)
    if r["fixed_dt"] is None:
        assert not fx, fx
    else:
        assert float(fx) == float(r["fixed_dt"]), (fx, r["fixed_dt"])
    init = InitializationManager(im)
    sm = SimulationManager(im)
    jxf = init.initialization()
    ei = sm.equation_information
    assert ei.ids_mass == 0 and tuple(ei.ids_velocity) == (1, 2, 3) and ei.ids_energy == 4, \
        (ei.ids_mass, ei.ids_velocity, ei.ids_energy)
    _ = jnp
    return case, num, sm, jxf


def make_step(sm):
    from jaxfluids.data_types.ml_buffers import ParametersSetup, CallablesSetup
    PS, CS = ParametersSetup(), CallablesSetup()

    def step(jxf):
        cfp = sm.compute_control_flow_params(jxf.time_control_variables, jxf.step_information)
        jxf, _ = sm.do_integration_step(jxf, cfp, PS, CS)
        return jxf
    return step


def set_tcv(jxf, **kw):
    import jax.numpy as jnp
    kw = {k: jnp.asarray(v, dtype=jnp.float64) if k != "simulation_step" else jnp.asarray(v) for k, v in kw.items()}
    return jxf._replace(time_control_variables=jxf.time_control_variables._replace(**kw))


def save_ckpt(path, jxf, host):
    import numpy as np
    mf = jxf.simulation_buffers.material_fields
    tcv = jxf.time_control_variables
    tmp = path + ".tmp.npz"
    np.savez(tmp, cons=np.asarray(mf.conservatives), prim=np.asarray(mf.primitives),
             T=np.asarray(mf.temperature) if mf.temperature is not None else np.zeros(0),
             t=np.asarray(tcv.physical_simulation_time), step=np.asarray(tcv.simulation_step),
             dt=np.asarray(tcv.physical_timestep_size), host=json.dumps(host, default=float))
    os.replace(tmp, path)


def load_ckpt(path, jxf):
    import numpy as np
    import jax.numpy as jnp
    from jaxfluids.data_types.buffers import MaterialFieldBuffers
    z = np.load(path)
    mf = jxf.simulation_buffers.material_fields
    T = jnp.asarray(z["T"]) if mf.temperature is not None else None
    mf2 = MaterialFieldBuffers(jnp.asarray(z["cons"]), jnp.asarray(z["prim"]), T)
    assert mf2.conservatives.shape == mf.conservatives.shape and mf2.conservatives.dtype == mf.conservatives.dtype
    tcv = jxf.time_control_variables._replace(
        physical_simulation_time=jnp.asarray(z["t"]), simulation_step=jnp.asarray(z["step"]),
        physical_timestep_size=jnp.asarray(z["dt"]))
    jxf = jxf._replace(simulation_buffers=jxf.simulation_buffers._replace(material_fields=mf2),
                       time_control_variables=tcv)
    return jxf, json.loads(str(z["host"]))


def lim_sum(jxf):
    """interpolation / flux limiter counts of the step, summed over the RK stages (device scalars, no sync)"""
    import jax.numpy as jnp
    ni = nf = jnp.zeros((), jnp.int64)
    pos = jxf.step_information.positivity
    if pos is None:
        return ni, nf
    for s in pos:
        pc = s.positivity_counter
        if pc.interpolation_limiter is not None:
            ni = ni + jnp.sum(pc.interpolation_limiter)
        if pc.flux_limiter is not None:
            nf = nf + jnp.sum(pc.flux_limiter)
    return ni, nf


def peak_bytes():
    import jax
    try:
        ms = jax.devices()[0].memory_stats() or {}
        return int(ms.get("peak_bytes_in_use", 0)), int(ms.get("bytes_limit", 0))
    except Exception:            # noqa: BLE001 (CPU: no memory stats)
        return None, None


# ------------------------------------------------------------------------------------------------ diagnostics on device
def make_diag(sm, rid):
    import jax
    import jax.numpy as jnp
    import repro_diag as D
    r = RC.run_spec(rid)
    N = int(r["N"])
    case = r["case"]
    L = RC.TWO_PI if case == "TGV" else 1.0
    h = L / N
    g = RC.GAMMA
    R = RC.R_gas(r["Ma"]) if case == "TGV" else 1.0
    nhx, nhy, nhz = sm.domain_information.domain_slices_conservatives

    def inner(prim):
        return prim[:, nhx, nhy, nhz]
    if case == "TGV":
        scal = jax.jit(lambda P: D.tgv_scalars(jnp, inner(P), h, g, R))
    else:
        scal = jax.jit(lambda P: D.kh_scalars(jnp, inner(P), h, g))
    spec = jax.jit(lambda P: D.spectra(jnp, inner(P), case))
    out = dict(scalars=scal, spectra=spec, h=h, N=N, L=L, case=case, R=R)
    msnap = min(RC.SNAP_M, N)
    out["snap64"] = jax.jit(lambda P: jnp.stack([D.block_mean(jnp, inner(P)[i], msnap) for i in range(5)]))
    out["msnap"] = msnap
    if case == "TGV":
        out["planes"] = jax.jit(lambda P: D.tgv_planes(jnp, inner(P), h))

        def line(P):
            u, uc, us = D.helmholtz_x_fields(jnp, inner(P)[1:4])
            return dict(u=D.centre_line_z(jnp, u), uc=D.centre_line_z(jnp, uc), us=D.centre_line_z(jnp, us))
        out["line"] = jax.jit(line)
    else:
        out["fields"] = jax.jit(lambda P: D.kh_fields(jnp, inner(P), h))
        out["transverse"] = jax.jit(lambda P: D.transverse_spectra(jnp, inner(P)))
        out["sf_m"] = jax.jit(lambda P, m: D.structure_m(jnp, inner(P)[1:4], m))
        out["ic_count"] = jax.jit(lambda P: jnp.sum((inner(P)[0] != 1.0) & (inner(P)[0] != 2.0)))
    return out


SCALAR_COLS = {
    "TGV": ["t", "step", "dt", "Ek", "pwork", "eps_s", "eps_c", "eps", "omega2", "theta2", "u_rms", "omega_rms",
            "rho_rms", "theta_rms", "omega_max", "mach_max", "mach_mean", "eps_num", "mass", "momx", "momy", "momz",
            "Etot", "T_min", "T_max", "rho_min", "rho_max", "u_rms_mag", "rho_mean", "p_min", "p_max",
            "n_interp_lim_cum", "n_flux_lim_cum", "wall_s"],
    "KH": ["t", "step", "dt", "urms_ratio", "urms", "urms_rhow", "mach_mean", "mach_max", "M", "KEy_max", "KEy_mean",
           "Ek", "enstrophy", "omega_max", "theta_rms", "mix", "mass", "momx", "momy", "momz", "Etot", "rho_min",
           "rho_max", "p_min", "p_max", "n_interp_lim_cum", "n_flux_lim_cum", "wall_s"],
}


# ------------------------------------------------------------------------------------------------ products
def save_part(rdir, fname, key, arr):
    import numpy as np
    pd = os.path.join(rdir, "work", "parts", fname)
    os.makedirs(pd, exist_ok=True)
    p = os.path.join(pd, key + ".npy")
    np.save(p + ".tmp.npy", np.asarray(arr, dtype=np.float32))
    os.replace(p + ".tmp.npy", p)


def assemble_npz(rdir, fname, extra):
    import numpy as np
    pd = os.path.join(rdir, "work", "parts", fname)
    if not os.path.isdir(pd):
        return None
    arrs = {f[:-4]: np.load(os.path.join(pd, f)) for f in sorted(os.listdir(pd)) if f.endswith(".npy")}
    arrs.update(extra)
    out = os.path.join(rdir, fname)
    np.savez(out + ".tmp.npz", **arrs)
    os.replace(out + ".tmp.npz", out)
    return out


def write_csv(path, header_lines, cols, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        for ln in header_lines:
            fh.write("# " + ln + "\n")
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([("%.17g" % r[c]) if isinstance(r[c], float) else r[c] for c in cols])
    os.replace(tmp, path)


def centres(L, N, lo):
    import numpy as np
    return (lo + (np.arange(N) + 0.5) * (L / N)).astype(np.float64)


def do_events(rid, rdir, D, prim, k, t, names, host):
    """compute the products of the output time t_k on the device; host bookkeeping in `host`"""
    import numpy as np
    import jax
    tk = RC.tkey(k * RC.DT_OUT)
    case = D["case"]
    if "spectra" in names:
        s = jax.device_get(D["spectra"](prim))
        nkeep = D["N"] // 2 + 1
        cols = RC_SPEC_COLS[case]
        for kk in range(nkeep):
            host["spec_rows"].append(dict({"t": t, "k": kk}, **{c: float(s[c][kk]) for c in cols}))
        par = dict(t=t)
        for c, ref in (("E_u", "parseval_u"), ("E_sqrtrho_u", "parseval_sqrtrho_u")):
            tot = float(np.sum(s[c])) if c in s else None
            par[c] = dict(sum_shells_0_to_N2=float(np.sum(s[c][:nkeep])), corner_remainder=float(np.sum(s[c][nkeep:])),
                          volume_average=float(s[ref]), rel_err_total=(tot - float(s[ref])) / float(s[ref]))
        h_ = "E_rho" if case == "TGV" else "Gamma_rho"
        par[h_] = dict(sum_all=float(np.sum(s[h_])), volume_average_half_rho2=float(s["parseval_rho"]))
        host["parseval"].append(par)
        host["_E_uc_us_check"] = float(np.max(np.abs(s["E_uc"] + s["E_us"] - s["E_u"])))
    if case == "TGV":
        if names & {"plane_fig12", "plane_fig6", "plane_xpi"}:
            pl = jax.device_get(D["planes"](prim))
            fn = "%s_planes.npz" % prefix(rid)
            if "plane_fig12" in names:
                for kk in ("y_omega_y", "y_u", "y_w"):
                    save_part(rdir, fn, "%s_%s" % (kk, tk), pl[kk])
            if "plane_fig6" in names:
                save_part(rdir, fn, "theta_%s" % tk, pl["y_theta"])
                save_part(rdir, fn, "thetap_%s" % tk, np.asarray(pl["thetap"]))
            if "plane_xpi" in names:
                save_part(rdir, fn, "x_umag_%s" % tk, pl["x_umag"])
                save_part(rdir, fn, "x_omag_%s" % tk, pl["x_omag"])
        if "line_fig7" in names:
            ln = jax.device_get(D["line"](prim))
            fn = "%s_planes.npz" % prefix(rid)
            for kk in ("u", "uc", "us"):
                save_part(rdir, fn, "line_%s_%s" % (kk, tk), ln[kk])
    else:
        if "kh_fields" in names:
            fl = jax.device_get(D["fields"](prim))
            for kk, v in fl.items():
                save_part(rdir, "%s_fields.npz" % prefix(rid), "%s_%s" % (kk, tk), v)
        if "spectra_transverse" in names:
            eu, ew = jax.device_get(D["transverse"](prim))
            for kk in range(D["N"] // 2 + 1):
                host["trans_rows"].append(dict(t=t, k=kk, E_u=float(eu[kk]), E_sqrtrho_u=float(ew[kk])))
        if "sf" in names:
            import jax.numpy as jnp
            for m in range(1, D["N"] // 2 + 1):
                sl, st = jax.device_get(D["sf_m"](prim, jnp.asarray(m)))
                host["sf_rows"].append(dict(r=m / float(D["N"]), S2_L=float(sl), S2_T=float(st)))
    if "snap64" in names:
        sn = jax.device_get(D["snap64"](prim))
        for i, nm in enumerate(("rho", "u", "v", "w", "p")):
            save_part(rdir, "%s_snap64.npz" % prefix(rid), "%s_%s" % (nm, tk), sn[i])


RC_SPEC_COLS = {"TGV": ("E_u", "E_sqrtrho_u", "E_uc", "E_us", "E_rho", "E_p"),
                "KH": ("E_u", "E_sqrtrho_u", "E_uc", "E_us", "E_wc", "E_ws", "Gamma_rho", "Pi_p")}


def t0_checks(rid, D, prim, sc):
    import jax
    r = RC.run_spec(rid)
    out = {}
    if r["case"] == "TGV":
        import repro_diag as RD
        import numpy as np
        mu1 = float(RD.mu_sutherland(np, np.float64(1.0)))
        out = dict(Ek_t0=sc["Ek"], Ek_expected="~0.125 (spec 3.2 check 1)", mach_max_t0=sc["mach_max"],
                   mach_expected=r["Ma"], rho_mean_t0=sc["rho_mean"], rho_mean_expected=1.0,
                   mu_at_T1=mu1, mu_expected=1.0 / 400.0, T_min_t0=sc["T_min"], T_max_t0=sc["T_max"])
    else:
        a = float(r["alpha"])
        N = int(r["N"])
        n_bad = int(jax.device_get(D["ic_count"](prim)))
        import numpy as np
        yc = -0.5 + (np.arange(N) + 0.5) / N
        out = dict(Ek_t0=sc["Ek"], Ek_expected=0.75 * a * a + 7.5e-5, rho_cells_not_1_or_2=n_bad,
                   rho_min=sc["rho_min"], rho_max=sc["rho_max"],
                   c_outside=float(np.sqrt(1.4 * 2.5 / 1.0)), c_inside=float(np.sqrt(1.4 * 2.5 / 2.0)),
                   grid_alignment=dict(N_over_4_integer=(N % 4 == 0),
                                       min_distance_centre_to_quarter_in_cells=float(
                                           np.min(np.abs(np.abs(yc) - 0.25)) * N),
                                       note="cell centres -0.5+(j+1/2)/N; y = +-1/4 on a face iff 3N/4 integer"))
    return out


# ------------------------------------------------------------------------------------------------ the run
def run(a):
    import numpy as np
    import jax
    import jax.numpy as jnp
    assert jax.config.read("jax_enable_x64"), "float64 required"
    rid = a.run
    r = RC.run_spec(rid)
    rdir = run_dir(a.out, rid)
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "DONE.json")):
        say("SKIP %s: DONE.json exists" % rid)
        return 0
    if os.path.exists(os.path.join(rdir, "FAILED.json")) and not a.retry:
        say("SKIP %s: FAILED.json exists (guard); --retry to run again" % rid)
        return 3
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    t_wall0 = time.perf_counter()
    case, num, sm, jxf = build(rid, rdir)
    step = make_step(sm)
    D = make_diag(sm, rid)
    sched = RC.schedule(rid)
    K = max(sched)
    ck = os.path.join(rdir, "work", "ckpt.npz")
    seg = dict(slurm_job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
               host=socket.gethostname(), device=str(jax.devices()[0]),
               cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if os.path.exists(ck):
        jxf, host = load_ckpt(ck, jxf)
        say("%s RESUME at k=%d t=%.6f step %d" % (rid, host["k_done"], host["t"], host["steps"]))
    else:
        host = dict(k_done=-1, t=0.0, steps=0, rows=[], spec_rows=[], parseval=[], trans_rows=[], sf_rows=[],
                    dt_used_min=None, dt_used_max=None, dt_cfl_min=None, dt_cfl_max=None, n_short=0,
                    lim_i=0, lim_f=0, wall_cum=0.0, segments=[], urms0=None, t0_checks=None, peak_bytes=[])
        info = dict(run=rid, spec=r, case_file="case.json", numerical_setup_file="numerical_setup.json",
                    numerics_diff_vs_truth=RC.numerics_diff(rid),
                    driver_commit=os.environ.get("REPRO_COMMIT"), jaxfluids_commit=os.environ.get("JXF_COMMIT"),
                    driver_sha256={f: sha_file(os.path.join(HERE, f)) for f in
                                   ("repro_run.py", "repro_diag.py", "repro_cases.py")},
                    jax_version=jax.__version__, gradient_stencil=__import__("repro_diag").C4,
                    env={k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE",
                                                          "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "XLA_FLAGS")})
        jdump(info, os.path.join(rdir, "run_info.json"))
    prim0 = jxf.simulation_buffers.material_fields.primitives
    lim_i_dev, lim_f_dev = jnp.zeros((), jnp.int64), jnp.zeros((), jnp.int64)
    seg_t0 = time.perf_counter()
    seg.update(setup_s=seg_t0 - t_wall0, start_k=host["k_done"] + 1, start_step=host["steps"])
    last_ck = time.perf_counter()
    compile_s = None
    t_stop_k = None if a.t_stop is None else RC.kidx(a.t_stop)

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
        if D["case"] == "KH":
            if host["urms0"] is None:
                host["urms0"] = sc["urms"]
            sc["urms_ratio"] = sc["urms"] / host["urms0"]
        row = dict(sc, t=t, step=host["steps"], dt=dt_last, n_interp_lim_cum=host["lim_i"],
                   n_flux_lim_cum=host["lim_f"], wall_s=host["wall_cum"] + (time.perf_counter() - seg_t0))
        if k == 0 and host["t0_checks"] is None:
            host["t0_checks"] = t0_checks(rid, D, prim, sc)
            say("%s t=0 checks: %s" % (rid, json.dumps(host["t0_checks"], default=float)))
        host["rows"].append(row)
        do_events(rid, rdir, D, prim, k, t, sched[k], host)
        return True, sc

    def checkpoint():
        host["t"] = float(jxf.time_control_variables.physical_simulation_time)
        save_ckpt(ck, jxf, dict(host, wall_cum=host["wall_cum"] + (time.perf_counter() - seg_t0),
                                segments=host["segments"] + [dict(seg, end_k=host["k_done"],
                                                                  wall_s=time.perf_counter() - t_wall0)]))

    def fail(msg):
        jdump(dict(run=rid, status=msg, k_done=host["k_done"], t=host["t"], steps=host["steps"],
                   slurm_job=os.environ.get("SLURM_JOB_ID")), os.path.join(rdir, "FAILED.json"))
        say("GUARD %s: %s" % (rid, msg))
        return 3

    if host["k_done"] < 0:
        ok, sc = emit(0, 0.0, prim0, 0.0)
        if not ok:
            return fail("non-finite or inadmissible at t = 0: %r" % sc)
        host["k_done"] = 0
    t_dev, dt_dev = jax.device_get((jxf.time_control_variables.physical_simulation_time,
                                    jxf.time_control_variables.physical_timestep_size))
    t, dtc = float(t_dev), float(dt_dev)
    k_next = host["k_done"] + 1
    n_seg = 0
    t_first = None
    last_dt = 0.0
    while k_next <= K:
        Tn = k_next / 100.0
        rem = Tn - t
        hit = rem <= dtc * (1.0 + 1e-12)
        if rem <= 1e-10 * dtc:           # already there to round-off: no zero-length step
            jxf = set_tcv(jxf, physical_simulation_time=Tn)
            t = Tn
        else:
            dt = rem if hit else dtc
            jin = set_tcv(jxf, physical_timestep_size=dt) if dt != dtc else jxf
            host["dt_cfl_min"] = dtc if host["dt_cfl_min"] is None else min(host["dt_cfl_min"], dtc)
            host["dt_cfl_max"] = dtc if host["dt_cfl_max"] is None else max(host["dt_cfl_max"], dtc)
            jxf = step(jin)
            li, lf = lim_sum(jxf)
            lim_i_dev, lim_f_dev = lim_i_dev + li, lim_f_dev + lf
            host["steps"] += 1
            n_seg += 1
            if dt != dtc:
                host["n_short"] += 1
            host["dt_used_min"] = dt if host["dt_used_min"] is None else min(host["dt_used_min"], dt)
            host["dt_used_max"] = dt if host["dt_used_max"] is None else max(host["dt_used_max"], dt)
            if hit:
                jxf = set_tcv(jxf, physical_simulation_time=Tn)
            t_dev, dt_dev = jax.device_get((jxf.time_control_variables.physical_simulation_time,
                                            jxf.time_control_variables.physical_timestep_size))
            t, dtc = float(t_dev), float(dt_dev)
            if compile_s is None:
                compile_s = time.perf_counter() - seg_t0
                t_first = time.perf_counter()
                seg["compile_first_step_s"] = compile_s
            if not (np.isfinite(t) and np.isfinite(dtc) and dtc > 0.0):
                return fail("non-finite t / dt at step %d: t=%r dt_next=%r" % (host["steps"], t, dtc))
            last_dt = dt
        if hit:
            prim = jxf.simulation_buffers.material_fields.primitives
            ok, sc = emit(k_next, Tn, prim, last_dt if host["steps"] else 0.0)
            if not ok:
                return fail("non-finite or inadmissible at t = %.2f: %r" % (Tn, {kk: sc[kk] for kk in
                                                                                   ("rho_min", "p_min")}))
            host["k_done"] = k_next
            if k_next % 100 == 0:
                el = time.perf_counter() - (t_first or seg_t0)
                say("%s t=%.2f step %d dt %.3e  %.4f s/step (seg)  lim(i,f)=(%d,%d)" % (
                    rid, Tn, host["steps"], dtc, el / max(1, n_seg - 1), host["lim_i"], host["lim_f"]))
            k_next += 1
            if t_stop_k is not None and host["k_done"] >= t_stop_k and k_next <= K:
                checkpoint()
                say("%s stopped at --t-stop %.2f (checkpointed)" % (rid, Tn))
                return 98
        if _SIG["flag"] is not None:
            checkpoint()
            say("%s checkpointed at k=%d t=%.4f on signal; exit 99" % (rid, host["k_done"], t))
            return 99
        if time.perf_counter() - last_ck > a.ckpt_s and hit:
            checkpoint()
            last_ck = time.perf_counter()
    # ---- finalize
    pk, lim = peak_bytes()
    host["peak_bytes"].append(pk)
    wall = host["wall_cum"] + (time.perf_counter() - seg_t0)
    seg.update(end_k=host["k_done"], wall_s=time.perf_counter() - t_wall0, steps=n_seg, peak_bytes_in_use=pk,
               bytes_limit=lim,
               mean_step_s_after_compile=((time.perf_counter() - t_first) / max(1, n_seg - 1)) if t_first else None)
    segs = host["segments"] + [seg]
    finalize(rid, rdir, D, host)
    peaks = [p for p in [s.get("peak_bytes_in_use") for s in segs] if p is not None]
    done = dict(run=rid, status="ok", wall_s=wall, peak_bytes_in_use=max(peaks) if peaks else None,
                peak_GB=(max(peaks) / 1e9) if peaks else None, steps=host["steps"], n_shortened_steps=host["n_short"],
                dt_min=host["dt_used_min"], dt_max=host["dt_used_max"], dt_cfl_min=host["dt_cfl_min"],
                dt_cfl_max=host["dt_cfl_max"], final_t=t, segments=segs, t0_checks=host["t0_checks"],
                limiter_totals=dict(interpolation=host["lim_i"], flux=host["lim_f"]),
                restart_state="work/ckpt.npz (scratch only, rolling; kept)" if os.path.exists(ck) else "none written",
                driver_commit=os.environ.get("REPRO_COMMIT"), jaxfluids_commit=os.environ.get("JXF_COMMIT"),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    jdump(done, os.path.join(rdir, "DONE.json"))
    say("DONE %s: %d steps, wall %.0f s, peak %.2f GB, dt [%.3e, %.3e]" % (
        rid, host["steps"], wall, (done["peak_GB"] or 0), host["dt_used_min"] or 0, host["dt_used_max"] or 0))
    return 0


def finalize(rid, rdir, D, host):
    import numpy as np
    import repro_diag as RD
    case = D["case"]
    rows = sorted({round(r["t"], 6): r for r in host["rows"]}.values(), key=lambda r: r["t"])
    if case == "TGV":
        Ek = np.array([r["Ek"] for r in rows])
        tt = np.array([r["t"] for r in rows])
        dE = np.gradient(Ek, tt)              # centred inside, one-sided 2nd order at the ends
        for r, d in zip(rows, dE):
            r["eps_num"] = -float(d) + r["pwork"] - r["eps"]
    hdr = ["run %s (%s), JAX-Fluids 819edcd; units of the paper (spec 3.2 / 4.1)" % (rid, case),
           "averages <.> unweighted over all N^3 cells; gradients " + RD.C4,
           "box totals (mass, mom*, Etot) = sum over cells x h^3", "t hit exactly (step shortened before each output)"]
    if case == "TGV":
        hdr += ["eps_s=<mu|w|^2>, eps_c=(4/3)<mu theta^2>, mu = case lambda incl. 1/Re; pwork=<p_JAX theta>",
                "u_rms=(<|u|^2>/3)^1/2 (spec); u_rms_mag=<|u|^2>^1/2 (added always, for the Table I factor check)",
                "eps_num=-dEk/dt+pwork-eps, dEk/dt by numpy.gradient of Ek (centred; one-sided 2nd order at ends)"]
    else:
        hdr += ["urms_ratio = <|u|^2>^1/2 / its t=0 value (unweighted); M per spec 6.5 (sum over all cells)"]
    hdr += ["n_*_lim_cum: JAX-Fluids positivity limiter counts summed over RK stages, cumulative (extra column)"]
    write_csv(os.path.join(rdir, "%s_scalars.csv" % prefix(rid)), hdr, SCALAR_COLS[case], rows)
    cols = ["t", "k"] + list(RC_SPEC_COLS[case])
    sp = sorted({(round(r["t"], 6), r["k"]): r for r in host["spec_rows"]}.values(), key=lambda r: (r["t"], r["k"]))
    phdr = ["shell spectra, f^(k)=N^-3 sum f e^{-ik.x}, integer k, shells k-1/2<=|k|<k+1/2, k=0..N/2",
            "Helmholtz: u^_c = k(k.u^)/|k|^2, u^_s = u^ - u^_c, k=0 in u^_s; no mean subtraction (k=0 included)",
            "Parseval check per time (sum over written shells + corner modes |k|>=N/2+1/2 = volume average):"]
    for p in sorted({round(q["t"], 6): q for q in host["parseval"]}.values(), key=lambda q: q["t"]):
        e = p["E_u"]
        phdr.append("t=%.2f sum_k E_u(k<=N/2)=%.12e corner=%.3e sum=%.12e <|u|^2>/2=%.12e rel_err=%.2e" % (
            p["t"], e["sum_shells_0_to_N2"], e["corner_remainder"], e["sum_shells_0_to_N2"] + e["corner_remainder"],
            e["volume_average"], e["rel_err_total"]))
    write_csv(os.path.join(rdir, "%s_spectra.csv" % prefix(rid)), phdr, cols, sp)
    xs = centres(D["L"], D["N"], 0.0 if case == "TGV" else -0.5)
    attrs = np.array(["plane/line on a cell face: mean of the two neighbouring cell layers (4 cells for the line)",
                      "gradients " + RD.C4, "TGV: y=pi plane arrays indexed [x, z]; x=pi plane arrays [y, z]; line [z]",
                      "KH: *_x0 [y,z], *_y0 [x,z], *_z0 [x,y]; faces rho_xm = first x layer [y,z], etc.",
                      "float32 arrays; time key t2p2 = t 2.2"])
    if case == "TGV":
        assemble_npz(rdir, "%s_planes.npz" % prefix(rid), dict(x=xs, y=xs, z=xs, attrs=attrs))
    else:
        assemble_npz(rdir, "%s_fields.npz" % prefix(rid), dict(x=xs, y=xs, z=xs, attrs=attrs))
        tr = sorted({(round(r["t"], 6), r["k"]): r for r in host["trans_rows"]}.values(), key=lambda r: (r["t"], r["k"]))
        write_csv(os.path.join(rdir, "%s_spectra_transverse.csv" % prefix(rid)),
                  ["per z-plane 2-D FFT (N^-2) of u and sqrt(rho)u, shells over |(kx,ky)|, then averaged over z",
                   "S&M Fig. 11; t = 5 only"], ["t", "k", "E_u", "E_sqrtrho_u"], tr)
        if host["sf_rows"]:
            sf = sorted({r["r"]: r for r in host["sf_rows"]}.values(), key=lambda r: r["r"])
            write_csv(os.path.join(rdir, "%s_sf.csv" % prefix(rid)),
                      ["second-order structure functions at t = 5, r = m/N, m = 1..N/2",
                       "S2_L = mean over the 3 axes a of <(u_a(x+r e_a)-u_a(x))^2>; S2_T = mean over a and the 2 "
                       "components b != a of <(u_b(x+r e_a)-u_b(x))^2>",
                       "their Eq. 27 averages over all orientations of r; ours uses the three axes only"],
                      ["r", "S2_L", "S2_T"], sf)
    if rid in RC.SNAP64_RUNS:
        x64 = centres(D["L"], D["msnap"], 0.0 if case == "TGV" else -0.5)
        assemble_npz(rdir, "%s_snap64.npz" % prefix(rid),
                     dict(x=x64, attrs=np.array(["primitives rho,u,v,w,p averaged over %d^3 blocks of the %d^3 grid"
                                                 % (D["N"] // D["msnap"], D["N"]), "float32"])))


# ------------------------------------------------------------------------------------------------ probe (dry run)
def probe(a):
    import jax
    import jax.numpy as jnp
    rid = a.run
    pdir = os.path.join(a.out, "probes", "%s_N%d" % (rid, RC.RUNS[rid]["N"]))
    os.makedirs(pdir, exist_ok=True)
    t0 = time.perf_counter()
    case, num, sm, jxf = build(rid, pdir)
    step = make_step(sm)
    D = make_diag(sm, rid)
    setup_s = time.perf_counter() - t0
    dt0 = float(jxf.time_control_variables.physical_timestep_size)
    prim = jxf.simulation_buffers.material_fields.primitives
    td = time.perf_counter()
    host = dict(spec_rows=[], parseval=[], trans_rows=[], sf_rows=[])
    names = {"spectra", "snap64"} | ({"plane_fig12", "plane_fig6", "plane_xpi", "line_fig7"} if D["case"] == "TGV"
                                     else {"kh_fields", "spectra_transverse", "sf"})
    sc = jax.device_get(D["scalars"](prim))
    do_events(rid, pdir, D, prim, 0, 0.0, names, host)
    diag_first_s = time.perf_counter() - td
    tc = time.perf_counter()
    jxf = step(jxf)
    jax.block_until_ready(jxf.simulation_buffers.material_fields.conservatives)
    compile_s = time.perf_counter() - tc
    ts = time.perf_counter()
    for _ in range(int(a.steps)):
        jxf = step(jxf)
        float(jxf.time_control_variables.physical_timestep_size)        # the per-step host sync of the real loop
    step_s = (time.perf_counter() - ts) / int(a.steps)
    prim = jxf.simulation_buffers.material_fields.primitives
    td = time.perf_counter()
    jax.block_until_ready(D["scalars"](prim))
    scal_s = time.perf_counter() - td
    td = time.perf_counter()
    do_events(rid, pdir, D, prim, 0, 0.0, names, host)
    diag_all_s = time.perf_counter() - td
    pk, lim = peak_bytes()
    out = dict(run=rid, N=RC.RUNS[rid]["N"], device=str(jax.devices()[0]), setup_s=setup_s, compile_first_step_s=compile_s,
               step_s=step_s, steps_timed=int(a.steps), dt0=dt0, dt_after=float(jxf.time_control_variables.physical_timestep_size),
               scalars_s=scal_s, all_products_s=diag_all_s, diag_first_incl_compile_s=diag_first_s,
               peak_bytes_in_use=pk, peak_GB=(pk / 1e9) if pk else None, bytes_limit=lim,
               Ek0=float(sc["Ek"]), env={k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_MEM_FRACTION",
                                                                       "XLA_PYTHON_CLIENT_PREALLOCATE")})
    jdump(out, os.path.join(pdir, "PROBE.json"))
    say("PROBE %s" % json.dumps(out, default=float))
    _ = jnp
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", required=True, choices=sorted(RC.RUNS))
    r.add_argument("--out", required=True)
    r.add_argument("--t-stop", type=float, default=None)
    r.add_argument("--ckpt-s", type=float, default=1800.0)
    r.add_argument("--retry", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--run", required=True, choices=sorted(RC.RUNS))
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20)
    a = ap.parse_args(argv)
    say("START %s %s host %s pid %d" % (a.cmd, a.run, socket.gethostname(), os.getpid()))
    import jax
    jax.config.update("jax_enable_x64", True)
    return run(a) if a.cmd == "run" else probe(a)


if __name__ == "__main__":
    sys.exit(main())
