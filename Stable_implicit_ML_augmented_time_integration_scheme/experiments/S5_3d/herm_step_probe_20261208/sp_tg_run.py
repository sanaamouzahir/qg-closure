"""sp_tg_run.py -- ONE Taylor-Green probe run (2-D tg2 slab or 3-D 64^3): plain HERM lock6 (quintic, exit rule ON, B 19,
no NN1) through bn_lock_run.run UNCHANGED (the census entry: same records, same folder layout), plus, record only:
  * the conduction law (sp_tg_law; 'orig' = nothing installed = the census path),
  * the last accepted state (nof_core.install wrapped once more: sch.step returns it; no host copy inside the march),
    saved after the run as end_state.npy (float64, all fields) + sha256, with its time,
  * the stop-norm weights of the end state (the reference's Norm(u).w -> norm_w_end.npy: the error phase's norm),
  * at the START state u0 (the stored state at c = 0 of the case's reference, rf.state(0); else case.u0):
      rho(L_cond) by power iteration on the solver's OWN exact heat Jacobian (the scheme's prob._jG = jvp of the
      JAX-Fluids heat residual, the operator HERM forms) -- seed 7001, until |lam_k - lam_{k-10}| <= 1e-9 lam_k or 3000
      iterations; lam after 40 iterations recorded too (ljc's setup rule) -> D = dt rho;
      CFL = max(c + |u|) dt / min dx (integrators.rhs.jaxfluids_heat.acoustic_cfl with the case's smax / dx),
  * --dump-ops F: f(u0) and jG(u0, v_seed) saved (the law gate: t3 through sp_tg_law vs orig, bit for bit),
  * meta.json beside the records.
    2-D:  <py> -B tg2_chain.py entry sp_tg_run.py --dim 2 --case TG2k0p2_64 --N 123 --out-root O --config CFG ...
    3-D:  <py> -B sp_tg_run.py --dim 3 --case TGVk0p2_64 --N 220 --out-root O --config CFG ...
    options: --law orig|t3|const|rho --coef c --max-steps k --span S --tag T --dump-ops F --no-rho
Exit: bn_lock_run's rc (0 ok); 11 the end state is missing after an rc-0 full run."""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (os.path.join(S5, "code"), BNV, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

BOX = dict(last=None, n_step_calls=0)
SEED, NMAX, RTOL, N40 = 7001, 3000, 1e-9, 40


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_arr(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def power_rho(jv, u, xp, np, seed=SEED, nmax=NMAX, rtol=RTOL):
    """|lambda_max| of v -> jv(u, v): power iteration from a seeded normal vector (ljc._power's start), run to
    convergence; returns dict(rho, rho40, iters, converged, tail)"""
    v = xp.asarray(np.random.default_rng(seed).standard_normal(u.shape))
    hist = []
    for i in range(int(nmax)):
        w = jv(u, v)
        nw = float(xp.linalg.norm(w))
        if nw == 0.0:
            return dict(rho=0.0, rho40=0.0, iters=i + 1, converged=True, tail=[0.0])
        hist.append(nw / float(xp.linalg.norm(v)))
        v = w / nw
        if i >= 20 and abs(hist[-1] - hist[-11]) <= rtol * hist[-1]:
            break
    return dict(rho=hist[-1], rho40=hist[min(N40, len(hist)) - 1], iters=len(hist),
                converged=bool(len(hist) > 20 and abs(hist[-1] - hist[-11]) <= rtol * hist[-1]), tail=hist[-12:],
                rule="power iteration on the scheme's prob._jG (exact heat Jacobian) at u0, seed %d, stop |l_k - l_k-10| "
                     "<= %g l_k or %d its; rho40 = after 40 its (ljc's setup rule)" % (seed, rtol, nmax))


def wrap_install(K):
    inst0 = K.install

    def install(sch, rec, *a, **kw):
        out = inst0(sch, rec, *a, **kw)
        s = out if out is not None else sch
        step0 = s.step

        def step(S, dt, tight=False):
            S2, r = step0(S, dt, tight=tight)
            BOX["last"] = (float(S2["t"]), S2["u"], float(dt))
            BOX["n_step_calls"] += 1
            return S2, r
        s.step = step
        return out
    K.install = install


def start_measures(a, d, rec_dt):
    """CFL, rho(L_cond), D at the start state; end state + norm weights; optional op dump. Never raises."""
    import numpy as np
    import jax.numpy as jnp
    out = {}
    H = sys.modules.get("hfa") or getattr(sys.modules.get("ltj"), "H", None)       # g10p.wire: H = ltj.H
    case = (getattr(H, "_CUR", {}) or {}).get("case") if H else None
    rf = (getattr(H, "_CUR", {}) or {}).get("rf") if H else None
    import bn_herm as BH
    sch = BH.BOX.get("sch")
    if case is None:
        return dict(error="no case in hfa._CUR")
    u0c = jnp.asarray(case.u0)
    u0 = None
    try:
        u0 = rf.state(0) if rf is not None else None
    except Exception as ex:                                       # noqa: BLE001
        out["rf_state0_error"] = str(ex)[:300]
    out["u0_source"] = "rf.state(0) (stored reference at c 0)" if u0 is not None else "case.u0"
    if u0 is None:
        u0 = u0c
    out["u0_sha256"] = sha_arr(u0)
    out["case_u0_sha256"] = sha_arr(u0c)
    out["u0_equals_case_u0"] = bool(np.array_equal(np.asarray(u0), np.asarray(u0c)))
    out["t0"] = float(case.t0)
    out["h_rk3"] = float(case.h)
    info = getattr(case, "info", {}) or {}
    out["h_rk3_measured"] = info.get("h_rk3_measured")
    pr = getattr(sch, "prob_raw", None) if sch is not None else None
    jG = getattr(pr, "_jG", None) or getattr(getattr(case, "cx", None), "ops", None)._jG
    out["jG_source"] = "scheme prob_raw._jG" if getattr(pr, "_jG", None) is not None else "case.cx.ops._jG"
    dx = getattr(case, "dx", None) or [float(x) for x in case.cx.ops.sc.dx]
    out["dx"] = [float(x) for x in dx]
    try:
        import ctx16
        smax = getattr(case, "smax", None) or ctx16.smax_fn(case.cx)
        from integrators.rhs import jaxfluids_heat as JH
        out["smax_u0"] = float(smax(u0))
        out["CFL"] = JH.acoustic_cfl(smax, u0, rec_dt, dx) if rec_dt else None
        out["CFL_definition"] = "max(c + |u|)(u0) dt / min dx (jaxfluids_heat.acoustic_cfl)"
    except Exception as ex:                                       # noqa: BLE001
        out["CFL_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    if not a.no_rho:
        try:
            t1 = time.time()
            pw = power_rho(jG, u0, jnp, np)
            out["rho_Lcond"] = pw
            out["rho_Lcond_value"] = pw["rho"]
            out["D"] = (rec_dt * pw["rho"]) if rec_dt else None
            out["D_definition"] = "dt x rho(L_cond) at u0; L_cond = the scheme's exact heat Jacobian (prob._jG)"
            out["rho_wall_s"] = time.time() - t1
        except Exception as ex:                                   # noqa: BLE001
            out["rho_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    if a.dump_ops:
        try:
            v = jnp.asarray(np.random.default_rng(SEED).standard_normal(u0.shape))
            f = case.cx.ops._f(u0) if hasattr(case.cx.ops, "_f") else None
            np.savez(a.dump_ops, u0=np.asarray(u0), f=np.asarray(f) if f is not None else np.zeros(0),
                     jG=np.asarray(jG(u0, v)))
            out["dump_ops"] = dict(path=a.dump_ops, sha256=sha_file(a.dump_ops), f_present=f is not None)
        except Exception as ex:                                   # noqa: BLE001
            out["dump_ops_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    if BOX["last"] is not None:
        t, u, dtl = BOX["last"]
        ua = np.asarray(u, dtype=np.float64)
        p = os.path.join(d, "end_state.npy")
        np.save(p, ua)
        out["end_state"] = dict(path=p, sha256=sha_file(p), t=t, dt_last=dtl, shape=list(ua.shape),
                                step_calls=BOX["n_step_calls"], finite=bool(np.all(np.isfinite(ua))))
        try:
            w = np.asarray(rf.Norm(jnp.asarray(ua)).w, dtype=np.float64)
            np.save(os.path.join(d, "norm_w_end.npy"), w)
            out["norm_w_end"] = dict(path=os.path.join(d, "norm_w_end.npy"), shape=list(w.shape),
                                     rule="rf.Norm(u_end).w = the scheme stop norm's weights at the end state")
        except Exception as ex:                                   # noqa: BLE001
            out["norm_w_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, choices=(2, 3), required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--law", default="orig")
    ap.add_argument("--coef", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--span", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dump-ops", default=None)
    ap.add_argument("--no-rho", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    import sp_tg_law as LW
    LW.wire(a.law, a.coef, a.dim)
    import bn_lock_run as BL
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    wrap_install(K)
    cfg = json.load(open(a.config))
    cfg["_sha256"] = sha_file(a.config)
    ns = argparse.Namespace(case=a.case, N=int(a.N), out_root=a.out_root, max_steps=a.max_steps)
    rc = BL.run(ns, cfg)
    d = BL.run_dir(a.out_root, a.case, a.N, a.max_steps)
    row = {}
    try:
        row = json.load(open(os.path.join(d, "row.json")))
    except (OSError, ValueError):
        pass
    rec_dt = row.get("dt")
    meas = {}
    try:
        meas = start_measures(a, d, rec_dt)
    except Exception as ex:                                       # noqa: BLE001
        meas = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:500]))
    lock = {}
    try:
        lock = json.load(open(os.path.join(d, "bn_lock.json")))
    except (OSError, ValueError):
        pass
    pk = (row.get("peak_memory") or {})
    meta = dict(case=a.tag or a.case, run_label=a.case, dim=a.dim, law=a.law, law_words=LW.law_words(a.law, a.coef),
                k_law=(LW.k_law_str(a.law, a.coef) if a.law != "orig" else "case JSON"), coefficient=a.coef,
                law_state={k: v for k, v in LW.STATE.items()}, grid=(("%sx%s (x5 slab)" % ((a.case.rsplit("_", 1)[-1],) * 2)) if a.dim == 2 else "64^3"),
                N=int(a.N), dt=rec_dt, span=a.span, T=row.get("T"), t0=meas.get("t0"), h_rk3=meas.get("h_rk3"),
                CFL=meas.get("CFL"), CFL_definition=meas.get("CFL_definition"), D=meas.get("D"),
                D_definition=meas.get("D_definition"), rho_Lcond=meas.get("rho_Lcond_value"), exit_rule="ON",
                budget=lock.get("budget"), lock_ok=lock.get("ok"), flags_are_lock6=lock.get("flags_are_lock6"),
                exit_installed=lock.get("exit_installed"), pred=lock.get("pred"), nn1_used=lock.get("nn1_used"),
                tree=os.environ.get("SP_TREE"), job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"),
                peak_bytes=pk.get("peak_bytes_in_use"), bytes_limit=pk.get("bytes_limit"),
                xla_mem_fraction=os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"), wall_s=time.time() - t0,
                wall_process_run_s=row.get("wall_process_run_s"), max_steps=a.max_steps, rc=rc,
                nof_err_T_rel_l2_vs_stored_rk3=row.get("err_T_rel_l2"),
                nof_err_note=("vs the census case's stored RK3 reference (law %s): meaningful only for law orig / t3"
                              % a.law), measures=meas, run_dir=d)
    end_ok = bool((meas.get("end_state") or {}).get("finite"))
    # nof's own acceptance (hl_job.NOF_OK_RC = (0, 6)): rc 6 = completed, cost not priced in-run (ruling 18 Nov).
    # Fix 8 Dec (job 32291817): rc 6 was read as a failure, which stopped every search after its first run.
    ok_rc = rc in (0, 6)
    meta["status"] = "ok" if (ok_rc and (end_ok or a.max_steps)) else ("failed: rc %s" % rc if not ok_rc else "failed: no end state")
    wjson(os.path.join(d, "meta.json"), meta)
    print("[sp_tg_run] %s N %d law %s coef %r rc %s: rho %s D %s CFL %s end %s peak %s" % (
        a.case, a.N, a.law, a.coef, rc, meta["rho_Lcond"], meta["D"], meta["CFL"], end_ok, meta["peak_bytes"]),
        flush=True)
    if rc in (0, 6) and not a.max_steps and not end_ok:
        return 11
    return rc


if __name__ == "__main__":
    sys.exit(main())
