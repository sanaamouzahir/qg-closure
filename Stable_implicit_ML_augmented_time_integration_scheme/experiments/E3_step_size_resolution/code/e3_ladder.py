"""E3 time-convergence ladder (GPU).  One case, rungs dt0/m for m in (1, 2, 4, 8 = reference), resumable.

    python e3_ladder.py --case K1 [--rungs 1 2 4 8] [--wall-budget-s 19800] [--tag ""]

Mechanism (decided 2026-09-26, E3_SPEC sec. 1): JAX-Fluids 819edcd supports a fixed step natively:
numerical_setup.conservatives.time_integration.fixed_timestep (input/numerical_setup/read_conservatives.py
l.79-84) is returned by time_integration/time_step_size.py::compute_time_step_size (l.40-43) instead of the
CFL formula; nothing else reads it.  The case's own numerical setup is used with ONLY that key added
(JAX-Fluids unmodified).  The step loop is ours (as e1_wrapper.Residual.advance: compute_control_flow_params +
do_integration_step) so that outputs fall on exact step indices: JAX-Fluids' simulate() neither clips the
last step to end_time nor lands on save_dt (their outputs are at the first t >= k*save_dt).

Per rung (runs/<case>/N64_m<m>[ref]/): output/states/u_kKK.npy at t_k = k*out_dt (interior conservatives,
float64); the reference (m = 8) additionally saves the states at n_k + REF_OFFSETS (FD stencils with spacing
S1 = 8 and S2 = 4 reference steps, i.e. dt0 and dt0/2) for k >= 1, the one-step local tests
output/local/u1_kKK_hM.npy = one step of size dt0/M (M = 1, 2, 4) from the reference state at t_k (the step
size set through time_control_variables.physical_timestep_size, the same leaf the adaptive loop writes), and
output/f/f_kKK.npy = f(u_ref(t_k)) through the E2 wrapper (E1 residual + heater buffer; independent code path,
L008 check of the k = 1 FD derivative).
Guard (L018, hardened as in the P2 runs): every step checks isfinite of the whole state, min rho > 0,
min p > 0, the step's dt == the prescribed dt and finite t; abort on violation (status recorded, exit 3).
Limiter counts (step_information.positivity, all 3 stages) summed per output interval -> tables/intervals.csv.
Checkpoint (padded conservatives/primitives/temperature + t + step) at every output and at the wall budget;
a restarted job resumes from it (bitwise continuation checked in e3_smoke.py).
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from jaxfluids import InputManager, InitializationManager, SimulationManager          # noqa: E402
from jaxfluids.data_types.ml_buffers import (ParametersSetup, CallablesSetup,          # noqa: E402
                                             combine_callables_and_params)
from jaxfluids.data_types.buffers import MaterialFieldBuffers                         # noqa: E402

import e3_common as C                                                                  # noqa: E402

PS, CS = ParametersSetup(), CallablesSetup()


class WallBudget(Exception):
    pass


# ---------------------------------------------------------------------------------------------------
# managers and one step
# ---------------------------------------------------------------------------------------------------
def fixed_numerical_setup(num, dt):
    d = copy.deepcopy(num)
    ti = d["conservatives"]["time_integration"]
    assert "fixed_timestep" not in ti, "case numerical setup already has fixed_timestep"
    ti["fixed_timestep"] = float(dt)
    return d


def build(case, num, dt_fixed=None, save_path=None):
    """(im, sm, jxf).  dt_fixed=None: the case's own adaptive setup."""
    case = copy.deepcopy(case)
    if save_path is not None:
        case["general"]["save_path"] = save_path
    nset = num if dt_fixed is None else fixed_numerical_setup(num, dt_fixed)
    im = InputManager(case, nset)
    readback = im.numerical_setup.conservatives.time_integration.fixed_timestep
    if dt_fixed is None:
        assert not readback, readback
    else:
        assert float(readback) == float(dt_fixed), (readback, dt_fixed)   # time reference = 1 (nondim identity)
    init = InitializationManager(im)
    sm = SimulationManager(im)
    jxf = init.initialization()
    return im, sm, jxf


def step(sm, jxf):
    cfp = sm.compute_control_flow_params(jxf.time_control_variables, jxf.step_information)
    jxf, _ = sm.do_integration_step(jxf, cfp, PS, CS)
    return jxf


def with_dt(jxf, h):
    """Same buffers, next step size h (the leaf do_runge_kutta_stages reads, simulation_manager.py l.732)."""
    tcv = jxf.time_control_variables._replace(physical_timestep_size=jnp.asarray(h, dtype=jnp.float64))
    return jxf._replace(time_control_variables=tcv)


def interior(sm, arr):
    nhx, nhy, nhz = sm.domain_information.domain_slices_conservatives
    return arr[..., nhx, nhy, nhz]


def make_health(sm, gamma):
    ei = sm.equation_information
    idr, idp = ei.ids_mass, ei.ids_energy

    @jax.jit
    def health(cons, prim):
        ci = interior(sm, cons)
        pi = interior(sm, prim)
        return jnp.all(jnp.isfinite(ci)), jnp.min(pi[idr]), jnp.min(pi[idp])
    return health


def limiter_counts(jxf):
    ni = nf = 0
    pos = jxf.step_information.positivity
    if pos is None:
        return None, None
    for s in pos:
        pc = s.positivity_counter
        ni += 0 if pc.interpolation_limiter is None else int(pc.interpolation_limiter)
        nf += 0 if pc.flux_limiter is None else int(pc.flux_limiter)
    return ni, nf


# ---------------------------------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------------------------------
def ckpt_path(run_dir):
    return os.path.join(run_dir, "output", "ckpt.npz")


def save_ckpt(run_dir, jxf, extra):
    mf = jxf.simulation_buffers.material_fields
    tcv = jxf.time_control_variables
    p = ckpt_path(run_dir)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.npz"
    np.savez(tmp, cons=np.asarray(mf.conservatives), prim=np.asarray(mf.primitives),
             T=np.asarray(mf.temperature) if mf.temperature is not None else np.zeros(0),
             t=np.asarray(tcv.physical_simulation_time), step=np.asarray(tcv.simulation_step),
             dt=np.asarray(tcv.physical_timestep_size), extra=json.dumps(extra))
    os.replace(tmp, p)


def load_ckpt(run_dir, jxf):
    z = np.load(ckpt_path(run_dir))
    mf = jxf.simulation_buffers.material_fields
    T = jnp.asarray(z["T"]) if mf.temperature is not None else None
    mf2 = MaterialFieldBuffers(jnp.asarray(z["cons"]), jnp.asarray(z["prim"]), T)
    assert mf2.conservatives.shape == mf.conservatives.shape and mf2.conservatives.dtype == mf.conservatives.dtype
    tcv = jxf.time_control_variables._replace(
        physical_simulation_time=jnp.asarray(z["t"]), simulation_step=jnp.asarray(z["step"]),
        physical_timestep_size=jnp.asarray(z["dt"]))
    sb = jxf.simulation_buffers._replace(material_fields=mf2)
    return jxf._replace(simulation_buffers=sb, time_control_variables=tcv), json.loads(str(z["extra"]))


# ---------------------------------------------------------------------------------------------------
# f(u) through the E2 wrapper (independent path for the k=1 check)
# ---------------------------------------------------------------------------------------------------
_F = {}


def f_e2(case, num, heater, u, t, dt):
    """f(u) of the E2 wrapper at the closed-over point (t, dt): R built once, re-jitted per point
    (t and dt are Python constants of f, E2 spec 4.1)."""
    key = (json.dumps(case, sort_keys=True), json.dumps(num, sort_keys=True), bool(heater))
    if key not in _F:
        sys.path.insert(0, C.E2_CODE)   # read-only import
        from e2_wrapper import build_residual
        _F[key] = build_residual(case, num, "C", "on" if "positivity" in num["conservatives"] else "none",
                                 heater, t, dt)
    R = _F[key]

    def f_at(uu, R=R, t=float(t), dt=float(dt)):   # fresh closure per point: no jit-cache reuse across t
        R.set_point(t, dt)
        return R.f(uu)
    return np.asarray(jax.jit(f_at)(jnp.asarray(u)))


# ---------------------------------------------------------------------------------------------------
# one rung
# ---------------------------------------------------------------------------------------------------
def buffers_from_interior(sm, jxf, u, t):
    """Padded material buffers from an interior conservative state by the stepper's own sequence
    (wrap-pad, conservatives -> primitives, halo update, temperature + its halo; as e1_wrapper.Residual.f)."""
    di = sm.domain_information
    nh = int(di.nh_conservatives)
    cons = jnp.pad(jnp.asarray(u), ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")
    em, hm, mm = sm.equation_manager, sm.halo_manager, sm.material_manager
    prim = em.get_primitives_from_conservatives(cons)
    fe, fv = hm.fill_edge_halos_material, hm.fill_vertex_halos_material
    ml = combine_callables_and_params(CS, PS)
    prim, cons = hm.perform_halo_update_material(prim, t, fe, fv, cons, ml_setup=ml)
    T = None
    if sm.equation_information.is_compute_temperature:
        T = mm.get_temperature(prim)
        T = hm.perform_outer_halo_update_temperature(T, t, fe, fv)
    mf = MaterialFieldBuffers(cons, prim, T)
    old = jxf.simulation_buffers.material_fields
    assert mf.conservatives.shape == old.conservatives.shape and mf.primitives.shape == old.primitives.shape
    return jxf._replace(simulation_buffers=jxf.simulation_buffers._replace(material_fields=mf))


def run_rung(cid, m, plan, case, num, wall_t0, wall_budget_s, tag="", log=print, start_k=0):
    """start_k > 0 (m = 1, 2, 4 only): the rung starts from the REFERENCE state u_ref(t_K), K = start_k (buffers
    rebuilt by buffers_from_interior), run folder N<N>_m<m>_sKK; the reference itself is shared."""
    N, n_out, out_dt = plan["N"], plan["n_out"], plan["out_dt"]
    k_last = n_out
    if m < 0:                                   # UP rung: dt = |m| dt0 over its pre-registered window
        M = -m
        ups = {u[0]: u for u in C.up_rungs(plan, start_k)}
        assert start_k and M in ups, (m, start_k, list(ups))
        k_last = ups[M][1]
        assert plan["n0"] % M == 0
        rg = {"dt": plan["dt0"] * M, "steps_per_output": plan["n0"] // M,
              "n_steps_total": k_last * (plan["n0"] // M)}
    else:
        rg = plan["rungs"][str(m)]
    dt, spo = float(rg["dt"]), int(rg["steps_per_output"])
    n_total = int(rg["n_steps_total"])
    is_ref = (m == C.M_REF)
    if is_ref:   # review 2026-09-26 H1: a stale plan would silently drop the long FD spacings
        assert plan["ref_offsets_steps"] == list(C.REF_OFFSETS), "plan.json stale: re-run e3_plan.py"
        assert n_total >= n_out * spo + max(C.REF_OFFSETS), (n_total, n_out * spo + max(C.REF_OFFSETS))
    rdir = C.ladder_run_dir(cid, N, m, tag)
    if start_k:
        assert not is_ref and 0 < start_k < n_out, (m, start_k)
        rdir = rdir + "_s%02d" % start_k
    for s in ("setup", "output", "tables", "logs"):
        os.makedirs(os.path.join(rdir, s), exist_ok=True)
    done_flag = os.path.join(rdir, "tables", "rung.json")
    if os.path.exists(done_flag):
        prev = json.load(open(done_flag)).get("status", "")
        if prev == "ok" or (m < 0 and prev.startswith("aborted")):   # an up-rung instability is a final result
            log("== E3 %s m=%d already done (%s)" % (cid, m, prev[:40]))
            return "ok" if prev == "ok" else "unstable"
    gamma, Rg = C.eos_of_case(case)
    nset = fixed_numerical_setup(num, dt)
    C.json_atomic(os.path.join(rdir, "setup", "numerical_setup_fixed.json"), nset)
    C.json_atomic(os.path.join(rdir, "setup", "case.json"), case)
    im, sm, jxf = build(case, num, dt, save_path=os.path.join(rdir, "output", "jxf_unused"))
    health = make_health(sm, gamma)
    # offsets saved around each output step (reference only)
    save_at = {}                        # step -> list of (k, off)
    for k in range(start_k, k_last + 1):
        nk = k * spo
        if is_ref and k >= 1:
            for off in C.REF_OFFSETS:
                if nk + off > 0:
                    save_at.setdefault(nk + off, []).append((k, off))
        else:
            save_at.setdefault(nk, []).append((k, None))
    iv_path = os.path.join(rdir, "tables", "intervals.csv")
    resumed = os.path.exists(ckpt_path(rdir))
    if resumed:
        jxf, extra = load_ckpt(rdir, jxf)
        acc = extra["acc"]
        log("== E3 %s m=%d RESUME at step %d t=%.12g" % (cid, m, int(jxf.time_control_variables.simulation_step),
                                                         float(jxf.time_control_variables.physical_simulation_time)))
    else:
        acc = {"ni": 0, "nf": 0, "min_rho": float("inf"), "min_p": float("inf"), "wall": 0.0, "k": start_k}
        with open(iv_path, "w") as fh:
            fh.write("k,t,step,n_interp_lim,n_flux_lim,min_rho,min_p,wall_s,t_minus_k_out_dt\n")
        if start_k:
            ref = C.ladder_run_dir(cid, N, C.M_REF, tag)
            ivr = [l.split(",") for l in open(os.path.join(ref, "tables", "intervals.csv")).read().split(chr(10))[1:] if l]
            t_s = float([r for r in ivr if int(r[0]) == start_k][0][1])          # the reference's own t at n_K
            u_s = np.load(C.state_path(ref, start_k, 0))
            jr = buffers_from_interior(sm, jxf, u_s, t_s)
            jr = jr._replace(time_control_variables=jr.time_control_variables._replace(
                physical_simulation_time=jnp.asarray(t_s), simulation_step=jnp.asarray(start_k * spo)))
            # restart check (L008): 8 steps of dt_ref from the rebuilt buffers vs the stored reference state
            jc, dref = jr, plan["dt0"] / C.M_REF
            for _ in range(C.M_REF):
                jc = step(sm, with_dt(jc, dref))
            uc = np.asarray(interior(sm, jc.simulation_buffers.material_fields.conservatives))
            ut = np.load(C.state_path(ref, start_k, C.M_REF))
            chk = {"start_k": start_k, "t_start": t_s, "max_abs_vs_ref_8steps": float(np.max(np.abs(uc - ut))),
                   "bitwise": bool(np.array_equal(uc, ut)), "max_abs_u": float(np.max(np.abs(ut)))}
            C.json_atomic(os.path.join(rdir, "tables", "restart_check.json"), chk)
            log("== E3 %s m=%d RESTART from u_ref(t=%.6f): 8 ref steps vs stored ref: max|d|=%.3e bitwise=%s" % (
                cid, m, t_s, chk["max_abs_vs_ref_8steps"], chk["bitwise"]))
            assert chk["max_abs_vs_ref_8steps"] <= 1e-12 * chk["max_abs_u"], chk
            jxf = jr
    n = int(jxf.time_control_variables.simulation_step)
    assert float(jxf.time_control_variables.physical_timestep_size) == dt
    u0 = np.asarray(interior(sm, jxf.simulation_buffers.material_fields.conservatives))
    if n == start_k * spo:
        C.save_atomic(C.state_path(rdir, start_k), u0)
    status = "ok"
    tw = time.time()
    tot = {"ni": 0, "nf": 0}
    tot_path = os.path.join(rdir, "tables", "limiter_totals.json")
    if resumed and os.path.exists(tot_path):
        tot = json.load(open(tot_path))
    try:
        while n < n_total:
            if is_ref and n % spo == 0 and n // spo >= 1 and n // spo <= n_out:
                k = n // spo
                for ml in C.LOCAL_M:                     # one-step local tests from u_ref(t_k)
                    lp = C.local_path(rdir, k, ml)
                    if not os.path.exists(lp):
                        hl = plan["dt0"] / ml
                        j1 = step(sm, with_dt(jxf, hl))
                        adv = float(j1.time_control_variables.physical_simulation_time) -                             float(jxf.time_control_variables.physical_simulation_time)
                        assert abs(adv - hl) <= 1e-12 * hl + 1e-15, ("local step size", adv, hl)   # L008
                        C.save_atomic(lp, np.asarray(interior(sm, j1.simulation_buffers.material_fields.conservatives)))
            jxf = step(sm, jxf)
            n += 1
            tcv = jxf.time_control_variables
            mf = jxf.simulation_buffers.material_fields
            fin, mrho, mp = health(mf.conservatives, mf.primitives)
            fin, mrho, mp = bool(fin), float(mrho), float(mp)
            t = float(tcv.physical_simulation_time)
            dtn = float(tcv.physical_timestep_size)
            ni, nf = limiter_counts(jxf)
            if ni is not None:
                acc["ni"] += ni; acc["nf"] += nf; tot["ni"] += ni; tot["nf"] += nf
            acc["min_rho"] = min(acc["min_rho"], mrho); acc["min_p"] = min(acc["min_p"], mp)
            if not (fin and mrho > 0.0 and mp > 0.0 and np.isfinite(t) and dtn == dt
                    and int(tcv.simulation_step) == n):
                raise FloatingPointError("guard at step %d: finite=%s min_rho=%r min_p=%r t=%r dt_next=%r (want %r)"
                                         % (n, fin, mrho, mp, t, dtn, dt))
            if n in save_at:
                u = None
                for (k, off) in save_at[n]:
                    p = C.state_path(rdir, k, off)
                    if not os.path.exists(p):
                        if u is None:
                            u = np.asarray(interior(sm, mf.conservatives))
                        C.save_atomic(p, u)
            if n % spo == 0 and n // spo <= k_last:
                k = n // spo
                acc["wall"] += time.time() - tw; tw = time.time()
                with open(iv_path, "a") as fh:
                    fh.write("%d,%.17g,%d,%d,%d,%.17g,%.17g,%.6g,%.3e\n" % (
                        k, t, n, acc["ni"], acc["nf"], acc["min_rho"], acc["min_p"], acc["wall"], t - k * out_dt))
                log("== E3 %s m=%d k=%d t=%.10f step=%d lim(i,f)=(%d,%d) min_rho=%.4g min_p=%.4g wall=%.1fs" % (
                    cid, m, k, t, n, acc["ni"], acc["nf"], acc["min_rho"], acc["min_p"], acc["wall"]))
                acc = {"ni": 0, "nf": 0, "min_rho": float("inf"), "min_p": float("inf"), "wall": 0.0, "k": k}
                C.json_atomic(tot_path, tot)
                save_ckpt(rdir, jxf, {"acc": acc})
            if time.time() - wall_t0 > wall_budget_s:
                C.json_atomic(tot_path, tot)
                save_ckpt(rdir, jxf, {"acc": acc})
                raise WallBudget("wall budget at step %d" % n)
    except FloatingPointError as e:
        status = "aborted_nonfinite: %s" % e
        log("== E3 ABORT " + status)
    except WallBudget as e:
        status = "stopped_wall_budget: %s" % e
        log("== E3 STOP " + status)
    if status == "ok" and is_ref:
        heater = bool(plan.get("heater", False))
        for k in range(1, n_out + 1):
            fp = C.f_path(rdir, k)
            if not os.path.exists(fp):
                u = np.load(C.state_path(rdir, k, 0))
                C.save_atomic(fp, f_e2(case, num, heater, u, k * out_dt, dt))
    C.json_atomic(tot_path, tot)
    C.json_atomic(done_flag, {"case": cid, "m": m, "dt": dt, "start_k": start_k, "k_last": k_last, "steps_per_output": spo, "n_steps_total": n_total,
                              "n_steps_done": n, "status": status, "limiter_totals": tot,
                              "t_last": float(jxf.time_control_variables.physical_simulation_time),
                              "device": str(jax.devices()[0]), "jax": jax.__version__})
    if m < 0 and status.startswith("aborted"):
        return "unstable"
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--rungs", type=int, nargs="+", default=list(C.LADDER_M))
    ap.add_argument("--wall-budget-s", type=float, default=19800.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--start-k", type=int, default=0, help="restart rungs m=1,2,4 from u_ref(t_K)")
    a = ap.parse_args()
    wall_t0 = time.time()
    plan = json.load(open(C.plan_path(a.case, a.tag)))
    sdir = os.path.dirname(C.plan_path(a.case, a.tag))
    case, num = json.load(open(os.path.join(sdir, "case.json"))), json.load(open(os.path.join(sdir, "numerical_setup.json")))
    assert C.sha256(os.path.join(sdir, "case.json")) == plan["case_json_sha256"]
    print("== E3 ladder %s N=%d dt0=%.10e n_out=%d devices=%s" % (a.case, plan["N"], plan["dt0"], plan["n_out"],
                                                                  jax.devices()), flush=True)
    rungs = list(a.rungs)
    if a.start_k:                                # restart ladder: up rungs first (cheap), then m = 1, 2, 4
        ups = C.up_rungs(plan, a.start_k)
        print("== E3 up rungs from k=%d: %s" % (a.start_k, ups), flush=True)
        rungs = [-u[0] for u in ups] + [m for m in rungs if m != C.M_REF]
    for m in rungs:
        if a.start_k and m == C.M_REF:
            continue
        st = run_rung(a.case, m, plan, case, num, wall_t0, a.wall_budget_s, a.tag, start_k=a.start_k,
                      log=lambda s: print(s, flush=True))
        if st.startswith("aborted"):
            sys.exit(3)
        if st.startswith("stopped"):
            sys.exit(4)          # the chain resubmits
    print("== E3 ladder %s ALL RUNGS DONE" % a.case, flush=True)


if __name__ == "__main__":
    main()
