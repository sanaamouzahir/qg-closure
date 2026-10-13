"""L1 (spec/L1_spec.md): laptop bootstrap for the replay probe.  CPU JAX, float64.

What this module does (and nothing else):
  * puts the recorded drivers on sys.path (E27 o2_stall / o1_gate chain -> e26_gpu -> E15/E16/E17/...; E30 for the
    blast), imported READ-ONLY; every module-level output path is redirected in memory to experiments/L1_continuous_limiter
    (results/, data/), and the state registry to the copies of the ORCD state folders under data/exp/;
  * replaces the two L40S-only assertions (timing policy of the GPU lanes) by a CPU record; nothing in the step changes;
  * installs the SWITCHABLE positivity interpolation limiter at CLASS level (before any residual is built or traced):
        MODE["kind"] = "hard"  -> JAX-Fluids 819edcd PositivityLimiterInterpolation.limit_interpolation_xi, the original
                                  function object (bitwise the production f)
                     = "cont"  -> the continuous limiter of spec section 2 (one change to f), S in {C2, C1}, delta
    The mode is read at TRACE time; every arm is a fresh process that sets it before the context is built, so every f
    of that process (residual, slope, chord products, RK3) sees one function.
  * blend(): the pure continuous-limiter formula (unit-tested in l1_checks.py).
No clipping anywhere.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
L1 = os.path.dirname(HERE)
EXP = os.path.dirname(L1)
DATA = os.path.join(L1, "data")
RESULTS = os.path.join(L1, "results")
E27C = os.path.join(EXP, "E27_order4_recovery", "code")
E30C = os.path.join(EXP, "E30_case_breadth", "code")
STATE_ROOT = os.path.join(DATA, "exp")
POOL = os.path.join(DATA, "pool")

MODE = {"kind": "hard", "S": "C2", "delta": 0.1, "stats": False, "check": False}
CAP = {}          # trace-time capture of per-(axis, j) diagnostics (only in "stats" traces)
LOGF = {"path": None}


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    if LOGF["path"]:
        with open(LOGF["path"], "a") as fh:
            fh.write(line + "\n")


def smoothstep(xi, kind):
    """S on [0,1] (xi already clamped).  C2: 6x^5-15x^4+10x^3 ; C1: 3x^2-2x^3.  S(0)=0, S(1)=1 exactly in IEEE."""
    if kind == "C2":
        return xi * xi * xi * (xi * (6.0 * xi - 15.0) + 10.0)
    if kind == "C1":
        return xi * xi * (3.0 - 2.0 * xi)
    raise ValueError(kind)


def margin(jnp, prim_h, prim1, ir, ip, eps_rho, eps_p, pb):
    """Spec section 2 margin, adapted to what the hard limiter tests (Step 0): per face SIDE, density and pressure of the
    high-order reconstruction relative to the first-order (upwind cell) value, shifted by the hard thresholds so that
    m < 0  <=>  rho_h < eps_rho  or  p_h + pb < eps_p  (the hard limiter's mask, exactly, up to the tie m = 0)."""
    m_r = (prim_h[ir] - eps_rho) / prim1[ir]
    m_p = (prim_h[ip] + pb - eps_p) / (prim1[ip] + pb)
    return jnp.minimum(m_r, m_p), m_r, m_p


def blend(jnp, prim_h, prim1, limit_ids, ir, ip, eps_rho, eps_p, pb, kind, delta):
    """q_face = theta q_h + (1 - theta) q_1 on the limited variables (rho, p), theta = S(clip(m/delta, 0, 1))."""
    m, m_r, m_p = margin(jnp, prim_h, prim1, ir, ip, eps_rho, eps_p, pb)
    xi = jnp.clip(m / delta, 0.0, 1.0)
    theta = smoothstep(xi, kind)
    new = prim_h.at[limit_ids].set(theta * prim_h[limit_ids] + (1.0 - theta) * prim1[limit_ids])
    return new, theta, m


def install_limiter():
    """Class-level switch on JAX-Fluids' SINGLE-PHASE interpolation limiter (read at trace time)."""
    import jax.numpy as jnp
    from jaxfluids.solvers.positivity.limiter_interpolation import PositivityLimiterInterpolation as PLI
    if getattr(PLI, "_l1_installed", False):
        return PLI
    orig = PLI.limit_interpolation_xi

    def method(self, primitives, primitives_xi_j, j, cell_sizes, axis, apertures=None):
        if MODE["kind"] == "hard" and not MODE["stats"] and not MODE.get("check"):
            return orig(self, primitives, primitives_xi_j, j, cell_sizes, axis, apertures=apertures)
        assert self.equation_type == "SINGLE-PHASE" and not self.equation_information.is_solid_levelset
        assert not self.limit_velocity
        prim1 = self.first_order_stencil.reconstruct_xi(primitives, axis, j, dx=cell_sizes[axis])
        pb = self.material_manager.get_background_pressure()
        ir, ip = self.ids_mass, self.ids_energy
        if MODE["kind"] == "hard":            # stats trace of the hard limiter: same decisions as orig, plus capture
            m, _, _ = margin(jnp, primitives_xi_j, prim1, ir, ip, self.eps.density, self.eps.pressure, pb)
            out = orig(self, primitives, primitives_xi_j, j, cell_sizes, axis, apertures=apertures)
            CAP[(axis, j)] = {"m": m, "theta": jnp.where(m < 0.0, 0.0, 1.0)}
            return out
        new, theta, m = blend(jnp, primitives_xi_j, prim1, self.limit_ids, ir, ip, self.eps.density,
                              self.eps.pressure, pb, MODE["S"], MODE["delta"])
        if MODE["stats"]:
            CAP[(axis, j)] = {"m": m, "theta": theta}
        if MODE.get("check"):              # machine checks: the hard limiter's output on the SAME reconstructed state
            hard = orig(self, primitives, primitives_xi_j, j, cell_sizes, axis, apertures=apertures)[1]
            CAP[(axis, j)] = {"m": m, "theta": theta, "ph": primitives_xi_j, "p1": prim1, "new": new, "hard": hard,
                              "ids": (ir, ip)}
        counter = jnp.sum(jnp.where(theta < 1.0, 1, 0))
        cons = self.equation_manager.get_conservatives_from_primitives(new)
        return cons, new, counter
    PLI.limit_interpolation_xi = method
    PLI._l1_installed = True
    PLI._l1_orig = orig
    return PLI


def set_cpu_policy():
    """Keep the laptop usable: below-normal priority, 10 of the logical cores."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        n = psutil.cpu_count()
        p.cpu_affinity(list(range(max(1, n - 4))))
    except Exception as ex:                       # noqa: BLE001
        log("cpu policy not set: %r" % ex)


def bootstrap(kind, blast, mode_kind="hard", S="C2", delta=0.1, tag="run"):
    """Imports + redirects + CPU patches + limiter switch.  Returns (Z, F, S2, OG, O, GB, E30 or None)."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("E15_GUARD_S", "1e9")
    os.environ.setdefault("E12_GUARD_S", "1e9")
    os.environ.setdefault("E15_JOB_T0", str(time.time()))
    os.environ.setdefault("E12_JOB_T0", str(time.time()))
    MODE.update(kind=mode_kind, S=S, delta=float(delta), stats=False)
    out_dir = os.path.join(RESULTS, "runs", tag)
    os.makedirs(out_dir, exist_ok=True)
    LOGF["path"] = os.path.join(out_dir, "log.txt")
    set_cpu_policy()
    for d in (E27C, E30C) if blast else (E27C,):
        if d not in sys.path:
            sys.path.insert(0, d)
    E30 = None
    if blast:
        import e30_gpu as E30                     # noqa: F401  (sets GATE_RES = E30 OURS; adds the blast case)
    import o2_stall as S2
    import o1_gate as OG
    Z, F, O, GB = S2.Z, S2.F, S2.O, S2.GB
    red = {"RES": out_dir, "ENT": os.path.join(out_dir, "entries"), "STEPS": os.path.join(out_dir, "steps"),
           "SLICES": os.path.join(out_dir, "slices"), "POOL": os.path.join(DATA, "scratch"),
           "CKPT": os.path.join(DATA, "scratch", "ckpt_" + tag), "LOGS": os.path.join(out_dir, "logs"),
           "REFDIR": os.path.join(POOL, "E30", "ref") if blast else os.path.join(POOL, "E26", "ref")}
    for k, v in red.items():
        setattr(Z, k, v)
    Z.bind()
    S2.POOL = os.path.join(POOL, "E27", "O2", "stall")
    S2.RES = out_dir
    S2.ENT = os.path.join(out_dir, "entries")
    for m in (Z, OG, O, S2, OG.A4):
        m.log = log
    if E30 is not None:
        E30.log = log
    Z._imports(False)
    for k, v in red.items():
        setattr(Z, k, v)
    Z.bind()
    Z.log = log
    import jax
    assert jax.devices()[0].platform == "cpu"
    # synchronous CPU dispatch: one computation in flight at a time (peak memory on the 15 GB laptop; numerics unchanged)
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    assert jax.config.read("jax_enable_x64")
    # state registry -> local copies of the ORCD state folders (read-only data)
    import e8_paths as P
    P.E2_ROOT = os.path.join(STATE_ROOT, "cost_step_count_run_stats")
    P.E4_ROOT = os.path.join(STATE_ROOT, "E4_followups")
    # the two L40S timing assertions -> CPU record (timing only; the step does not read them)
    for modname in ("e2_common", "kb_common"):
        mod = sys.modules.get(modname)
        if mod is not None and hasattr(mod, "assert_l40s"):
            mod.assert_l40s = lambda: "cpu (L1 laptop replay)"
    install_limiter()
    return Z, F, S2, OG, O, GB, E30


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()

    def _py(o):
        import numpy as np
        if isinstance(o, dict):
            return {str(k): _py(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_py(v) for v in o]
        if hasattr(o, "shape") and getattr(o, "shape", None) == ():
            return float(o)
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, float) and not math.isfinite(o):
            return str(o)
        return o
    with open(tmp, "w") as fh:
        json.dump(_py(obj), fh, indent=1, default=str)
    os.replace(tmp, path)
