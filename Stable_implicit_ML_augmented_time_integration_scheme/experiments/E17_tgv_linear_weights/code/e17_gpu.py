"""E17 (spec/SPEC.md): Taylor-Green 128^3 with LINEAR reconstruction weights (UPWIND5 = WENO5Base with d = 1/10, 6/10,
3/10) in every f of every method.  Imports jax only inside run_entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python e17_gpu.py --next CASE        first unrecorded entry of the case (no jax)
    python e17_gpu.py --remaining CASE   unfinished entries (no jax; +1 while the plan is not written)
    python e17_gpu.py --entry ID         run one entry (fresh process per entry; skipped if recorded)
    python e17_gpu.py --cases            case ids (no jax)
    python e17_gpu.py --smoke-verdict    pass | fail: ...  (E17_SUB=smoke)
Env: E17_SUB=smoke; E17_JOB_T0 / E15_JOB_T0 / E12_JOB_T0 and the matching *_GUARD_S (set together by the slurm scripts);
E17_RES (override of the results dir, laptop tests only).

Methods (SPEC B4): row 2 adopted = e15_gpu.march15 (E1 stop + ruled fail-safe, flow settings, chord at u_n); row 3 current
best = e12_gpu.march_new arm a (ruled 1e-6 stop); row 4 RK3; row 5 split (tau_CG 1e-10); row 6 references h/4, h/2.
E8/E10/E11/E12/E15 code is imported or copied READ-ONLY; in-memory output paths are redirected to E17.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E17 = os.path.dirname(HERE)
EXP = os.path.dirname(E17)
E15_CODE = os.path.join(EXP, "E15_final_config_validation", "code")
E12_DIR = os.path.join(EXP, "E12_cheap_variant_decisive")
E15_DIR = os.path.join(EXP, "E15_final_config_validation")
if E15_CODE not in sys.path:
    sys.path.insert(0, E15_CODE)
import e15_gpu as Y  # noqa: E402  (pure python at import; imports e12_gpu as Y.X)
X = Y.X

SUB = os.environ.get("E17_SUB", "")
IS_SMOKE = SUB.startswith("smoke")
RES = os.environ.get("E17_RES") or (os.path.join(E17, "results", SUB) if SUB else os.path.join(E17, "results"))
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
SLICES = os.path.join(RES, "slices")
LOGS = os.path.join(E17, "logs")
POOL = "/orcd/pool/005/sanaamz/E17" + ("/" + SUB if SUB else "")
REFDIR = os.path.join(POOL, "ref")
CKPT = os.path.join(POOL, "ckpt")
E12_REFDIR = "/orcd/pool/005/sanaamz/E12/ref"
UPW = "UPWIND5"
TAU_SPLIT = 1e-10
COST_LK = 0.012

LADDER = [2, 5, 10, 20, 30, 40, 50, 60, 70]           # user addition 2026-10-08: 60h, 70h
CASES = {"TGVL_128": {"state": "TGVr", "grid": 128, "kind": "flow", "arm": "a", "ladder": LADDER, "probe": True,
                      "probe_start": 5, "K": 400, "cstep": 10, "split": {"t10": [2, 5, 10, 20]}, "splitfree": ["t10"],
                      "rk3c": True, "lock": [], "e12_case": "TGVr_128"}}
SMOKE = {"TGVL_64": {"state": "TGVr", "grid": 64, "kind": "flow", "arm": "a", "ladder": [5, 10], "probe": True,
                     "probe_start": 5, "K": 20, "cstep": 5, "split": {"t10": [5]}, "splitfree": ["t10"], "rk3c": True,
                     "lock": [], "e12_case": "TGVr_64"}}
PLAN = SMOKE if IS_SMOKE else CASES
PROBE_N = 2 if IS_SMOKE else 20
ARMS = ("a", "cb")
ARM_DESC = {"a": "ADOPTED, linear weights: new scheme (implicit slope, option-B weights, FD slope), exact-L SBDF2 "
                 "predictor tau_P 1e-3, true G, chord frozen at u_n, 6c (kappa') preconditioner, GCRO(10) item 1, tau_in "
                 "3e-3, E1 stop with the ruled floor fail-safe, caps 10/100",
            "cb": "CURRENT BEST, linear weights: identical to the adopted arm but with the fixed ruled 1e-6 stop (E12 "
                  "S0Ruling) instead of E1"}


def mt(M):
    return ("%g" % M).replace(".", "p")


# ------------------------------------------------------------------------------------------------ bookkeeping (no jax)
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress%s.log" % ("_" + SUB if SUB else "")), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def load_row(eid):
    try:
        return json.load(open(epath(eid)))["row"]
    except Exception:
        return None


def plan_path(case):
    return os.path.join(RES, "plan_%s.json" % case)


def get_plan(case):
    try:
        return json.load(open(plan_path(case)))
    except Exception:
        return None


def bind():
    """Point the E15 / E12 module globals at E17 (in memory only; nothing is written into E12/E15)."""
    for k, v in (("RES", RES), ("ENT", ENT), ("STEPS", STEPS), ("SLICES", SLICES), ("LOGS", LOGS), ("POOL", POOL),
                 ("REFDIR", REFDIR), ("CKPT", CKPT)):
        setattr(Y, k, v)
        setattr(X, k, v)
    Y.E15 = E17
    Y.PLAN = PLAN
    X.PLAN = PLAN
    Y.PROBE_N = X.PROBE_N = PROBE_N
    Y.IS_SMOKE = IS_SMOKE
    Y.refs_own = lambda case: True                     # E17 always uses its own linear-weight references
    Y.ARM_DESC.update(ARM_DESC)


bind()


def make_plan(case):
    """After the probe: the ladder + M_obs, checkpoints C, error intervals and RK3 interval ends (SPEC B3)."""
    cs = PLAN[case]
    K = cs["K"]
    r = load_row("PROBE|%s|a" % case)
    if r is None:
        return None
    mobs = r.get("M_obs")
    mobs_in = bool(mobs) and K // mobs >= 2
    Ms_new = sorted(set(cs["ladder"]) | ({mobs} if mobs_in else set()))
    split = {t: sorted(set(v)) for t, v in cs["split"].items()}
    Ms_all = sorted(set(Ms_new) | set().union(*[set(v) for v in split.values()]))
    C = set(range(cs["cstep"], K + 1, cs["cstep"])) | {(K // M) * M for M in Ms_all}
    if mobs_in:
        C |= {j * mobs for j in range(1, K // mobs + 1)}
    C = sorted(C)
    Cset = set(C)
    errj = {str(M): Y.err_js(M, K, Cset) for M in Ms_all}
    W = sorted(set(j * M for M in Ms_all for j in range(1, K // M + 1)) | Cset)
    p = {"case": case, "K": K, "C": C, "M_obs": mobs, "M_obs_in_ladder": mobs_in, "M_run": None, "Ms_new": Ms_new,
         "split": split, "Ms_all": Ms_all, "err_intervals": errj, "W": W,
         "T_M": {str(M): (K // M) * M for M in Ms_all}, "n_intervals": {str(M): K // M for M in Ms_all},
         "end_time_rule": "T_M = floor(K/M) M h_RK3 (largest multiple of dt <= K h_RK3); interval 1 = RK3",
         "written_utc": _now()}
    os.makedirs(RES, exist_ok=True)
    tmp = plan_path(case) + ".tmp.%d" % os.getpid()
    json.dump(p, open(tmp, "w"), indent=1)
    os.replace(tmp, plan_path(case))
    return p


def entries(case):
    cs = PLAN[case]
    E = ["SETUP|%s" % case, "REF4|%s" % case, "REF2|%s" % case, "PROBE|%s|a" % case]
    p = get_plan(case)
    if p is None and done("PROBE|%s|a" % case):
        p = make_plan(case)
    if p is None:
        return E, 1
    for arm in ARMS:
        E += ["NEW|%s|x%s|%s" % (case, mt(M), arm) for M in p["Ms_new"]]
    if cs["rk3c"]:
        E.append("RK3c|%s" % case)
    for t, Ms in p["split"].items():
        E += ["SPLc|%s|x%s|%s" % (case, mt(M), t) for M in Ms]
    for t in cs["splitfree"]:
        E.append("SPLFc|%s|%s" % (case, t))
    return E, 0


def next_entry(case):
    E, _ = entries(case)
    for e in E:
        if not done(e):
            return e
    return ""


def remaining(case):
    E, unresolved = entries(case)
    return sum(0 if done(e) else 1 for e in E) + unresolved


def provenance():
    out = {}
    for f in sorted(os.listdir(HERE)):
        if f.endswith((".py", ".slurm", ".sh")) and not f.startswith("."):
            out[os.path.relpath(os.path.join(HERE, f), EXP)] = hashlib.sha256(
                open(os.path.join(HERE, f), "rb").read()).hexdigest()
    out.update(Y.provenance())
    return out


# ================================================================================================ jax part
LIM = {"calls": [], "label": "outside_step", "pass": 0, "traced": 0}     # ops._f channel (our scheme)
LIMR = []                                                                  # RK3-builder channel: per-step (3,2) arrays
ORIG = {}


def _imports():
    global np, P, C, S6, S8, WK, R, jax, jnp, E, ST
    Y._imports()                                            # E12 + E15 helpers, x64 asserted, E1 rule installed
    P, C, S6, S8, WK, R, jax, jnp, E = Y.P, Y.C, Y.S6, Y.S8, Y.WK, Y.R, Y.jax, Y.jnp, Y.E
    import numpy as np
    import e6_state as ST
    bind()
    Y.redirect()
    assert jax.config.read("jax_enable_x64"), "float64 mandatory"
    assert jnp.zeros(1).dtype == jnp.float64, "float32 default dtype"
    if "State" not in ORIG:
        ORIG["State"] = ST.State
    register_upwind5()
    ST.State = make_linstate(ORIG["State"])                 # every context of this process: linear weights


# ------------------------------------------------------------------------------------------------ UPWIND5 (E11 verbatim)
def make_upwind5(base):
    """Linear-weight WENO5 = 5th-order upwind-biased reconstruction, built on JAX-Fluids' WENO5Base (or a stand-in with
    the same interface for the laptop test).  Same slices / polynomials / _dr as WENO5-Z; weights = _dr exactly."""
    class UPWIND5(base):
        """sum_k d_k p_k with the optimal (linear) weights d = (1/10, 6/10, 3/10): no smoothness indicators."""

        def __init__(self, nh, inactive_axes, offset=0, **kwargs):
            super(UPWIND5, self).__init__(nh=nh, inactive_axes=inactive_axes, offset=offset)
            self.debug = False

        def reconstruct_xi(self, buffer, axis, j, dx=None, **kwargs):
            s1_ = self.s_[j][axis]
            p_0, p_1, p_2 = self.polynomials(buffer[s1_[0]], buffer[s1_[1]], buffer[s1_[2]], buffer[s1_[3]],
                                             buffer[s1_[4]])
            return self._dr[0] * p_0 + self._dr[1] * p_1 + self._dr[2] * p_2
    UPWIND5.__name__ = UPW
    UPWIND5.__qualname__ = UPW
    return UPWIND5


def register_upwind5():
    import jaxfluids.stencils as JS
    import jaxfluids.input.numerical_setup.read_conservatives as RCV
    from jaxfluids.stencils.reconstruction.shock_capturing.weno5_base import WENO5Base
    assert RCV.DICT_SPATIAL_RECONSTRUCTION is JS.DICT_SPATIAL_RECONSTRUCTION, "read_conservatives holds another dict"
    assert UPW not in JS.DICT_SPATIAL_RECONSTRUCTION or JS.DICT_SPATIAL_RECONSTRUCTION[UPW].__name__ == UPW
    if UPW not in JS.DICT_SPATIAL_RECONSTRUCTION:
        JS.DICT_SPATIAL_RECONSTRUCTION[UPW] = make_upwind5(WENO5Base)
    import inspect
    up_file = os.path.join(os.path.dirname(inspect.getfile(JS)), "reconstruction", "upwind", "upwind5.py")
    return {"registry": "jaxfluids.stencils.DICT_SPATIAL_RECONSTRUCTION (same object as read_conservatives')",
            "key": UPW, "class": JS.DICT_SPATIAL_RECONSTRUCTION[UPW].__name__, "base": "WENO5Base (JAX-Fluids)",
            "jaxfluids_upwind5_py_bytes": os.path.getsize(up_file) if os.path.exists(up_file) else None,
            "keys_now": sorted(JS.DICT_SPATIAL_RECONSTRUCTION.keys())}


def make_linstate(orig):
    class LinState(orig):
        """Lane state with godunov.reconstruction_stencil = UPWIND5 (in memory), never the stable WENO tangent; the
        stored-lane-f check asserts that f DIFFERS from the stored WENO-Z f (and records the difference)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.num = copy.deepcopy(self.num)
            gd = self.num["conservatives"]["convective_fluxes"]["godunov"]
            self.recon_original = gd["reconstruction_stencil"]
            gd["reconstruction_stencil"] = UPW

        def residual(self, term_set, stable_tangent):
            return super().residual(term_set, False)

        def check_f_ref(self, fu):
            d = super().check_f_ref(fu)
            self.f_lin_vs_stored_WZ_f = d
            assert d > 1e-8, ("linear-weight f equals the stored WENO-Z lane f", d)
            return 0.0
    LinState.__qualname__ = "LinState"
    return LinState


# ------------------------------------------------------------------------------------------------ counted f
def make_counted(Rr):
    """Copy of e2_wrapper.E2Residual.f (same stage sequence) that ALSO returns JAX-Fluids' positivity counter as
    [interpolation-limited faces, flux-limiter sum (1 - theta)] (None -> 0).  Not jitted (inlined by the callers)."""
    def fc(u):
        nh = Rr.nh
        cons = jnp.pad(u, ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")
        prim = Rr.em.get_primitives_from_conservatives(cons)
        fe, fv = Rr.hm.fill_edge_halos_material, Rr.hm.fill_vertex_halos_material
        prim, cons = Rr.hm.perform_halo_update_material(prim, Rr.t, fe, fv, cons, ml_setup=Rr.ml_setup)
        T = None
        if Rr.is_T:
            T = Rr.mm.get_temperature(prim)
            T = Rr.hm.perform_outer_halo_update_temperature(T, Rr.t, fe, fv)
        rhs, pc, _ = Rr.ss.compute_rhs(cons, prim, T, Rr.t, Rr.dt, forcing_buffers=Rr.forcing_buffers,
                                       ml_setup=Rr.ml_setup)
        out = rhs.euler_buffers.conservatives
        if out.shape == Rr.padded_shape:
            out = Rr.interior(out)
        z = jnp.zeros((), dtype=out.dtype)
        ci = z if pc.interpolation_limiter is None else jnp.asarray(pc.interpolation_limiter, dtype=out.dtype)
        cf = z if pc.flux_limiter is None else jnp.asarray(pc.flux_limiter, dtype=out.dtype)
        return out, jnp.stack([ci, cf])
    return fc


CNTX = {"fC": 0}


def install_counters(cx):
    """One counted f for every method (SPEC B2).  cx.FC = jitted counted f; cx.ops._f -> wrapper (device-side
    accumulation, purpose / pass tags); counted RK3 builders; uncounted ops.RC.f disabled."""
    fc = make_counted(cx.ops.RC)
    cx.fc_raw = fc
    cx.FC = jax.jit(fc)

    def fcount(u):
        out, c = cx.FC(u)
        if isinstance(c, jax.core.Tracer):
            LIM["traced"] += 1
        else:
            LIM["calls"].append((LIM["label"], LIM["pass"], c))
        return out
    cx.ops._f = fcount

    def fT(x):                                                       # trace-time count of f invocations
        CNTX["fC"] += 1
        return fc(x)
    cx.fT = fT

    def rk3c(u, dt):
        k0, c0 = fT(u)
        u1 = u + dt * k0
        k1, c1 = fT(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k1)
        k2, c2 = fT(u2)
        return u / 3.0 + (2.0 / 3.0) * (u2 + dt * k2), jnp.stack([c0, c1, c2])
    cx.rk3c_py = rk3c
    cx.RK3C = jax.jit(rk3c)
    fG = cx.ops.RG.f

    def rk3fc(u, dt):                                                # split flow step: RK3 on f - f_heat
        k0, c0 = fT(u)
        u1 = u + dt * (k0 - fG(u))
        k1, c1 = fT(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * (k1 - fG(u1)))
        k2, c2 = fT(u2)
        return u / 3.0 + (2.0 / 3.0) * (u2 + dt * (k2 - fG(u2))), jnp.stack([c0, c1, c2])
    cx.rk3fc_py = rk3fc
    cx.RK3FC = jax.jit(rk3fc)

    def rk3_wrapped(u, dt):
        un, c = cx.RK3C(u, dt)
        LIMR.append(c)
        return un
    cx.rk3 = rk3_wrapped                                             # cx.march_rk3 -> counted
    # start interval of the new-scheme marches (e12 march_new / e15 march15 call X.build_rk3(*X.counted_rhs(cx)))
    if "build_rk3" not in ORIG:
        ORIG["build_rk3"], ORIG["per_call_counts"] = X.build_rk3, X.per_call_counts

    def build_rk3_counted(fC_, fG_):
        def w(u, dt):
            un, c = cx.RK3C(u, dt)
            LIMR.append(c)
            return un
        return w
    X.build_rk3 = build_rk3_counted

    def per_call_counts(fn, *args):                                  # warm-up call (its limiter record is dropped:
        n0 = len(LIMR)                                               # not a march step) + f invocations per RK3 step
        out = fn(*args)                                              # traced on a fresh closure of the same step
        S6.sync(out)
        del LIMR[n0:]
        return {"fC": traced_count(jax.jit(lambda u, dt: cx.rk3c_py(u, dt)), args[0], args[1]), "fG": 0}, out
    X.per_call_counts = per_call_counts
    # purpose / pass tags inside StepR (in memory)
    if "fcat" not in ORIG:
        ORIG["fcat"], ORIG["fdiag"], ORIG["run"], ORIG["geval_diag"] = (R.StepR.fcat, R.StepR.fdiag, R.StepR.run,
                                                                       R.StepR.geval_diag)
        ORIG["GCRO"], ORIG["step_record"] = R.GCRO, X.step_record

    def fcat(self, u, cat):
        old = LIM["label"]
        LIM["label"] = cat
        try:
            return ORIG["fcat"](self, u, cat)
        finally:
            LIM["label"] = old

    def fdiag(self, u):
        old = LIM["label"]
        LIM["label"] = "diag"
        try:
            return ORIG["fdiag"](self, u)
        finally:
            LIM["label"] = old

    def run(self, mem=None):
        i0 = len(LIM["calls"])
        LIM["pass"], LIM["label"] = 0, "step_other"
        try:
            return ORIG["run"](self, mem)
        finally:
            self._lim_slice = (i0, len(LIM["calls"]))
            LIM["label"], LIM["pass"] = "outside_step", 0

    def geval_diag(self, *a, **k):
        t1 = time.perf_counter()
        out = ORIG["geval_diag"](self, *a, **k)
        S8._sync_tree(out[0])
        self._t_diag17 = getattr(self, "_t_diag17", 0.0) + time.perf_counter() - t1
        return out
    R.StepR.fcat, R.StepR.fdiag, R.StepR.run, R.StepR.geval_diag = fcat, fdiag, run, geval_diag
    base = ORIG["GCRO"]

    class GCROPass(base):
        def solve(self, b, kept):
            LIM["pass"] += 1
            return base.solve(self, b, kept)
    R.GCRO = GCROPass

    def step_record(j, M, info, st, cap, wall, armname):
        rec = ORIG["step_record"](j, M, info, st, cap, wall, armname)
        if getattr(st, "_e1_d", None) is None:                       # E12 class (current best): diagnostics out of
            td = getattr(st, "_t_diag17", 0.0)                       # the wall, as E15 does for the adopted arm
            rec["wall_raw_s"], rec["t_diag_s"], rec["wall_s"] = wall, td, wall - td
        i0, i1 = getattr(st, "_lim_slice", (0, 0))
        rec["limiter"] = lim_calls_summary(LIM["calls"][i0:i1])
        rec["limiter"]["n_f_plus_diag_in_record"] = int(info["n_f"]) + int(info.get("n_f_diag") or 0)
        return rec
    X.step_record = step_record
    RC = cx.ops.RC

    def _forbidden(*a, **k):
        raise RuntimeError("E17: the uncounted ops.RC.f was called (every method must use the counted f_lin)")
    RC.f_uncounted = RC.f
    RC.f = _forbidden


def lim_calls_summary(calls):
    """Per-step limiter record of the ops._f channel: totals, per purpose, per pass, the calls with an activation."""
    out = {"n_calls": len(calls), "interp_faces": 0.0, "flux_sum": 0.0, "calls_with_activation": 0, "per_label": {},
           "per_pass": {}, "active_calls": []}
    if not calls:
        return out
    arr = np.asarray(jnp.stack([c for _, _, c in calls]))
    out["interp_faces"] = float(arr[:, 0].sum())
    out["flux_sum"] = float(arr[:, 1].sum())
    act = arr.sum(axis=1) > 0
    out["calls_with_activation"] = int(act.sum())
    for (lab, ps, _), a in zip(calls, arr):
        d = out["per_label"].setdefault(lab, [0, 0.0, 0.0])
        d[0] += 1
        d[1] += float(a[0])
        d[2] += float(a[1])
        q = out["per_pass"].setdefault(str(ps), [0, 0.0, 0.0])
        q[0] += 1
        q[1] += float(a[0])
        q[2] += float(a[1])
    out["active_calls"] = [[lab, ps, float(a[0]), float(a[1])] for (lab, ps, _), a, z in zip(calls, arr, act) if z][:200]
    return out


class LimAcc:
    """Running limiter summary of an RK3-type channel (per step = sum over its 3 stages); resumable via dict()."""

    def __init__(self, d=None):
        d = d or {}
        self.n = int(d.get("steps", 0))
        self.ti, self.tf = float(d.get("interp_faces", 0.0)), float(d.get("flux_sum", 0.0))
        self.mi, self.mf = float(d.get("max_step_interp", 0.0)), float(d.get("max_step_flux", 0.0))
        self.sa, self.ga = int(d.get("steps_with_activation", 0)), int(d.get("stages_with_activation", 0))

    def add(self, cs):
        """cs: list of (3,2) device arrays (one per step).  Returns this batch's (interp, flux) sums."""
        if not cs:
            return 0.0, 0.0
        a = np.asarray(jnp.stack(cs))                                   # (n, 3, 2)
        st = a.sum(axis=1)
        self.n += a.shape[0]
        bi, bf = float(st[:, 0].sum()), float(st[:, 1].sum())
        self.ti += bi
        self.tf += bf
        self.mi = max(self.mi, float(st[:, 0].max()))
        self.mf = max(self.mf, float(st[:, 1].max()))
        self.sa += int((st.sum(axis=1) > 0).sum())
        self.ga += int((a.sum(axis=2) > 0).sum())
        return bi, bf

    def dict(self):
        return {"steps": self.n, "interp_faces": self.ti, "flux_sum": self.tf, "max_step_interp": self.mi,
                "max_step_flux": self.mf, "steps_with_activation": self.sa, "stages_with_activation": self.ga}


def drain():
    cs = list(LIMR)
    del LIMR[:]
    return cs


# ------------------------------------------------------------------------------------------------ context
def make_ctx(case):
    cs = PLAN[case]
    cx = WK.Ctx(cs["state"], cs["grid"])
    RC = cx.ops.RC
    import jaxfluids.stencils as JS
    from e2_wrapper import positivity_readback
    parsed = RC.im.numerical_setup.conservatives.convective_fluxes.godunov.reconstruction_stencil
    live = RC.ss.convective_flux_solver.reconstruction_stencil
    info = {"state_class": type(cx.S).__qualname__, "setup_original": getattr(cx.S, "recon_original", None),
            "registry_key": UPW, "parsed_setup_class": getattr(parsed, "__qualname__", str(parsed)),
            "parsed_is_registered_class": parsed is JS.DICT_SPATIAL_RECONSTRUCTION[UPW],
            "live_class": type(live).__qualname__,
            "live_is_registered_class": type(live) is JS.DICT_SPATIAL_RECONSTRUCTION[UPW],
            "live_dr": [float(x) for x in live._dr], "jvp_rule": cx.ops.jvp_rule, "lane_limiters": cx.S.lane_limiters,
            "positivity_readback": positivity_readback(RC),
            "f_lin_vs_stored_WZ_f_rel_l2": getattr(cx.S, "f_lin_vs_stored_WZ_f", None)}
    assert type(cx.S).__qualname__ == "LinState", info
    assert info["parsed_is_registered_class"] and info["live_is_registered_class"], info
    assert info["live_dr"] == [0.1, 0.6, 0.3], info
    assert info["setup_original"] == "WENO5-Z", info
    cx.recon_info = info
    install_counters(cx)
    X.CX = cx
    return cx


# ------------------------------------------------------------------------------------------------ SETUP (sanity)
def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / max(np.linalg.norm(np.asarray(b)), 1e-300))


def recon_tests(rs, shape, key, coeffs=True):
    """Additivity / homogeneity of reconstruct_xi alone on random buffers; impulse response vs (2,-13,47,27,-3)/60."""
    k1, k2 = jax.random.split(key)
    a = jax.random.uniform(k1, shape, dtype=jnp.float64, minval=0.5, maxval=1.5)
    b = jax.random.uniform(k2, shape, dtype=jnp.float64, minval=0.5, maxval=1.5)
    al = 0.3721
    out = {}
    for axis in range(3):
        for j in (0, 1):
            f = jax.jit(lambda x, ax=axis, jj=j: rs.reconstruct_xi(x, ax, jj))
            ra, rb, rab, raa = f(a), f(b), f(a + b), f(al * a)
            sc = float(jnp.max(jnp.abs(ra) + jnp.abs(rb)))
            out["axis%d_j%d" % (axis, j)] = {
                "additivity_max_abs_over_max_scale": float(jnp.max(jnp.abs(rab - ra - rb))) / sc,
                "homogeneity_max_abs_over_max_scale": float(jnp.max(jnp.abs(raa - al * ra))) / float(jnp.max(jnp.abs(al * ra)))}
    if coeffs:
        z = np.zeros(shape)
        c = tuple(s // 2 for s in shape[1:])
        z[(0,) + c] = 1.0
        resp = {}
        for j in (0, 1):
            r = np.asarray(jax.jit(lambda x, jj=j: rs.reconstruct_xi(x, 0, jj))(jnp.asarray(z)))
            nz = np.sort(r[np.abs(r) > 1e-300].ravel())
            ref = np.sort(np.array([2.0, -13.0, 47.0, 27.0, -3.0]) / 60.0)
            resp["j%d" % j] = {"nonzero_weights": [float(x) for x in nz],
                               "max_abs_diff_vs_classical": float(np.max(np.abs(nz - ref))) if nz.size == 5 else None}
        out["impulse_response_axis0"] = resp
    return out


def counts_along_refs(fcj, case12, names):
    out, tot_i, tot_f, nact = {}, 0.0, 0.0, 0
    for c in names:
        p = os.path.join(E12_REFDIR, case12, "h4_%06d.npy" % c)
        if not os.path.exists(p):
            continue
        a = np.load(p)
        assert a.dtype == np.float64
        _, cc = fcj(jnp.asarray(a))
        v = [float(x) for x in np.asarray(cc)]
        out[str(c)] = v
        tot_i += v[0]
        tot_f += v[1]
        nact += int(v[0] + v[1] > 0)
    return {"per_checkpoint": out, "n_states": len(out), "interp_faces_total": tot_i, "flux_sum_total": tot_f,
            "states_with_activation": nact}


def run_setup(cx, case):
    cs = PLAN[case]
    info = {"status": "ok", "recon": dict(cx.recon_info), "checks": {}}
    u = cx.S.u
    RC = cx.ops.RC
    allow = (cs["state"], cs["grid"]) == ("TGVr", 128) and P.tgv128_verified() is True
    Sw = ORIG["State"](cs["state"], cs["grid"], allow_unverified=allow)          # stock lane state: WENO5-Z
    Rw = Sw.residual("C", False)
    fwj = jax.jit(Rw.f)
    fz = S6.sync(fwj(u))
    fl = S6.sync(jax.jit(RC.f_uncounted)(u))
    fref = np.load(Sw.files["f_ref"])
    flc, c0 = cx.FC(u)
    nrm = lambda x: float(np.linalg.norm(np.asarray(x)))
    info["checks"]["f_WZ_vs_stored_lane_f_rel_l2"] = rel(fz, fref)
    info["checks"]["f_lin_vs_f_WZ_rel_l2"] = rel(fl, fz)
    info["checks"]["f_lin_vs_f_WZ_rel_l2_per_field"] = [nrm(np.asarray(fl)[i] - np.asarray(fz)[i]) /
                                                        max(nrm(np.asarray(fz)[i]), 1e-300) for i in range(5)]
    info["checks"]["counted_vs_uncounted_f_lin_rel_l2"] = rel(flc, fl)
    info["checks"]["counted_vs_uncounted_bitwise"] = bool(np.asarray(flc).tobytes() == np.asarray(fl).tobytes())
    info["checks"]["ops_f_vs_FC_bitwise"] = bool(np.asarray(cx.ops._f(u)).tobytes() == np.asarray(flc).tobytes())
    del LIM["calls"][:]
    # reconstruction alone
    rs = RC.ss.convective_flux_solver.reconstruction_stencil
    rz = Rw.ss.convective_flux_solver.reconstruction_stencil
    shape = tuple(RC.padded_shape)
    info["checks"]["recon_linear_weights"] = recon_tests(rs, shape, jax.random.PRNGKey(17))
    info["checks"]["recon_WENO5Z_contrast"] = recon_tests(rz, shape, jax.random.PRNGKey(17), coeffs=False)
    lin = info["checks"]["recon_linear_weights"]
    add_max = max(v["additivity_max_abs_over_max_scale"] for k, v in lin.items() if k.startswith("axis"))
    hom_max = max(v["homogeneity_max_abs_over_max_scale"] for k, v in lin.items() if k.startswith("axis"))
    imp = [v["max_abs_diff_vs_classical"] for v in lin["impulse_response_axis0"].values()]
    zadd = max(v["additivity_max_abs_over_max_scale"] for k, v in info["checks"]["recon_WENO5Z_contrast"].items())
    # code path: one f for every method
    u1a = S6.sync(cx.march_rk3(u, 1, cx.S.h_rk3))
    u1b = S6.sync(X.build_rk3(None, None)(u, cx.S.h_rk3))
    drain()
    try:
        RC.f(u)
        forbidden_ok = False
    except RuntimeError:
        forbidden_ok = True
    info["checks"]["code_path"] = {
        "our_scheme_f": "cx.ops._f -> jitted counted f_lin (StepR f, FD products, true G, diagnostics, history)",
        "rk3_ref_split_start": "jitted counted RK3 / split flow step built on the same f_lin",
        "rk3_builders_bitwise_equal": bool(np.asarray(u1a).tobytes() == np.asarray(u1b).tobytes()),
        "uncounted_RC_f_disabled": forbidden_ok}
    # limiter counts
    info["checks"]["limiter_counts_at_u0_lin"] = [float(x) for x in np.asarray(c0)]
    e12p = os.path.join(E12_DIR, "results", "plan_%s.json" % cs["e12_case"])
    try:
        C12 = sorted(int(c) for c in json.load(open(e12p))["C"])
    except Exception:
        C12 = []
    fzc = jax.jit(make_counted(Rw))
    info["checks"]["limiter_counts_WZ_along_E12_h4_refs"] = counts_along_refs(fzc, cs["e12_case"], C12)
    info["checks"]["limiter_counts_lin_along_E12_h4_refs"] = counts_along_refs(cx.FC, cs["e12_case"], C12)
    # unit costs: raw vs counted f (overhead of returning the counter)
    def tm(fn, n=10):
        S6.sync(fn(u) if not isinstance(fn(u), tuple) else fn(u)[0])
        t1 = time.perf_counter()
        for _ in range(n):
            o = fn(u)
            o = o[0] if isinstance(o, tuple) else o
        S6.sync(o)
        return (time.perf_counter() - t1) / n * 1e3
    info["checks"]["t_f_uncounted_ms"] = tm(jax.jit(RC.f_uncounted))
    info["checks"]["t_f_counted_ms"] = tm(cx.FC)
    info["checks"]["t_f_WZ_ms"] = tm(fwj)
    info["t_f_ms"], info["unit"] = cx.t_f, cx.unit
    v = {"f_differs": info["checks"]["f_lin_vs_f_WZ_rel_l2"] > 1e-8,
         "WZ_residual_is_lane": info["checks"]["f_WZ_vs_stored_lane_f_rel_l2"] <= 1e-12,
         "additivity_le_1e-14": add_max <= 1e-14, "homogeneity_le_1e-14": hom_max <= 1e-14,
         "impulse_equals_classical_le_1e-14": all(x is not None and x <= 1e-14 for x in imp),
         "WENO5Z_not_additive_contrast": zadd > 1e-6,
         "counted_vs_uncounted_le_1e-14": info["checks"]["counted_vs_uncounted_f_lin_rel_l2"] <= 1e-14,
         "ops_f_is_FC": info["checks"]["ops_f_vs_FC_bitwise"],
         "rk3_builders_bitwise_equal": info["checks"]["code_path"]["rk3_builders_bitwise_equal"],
         "uncounted_RC_f_disabled": forbidden_ok}
    info["verdicts"] = v
    info["additivity_max"], info["homogeneity_max"], info["WENO5Z_additivity_max"] = add_max, hom_max, zadd
    if not all(v.values()):
        info["status"] = "fail:" + ",".join(k for k, ok in v.items() if not ok)
    del Rw, Sw
    gc.collect()
    return info


# ------------------------------------------------------------------------------------------------ references (row 6)
def run_ref(cx, case, tag):
    p = get_plan(case)
    h, K = cx.S.h_rk3, p["K"]
    nsub = {"h4": 4, "h2": 2}[tag]
    eid = "REF%s|%s" % (tag[1], case)
    u0 = cx.S.u
    assert u0.dtype == jnp.float64
    arrs, meta = Y.ck_load(eid)
    if arrs is not None:
        u, prev, rows, acc = jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], LimAcc(meta.get("lim"))
    else:
        u, prev, rows, acc = u0, 0, [], LimAcc()
    S6.sync(cx.rk3(u0, h / nsub))                                   # warm-up (compilation), discarded
    drain()
    for c in p["C"]:
        if c <= prev:
            continue
        if Y.guard_hit():
            Y.ck_save(eid, {"u": u}, {"prev": prev, "rows": WK._py(rows), "lim": acc.dict()})
            return None
        t1 = time.perf_counter()
        u = cx.march_rk3(u, (c - prev) * nsub, h / nsub)
        r = {"c": c, "wall_s": time.perf_counter() - t1, "finite": Y.finite(u)}
        bi, bf = acc.add(drain())
        r["limiter_interval"] = [bi, bf]
        if r["finite"]:
            Y.save_ref(case, tag, c, u)
            if tag == "h2":
                u4 = jnp.asarray(np.load(os.path.join(REFDIR, case, "h4_%06d.npy" % c)))
                r["d1"] = S6.Norm(u4)(u - u4)
                del u4
            else:
                r["phys"] = Y.phys3(u)
            if c == K:
                Y.save_slice("REF%s|%s" % (tag[1], case), u, cx.gas, c)
        rows.append(r)
        prev = c
        if not r["finite"]:
            return {"status": "nonfinite", "case": case, "tag": tag, "rows": rows, "limiter": acc.dict()}
    return {"status": "ok", "case": case, "tag": tag, "h_rk3": h, "dt": h / nsub, "n_steps": K * nsub, "t0": cx.S.t,
            "K": K, "T_end": cx.S.t + K * h, "dx": [float(x) for x in cx.ops.sc.dx], "rows": rows,
            "limiter": acc.dict(), "t_f_ms": cx.t_f, "unit": cx.unit,
            "method": "SSP-RK3 at h_RK3/%d with the counted linear-weight f" % nsub}


# ------------------------------------------------------------------------------------------------ RK3 (row 4)
def verify_counts(cx, step, dt):
    """Run-time check of f invocations per counted RK3-type step: the same step built with jax.debug.callback in f."""
    hits = {"n": 0}
    fc = cx.fc_raw
    fG = cx.ops.RG.f

    def cb(_):
        hits["n"] += 1

    def fD(x):
        jax.debug.callback(cb, x[0, 0, 0, 0])
        return fc(x)
    if step == "rk3":
        def fn(u, dt):
            k0, _ = fD(u)
            u1 = u + dt * k0
            k1, _ = fD(u1)
            u2 = 0.75 * u + 0.25 * (u1 + dt * k1)
            k2, _ = fD(u2)
            return u / 3.0 + (2.0 / 3.0) * (u2 + dt * k2)
    else:
        def fn(u, dt):
            k0, _ = fD(u)
            u1 = u + dt * (k0 - fG(u))
            k1, _ = fD(u1)
            u2 = 0.75 * u + 0.25 * (u1 + dt * (k1 - fG(u1)))
            k2, _ = fD(u2)
            return u / 3.0 + (2.0 / 3.0) * (u2 + dt * (k2 - fG(u2)))
    j = jax.jit(fn)
    u = cx.S.u
    for _ in range(2):
        u = j(u, dt)
    S6.sync(u)
    jax.effects_barrier()
    return hits["n"] / 2.0


def traced_count(fn, u, dt):
    a = CNTX["fC"]
    out = fn(u, dt)
    S6.sync(out[0])
    return CNTX["fC"] - a


def run_rk3c(cx, case):
    p = get_plan(case)
    h, K, u0 = cx.S.h_rk3, p["K"], cx.S.u
    Cset = set(p["C"])
    r2 = Y.d1_rows(case)
    eid = "RK3c|%s" % case
    nf = traced_count(jax.jit(lambda u, dt: cx.rk3c_py(u, dt)), u0, h)  # trace count (fresh closure, same step)
    S6.sync(cx.RK3C(u0, h)[0])
    S6.sync(cx.RK3C(u0, h)[0])                                        # warm-ups, discarded
    nrun = verify_counts(cx, "rk3", h)
    arrs, meta = Y.ck_load(eid)
    if arrs is not None:
        u, prev, rows, ncall, cum, acc = (jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], int(meta["ncall"]),
                                          float(meta["cum"]), LimAcc(meta.get("lim")))
    else:
        u, prev, rows, ncall, cum, acc = u0, 0, [], 0, 0.0, LimAcc()
    status = "ok"
    for c in p["W"]:
        if c <= prev:
            continue
        if Y.guard_hit():
            Y.ck_save(eid, {"u": u}, {"prev": prev, "rows": WK._py(rows), "ncall": ncall, "cum": cum, "lim": acc.dict()})
            return None
        n = c - prev
        cs_ = []
        t1 = time.perf_counter()
        for _ in range(n):
            u, cc = cx.RK3C(u, h)
            cs_.append(cc)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        ncall += n
        cum += w
        bi, bf = acc.add(cs_)
        fin = Y.finite(u)
        r = {"c": c, "n_steps": n, "wall_s": w, "wall_cum_s": cum, "rk3_calls_cum": ncall, "f_calls_cum": ncall * nf,
             "finite": fin, "limiter_interval": [bi, bf], "limiter_cum": acc.dict()}
        if fin and c in Cset:
            u4 = Y.load_ref(case, "h4", c, u.shape)
            u2 = Y.load_ref(case, "h2", c, u.shape)
            nrm = S6.Norm(u4)
            r["err"] = nrm(u - u4)
            d2 = nrm(u - u2)
            d1 = r2.get(c, {}).get("d1")
            r["d2"], r["d1"] = d2, d1
            pp = math.log2(d2 / d1) if (d1 and d2 and d1 > 0 and d2 > 0) else None
            r["p_obs"] = pp
            if pp is not None and pp > 0.3:
                r["ref_err_est"], r["ref_err_rule"] = d1 / (2.0 ** pp - 1.0), "d1/(2^p - 1)"
            else:
                r["ref_err_est"], r["ref_err_rule"] = d1, "d1 (p <= 0.3 or undefined: conservative)"
            r["phys"] = Y.phys3(u)
            del u4, u2
            if c == K:
                Y.save_slice("RK3|%s" % case, u, cx.gas, c)
        rows.append(r)
        prev = c
        if not fin:
            status = "nonfinite"
            break
    wps = cum / max(ncall, 1)
    return {"status": status, "case": case, "h_rk3": h, "K": K, "dx": [float(x) for x in cx.ops.sc.dx], "t0": cx.S.t,
            "rows": rows, "t_f_ms": cx.t_f, "unit": cx.unit, "f_calls_per_rk3_step_traced": nf,
            "f_calls_per_rk3_step_runtime": nrun, "wall_per_rk3_step_s": wps,
            "wall_per_rk3_step_over_t_f": wps * 1e3 / cx.t_f, "limiter": acc.dict(), "resumed": arrs is not None}


# ------------------------------------------------------------------------------------------------ split (row 5)
SPC = {"cond": 0, "dt_ac": 0, "rk3f": 0}


def split_tools(cx, tau, acc_list):
    """E15 split_tools (E8 run_SPLIT blocks: cond, dt_ac verbatim) with the counted flow step."""
    ops = cx.ops
    g, R_ = cx.gas
    gs = 1.0 - 1.0 / math.sqrt(2.0)
    dxm = min(ops.sc.dx)
    cg_its = []

    def rk3f(u, dt):
        un, c = cx.RK3FC(u, dt)
        acc_list.append(c)
        return un

    def cond(u, hc):
        erp = C.EnergyRow(ops, u, "picard")
        if "kern_picard" not in S6._KERN:
            S6._KERN["kern_picard"] = C.Kernels(erp)
        kp = S6._KERN["kern_picard"]
        cc = jnp.asarray([1.0, -gs])
        dS = jnp.asarray(C.jacobi_diag(erp, np.asarray([1.0, -gs]), hc))
        ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]
        en = u[4] - ke
        y1, i1, _ = kp.cg(erp.params, cc, hc, en, jnp.zeros_like(en), jnp.asarray(tau), jnp.asarray(C.INNER_MAXIT),
                          dS, jnp.asarray(True))
        e1 = erp.D * y1
        y2, i2, _ = kp.cg(erp.params, cc, hc, en + ((1.0 - gs) / gs) * (e1 - en), jnp.zeros_like(en), jnp.asarray(tau),
                          jnp.asarray(C.INNER_MAXIT), dS, jnp.asarray(True))
        cg_its.extend([int(i1), int(i2)])
        SPC["cond"] += 1
        return u.at[4].set(erp.D * y2 + ke)

    def dt_ac(u):
        SPC["dt_ac"] += 1
        rho, vel, p_, _ = WK._prims(u, g, R_)
        cmax = float(jnp.max(jnp.sqrt(g * p_ / rho) + jnp.max(jnp.abs(vel), axis=0)))
        return 0.9 * dxm / cmax
    return rk3f, cond, dt_ac, cg_its


def split_substep(rk3f, cond, u, dt):
    u = cond(u, 0.5 * dt)
    SPC["rk3f"] += 1
    u = rk3f(u, dt)
    return S6.sync(cond(u, 0.5 * dt))


SPLIT_PER = {}


def split_warm(cx, rk3f, cond, dt_ac, u0, h, acc_list):
    nf = traced_count(jax.jit(lambda u, dt: cx.rk3fc_py(u, dt)), u0, 0.1 * h)
    split_substep(rk3f, cond, u0, 0.1 * h)
    dt_ac(u0)
    nrun = verify_counts(cx, "rk3f", 0.1 * h)
    SPLIT_PER.update(per={"fC": nf, "fG": 3}, ver={"fC": nrun, "fG": 3.0}, tfG_over_tf=cx.unit["t_fG_ms"] / cx.t_f)
    for k in SPC:
        SPC[k] = 0
    del acc_list[:]


def split_fcount(nsub, cg_list):
    per = SPLIT_PER["per"]
    return nsub * per["fC"] + nsub * per["fG"] * SPLIT_PER["tfG_over_tf"] + COST_LK * sum(i + 1 for i in cg_list)


def split_counts(nsub, cg_list):
    per = SPLIT_PER["per"]
    return {"f_calls": nsub * per["fC"], "fheat_calls": nsub * per["fG"], "cg_solves": len(cg_list),
            "cg_its": sum(cg_list), "Lk_apps": sum(i + 1 for i in cg_list)}


SPLIT_METHOD = ("Strang: conduction dt/2 (SDIRK2 L-stable, gamma = 1 - 1/sqrt2, energy row, rho and m frozen, kappa "
                "frozen at the substep start, Jacobi-CG to tau_CG = %g per stage) - RK3 on f - f_heat - conduction dt/2"
                % TAU_SPLIT)


def run_split(cx, case, M, tt):
    p = get_plan(case)
    h, u0, K = cx.S.h_rk3, cx.S.u, p["K"]
    errj = set(p["err_intervals"][str(M)])
    accl = []
    rk3f, cond, dt_ac, cg_its = split_tools(cx, TAU_SPLIT, accl)
    T_int = M * h
    d0 = dt_ac(u0)
    if T_int > d0:
        return {"status": "not_run:ladder_step_exceeds_split_max", "case": case, "M": M, "dt": T_int,
                "tau_cg": TAU_SPLIT, "dt_max_at_t0": d0, "dt_max_at_t0_over_h": d0 / h, "t_f_ms": cx.t_f}
    split_warm(cx, rk3f, cond, dt_ac, u0, h, accl)
    cg_its.clear()
    eid = "SPLc|%s|x%s|%s" % (case, mt(M), tt)
    arrs, meta = Y.ck_load(eid)
    if arrs is not None:
        u, j0, rows, acc = jnp.asarray(arrs["u"]), int(meta["next_j"]), meta["rows"], LimAcc(meta.get("lim"))
    else:
        u, j0, rows, acc = u0, 1, [], LimAcc()
    status = "ok"
    for j in range(j0, K // M + 1):
        if Y.guard_hit():
            Y.ck_save(eid, {"u": u}, {"next_j": j, "rows": WK._py(rows), "lim": acc.dict()})
            return None
        i0 = len(cg_its)
        spc0 = dict(SPC)
        t1 = time.perf_counter()
        dmax0 = dt_ac(u)
        x = T_int / dmax0
        n = max(1, int(math.ceil(x - 1e-12)))
        n0, nsub, t_done, regrid = n, 0, 0.0, 0
        while nsub < n:
            dmax = dmax0 if nsub == 0 else dt_ac(u)
            sub = (T_int - t_done) / (n - nsub)
            if sub > dmax * (1.0 + 1e-12):
                n = nsub + int(math.ceil((T_int - t_done) / dmax - 1e-12))
                sub = (T_int - t_done) / (n - nsub)
                regrid += 1
            u = split_substep(rk3f, cond, u, sub)
            t_done += sub
            nsub += 1
            if not Y.finite(u):
                break
        wall = time.perf_counter() - t1
        bi, bf = acc.add(list(accl))
        del accl[:]
        c = j * M
        r = {"j": j, "c": c, "x": x, "n_substeps": nsub, "n_substeps_planned": n0, "regrid": regrid, "wall_s": wall,
             "cg_its": cg_its[i0:], "fcount": split_fcount(nsub, cg_its[i0:]), "finite": Y.finite(u),
             "limiter_interval": [bi, bf],
             "counts": dict(split_counts(nsub, cg_its[i0:]), dt_computations=SPC["dt_ac"] - spc0["dt_ac"],
                            conduction_half_steps=SPC["cond"] - spc0["cond"], flow_steps=SPC["rk3f"] - spc0["rk3f"])}
        if r["finite"] and j in errj:
            uref = Y.load_ref(case, "h4", c, u.shape)
            r["err"] = S6.Norm(uref)(u - uref)
            r["phys"] = Y.phys3(u)
            del uref
        rows.append(r)
        if not r["finite"]:
            status = "nonfinite"
            break
        if c == (K // M) * M:
            Y.save_slice(eid, u, cx.gas, c)
    return {"status": status, "case": case, "M": M, "dt": T_int, "h_rk3": h, "tau_cg": TAU_SPLIT, "t0": cx.S.t,
            "dx": [float(x) for x in cx.ops.sc.dx], "dt_max_at_t0_over_h": d0 / h,
            "per_flow_step_traced": SPLIT_PER.get("per"), "per_flow_step_runtime": SPLIT_PER.get("ver"),
            "t_fheat_over_t_f_measured": SPLIT_PER.get("tfG_over_tf"), "rows": rows,
            "any_x_above_1": any(r["x"] > 1 + 1e-12 for r in rows), "t_f_ms": cx.t_f, "unit": cx.unit,
            "limiter": acc.dict(), "resumed": arrs is not None, "method": SPLIT_METHOD}


def run_splitfree(cx, case, tt):
    p = get_plan(case)
    h, u0, K = cx.S.h_rk3, cx.S.u, p["K"]
    accl = []
    rk3f, cond, dt_ac, cg_its = split_tools(cx, TAU_SPLIT, accl)
    split_warm(cx, rk3f, cond, dt_ac, u0, h, accl)
    cg_its.clear()
    acc = LimAcc()
    T = K * h
    cset = {c: c * h for c in p["C"]}
    u, t, n, rows, status, wall, hits = u0, 0.0, 0, [], "ok", 0.0, []
    while t < T * (1 - 1e-14):
        if Y.guard_hit():
            return None
        i0 = len(cg_its)
        t1 = time.perf_counter()
        dmax = dt_ac(u)
        dt = min(dmax, T - t)
        u = split_substep(rk3f, cond, u, dt)
        w = time.perf_counter() - t1
        wall += w
        t += dt
        n += 1
        bi, bf = acc.add(list(accl))
        del accl[:]
        r = {"n": n, "t_over_h": t / h, "dt_over_h": dt / h, "dt_max_over_h": dmax / h, "wall_s": w,
             "fcount": split_fcount(1, cg_its[i0:]), "counts": split_counts(1, cg_its[i0:]), "finite": Y.finite(u),
             "limiter_step": [bi, bf]}
        hit = next((c for c, tc in cset.items() if abs(t - tc) <= 1e-12 * T), None)
        if hit is not None and r["finite"]:
            uref = Y.load_ref(case, "h4", hit, u.shape)
            r["hit_checkpoint"] = hit
            r["err"] = S6.Norm(uref)(u - uref)
            r["wall_cum_s"] = wall
            hits.append(hit)
            del uref
        rows.append(r)
        if not r["finite"]:
            status = "nonfinite"
            break
    if status == "ok":
        Y.save_slice("SPLFc|%s|%s" % (case, tt), u, cx.gas, K)
    return {"status": status, "case": case, "T_over_h": K, "tau_cg": TAU_SPLIT, "n_steps": n, "rows": rows,
            "hits": hits, "per_flow_step_traced": SPLIT_PER.get("per"), "per_flow_step_runtime": SPLIT_PER.get("ver"),
            "t_fheat_over_t_f_measured": SPLIT_PER.get("tfG_over_tf"), "wall_total_s": wall,
            "fcount_total": sum(r["fcount"] for r in rows), "t_f_ms": cx.t_f, "unit": cx.unit, "h_rk3": h,
            "t0": cx.S.t, "dx": [float(x) for x in cx.ops.sc.dx], "limiter": acc.dict(),
            "err_T_end": next((r.get("err") for r in rows[::-1] if r.get("hit_checkpoint") == K), None),
            "method": SPLIT_METHOD}


# ------------------------------------------------------------------------------------------------ our scheme (rows 1-3)
PROBE_LIM = {}


def march15_lim(*a, **k):
    """e15 march15 wrapper: probe tries keep their per-step limiter records in results/probe_limiter/."""
    drain()
    row = ORIG["march15"](*a, **k)
    if row is not None and k.get("probe"):
        eid = a[3]
        acc = LimAcc()
        acc.add(drain())
        Y.atomic_json(os.path.join(RES, "probe_limiter", eid.replace("|", "__") + ".json"),
                      {"M": a[2], "steps": [{"j": s["j"], "stop": s["stop_fired"], "limiter": s.get("limiter")}
                                            for s in row["steps"]], "start_interval": acc.dict()})
    return row


def run_probe(cx, case):
    cs = PLAN[case]
    if "march15" not in ORIG:
        ORIG["march15"] = Y.march15
    Y.march15 = march15_lim
    saved = Y.PLAN
    Y.PLAN = {case: dict(cs, ladder=[cs["probe_start"]])}               # E15 run_probe starts at max(ladder) = 5
    try:
        row = Y.run_probe(cx, case, "a")
    finally:
        Y.PLAN = saved
        Y.march15 = ORIG["march15"]
    if row is not None:
        row["start_M"] = cs["probe_start"]
        row["rule"] = "start at 5h, double while passing (snap up on the E12 grid), bisect on the grid between the " \
                      "last pass and the first fail"
    return row


def run_new(cx, case, M, arm):
    p = get_plan(case)
    K = p["K"]
    nint = K // M
    eid = "NEW|%s|x%s|%s" % (case, mt(M), arm)
    err = set(p["err_intervals"][str(M)])
    drain()
    n_calls0 = len(LIM["calls"])
    if arm == "a":
        row = Y.march15(cx, case, M, eid, nint, err=err, arm="a")
    else:
        R.S8.S0Rule = X.stop_rule_factory                               # E12 ruled rule (S0Ruling): 1e-6 / floor / fail
        row = X.march_new(cx, case, M, "a", eid, nint, err_js=err)
    if row is None:
        return None
    acc = LimAcc()
    acc.add(drain())
    row["arm"], row["arm_desc"] = arm, ARM_DESC[arm]
    row["T_M_over_h"] = nint * M
    row["limiter_start_interval"] = acc.dict() if not row.get("resumed") else "not in this job (resumed march)"
    lab = [x for x in LIM["calls"][n_calls0:] if x[0] == "outside_step"]
    row["limiter_outside_steps"] = lim_calls_summary(lab)
    row["limiter_note"] = ("per-step records cover every f call of the step (every pass, the residual at the predictor "
                           "output = pass 0, FD products, diagnostics); outside_steps = the 3 history f calls at the "
                           "start and the warm-up's history calls")
    return row


# ------------------------------------------------------------------------------------------------ dispatch
def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        row = {"status": "OOM" if E.classify(ex) == "OOM" else "error:%s" % type(ex).__name__,
               "error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    if row is not None:
        row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def write(eid, row, extra=None):
    rec = {"entry_id": eid, "row": row, "extra": extra or {}, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": _now(), "code_sha256": provenance()}
    Y.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def write_plain(eid, row):
    os.makedirs(ENT, exist_ok=True)
    rec = {"entry_id": eid, "row": row, "finished_utc": _now()}
    tmp = epath(eid) + ".tmp.%d" % os.getpid()
    json.dump(rec, open(tmp, "w"))
    os.replace(tmp, epath(eid))


def run_entry(eid):
    if done(eid):
        return
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind != "SETUP":
        s = (load_row("SETUP|%s" % case) or {}).get("status")
        if s != "ok":
            write_plain(eid, {"status": "not_run:setup_not_ok:%s" % s})
            return
    need = {"REF2": ["REF4"], "NEW": ["REF4"], "RK3c": ["REF4", "REF2"], "SPLc": ["REF4"], "SPLFc": ["REF4"]}.get(kind, [])
    bad = [n for n in need if (load_row("%s|%s" % (n, case)) or {}).get("status") != "ok"]
    if bad:
        write_plain(eid, {"status": "not_run:reference_missing_or_failed:%s" % bad})
        return
    _imports()
    log("start %s (job %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")))
    try:
        cx = make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:500],
                    "traceback": traceback.format_exc()[-3000:]})
        return
    if kind == "SETUP":
        row = guarded(run_setup, cx, case)
    elif kind in ("REF4", "REF2"):
        row = guarded(run_ref, cx, case, "h" + kind[3])
    elif kind == "PROBE":
        row = guarded(run_probe, cx, case)
    elif kind == "NEW":
        row = guarded(run_new, cx, case, int(p[2][1:]), p[3])
    elif kind == "RK3c":
        row = guarded(run_rk3c, cx, case)
    elif kind == "SPLc":
        row = guarded(run_split, cx, case, int(p[2][1:]), p[3])
    elif kind == "SPLFc":
        row = guarded(run_splitfree, cx, case, p[2])
    else:
        raise ValueError(eid)
    if row is None:
        return
    row["sub"] = SUB
    row.setdefault("recon", cx.recon_info)
    row["limiter_traced_calls"] = LIM["traced"]
    write(eid, row, {"ctx": cx.ctx.get("env_short")})


def smoke_verdict():
    if not IS_SMOKE:
        return "not-smoke"
    why = []
    for case in SMOKE:
        E_, unres = entries(case)
        if unres:
            return "missing (plan not written for %s)" % case
        for eid in E_:
            row = load_row(eid)
            if row is None:
                return "missing %s" % eid
            st = row.get("status", "")
            if not (st in ("ok", "failed_step") or st.startswith("not_run:ladder")):
                why.append("%s status %s" % (eid, st))
                continue
            if row.get("limiter_traced_calls"):
                why.append("%s f called inside a trace (%s)" % (eid, row["limiter_traced_calls"]))
            if eid.startswith("NEW"):
                ss = row["steps"]
                if not ss:
                    why.append("%s no steps" % eid)
                for s in ss:
                    lm = s.get("limiter") or {}
                    if lm.get("n_calls") != lm.get("n_f_plus_diag_in_record"):
                        why.append("%s j=%s counted f calls %s != n_f + n_f_diag %s" % (
                            eid, s.get("j"), lm.get("n_calls"), lm.get("n_f_plus_diag_in_record")))
                        break
                if not all(s.get("n_L_exact_prec", 0) > 0 for s in ss):
                    why.append("%s 6c" % eid)
                if eid.endswith("|a") and not all(s.get("e1_log") for s in ss):
                    why.append("%s E1 log" % eid)
                if eid.endswith("|cb") and not all(s["stop_fired"] in ("S0_rel1e-6", "S0_floor_passes") + Y.FAIL_KINDS
                                                   for s in ss):
                    why.append("%s clause names" % eid)
                if not all(s["n_refresh"] == 0 for s in ss):
                    why.append("%s chord rebuilt (must stay at u_n)" % eid)
                if st == "ok" and not any(s.get("err") is not None for s in ss):
                    why.append("%s no error recorded" % eid)
                if not isinstance(row.get("limiter_start_interval"), dict) or \
                        row["limiter_start_interval"]["steps"] != row["M"]:
                    why.append("%s start-interval limiter record" % eid)
            if eid.startswith("RK3c"):
                if row.get("f_calls_per_rk3_step_traced") != row.get("f_calls_per_rk3_step_runtime"):
                    why.append("%s counts traced %s vs run time %s" % (eid, row.get("f_calls_per_rk3_step_traced"),
                                                                       row.get("f_calls_per_rk3_step_runtime")))
                if not any(r.get("p_obs") is not None for r in row["rows"]):
                    why.append("%s order" % eid)
                if row["limiter"]["steps"] != row["K"]:
                    why.append("%s limiter steps %s" % (eid, row["limiter"]["steps"]))
            if eid.startswith("REF") and row["limiter"]["steps"] != row["n_steps"]:
                why.append("%s limiter steps %s vs %s" % (eid, row["limiter"]["steps"], row["n_steps"]))
            if eid.startswith("SPL") and st == "ok":
                if row["per_flow_step_traced"]["fC"] != row["per_flow_step_runtime"]["fC"]:
                    why.append("%s split counts" % eid)
                if not row.get("limiter") or row["limiter"]["steps"] < 1:
                    why.append("%s limiter" % eid)
            if eid.startswith("PROBE") and "tried" not in row:
                why.append("%s probe record" % eid)
            if eid.startswith("SETUP"):
                if not all(row.get("verdicts", {}).values()):
                    why.append("SETUP verdicts %s" % row.get("verdicts"))
    return "pass" if not why else "fail: " + "; ".join(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--next")
    ap.add_argument("--remaining")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--smoke-verdict", action="store_true")
    a = ap.parse_args()
    if a.cases:
        print(" ".join(PLAN.keys()))
        return
    if a.next:
        print(next_entry(a.next).replace("|", "__"))
        return
    if a.remaining:
        print(remaining(a.remaining))
        return
    if a.smoke_verdict:
        print(smoke_verdict())
        return
    run_entry(a.entry.replace("__", "|"))


if __name__ == "__main__":
    main()
