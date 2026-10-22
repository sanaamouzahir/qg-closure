"""S5 driver: a time integrator (the three-step scheme, or the comparators RK3 / ARK3) on one case of the 3-D JAX-Fluids
lane, per rung M (dt = M h_RK3): error at the common end time against the case's RK3 reference, observed order from
adjacent rungs, the full ledger (f count first), passes / fallbacks / halvings / rho, acoustic CFL, and the walls.

    python s5_run.py preflight                                              (no jax; sha of the E31 reference files)
    python s5_run.py run --case C --scheme rhem3|rk3|ark3 --out DIR [--M a,b] [--cend c] [--repeats 3]
    python s5_run.py table --out DIR                                        (every DIR/*.json -> DIR/S5_TABLE.md)
Cases (one configuration each; CASES below): E31 64^3 contexts on the ORCD GPU (the E31 prelude of
integrators/tests/gpu/identity_3d.py: e31_run_x4r2_v3 setup_process + make_ctx31, its reference registry REFS_DEFAULT +
DXA.REFS_ADD, files <dir>/<key>/h4_<c:06d>.npy, c = multiple of h_RK3 from t0, its err_at = the scheme norm of
the reference); and the laptop 16^3 wiring contexts of ctx16.py (TGV16, SLAB16), whose reference is the package's own
RK3 (integrators/baseline/rk3.py) at h_RK3 / 32 computed in the same process (h / 4 is reference-limited at 16^3).
Per (case, scheme, M): one warm-up run (cold: compiles every primitive; its wall is kept) + `repeats` timed runs; every
wall stops after jax.block_until_ready on the end state; wall = median of the timed runs; compile_s = cold wall - wall.
The counts (ledger) come from the first timed run and must be identical in every timed run (checked). One process per
case (the slurm file loops); inside, every (scheme, M) is its own try / except, so a failure is a recorded row.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

DETFLAG = "--xla_gpu_deterministic_ops=true"
assert "jax" not in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
EXPW = os.path.dirname(S5)                                  # experiments/ of this tree (may be sparse on the laptop)
ROOT = os.path.dirname(EXPW)
GPU_DIR = os.path.join(ROOT, "integrators", "tests", "gpu")
for _d in (ROOT, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import e31ctx  # noqa: E402,F401  (imports the E31 production runner NOW, before any jax import: the runner asserts
#                 that jax is not yet imported -- ORCD job 26623829 stage 4, 22 Oct)

# one configuration per case: rungs M (the second = the first / 2 for an observed order), the end time c_end (in units of
# h_RK3 from t0; a reference point of the case), the start rule.  Rungs and windows chosen from the E31 ladders and the
# reference points the E31 reference entries list (results/DH|DS/entries/REF__<case>.json 'points').
CASES = {
    "TGVL_64": {"M": [10, 5], "cend": 200, "start": "half2", "name": "Taylor-Green 64^3"},
    "KHr_64": {"M": [10, 5], "cend": 200, "start": "half2", "name": "Kelvin-Helmholtz 64^3 (lowest stiffness)"},
    "SLABprm_64": {"M": [10, 5], "cend": 200, "start": "half2", "name": "slab with pressure 64^3"},
    "H1_64": {"M": [113, 56.5], "cend": 904, "start": "half2", "name": "strong heater 64^3"},
    "Q1a_64": {"M": [67, 33.5], "cend": 670, "start": "half2", "name": "weak heater 64^3"},
    "HOT_64": {"M": [200, 100], "cend": 1600, "start": "ramp4", "name": "hot conduction bump 64^3 (unit dt_cond)"},
    "TGV16": {"M": [4, 2], "cend": 24, "start": "half2", "name": "Taylor-Green 16^3 (laptop wiring)"},
    "SLAB16": {"M": [4, 2], "cend": 24, "start": "half2", "name": "hot slab 16^3 (laptop wiring)"},
    # 128^3 twins: price tables only, on request; NOT in any default job list (Sanaa: scope = the 6 linear-weight 64^3
    # cases).  No S5 run configuration (M empty).
    "TGVL_128": {"M": [], "cend": 200, "start": "half2", "name": "Taylor-Green 128^3 (prices only)"},
    "KHr_128": {"M": [], "cend": 200, "start": "half2", "name": "Kelvin-Helmholtz 128^3 (prices only)"},
    "H1_128": {"M": [], "cend": 9000, "start": "half2", "name": "strong heater 128^3 (prices only)"},
    "Q1a_128": {"M": [], "cend": 2700, "start": "half2", "name": "weak heater 128^3 (prices only)"},
    "HOT_128": {"M": [], "cend": 12400, "start": "ramp4", "name": "hot conduction bump 128^3 (prices only)"},
}
RK3_LADDER = [1, 1.25, 1.5, 2, 3]                              # the 3-D RK3 comparator ladder (plan section 6.1)
REFCHK = {"H1_64": ("DH", "REFCHK8__H1_64"), "Q1a_64": ("DH", "REFCHK8__Q1a_64"), "HOT_64": ("DH", "REFCHK__HOT_64"),
          "TGVL_64": ("DS", None), "KHr_64": ("DS", None), "SLABprm_64": ("DS", None)}
ACFL_MAX = 1.6
REF16_SUB = 32          # 16^3 wiring reference: RK3 at h/32 (h/4 is reference-limited there: |h/4 - h/32| = 2.4e-6 at c = 1)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bool, int, str)) or o is None:
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else repr(o)
    try:
        return float(o)
    except Exception:                                        # noqa: BLE001
        return str(o)


# ------------------------------------------------------------------------------------------------ contexts
class Case:
    """the case behind one run: prob, u0, t0, h, err(c, u), err_ref(c), smax"""

    def __init__(self, name, refs=True):
        """refs False (the stability probe, Sanaa 2026-10-22): no reference file is checked or read, and the 16^3
        wiring reference is not computed; err / err_ref / ref_state then return None"""
        self.name = name
        self.spec = CASES[name]
        self.use_refs = bool(refs)
        if name.endswith("16"):
            self._ctx16()
        else:
            self._e31()

    def _e31(self):
        import e31ctx as ID                                  # NOT the identity test module: its jax-not-imported assert
        from integrators.rhs import jaxfluids_heat as JH     # broke every entry point that imports jax first (22 Oct)
        if self.use_refs:
            ID.check_ref_files()
        R31, cx = ID.context("e31_run_x4r2_v3", self.name)
        import kcache
        kcache.new_context(cx.ops)                           # stale-kernel guard for multi-context processes
        self.R31, self.cx = R31, cx
        self.u0, self.t0, self.h = cx.S.u, cx.S.t, cx.S.h_rk3
        self.prob = JH.Prob3D(cx, JH.norm_weights(R31.Z, self.u0))
        self.smax = R31.make_smax(cx)
        self.dx = [float(x) for x in cx.ops.sc.dx]
        self.info = {"h_rk3": self.h, "t0": self.t0, "dx": self.dx, "recon": cx.recon_info["flag"],
                     "N": int(self.u0.shape[-1]),
                     "reference": R31.refs().get(R31.ref_key(self.name)), "context": "E31 (make_ctx31)"}

    def ref_state(self, c):
        """the reference state at t0 + c h_RK3 (c integer), or None when the reference holds no file there"""
        if not self.use_refs or abs(c - round(c)) > 1e-9:
            return None
        if hasattr(self, "R31"):
            return self.R31.load_ref(self.name, int(round(c)), self.u0.shape)
        return self.refs.get(int(round(c)))

    def err(self, c, u):
        if not self.use_refs:
            return None
        if hasattr(self, "R31"):
            return self.R31.err_at(self.name, c, u)
        uref = self.refs.get(int(round(c))) if abs(c - round(c)) < 1e-9 else None
        if uref is None:
            return None
        return float(self.cx.S6.Norm(uref)(u - uref))

    def err_ref(self, c):
        """the reference's own error estimate at c: |h4 - h8| in the scheme norm (h8 file beside the h4 file), and the
        E31 reference-check row nearest c (R, p, e_ref) when the case has one"""
        out = {}
        if hasattr(self, "R31"):
            import numpy as np
            p4 = self.R31.ref_path(self.name, c)
            if p4 is not None:
                p8 = os.path.join(os.path.dirname(p4), "h8_%06d.npy" % int(round(c)))
                if os.path.exists(p8):
                    a4, a8 = np.load(p4), np.load(p8)
                    import jax.numpy as jnp
                    u8 = jnp.asarray(a8)
                    out["e_h4_vs_h8"] = float(self.R31.Z.S6.Norm(u8)(jnp.asarray(a4) - u8))
            lane, ent = REFCHK.get(self.name, (None, None))
            if ent:
                pe = os.path.join(self.R31.RES, lane, "entries", ent + ".json")
                if os.path.exists(pe):
                    rows = (json.load(open(pe)).get("row") or {}).get("rows") or []
                    if rows:
                        r = min(rows, key=lambda x: abs(float(x.get("c", 0)) - c))
                        out["refchk"] = {k: r.get(k) for k in ("c", "R", "p", "e_ref", "e_h", "e_h2", "p_le_half",
                                                                "e_h4_vs8")}
        else:
            out["note"] = "own RK3 h/4 reference (laptop wiring); no h/8 check"
        return out

    def _ctx16(self):
        import ctx16
        from integrators.rhs import jaxfluids_heat as JH
        from integrators.baseline import rk3 as RK
        import jax
        cx = ctx16.make_ctx(self.name)
        self.cx = cx
        self.u0, self.t0, self.h = cx.S.u, cx.S.t, cx.S.h_rk3
        self.prob = JH.Prob3D(cx, cx.norm_weights)
        self.smax = ctx16.smax_fn(cx)
        self.dx = cx.info["dx"]
        self.info = dict(cx.info, recon=cx.recon_info["flag"], context="ctx16 (laptop wiring)", N=int(self.u0.shape[-1]))
        if not self.use_refs:
            self.refs = {}
            self.info["reference"] = None
            return
        step = RK.make_rk3(cx.ops._f, jit=jax.jit)
        t1 = time.perf_counter()
        u, refs = self.u0, {0: self.u0}
        hs = self.h / REF16_SUB
        for c in range(1, int(self.spec["cend"]) + 1):
            for _ in range(REF16_SUB):
                u = step(u, hs)
            refs[c] = u
        jax.block_until_ready(u)
        self.refs = refs
        self.info["reference"] = {"src": "integrators/baseline/rk3.py at h_RK3/%d, same process" % REF16_SUB, "wall_s":
                                  time.perf_counter() - t1}


# ------------------------------------------------------------------------------------------------ one run of a scheme
def rung(case, M, minimum=1):
    """every rung lands EXACTLY on the window end T = c_end h: Nt = max(minimum, round(c_end / M)) constant steps of
    dt = T / Nt (the effective M = c_end / Nt is recorded; a constant dt is kept for the multistep schemes)"""
    cend = float(case.spec["cend"])
    Nt = max(int(minimum), int(round(cend / float(M))))
    dt = cend * case.h / Nt
    return Nt, dt, cend / Nt


def rejected_regime(nsubfb, nsteps):
    """the 1-D rejected-regime rule, verbatim (HOI benchmark/protocols.py:76 run_one, group.py:585):
    rejected_regime = nsubfb > 0.5 * max(nsteps, 1), nsteps = the accepted post-start macro steps (integrators/base.py:236-250:
    the steps after the start, a step redone by sub-steps included)"""
    return bool(float(nsubfb or 0) > 0.5 * max(int(nsteps or 0), 1))


def is_stable(row):
    """the 1-D 'stable' (protocols.run_one): the run completed and its error at T is finite and <= 10 (err > 10 -> inf);
    here: status ok, a finite end state, and err_T finite and <= 10 where a reference point falls on T"""
    if not str(row.get("status", "")).startswith("ok") or not row.get("finite_end", True):
        return False
    e = row.get("err_T")
    if e is None:
        return True
    try:
        e = float(e)
    except (TypeError, ValueError):
        return False
    return math.isfinite(e) and e <= 10.0


def stability_limits(rows):
    """per (case, scheme) over ALL rows, as the 1-D evaluate.stability_limits (evaluate.py:712-720): rungs, stable,
    unstable, rejected_regime, dt_max_stable (largest dt of a stable rung, rejected-regime rungs INCLUDED) and
    dt_max_formula (largest dt of a stable rung NOT in the rejected regime); here also as M = dt / h_RK3"""
    out = []
    keys = []
    for r in rows:
        k = (r.get("case"), r.get("scheme"))
        if k not in keys and r.get("dt") is not None:
            keys.append(k)
    for k in keys:
        g = [r for r in rows if (r.get("case"), r.get("scheme")) == k and r.get("dt") is not None]
        stab = [r for r in g if r.get("stable")]
        form = [r for r in stab if not r.get("rejected_regime")]

        def dmax(L):
            return max((float(r["dt"]) for r in L), default=float("nan"))
        h = g[0].get("h_rk3")
        out.append({"case": k[0], "scheme": k[1], "rungs": len(g), "stable": len(stab), "unstable": len(g) - len(stab),
                    "rejected_regime": sum(1 for r in g if r.get("rejected_regime")), "dt_max_stable": dmax(stab),
                    "dt_max_formula": dmax(form),
                    "M_max_stable": dmax(stab) / h if h else None, "M_max_formula": dmax(form) / h if h else None})
    return out


def write_json_atomic(path, obj):
    """never a half-written result: write <path>.tmp.<pid>, then rename over path"""
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(jsonable(obj), fh, indent=1)
    os.replace(tmp, path)


def _block(u):
    from integrators.tools import ledger3d as LG
    return LG.block(u)


def _start_summary(recs):
    """per start sub-step: kind, part, Newton stop kind (tight / tight_floor = accepted at the residual floor), corrections"""
    out = []
    for r in recs or []:
        ni = r.get("newton") or {}
        out.append({"kind": r.get("kind"), "part": r.get("start_part"), "stop": ni.get("stop"),
                    "n_corr": r.get("n_corr_step"), "G_final": ni.get("G_final"), "status": r.get("status")})
    return out


# Sanaa 2026-10-22 (refined ruling): the S5 arms run the 1-D data-lane rules EXACTLY (rhem3.RULES_1D: rational predictor,
# first step = estimate, L at the iterate + slow-rate refresh <= 3, no Newton, cap 60 with the iterate kept, a step
# that fails is redone by one-step-member sub-steps) with the 1-D ramp start ('ramp1d').  The earlier 'no Newton +
# halving' rules (rhem3.NO_NEWTON with the case's own start) stay as an option: S5_RULES=nonewton.
S5_RULES = os.environ.get("S5_RULES", "1d")


def scheme_rules(case):
    """(option set, start rule) of the three-step arms"""
    from integrators.scheme import rhem3 as R3
    if S5_RULES == "1d":
        return dict(R3.RULES_1D), "ramp1d"
    if S5_RULES == "nonewton":
        return dict(R3.NO_NEWTON), case.spec["start"]
    raise ValueError("S5_RULES must be 1d or nonewton, not %r" % S5_RULES)


def run_rhem3(case, M, obs=None, opts=None, oracle=False):
    from integrators.scheme import rhem3 as R3, march3 as M3
    prob = case.prob
    nint, dt, Meff = rung(case, M, 3)
    t_end = case.t0 + nint * dt
    o, start = scheme_rules(case)
    o.update(opts or {})
    sch = R3.RHEM3(prob, **o)
    steps = []
    starts = []
    exact_u = None
    if oracle:                                               # the reference states at t0 + M h and t0 + 2 M h
        u1, u2 = case.ref_state(Meff), case.ref_state(2 * Meff)
        if u1 is None or u2 is None:
            raise ValueError("oracle start: no reference state at c = %s and / or %s" % (Meff, 2 * Meff))
        exact_u = (u1, u2)

    def on_step(S, rec, u_prev):
        prob.take()
        steps.append(rec)
        if obs is not None:
            obs(S["t"], S["u"])

    def on_start(S, recs):
        prob.take()
        starts.append(_start_summary(recs))
        if obs is not None:
            obs(S["t"], S["u"])

    t1 = time.perf_counter()
    res = M3.march(sch, case.u0, case.t0, dt, t_end, start=start, on_step=on_step, on_start=on_start,
                   on_fail=lambda ex, info: prob.take(), exact_u=exact_u)
    _block(res["u"])
    wall = time.perf_counter() - t1
    three = [r for r in steps if r.get("kind") == "three_step"]
    rho = [x for r in three for x in (r.get("rho") or []) if x is not None]
    nsub = int(sch.cnt.d.get("n_subfb", 0))
    byc = sch.led.totals_by_comp()
    out = {"status": res["status"], "halvings": len(res["halvings"]), "halving_reasons": [h["reason"] for h in
                                                                                         res["halvings"]],
           "dt_final": res["dt_final"], "M_used": res["dt_final"] / case.h, "t_end": res["t"],
           "n_three_step": len(three), "starts": starts,
           "stops": [r.get("stop") for r in three], "passes_at_cap": sum(1 for r in three if r.get("stop") == "cap"),
           "passes_per_step": [r.get("npass") for r in three],
           "newton_fallbacks": sum(int(r.get("n_switch", 0)) for r in three),
           "newton_corrections": sum(int(r.get("n_corr_newton", 0)) for r in three),
           "rho_pred_range": [min(rho), max(rho)] if rho else None,
           "e_est": [r.get("e_est") for r in three], "counters": dict(sch.cnt.d),
           "ledger": sch.led.totals_by_key(), "ledger_by_comp": sch.led.totals_by_comp(),
           "retraces": sch.retrace.retraced(), "kernel_traces": dict(sch.retrace.traces),
           "rules": S5_RULES, "start": start if exact_u is None else "exact_history",
           "nsubfb": nsub, "nLrefresh": int(sch.cnt.d.get("n_Lrefresh", 0)),
           "nsteps": len(steps), "rejected_regime": rejected_regime(nsub, len(steps)),
           "fail_reason": res.get("fail_reason"),
           "f_start": int((byc.get("start") or {}).get("f", 0)),
           "nswitch": int(sch.cnt.d.get("n_switch", 0)),
           "newton": sch.o["newton"], "L_at": sch.o["L_at"], "noncontract": list(sch.noncontract),
           "scheme_options": {k: sch.o[k] for k in sorted(sch.o)}}
    return res["u"], res["t"], wall, out


def run_rk3(case, M, obs=None):
    import jax
    from integrators.baseline import rk3 as RK
    from integrators.tools import ledger3d as LG
    prob = case.prob
    n, dt, _ = rung(case, M, 1)
    if getattr(case, "_rk3_step", None) is None:            # one jitted step per process: compiled in the warm-up run
        case._rk3_step = RK.make_rk3(prob._f, jit=jax.jit)  # only (a new jit wrapper per run would recompile every run)
    step = case._rk3_step
    led = LG.Ledger()
    t1 = time.perf_counter()
    u = case.u0
    for k in range(1, n + 1):
        u = step(u, dt)
        RK.count_step(led, u.size)                           # component by component (f, axpy, scale per stage)
        if obs is not None:
            obs(case.t0 + k * dt, u)
    _block(u)
    wall = time.perf_counter() - t1
    ok = bool(jax.numpy.all(jax.numpy.isfinite(u)))
    return u, case.t0 + n * dt, wall, {"status": "ok" if ok else "nonfinite", "steps": n, "ledger": led.totals_by_key(),
                                       "ledger_by_comp": led.totals_by_comp(), "halvings": 0,
                                       "fused_step": "the step runs as ONE jitted kernel; its cost = the counted "
                                                     "components x prices, the measured wall is the fused wall"}


def run_ark3(case, M, obs=None):
    from integrators.baseline import ark3 as A3
    prob = case.prob
    n, dt, _ = rung(case, M, 1)
    sch = A3.ARK3(prob)

    def on_step(k, t, u):
        prob.take()
        if obs is not None:
            obs(t, u)

    t1 = time.perf_counter()
    res = A3.march(sch, case.u0, case.t0, dt, n, on_step=on_step)
    _block(res["u"])
    wall = time.perf_counter() - t1
    return res["u"], res["t"], wall, {"status": res["status"], "steps": res["steps"], "counters": dict(sch.c),
                                      "ledger": sch.led.totals_by_key(), "halvings": 0}


def run_rhem3_tight(case, M, obs=None):
    """diagnostic: the three-step scheme with every pass loop converged (theta = 0: stop only at |du| <= 1e-11 (1 + |u|));
    the S5 rules otherwise (1-D rules: 60 passes -> the iterate kept; no Newton)"""
    return run_rhem3(case, M, obs=obs, opts={"theta": 0.0, "newton_tol": 1e-11})


def run_rhem3_oracle(case, M, obs=None):
    """diagnostic: the three-step scheme from the exact history (the reference states at t0, t0 + M h, t0 + 2 M h): no
    start error; the first step follows the S5 rules (1-D rules: estimate at the predictor, then Picard)"""
    return run_rhem3(case, M, obs=obs, oracle=True)


def run_rhem2(case, M, obs=None):
    """control: the production two-step scheme (scheme/rhem2.py + scheme/march.py, every switch off) at the same rung"""
    from integrators.scheme import addons as PA, march as PM
    prob = case.prob
    nint, dt, _ = rung(case, M, 3)
    t_end = case.t0 + nint * dt
    sch = PA.build(prob)
    steps, starts = [], []

    def on_step(S, rec, u_prev):
        prob.take()
        steps.append(rec)
        if obs is not None:
            obs(S["t"], S["u"])

    def on_start(S, recs):
        prob.take()
        starts.append(_start_summary(recs))
        if obs is not None:
            obs(S["t"], S["u"])

    t1 = time.perf_counter()
    res = PM.march(sch, case.u0, case.t0, dt, t_end, start=case.spec["start"], on_step=on_step, on_start=on_start,
                   on_fail=lambda ex, info: prob.take())
    _block(res["u"])
    wall = time.perf_counter() - t1
    two = [r for r in steps if r.get("kind") == "two_step"]
    c = sch.cnt.d
    rho = [x for r in two for x in (r.get("rho") or []) if x is not None]
    out = {"status": res["status"], "halvings": len(res["halvings"]), "halving_reasons": [h["reason"] for h in
                                                                                         res["halvings"]],
           "dt_final": res["dt_final"], "M_used": res["dt_final"] / case.h, "t_end": res["t"], "starts": starts,
           "passes_per_step": [r.get("n_corr_step") for r in two], "stops": [r.get("stop") for r in two],
           "newton_fallbacks": int(c.get("n_switch", 0)), "newton_corrections": int(c.get("n_corr_newton", 0)),
           "rho_pred_range": [min(rho), max(rho)] if rho else None, "e_est": [r.get("e_est") for r in two],
           "counters": dict(c),
           "ledger": {"f": c["n_f"], "jv": c["n_J"] - c["n_H"], "hv": c["n_H"], "L_apply": c["n_L"],
                      "solve_r": c["n_S_real"], "solve_c": c["n_S_cplx"]}}
    return res["u"], res["t"], wall, out


RUNNERS = {"rhem3": run_rhem3, "rk3": run_rk3, "ark3": run_ark3, "rhem2": run_rhem2, "rhem3_tight": run_rhem3_tight,
           "rhem3_oracle": run_rhem3_oracle}


def cell(case, scheme, M, repeats):
    """one (case, scheme, M): warm-up + timed repeats, errors at every reference point the march passes, the row"""
    import numpy as np
    run = RUNNERS[scheme]
    Nt, dt, Meff = rung(case, M, 3 if scheme.startswith("rhem") else 1)
    T = case.t0 + float(case.spec["cend"]) * case.h
    acfl = float(case.smax(case.u0)) * dt / min(case.dx)
    row = {"case": case.name, "scheme": scheme, "M": M, "M_requested": M, "M_effective": Meff, "Nt_planned": Nt,
           "dt_over_h": Meff, "dt": dt, "last_step": dt, "h_rk3": case.h, "T": T,
           "acoustic_cfl_u0": acfl, "cend": case.spec["cend"]}
    # Sanaa 2026-10-22: runs MAY go beyond the acoustic CFL 1.6 envelope -- recorded, refused only with S5_ENFORCE_ACFL=1
    row["beyond_acoustic_envelope"] = bool(acfl > ACFL_MAX)
    if acfl > ACFL_MAX and os.environ.get("S5_ENFORCE_ACFL") == "1":
        row["status"] = "not_run:outside_envelope_acoustic_cfl"
        return row
    errs = {}

    def obs(tt, uu):                                         # errors at every reference point the march passes
        c = (tt - case.t0) / case.h
        if abs(c - round(c)) < 1e-6:
            e = case.err(int(round(c)), uu)
            if e is not None:
                errs[int(round(c))] = e

    u, t, wall0, info0 = run(case, M, obs=obs)               # cold run: compiles; errors observed (host syncs)
    row["wall_cold_s"] = wall0
    row["errors"] = errs
    walls, ledgers, hashes = [], [], []
    for _ in range(int(repeats)):
        u2, t2, w, info = run(case, M)
        walls.append(w)
        ledgers.append(info.get("ledger"))
        hashes.append(float(np.asarray(case.prob.norm(u2))))
        info_t = info
    row.update(info_t if repeats else info0)
    row["status_cold"] = info0.get("status")
    row["t_end"] = t
    row["walls_s"] = walls
    row["wall_s"] = sorted(walls)[len(walls) // 2] if walls else None
    row["cold_minus_wall_s"] = (wall0 - row["wall_s"]) if walls else None
    row["compile_s"] = max(0.0, row["cold_minus_wall_s"]) if walls else None     # cold run = compile + one march + errors
    row["counts_identical_over_repeats"] = all(l == ledgers[0] for l in ledgers) if ledgers else None
    row["end_norm_identical_over_repeats"] = (len(set(hashes)) == 1) if hashes else None
    row["f_count"] = (row.get("ledger") or {}).get("f")
    import kcache
    row["kernel_cache_entries_checked"] = kcache.check(case.cx.ops)    # every cached kernel belongs to this context
    cT = (t - case.t0) / case.h
    row["Nt"] = int(round((t - case.t0) / dt)) if dt > 0 else None
    row["end_time_minus_T"] = t - T
    row["lands_on_T"] = abs(t - T) <= 1e-12 * max(1.0, abs(T))
    row["c_T"] = cT
    row["err_T"] = errs.get(int(round(cT))) if abs(cT - round(cT)) < 1e-6 else None
    row["finite_end"] = bool(np.all(np.isfinite(np.asarray(u))))
    row.setdefault("rejected_regime", False)                 # schemes without a sub-step fallback (RK3, ARK3, two-step)
    row.setdefault("nsteps", row.get("steps"))
    row["stable"] = is_stable(row)
    try:
        row["e_ref_T"] = case.err_ref(int(round(cT)))
    except Exception as ex:                                  # noqa: BLE001
        row["e_ref_T"] = {"error": "%s: %s" % (type(ex).__name__, str(ex)[:200])}
    return row


def run_case(a):
    os.makedirs(a.out, exist_ok=True)
    res = {"case": a.case, "scheme": a.scheme, "rows": [], "job": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME")}
    t0w = time.perf_counter()
    try:
        case = Case(a.case)
        import jax
        res.update(info=case.info, gpu=str(jax.devices()[0].device_kind), jax=jax.__version__,
                   x64=bool(jax.config.read("jax_enable_x64")), name=case.spec["name"])
        if a.M:
            Ms = [float(x) if "." in x else int(x) for x in a.M.split(",")]
        elif a.scheme == "rk3":
            Ms = RK3_LADDER
        else:
            Ms = case.spec["M"]
        if a.cend:
            case.spec = dict(case.spec, cend=float(a.cend))
        if a.scheme != "rk3" and not a.M and os.environ.get("S5_ENFORCE_ACFL") == "1":   # optional envelope halving (off: Sanaa 22 Oct)
            acfl = lambda M: float(case.smax(case.u0)) * M * case.h / min(case.dx)    # noqa: E731
            req = list(Ms)
            while acfl(Ms[0]) > ACFL_MAX and Ms[0] > 1e-3:
                Ms = [m / 2.0 for m in Ms]
            res["M_requested"], res["M_used"] = req, Ms
        cdir = os.path.join(a.out, "cells")
        os.makedirs(cdir, exist_ok=True)
        for M in Ms:
            cp = os.path.join(cdir, "%s__%s__x%s.json" % (a.case, a.scheme, ("%g" % M).replace(".", "p")))
            if os.path.exists(cp):                           # a finished cell: its JSON is the marker; never redone
                row = json.load(open(cp))
                row["resumed_from"] = cp
                res["rows"].append(row)
                print("== %s %s x%s: SKIP (finished: %s)" % (a.case, a.scheme, M, row.get("status")), flush=True)
                continue
            try:
                row = cell(case, a.scheme, M, a.repeats)
            except Exception as ex:                          # noqa: BLE001  one rung's failure is a row
                st_ = ("n/a:no reference state for the oracle start" if "oracle start" in str(ex)
                       else "error:%s" % type(ex).__name__)
                row = {"case": a.case, "scheme": a.scheme, "M": M, "status": st_,
                       "error": str(ex)[:2000], "traceback": traceback.format_exc()[-4000:]}
            if not str(row.get("status", "")).startswith("error"):   # an exception is retried on the next run
                write_json_atomic(cp, row)
            res["rows"].append(row)
            print("== %s %s x%s: %s  err_T %s  f %s  wall %s  compile %s" % (
                a.case, a.scheme, M, row.get("status"), row.get("err_T"), row.get("f_count"), row.get("wall_s"),
                row.get("compile_s")), flush=True)
            write_json_atomic(os.path.join(a.out, "%s__%s.json" % (a.case, a.scheme)), res)
        orders(res["rows"])
    except Exception as ex:                                  # noqa: BLE001
        res["status"] = "error:%s" % type(ex).__name__
        res["error"] = str(ex)[:2000]
        res["traceback"] = traceback.format_exc()[-4000:]
        print("== %s %s: CASE ERROR %s" % (a.case, a.scheme, res["error"][:300]), flush=True)
    res["wall_total_s"] = time.perf_counter() - t0w
    write_json_atomic(os.path.join(a.out, "%s__%s.json" % (a.case, a.scheme)), res)
    return 0 if res.get("status") is None else 1


def orders(rows):
    """observed order between adjacent rungs at the END time T both reached: p = ln(e1/e2) / ln(M1/M2); no order when
    the two rungs end at different reference times (e.g. an RK3 rung whose steps do not land on the window end)"""
    ok = [r for r in rows if isinstance(r.get("errors"), dict) and r["errors"]
          and r.get("stable", True) and not r.get("rejected_regime")]      # 1-D: no order from rejected-regime rungs
    for r in rows:
        r.pop("order_vs_prev", None)
    for r1, r2 in zip(ok, ok[1:]):
        if r1.get("halvings") or r2.get("halvings"):         # a halved rung ran at another dt: no order (n/a)
            r2["order_vs_prev"] = {"p": None, "note": "n/a: a rung was halved (M_used %s / %s)" % (
                r1.get("M_used", r1.get("M")), r2.get("M_used", r2.get("M")))}
            continue
        c1, c2 = r1.get("c_T"), r2.get("c_T")
        if c1 is None or c2 is None or abs(c1 - c2) > 1e-6 or abs(c1 - round(c1)) > 1e-6:
            continue
        c = int(round(c1))
        if str(c) in r1["errors"] and c not in r1["errors"]:
            c = str(c)
        if c not in r1["errors"] or c not in r2["errors"]:
            continue
        e1, e2 = r1["errors"][c], r2["errors"][c]
        m1, m2 = r1.get("M_effective", r1["M"]), r2.get("M_effective", r2["M"])
        p = math.log(e1 / e2) / math.log(m1 / m2) if e1 > 0 and e2 > 0 and m1 != m2 else None
        r2["order_vs_prev"] = {"c": c, "M_prev": m1, "M": m2, "e_prev": e1, "e": e2, "p": p}


def _mcol(r):
    """M, and the M actually run when the march halved dt ('10 (ran 5)')"""
    M, Mu = r.get("M"), r.get("M_used")
    if Mu is None and r.get("dt_final") and r.get("h_rk3"):
        Mu = r["dt_final"] / r["h_rk3"]
    if M is None:
        return "-"
    if r.get("halvings") and Mu is not None and abs(Mu - M) > 1e-9 * abs(M):
        return "%g (ran %g)" % (M, Mu)
    Me = r.get("M_effective")
    if Me is not None and abs(Me - M) > 1e-9 * abs(M):
        return "%g (eff %.4g)" % (M, Me)
    return "%g" % M


def table(a):
    rows = []
    for p in sorted(glob.glob(os.path.join(a.out, "*.json"))):
        d = json.load(open(p))
        orders(d.get("rows", []))
        for r in d.get("rows", []):
            rows.append(r)
        if d.get("status"):
            rows.append({"case": d.get("case"), "scheme": d.get("scheme"), "status": d["status"], "error": d.get("error")})
    L = ["# S5: per (case, scheme, M)", "",
         "dt = M h_RK3. Error = the scheme norm of the difference with the RK3 reference at T (end of the march). Order "
         "p = ln(e_prev / e) / ln(M_prev / M) at the largest common reference time. Wall = median of the timed runs "
         "after one warm-up; compile = cold wall - wall. e_ref = |h/4 - h/8| of the reference at T where it exists.",
         "", "| case | scheme | M | dt | Nt | acoustic CFL | error at T | order | e_ref (h4-h8) | f | passes/step "
             "(mean, max) | f (start) | sub-step fallbacks | rejected regime | L refreshes | Newton switches | halvings | rho range "
             "| wall s | compile s | status |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def g(x, f="%.3g"):
        try:
            return f % x
        except TypeError:
            return "-" if x is None else str(x)
    for r in rows:
        pp = [x for x in (r.get("passes_per_step") or []) if x is not None]
        er = (r.get("e_ref_T") or {}).get("e_h4_vs_h8")
        orr = (r.get("order_vs_prev") or {}).get("p")
        rr = r.get("rho_pred_range")
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r.get("case"), r.get("scheme"), _mcol(r), g(r.get("dt")), g(r.get("Nt"), "%d"),
            g(r.get("acoustic_cfl_u0"), "%.2f"), g(r.get("err_T")), ("n/a" if (r.get("order_vs_prev") or {}).get("note") else g(orr, "%.2f")), g(er), g(r.get("f_count"), "%d"),
            ("%.1f, %d" % (sum(pp) / len(pp), max(pp))) if pp else "-", g(r.get("f_start"), "%d"), g(r.get("nsubfb"), "%d"),
            ("YES" if r.get("rejected_regime") else "no") if "rejected_regime" in r else "-",
            g(r.get("nLrefresh"), "%d"), g(r.get("nswitch", r.get("newton_fallbacks")), "%d"), g(r.get("halvings"), "%d"), ("%.2g-%.2g" % tuple(rr)) if rr else "-", g(r.get("wall_s"), "%.2f"),
            g(r.get("compile_s"), "%.1f"), str(r.get("status")) + (": %s" % r["fail_reason"][:80] if r.get("fail_reason") else "")))
    lim = stability_limits(rows)
    L += ["", "## Step-size limits per (case, scheme) (the 1-D definitions)", "",
          "Rejected regime: sub-step fallbacks on more than half of the post-start steps (nsubfb > 0.5 nsteps). Such rungs "
          "count for dt_max_stable but not for dt_max_formula, and give no order.", "",
          "| case | scheme | rungs | stable | unstable | rejected regime | M_max stable | M_max formula | dt_max stable | "
          "dt_max formula |", "|---|---|---|---|---|---|---|---|---|---|"]
    for o in lim:
        L.append("| %s | %s | %d | %d | %d | %d | %s | %s | %s | %s |" % (
            o["case"], o["scheme"], o["rungs"], o["stable"], o["unstable"], o["rejected_regime"],
            g(o["M_max_stable"], "%.4g"), g(o["M_max_formula"], "%.4g"), g(o["dt_max_stable"]), g(o["dt_max_formula"])))
    write_json_atomic(os.path.join(a.out, "S5_LIMITS.json"), lim)
    open(os.path.join(a.out, "S5_TABLE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def preflight(refs=True):
    import e31ctx as ID
    if refs:
        ID.check_ref_files()
    from integrators.scheme import rhem3, march3  # noqa: F401
    from integrators.baseline import rk3, ark3  # noqa: F401
    from integrators.tools import ledger3d  # noqa: F401
    assert "jax" not in sys.modules, "a module imported jax at import time"
    print("== preflight ok: %s; rhem3 / march3 / rk3 / ark3 / ledger3d import jax-free"
          % ("E31 reference files sha-checked" if refs else "NO reference file read (--no-refs)"))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    pf = sp.add_parser("preflight")
    pf.add_argument("--no-refs", action="store_true", help="do not read or sha-check any reference file (the probe)")
    r = sp.add_parser("run")
    r.add_argument("--case", required=True, choices=sorted(CASES))
    r.add_argument("--scheme", default="rhem3", choices=sorted(RUNNERS))
    r.add_argument("--M", default="")
    r.add_argument("--cend", default="")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--out", required=True)
    t = sp.add_parser("table")
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "preflight":
        sys.exit(preflight(refs=not a.no_refs))
    if a.cmd == "table":
        sys.exit(table(a))
    sys.exit(run_case(a))


if __name__ == "__main__":
    main()
