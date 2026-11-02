"""cond3d.py -- the 3-D conduction sweep: does stiffer conduction let the implicit step beat RK3 on KH / TGV?
Spec (binding): experiments/S5_3d/spec/CONDUCTION_SWEEP_3D_spec.md v1 (1 Nov 2026).  Decisions, deviations: ../LOG.md.

Cells: (case, F), case in {KH, TGV} at 64^3, linear upwind-5, no slab, F in {1, 4, 16}: the case's base initial condition
(the P3 base case of the g7 family, ml3d/g7/families.py FAMILIES[...]['base'], built by experiments/S5_3d/code/ctx16.py
exactly as every g7 family point) with ONLY kappa0 changed to kappa0 x F (families.case_json: the base case JSON with the
initial condition and the conductivity law replaced; here the IC is the base IC itself).
Per cell (one process each stage; every stage resumable; completeness = an explicit 'complete' stamp, L025):
  base     t = 0 context (h_RK3(0) = 0.9 x 2.51 / |lambda_max(J(u(0)))|, ctx16's rule) -> spin-up by RK3 at 0.9 x the h
           rule re-estimated every SPIN_CHUNK steps (capped at acoustic CFL 0.8) to t0 = T0 (finiteness + admissibility
           guard every GUARD_EVERY steps, a failed chunk redone at half the step, L018) -> the context REBUILT at
           (u(t0), t0) with h_RK3(t0) by the same power-iteration rule (ctx16.context_at; the residual closes over its
           (t, dt) at construction) -> rho(L) of the exact heat Jacobian at u(t0) (power iteration) -> price table of this
           cell on this GPU model (prices3d + c3d.price_extras: dL_apply, the g7 feature build, the net forward, axpy
           slope) -> reference u_ref = RK3 from u(t0) at h_RK3(t0) / 4 to t0 + TWIN, its own error |u(h/4) - u(h/2)| ->
           RK3 at RK3_MULTS x h_RK3(t0) marched over the WHOLE window (stability over the window).
  picard   plain Picard: the g7 scheme (rhem3 rules 'g7' via c3d.make_scheme, warm start off, the Job-2 NaN guard,
           sub-step fallback), march3 start 'ramp1d', over [t0, t0 + TWIN] at every rung of the absolute dt ladder.
  nn2      the same with the in-loop pass net (sha NET_SHA verified at start, STOP on mismatch).
  newton   (F in NEWTON_F, the NEWTON_RUNGS smallest dt): the same three-step map solved by the data lane's full-Jacobian
           Newton-Krylov (rhem3.fixed_point_full_nk via c3d.newton_instrumented, tol 1e-12 (1 + |u|), <= 12 iterations,
           GMRES rtol 1e-8, <= 400 vectors) from the rational predictor, every step; the same ramp start.
COSTS (both units): the whole run's ledger (start ramp, every step, every attempt, retry, fallback, rejected pass: paid)
priced by cost3d.cost_fields with this cell's table (f-equivalents; feature builds excluded, net forward at the arithmetic
price, bookkeeping norms excluded) + raw f count + plain wall (device-synchronised).  Wall: Picard / NN2 = the second of
two identical runs on one scheme instance (the first is cold: compile; its counts must equal the second's); Newton = one
timed run after a one-step warm-up; RK3 = one timed march after the jitted step's cold call.  Errors: at t0 + TWIN vs
u_ref, scheme norm (prob.norm, weights of u(t0)) and raw l2, population = every cell and all 5 fields.

    python -B cond3d.py cells                              (no jax)
    python -B cond3d.py hprobe --cell KH:4 [--N 64]        (t = 0 context only: h_RK3(0), rho(L)(0), acoustic CFL(0))
    python -B cond3d.py base   --out OUT --cell KH:4 --net DIR
    python -B cond3d.py march  --out OUT --cell KH:4 --arm picard|nn2|newton [--net DIR]
    python -B cond3d.py report --out OUT                   (no jax)
Exit: 0 ok; 1 an item failed (written, flagged); 2 refused."""
import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
import traceback

DETFLAG = "--xla_gpu_deterministic_ops=true"
if "jax" not in sys.modules and DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
os.environ.setdefault("S5_SOLVE_TOL", "1e-12")       # the g7 data lane's shifted-solve tolerance (as c3d)

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
C3DCODE = os.path.join(S5, "cost_like_1d", "code")
for _d in (SI, os.path.join(S5, "code"), C3DCODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

CAMPAIGN = "conduction_sweep_3d"
T0 = 0.3                       # spec section 1: spin up to t0 = 0.3
TWIN = {"KH": 0.1, "TGV": 0.2}  # the measured window [t0, t0 + TWIN[case]] (spec silent: LOG.md decision 1; >= 20 steps on
#                                 the top rung of each case)
FACTORS = (1, 4, 16)
CASES = {
    "KH": dict(fam="KH", base=dict(dU=1.0, a=0.03), kappa0=3e-3, ladder=(1.8e-3, 2.9e-3, 4.3e-3, 5.8e-3),
               words="Kelvin-Helmholtz 64^3", pe_range=(0.01, 0.3)),
    "TGV": dict(fam="TGV", base=dict(V0=0.35), kappa0=0.05, ladder=(2.75e-3, 4.4e-3, 6.6e-3, 8.8e-3),
                words="Taylor-Green 64^3", pe_range=(0.05, 1.0)),
}
SPEC_OUT = {("KH", 4), ("KH", 16), ("TGV", 16)}     # spec section 1: marked OUT of the NN2 training distribution
RK3_MULTS = (1.0, 1.25, 1.5, 2.0, 2.5)
NEWTON_F = (1, 4)
NEWTON_RUNGS = 2               # the two smallest dt
REF_SUB, REF_CHECK_SUB = 4, 2  # reference RK3 at h/4; its own error |u(h/4) - u(h/2)| (LOG.md decision 3)
# the dt ladder, ABSOLUTE and fixed before the job (LOG.md section 2): TGV = the spec's ladder (acoustic CFL 0.25 / 0.40 /
# 0.60 / 0.80 at max(|v| + c) = 1.42); KH = the spec's CFL intent at the measured max(|v| + c) = 2.50 of the 64^3 builder
# (0.25 / 0.4 / 0.6 / 0.8 x dx / 2.5): the spec's KH top rung 5.8e-3 is CFL 0.93.  The spec's values are kept beside them
LADDER = {"KH": (1.5625e-3, 2.5e-3, 3.75e-3, 5.0e-3), "TGV": (2.75e-3, 4.4e-3, 6.6e-3, 8.8e-3)}
SPIN_FRAC = 0.9                # spin-up step = SPIN_FRAC x the h_RK3 rule, re-estimated every SPIN_CHUNK steps, capped by
SPIN_CHUNK = 2000              # the acoustic CFL SPIN_ACFL; a chunk that fails the guard is redone from its start at half
SPIN_ACFL = 0.8                # the step (at most SPIN_RETRY times)  (LOG.md decision 2)
SPIN_RETRY = 2
# independent check (L003) of h_RK3(t0) at F = 1: the stored P3 states of the SAME two runs at t = 0.3 (E31 contexts KHm_64,
# TGVm_64; experiments/E31_lock_scheme/code/e31_run_x4r2_v3.py E30DEF 't0' / 'h'), built by the original JAX-Fluids run
# (its own reconstruction), h from the E30 rule.  Agreement within ~2x is expected, not identity.
P3_T03 = {"KH": dict(t0=0.3000022232441948, h=0.00011266830175945046, ctx="KHm_64"),
          "TGV": dict(t0=0.3001465470681463, h=0.0002730562676330205, ctx="TGVm_64")}
NPOWER, POWER_SEED = 40, 7001  # ctx16.make_ctx's h_RK3 rule (40 power iterations, seed 7001)
RK3_STAB, H_SAFETY = 2.51, 0.9
GUARD_EVERY = 50               # L018: finiteness (+ admissibility on the RK3 marches) every 50 steps
NET_SHA = "66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab"
ARMS = ("picard", "nn2", "newton")
ARM_WORDS = {"picard": "plain Picard (g7 rules, no net)", "nn2": "Picard + in-loop NN2",
             "newton": "Newton (full Jacobian, from the rational predictor, every step)"}
MATCH_REL = 1e-12              # the timed run's end state vs the counted run's, relative to 1 + |u|


class Refused(Exception):
    pass


def say(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _C():
    """c3d (the cost machinery of branch cost3d-like-1d, reused): imported lazily, BEFORE jax (s5_run asserts it)"""
    import c3d
    return c3d


# ------------------------------------------------------------------------------------------------ cells
def cells():
    return ["%s:%d" % (c, F) for c in CASES for F in FACTORS]


def parse_cell(cell):
    case, F = cell.split(":")
    if case not in CASES or int(F) not in FACTORS:
        raise Refused("cell %r: case in %s, F in %s" % (cell, sorted(CASES), FACTORS))
    return case, int(F)


def tag(cell):
    return cell.replace(":", "_F")


def point(case, F):
    """(family, params) of the cell: the base parameters with kappa0 x F"""
    c = CASES[case]
    return c["fam"], dict(c["base"], kappa0=float(c["kappa0"]) * float(F))


def peclet(case, F):
    """the thermal Peclet number of the cell, the inverse of families.params_of's kappa0 rule (KH: 0.9 dU a / (4^4 kappa0);
    TGV: 0.9 V0 L / (1.5^4 kappa0), L = 1 / (2 pi)); test (2) round-trips it through families.params_of"""
    _, p = point(case, F)
    if case == "KH":
        return 0.9 * p["dU"] * p["a"] / (4.0 ** 4 * p["kappa0"])
    return 0.9 * p["V0"] * (1.0 / (2.0 * math.pi)) / (1.5 ** 4 * p["kappa0"])


def nn2_dist(case, F):
    """the NN2 training-distribution mark: the spec's mark (section 1) and the computed Peclet against the family range"""
    lo, hi = CASES[case]["pe_range"]
    pe = peclet(case, F)
    inside = lo <= pe <= hi
    edge = (not inside) and (0.95 * lo <= pe <= 1.05 * hi)
    if (case, F) in SPEC_OUT:
        mark = "OUT"
    elif inside:
        mark = "in"
    elif edge:
        mark = "in per spec; Pe %.4g is %.1f %% outside the range %g-%g" % (pe, 100.0 * min(abs(pe / lo - 1), abs(pe / hi - 1)),
                                                                          lo, hi)
    else:
        mark = "OUT (computed Pe %.4g, range %g-%g)" % (pe, lo, hi)
    return dict(pe=pe, range=[lo, hi], inside_computed=inside, spec_out=(case, F) in SPEC_OUT, mark=mark)


def twin(case):
    return float(TWIN[case])


def rungs(case, smax, dx):
    """the absolute dt ladder LADDER[case] landed exactly on the window end (Nt = max(4, round(TWIN / dt_i)), dt = TWIN /
    Nt); acoustic CFL at smax = max(|v| + c)(u(t0)); the spec's absolute value of the same rung and its CFL beside it"""
    tw = twin(case)
    out = []
    spec = CASES[case]["ladder"]
    for i, d in enumerate(LADDER[case]):
        Nt = max(4, int(round(tw / d)))
        d_spec = spec[i] if i < len(spec) else float("nan")
        out.append(dict(i=i, dt_ladder=float(d), Nt=Nt, dt=tw / Nt, acfl=(tw / Nt) * smax / dx,
                        dt_spec=float(d_spec), acfl_spec=float(d_spec) * smax / dx))
    return out


# ------------------------------------------------------------------------------------------------ io
def jsonable(o):
    import numpy as np
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return jsonable(o.item())
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    return o


def unfloat(o):
    if isinstance(o, dict):
        return {k: unfloat(v) for k, v in o.items()}
    if isinstance(o, list):
        return [unfloat(v) for v in o]
    if o in ("nan", "inf", "-inf"):
        return float(o)
    return o


def dump(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(jsonable(obj), fh, indent=1)
    os.replace(tmp, p)


def load(p):
    with open(p) as fh:
        return unfloat(json.load(fh))


def done(p):
    """L025: complete only by the explicit stamp"""
    if not os.path.exists(p):
        return False
    try:
        return load(p).get("complete") is True
    except Exception:                                    # noqa: BLE001
        return False


def jpath(out, cell, *parts):
    return os.path.join(out, "json", CAMPAIGN, tag(cell), *parts)


def wpath(out, cell, name):
    return os.path.join(out, "work", CAMPAIGN, tag(cell), name)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def peak_memory():
    try:
        import jax
        st = jax.devices()[0].memory_stats() or {}
    except Exception:                                    # noqa: BLE001
        return None
    return {k: st.get(k) for k in ("peak_bytes_in_use", "bytes_in_use", "bytes_limit")} if st else None


def device():
    try:
        import jax
        d = jax.devices()[0]
        return "%s:%s" % (d.platform, getattr(d, "device_kind", "?"))
    except Exception:                                    # noqa: BLE001
        return "?"


# ------------------------------------------------------------------------------------------------ contexts
def n_grid():
    return int(os.environ.get("COND3D_N", "64"))     # 64^3 (spec); the env override is for the laptop tests only


def jax64():
    """float64 is the scheme's precision (ctx16.make_ctx and e6_core assert x64; the residual and its jvp are traced in
    float64).  Switched on here BEFORE this process builds its first array, as in the working 3-D campaigns (c3d / full-T:
    x64 comes on through e2_common / e6_core while the context is built, before any state exists).  Job 27576175: march() converted the stored u(t0)
    while x64 was still off -> a float32 state in the float64 pipeline -> jax.jvp TypeError (e6_core.py:207).  Call it
    after c3d is imported (s5_run asserts jax is not yet imported)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    assert jax.config.read("jax_enable_x64"), "float64 required"
    return jax


def need64(x, what):
    """the boundary check: a state entering the float64 pipeline is float64 (refused, never cast)"""
    if str(x.dtype) != "float64":
        raise TypeError("%s is %s: the scheme runs in float64 (x64 must be on before the state is built)" % (what, x.dtype))
    return x


def build_ctx0(case, F, setup_root, N):
    """the cell's t = 0 context: families.case_json (base case, IC of the base parameters, kappa0 x F) written to its own
    setup folder and built by ctx16.make_ctx at N^3 (= families.build_context, with the point given instead of looked up
    in the design)"""
    from ml3d.g7 import families as Fm
    fam, params = point(case, F)
    c, n = Fm.case_json(fam, params)
    pid = "cond_%s_F%d_N%d" % (case, F, N)
    d = os.path.join(setup_root, pid)
    os.makedirs(d, exist_ok=True)
    fn = "case_%s.json" % pid
    for name, obj in ((fn, c), ("numerical_setup.json", n)):
        dst = os.path.join(d, name)
        tmp = "%s.tmp.%s.%d" % (dst, socket.gethostname(), os.getpid())
        with open(tmp, "w", newline="\n") as fh:
            json.dump(obj, fh, indent=2)
        os.replace(tmp, dst)
    import ctx16
    ctx16.CASES16[pid] = {"dir": d, "case": fn, "family": fam, "name": pid}
    jax64()
    cx = ctx16.make_ctx(pid, N=N)
    return cx, pid, params, c


def power_lambda(apply, u, n=NPOWER, seed=POWER_SEED):
    """|lambda_max| of v -> apply(u, v) by n power iterations from a seeded normal vector (ctx16.make_ctx's rule)"""
    import jax.numpy as jnp
    import numpy as np
    v = jnp.asarray(np.random.default_rng(seed).standard_normal(u.shape))
    lam = float("nan")
    for _ in range(int(n)):
        w = apply(u, v)
        nw = float(jnp.linalg.norm(w))
        lam = nw / float(jnp.linalg.norm(v))
        if not (math.isfinite(nw) and nw > 0):
            return float("nan")
        v = w / nw
    return lam


def ctx_at(cx0, u, t, h, N):
    """the context rebuilt at the state u, time t and step unit h (ctx16.context_at: same case / numerical setup, new
    operators, the stale-kernel guard)"""
    import ctx16
    cx0.S.t, cx0.S.h_rk3 = float(t), float(h)
    cx1 = ctx16.context_at(cx0, u, N)
    cx1.info = dict(N=int(N), h_rk3=float(h), t0=float(t), dx=[float(x) for x in cx1.ops.sc.dx],
                    declared="context rebuilt at the spun-up state u(t0) (ctx16.context_at), h_RK3 from u(t0)")
    return cx1


def cxd_of(case, F, cx1, u, prep):
    """the c3d-style context dict (prob, fields, u0, t0, h_rk3, N, dt) of the rebuilt context"""
    from integrators.rhs import jaxfluids_heat as JH
    from ml3d.fields3d import Fields
    need64(cx1.S.u, "the rebuilt context's u0")
    prob = JH.Prob3D(cx1, cx1.norm_weights)
    fields = Fields.from_context(cx1, prob.w)
    return dict(kind="cond", case="cond_%s_F%d" % (case, F), prob=prob, fields=fields, u0=cx1.S.u, t0=float(prep["t0"]),
                h_rk3=float(prep["h_rk3"]), N=int(u.shape[-1]), twin=float(prep["twin"]), dt=float(prep["rungs"][min(1, len(prep["rungs"]) - 1)]["dt"]),
                words=CASES[case]["words"], info=dict(cx1.info))


def cell_context(out, cell):
    """(cxd, prep) of a cell whose base stage wrote the spun-up state: the t = 0 context rebuilt, then context_at at
    the stored u(t0) with the stored h_RK3(t0) (bit-for-bit the operators the base stage used)"""
    import numpy as np
    import jax.numpy as jnp
    case, F = parse_cell(cell)
    pp = jpath(out, cell, "prep.json")
    if not done(pp):
        raise Refused("%s: no complete prep record (%s): run the base stage first" % (cell, pp))
    prep = load(pp)
    z = np.load(wpath(out, cell, "u_t0.npz"))
    if sha_bytes(np.asarray(z["u"])) != prep["u_t0_sha256"]:
        raise Refused("%s: stored u(t0) differs from the prep record" % cell)
    need64(z["u"], "%s: stored u(t0)" % cell)
    jax64()                                              # BEFORE this process's first jax array (job 27576175)
    u = need64(jnp.asarray(z["u"]), "%s: u(t0) on the device" % cell)
    cx0, _pid, _p, _c = build_ctx0(case, F, os.path.join(out, "work", CAMPAIGN, "setup"), int(prep["N"]))
    cx1 = ctx_at(cx0, u, prep["t0"], prep["h_rk3"], int(prep["N"]))
    return cxd_of(case, F, cx1, u, prep), prep


def sha_bytes(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def admissible_fn(g):
    import jax
    import jax.numpy as jnp

    def adm(u):
        rho = u[0]
        p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        return jnp.all(jnp.isfinite(u)) & jnp.all(rho > 0.0) & jnp.all(p > 0.0)
    return jax.jit(adm)


def rk3_march(step, u, n, dt, adm, guard=GUARD_EVERY, led=None, count=None):
    """n RK3 steps of size dt with the L018 guard (admissible: finite, rho > 0, p > 0) every `guard` steps and at the
    end; returns (u, steps_done, ok, bad_at, last_clean).  led / count: RK.count_step per step."""
    import jax
    last, k_last = u, 0
    for k in range(1, int(n) + 1):
        u = step(u, dt)
        if led is not None:
            count(led, int(u.size))
        if k % guard == 0 or k == n:
            if not bool(adm(u)):
                return u, k, False, k, (last, k_last)
            last, k_last = u, k
    jax.block_until_ready(u)
    return u, int(n), True, None, (last, k_last)


# ------------------------------------------------------------------------------------------------ hprobe (t = 0)
def hprobe(a):
    """the t = 0 numbers of a cell from the REAL builder (laptop ladder check, LOG.md section 2): h_RK3(0), |lambda_max|,
    rho(L)(0), max(|v| + c), acoustic CFL of every ladder rung, dt / h_RK3(0)"""
    case, F = parse_cell(a.cell)
    _C()
    import ctx16
    N = int(a.N or n_grid())
    root = a.setup or os.path.join(os.environ.get("TEMP", "/tmp"), "cond3d_hprobe")
    t1 = time.time()
    cx0, pid, params, _ = build_ctx0(case, F, root, N)
    u = cx0.S.u
    lamL = power_lambda(lambda uu, vv: cx0.ops._jG(uu, vv), u)
    smax = float(ctx16.smax_fn(cx0)(u))
    dx = min(float(x) for x in cx0.ops.sc.dx)
    h = float(cx0.S.h_rk3)
    rows = [dict(r, M=r["dt"] / h, M_spec=r["dt_spec"] / h) for r in rungs(case, smax, dx)]
    out = dict(cell=a.cell, N=N, params=params, h_rk3_0=h, lambda_max_0=float(cx0.lambda_max), rhoL_0=lamL,
               dt_FE_0=2.0 / lamL if _fin(lamL) and lamL > 0 else float("nan"), smax_0=smax, dx=dx, rungs=rows, pe=peclet(case, F), wall_s=time.time() - t1)
    print(json.dumps(jsonable(out)))
    return 0


# ------------------------------------------------------------------------------------------------ base stage
def base(a):
    """prep (spin-up, rebuilt context, h_RK3(t0), rho(L)) -> prices -> reference -> RK3 ladder; each sub-stage its own
    complete stamp, skipped when done"""
    case, F = parse_cell(a.cell)
    C = _C()
    rc = 0
    pp = jpath(a.out, a.cell, "prep.json")
    if not done(pp):
        rc = max(rc, prep_stage(a, case, F, C))
        if not done(pp):
            return max(rc, 1)
    subs = (("prices", prices_stage), ("ref", ref_stage), ("rk3", rk3_stage))
    if all(done(jpath(a.out, a.cell, name + ".json")) for name, _fn in subs):
        say("%s prep, prices, ref, rk3: SKIP (done)" % a.cell)     # resume: no context build
        return rc
    cxd, prep = cell_context(a.out, a.cell)
    for name, fn in subs:
        p = jpath(a.out, a.cell, name + ".json")
        if done(p):
            say("%s %s: SKIP (done)" % (a.cell, name))
            continue
        try:
            rc = max(rc, fn(a, cxd, prep, C))
        except Refused:
            raise
        except Exception as ex:                          # noqa: BLE001  recorded; the next sub-stage still runs
            traceback.print_exc()
            dump(p.replace(".json", ".failed.json"), dict(cell=a.cell, stage=name, error="%s: %s" % (type(ex).__name__, ex),
                                                          complete=False))
            rc = 1
    return rc


def prep_stage(a, case, F, C):
    import numpy as np
    import jax
    from integrators.baseline import rk3 as RK
    import ctx16
    N = n_grid()
    t1 = time.time()
    cx0, pid, params, cjson = build_ctx0(case, F, os.path.join(a.out, "work", CAMPAIGN, "setup"), N)
    h0, u_init = float(cx0.S.h_rk3), cx0.S.u
    smax_f = ctx16.smax_fn(cx0)
    dx = min(float(x) for x in cx0.ops.sc.dx)
    adm = admissible_fn(float(cx0.gas[0]))
    step = RK.make_rk3(cx0.ops._f, jit=jax.jit)
    say("%s base/prep: h_RK3(0) %.4g; spin-up to t0 %g by RK3 (step = %g x the h rule re-estimated every %d steps, "
        "acoustic CFL <= %g)" % (a.cell, h0, T0, SPIN_FRAC, SPIN_CHUNK, SPIN_ACFL))
    t2 = time.time()
    rec = dict(cell=a.cell, case=case, F=F, pid=pid, params=params, N=N, t_spin_start=0.0, h_rk3_0=h0,
               lambda_max_0=float(cx0.lambda_max), smax_0=float(smax_f(u_init)), nn2=nn2_dist(case, F),
               host=socket.gethostname(), device=device(),
               kappa_law=cjson["material_properties"]["transport"]["thermal_conductivity"]["value"])
    u, t, chunks = u_init, 0.0, []
    while T0 - t > 1e-12 * T0:
        lam = power_lambda(cx0.ops._jC, u)
        sm = float(smax_f(u))
        if not (_fin(lam) and lam > 0 and _fin(sm) and sm > 0):
            ok, bad_at, last, k_last, uu = False, 0, u, 0, u
            chunks.append(dict(t=t, lam=lam, smax=sm, status="non-finite spectrum estimate"))
            break
        d = min(SPIN_FRAC * H_SAFETY * RK3_STAB / lam, SPIN_ACFL * dx / sm)
        need = max(1, int(math.ceil((T0 - t) / d - 1e-12)))
        if need <= SPIN_CHUNK:
            n, d = need, (T0 - t) / need                 # the last chunk lands exactly on t0 (dt only shrinks)
        else:
            n = SPIN_CHUNK
        for tr in range(SPIN_RETRY + 1):
            uu, kdone, ok, bad_at, (last, k_last) = rk3_march(step, u, n, d, adm)
            if ok:
                break
            chunks.append(dict(t=t, n=n, dt=d, status="guard failed at step %d: redone at half the step" % bad_at))
            n, d = 2 * n, 0.5 * d
        if not ok:
            break
        chunks.append(dict(t=t, n=n, dt=d, lam=lam, smax=sm, h_rule=H_SAFETY * RK3_STAB / lam, status="ok"))
        u, t = uu, t + n * d
    spin_wall = time.time() - t2
    rec["spin"] = dict(rule="RK3 from the base IC at t = 0 to t0; per chunk of <= %d steps dt = min(%g x %g x %g / "
                            "|lambda_max(J(u))|, %g dx / max(|v| + c)); guard (finite, rho > 0, p > 0) every %d steps; a "
                            "failed chunk redone at half the step (<= %d times)" % (SPIN_CHUNK, SPIN_FRAC, H_SAFETY,
                                                                                    RK3_STAB, SPIN_ACFL, GUARD_EVERY,
                                                                                    SPIN_RETRY),
                       n=sum(c.get("n", 0) for c in chunks if c["status"] == "ok"), chunks=chunks, wall_s=spin_wall,
                       t_end=t)
    if not ok:                                          # L018: dump the last clean and the first poisoned state
        os.makedirs(os.path.dirname(wpath(a.out, a.cell, "x")), exist_ok=True)
        np.savez(wpath(a.out, a.cell, "spin_last_clean.npz"), u=np.asarray(last), step=k_last, t=t)
        np.savez(wpath(a.out, a.cell, "spin_first_bad.npz"), u=np.asarray(uu), step=bad_at, t=t)
        rec.update(complete=False, status="spin-up not admissible in the chunk from t %.6g (step %s of it)" % (t, bad_at))
        dump(jpath(a.out, a.cell, "prep.json"), rec)
        say("%s base/prep: FAILED %s" % (a.cell, rec["status"]))
        return 1
    if abs(t - T0) > 1e-9 * T0:
        raise RuntimeError("spin-up ended at t %.12g, not t0 %g" % (t, T0))
    u_t0 = u
    lam1 = power_lambda(cx0.ops._jC, u_t0)
    h1 = H_SAFETY * RK3_STAB / lam1
    cx1 = ctx_at(cx0, u_t0, T0, h1, N)
    lam2 = power_lambda(cx1.ops._jC, u_t0)
    lamL = power_lambda(lambda uu, vv: cx1.ops._jG(uu, vv), u_t0)
    smax = float(ctx16.smax_fn(cx1)(u_t0))
    rr = [dict(r, M=r["dt"] / h1, M_spec=r["dt_spec"] / h1) for r in rungs(case, smax, dx)]
    ua = np.asarray(u_t0)
    os.makedirs(os.path.dirname(wpath(a.out, a.cell, "u_t0.npz")), exist_ok=True)
    np.savez(wpath(a.out, a.cell, "u_t0.npz"), u=ua)
    rec.update(t0=T0, twin=twin(case), h_rk3=h1, lambda_max_t0=lam1, lambda_max_t0_rebuilt=lam2,
               h_rk3_rebuilt=H_SAFETY * RK3_STAB / lam2, h_rebuilt_rel_diff=abs(lam1 / lam2 - 1.0) if _fin(lam2) else
               float("nan"), rhoL_t0=lamL, dt_FE=2.0 / lamL if _fin(lamL) and lamL > 0 else float("nan"),
               smax_t0=smax, dx=dx, rungs=rr,
               u_t0_sha256=sha_bytes(ua), T_t0=dict(zip(("min", "max"), _tminmax(cx1, u_t0))),
               p3_check=dict(P3_T03[case], ratio=h1 / P3_T03[case]["h"]) if F == 1 else None,
               wall_s=time.time() - t1, peak_memory=peak_memory(), complete=True, status="ok",
               h_rule="h_RK3 = %g x %g / |lambda_max(J(u))| by %d power iterations (ctx16.make_ctx's rule)" % (
                   H_SAFETY, RK3_STAB, NPOWER))
    dump(jpath(a.out, a.cell, "prep.json"), rec)
    say("%s base/prep: h_RK3(t0) %.4g (rebuilt check %.2e), rho(L) %.4g, dt/h_RK3 %s, acoustic CFL %s, %.0f s" % (
        a.cell, h1, rec["h_rebuilt_rel_diff"], lamL, " ".join("%.3g" % x["M"] for x in rr),
        " ".join("%.3g" % x["acfl"] for x in rr), time.time() - t1))
    return 0


def t_mid(fields, u):
    """the temperature on the mid-z plane (raw units), numpy (N, N): the field plots of the report"""
    import numpy as np
    T = np.asarray(fields.temperature(u))
    return T[:, :, T.shape[2] // 2]


def _tminmax(cx, u):
    from ml3d.fields3d import Fields
    T = Fields.from_context(cx).temperature(u)
    import jax.numpy as jnp
    return float(jnp.min(T)), float(jnp.max(T))


def prices_stage(a, cxd, prep, C):
    from integrators.tools import prices3d as PZ, ledger3d as LG
    t1 = time.time()
    root = os.path.join(a.out, "prices", CAMPAIGN)
    gpu = PZ.gpu_model()
    path = LG.price_table_path(root, cxd["case"], cxd["N"], gpu)
    nets = [a.net] if a.net else []
    for d in nets:
        net_check(d)
    extra = C.price_extras(cxd, nets)
    if os.path.exists(path):
        have = set(LG.load_prices(path))
        miss = {k: v for k, v in extra.items() if k not in have}
        if miss:
            PZ.append_rows(path, miss, cxd["case"], cxd["N"], cxd["dt"], note="%s: keys of the sweep" % CAMPAIGN)
    else:
        PZ.build_price_table(cxd["prob"], cxd["u0"], cxd["dt"], cxd["case"], cxd["N"], root, fields=cxd["fields"],
                             extra=extra, note="%s: cell %s, state u(t0)" % (CAMPAIGN, a.cell),
                             state=dict(t=cxd["t0"], cell=a.cell))
    dump(jpath(a.out, a.cell, "prices.json"), dict(cell=a.cell, table=path, gpu=gpu, keys=sorted(LG.load_prices(path)),
                                                    nets=nets, wall_s=time.time() - t1, complete=True))
    say("%s base/prices: %s (%d keys)" % (a.cell, path, len(LG.load_prices(path))))
    return 0


def ref_stage(a, cxd, prep, C):
    import numpy as np
    import jax
    from integrators.baseline import rk3 as RK
    t1 = time.time()
    prob, u0, h = cxd["prob"], cxd["u0"], cxd["h_rk3"]
    adm = admissible_fn(float(cxd["fields"].g))
    step = RK.make_rk3(prob._f, jit=jax.jit)
    res = {}
    for sub in (REF_SUB, REF_CHECK_SUB):
        ns = max(1, int(math.ceil(sub * cxd["twin"] / h - 1e-12)))
        u, k, ok, bad, _ = rk3_march(step, u0, ns, cxd["twin"] / ns, adm)
        if not ok:
            raise RuntimeError("reference h/%d not admissible at step %d" % (sub, bad))
        res[sub] = (u, ns)
    u4, u8 = res[REF_SUB][0], res[REF_CHECK_SUB][0]
    np.savez(wpath(a.out, a.cell, "u_ref.npz"), u=np.asarray(u4))
    np.savez(wpath(a.out, a.cell, "Tmid_ref.npz"), T_t0=t_mid(cxd["fields"], u0), T_ref=t_mid(cxd["fields"], u4),
             t0=cxd["t0"], t_end=cxd["t0"] + cxd["twin"])
    e_own = float(prob.norm(u4 - u8))
    rec = dict(cell=a.cell, rule="RK3 from u(t0) at h_RK3(t0)/%d (%d steps) to t0 + %g; own error |u(h/%d) - u(h/%d)| at "
               "the window end (scheme norm, weights of u(t0); raw l2 over all 5 x N^3 entries)" % (
                   REF_SUB, res[REF_SUB][1], cxd["twin"], REF_SUB, REF_CHECK_SUB),
               n_sub=res[REF_SUB][1], n_sub_check=res[REF_CHECK_SUB][1], e_ref_own=e_own,
               e_ref_own_raw=float(np.linalg.norm(np.asarray(u4 - u8))), u_ref_norm=float(prob.norm(u4)),
               u_ref_sha256=sha_bytes(np.asarray(u4)), wall_s=time.time() - t1, complete=True)
    dump(jpath(a.out, a.cell, "ref.json"), rec)
    say("%s base/ref: own error %.3g (scheme norm), %d + %d steps, %.0f s" % (a.cell, e_own, res[REF_SUB][1],
                                                                             res[REF_CHECK_SUB][1], time.time() - t1))
    return 0


def load_ref(out, cell):
    import numpy as np
    import jax.numpy as jnp
    r = load(jpath(out, cell, "ref.json"))
    u = np.load(wpath(out, cell, "u_ref.npz"))["u"]
    if sha_bytes(u) != r["u_ref_sha256"]:
        raise Refused("%s: stored u_ref differs from its record" % cell)
    jax64()
    return need64(jnp.asarray(need64(u, "%s: stored u_ref" % cell)), "%s: u_ref on the device" % cell), r


def errors(prob, u, uref):
    """(scheme-norm error, raw l2 error) at the window end; population: every cell, all 5 fields"""
    import numpy as np
    d = u - uref
    return float(prob.norm(d)), float(np.linalg.norm(np.asarray(d)))


def rk3_stage(a, cxd, prep, C):
    """RK3 at m x h_RK3(t0) over the WHOLE window for m in RK3_MULTS: n = ceil(TWIN / (m h)) equal steps (dt <= m h);
    stable = admissible at every guard and at the end; counts rk3.count_step per step; wall = the timed march (the jitted
    step compiled by one cold call before; the guards' host syncs are inside the wall)"""
    import jax
    from integrators.baseline import rk3 as RK
    from integrators.tools import ledger3d as LG
    t1 = time.time()
    prob, u0, h = cxd["prob"], cxd["u0"], cxd["h_rk3"]
    uref, _ = load_ref(a.out, a.cell)
    adm = admissible_fn(float(cxd["fields"].g))
    step = RK.make_rk3(prob._f, jit=jax.jit)
    tc = time.perf_counter()
    jax.block_until_ready(step(u0, 0.5 * h))
    cold = time.perf_counter() - tc
    jax.block_until_ready(adm(u0))                       # the guard's jitted check compiled before any timed march
    rows = []
    for m in RK3_MULTS:
        ns = max(1, int(math.ceil(cxd["twin"] / (m * h) - 1e-12)))
        dts = cxd["twin"] / ns
        led = LG.Ledger()
        tw = time.perf_counter()
        u, k, ok, bad, _ = rk3_march(step, u0, ns, dts, adm, led=led, count=RK.count_step)
        wall = time.perf_counter() - tw
        e, er = errors(prob, u, uref) if ok else (float("inf"), float("inf"))
        rows.append(dict(method="rk3", mult=m, mult_eff=dts / h, n=ns, dt=dts, stable=ok, unstable_at_step=bad,
                         steps_done=k, err=e, err_raw=er, counts=C.ck(led.counts), wall=wall,
                         wall_per_step=wall / max(1, k)))
        say("%s base/rk3: %.2f h_RK3 (%d steps): %s, error %.3g, %.1f s" % (a.cell, m, ns, "stable" if ok else
                                                                          "UNSTABLE at step %s" % bad, e, wall))
    dump(jpath(a.out, a.cell, "rk3.json"), dict(cell=a.cell, rows=rows, compile_s=cold, h_rk3=h, twin=cxd["twin"],
                                                 guard_every=GUARD_EVERY, wall_s=time.time() - t1, complete=True,
                                                 peak_memory=peak_memory()))
    return 0


# ------------------------------------------------------------------------------------------------ the marches
def net_check(d):
    """the net folder: weights sha256 == NET_SHA in full (spec: verify at start, STOP on mismatch)"""
    p = os.path.join(d, "weights.pkl")
    if not os.path.isfile(p):
        raise Refused("net %s: no weights.pkl" % d)
    s = sha_file(p)
    if s != NET_SHA and os.environ.get("COND3D_TEST_NET") != "1":
        raise Refused("net %s: weights sha256 %s, expected %s: STOP" % (d, s, NET_SHA))
    return s


def relabel(counts):
    """the cost convention's components on a whole-run ledger diff {(comp, key): n}: kappa -> 'feat' (feature build: the
    net's channels; c3d.step_total), every norm -> 'bk' (stop / rate / guard tests, Newton's stop norms) EXCEPT the
    Krylov norms of GMRES (component 'gmres': arithmetic of the Newton solve, kept as c3d.newton_instrumented keeps them)"""
    out = {}
    for (c, k), v in counts.items():
        cc = "feat" if k == "kappa" else ("bk" if str(k).startswith("norm[") and c != "gmres" else c)
        out[(cc, k)] = out.get((cc, k), 0) + v
    return out


def _retraces(sch):
    try:
        return {k: int(v) for k, v in dict(sch.retrace.traces).items()}
    except Exception:                                    # noqa: BLE001
        return {}


def picard_run(cxd, sch, hid0, dt, t_end, M3, C):
    """one g7 march of the scheme instance from u(t0) (scheme state restored to the fresh one): (res, counts, wall,
    steps, counters, traces, guard)"""
    import jax.numpy as jnp
    prob = cxd["prob"]
    C.restore_hidden(sch, hid0)
    if hasattr(prob, "take"):
        prob.take()
    l0, c0, tr0 = sch.led.snapshot(), sch.cnt.snap(), _retraces(sch)
    steps = []

    class Guard(Exception):
        pass

    def on_step(S, rec, u_prev):
        if hasattr(prob, "take"):
            prob.take()
        if not bool(jnp.all(jnp.isfinite(S["u"]))):      # L018 (the scheme already refuses a non-finite accepted state)
            raise Guard("non-finite accepted state at t %.6g" % S["t"])
        steps.append(dict(t=float(S["t"]), kind=rec.get("kind"), npass=rec.get("npass"), stop=rec.get("stop"),
                          fb=bool(rec.get("substep_fallback")), reason=rec.get("fallback_reason")))

    def on_start(S, recs):
        if hasattr(prob, "take"):
            prob.take()

    t1 = time.perf_counter()
    guard = None
    try:
        res = M3.march(sch, cxd["u0"], cxd["t0"], dt, t_end, start="ramp1d", on_step=on_step, on_start=on_start,
                       on_fail=lambda ex, info: prob.take() if hasattr(prob, "take") else None)
        C._block(res["u"])
    except Guard as ex:
        res, guard = dict(status="guard", u=None, t=float("nan"), fail_reason=str(ex)), str(ex)
    wall = time.perf_counter() - t1
    tr1 = _retraces(sch)
    return (res, sch.led.diff(l0), wall, steps, sch.cnt.diff(c0),
            {k: tr1[k] - tr0.get(k, 0) for k in tr1 if tr1[k] - tr0.get(k, 0)}, guard)


def newton_step_S(sch, S, u1, dt):
    """the next history after an accepted Newton root (the levels shift as rhem3._step_1d builds them): f and J f at the
    new state charged on the scheme's ledger"""
    t1 = S["t"] + dt
    f1 = sch.f(u1, t1)
    Jf1 = sch.jvp(u1, f1, t1) + sch.ft(u1, t1)
    return {"u": u1, "um": S["u"], "uq": S["um"], "f": f1, "fm": S["f"], "fq": S["fm"], "Jf": Jf1, "t": t1,
            "e_prev": None, "crate": S.get("crate", 1.0), "crate_p": S.get("crate_p", 1.0)}


def newton_run(cxd, sch, hid0, dt, t_end, C, max_steps=None):
    """the Newton march: the ramp start (sch.start_ramp1d, as march3 'ramp1d'), then per step the root of the SAME step map
    by c3d.newton_instrumented (fixed_point_full_nk, data-lane settings) from the rational predictor u_R (charged under
    'pred'); not converged -> one retry from u_n (paid); still not -> the run fails there (never completed).  Returns
    (status, u, counts, wall, steps, traces)."""
    import jax.numpy as jnp
    prob = cxd["prob"]
    C.restore_hidden(sch, hid0)
    if hasattr(prob, "take"):
        prob.take()
    l0, tr0 = sch.led.snapshot(), _retraces(sch)
    steps = []
    status, reason = "ok", None
    t1 = time.perf_counter()
    S, _ = sch.start_ramp1d(cxd["u0"], cxd["t0"], dt)
    k = 0
    while S["t"] < t_end - 0.5 * dt:
        if max_steps is not None and k >= max_steps:
            break
        with sch.led.component("pred"):
            uR, _uQ = sch.rational_predictor(S, dt)
        tries = []
        for start_name, us in (("u_R", uR), ("u_n", S["u"])):
            o = C.newton_instrumented(sch, S, dt, us)
            tries.append(dict(start=start_name, converged=bool(o["info"].get("converged")), its=int(o["info"]["its"]),
                              res=float(o["info"].get("res", float("nan"))), gmres=[g[0] for g in o["info"]["gmres"]],
                              reason=o["info"].get("reason")))
            if o["info"].get("converged"):
                break
        if not tries[-1]["converged"]:
            status, reason = "newton_failed", "no root at step %d (t %.6g) from u_R and u_n" % (k, S["t"] + dt)
            steps.append(dict(t=float(S["t"] + dt), tries=tries))
            break
        u1 = o["u"]
        if not bool(jnp.all(jnp.isfinite(u1))):          # L018
            status, reason = "guard", "non-finite root at step %d" % k
            break
        S = newton_step_S(sch, S, u1, dt)
        steps.append(dict(t=float(S["t"]), tries=tries))
        k += 1
    C._block(S["u"])
    wall = time.perf_counter() - t1
    tr1 = _retraces(sch)
    return (status, reason, S, sch.led.diff(l0), wall, steps,
            {kk: tr1[kk] - tr0.get(kk, 0) for kk in tr1 if tr1[kk] - tr0.get(kk, 0)})


def dump_bad(a, i, sch, S=None):
    """L018: a run that did not complete leaves its last clean and first bad states in work/ (the scheme's last_bad of
    the failing step; for Newton the last accepted history state)"""
    import numpy as np
    lb = getattr(sch, "last_bad", None) or {}
    out = {}
    for k in ("u_good", "u_bad"):
        v = lb.get(k)
        if v is not None:
            out[k] = np.asarray(v)
    if S is not None and S.get("u") is not None:
        out["u_good"] = np.asarray(S["u"])
    if out:
        p = wpath(a.out, a.cell, "%s_r%d_lastbad.npz" % (a.arm, i))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, t=float(lb.get("t", float("nan"))), reason=str(lb.get("reason")), **out)


def march(a):
    """one arm of a cell over its rungs; one item per rung (json/<cell>/<arm>/r<i>.json, complete-stamped)"""
    case, F = parse_cell(a.cell)
    C = _C()
    if a.arm not in ARMS:
        raise Refused("arm %r" % a.arm)
    net, ninfo = None, None
    if a.arm == "nn2":
        if not a.net:
            raise Refused("arm nn2 needs --net")
        sha = net_check(a.net)
        net, ninfo = C.load_net(a.net, expect_sha=None if os.environ.get("COND3D_TEST_NET") == "1" else NET_SHA)
        if ninfo.get("variant") != "picard":
            raise Refused("net %s: variant %r, the in-loop Picard net is 'picard'" % (a.net, ninfo.get("variant")))
        ninfo["sha256_checked"] = sha
    todo = list(range(len(LADDER[case])))              # the ladder of the prep record (rungs(): one rung per LADDER entry)
    if a.arm == "newton":
        if F not in NEWTON_F:
            say("%s newton: SKIP (F %d not in %s)" % (a.cell, F, NEWTON_F))
            return 0
        todo = todo[:NEWTON_RUNGS]
    paths = {i: jpath(a.out, a.cell, a.arm, "r%d.json" % i) for i in todo}
    todo = [i for i in todo if not done(paths[i])]
    if not todo:
        say("%s %s: SKIP (done)" % (a.cell, a.arm))
        return 0
    cxd, prep = cell_context(a.out, a.cell)
    uref, refrec = load_ref(a.out, a.cell)
    from integrators.scheme import march3 as M3
    sch = C.make_scheme(cxd, net, None)
    hid0 = C.hidden_of(sch)
    prob = cxd["prob"]
    rc = 0
    if len(prep["rungs"]) != len(LADDER[case]):
        raise Refused("%s: the prep record has %d rungs, the ladder %d" % (a.cell, len(prep["rungs"]), len(LADDER[case])))
    for i in todo:
        r = prep["rungs"][i]
        dt, t_end = float(r["dt"]), cxd["t0"] + cxd["twin"]
        t1 = time.time()
        item = dict(cell=a.cell, case=case, F=F, arm=a.arm, words=ARM_WORDS[a.arm], rung=i, dt=dt, dt_spec=r["dt_spec"],
                    Nt=r["Nt"], M=dt / cxd["h_rk3"], acfl=r["acfl"], h_rk3=cxd["h_rk3"], t0=cxd["t0"], twin=cxd["twin"],
                    net=ninfo, points=int(cxd["N"]) ** 3, N=cxd["N"], device=device(), host=socket.gethostname(),
                    nn2=nn2_dist(case, F), e_ref_own=refrec["e_ref_own"])
        try:
            if a.arm in ("picard", "nn2"):
                resA, cA, wA, stA, cntA, trA, gA = picard_run(cxd, sch, hid0, dt, t_end, M3, C)
                resB, cB, wB, stB, cntB, trB, gB = picard_run(cxd, sch, hid0, dt, t_end, M3, C)
                okA = resA["status"] == "ok" and gA is None
                okB = resB["status"] == "ok" and gB is None
                same = (cA == cB)
                dev = float("nan")
                if okA and okB:
                    dev = float(prob.norm(resA["u"] - resB["u"])) / (1.0 + float(prob.norm(resB["u"])))
                comp = okB and abs(float(resB["t"]) - t_end) <= 1e-9 * max(1.0, t_end)
                nst = [s for s in stB if s["kind"] in ("three_step", "three_step_substep_fallback")]
                item.update(status=resB["status"] if gB is None else "guard", fail_reason=resB.get("fail_reason") or gB,
                            completed=bool(comp), t_reached=float(resB["t"]) if resB.get("t") is not None else None,
                            counts=C.ck(relabel(cB)), counts_cold=C.ck(relabel(cA)), counts_equal=bool(same),
                            end_state_dev=dev, wall=wB, wall_cold=wA, compile_s=max(0.0, wA - wB),
                            retraces_timed=trB, retraces_cold=trA, counters={k: v for k, v in cntB.items()
                                                                             if isinstance(v, (int, float)) and v},
                            n_steps=len(nst), n_fallback=sum(1 for s in nst if s["fb"]),
                            fb_frac=(sum(1 for s in nst if s["fb"]) / len(nst)) if nst else float("nan"),
                            passes=[s["npass"] for s in nst if not s["fb"]], steps=stB)
                uend = resB["u"] if comp else None
                if okA != okB or not same or (okA and okB and not (dev <= MATCH_REL)):
                    item["flag"] = "the timed run differs from the counted run (ok %s / %s, counts equal %s, end-state "                                    "dev %s)" % (okA, okB, same, dev)
            else:
                # warm-up: the ramp + ONE Newton step (compiles pass_map_full, the dual kernels, GMRES); not counted
                newton_run(cxd, sch, hid0, dt, t_end, C, max_steps=1)
                st, why, S, cN, wN, stN, trN = newton_run(cxd, sch, hid0, dt, t_end, C)
                comp = st == "ok" and abs(float(S["t"]) - t_end) <= 1e-9 * max(1.0, t_end)
                its = [tr["its"] for s in stN for tr in s.get("tries", [])]
                item.update(status=st, fail_reason=why, completed=bool(comp), t_reached=float(S["t"]),
                            counts=C.ck(relabel(cN)), wall=wN, retraces_timed=trN, n_steps=len(stN),
                            n_retry_un=sum(1 for s in stN if len(s.get("tries", [])) > 1),
                            newton_its=its, krylov=[sum(tr["gmres"]) for s in stN for tr in s.get("tries", [])],
                            steps=stN)
                uend = S["u"] if comp else None
            if uend is not None:
                e, er = errors(prob, uend, uref)
                item.update(err=e, err_raw=er, end_finite=bool(_fin(e)))
                import numpy as np
                np.savez(wpath(a.out, a.cell, "Tmid_%s_r%d.npz" % (a.arm, i)), dT=t_mid(cxd["fields"], uend) -
                         t_mid(cxd["fields"], uref), t_end=t_end, dt=dt)
            else:
                item.update(err=float("nan"), err_raw=float("nan"), end_finite=False)
                dump_bad(a, i, sch, S if a.arm == "newton" else None)
            item.update(wall_s=time.time() - t1, peak_memory=peak_memory(), complete=True)
            dump(paths[i], item)
            fp = paths[i].replace(".json", ".failed.json")
            if os.path.exists(fp):                       # an earlier failed attempt of this rung is superseded
                os.replace(fp, fp + ".superseded")
            say("%s %s rung %d (dt %.4g, %.3g h_RK3): %s, error %s, wall %.1f s%s" % (
                a.cell, a.arm, i, dt, item["M"], item["status"], ("%.3g" % item["err"]) if _fin(item["err"]) else "n/a",
                item["wall"], (", fallback %d / %d" % (item["n_fallback"], item["n_steps"])) if "n_fallback" in item
                else ""))
        except Refused:
            raise
        except Exception as ex:                          # noqa: BLE001  recorded; the next rung still runs
            traceback.print_exc()
            item.update(complete=False, error="%s: %s" % (type(ex).__name__, ex), wall_s=time.time() - t1)
            dump(paths[i].replace(".json", ".failed.json"), item)
            rc = 1
    return rc


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("cells", "hprobe", "base", "march", "report"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cell", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--N", type=int, default=None, help="hprobe: grid (default 64)")
    ap.add_argument("--setup", default=None, help="hprobe: setup folder for the case JSONs")
    a = ap.parse_args(argv)
    if a.cmd == "cells":
        for c in cells():
            print(c)
        return 0
    try:
        if a.cmd == "hprobe":
            return hprobe(a)
        if not a.out:
            raise Refused("--out required")
        if a.cmd == "report":
            import cond3d_report as RP
            return RP.report(a.out)
        if not a.cell:
            raise Refused("--cell required")
        parse_cell(a.cell)
        if a.cmd == "base":
            return base(a)
        return march(a)
    except Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
