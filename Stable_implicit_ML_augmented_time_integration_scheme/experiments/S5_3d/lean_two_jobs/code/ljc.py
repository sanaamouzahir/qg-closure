"""ljc.py -- the two NEW cases of lean job 1 (spec experiments/S5_3d/spec/LEAN_TWO_JOBS_spec.md, 'Job 1 (low q), v2',
6 Nov): SHV_64 (strong heater with variable density) and TGC_64 (conduction-dominated Taylor-Green).  The trailing _64
is read by cost3d.grid_of.  Pure python at import (no jax, no numpy, no S5 stack): the stack (sfc -> foc -> lowq -> hfa)
is imported lazily by wire(), the jax side lazily by setup() / build_case() / prices() with `import nnj` FIRST.

Cases (everything not named here is the parent setup file, verbatim; read from this tree's experiments/):
  SHV_64  parent = the strong heater H1 (P2_point_explosion blast_..._Qgauss_P1.646e-2/runs/N64_t1.2/setup/
          case_Q10_64.json + numerical_setup.json): heater Q = 8.36 exp(-|x - 1/2|^2 / 0.005) (JAX-Fluids custom
          forcing, kept), lambda = 0.216 T^3, mu 1e-6, gamma 5/3, R 0.6, 64^3 periodic, positivity limiters on.  ONLY the
          initial condition changes: u = 0, uniform p = 0.6, T = 1 + 3 (1/2)(1 - tanh(128 (r - 0.08))), r = |x - 1/2|,
          rho = p / (R T).  Start u0 = u(0), t0 = 0 (the 48 h_RK3 warm-up is sfc ref's, not done here).  Window: the
          old strong-heater physical window 3393 x h_RK3(H1_64) (lowq.CASES H1_64), W = round(T_phys / h_RK3).
  TGC_64  parent = TGVL (P3_physics_variety TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N64_t4.5/setup/
          case_TGV_k2_64.json + numerical_setup.json), ONLY the conductivity coefficient kappa0 changes (0.05 -> the
          rule below).  Spin-up t = 0 -> t0 = 1.2 by RK3 (integrators/baseline/rk3.make_rk3) on the PRODUCTION f
          (ctx16 operators, no smooth flux) at the constant step 1.2 / ceil(1.2 / h_RK3(kappa0, u(0))), finiteness
          guard every GUARD_EVERY steps (last clean + first bad dumped), resumable checkpoints.  h_RK3 of the case =
          recomputed at the spun-up state.  Window: the old TGV window 2000 x h_RK3(TGVL_64); W = round(T_phys / h);
          if 4 W > 4e6 (the reference's h/4 step count), W = 1e6 and the shortening is recorded.
  Numerics of both: the ctx16 S5 wiring builder (ctx16.make_ctx: e2_wrapper.build_residual + e6_core.Ops; the
  reconstruction swapped to the linear UPWIND5 in memory, as E17's LinState does for every E31 case incl. H1_64 and
  TGVL_64; limiters as in the setup file).  The heater: ctx16.State16 builds its residual with heater=False, so a
  State16 SUBCLASS (has_heater, residual(term set C) with heater=True = e6_state.State.residual's rule) is swapped in
  for the duration of make_ctx only (ctx16.py / e2_wrapper.py unchanged).
  h_RK3 = 0.9 x 2.51 / |lambda_max(J(u))|, 40 power iterations (seed 7001), on operators traced at dt = 1.0 -- the
  make_ctx rule; at a state other than the IC (_ctx_at) the same rule is re-applied there.

kappa0 rule (TGC; the brief's reading of the spec, recorded in the setup record): choose kappa0 so that the acoustic CFL
at dt = 100 h_RK3(kappa0) is 0.25 at u(0) (100 = TGVL's largest old rung dt / h_RK3).  acfl(dt) = smax(u) dt / min(dx)
(s5_run's definition).  k1 = TRIAL x acfl_100(TRIAL) / 0.25, k2 = k1 x acfl_100(k1) / 0.25, kappa0 = k2 rounded to 4
significant digits.  Refused when k1 or kappa0 is outside [0.5, 4.5].
Rungs (both): N = 4, then N <- max(round_half_up(1.4 N), N + 1) while acfl(T_window / N) > 0.5 at the start state; the
first rung with acfl <= 0.5 is included.  Registered in DESCENDING N (the foc / lowq registry convention).
Heat number per rung: r_cv = dt kappa_max sum_d 1/dx_d^2, kappa = lambda(T)/(rho c_v), r_cp = r_cv / gamma (lowq.heat_cfl's
formula, evaluated in numpy at the start state).
Stiffness ratio: lambda_diff = power iteration on the heat-only Jacobian (ops._jG), lambda_ac = power iteration on
J - J_G (convective + viscous; mu = 1e-6 so ~acoustic), both at the state, 40 iterations; also recorded:
lambda_max(J) / (smax / min dx).

API (ltj.py): LABELS, Refused, say, record_complete(root, label), setup(label, root) -> 0 (env LJC_DRY=1: CPU dry run,
setup_dry.json only, no spin-up, no start file), wire(root, labels), prices(label, price_root), build_case(label),
plus the pure rules (rung_rule, window_rule, kappa_calibrate, heat_number, register, ...) the laptop test uses.
"""
import copy
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
EXP = os.path.dirname(S5)
LABELS = ("SHV_64", "TGC_64")
GAMMA, RGAS = 5.0 / 3.0, 0.6
CV = RGAS / (GAMMA - 1.0)
N_GRID = 64

H1_SETUP = ("P2_point_explosion", "cases", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2", "runs",
            "N64_t1.2", "setup")
TGV_SETUP = ("P3_physics_variety", "cases", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "runs", "N64_t4.5", "setup")
SRC = {"SHV_64": dict(rel=H1_SETUP, case="case_Q10_64.json", family="heat", lam0=0.216, heater=True),
       "TGC_64": dict(rel=TGV_SETUP, case="case_TGV_k2_64.json", family="taylor_green", lam0=None, heater=False)}

# windows: the parents' step counts x their h_RK3 (lowq.CASES H1_64 h_rk3; TGVL_64 h_RK3 as stored in the repo,
# spec value 4.08015e-4)
H1_WIN, H1_H = 3393, 1.1148977326439335e-05
TGVL_WIN, TGVL_H = 2000, 4.0801502738578e-04
T_PHYS = {"SHV_64": H1_WIN * H1_H, "TGC_64": TGVL_WIN * TGVL_H}
REF_CAP, REF_SHORT = 4.0e6, 1000000            # TGC: 4 W > REF_CAP -> W = REF_SHORT
T0_TGC = 1.2
NPOWER, SEED = 40, 7001
H_FAC = 0.9 * 2.51
H_TOL = 1e-12                                  # rebuilt h_RK3 vs the record (relative)
IC_TOL = 1e-12                                 # JAX-Fluids u(0) vs the numpy IC (rel l2, max over fields)
N0, GROWTH, ACFL_STOP = 4, 1.4, 0.5
K_TRIAL, K_TARGET, K_REF_M, K_LO, K_HI = 1.5, 0.25, 100, 0.5, 4.5
START_RULE = "half2"                           # the parents' s5_run start rule (H1_64, TGVL_64); see report
GUARD_EVERY, CKPT_EVERY = 100, 5000
DRY_ENV = "LJC_DRY"
STOCK0 = "h4_%06d.npy" % 0
_CFG = {}
_ORIG = {}


class Refused(Exception):
    pass


def say(msg):
    print("[ljc %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------------------------------------------ paths / records
def case_dir(root, label):
    return os.path.join(root, label)


def record_path(root, label, dry=False):
    return os.path.join(case_dir(root, label), "setup_dry.json" if dry else "setup.json")


def stock_dir(root, label):
    return os.path.join(case_dir(root, label), "stock")


def setup_dir(root, label):
    return os.path.join(case_dir(root, label), "setup")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: repr(o))
        fh.write("\n")
    os.replace(tmp, p)


def load_record(root, label):
    p = record_path(root, label)
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def record_complete(root, label):
    r = load_record(root, label) if root else None
    return bool(r and r.get("complete") is True)


def src_dir(label):
    """the parent setup folder: this tree's experiments/ first, else INTEGRATORS_EXPERIMENTS (record says which)"""
    for base in (EXP, os.environ.get("INTEGRATORS_EXPERIMENTS")):
        if base:
            d = os.path.join(base, *SRC[label]["rel"])
            if os.path.isfile(os.path.join(d, SRC[label]["case"])):
                return d
    raise Refused("%s: parent setup %s not found" % (label, os.path.join(*SRC[label]["rel"])))


def load_src(label, d=None):
    d = d or src_dir(label)
    pc, pn = os.path.join(d, SRC[label]["case"]), os.path.join(d, "numerical_setup.json")
    with open(pc, encoding="utf-8") as fh:
        case = json.load(fh)
    with open(pn, encoding="utf-8") as fh:
        num = json.load(fh)
    return case, num, dict(dir=d, case=pc, num=pn, case_sha256=sha256_file(pc), num_sha256=sha256_file(pn))


# ------------------------------------------------------------------------------------------------ case dicts (pure)
def _lam(expr):
    return "lambda x, y, z: " + expr


def T_shv():
    r = "jnp.sqrt((x-0.5)**2 + (y-0.5)**2 + (z-0.5)**2)"
    return "(1.0 + 3.0*0.5*(1.0 - jnp.tanh(128.0*(%s - 0.08))))" % r


def shv_case(parent):
    """the Q10 heater case with ONLY the initial condition replaced (u = 0, p = 0.6, rho = p / (R T))"""
    c = copy.deepcopy(parent)
    c["initial_condition"] = {"rho": _lam("(0.6)/(%r*%s)" % (RGAS, T_shv())), "u": 0.0, "v": 0.0, "w": 0.0, "p": 0.6}
    return c


def kappa_string(k):
    return "lambda T: %r * T**3" % float(k)


def tgc_case(parent, kappa0):
    """the TGVL case with ONLY the conductivity coefficient replaced"""
    c = copy.deepcopy(parent)
    c["material_properties"]["transport"]["thermal_conductivity"]["value"] = kappa_string(kappa0)
    return c


def eval_ic(case, N=N_GRID):
    """numpy evaluation of the case's initial-condition strings at the cell centres of the unit box: rho, u, v, w, p, T"""
    import numpy as np
    xc = (np.arange(N) + 0.5) / N
    x, y, z = np.meshgrid(xc, xc, xc, indexing="ij")
    ic = case["initial_condition"]
    out = {}
    for k in ("rho", "u", "v", "w", "p"):
        v = ic[k]
        a = eval(v, {"jnp": np})(x, y, z) if isinstance(v, str) else float(v) + 0.0 * x
        out[k] = np.broadcast_to(a, x.shape).astype(np.float64)
    out["T"] = out["p"] / (out["rho"] * RGAS)
    return out


def conserved(prim):
    import numpy as np
    rho = prim["rho"]
    E = prim["p"] / (GAMMA - 1.0) + 0.5 * rho * (prim["u"] ** 2 + prim["v"] ** 2 + prim["w"] ** 2)
    return np.stack([rho, rho * prim["u"], rho * prim["v"], rho * prim["w"], E])


def primitives(u):
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    rho = a[0]
    vel = a[1:4] / rho
    p = (GAMMA - 1.0) * (a[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
    return rho, vel, p, p / (rho * RGAS)


def check_start(u, what):
    """finite, rho > 0, p > 0 everywhere, else Refused; returns the check record"""
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    fin = bool(np.all(np.isfinite(a)))
    if not fin:
        raise Refused("%s: the start state is not finite (STOP)" % what)
    rho, vel, p, T = primitives(a)
    out = dict(finite=fin, rho_min=float(rho.min()), rho_max=float(rho.max()), p_min=float(p.min()),
               p_max=float(p.max()), T_min=float(T.min()), T_max=float(T.max()),
               speed_max=float(np.sqrt(np.sum(vel * vel, axis=0)).max()))
    if not (out["rho_min"] > 0 and out["p_min"] > 0):
        raise Refused("%s: rho_min %r, p_min %r: not positive (STOP)" % (what, out["rho_min"], out["p_min"]))
    return out


def ic_rel_diff(u, case, N=N_GRID):
    import numpy as np
    ref = conserved(eval_ic(case, N))
    a = np.asarray(u, dtype=np.float64)
    out = {}
    for i, f in enumerate(("rho", "rho_u", "rho_v", "rho_w", "E")):
        n = float(np.linalg.norm(ref[i]))
        d = float(np.linalg.norm(a[i] - ref[i]))
        out[f] = d / n if n > 0 else d
    out["max"] = max(out.values())
    return out


# ------------------------------------------------------------------------------------------------ rules (pure)
def round_half_up(x):
    return int(math.floor(x + 0.5))


def acfl(acfl_per_dt, dt):
    return float(acfl_per_dt) * float(dt)


def rung_rule(T_window, acfl_per_dt, n0=N0, growth=GROWTH, stop=ACFL_STOP, nmax=100000):
    """N = n0, then N <- max(round(growth N), N + 1) while acfl(T_window / N) > stop; the first N with acfl <= stop is
    included.  Returns the N list ASCENDING (rungs() gives the registry order)."""
    out = [int(n0)]
    while acfl(acfl_per_dt, T_window / out[-1]) > stop:
        nxt = max(round_half_up(growth * out[-1]), out[-1] + 1)
        if nxt > nmax:
            raise Refused("rung rule: N %d exceeds %d before acfl <= %g" % (nxt, nmax, stop))
        out.append(nxt)
    return out


def heat_number(dt, kappa_max_cv, dx):
    r_cv = float(dt) * float(kappa_max_cv) * sum(1.0 / float(d) ** 2 for d in dx)
    return r_cv, r_cv / GAMMA


def rung_table(W, h, acfl_per_dt, kappa_max_cv, dx):
    T = W * h
    Ns = rung_rule(T, acfl_per_dt)
    rows = []
    for N in sorted(Ns, reverse=True):
        dt = T / N
        rcv, rcp = heat_number(dt, kappa_max_cv, dx)
        rows.append(dict(N=N, dt=dt, dt_over_h_rk3=W / float(N), acoustic_cfl=acfl(acfl_per_dt, dt), heat_r_cv=rcv,
                         heat_r_cp=rcp))
    return tuple(r["N"] for r in rows), rows


def window_rule(T_phys, h, cap=None):
    """W = round(T_phys / h); with cap (TGC): 4 W > REF_CAP -> W = REF_SHORT (recorded)"""
    W = round_half_up(T_phys / h)
    out = dict(T_phys=T_phys, W_full=W, ref_steps_full=4 * W, shortened=False)
    if cap and 4 * W > REF_CAP:
        W = REF_SHORT
        out["shortened"] = True
    out.update(W=W, T_window=W * h, ref_steps=4 * W)
    return out


def kappa_check(k, what):
    if not (K_LO <= k <= K_HI):
        raise Refused("TGC kappa0 rule: %s = %r is outside [%g, %g] (STOP this case)" % (what, k, K_LO, K_HI))
    return k


def kappa_calibrate(measure, trial=K_TRIAL, target=K_TARGET, final=True):
    """measure(kappa) -> acoustic CFL at dt = K_REF_M h_RK3(kappa) at u(0).  k1 = trial acfl(trial) / target,
    k2 = k1 acfl(k1) / target, kappa0 = k2 to 4 significant digits (final False: stop after measuring k1)."""
    c0 = float(measure(trial))
    k1 = kappa_check(trial * c0 / target, "k1")
    c1 = float(measure(k1))
    out = dict(trial=trial, acfl100_trial=c0, k1=k1, acfl100_k1=c1, target=target, ref_m=K_REF_M,
               rule="acfl(dt = %d h_RK3(kappa)) = smax(u(0)) dt / min dx; k1 = trial acfl(trial) / %g, k2 = k1 acfl(k1)"
                    " / %g, kappa0 = k2 to 4 significant digits; refused outside [%g, %g]" % (
                        K_REF_M, target, target, K_LO, K_HI))
    k2 = k1 * c1 / target
    out["k2"] = k2
    out["kappa0"] = kappa_check(float("%.4g" % k2), "kappa0")
    return out


def config_of(rec):
    """the registry entry of a complete setup record"""
    W, h = int(rec["window"]), float(rec["h_rk3"])
    rg = tuple(int(n) for n in rec["rungs"])
    if list(rg) != sorted(rg, reverse=True) or len(set(rg)) != len(rg):
        raise Refused("%s: the record's rungs %s are not strictly descending" % (rec.get("label"), rg))
    return dict(window=W, rungs=rg, words=rec["words"], dt=tuple(W * h / N for N in rg), h_rk3=h)


def register(recs, q_cases, f_lowq, f_all, f_part_of, base_dirs, stock_dirs, windows_allowed=None):
    """ADD the cases of recs ({label: record}) to the lowq / foc registries (nothing removed: ltj scopes) and point
    base_dirs at the stock folders; returns the new WINDOWS_ALLOWED tuple (or None)"""
    for lab, rec in recs.items():
        cfg = config_of(rec)
        q_cases[lab] = dict(cfg)
        f_lowq[lab] = dict(cfg)
        f_all[lab] = dict(cfg)
        f_part_of[lab] = "lowq"
        base_dirs[lab] = stock_dirs[lab]
    if windows_allowed is None:
        return None
    w = tuple(windows_allowed)
    return w + tuple(sorted({int(r["window"]) for r in recs.values()} - set(w)))


# ------------------------------------------------------------------------------------------------ jax side: contexts
def _jax():
    import nnj  # noqa: F401  FIRST (s5_run asserts jax is not imported yet)
    import jax
    jax.config.update("jax_enable_x64", True)
    for d in (os.path.join(S5, "code"),):
        if d not in sys.path:
            sys.path.insert(0, d)
    return jax


def write_setup_files(d, case, num):
    os.makedirs(d, exist_ok=True)
    out = {}
    for fn, obj in (("case.json", case), ("numerical_setup.json", num)):
        p = os.path.join(d, fn)
        wjson(p, obj)
        out[fn] = dict(path=p, sha256=sha256_file(p))
    return out


def _make_ctx(name, d, family, words, heater):
    """ctx16.make_ctx on the setup files under d; heater: a State16 subclass swapped in for this call only"""
    import ctx16
    ctx16.CASES16[name] = {"dir": d, "case": "case.json", "family": family, "name": words}
    orig = ctx16.State16
    if heater:
        class HeaterState16(orig):
            def __init__(self, *a, **k):
                orig.__init__(self, *a, **k)
                self.has_heater = True

            def residual(self, term_set, stable_tangent):
                from e2_wrapper import build_residual          # e6_state.State.residual's heater rule (set C only)
                return build_residual(self.case, self.num, term_set, self.lane_limiters, term_set == "C", self.t,
                                      self.h_rk3, stable_tangent=False)
        ctx16.State16 = HeaterState16
    try:
        cx = ctx16.make_ctx(name, N=N_GRID, npower=NPOWER)
    finally:
        ctx16.State16 = orig
    if bool(getattr(cx.S, "has_heater", False)) != bool(heater):
        raise Refused("%s: heater flag %s, wanted %s" % (name, getattr(cx.S, "has_heater", None), heater))
    if heater and cx.ops.RC.source_array() is None:
        raise Refused("%s: the heater forcing buffer is missing" % name)
    return cx


def _power(jv, u, n=NPOWER):
    import numpy as np
    import jax.numpy as jnp
    v = jnp.asarray(np.random.default_rng(SEED).standard_normal(u.shape))
    lam = 0.0
    for _ in range(int(n)):
        w = jv(u, v)
        nw = float(jnp.linalg.norm(w))
        lam = nw / float(jnp.linalg.norm(v))
        v = w / nw
    return lam


def _ctx_at(cx, u, t):
    """the context of cx rebuilt at the state u, time t, with h_RK3 recomputed THERE by make_ctx's rule (operators
    traced at dt = 1.0 for the power iteration, then rebuilt at the final h)"""
    import ctx16
    ctx16._paths()
    import e6_core as C
    import e6_scheme as S6
    import kcache
    import jax.numpy as jnp
    S = copy.copy(cx.S)
    S.case, S.num = copy.deepcopy(cx.S.case), copy.deepcopy(cx.S.num)
    S.u, S.t, S.h_rk3 = jnp.asarray(u), float(t), 1.0
    ops0 = C.Ops(S)
    lam = _power(ops0._jC, S.u)
    del ops0
    S.h_rk3 = H_FAC / lam
    ops = C.Ops(S)
    assert ops.sc is not None, ops.scalar_error
    C.install_temperature_jvp(ops.sc)
    kcache.new_context(ops)
    out = ctx16.Ctx16()
    out.case_name, out.N, out.S, out.ops = cx.case_name, cx.N, S, ops
    out.gas = (ops.sc.g, ops.sc.R)
    out.S6 = S6
    out.norm_weights = S6.Norm(S.u).w
    out.lambda_max = lam
    out.recon_info = cx.recon_info
    out.info = dict(cx.info, h_rk3=S.h_rk3, t0=S.t, lambda_max=lam,
                    declared="state = the spun-up start (t0 %r); h = 0.9 * 2.51 / |lambda_max| there" % S.t)
    return out


def _stiffness(cx, u, acfl_per_dt):
    lam_d = _power(cx.ops._jG, u)
    lam_a = _power(lambda uu, vv: cx.ops._jC(uu, vv) - cx.ops._jG(uu, vv), u)
    return dict(lambda_diff=lam_d, lambda_ac=lam_a, ratio_diff_over_ac=lam_d / lam_a,
                lambda_max_J=float(cx.lambda_max), acoustic_rate=float(acfl_per_dt),
                ratio_lambda_max_over_acoustic_rate=float(cx.lambda_max) / float(acfl_per_dt),
                rule="lambda_diff: 40 power iterations on the heat-only Jacobian (ops._jG); lambda_ac: on J - J_G "
                     "(convective + viscous, mu 1e-6) at the same state, seed 7001; lambda_max_J: the h_RK3 power "
                     "iteration (operators at dt 1.0); acoustic_rate = smax / min dx")


def _kappa_max_cv(u, lam0):
    import numpy as np
    rho, _, _, T = primitives(u)
    return float(np.max(lam0 * T ** 3 / (rho * CV)))


class _R31Lite:
    """stand-in for the E31 runner handle: the scheme norm and the stock folder (c 0 = the start state) only"""

    def __init__(self, cx, label, sdir):
        import types
        self.Z = types.SimpleNamespace(S6=types.SimpleNamespace(Norm=cx.S6.Norm))
        self.label, self.sdir, self.RES = label, sdir, None
        self.note = "new lean-job-1 case (ljc.py): no E31 runner; stock folder = the start state at c 0 only"

    def ref_path(self, name, c):
        if name != self.label or abs(c - round(c)) > 1e-9:
            return None
        p = os.path.join(self.sdir, "h4_%06d.npy" % int(round(c)))
        return p if os.path.exists(p) else None

    def ref_key(self, name):
        return None


class LJCase:
    """the case object the S5 drivers read: name, cx, N, prob, u0, t0, h, dx, smax, info, spec, R31"""

    def ref_state(self, c):
        return self.u0 if abs(c) < 1e-12 else None


def _case(label, cx, u0, t0, sdir, rec_like, cend=None):
    from integrators.rhs import jaxfluids_heat as JH
    import ctx16
    import jax
    import jax.numpy as jnp
    cs = LJCase()
    cs.name, cs.cx, cs.N = label, cx, N_GRID
    cs.u0, cs.t0, cs.h = jnp.asarray(u0), float(t0), float(cx.S.h_rk3)
    cs.prob = JH.Prob3D(cx, cx.norm_weights)
    cs.smax = ctx16.smax_fn(cx)
    cs.dx = [float(x) for x in cx.ops.sc.dx]
    W = int(rec_like["window"])
    rg = list(rec_like["rungs"])
    cs.spec = dict(M=[W / float(N) for N in rg[:2]], cend=float(cend or W), start=START_RULE, name=rec_like["words"])
    cs.R31 = _R31Lite(cx, label, sdir)
    cs.info = dict(cx.info, recon=cx.recon_info["flag"], label=label, N=N_GRID, h_rk3=cs.h, t0=cs.t0, dx=cs.dx,
                   context="ljc: ctx16.make_ctx (S5 wiring builder) at N=%d" % N_GRID, jax=jax.__version__,
                   context_note=cs.R31.note)
    return cs


# ------------------------------------------------------------------------------------------------ setup stage
def _prov(t1):
    import socket
    out = dict(wall_s=time.perf_counter() - t1, node=os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
               job=os.environ.get("SLURM_JOB_ID"), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    try:
        import hfa as H
        out["code_commit"] = H.code_commit()
    except Exception as e:                                       # record only
        out["code_commit"] = "unavailable: %s" % e
    return out


def _numbers(label, cx, u, kmax_lam0, W_rule):
    smax = float(__import__("ctx16").smax_fn(cx)(u))
    dx = [float(x) for x in cx.ops.sc.dx]
    rate = smax / min(dx)
    h = float(cx.S.h_rk3)
    win = window_rule(T_PHYS[label], h, cap=W_rule)
    rg, table = rung_table(win["W"], h, rate, _kappa_max_cv(u, kmax_lam0), dx)
    if not math.isfinite(smax):
        raise Refused("%s: smax at the start is not finite" % label)
    return dict(smax=smax, dx=dx, acfl_per_dt=rate, h=h, window=win, rungs=rg, table=table,
                kappa_max_cv=_kappa_max_cv(u, kmax_lam0))


def _print_numbers(label, nb, extra=""):
    say("%s: h_RK3 %.10g, W %d (T_window %.6g, ref steps %d%s)%s" % (
        label, nb["h"], nb["window"]["W"], nb["window"]["T_window"], nb["window"]["ref_steps"],
        ", SHORTENED" if nb["window"]["shortened"] else "", extra))
    for r in nb["table"]:
        say("  N %6d dt %.4e dt/h %9.2f acfl %.4f heat r_cv %.4g" % (r["N"], r["dt"], r["dt_over_h_rk3"],
                                                                     r["acoustic_cfl"], r["heat_r_cv"]))


def setup(label, root):
    if label not in LABELS:
        raise Refused("setup: %s is not one of %s" % (label, LABELS))
    dry = os.environ.get(DRY_ENV) == "1"
    if not dry and record_complete(root, label):
        say("setup %s: complete record exists, skip" % label)
        return 0
    t1 = time.perf_counter()
    _jax()
    rec = _setup_shv(root, dry) if label == "SHV_64" else _setup_tgc(root, dry)
    rec.update(_prov(t1))
    if dry:
        rec.update(complete=False, dry=True)
        wjson(record_path(root, label, dry=True), rec)
        say("setup %s DRY: all checks passed; %s" % (label, record_path(root, label, dry=True)))
        return 0
    rec.update(complete=True, dry=False)
    wjson(record_path(root, label), rec)
    say("setup %s: complete, %s" % (label, record_path(root, label)))
    return 0


def _save_start(root, label, u):
    import numpy as np
    p = os.path.join(stock_dir(root, label), STOCK0)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p[:-4] + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(u))
    os.replace(tmp, p)
    if not np.array_equal(np.load(p), np.asarray(u)):
        raise Refused("%s: the saved start file does not read back bit for bit" % label)
    return dict(path=p, sha256=sha256_file(p))


def _setup_shv(root, dry):
    label = "SHV_64"
    parent, num, src = load_src(label)
    case = shv_case(parent)
    words = "strong heater, variable density (u 0, uniform p 0.6, T 1 -> 4 hot core, rho = p / (R T), heater Q kept)"
    files = write_setup_files(setup_dir(root, label), case, num)
    cx = _make_ctx(label, setup_dir(root, label), SRC[label]["family"], words, heater=True)
    u0 = cx.S.u
    chk = check_start(u0, label)
    icd = ic_rel_diff(u0, case)
    if not icd["max"] <= IC_TOL:
        raise Refused("%s: JAX-Fluids u(0) differs from the numpy IC by %.3g (> %g)" % (label, icd["max"], IC_TOL))
    import numpy as np
    src_arr = np.asarray(cx.ops.RC.source_array())
    nb = _numbers(label, cx, u0, SRC[label]["lam0"], W_rule=False)
    _print_numbers(label, nb)
    rec = dict(label=label, words=words, h_rk3=nb["h"], h_rk3_repr=repr(nb["h"]), lambda_max=float(cx.lambda_max),
               window=nb["window"]["W"], window_rule=nb["window"], rungs=list(nb["rungs"]), rung_table=nb["table"],
               t0=float(cx.S.t), smax_start=nb["smax"], acfl_per_dt=nb["acfl_per_dt"], dx=nb["dx"],
               kappa_max_cv_start=nb["kappa_max_cv"], start_rule=START_RULE,
               ic_checks=dict(start=chk, u0_vs_numpy_ic=icd, tol=IC_TOL),
               heater=dict(installed=True, source_max=float(src_arr.max()), source_min=float(src_arr.min()),
                           forcing=case["forcings"]["custom_forcing"]["p"]),
               setup=dict(files=files, parent=src, recon=cx.recon_info),
               rules=dict(case="the H1 strong-heater setup verbatim except the initial condition (u 0, p 0.6, T = 1 + "
                               "3 (1/2)(1 - tanh(128 (r - 0.08))), rho = p / (R T))",
                          start="u0 = u(0), t0 = 0; the 48 h_RK3 warm-up is the sfc ref stage's",
                          window="W = round(%d x %r / h_RK3)" % (H1_WIN, H1_H),
                          rungs="N = 4, x1.4 (half-up, strictly increasing) while acfl(T_window / N) > 0.5 at the "
                                "start, the first acfl <= 0.5 included; acfl = smax(u0) dt / min dx",
                          heat="r_cv = dt kappa_max sum 1/dx^2, kappa = 0.216 T^3 / (rho c_v); r_cp = r_cv / gamma",
                          h_rk3="0.9 x 2.51 / |lambda_max(J(u0))|, 40 power iterations (ctx16.make_ctx)"))
    if not dry:
        rec["start"] = _save_start(root, label, u0)
    return rec


def _tgc_ctx(root, kappa, parent, num, sub):
    words = "conduction-dominated Taylor-Green (TGVL, kappa0 %r T^3)" % kappa
    d = os.path.join(case_dir(root, "TGC_64"), sub)
    files = write_setup_files(d, tgc_case(parent, kappa), num)
    return _make_ctx("TGC_64", d, SRC["TGC_64"]["family"], words, heater=False), files, words


def _spinup(root, cx, h0):
    """RK3 on the production f from u(0) to T0_TGC at dt = T0_TGC / n, n = ceil(T0_TGC / h0); guard every GUARD_EVERY
    steps (last clean + first bad dumped), checkpoints every CKPT_EVERY steps (resumed when they match n, dt, kappa)"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    n = int(math.ceil(T0_TGC / h0 - 1e-9))
    dt = T0_TGC / n
    sd = os.path.join(case_dir(root, "TGC_64"), "spinup")
    os.makedirs(sd, exist_ok=True)
    pj, pu = os.path.join(sd, "ckpt.json"), os.path.join(sd, "ckpt.npy")
    key = dict(n=n, dt_repr=repr(dt), kappa_src=str(cx.info.get("kappa")), h0_repr=repr(h0))
    k0, u = 0, cx.S.u
    if os.path.exists(pj) and os.path.exists(pu):
        try:
            ck = json.load(open(pj, encoding="utf-8"))
            if ck.get("key") == key and sha256_file(pu) == ck.get("sha256"):
                k0, u = int(ck["k"]), jnp.asarray(np.load(pu))
                say("TGC spin-up: resumed at step %d of %d" % (k0, n))
        except (OSError, ValueError, KeyError):
            k0, u = 0, cx.S.u
    step = RK.make_rk3(cx.ops._f, jit=jax.jit)
    clean, kc = u, k0
    t1 = time.perf_counter()
    for k in range(k0 + 1, n + 1):
        u = step(u, dt)
        if k % GUARD_EVERY == 0 or k == n:
            if not bool(jnp.all(jnp.isfinite(u))):
                np.save(os.path.join(sd, "last_clean_step%07d.npy" % kc), np.asarray(clean))
                np.save(os.path.join(sd, "first_bad_step%07d.npy" % k), np.asarray(u))
                raise Refused("TGC spin-up: non-finite at step %d (t %.6g); last clean step %d dumped" % (k, k * dt, kc))
            clean, kc = u, k
        if k % CKPT_EVERY == 0 and k < n:
            np.save(pu + ".tmp.npy", np.asarray(u))
            os.replace(pu + ".tmp.npy", pu)
            wjson(pj, dict(key=key, k=k, sha256=sha256_file(pu)))
            say("TGC spin-up: step %d / %d (%.0f s)" % (k, n, time.perf_counter() - t1))
    jax.block_until_ready(u)
    return u, dict(n=n, dt=dt, dt_repr=repr(dt), h0=h0, t0=T0_TGC, resumed_from=k0, wall_s=time.perf_counter() - t1,
                   guard_every=GUARD_EVERY,
                   rule="RK3 (integrators/baseline/rk3.make_rk3) on the PRODUCTION f (ctx16 operators at kappa0, "
                        "dt closed over = h_RK3(kappa0, u(0))), constant dt = %r / ceil(%r / h0), from u(0) at t 0" % (
                            T0_TGC, T0_TGC))


def _setup_tgc(root, dry):
    label = "TGC_64"
    parent, num, src = load_src(label)
    k_parent = parent["material_properties"]["transport"]["thermal_conductivity"]["value"]
    probes = {}

    def measure(k):
        cx, files, _ = _tgc_ctx(root, k, parent, num, os.path.join("calib", "k%.6g" % k))
        smax = float(__import__("ctx16").smax_fn(cx)(cx.S.u))
        rate = smax / min(float(x) for x in cx.ops.sc.dx)
        c = rate * K_REF_M * float(cx.S.h_rk3)
        probes[repr(k)] = dict(kappa=k, h_rk3=float(cx.S.h_rk3), lambda_max=float(cx.lambda_max), smax_u0=smax,
                               acfl100=c, files=files)
        say("TGC calibration: kappa %.6g h_RK3 %.6g acfl(100 h) %.4f" % (k, cx.S.h_rk3, c))
        probes["_last_cx"] = cx
        return c

    if dry:                                       # two lambda_max evaluations: trial and k1 (no kappa0 build)
        c0 = measure(K_TRIAL)
        k1 = kappa_check(K_TRIAL * c0 / K_TARGET, "k1")
        c1 = measure(k1)
        cal = dict(trial=K_TRIAL, acfl100_trial=c0, k1=k1, acfl100_k1=c1, k2=k1 * c1 / K_TARGET,
                   note="DRY: kappa0 not built; the u(0) numbers below are at k1 (the k1 context reused)")
        cal["kappa0"] = kappa_check(float("%.4g" % cal["k2"]), "kappa0")
        kap = k1
        cx, files = probes.pop("_last_cx"), probes[repr(k1)]["files"]
    else:
        cal = kappa_calibrate(measure)
        kap = cal["kappa0"]
        probes.pop("_last_cx")
        import gc
        gc.collect()
        cx, files, _ = _tgc_ctx(root, kap, parent, num, "setup")
    words = "conduction-dominated Taylor-Green (TGVL, kappa0 %r T^3)" % cal["kappa0"]
    tg = tgc_case(parent, kap)
    u_ic = cx.S.u
    chk0 = check_start(u_ic, label + " u(0)")
    icd = ic_rel_diff(u_ic, tg)
    if not icd["max"] <= IC_TOL:
        raise Refused("%s: JAX-Fluids u(0) differs from the numpy IC by %.3g (> %g)" % (label, icd["max"], IC_TOL))
    nb0 = _numbers(label, cx, u_ic, kap, W_rule=True)
    st0 = _stiffness(cx, u_ic, nb0["acfl_per_dt"])
    cfl100_k0 = nb0["acfl_per_dt"] * K_REF_M * nb0["h"]
    _print_numbers(label, nb0, extra=" [at u(0), kappa %.6g; acfl(100 h) %.4f; lambda_diff/lambda_ac %.4g; "
                                     "lambda_max/(smax/dx) %.4g]" % (kap, cfl100_k0, st0["ratio_diff_over_ac"],
                                                                     st0["ratio_lambda_max_over_acoustic_rate"]))
    say("TGC kappa0 %r (k1 %.6g, k2 %.6g)" % (cal["kappa0"], cal["k1"], cal["k2"]))
    rec = dict(label=label, words=words, kappa0=cal["kappa0"], kappa0_repr=repr(cal["kappa0"]), kappa_parent=k_parent,
               kappa_calibration=dict(cal, probes=probes, acfl100_at_kappa0_u0=cfl100_k0),
               at_u0=dict(numbers=nb0, stiffness=st0, start=chk0, u0_vs_numpy_ic=icd, tol=IC_TOL),
               setup=dict(files=files, parent=src, recon=cx.recon_info), start_rule=START_RULE)
    if dry:
        rec.update(h_rk3_u0=nb0["h"], window_u0=nb0["window"]["W"], rungs_u0=list(nb0["rungs"]),
                   note="DRY: no spin-up; the case numbers are at u(0), kappa k1")
        return rec
    u, spin = _spinup(root, cx, float(cx.S.h_rk3))
    chk = check_start(u, label + " spun-up start")
    cx2 = _ctx_at(cx, u, T0_TGC)
    nb = _numbers(label, cx2, u, kap, W_rule=True)
    st = _stiffness(cx2, u, nb["acfl_per_dt"])
    _print_numbers(label, nb, extra=" [at the spun-up start t0 %r]" % T0_TGC)
    rec.update(h_rk3=nb["h"], h_rk3_repr=repr(nb["h"]), lambda_max=float(cx2.lambda_max), window=nb["window"]["W"],
               window_rule=nb["window"], rungs=list(nb["rungs"]), rung_table=nb["table"], t0=T0_TGC,
               smax_start=nb["smax"], acfl_per_dt=nb["acfl_per_dt"], dx=nb["dx"], kappa_max_cv_start=nb["kappa_max_cv"],
               stiffness_start=st, spinup=spin, ic_checks=dict(start=chk, u0_ic=chk0, u0_vs_numpy_ic=icd, tol=IC_TOL),
               start=_save_start(root, label, u),
               rules=dict(case="the TGVL setup verbatim except the conductivity coefficient (%s -> %r T^3)" % (
                   k_parent, cal["kappa0"]), kappa0=cal["rule"],
                   start="spin-up t 0 -> %r (see spinup.rule); h_RK3 recomputed at the spun-up state" % T0_TGC,
                   window="W = round(%d x %r / h_RK3); 4 W > %g -> W = %d" % (TGVL_WIN, TGVL_H, REF_CAP, REF_SHORT),
                   rungs="N = 4, x1.4 (half-up, strictly increasing) while acfl(T_window / N) > 0.5 at the start, "
                         "the first acfl <= 0.5 included; acfl = smax(u0) dt / min dx",
                   heat="r_cv = dt kappa_max sum 1/dx^2, kappa = kappa0 T^3 / (rho c_v); r_cp = r_cv / gamma"))
    return rec


# ------------------------------------------------------------------------------------------------ rebuild from record
def build_case(label, cend=None):
    """the case from its complete setup record: start state = the saved file (sha-checked), h_RK3 rebuilt must equal
    the record's to H_TOL (relative), else Refused"""
    import numpy as np
    _jax()
    import jax.numpy as jnp
    root, rec = _CFG[label]["root"], _CFG[label]["rec"]
    st = rec["start"]
    if sha256_file(st["path"]) != st["sha256"]:
        raise Refused("%s: the start file %s changed since setup" % (label, st["path"]))
    for f in rec["setup"]["files"].values():
        if sha256_file(f["path"]) != f["sha256"]:
            raise Refused("%s: setup file %s changed since setup" % (label, f["path"]))
    d = os.path.dirname(rec["setup"]["files"]["case.json"]["path"])
    u_st = np.load(st["path"])
    cx = _make_ctx(label, d, SRC[label]["family"], rec["words"], heater=SRC[label]["heater"])
    if label == "SHV_64":
        if not np.array_equal(np.asarray(cx.S.u), u_st):
            raise Refused("%s: the rebuilt u(0) is not the stored start state bit for bit" % label)
    else:
        cx = _ctx_at(cx, jnp.asarray(u_st), float(rec["t0"]))
    h, hr = float(cx.S.h_rk3), float(rec["h_rk3"])
    if not abs(h - hr) <= H_TOL * hr:
        raise Refused("%s: rebuilt h_RK3 %r differs from the record's %r by more than %g (relative)" % (
            label, h, hr, H_TOL))
    cs = _case(label, cx, u_st, rec["t0"], stock_dir(root, label), rec, cend)
    cs.info.update(h_rk3_record=hr, setup_record=record_path(root, label), start_sha256=st["sha256"],
                   kappa0=rec.get("kappa0"))
    return cs


# ------------------------------------------------------------------------------------------------ wiring
def _stack():
    for d in (os.path.join(S5, "smooth_flux_cmp", "code"), CODE):
        if d not in sys.path:
            sys.path.insert(0, d)
    import sfc as S
    return S, S.F, S.H, S.Q


def case_of_x(name, cend=None):
    import nnj as NJ
    if name not in _CFG:
        return _ORIG["case_of"](name, cend)
    if name not in NJ._CASE:
        if NJ._CASE:
            raise RuntimeError("one case per process: have %s, asked %s" % (list(NJ._CASE), name))
        cs = build_case(name, cend)
        _, F, _, Q = _stack()
        for reg in (Q.CASES, F.LOWQ, F.ALL):      # the built value (sfc.ref checks 1e-15 against Q.CASES)
            if name in reg:
                reg[name]["h_rk3"] = float(cs.h)
        NJ._CASE[name] = cs
    return NJ._CASE[name]


def refs_json_check_x(case):
    if getattr(case, "name", None) in _CFG:
        return dict(path=None, note=case.R31.note)
    return _ORIG["refs_json_check"](case)


def stock_samples_x(dirs, T):
    """sfc.stock_samples for the new cases: only c 0 (the start state) exists -> [(0, path)] (alpha0 = the wave speed
    at the start, a RECORD only for the smooth-speed flux); every other case -> sfc's own"""
    mine = {os.path.realpath(c["stock"]) for c in _CFG.values()}
    if dirs and os.path.realpath(dirs[0]) in mine:
        p = os.path.join(dirs[0], STOCK0)
        if not os.path.exists(p):
            raise Refused("no start file %s" % p)
        return [(0, p)]
    return _ORIG["stock_samples"](dirs, T)


def wire(root, labels):
    """ADD the complete-record cases to the registries and install the case / refs.json / stock-sample hooks (call
    BEFORE sfc.patch, which captures nnj.case_of)"""
    import nnj as NJ                                    # FIRST (no jax before it)
    S, F, H, Q = _stack()
    recs = {}
    for lab in labels:
        if lab not in LABELS:
            raise Refused("wire: %s is not one of %s" % (lab, LABELS))
        rec = load_record(root, lab)
        if not (rec and rec.get("complete") is True):
            raise Refused("wire: %s has no complete setup record under %s" % (lab, root))
        recs[lab] = rec
    sd = {lab: stock_dir(root, lab) for lab in recs}
    w = register(recs, Q.CASES, F.LOWQ, F.ALL, F.PART_OF, H.BASE_DIRS, sd, H.WINDOWS_ALLOWED)
    H.WINDOWS_ALLOWED = w
    for lab, rec in recs.items():
        _CFG[lab] = dict(root=root, rec=rec, stock=sd[lab], cfg=config_of(rec))
    if not _ORIG:
        _ORIG.update(case_of=NJ.case_of, refs_json_check=H.refs_json_check, stock_samples=S.stock_samples)
        NJ.case_of = case_of_x
        H.refs_json_check = refs_json_check_x
        S.stock_samples = stock_samples_x
    for lab in recs:
        if F.win_of(lab) != int(recs[lab]["window"]) or tuple(F.ALL[lab]["rungs"]) != tuple(recs[lab]["rungs"]):
            raise Refused("wire: %s registry readback differs from the record" % lab)
    say("wired %s from %s" % (sorted(recs), root))


# ------------------------------------------------------------------------------------------------ prices
def prices(label, price_root):
    """the L40S price table at the start state under the PRODUCTION f (the case built directly, never through sfc's
    smooth-flux dispatcher), dt = the middle rung's; skipped when it exists"""
    _jax()
    from integrators.tools import prices3d as PZ, ledger3d as LG
    import c3d
    import nnj as NJ
    if label not in _CFG:
        root = os.environ.get("LTJ_CASE_ROOT")
        if not root:
            raise Refused("prices %s: not wired and LTJ_CASE_ROOT is not set" % label)
        if not _ORIG:
            wire(root, [label])
        else:
            rec = load_record(root, label)
            if not (rec and rec.get("complete") is True):
                raise Refused("prices %s: no complete setup record" % label)
            _CFG[label] = dict(root=root, rec=rec, stock=stock_dir(root, label), cfg=config_of(rec))
    gpu = PZ.gpu_model()
    path = LG.price_table_path(price_root, label, N_GRID, gpu)
    if os.path.exists(path):
        say("prices %s: table %s exists" % (label, path))
        return 0
    case = build_case(label)
    rsol = case.cx.ops.RC.ss.convective_flux_solver.riemann_solver
    if getattr(rsol, "_sfc_d", None) is not None or getattr(rsol, "_sfc_alpha0", None) is not None:
        raise Refused("prices %s: a smooth flux is installed (production f required)" % label)
    fl = NJ.fields_of(case)
    cfg = _CFG[label]["cfg"]
    rg = cfg["rungs"]
    dt = cfg["window"] * float(case.h) / rg[len(rg) // 2]
    extra = c3d.price_extras(dict(prob=case.prob, u0=case.u0, fields=fl, dt=dt, h_rk3=float(case.h)), [])
    p, res = PZ.build_price_table(case.prob, case.u0, dt, label, N_GRID, price_root, fields=fl, extra=extra,
                                  note="lean job 1 ljc: new case %s, production f at the start state, dt = middle "
                                       "rung" % label,
                                  state=dict(t=float(case.t0), rule="the setup record's start state"))
    say("prices %s: table %s (f %.4g s)" % (label, p, res.get("f", float("nan"))))
    return 0
