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
          rule below).  Spin-up(s) t = 0 -> t0 = 1.2 by RK3 (integrators/baseline/rk3.make_rk3) on the PRODUCTION f
          (ctx16 operators, no smooth flux) at the constant step 1.2 / ceil(1.2 / h_RK3(kappa, u(0))), finiteness
          guard every GUARD_EVERY steps (last clean + first bad dumped), resumable checkpoints + reusable final state
          per kappa.  h_RK3 of the case = recomputed at the spun-up state; every process carries the RECORD's h_RK3
          bit for bit (rebuilt h within 1e-12, then pinned; sfc.apply_smooth compares h exactly).  Window: the old
          TGV window 2000 x h_RK3(TGVL_64); W = round(T_phys / h); if 4 W > 4e6 (the reference's h/4 step count), W = 1e6 and the shortening is recorded.
  Numerics of both: the ctx16 S5 wiring builder (ctx16.make_ctx: e2_wrapper.build_residual + e6_core.Ops; the
  reconstruction swapped to the linear UPWIND5 in memory, as E17's LinState does for every E31 case incl. H1_64 and
  TGVL_64; limiters as in the setup file).  The heater: ctx16.State16 builds its residual with heater=False, so a
  State16 SUBCLASS (has_heater, residual(term set C) with heater=True = e6_state.State.residual's rule) is swapped in
  for the duration of make_ctx only (ctx16.py / e2_wrapper.py unchanged).
  h_RK3 = 0.9 x 2.51 / |lambda_max(J(u))|, 40 power iterations (seed 7001), on operators traced at dt = 1.0 -- the
  make_ctx rule; at a state other than the IC (_ctx_at) the same rule is re-applied there.

kappa0 rule (TGC; the brief's reading of the spec + the review fix, recorded in the setup record): choose kappa0 so
that the acoustic CFL at dt = 100 h_RK3(kappa0) is 0.25 AT THE DEVELOPED START (100 = TGVL's largest old rung dt /
h_RK3); acfl(dt) = smax(u) dt / min(dx) (s5_run's definition).  (a) one spin-up from u(0) to t0 = 1.2 at the trial
kappa 1.5; (b) at that spun-up state (contexts rebuilt there, only kappa swapped): k1 = 1.5 acfl_100(1.5) / 0.25,
k2 = k1 acfl_100(k1) / 0.25, kappa0 = k2 to 4 significant digits; (c) kappa0 within 1 % of the trial -> kappa0 = the
trial and the trial spin-up is the start; else a second spin-up from u(0) at kappa0 and h_RK3 recomputed there;
(d) acfl_100 at the final start recorded, flagged (not refused) when more than 10 % from 0.25.  Refused when k1 or
kappa0 is outside [0.5, 4.5].  LJC_DRY=1: calibrated at u(0) (no spin-up), the band recorded, never refused.
Rungs (both): N = 4, then N <- max(round_half_up(1.4 N), N + 1) while acfl(T_window / N) > 0.5 at the start state; the
first rung with acfl <= 0.5 is included.  Registered in DESCENDING N (the foc / lowq registry convention).
Heat number per rung: r_cv = dt kappa_max sum_d 1/dx_d^2, kappa = lambda(T)/(rho c_v), r_cp = r_cv / gamma (lowq.heat_cfl's
formula, evaluated in numpy at the start state).
Stiffness ratio: lambda_diff = power iteration on the heat-only Jacobian (ops._jG), lambda_ac = power iteration on
J - J_G (convective + viscous; mu = 1e-6 so ~acoustic), both at the state, 40 iterations; also recorded:
lambda_max(J) / (smax / min dx).

  SHC_64  (8 Nov, Sanaa: "for the low q cases, let's also add the strong heater ... but with the constant density
          version"; strong_heater_const/LOG.md) = the parent H1 case VERBATIM (deepcopy, nothing changed: rho 1, u 0,
          p = 0.6 (1e-3 + 0.999 (1/2)(1 - tanh(128 (r - 0.08)))), the same heater, kappa, mu, gamma, R, limiters).
          Everything else is SHV_64's code path (start u(0), t0 0, h_RK3 rule, window T_PHYS, rung table, heater check);
          the setup record also carries ic_numbers (background / core p and T, sound speed, kappa, diffusivity, h_RK3 vs
          the stored H1_64 h_rk3).  SHV_64's record content is unchanged (shv_case, words, keys, values).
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
LABELS = ("SHV_64", "TGC_64", "SHC_64")
HEATERS = ("SHV_64", "SHC_64")                 # the strong-heater cases (one code path; SHC = the parent IC)
GAMMA, RGAS = 5.0 / 3.0, 0.6
CV = RGAS / (GAMMA - 1.0)
N_GRID = 64

H1_SETUP = ("P2_point_explosion", "cases", "blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2", "runs",
            "N64_t1.2", "setup")
TGV_SETUP = ("P3_physics_variety", "cases", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6", "runs", "N64_t4.5", "setup")
SRC = {"SHV_64": dict(rel=H1_SETUP, case="case_Q10_64.json", family="heat", lam0=0.216, heater=True),
       "TGC_64": dict(rel=TGV_SETUP, case="case_TGV_k2_64.json", family="taylor_green", lam0=None, heater=False)}
SRC["SHC_64"] = dict(SRC["SHV_64"])            # the same parent, family, kappa law, heater

# windows: the parents' step counts x their h_RK3 (lowq.CASES H1_64 h_rk3; TGVL_64 h_RK3 as stored in the repo,
# spec value 4.08015e-4)
H1_WIN, H1_H = 3393, 1.1148977326439335e-05
TGVL_WIN, TGVL_H = 2000, 4.0801502738578e-04
T_PHYS = {"SHV_64": H1_WIN * H1_H, "TGC_64": TGVL_WIN * TGVL_H}
T_PHYS["SHC_64"] = T_PHYS["SHV_64"]            # the old strong-heater physical window
REF_CAP, REF_SHORT = 4.0e6, 1000000            # TGC: 4 W > REF_CAP -> W = REF_SHORT
T0_TGC = 1.2
NPOWER, SEED = 40, 7001
H_FAC = 0.9 * 2.51
H_TOL = 1e-12                                  # rebuilt h_RK3 vs the record (relative)
IC_TOL = 1e-12                                 # JAX-Fluids u(0) vs the numpy IC (rel l2, max over fields)
N0, GROWTH, ACFL_STOP = 4, 1.4, 0.5
FINE_M0, ACFL_MAX = 16, 1.5                    # trimmed ladder (Sanaa, 6 Nov): fine rungs from dt = 16 h_RK3; drop CFL > 1.5
K_TRIAL, K_TARGET, K_REF_M, K_LO, K_HI = 1.5, 0.25, 100, 0.5, 4.5
K_SAME = 0.01                                  # kappa0 within 1 % of the trial: no second spin-up
K_FLAG = 0.1                                   # acfl(100 h) at the final start > 10 % off 0.25: flagged
RUNG_WORDS = ("TRIMMED ladder (Sanaa, 6 Nov): fine rungs dt_k = 16 x 1.4^k h_RK3, k = 0, 1, ..., the step count N_k = "
              "round_half_up(W / (16 x 1.4^k)) over the window (duplicates dropped, dt = T_window / N_k), up to and "
              "including the first rung with acfl >= 0.5; UNION with the coarse rungs of the first build (N = 4, x1.4 "
              "while acfl(T_window / N) > 0.5, the first acfl <= 0.5 included); every rung with acfl > 1.5 dropped; "
              "acfl = smax(u0) dt / min dx at the start (pre-warm-up)")
START_RULE = "half2"                           # the parents' s5_run start rule (H1_64, TGVL_64)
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
    """a complete setup record built under THIS rung rule (a record of the first, coarse-only build is refused: it
    would silently wire the old ladder)"""
    r = load_record(root, label) if root else None
    if not (r and r.get("complete") is True):
        return False
    if (r.get("rules") or {}).get("rungs") != RUNG_WORDS:          # RECORD ONLY (Sanaa 7 Nov)
        say("WARN (record only): %s: the setup record under %s was built under another rung rule (%r)" % (
            label, root, str((r.get("rules") or {}).get("rungs"))[:80]))
    return True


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


def shc_case(parent):
    """the Q10 heater case VERBATIM (constant density rho 1; nothing replaced)"""
    return copy.deepcopy(parent)


CASE_OF = {"SHV_64": shv_case, "SHC_64": shc_case}
WORDS = {"SHV_64": "strong heater, variable density (u 0, uniform p 0.6, T 1 -> 4 hot core, rho = p / (R T), heater Q "
                   "kept)",
         "SHC_64": "strong heater, constant density (the H1 strong heater verbatim: rho 1, u 0, p = 0.6 (1e-3 + 0.999 "
                   "(1/2)(1 - tanh(128 (r - 0.08)))), T 1e-3 -> 1 hot core, heater Q kept)"}
CASE_WORDS = {"SHV_64": "the H1 strong-heater setup verbatim except the initial condition (u 0, p 0.6, T = 1 + 3 (1/2)(1 - "
                        "tanh(128 (r - 0.08))), rho = p / (R T))",
              "SHC_64": "the H1 strong-heater setup VERBATIM (constant density rho 1, u 0, p = 0.6 (1e-3 + 0.999 (1/2)(1 - "
                        "tanh(128 (r - 0.08)))); nothing changed)"}


SHC_H_RULE = "fixed_stored_H1_64"
SHC_H_WORDS = ("FIXED to the stored H1_64 h_RK3 %r (lowq.CASES H1_64, measured on the hot state of the original strong "
               "heater; Sanaa 8 Nov), not measured at u(0): at u(0) the core is T = 1 and the measured h (dry run: "
               "1.7367e-4) gives only W = 218 / 6 rungs, and the heater heats the core so the u(0) h may be outside RK3 "
               "stability for the reference's h/2 leg over the window; the stored hot-state h keeps the original window "
               "%d h_RK3 and the finer ladder.  The u(0) measurement (0.9 x 2.51 / |lambda_max(J(u0))|, 40 power "
               "iterations) is recorded as h_rk3_measured_u0 / lambda_max_u0 only" % (H1_H, H1_WIN))


def ic_numbers(u, lam0, h, gamma=GAMMA, rgas=RGAS, h_parent=H1_H, N=N_GRID):
    """record only (SHC_64): background (the corner cell (0, 0, 0)) and core (cell (N/2, N/2, N/2), next to 1/2) p, T,
    rho; min / max of p, T, rho, the sound speed c = sqrt(gamma p / rho), kappa = lam0 T^3 and the thermal diffusivity
    kappa / (rho c_v); h_RK3 / the stored H1_64 h_rk3 (lowq.CASES)"""
    import numpy as np
    a = np.asarray(u, dtype=np.float64)
    rho = a[0]
    vel = a[1:4] / rho
    p = (gamma - 1.0) * (a[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
    T = p / (rho * rgas)
    c = np.sqrt(gamma * p / rho)
    kap = lam0 * T ** 3
    dif = kap / (rho * rgas / (gamma - 1.0))
    i0, ic = (0, 0, 0), (N // 2, N // 2, N // 2)

    def mm(x):
        return dict(min=float(x.min()), max=float(x.max()))
    return dict(background=dict(cell=list(i0), p=float(p[i0]), T=float(T[i0]), rho=float(rho[i0])),
                core=dict(cell=list(ic), p=float(p[ic]), T=float(T[ic]), rho=float(rho[ic])),
                p=mm(p), T=mm(T), rho=mm(rho), sound_speed=mm(c), kappa=mm(kap), thermal_diffusivity=mm(dif),
                h_rk3=float(h), h_rk3_stored_H1_64=float(h_parent), h_rk3_over_stored_H1_64=float(h) / float(h_parent),
                rule="at u(0): background = cell (0, 0, 0) (corner), core = cell (N/2, N/2, N/2); c = sqrt(gamma p / rho); "
                     "kappa = %r T^3; diffusivity = kappa / (rho c_v), c_v = R / (gamma - 1); h ratio = the recomputed "
                     "h_RK3 / lowq.CASES H1_64 h_rk3 %r (the window follows the recomputed h)" % (lam0, h_parent))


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


def rung_rule_h(W, T_window, acfl_per_dt, m0=N0, growth=GROWTH, stop=ACFL_STOP, kmax=200):
    """dt_k = m0 growth^k h_RK3 -> N_k = round_half_up(W / (m0 growth^k)) steps over the window (N >= 1, duplicates
    dropped), k = 0, 1, ... up to and including the first N_k with acfl(T_window / N_k) >= stop.  ASCENDING N list."""
    out = []
    for k in range(kmax + 1):
        N = max(1, round_half_up(float(W) / (m0 * growth ** k)))
        if N not in out:
            out.append(N)
        if acfl(acfl_per_dt, T_window / N) >= stop or N == 1:
            return sorted(out)
    raise Refused("rung rule (h units): acfl %g not reached within %d rungs" % (stop, kmax))


def heat_number(dt, kappa_max_cv, dx):
    r_cv = float(dt) * float(kappa_max_cv) * sum(1.0 / float(d) ** 2 for d in dx)
    return r_cv, r_cv / GAMMA


def rung_table(W, h, acfl_per_dt, kappa_max_cv, dx):
    T = W * h
    Ns = sorted(set(rung_rule(T, acfl_per_dt)) | set(rung_rule_h(W, T, acfl_per_dt, m0=FINE_M0)))
    Ns = [N for N in Ns if not acfl(acfl_per_dt, T / N) > ACFL_MAX]
    if not Ns:
        raise Refused("rung table: every rung has acfl > %g" % ACFL_MAX)
    if min(Ns) < 3:
        raise Refused("rung table: N %d < 3 (hfa refuses a rung below 3 steps)" % min(Ns))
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


def kappa_calibrate(measure, trial=K_TRIAL, target=K_TARGET, refuse=True):
    """measure(kappa) -> acoustic CFL at dt = K_REF_M h_RK3(kappa) at the calibration state.  k1 = trial acfl(trial) /
    target, k2 = k1 acfl(k1) / target, k2r = k2 to 4 significant digits; kappa0 = trial when |k2r - trial| <= K_SAME
    trial (no second spin-up), else k2r (respin True).  refuse: k1 and kappa0 outside [K_LO, K_HI] -> Refused; refuse
    False (dry run): recorded only (in_band flags)."""
    c0 = float(measure(trial))
    k1 = trial * c0 / target
    if refuse:
        kappa_check(k1, "k1")
    c1 = float(measure(k1))
    k2 = k1 * c1 / target
    k2r = float("%.4g" % k2)
    respin = abs(k2r - trial) > K_SAME * trial
    kappa0 = k2r if respin else trial
    if refuse:
        kappa_check(kappa0, "kappa0")
    return dict(trial=trial, acfl100_trial=c0, k1=k1, acfl100_k1=c1, k2=k2, k2_rounded=k2r, kappa0=kappa0,
                respin=respin, target=target, ref_m=K_REF_M, refused_outside_band=bool(refuse),
                in_band=dict(k1=K_LO <= k1 <= K_HI, kappa0=K_LO <= kappa0 <= K_HI),
                rule="acfl(dt = %d h_RK3(kappa)) = smax(u) dt / min dx at the calibration state; k1 = trial acfl(trial)"
                     " / %g, k2 = k1 acfl(k1) / %g, kappa0 = k2 to 4 significant digits, = the trial when within %g %% "
                     "of it; refused outside [%g, %g]" % (K_REF_M, target, target, 100 * K_SAME, K_LO, K_HI))


def acfl100_flag(c, target=K_TARGET, tol=K_FLAG):
    """record-only flag: the final start's acfl(100 h_RK3) more than tol (relative) from the target"""
    return dict(acfl100=c, target=target, rel_dev=abs(c - target) / target, flagged=abs(c - target) > tol * target,
                tol=tol)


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


def _rebuild_ops(cx, h):
    """cx's operators rebuilt on the same state at h_RK3 = h exactly (the residual closes over dt)"""
    import ctx16
    ctx16._paths()
    import e6_core as C
    import kcache
    cx.S.h_rk3 = float(h)
    ops = C.Ops(cx.S)
    assert ops.sc is not None, ops.scalar_error
    C.install_temperature_jvp(ops.sc)
    kcache.new_context(ops)
    cx.ops = ops
    cx.info = dict(cx.info, h_rk3=cx.S.h_rk3)
    return cx


def _ctx_at(cx, u, t, h_pin=None):
    """the context of cx rebuilt at the state u, time t, with h_RK3 recomputed THERE by make_ctx's rule (operators
    traced at dt = 1.0 for the power iteration).  h_pin: the measured h must equal it to H_TOL (relative), else
    Refused, and the final operators are built at h_pin EXACTLY (sfc.apply_smooth compares h bit for bit)"""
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
    h_meas = H_FAC / lam
    if h_pin is not None:
        hp = float(h_pin)
        if not abs(h_meas - hp) <= H_TOL * hp:
            raise Refused("%s: h_RK3 %r at the start differs from the record's %r by more than %g (relative)" % (
                cx.case_name, h_meas, hp, H_TOL))
        S.h_rk3 = hp
    else:
        S.h_rk3 = h_meas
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
    out.info = dict(cx.info, h_rk3=S.h_rk3, h_rk3_measured=h_meas, t0=S.t, lambda_max=lam,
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
    rec = _setup_heater(label, root, dry) if label in HEATERS else _setup_tgc(root, dry)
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


def _heater_check(arr, N=N_GRID, label="SHV_64"):
    """the heater buffer: (5, N, N, N) with only the energy row non-zero and its max = 8.36 exp(-3 / (128^2 0.005))
    (the 8 cell centres nearest 1/2, |x - 1/2|^2 = 3 (1/128)^2 at N = 64) to 1e-12 rel, else Refused.  Another layout:
    the values are recorded, verified False (no gate)."""
    import numpy as np
    a = np.asarray(arr, dtype=np.float64)
    xc = (np.arange(N) + 0.5) / N
    x, y, z = np.meshgrid(xc, xc, xc, indexing="ij")
    q = 8.36 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) / 0.005)
    want = 8.36 * math.exp(-3.0 / ((2.0 * N) ** 2 * 0.005))
    out = dict(shape=list(a.shape), expected_energy_max=want, absmax_per_row=None, verified=False)
    if a.shape == (5, N, N, N):
        out["absmax_per_row"] = [float(np.abs(a[i]).max()) for i in range(5)]
        out["energy_max"] = float(a[4].max())
        out["energy_max_rel_dev"] = abs(out["energy_max"] - want) / want
        out["energy_field_rel_l2_vs_formula"] = float(np.linalg.norm(a[4] - q) / np.linalg.norm(q))
        if not (all(v == 0.0 for v in out["absmax_per_row"][:4]) and out["energy_max_rel_dev"] <= 1e-12):
            raise Refused("%s: heater buffer is not the Q10 source in the energy row only: %s" % (label, out))
        out["verified"] = True
    else:
        out.update(absmax=float(np.abs(a).max()), note="layout is not (5, N, N, N): values recorded, not verified")
    return out


def _setup_shv(root, dry):
    return _setup_heater("SHV_64", root, dry)


def _setup_heater(label, root, dry):
    """SHV_64 (record content unchanged) and SHC_64 (the parent verbatim; + ic_numbers): one code path"""
    if label not in HEATERS:
        raise Refused("_setup_heater: %s is not one of %s" % (label, HEATERS))
    parent, num, src = load_src(label)
    case = CASE_OF[label](parent)
    words = WORDS[label]
    files = write_setup_files(setup_dir(root, label), case, num)
    cx = _make_ctx(label, setup_dir(root, label), SRC[label]["family"], words, heater=True)
    u0 = cx.S.u
    if label == "SHC_64":                         # Sanaa 8 Nov: h FIXED to the stored H1_64 h; u(0) h recorded only
        h_u0, lam_u0 = float(cx.S.h_rk3), float(cx.lambda_max)
        _rebuild_ops(cx, H1_H)
        if float(cx.S.h_rk3) != H1_H:
            raise Refused("%s: the context h_RK3 %r is not the fixed H1_64 h %r" % (label, cx.S.h_rk3, H1_H))
        say("%s: h_RK3 FIXED to the stored H1_64 h %r (measured at u(0): %r, lambda_max %.6g; ratio %.4g)" % (
            label, H1_H, h_u0, lam_u0, h_u0 / H1_H))
    chk = check_start(u0, label)
    icd = ic_rel_diff(u0, case)
    if not icd["max"] <= IC_TOL:
        raise Refused("%s: JAX-Fluids u(0) differs from the numpy IC by %.3g (> %g)" % (label, icd["max"], IC_TOL))
    heat = _heater_check(cx.ops.RC.source_array(), label=label)
    nb = _numbers(label, cx, u0, SRC[label]["lam0"], W_rule=False)
    lam_final = _power(cx.ops._jC, u0)
    _print_numbers(label, nb)
    rec = dict(label=label, words=words, h_rk3=nb["h"], h_rk3_repr=repr(nb["h"]), lambda_max=float(cx.lambda_max),
               window=nb["window"]["W"], window_rule=nb["window"], rungs=list(nb["rungs"]), rung_table=nb["table"],
               t0=float(cx.S.t), smax_start=nb["smax"], acfl_per_dt=nb["acfl_per_dt"], dx=nb["dx"],
               kappa_max_cv_start=nb["kappa_max_cv"], start_rule=START_RULE,
               ic_checks=dict(start=chk, u0_vs_numpy_ic=icd, tol=IC_TOL),
               heater=dict(heat, installed=True, forcing=case["forcings"]["custom_forcing"]["p"]),
               lambda_max_final_ops=lam_final, interpretations=_interp(label),
               setup=dict(files=files, parent=src, recon=cx.recon_info),
               rules=dict(case=CASE_WORDS[label],
                          start="u0 = u(0), t0 = 0; the 48 h_RK3 warm-up is the sfc ref stage's",
                          window="W = round(%d x %r / h_RK3)" % (H1_WIN, H1_H),
                          rungs=RUNG_WORDS,
                          heat="r_cv = dt kappa_max sum 1/dx^2, kappa = 0.216 T^3 / (rho c_v); r_cp = r_cv / gamma",
                          h_rk3="0.9 x 2.51 / |lambda_max(J(u0))|, 40 power iterations (ctx16.make_ctx)"))
    if label == "SHC_64":                         # SHV_64's record keys unchanged
        if nb["window"]["W"] != H1_WIN or nb["h"] != H1_H or repr(nb["h"]) != repr(H1_H):
            raise Refused("%s: fixed h %r must give W = %d exactly (got W %s, h %r)" % (label, H1_H, H1_WIN,
                                                                                     nb["window"]["W"], nb["h"]))
        rec.update(h_rule=SHC_H_RULE, h_rk3_measured_u0=h_u0, h_rk3_measured_u0_repr=repr(h_u0), lambda_max_u0=lam_u0,
                   h_rk3_measured_u0_over_fixed=h_u0 / H1_H)
        rec["rules"]["h_rk3"] = SHC_H_WORDS
        icn = rec["ic_numbers"] = ic_numbers(u0, SRC[label]["lam0"], h_u0)
        icn.update(h_rk3_measured_u0=h_u0, h_rk3_used=H1_H, h_rule=SHC_H_RULE,
                   note="h_rk3 / h_rk3_over_stored_H1_64 = the u(0) MEASUREMENT (record only); the case uses h_rk3_used")
        say("%s: IC background p %.6g T %.6g, core p %.6g T %.6g; c %.4g .. %.4g; kappa %.4g .. %.4g; diffusivity %.4g .. "
            "%.4g; h_RK3 IN USE %r (fixed, stored H1_64); u(0) MEASUREMENT (record only, not used) %.10g = %.8g x the h in use" % (
                label, icn["background"]["p"], icn["background"]["T"], icn["core"]["p"], icn["core"]["T"],
                icn["sound_speed"]["min"], icn["sound_speed"]["max"], icn["kappa"]["min"], icn["kappa"]["max"],
                icn["thermal_diffusivity"]["min"], icn["thermal_diffusivity"]["max"], H1_H, h_u0,
                icn["h_rk3_over_stored_H1_64"]))
    if not dry:
        rec["start"] = _save_start(root, label, u0)
    return rec


def _tgc_ctx(root, kappa, parent, num, sub):
    words = "conduction-dominated Taylor-Green (TGVL, kappa0 %r T^3)" % kappa
    d = os.path.join(case_dir(root, "TGC_64"), sub)
    files = write_setup_files(d, tgc_case(parent, kappa), num)
    return _make_ctx("TGC_64", d, SRC["TGC_64"]["family"], words, heater=False), files, words


def _spinup(root, cx, h0, kappa):
    """RK3 on the production f from u(0) to T0_TGC at dt = T0_TGC / n, n = ceil(T0_TGC / h0), under the context cx
    (kappa); guard every GUARD_EVERY steps (last clean + first bad dumped); checkpoints every CKPT_EVERY steps and the
    final state under spinup/k<kappa>/, keyed by (kappa, n, dt, h0, case file sha): resumed / reused only on a match"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.baseline import rk3 as RK
    n = int(math.ceil(T0_TGC / h0 - 1e-9))
    dt = T0_TGC / n
    sd = os.path.join(case_dir(root, "TGC_64"), "spinup", "k%r" % float(kappa))
    os.makedirs(sd, exist_ok=True)
    pj, pu = os.path.join(sd, "ckpt.json"), os.path.join(sd, "ckpt.npy")
    fj, fu = os.path.join(sd, "final.json"), os.path.join(sd, "final.npy")
    key = dict(kappa_repr=repr(float(kappa)), n=n, dt_repr=repr(dt), h0_repr=repr(h0),
               case_sha256=hashlib.sha256(json.dumps(cx.S.case, sort_keys=True).encode()).hexdigest())
    rule = ("RK3 (integrators/baseline/rk3.make_rk3) on the PRODUCTION f (ctx16 operators at kappa %r, dt closed over "
            "= h_RK3(kappa, u(0))), constant dt = %r / ceil(%r / h0), from u(0) at t 0" % (float(kappa), T0_TGC, T0_TGC))
    if os.path.exists(fj) and os.path.exists(fu):
        try:
            fin = json.load(open(fj, encoding="utf-8"))
            if fin.get("key") == key and sha256_file(fu) == fin.get("sha256"):
                say("TGC spin-up kappa %r: final state reused (%s)" % (kappa, fu))
                return jnp.asarray(np.load(fu)), dict(fin["info"], reused=True)
        except (OSError, ValueError, KeyError):
            pass
    k0, u = 0, cx.S.u
    if os.path.exists(pj) and os.path.exists(pu):
        try:
            ck = json.load(open(pj, encoding="utf-8"))
            if ck.get("key") == key and sha256_file(pu) == ck.get("sha256"):
                k0, u = int(ck["k"]), jnp.asarray(np.load(pu))
                say("TGC spin-up kappa %r: resumed at step %d of %d" % (kappa, k0, n))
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
                raise Refused("TGC spin-up kappa %r: non-finite at step %d (t %.6g); last clean step %d dumped" % (
                    kappa, k, k * dt, kc))
            clean, kc = u, k
        if k % CKPT_EVERY == 0 and k < n:
            np.save(pu + ".tmp.npy", np.asarray(u))
            os.replace(pu + ".tmp.npy", pu)
            wjson(pj, dict(key=key, k=k, sha256=sha256_file(pu)))
            say("TGC spin-up kappa %r: step %d / %d (%.0f s)" % (kappa, k, n, time.perf_counter() - t1))
    jax.block_until_ready(u)
    info = dict(kappa=float(kappa), n=n, dt=dt, dt_repr=repr(dt), h0=h0, t0=T0_TGC, resumed_from=k0,
                wall_s=time.perf_counter() - t1, guard_every=GUARD_EVERY, rule=rule, reused=False, dir=sd)
    np.save(fu + ".tmp.npy", np.asarray(u))
    os.replace(fu + ".tmp.npy", fu)
    wjson(fj, dict(key=key, sha256=sha256_file(fu), info=info))
    return u, info


def _setup_tgc(root, dry):
    label = "TGC_64"
    parent, num, src = load_src(label)
    k_parent = parent["material_properties"]["transport"]["thermal_conductivity"]["value"]
    import ctx16
    probes = {}
    hold = {}

    def ic_checks(cx, k):
        chk = check_start(cx.S.u, label + " u(0)")             # the IC STOP comes before any kappa message
        icd = ic_rel_diff(cx.S.u, tgc_case(parent, k))
        if not icd["max"] <= IC_TOL:
            raise Refused("%s: JAX-Fluids u(0) differs from the numpy IC by %.3g (> %g)" % (label, icd["max"], IC_TOL))
        return chk, icd

    def probe(k, cx, u, where):
        smax = float(ctx16.smax_fn(cx)(u))
        rate = smax / min(float(x) for x in cx.ops.sc.dx)
        c = rate * K_REF_M * float(cx.S.h_rk3)
        probes[repr(k)] = dict(kappa=k, at=where, h_rk3=float(cx.S.h_rk3), lambda_max=float(cx.lambda_max),
                               smax=smax, acfl100=c)
        say("TGC calibration (%s): kappa %.6g h_RK3 %.6g acfl(100 h) %.4f" % (where, k, cx.S.h_rk3, c))
        return c

    if dry:                                       # u(0) calibration, two lambda_max evaluations, no spin-up
        def measure_ic(k):
            cx, files, _ = _tgc_ctx(root, k, parent, num, os.path.join("calib", "k%r" % float(k)))
            if not hold:
                hold["ic"] = ic_checks(cx, k)
            hold.update(cx=cx, files=files, k=k)
            return probe(k, cx, cx.S.u, "u(0) [DRY]")
        cal = kappa_calibrate(measure_ic, refuse=False)
        cal["calibrated_at"] = "u(0) (DRY run: no spin-up; NOT the production rule)"
        say("TGC DRY: kappa0 %r is the u(0) value (k1 %.6g, k2 %.6g); band [%g, %g]: %s (record only in dry mode)" % (
            cal["kappa0"], cal["k1"], cal["k2"], K_LO, K_HI, cal["in_band"]))
        cx, files, kap = hold["cx"], hold["files"], hold["k"]
        chk0, icd = hold["ic"]
        nb0 = _numbers(label, cx, cx.S.u, kap, W_rule=True)
        st0 = _stiffness(cx, cx.S.u, nb0["acfl_per_dt"])
        _print_numbers(label, nb0, extra=" [DRY, at u(0), kappa k1 %.6g; lambda_diff/lambda_ac %.4g; "
                                         "lambda_max/(smax/dx) %.4g]" % (kap, st0["ratio_diff_over_ac"],
                                                                         st0["ratio_lambda_max_over_acoustic_rate"]))
        return dict(label=label, kappa0=cal["kappa0"], kappa_parent=k_parent, kappa_calibration=dict(cal, probes=probes),
                    at_u0=dict(numbers=nb0, stiffness=st0, start=chk0, u0_vs_numpy_ic=icd, tol=IC_TOL, kappa=kap),
                    setup=dict(files=files, parent=src, recon=cx.recon_info), start_rule=START_RULE,
                    interpretations=_interp(label),
                    note="DRY: no spin-up; kappa0 calibrated at u(0); the case numbers are at u(0), kappa k1")
    # (a) one spin-up from u(0) at the trial kappa
    cx_t, files_t, _ = _tgc_ctx(root, K_TRIAL, parent, num, os.path.join("calib", "k%r" % float(K_TRIAL)))
    chk0, icd = ic_checks(cx_t, K_TRIAL)
    u_t, spin_t = _spinup(root, cx_t, float(cx_t.S.h_rk3), K_TRIAL)
    chk_t = check_start(u_t, label + " spun-up start (trial kappa)")

    # (b) the k1 / k2 fixed point AT the spun-up state (contexts rebuilt there, only kappa swapped)
    def measure(k):
        if k == K_TRIAL:
            cx = cx_t
        else:
            cx, _, _ = _tgc_ctx(root, k, parent, num, os.path.join("calib", "k%r" % float(k)))
        return probe(k, _ctx_at(cx, u_t, T0_TGC), u_t, "the trial-kappa spun-up state t %r" % T0_TGC)
    cal = kappa_calibrate(measure, refuse=True)
    cal["calibrated_at"] = "the developed start t0 = %r (spin-up at the trial kappa %r)" % (T0_TGC, K_TRIAL)
    kap = cal["kappa0"]
    import gc
    gc.collect()
    # (c) the case context at kappa0; a second spin-up only when kappa0 differs from the trial by > K_SAME
    cx, files, _ = _tgc_ctx(root, kap, parent, num, "setup")
    if cal["respin"]:
        chk0, icd = ic_checks(cx, kap)
        u, spin = _spinup(root, cx, float(cx.S.h_rk3), kap)
    else:
        if files["case.json"]["sha256"] != files_t["case.json"]["sha256"]:
            raise Refused("%s: kappa0 = the trial but the setup case file differs from the trial's" % label)
        u, spin = u_t, dict(spin_t, note="kappa0 = the trial kappa: the trial spin-up IS the start")
    chk = check_start(u, label + " spun-up start")
    cx2 = _ctx_at(cx, u, T0_TGC)
    nb = _numbers(label, cx2, u, kap, W_rule=True)
    st = _stiffness(cx2, u, nb["acfl_per_dt"])
    lam_final = _power(cx2.ops._jC, u)
    flag = acfl100_flag(nb["acfl_per_dt"] * K_REF_M * nb["h"])
    words = "conduction-dominated Taylor-Green (TGVL, kappa0 %r T^3)" % kap
    _print_numbers(label, nb, extra=" [at the spun-up start t0 %r, kappa0 %r; acfl(100 h) %.4f%s; lambda_diff/"
                                    "lambda_ac %.4g]" % (T0_TGC, kap, flag["acfl100"],
                                                         " FLAGGED (more than 10 pct from 0.25)" if flag["flagged"]
                                                         else "", st["ratio_diff_over_ac"]))
    return dict(label=label, words=words, kappa0=kap, kappa0_repr=repr(kap), kappa_parent=k_parent,
                kappa_calibration=dict(cal, probes=probes, acfl100_final_start=flag),
                at_u0=dict(start=chk0, u0_vs_numpy_ic=icd, tol=IC_TOL), trial_spinup=dict(spin_t, start=chk_t),
                h_rk3=nb["h"], h_rk3_repr=repr(nb["h"]), lambda_max=float(cx2.lambda_max),
                lambda_max_final_ops=lam_final, window=nb["window"]["W"], window_rule=nb["window"],
                rungs=list(nb["rungs"]), rung_table=nb["table"], t0=T0_TGC, smax_start=nb["smax"],
                acfl_per_dt=nb["acfl_per_dt"], dx=nb["dx"], kappa_max_cv_start=nb["kappa_max_cv"],
                stiffness_start=st, spinup=spin, ic_checks=dict(start=chk, u0_ic=chk0, u0_vs_numpy_ic=icd, tol=IC_TOL),
                start=_save_start(root, label, u), setup=dict(files=files, parent=src, recon=cx.recon_info),
                start_rule=START_RULE, interpretations=_interp(label),
                rules=dict(case="the TGVL setup verbatim except the conductivity coefficient (%s -> %r T^3)" % (
                    k_parent, kap), kappa0=cal["rule"] + "; calibrated at the developed start t0 = %r (spin-up at "
                                                          "the trial kappa %r)" % (T0_TGC, K_TRIAL),
                    start="spin-up t 0 -> %r at kappa0 (see spinup.rule); h_RK3 recomputed at the spun-up state" %
                          T0_TGC,
                    window="W = round(%d x %r / h_RK3); 4 W > %g -> W = %d" % (TGVL_WIN, TGVL_H, REF_CAP, REF_SHORT),
                    rungs=RUNG_WORDS,
                    heat="r_cv = dt kappa_max sum 1/dx^2, kappa = kappa0 T^3 / (rho c_v); r_cp = r_cv / gamma"))


def _interp(label):
    out = dict(start_rule="%s: the parent case's s5_run start rule (H1_64 / TGVL_64); g10 rule: ramp K=4 is the hot "
                          "bump's only" % START_RULE,
               rung_cfls="the rung acoustic CFLs / heat numbers are measured at the PRE-warm-up start (u0 of this "
                         "record); sfc ref adds 48 h_RK3 of warm-up before every run")
    if label == "TGC_64":
        out["window_cap"] = ("the reference holds 4 W steps (h_RK3/4); 'more than 4e6' read as 4 W > %g -> W = %d "
                             "(recorded as window_rule.shortened)" % (REF_CAP, REF_SHORT))
        out["kappa0"] = ("'largest rung at acoustic CFL ~0.25' read as acfl(100 h_RK3(kappa0)) = 0.25 at the developed "
                         "start (100 = TGVL's largest old rung dt / h_RK3); the new rungs' N = 4 rung is far above it")
    else:
        out["window_cap"] = "no step cap applied (the brief applies it to TGC only)"
    if label == "SHC_64":
        out["case"] = ("the constant-density strong heater = the parent H1 case_Q10_64.json verbatim (Sanaa 8 Nov: 'the "
                       "strong heater ... with the constant density version'); every rule (start, h_RK3, window, rungs, "
                       "heater check) is SHV_64's; the window follows the recomputed h_RK3")
    return out


# ------------------------------------------------------------------------------------------------ rebuild from record
def build_case(label, cend=None):
    """the case from its complete setup record: start state = the saved file (sha-checked); the rebuilt h_RK3 must
    equal the record's to H_TOL (relative), else Refused; the case then carries the RECORD's h bit for bit (the final
    operators are built at it: sfc.apply_smooth compares h exactly)"""
    import numpy as np
    _jax()
    import jax.numpy as jnp
    root, rec = _CFG[label]["root"], _CFG[label]["rec"]
    st = rec["start"]
    if sha256_file(st["path"]) != st["sha256"]:                      # RECORD ONLY (Sanaa 7 Nov)
        say("WARN (record only): %s: the start file %s changed since setup" % (label, st["path"]))
    for f in rec["setup"]["files"].values():
        if sha256_file(f["path"]) != f["sha256"]:
            say("WARN (record only): %s: setup file %s changed since setup" % (label, f["path"]))
    d = os.path.dirname(rec["setup"]["files"]["case.json"]["path"])
    u_st = np.load(st["path"])
    hr = float(rec["h_rk3"])
    if repr(hr) != rec["h_rk3_repr"]:
        raise Refused("%s: the record's h_RK3 does not round-trip (%r vs %s)" % (label, hr, rec["h_rk3_repr"]))
    cx = _make_ctx(label, d, SRC[label]["family"], rec["words"], heater=SRC[label]["heater"])
    if label in HEATERS:                          # start = u(0): rebuild check + the record's h pinned
        if not np.array_equal(np.asarray(cx.S.u), u_st):
            say("WARN (record only): %s: the rebuilt u(0) is not the stored start state bit for bit (the stored "
                "state is used)" % label)
        h = float(cx.S.h_rk3)
        if rec.get("h_rule") == SHC_H_RULE:          # SHC_64: h fixed; compare the rebuild with the recorded u(0) value
            hm = rec.get("h_rk3_measured_u0")
            say("%s: fixed h: measured u(0) h %r (record %r%s), pinned to the record h %r" % (
                label, h, hm, "" if (hm and abs(h - hm) <= H_TOL * hm) else "; WARN (record only): differs", hr))
        elif not abs(h - hr) <= H_TOL * hr:
            say("WARN (record only): %s: rebuilt h_RK3 %r differs from the record's %r by more than %g (the record's "
                "h is pinned)" % (label, h, hr, H_TOL))
        if h != hr:
            _rebuild_ops(cx, hr)
        cx.info["h_rk3_measured"] = h
    else:
        cx = _ctx_at(cx, jnp.asarray(u_st), float(rec["t0"]), h_pin=hr)
    if float(cx.S.h_rk3) != hr:
        raise Refused("%s: the case h_RK3 %r is not the record's %r bit for bit" % (label, cx.S.h_rk3, hr))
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
            say("WARN (record only): wire: %s registry readback differs from the record" % lab)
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
    rg = sorted(rung_rule(cfg["window"] * float(case.h), _CFG[label]["rec"]["acfl_per_dt"]), reverse=True)
    dt = cfg["window"] * float(case.h) / rg[len(rg) // 2]      # the middle of the COARSE ladder (unchanged price dt)
    extra = c3d.price_extras(dict(prob=case.prob, u0=case.u0, fields=fl, dt=dt, h_rk3=float(case.h)), [])
    p, res = PZ.build_price_table(case.prob, case.u0, dt, label, N_GRID, price_root, fields=fl, extra=extra,
                                  note="lean job 1 ljc: new case %s, production f at the start state, dt = middle "
                                       "rung of the coarse ladder (first-build rule)" % label,
                                  state=dict(t=float(case.t0), rule="the setup record's start state"))
    say("prices %s: table %s (f %.4g s)" % (label, p, res.get("f", float("nan"))))
    return 0
