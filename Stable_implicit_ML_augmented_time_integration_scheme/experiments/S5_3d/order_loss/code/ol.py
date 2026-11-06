"""ol.py -- the order-loss diagnostic job (spec experiments/S5_3d/spec/ORDER_LOSS_3D_INVESTIGATION_spec.md v1, 5 Nov;
PLAN.md (verdict rules, written before the run) and LOG.md (static analysis) in ../).  Record only: no run is priced.
Reuses the faster-scheme lane's probe helpers (faster_scheme/code/fs.py: probe_opts, err_rec, face_flip_mask,
smooth_cells) and the S5 wiring (nnj.case_of / nnj.scheme, march3, baseline rk3).

  h1   --xp numpy|jax          H1: the 3-D scheme code (rhem3 + march3) on 3-D-array problems with a known smooth
                               solution (linear diagonal f = Lam u; elementwise nonlinear f = Lam u + 0.5 sin u), the
                               heat-like L = the stiff diagonal part; arms order / member / g10; exact start; orders
  h24  --case C                H2 + H4 on the real 3-D state (stock HLLC flux, then the smooth flux): f bit-identity in
                               call sequences, t-independence, positivity-limiter census; J v vs forward / central FD;
                               J f vs the central time difference of f along the trajectory; smoothness (third
                               differences) and face-velocity sign-change census (fs helpers)
  h3   --case C --flux F       H3: order of the formula / the member / RK3 from EXACT states over a 32 h_RK3 window,
                               F = stock (HLLC + UPWIND5, the production f) or smooth (the same f with the Riemann flux
                               replaced by central + constant dissipation alpha0: Lax-Friedrichs with alpha FROZEN at
                               u(c0), C-infinity in u); own RK3 h/32 reference from the stored state at c0
    <jax python> -B ol.py h1|h24|h3 --out OUT [...]
Every command writes OUT/json/<name>.json (skips when complete); exit 0 ok, 1 failed."""
import argparse
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "faster_scheme", "code"), os.path.join(S5, "nn12_job", "code"),
           os.path.join(S5, "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

C0 = 200                                   # window start c0 (h_RK3 units; stored reference files at integer c <= 400 / 600)
WIN = int(os.environ.get("OL_WIN", "32"))  # measured window length (h_RK3); every dt / h below divides it
LEAD = int(os.environ.get("OL_LEAD", "16"))  # the window is [c0 + LEAD, c0 + LEAD + WIN]: the formula's exact history
#   starts at c0 + LEAD - 2 dt (dt <= 8 h), so EVERY arm takes exactly WIN / dt steps over the same window (review
#   item 2: without it the formula took WIN / dt - 2 steps, a -0.29 bias of the LS slope)
REFWIN = LEAD + WIN                        # the reference runs over [c0, c0 + REFWIN]
LOCAL_C = LEAD if os.environ.get("OL_LOCAL_AT_LEAD") == "1" else 0   # c - c0 of the one-step local checks
M_FORMULA = tuple(float(x) for x in os.environ.get("OL_M", "1,2,4,8").split(","))   # dt / h_RK3 of the formula and member marches (8: acoustic CFL ~0.4, KH)
M_RK3 = tuple(float(x) for x in os.environ.get("OL_M_RK3", "0.5,1,2").split(","))                        # RK3 control
REF_SUB = 32                               # reference: RK3 at h / 32 (check run at h / 16)
FD_S = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)
TFD_K = (1, 2, 4, 8, 16, 32)               # time-FD half spacings delta = k h / 32
SMOOTH_S = (1, 2, 4, 8, 16)                # third-difference spacings in h / 32 (reference lattice)
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")


def say(msg):
    print("[ol %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, p)


def done(p):
    if not os.path.exists(p):
        return False
    try:
        return bool(json.load(open(p)).get("complete"))
    except (OSError, ValueError):
        return False


def ls_slope(xs, ys):
    """least-squares slope of ln y on ln x over the finite positive pairs (None when fewer than 2)"""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if y is not None and x > 0 and y > 0 and math.isfinite(y)]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx > 0 else None


def pair_slopes(xs, ys):
    out = []
    for i in range(len(xs) - 1):
        a, b = ys[i], ys[i + 1]
        out.append(math.log(b / a) / math.log(xs[i + 1] / xs[i]) if (a and b and a > 0 and b > 0) else None)
    return out


def fmin(xs):
    """the smallest FINITE value (None when none)"""
    v = [x for x in xs if x is not None and math.isfinite(x)]
    return min(v) if v else None


def git_commit():
    p = os.path.join(SI, "DEPLOY_COMMIT.txt")
    if os.path.isfile(p):
        for tok in open(p, encoding="utf-8").read().split():
            if len(tok) == 40 and all(c in "0123456789abcdef" for c in tok):
                return tok
    return None


# ================================================================================================ H1: known-solution toys
class DiagL:
    """diagonal L = lam_L (constant): apply, exact shifted solves (I - g dt lam_L) w = v, the L3D entry points"""

    def __init__(self, prob):
        self.p, self.dS = prob, {}

    def apply(self, v):
        return self.p.lamL * v

    def solve(self, g, v, dt, cycles=None):
        xp = self.p.xp
        cz = isinstance(g, complex) or bool(xp.iscomplexobj(v))
        d = 1.0 - (g * dt) * self.p.lamL
        w = (v.astype(complex) if cz else v) / d
        self.dS[(complex(g), float(dt))] = True
        self.p.solves.append({"g": "c" if isinstance(g, complex) else "r", "vcycles": 0, "fixed": False})
        return w, 0

    def solve_x0(self, g, v, dt, x0=None):
        return self.solve(g, v, dt)

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
        return self.solve(g, v, dt)


class ToyProb:
    """a 3-D-array problem (shape (5, n, n, n)) with the Prob3D interface. kind 'lin': f = lam u (exact solution
    u0 exp(lam t)); kind 'nl': f = lam u + 0.5 sin(u) (reference: elementwise RK4 at a tiny step).  lam = lamL + lamN:
    lamL (the heat-like stiff part, the scheme's L) only in field 4, in [-20, -1]; lamN in [-1.5, 0.5] in every field"""

    def __init__(self, kind, xp, n=8, seed=0):
        import numpy as np
        rng = np.random.default_rng(seed)
        sh = (5, n, n, n)
        lamL = np.zeros(sh)
        lamL[4] = -rng.uniform(1.0, 20.0, size=sh[1:])
        lamN = rng.uniform(-1.5, 0.5, size=sh)
        self.kind, self.xp = kind, xp
        self.lamL, self.lamN = xp.asarray(lamL), xp.asarray(lamN)
        self.lam = self.lamL + self.lamN
        self._np = dict(lam=lamL + lamN, u0=1.0 + 0.5 * rng.uniform(-1.0, 1.0, size=sh))
        self.u0 = xp.asarray(self._np["u0"])
        self.solves = []

    def f(self, u, t=None):
        r = self.lam * u
        return r + 0.5 * self.xp.sin(u) if self.kind == "nl" else r

    def jvp(self, u, v, t=None):
        r = self.lam * v
        return r + 0.5 * self.xp.cos(u) * v if self.kind == "nl" else r

    def hvp(self, u, v, w, t=None):
        return -0.5 * self.xp.sin(u) * v * w if self.kind == "nl" else 0.0 * v

    def ft(self, u, t):
        return 0.0

    def dot(self, a, b):
        return float(self.xp.sum(self.xp.real(a) * self.xp.real(b)))

    def norm(self, a):
        return math.sqrt(max(self.dot(a, a), 0.0))

    def admissible(self, u):
        return bool(self.xp.all(self.xp.isfinite(u)))

    def Lmake(self, u):
        return DiagL(self)

    def take(self):
        s, self.solves = self.solves, []
        return s

    def exact(self, t):
        """the exact solution at t, computed in numpy (float64) and returned as an xp array: 'lin' closed form, 'nl'
        elementwise classical RK4 with 8192 steps over t (error ~ (t / 8192)^4: far below every scheme error used)"""
        import numpy as np
        lam, u0 = self._np["lam"], self._np["u0"]
        if self.kind == "lin":
            return self.xp.asarray(u0 * np.exp(lam * t))
        n = 8192
        h = t / n
        u = u0.copy()
        g = lambda x: lam * x + 0.5 * np.sin(x)          # noqa: E731
        for _ in range(n):
            k1 = g(u)
            k2 = g(u + 0.5 * h * k1)
            k3 = g(u + 0.5 * h * k2)
            k4 = g(u + h * k3)
            u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return self.xp.asarray(u)


TOY_T = 0.5
TOY_N = (8, 16, 32)                                    # steps over T: dt = T / N


# the order-arm setting = fs.probe_opts() (hfa ff_A2 + warm off, halves, substep_net off, inexact off), copied here so
# that H1 also runs where the E31 chain is absent (laptop); toy_arms() asserts the copy equals fs.probe_opts() whenever
# fs imports (always in the job)
_OPTS_ALL = {"jf": "fd", "piece_stop": "relative", "pred": "quintic", "pred_after_fallback": "free", "inexact": "on",
             "skip_after_fallback": "on", "warm_start": "on"}
_FF = {"piece_eref": "capped", "piece_stop_cap": 1.0e-7, "start_tol": 1.0e-12, "piece_floor": 1.0e-12,
       "piece_abs_tol": 1.0e-12, "newton_tol": 1.0e-12, "jf": "exact", "inexact": "off", "theta": 1.0e-3,
       "piece_theta": 1.0e-3}
_BASE = dict(_OPTS_ALL, **dict(_FF, warm_start="off", fallback_schedule="halves", substep_net="off", inexact="off"))
_MEMBER = dict(_BASE, member_only="on", fallback_schedule="whole", piece_halve="off")


def probe_opts_checked():
    """(base, member, source): fs.probe_opts() when fs imports (and then equal to the local copy, asserted), else the copy"""
    try:
        import fs as FS
    except ImportError:
        return dict(_BASE), dict(_MEMBER), "local copy (fs not importable here)"
    b, m = FS.probe_opts()
    assert b == _BASE and m == _MEMBER, ("fs.probe_opts changed", b, m)
    return b, m, "fs.probe_opts (= local copy)"


def toy_arms():
    """the arms of H1: 'order' and 'member' = the probe settings of the faster lane (fs.probe_opts: hfa ff_A2, exact
    J.f, tight 1e-12 stops, theta 0.001, no warm start) on the g7 rules, 'g10' = the locked production preset"""
    from integrators.scheme import rhem3 as R3
    base, member, src = probe_opts_checked()
    o = dict(R3.RULES_G7)
    return {"order": dict(o, **base), "member": dict(o, **member),
            "g10": dict(rules="g7", preset="g10", fallback_schedule="halves")}, src


def h1(a):
    fp = os.path.join(a.out, "json", "h1_%s.json" % a.xp)
    if done(fp):
        say("h1 %s: done" % a.xp)
        return 0
    arms, src = toy_arms()                             # fs (hfa chain) BEFORE jax: the chain's import-order asserts
    if a.xp == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as xp
    else:
        import numpy as xp
    from integrators.scheme import rhem3 as R3, march3 as M3
    out = dict(xp=a.xp, T=TOY_T, N=list(TOY_N), commit=git_commit(), opts_source=src, job=os.environ.get("SLURM_JOB_ID"), rows=[],
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    for kind in ("lin", "nl"):
        pr = ToyProb(kind, xp)
        uT = pr.exact(TOY_T)
        for arm, opts in arms.items():
            errs = []
            for N in TOY_N:
                dt = TOY_T / N
                rec = dict(kind=kind, arm=arm, N=N, dt=dt)
                try:
                    pr = ToyProb(kind, xp)
                    sch = R3.RHEM3(pr, **dict(opts, start_exact="on"))
                    sch.exact_start_fn = lambda t0, h, _p=pr: (_p.exact(t0 + h), _p.exact(t0 + 2 * h))
                    res = M3.march(sch, pr.u0, 0.0, dt, TOY_T, start="ramp1d")
                    e = pr.norm(res["u"] - uT) / pr.norm(uT)
                    rec.update(status=res["status"], t=float(res["t"]), err=e, n_subfb=int(sch.cnt.d.get("n_subfb", 0)))
                except Exception as ex:                       # noqa: BLE001  recorded
                    rec.update(error="%s: %s" % (type(ex).__name__, str(ex)[:300]), err=None)
                errs.append(rec.get("err"))
                out["rows"].append(rec)
                say("h1 %s %s %s N %d: %s" % (a.xp, kind, arm, N, {k: rec.get(k) for k in ("status", "err", "n_subfb",
                                                                                         "error")}))
            out.setdefault("orders", []).append(dict(kind=kind, arm=arm, errs=errs, ls=ls_slope([TOY_T / N for N in TOY_N],
                                                                                              errs),
                                                     pairs=pair_slopes([TOY_T / N for N in TOY_N], errs)))
    out["complete"] = True
    wjson(fp, out)
    return 0


# ================================================================================================ shared 3-D wiring
def wire(name):
    """the case (nnj.case_of, E31 context), jax, the scheme norm object for fs.err_rec, the fs helpers"""
    import fs as FS                                    # hfa chain first (no jax at import)
    import nnj as NJ                                   # asserts jax is not yet imported
    import jax
    case = NJ.case_of(name, WIN)

    class RF:
        Norm = staticmethod(case.R31.Z.S6.Norm)
    return FS, NJ, jax, case, RF


def prims(case, u):
    import jax.numpy as jnp
    g = float(case.cx.gas[0])
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1.0) * (u[4] - 0.5 * rho * jnp.sum(vel * vel, axis=0))
    return rho, vel, p, jnp.sqrt(g * p / rho)


def install_smooth_flux(case, jax, u_at):
    """the smooth flux: the instance's single-phase Riemann solve -> central flux + constant dissipation,
    F = (F_L + F_R)/2 - alpha0 (U_R - U_L)/2, alpha0 = max over cells of (max_d |v_d| + c) at u_at, FROZEN (no max of
    the live state: C-infinity in u).  The stock instance keeps its object (only one method replaced); every jit cache
    is cleared so f and its tangent retrace through it.  Returns the info dict; raises when the patch did not change f"""
    import jax.numpy as jnp
    rsol = case.cx.ops.RC.ss.convective_flux_solver.riemann_solver
    rho, vel, p, c = prims(case, u_at)
    alpha0 = float(jnp.max(jnp.max(jnp.abs(vel), axis=0) + c))
    f_before = case.prob._f(u_at)
    j_before = case.prob.jvp(u_at, f_before)
    em = rsol.equation_manager

    def lf(primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kw):
        FL = em.get_fluxes_xi(primitives_L, conservatives_L, axis)
        FR = em.get_fluxes_xi(primitives_R, conservatives_R, axis)
        return 0.5 * (FL + FR) - 0.5 * alpha0 * (conservatives_R - conservatives_L), None, None
    rsol._solve_riemann_problem_xi_single_phase = lf
    jax.clear_caches()
    f_after = case.prob._f(u_at)
    d = float(jnp.linalg.norm(f_after - f_before) / jnp.linalg.norm(f_before))
    dj = float(jnp.linalg.norm(case.prob.jvp(u_at, f_before) - j_before) / jnp.linalg.norm(j_before))
    ok = bool(jnp.all(jnp.isfinite(f_after)))
    info = dict(riemann_solver_class=type(rsol).__name__, alpha0=alpha0, rel_change_of_f=d, rel_change_of_jv=dj,
                finite=ok,
                rule="central flux + 0.5 alpha0 (U_R - U_L), alpha0 frozen at u(c0)")
    if not ok or not d > 1e-10 or not dj > 1e-10:
        raise RuntimeError("smooth flux patch not active (rel change of f %.3g, of J v %.3g, finite %s)" % (d, dj, ok))
    return info


def ref_lattice(case, jax, u0, sub, keep_every):
    """RK3 at h / sub from u0 over WIN h; returns {k: state at c0 + k h} for integer k (and the fine lattice when
    keep_every < sub: {j / sub: state} every keep_every fine steps)"""
    from integrators.baseline import rk3 as RK
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    hh = case.h / sub
    out = {0.0: u0}
    u = u0
    for j in range(1, REFWIN * sub + 1):
        u = step(u, hh)
        if j % keep_every == 0:
            out[j / float(sub)] = u
    return out


# ================================================================================================ H2 + H4
def h24(a):
    fp = os.path.join(a.out, "json", "h24_%s.json" % a.case)
    if done(fp):
        say("h24 %s: done" % a.case)
        return 0
    FS, NJ, jax, case, RF = wire(a.case)
    import jax.numpy as jnp
    import numpy as np
    pr = case.prob
    u = case.ref_state(C0)
    u1 = case.ref_state(C0 + 1)
    out = dict(case=a.case, c0=C0, h_rk3=case.h, t0=case.t0, commit=git_commit(), job=os.environ.get("SLURM_JOB_ID"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flux={})

    def bits(x, y):
        return float(jnp.max(jnp.abs(x - y)))

    # ---- H2: bit-identity of f in call sequences, t-independence, hidden state of the L adapter
    h2 = {}
    try:
        f_a = pr.f(u, 0.0)
        _ = pr.f(u1, 0.0)
        f_b = pr.f(u, 0.0)
        _ = pr.jvp(u, f_a)
        f_c = pr.f(u, 0.0)
        L = pr.Lmake(u1)                                  # sets ops.un = u1 (the L3D linearisation point)
        _ = L.solve(0.3, u1, 2.0 * case.h)
        f_d = pr.f(u, 0.0)
        f_t = pr.f(u, 123.456)
        f_pure = jax.jit(case.cx.ops.RC.f)(u)
        j1, j2 = pr.jvp(u, f_a), pr.jvp(u, f_a)
        sch = NJ.scheme(case, opts=dict(FS.probe_opts()[0]))
        fs0, fs1 = sch.f(u, case.t0), sch.f(u, case.t0 + 17.0 * case.h)
        h2.update(f_after_other_f=bits(f_a, f_b), f_after_jvp=bits(f_a, f_c), f_after_L_build_and_solve=bits(f_a, f_d),
                  f_t_dependence=bits(f_a, f_t), f_vs_fresh_jit_of_pure_residual=bits(f_a, f_pure),
                  jvp_repeat=bits(j1, j2), scheme_f_t_dependence=bits(fs0, fs1), scheme_f_vs_prob_f=bits(fs0, f_a),
                  ft_value=str(pr.ft(u, 0.0)))
    except Exception as ex:                               # noqa: BLE001
        h2["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    out["h2_bitwise"] = h2
    say("h24 %s H2 bitwise: %s" % (a.case, h2))
    out["limiter_census"] = {"stock": limiter_census(case, jax, u)}
    say("h24 %s limiter census stock: %s" % (a.case, out["limiter_census"]["stock"]))
    # ---- H4 + smoothness, stock then smooth flux
    for flux in ("stock", "smooth"):
        rec = {}
        try:
            if flux == "smooth":
                rec["install"] = install_smooth_flux(case, jax, u)
                out["limiter_census"]["smooth"] = limiter_census(case, jax, u)
            rec.update(h4_block(case, jax, jnp, FS, RF, u, u1))
        except Exception as ex:                           # noqa: BLE001
            rec["error"] = "%s: %s\n%s" % (type(ex).__name__, str(ex)[:300], traceback.format_exc()[-1500:])
        out["flux"][flux] = rec
        say("h24 %s %s: FD fwd %s | time-FD slope %s | smooth slopes %s" % (
            a.case, flux, [x.get("fwd_slope_1e-2_1e-5") for x in rec.get("fd", [])], rec.get("tfd_slope"),
            rec.get("smooth_slopes")))
        wjson(fp, out)
    out["complete"] = True
    wjson(fp, out)
    return 0


def limiter_census(case, jax, u):
    """JAX-Fluids' positivity counters (interpolation-limited faces, flux-limiter sum) of the counted f (e17
    make_counted on the live residual) every h/4 over the whole reference span REFWIN h from u; record only"""
    try:
        Z = case.R31.Z
        if getattr(Z.L, "jnp", None) is None:            # the E31 runner's own guard (e31_run_x4r2_v3.py:781-782)
            Z.L.jnp = Z.jnp
        fc = jax.jit(Z.L.make_counted(case.cx.ops.RC))
        from integrators.baseline import rk3 as RK
        step = RK.make_rk3(case.prob._f, jit=jax.jit)
        uu, cnt = u, []
        for j in range(4 * REFWIN + 1):
            if j:
                uu = step(uu, case.h / 4)
            r, c = fc(uu)
            cnt.append([float(c[0]), float(c[1])])
        return dict(n_states=len(cnt), spacing_h=0.25, span_h=REFWIN, max_interp_limited=max(x[0] for x in cnt),
                    max_flux_limiter_sum=max(x[1] for x in cnt),
                    n_states_limited=sum(1 for x in cnt if x[0] > 0 or x[1] > 0),
                    counted_f_vs_prob_f=float(jax.numpy.max(jax.numpy.abs(fc(u)[0] - case.prob._f(u)))))
    except Exception as ex:                               # noqa: BLE001
        return dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]))


def ref_lattice_short(case, jax, u0, span_h):
    """RK3 at h / 4 from u0 over span_h h: {j / 4: state}"""
    from integrators.baseline import rk3 as RK
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    out = {0.0: u0}
    u = u0
    for j in range(1, 4 * span_h + 1):
        u = step(u, case.h / 4)
        out[j / 4.0] = u
    return out


def h4_block(case, jax, jnp, FS, RF, u, u1):
    """J v vs FD (forward, central) for v = f(u) and v = u(c0 + 1) - u(c0); J f vs the central time difference of f along
    an RK3 h/32 trajectory from u; third differences of f along it (global and per-entry slopes, fs.smooth_cells with
    the face-velocity sign-change mask of fs.face_flip_mask); everything in the scheme norm and per field"""
    pr = case.prob
    out = {"fd": []}
    fu = pr._f(u)

    def rel(a_, b_):
        return pr.norm(a_ - b_) / pr.norm(b_)

    def relf(a_, b_):
        return [float(jnp.linalg.norm(a_[i] - b_[i]) / jnp.linalg.norm(b_[i])) if float(jnp.linalg.norm(b_[i])) > 0
                else None for i in range(5)]
    for vname, v in (("f(u)", fu), ("u(c0+1)-u(c0)", u1 - u)):
        Jv = pr.jvp(u, v)
        nu, nv = pr.norm(u), pr.norm(v)
        fw, ce, fwf = [], [], []
        for s in FD_S:
            eps = s * (1.0 + nu) / nv
            fp_ = pr._f(u + eps * v)
            fm_ = pr._f(u - eps * v)
            fw.append(rel((fp_ - fu) / eps, Jv))
            ce.append(rel((fp_ - fm_) / (2.0 * eps), Jv))
            fwf.append(relf((fp_ - fm_) / (2.0 * eps), Jv))
        i2, i5, i4 = FD_S.index(1e-2), FD_S.index(1e-5), FD_S.index(1e-4)
        out["fd"].append({"v": vname, "s": list(FD_S), "fwd_rel": fw, "cen_rel": ce, "cen_rel_per_field": fwf,
                          "fwd_slope_1e-2_1e-5": ls_slope(FD_S[i2:i5 + 1], fw[i2:i5 + 1]),
                          "cen_slope_1e-2_1e-4": ls_slope(FD_S[i2:i4 + 1], ce[i2:i4 + 1]),
                          "fwd_min": fmin(fw), "cen_min": fmin(ce)})
    # trajectory: RK3 h/32 from u over 2 h (fine lattice kept), centre t* = c0 + 1 h
    from integrators.baseline import rk3 as RK
    step = RK.make_rk3(pr._f, jit=jax.jit)
    hh = case.h / 32.0
    lat = {0: u}
    uu = u
    for j in range(1, 64 + 1):
        uu = step(uu, hh)
        lat[j] = uu
    us = lat[32]
    Jf = pr.jvp(us, pr._f(us))
    tf = []
    for k in TFD_K:
        D = (pr._f(lat[32 + k]) - pr._f(lat[32 - k])) / (2.0 * k * hh)
        tf.append(rel(D, Jf))
    out["tfd"] = dict(k=list(TFD_K), delta_over_h=[k / 32.0 for k in TFD_K], rel=tf)
    out["tfd_slope"] = ls_slope([k / 32.0 for k in TFD_K[:4]], tf[:4])
    # third differences of f along the lattice from j = 0 (fs smoothness probe at h/32 spacing)
    gs = {}
    for j in sorted({0} | {m * s for s in SMOOTH_S for m in (1, 2, 3)}):
        gs[j] = pr._f(lat[j])
    d3 = {s: gs[3 * s] - 3.0 * gs[2 * s] + 3.0 * gs[s] - gs[0] for s in SMOOTH_S}
    norms = [float(jnp.linalg.norm(d3[s])) for s in SMOOTH_S]
    out["smooth_norms"] = norms
    out["smooth_slopes"] = pair_slopes(list(SMOOTH_S), norms)
    out["smooth_slopes_per_field"] = [pair_slopes(list(SMOOTH_S), [float(jnp.linalg.norm(d3[s][i])) for s in SMOOTH_S])
                                      for i in range(5)]
    try:
        mask, flips = FS.face_flip_mask([lat[j] for j in range(0, 65, 8)])      # every h/4 over 2 h
        out["census"] = dict(flips_by_direction=[sum(x[d] for x in flips) for d in range(3)], n_pairs=len(flips),
                             mask_volume_share=float(jnp.mean(mask.astype(jnp.float64))) if mask is not None else None)
        out["smooth_cells"] = FS.smooth_cells(d3[2], d3[8], mask)
    except Exception as ex:                               # noqa: BLE001
        out["census"] = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    return out


# ================================================================================================ H3
def h3(a):
    fp = os.path.join(a.out, "json", "h3_%s_%s.json" % (a.case, a.flux))
    if done(fp):
        say("h3 %s %s: done" % (a.case, a.flux))
        return 0
    FS, NJ, jax, case, RF = wire(a.case)
    import jax.numpy as jnp
    from integrators.scheme import march3 as M3
    from integrators.baseline import rk3 as RK
    u0 = case.ref_state(C0)
    t0 = case.t0 + C0 * case.h
    out = dict(case=a.case, flux=a.flux, c0=C0, window_h=WIN, h_rk3=case.h, commit=git_commit(),
               job=os.environ.get("SLURM_JOB_ID"), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               marches=[], local=[], rk3=[])
    if a.flux == "smooth":
        out["install"] = install_smooth_flux(case, jax, u0)
    tw = time.perf_counter()
    ref = ref_lattice(case, jax, u0, REF_SUB, REF_SUB)            # integer-h states, RK3 h/32
    chk = ref_lattice(case, jax, u0, REF_SUB // 2, REF_SUB // 2 * REFWIN)[float(REFWIN)]   # RK3 h/16, end only
    out["ref"] = dict(sub=REF_SUB, wall_s=time.perf_counter() - tw, window=[LEAD, REFWIN],
                      self_err_rel_at_T=float(jnp.linalg.norm(chk - ref[float(REFWIN)]) /
                                              jnp.linalg.norm(ref[float(REFWIN)])) / 7.0)
    del chk
    if a.flux == "stock":                                         # harness: vs the stored E31 h/4 reference files
        dd = []
        for k in (1, 8, REFWIN):
            us = case.ref_state(C0 + k)
            if us is not None:
                dd.append([k, float(jnp.linalg.norm(us - ref[float(k)]) / jnp.linalg.norm(us))])
        out["ref"]["vs_stored_h4"] = dd
    say("h3 %s %s reference: %s" % (a.case, a.flux, out["ref"]))
    wjson(fp, out)
    uT = ref[float(REFWIN)]
    cs = float(LEAD)                                              # the measured window starts at c0 + LEAD
    base, member = FS.probe_opts()

    def exact_fn(t0_, dt_):
        k1 = (float(t0_) - t0 + float(dt_)) / case.h
        k2 = k1 + float(dt_) / case.h
        if abs(k1 - round(k1)) > 1e-6 or abs(k2 - round(k2)) > 1e-6:
            raise TypeError("exact start off the integer-h lattice: %g %g" % (k1, k2))
        return ref[float(round(k1))], ref[float(round(k2))]
    # global: march over the window from exact history
    fl = dict(base, theta=1.0e-6, newton_tol=1.0e-14, piece_floor=1.0e-14, piece_abs_tol=1.0e-14, start_tol=1.0e-14,
              piece_theta=1.0e-6)                                 # floor control (review item 1): 1000x tighter stops
    runs = [("formula", base, m) for m in M_FORMULA] + [("member", member, m) for m in M_FORMULA] + \
        [("formula_floorctl", fl, M_FORMULA[0])]
    for kind, opts, m in runs:
        if True:
            rec = dict(kind=kind, dt_over_h=m)
            tw = time.perf_counter()
            try:
                sch = NJ.scheme(case, opts=dict(opts, start_exact="on"))
                sch.exact_start_fn = exact_fn
                c_st = cs - 2 * m          # exact history at cs - 2m, cs - m, cs: WIN / m steps over [cs, cs + WIN]
                res = M3.march(sch, ref[c_st], t0 + c_st * case.h, m * case.h, t0 + REFWIN * case.h, start="ramp1d")
                case.prob.take()
                rec.update(status=res["status"], t_end_over_h=(float(res["t"]) - t0) / case.h,
                           n_subfb=int(sch.cnt.d.get("n_subfb", 0)), err=FS.err_rec(res["u"], uT, RF, case.prob.norm),
                           n_steps=sum(1 for r in res["records"] if isinstance(r, dict) and r.get("kind") in (
                               "three_step", "three_step_substep_fallback")))
            except Exception as ex:                       # noqa: BLE001
                rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
            rec["wall_s"] = time.perf_counter() - tw
            out["marches"].append(rec)
            say("h3 %s %s march %s dt/h %g: %s" % (a.case, a.flux, kind, m, json.dumps(
                {k: rec.get(k) for k in ("status", "n_subfb", "error")}) + " err %s" % (rec.get("err") or {}).get("rel_l2")))
            wjson(fp, out)
    # local: ONE step from exact states (formula: history at c0, c0 + m, c0 + 2m; member: from c0 + 2m)
    for kind, opts in (("formula", base), ("member", member)):
        for m in M_FORMULA:
            rec = dict(kind=kind, dt_over_h=m)
            try:
                sch = NJ.scheme(case, opts=dict(opts))
                cl = float(LOCAL_C)                       # job 2: after the warm-up (OL_LOCAL_AT_LEAD=1)
                S, _ = sch.exact_history(ref[cl], ref[cl + m], ref[cl + 2 * m], t0 + cl * case.h, m * case.h)
                S2, rr = sch.step(S, m * case.h)
                case.prob.take()
                rec.update(fell_back=(bool(rr.get("substep_fallback")) if kind == "formula" else None), err=FS.err_rec(S2["u"], ref[cl + 3 * m], RF,
                                                                                         case.prob.norm))
            except Exception as ex:                       # noqa: BLE001
                rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
            out["local"].append(rec)
    wjson(fp, out)
    # RK3 control (same f, same reference)
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    for m in M_RK3:
        n = int(round(WIN / m))
        uu = ref[cs]
        for _ in range(n):
            uu = step(uu, m * case.h)
        out["rk3"].append(dict(dt_over_h=m, n=n, err=FS.err_rec(uu, uT, RF, case.prob.norm)))
    out["summary"] = summarize(out)
    out["complete"] = True
    wjson(fp, out)
    say("h3 %s %s summary: %s" % (a.case, a.flux, json.dumps(out["summary"])[:600]))
    return 0


ERR_KEYS = ("rel_l2", "scheme") + tuple("rel_" + f for f in FIELDS)
ERR_MIN = float(os.environ.get("OL_ERR_MIN", "1e-12"))   # errors below this are not used for a slope (stop / solve
#   floors of 1e-12 accumulate over up to 32 steps; review item 1)


MIN_POINTS = 3                                           # a slope needs >= 3 usable Delta t (review item 1)
FLOOR_TOL = 0.1                                          # floor control: |e(tight) - e(base)| <= 0.1 e(base) at dt_min


def summarize(out):
    """LS slopes per (kind, error key): marches over M_FORMULA (fallback rows excluded for the formula), local over
    M_FORMULA, RK3 over M_RK3.  A point is used only when its error is > max(ERR_MIN, 10 x the reference self-error);
    the formula's smallest-dt point also needs the floor control to agree (FLOOR_TOL); a slope with fewer than
    MIN_POINTS points is None (no verdict)"""
    s = {}
    floor = max(ERR_MIN, 10.0 * float((out.get("ref") or {}).get("self_err_rel_at_T") or 0.0))
    ctl = [r for r in out["marches"] if r["kind"] == "formula_floorctl"]
    b1 = [r for r in out["marches"] if r["kind"] == "formula" and r["dt_over_h"] == M_FORMULA[0]]
    floored = None
    if ctl and b1 and (ctl[0].get("err") or {}).get("scheme") and (b1[0].get("err") or {}).get("scheme"):
        e0, e1 = b1[0]["err"]["scheme"], ctl[0]["err"]["scheme"]
        floored = abs(e1 - e0) > FLOOR_TOL * e0
    s["floor"] = dict(err_floor_used=floor, floor_control_rel_change=(
        abs(ctl[0]["err"]["scheme"] - b1[0]["err"]["scheme"]) / b1[0]["err"]["scheme"]) if floored is not None else None,
        smallest_dt_formula_floored=floored)

    def slope(rows, xs_key, use):
        res, npts = {}, {}
        for k in ERR_KEYS:
            xs, ys = [], []
            for r in rows:
                e = (r.get("err") or {}).get(k)
                if use(r) and e is not None and math.isfinite(e) and e > floor:
                    xs.append(r[xs_key])
                    ys.append(e)
            res[k] = ls_slope(xs, ys) if len(xs) >= MIN_POINTS else None
            npts[k] = len(xs)
        res["n_points"] = npts
        return res

    def ok_formula(r):
        return (r.get("status") == "ok" and not r.get("n_subfb")
                and not (r["dt_over_h"] == M_FORMULA[0] and floored is not False))
    s["march_formula"] = slope([r for r in out["marches"] if r["kind"] == "formula"], "dt_over_h", ok_formula)
    s["march_member"] = slope([r for r in out["marches"] if r["kind"] == "member"], "dt_over_h",
                              lambda r: r.get("status") == "ok")
    s["local_formula"] = slope([r for r in out["local"] if r["kind"] == "formula"], "dt_over_h",
                               lambda r: not r.get("fell_back") and "error" not in r)
    s["local_member"] = slope([r for r in out["local"] if r["kind"] == "member"], "dt_over_h",
                              lambda r: "error" not in r)
    s["rk3"] = slope(out["rk3"], "dt_over_h", lambda r: True)
    return s


# ================================================================================================ H5: start transient
H5_M = (2.5, 5, 10)                        # dt / h_RK3: the no-fallback ladder of job 27564772 (plain Picard, g7)
H5_STARTS = (0, 100)                       # c of the start state (stored reference files)
H5_WIN = 300                               # window from each start (c 0 -> 300, c 100 -> 400 <= the stored base)
H5_LOCAL_M = (1, 2, 4, 8)


def h5(a):
    """the coordinator's start-transient test (5 Nov, AUDIT_PIPELINE.md): the production plain-Picard ladder (g7 rules =
    nnj.scheme defaults, warm start, ramp1d start, ramp fallback) at dt/h 2.5, 5, 10 over 300 h_RK3 from the stored
    state at c = 0 and at c = 100, error against the stored reference at the window end; and ONE formula / member step
    from exact stored states at c = 0 and c = 100 (probe numerics), local error at c + 3 dt"""
    fp = os.path.join(a.out, "json", "h5_%s.json" % a.case)
    if done(fp):
        say("h5 %s: done" % a.case)
        return 0
    FS, NJ, jax, case, RF = wire(a.case)
    from integrators.scheme import march3 as M3
    out = dict(case=a.case, h_rk3=case.h, commit=git_commit(), job=os.environ.get("SLURM_JOB_ID"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ladder=[], local=[],
               rule="production g7 plain Picard (nnj.scheme defaults), start ramp1d, window %d h from c in %s" % (
                   H5_WIN, list(H5_STARTS)))
    for c_s in H5_STARTS:
        u_s = case.ref_state(c_s)
        uT = case.ref_state(c_s + H5_WIN)
        if u_s is None or uT is None:
            out["ladder"].append(dict(c_start=c_s, error="no stored reference at c %d or %d" % (c_s, c_s + H5_WIN)))
            continue
        for m in H5_M:
            rec = dict(c_start=c_s, dt_over_h=m, window_h=H5_WIN)
            tw = time.perf_counter()
            try:
                sch = NJ.scheme(case)
                res = M3.march(sch, u_s, case.t0 + c_s * case.h, m * case.h, case.t0 + (c_s + H5_WIN) * case.h,
                               start="ramp1d")
                case.prob.take()
                rec.update(status=res["status"], t_end_c=(float(res["t"]) - case.t0) / case.h,
                           n_subfb=int(sch.cnt.d.get("n_subfb", 0)), err=FS.err_rec(res["u"], uT, RF, case.prob.norm))
            except Exception as ex:                       # noqa: BLE001
                rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
            rec["wall_s"] = time.perf_counter() - tw
            out["ladder"].append(rec)
            say("h5 %s ladder c %d dt/h %g: %s err %s" % (a.case, c_s, m, {k: rec.get(k) for k in (
                "status", "n_subfb", "error")}, (rec.get("err") or {}).get("rel_l2")))
            wjson(fp, out)
    base, member, _src = probe_opts_checked()
    for c_s in H5_STARTS:
        for kind, opts in (("formula", base), ("member", member)):
            for m in H5_LOCAL_M:
                rec = dict(c=c_s, kind=kind, dt_over_h=m)
                try:
                    us = [case.ref_state(c_s + k * m) for k in range(4)]
                    sch = NJ.scheme(case, opts=dict(opts))
                    S, _ = sch.exact_history(us[0], us[1], us[2], case.t0 + c_s * case.h, m * case.h)
                    S2, rr = sch.step(S, m * case.h)
                    case.prob.take()
                    rec.update(fell_back=(bool(rr.get("substep_fallback")) if kind == "formula" else None),
                               err=FS.err_rec(S2["u"], us[3], RF, case.prob.norm))
                except Exception as ex:                   # noqa: BLE001
                    rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
                out["local"].append(rec)
        wjson(fp, out)
    sm = {}
    for c_s in H5_STARTS:
        rows = [r for r in out["ladder"] if r.get("c_start") == c_s and r.get("status") == "ok" and r.get("err")]
        rows.sort(key=lambda r: r["dt_over_h"])
        for k in ("rel_l2", "scheme"):
            sm["ladder_c%d_%s" % (c_s, k)] = dict(
                dt=[r["dt_over_h"] for r in rows], err=[r["err"][k] for r in rows],
                fallbacks=[r["n_subfb"] for r in rows], pairs=pair_slopes([r["dt_over_h"] for r in rows],
                                                                           [r["err"][k] for r in rows]))
        for kind in ("formula", "member"):
            rows = [r for r in out["local"] if r["c"] == c_s and r["kind"] == kind and r.get("err") and not r.get("fell_back")]
            sm["local_c%d_%s" % (c_s, kind)] = ls_slope([r["dt_over_h"] for r in rows], [r["err"]["scheme"] for r in rows])
    out["summary"] = sm
    out["complete"] = True
    wjson(fp, out)
    say("h5 %s summary: %s" % (a.case, json.dumps(sm)[:800]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("h1", "h24", "h3", "h5"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--xp", default="numpy", choices=("numpy", "jax"))
    ap.add_argument("--case", default=None, choices=(None, "KHr_64", "TGVL_64"))
    ap.add_argument("--flux", default="stock", choices=("stock", "smooth"))
    a = ap.parse_args(argv)
    try:
        return {"h1": h1, "h24": h24, "h3": h3, "h5": h5}[a.cmd](a)
    except Exception as ex:                               # noqa: BLE001
        print("FAILED %s: %s\n%s" % (a.cmd, ex, traceback.format_exc()), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
