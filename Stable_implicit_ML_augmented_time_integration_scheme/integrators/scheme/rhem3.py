"""integrators.scheme.rhem3 -- the THREE-STEP order-5 member (rHEM3, the 1-D "SANAA-5" exact scheme) on the 3-D lane, a
sibling of the production two-step scheme (scheme/rhem2.py, unchanged).  Element table and open items: scheme/RHEM3.md.

Step (W-form, X = dt L, W = EW / E, N(u) = f(u) - L u, Ndot(u) = J(u) f(u) + f_t - L f(u)):
    u - dt W1(X) N(u) - dt^2 Wd(X) Ndot(u) = (P/E)(X) u_n + dt W0(X) N_n + dt Wm1(X) N_{n-1} + dt Wm2(X) N_{n-2}
    E(z) = 1 - (3/5) z + (3/20) z^2 - (1/60) z^3   (Pade (2,3)),   P = [1, 2/5, 1/20],  EW1 = [307/540, -3/20, 1/60],
    EW0 = [19/40, 1/20], EWm1 = [-1/20], EWm2 = [7/1080], EWd = [-19/180, 1/60], EW_omega = [3/10]
    (exact rationals in weights/rhem3_Q23.json, sha256 asserted against weights/SHA256.txt).
E^-1 by partial fractions: one real pole and one complex pair -> one REAL and one COMPLEX shifted solve
(I - g dt L) w = v per action (prob's Lmake(u).solve; on the 3-D stack the exact-energy-row MG-GMRES of
rhs/jaxfluids_heat.L3D, complex128 for the complex shift).

The step is the 1-D reference integrators/sanaa/rhem3.py (HighOrderIntegration_18oct_v2, RHEM3._step_core) in its f-form:
  r     = P(X) u_n + h EW0(X) N_n + h EWm1(X) N_{n-1} + h EWm2(X) N_{n-2}       (one Horner pass, at the step's L)
  G(u)  = u - E^-1 [ r + h EW1(X) N(u) + h^2 EWd(X) Ndot(u) ]                   (one action per pass)
  predictor: 'rational' (cubic N-extrapolation through the explicit step, ONE action) | 'quintic' (action-free quintic
             Hermite extrapolation of u) | 'ml3' (quintic + the Step-1 net), guard: admissible and
             |u^P - u_n| <= 3 |u_n - u_{n-1}| + 0.5 |u_n|, else the rational predictor (free predictors), else 2 u_n - u_{n-1}
             if admissible, else u_n.  First step (no estimate yet): rational.
  passes: Picard u <- u - G(u) with the contraction-rate stop  fac(q) |du_k| <= theta e_prev  or |du_k| <= tol (1 + |u^P|),
          fac = q ('q') or q / (1 - q), q = min(0.9, q) ('exact'); q = the carried rate on pass 0, then the measured ratio
          |du_k| / |du_{k-1}| (secant rate when a pass net is on).  Cap 60 passes.
  L: at the predictor ('pred', the 3-D production rule: one re-linearisation per step; DEFAULT), at every iterate
     ('iterate', the 1-D default) or when the pass was slow ('adaptive'); record field Lfresh.
  Newton fallback: 'predicted' (the 3-D two-step production rule: rho = W1(0) dt |(J - L) dP| / |dP| > 0.5 before a pass
     -> Newton-GMRES for the rest of the step; DEFAULT) or 'measured' (the 1-D rule: measured rate > picard_rate -> L
     refresh (iterate / adaptive), then Newton-GMRES).
  estimate: alpha = -1/36 N_{n-2} + 1/4 N_{n-1} + 1/4 N_n + 1/2 h Ndot_n - 17/36 N_{n+1} + 1/6 h Ndot_{n+1};
     e_sharp = h |E^-1 EW_omega alpha| (ONE action) or the learned estimate e_bound 10^min(0, net) (est_net).
Start (the two-step production rules, plan decision D9): 'half2' (default) or 'ramp<K>' by the two-step package's one-step
member to t0 + dt, then ONE tight two-step step to t0 + 2 dt, then the first three-step step tight (damped Newton to
1e-9 (1 + |u|)), Newton guess the guarded predictor or u_n (tight_guess='u_n').  'exact' history (u1, u2 given) is
offered for identity tests; option first='estimate' gives the 1-D first step (estimate at the predictor, then passes).
StepFail -> scheme/march3.py halves dt and restarts.

Control flow is host-driven, exactly like the production two-step scheme and L3D: every stop test, guard and switch
reads a float on the host, and the GMRES Arnoldi (inner shifted solves and the outer Newton) keeps its Hessenberg on the
host.  The vector kernels (quintic extrapolation, alpha, pole combination) are jitted with h / weights as traced scalars
when prob.xp is jax.numpy (retraces counted); the primitives (f, J v, L v, solves) are prob's own jitted functions.
Every primitive is counted twice: rhem2-compatible Counters (plus n_pass, n_Lrefresh, ...) and the ledger3d Ledger
(component, key) that prices the run (Cmeas).  Pure python at import (numpy; jax only through prob.xp).
"""
import hashlib as _hashlib
import json as _json
import math
import os as _os
import sys as _sys
import time
from fractions import Fraction as Fr

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_SIROOT = _os.path.dirname(_os.path.dirname(_HERE))
if _SIROOT not in _sys.path:
    _sys.path.append(_SIROOT)
from integrators.scheme import rhem2 as R2  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402

StepFail = R2.StepFail

# ------------------------------------------------------------------------------------------------ coefficients (exact)
_WDIR = _os.path.join(_os.path.dirname(_HERE), "weights")
_WFILE = _os.path.join(_WDIR, "rhem3_Q23.json")


def _load_coefficients():
    raw = open(_WFILE, "rb").read()
    sha = _hashlib.sha256(raw).hexdigest()
    rec = {}
    for ln in open(_os.path.join(_WDIR, "SHA256.txt"), encoding="utf-8"):
        p = ln.split()
        if len(p) >= 2 and not ln.startswith("#"):
            rec[p[1]] = p[0]
    assert rec.get("rhem3_Q23.json") == sha, ("weights/rhem3_Q23.json changed: sha256", sha, rec.get("rhem3_Q23.json"))
    d = _json.loads(raw.decode("utf-8"))["coefficients"]
    return {k: [Fr(x) for x in v] for k, v in d.items()}


EX3 = _load_coefficients()
for _k, _n in (("E", 4), ("P", 3), ("EW1", 3), ("EW0", 2), ("EWm1", 1), ("EWm2", 1), ("EWd", 2), ("EWom", 1),
               ("ALPHA3", 6), ("PRED3_N", 4), ("PRED3_ND", 4), ("QUINTIC", 6)):
    assert len(EX3[_k]) == _n, (_k, EX3[_k])
# the scheme's order conditions, exact (a transcription error cannot pass): E(0) = 1, P(0) = 1 and
# P(0) + EW1(0) + EW0(0) + EWm1(0) + EWm2(0) consistency on u = const / u = t at x = 0 (sum of N-weights = 1)
assert EX3["E"][0] == 1 and EX3["P"][0] == 1
assert EX3["EW1"][0] + EX3["EW0"][0] + EX3["EWm1"][0] + EX3["EWm2"][0] == 1, "N-weights at x = 0 must sum to 1"
assert sum(EX3["QUINTIC"][0::2]) == 1, "quintic extrapolation weights on u must sum to 1"
C3 = {k: [float(x) for x in v] for k, v in EX3.items()}
HEM3 = {k: C3[k] for k in ("E", "P", "EW1", "EW0", "EWm1", "EWm2", "EWd", "EWom")}
ALPHA3, PRED3_N, PRED3_ND, QUINTIC = (tuple(C3[k]) for k in ("ALPHA3", "PRED3_N", "PRED3_ND", "QUINTIC"))
W1_0 = C3["EW1"][0] / C3["E"][0]                      # W1(0) = 307/540: the contraction factor of the passes at x = 0

STOP_BOUNDS = ("q", "exact")
STOP_BOUND_CODE = {"q": 0.0, "exact": 1.0}
STOP_QCAP = 0.9
PASS_CAP = 60
PICARD_RATE_PRED = 0.5                                # 'predicted' fallback threshold (the two-step production value)
TIGHT = R2.TIGHT


def stop_factor(rate, bound):
    """multiplier of |du_k| in the stop test (1-D rhem3.stop_factor, statement for statement)"""
    if bound == "q":
        return rate
    q = float(rate)
    if not math.isfinite(q) or q < 0.0:
        q = STOP_QCAP
    q = min(STOP_QCAP, q)
    return q / (1.0 - q)


def _pf3():
    """poles / residues / shifts of 1/E for the Pade (2,3) denominator: numpy roots + 3 Newton polishes on E (rhem2._pf)"""
    import numpy as np
    E = C3["E"]
    Ef = lambda x: E[0] + E[1] * x + E[2] * x ** 2 + E[3] * x ** 3          # noqa: E731
    Ep = lambda x: E[1] + 2 * E[2] * x + 3 * E[3] * x ** 2                  # noqa: E731
    roots = np.roots(E[::-1])
    re_ = [complex(r) for r in roots if abs(r.imag) < 1e-12]
    up = [complex(r) for r in roots if r.imag > 1e-12]
    assert len(re_) == 1 and len(up) == 1, roots
    out = []
    for r in (re_[0].real, up[0]):
        for _ in range(3):
            r = r - Ef(r) / Ep(r)
        A = 1.0 / Ep(r)
        out.append({"rho": complex(r), "A": complex(A), "g": complex(1.0 / r), "c": complex(-A / r)})
    return out


PF3 = _pf3()
G1, C1 = PF3[0]["g"].real, PF3[0]["c"].real
G2, C2 = PF3[1]["g"], PF3[1]["c"]
_C1_RAW = C1
C1 = 1.0 - 2.0 * C2.real                              # zeroth moment exact: c1 + 2 Re c2 = 1 / E(0) = 1 (rhem2 rule)
assert abs(C1 - _C1_RAW) <= 1e-13 * abs(_C1_RAW), (C1, _C1_RAW)
RHO1, RHO2 = PF3[0]["rho"].real, PF3[1]["rho"]
# 1/E(x) = sum_k A_k / (x - rho_k) checked at three points (the partial fractions are exact to rounding)
for _x in (-0.7, -3.0, -40.0):
    _e = 1.0 / (C3["E"][0] + C3["E"][1] * _x + C3["E"][2] * _x ** 2 + C3["E"][3] * _x ** 3)
    _pfv = C1 / (1.0 - G1 * _x) + 2.0 * (C2 / (1.0 - G2 * _x)).real
    assert abs(_pfv - _e) <= 1e-13 * abs(_e), (_x, _pfv, _e)

OPTIONS = {
    "pred": "rational",            # 'rational' | 'quintic' | 'ml3' (needs pred_net)
    "pred_fallback": True,         # free predictor failing the guard / the rate test -> the rational predictor
    "stop_bound": "exact",         # 'q' | 'exact'
    "picard_rate": 0.9,            # 'measured' rule threshold (1-D base value)
    "fallback": "predicted",       # 'predicted' (3-D production) | 'measured' (1-D)
    "newton_switch": True,         # 'measured': after the refreshes, switch to Newton-GMRES (False: fail the step, 1-D default)
    "L_at": "pred",                # 'pred' | 'iterate' | 'adaptive'
    "max_refresh": 3,
    "refresh_rate": 0.2,
    "first": "tight",              # first three-step step after a start: 'tight' (damped Newton) | 'estimate' (1-D)
    "tight_guess": "pred",         # 'pred' | 'u_n'  (Newton guess on the tight step)
    "cap_action": "fail",          # 60 passes reached: 'fail' (StepFail) | 'accept' (1-D: keep the last iterate)
    "check_admissible": True,      # admissibility after every pass (3-D production); False = the 1-D loop
    "newton_tol": 1e-9,
    "est": "exact",                # 'exact' | 'ml' (needs est_net)
    "est_check": 32,
    "pass_secant": None,           # None: secant rate rules on iff a pass net is on (1-D v3 rule)
    "start": "half2",
}


class Counters3(R2.Counters):
    KEYS = R2.Counters.KEYS + ("n_pass", "n_Lrefresh", "n_Lform", "n_predfb", "n_predguard", "n_firstest", "n_NN",
                               "n_MAC", "n_feat", "n_est_check")


def _size(a):
    s = getattr(a, "size", None)
    return int(s) if s is not None else 1


class _CountedProb:
    """the problem seen through the ledger: dot / norm charged as vector ops, admissible atomic.  Every other attribute
    is the problem's own (numerics unchanged)."""

    def __init__(self, p, led):
        self._p = p
        self._led = led

    def __getattr__(self, k):
        return getattr(self._p, k)

    def dot(self, a, b):
        self._led.charge(LG.vkey("dot", _size(a)))
        return self._p.dot(a, b)

    def norm(self, a):
        self._led.charge(LG.vkey("norm", _size(a)))
        return self._p.norm(a)

    def admissible(self, u):
        with self._led.atomic("admissible"):
            return self._p.admissible(u)


class _PredFallback(Exception):
    pass


class _NoContract(Exception):
    pass


def _is_jax(xp):
    return getattr(xp, "__name__", "").startswith("jax")


class RHEM3(R2.RHEM2):
    """the three-step scheme; prob interface as rhem2.RHEM2.  See the module docstring and RHEM3.md."""

    def __init__(self, prob, fields=None, pass_net=None, est_net=None, pred_net=None, record=None, record_passes=None,
                 trace=None, pass_tight=None, timing=False, **opts):
        r2kw = {k: opts.pop(k) for k in ("nohess", "theta", "gmres_max", "tcyc") if k in opts}
        for k in opts:
            if k not in OPTIONS:
                raise ValueError("RHEM3: unknown option %r (offered: %s)" % (k, ", ".join(sorted(OPTIONS))))
        self.o = dict(OPTIONS, **opts)
        o = self.o
        assert o["pred"] in ("rational", "quintic", "ml3"), o["pred"]
        assert o["stop_bound"] in STOP_BOUNDS, o["stop_bound"]
        assert o["fallback"] in ("predicted", "measured"), o["fallback"]
        assert o["L_at"] in ("pred", "iterate", "adaptive"), o["L_at"]
        assert o["first"] in ("tight", "estimate"), o["first"]
        assert o["tight_guess"] in ("pred", "u_n"), o["tight_guess"]
        assert o["cap_action"] in ("fail", "accept"), o["cap_action"]
        assert o["est"] in ("exact", "ml"), o["est"]
        if o["pred"] == "ml3":
            assert pred_net is not None, "pred='ml3' needs pred_net"
        if o["est"] == "ml":
            assert est_net is not None, "est='ml' needs est_net"
        self.led = LG.Ledger()
        R2.RHEM2.__init__(self, _CountedProb(prob, self.led), **r2kw)
        self.prob_raw = prob
        self.cnt = Counters3()
        self.fields, self.pass_net, self.est_net, self.pred_net = fields, pass_net, est_net, pred_net
        self.record, self.record_passes, self.trace, self.pass_tight = record, record_passes, trace, pass_tight
        self.pass_rules = pass_net is not None and (o["pass_secant"] if o["pass_secant"] is not None else True)
        self.timer = LG.SyncTimer(timing)
        self.retrace = LG.RetraceCounter()
        self._den = "Q23"
        self.e_log, self.e_check = [], []
        self._nest = 0
        self._q_meas = None
        self._kern = self._build_kernels()

    # ------------------------------------------------------------------------------------------- kernels (jitted on jax)
    def _build_kernels(self):
        def quintic(uq, fq, um, fm, un, fn, h, w):
            return w[0] * uq + w[1] * h * fq + w[2] * um + w[3] * h * fm + w[4] * un + w[5] * h * fn

        def alpha_parts(fq, fm, fn, Jfn, fu, Jfu, uq, um, un, u, h, a):
            a_f = a[0] * fq + a[1] * fm + a[2] * fn + a[3] * h * Jfn + a[4] * fu + a[5] * h * Jfu
            a_u = a[0] * uq + a[1] * um + a[2] * un + a[3] * h * fn + a[4] * u + a[5] * h * fu
            return a_f, a_u

        def polecomb(w1, w2, c1, c2):
            return c1 * w1 + 2.0 * (c2 * w2).real

        ks = {"quintic": quintic, "alpha_parts": alpha_parts, "polecomb": polecomb}
        if _is_jax(self.p.xp):
            import jax
            ks = {k: jax.jit(self.retrace.wrap(k, f)) for k, f in ks.items()}
        return ks

    def _V(self, kind, n, k=1):
        if k:
            self.led.charge(LG.vkey(kind, n), int(k))

    # ------------------------------------------------------------------------------------------- counted primitives
    def f(self, u, t):
        with self.led.atomic("f"):
            return self.timer.time("f", R2.RHEM2.f, self, u, t)

    def jvp(self, u, v, t):
        with self.led.atomic("jv"):
            return self.timer.time("jv", R2.RHEM2.jvp, self, u, v, t)

    def hvp(self, u, v, w, t):
        with self.led.atomic("hv"):
            return self.timer.time("hv", R2.RHEM2.hvp, self, u, v, w, t)

    def Lap(self, v):
        with self.led.atomic("L_apply"):
            return self.timer.time("L_apply", R2.RHEM2.Lap, self, v)

    def setL(self, u):
        self.cnt.d["n_Lform"] += 1
        with self.led.atomic("L_form[3d]"):
            self.timer.time("L_form[3d]", R2.RHEM2.setL, self, u)

    def ft(self, u, t):
        return self.p.ft(u, t)

    def solve(self, g, v, dt, tan=False):
        cplx = isinstance(g, complex) and g.imag != 0.0
        kind = "c" if cplx else "r"
        ss = getattr(self.prob_raw, "solves", None)
        n0 = len(ss) if isinstance(ss, list) else None
        with self.led.component("einv"):
            with self.led.atomic("solve_" + kind):
                w = self.timer.time("solve_" + kind, R2.RHEM2.solve, self, g, v, dt, tan)
            ss = getattr(self.prob_raw, "solves", None)
            if n0 is not None and isinstance(ss, list) and len(ss) > n0:
                s = ss[-1]
                self.led.info("vcycle_" + kind, int(s.get("vcycles") or 0))
                self.led.info("gmres_it_" + kind, int(s.get("vcycles") or 0) if not s.get("fixed") else 0)
        return w

    def kappa(self, u):
        if self.fields is None:
            return None
        with self.led.atomic("kappa"):
            return self.fields.kappa(u)

    def speed(self, u):
        if self.fields is None:
            return None
        with self.led.atomic("speed"):
            return self.fields.speed(u)

    def _nn(self, net, *x):
        with self.led.atomic(LG.net_key(net)):
            out = self.timer.time(LG.net_key(net), net.infer, *x)
        self.cnt.d["n_NN"] += 1
        return out

    def _feat(self, fn, key=None):
        """one whole run-time feature build, charged as ONE key.  key: the builder's name ('feat[pass_channels]', ...),
        given explicitly: the 1-D lambda rule (ledger3d.feat_key, the first name a lambda loads) would read the MODULE
        alias of `lambda: F3.pass_channels(...)` and charge all three builders as 'feat[F3]', a key no price table holds"""
        key = key or LG.feat_key(fn)
        with self.led.component("feat"):
            out = self.timer.time(key, fn)
            self.led.charge(key)
        self.cnt.d["n_feat"] += 1
        return out

    # ------------------------------------------------------------------------------------------- the rational action
    def einv(self, v, dt, tan=False):
        n = _size(v)
        if self._den == "E3":                            # the two-step package's start members (rhem2 poles)
            out = R2.RHEM2.einv(self, v, dt, tan)
        else:
            assert self._den == "Q23", self._den
            self.cnt.d["n_actions"] += 1
            w1 = self.solve(G1, v, dt, tan)
            w2 = self.solve(G2, v, dt, tan)
            out = self._kern["polecomb"](w1, w2, C1, C2)
        with self.led.component("einv"):
            self._V("scale", n)
            self._V("vop", n)
            self._V("axpy", n)
        return out

    def _polewise(self, terms, dt, tan=False):
        raise AssertionError("polewise is a two-step ablation; not offered by the three-step scheme")

    def _vterms(self, terms):
        """rhem2.weighted / horner coefficient grouping, charged: one scale per filled slot, one axpy per further term"""
        deg = max(len(p) for p, _, _ in terms) - 1
        V = []
        n = None
        for k in range(deg + 1):
            acc = None
            for p, s, v in terms:
                if k < len(p) and p[k] != 0.0:
                    n = _size(v)
                    if acc is None:
                        acc = (s * p[k]) * v
                        self._V("scale", n)
                    else:
                        acc = acc + (s * p[k]) * v
                        self._V("axpy", n)
            V.append(acc)
        return deg, V, n

    def weighted(self, terms, dt, extra=None, tan=False):
        """rhem2.RHEM2.weighted (same arithmetic), charged"""
        if self.polewise:
            return self._polewise(terms + (extra or []), dt, tan)
        deg, V, n = self._vterms(terms)
        acc = V[deg]
        for k in range(deg - 1, -1, -1):
            acc = dt * self.Lap(acc) if V[k] is None else V[k] + dt * self.Lap(acc)
            self._V("scale" if V[k] is None else "axpy", n)
        if extra is not None:
            acc = acc + extra
            self._V("axpy", n)
        return self.einv(acc, dt, tan)

    def horner(self, terms, dt):
        deg, V, n = self._vterms(terms)
        acc = V[deg]
        for k in range(deg - 1, -1, -1):
            acc = dt * self.Lap(acc) if V[k] is None else V[k] + dt * self.Lap(acc)
            self._V("scale" if V[k] is None else "axpy", n)
        return acc

    def gmres(self, A, b, rtol):
        """rhem2.RHEM2.gmres (same arithmetic) with its vector updates charged (dot / norm through the counted problem)"""
        with self.led.component("gmres"):
            n = _size(b)
            x, info = self._gmres_body(A, b, rtol, n)
        return x, info

    def _gmres_body(self, A, b, rtol, n):
        import numpy as np
        p = self.p
        bn = p.norm(b)
        if not (bn > 0.0) or not math.isfinite(bn):
            return 0.0 * b, {"its": 0, "rel": 0.0 if bn == 0.0 else float("nan"), "status": "zero_rhs" if bn == 0.0
                             else "nonfinite_rhs"}
        m = self.gmres_max
        V = [b / bn]
        self._V("scale", n)
        H = np.zeros((m + 1, m))
        g = np.zeros(m + 1)
        g[0] = bn
        cs, sn = np.zeros(m), np.zeros(m)
        k_used, rel, status = 0, 1.0, "maxit"
        for k in range(m):
            self.cnt.d["n_krylov"] += 1
            w = A(V[k])
            for _ in range(2):
                for i in range(k + 1):
                    hij = p.dot(V[i], w)
                    H[i, k] += hij
                    w = w - hij * V[i]
                    self._V("axpy", n)
            hn = p.norm(w)
            H[k + 1, k] = hn
            for i in range(k):
                a, bb = H[i, k], H[i + 1, k]
                H[i, k], H[i + 1, k] = cs[i] * a + sn[i] * bb, -sn[i] * a + cs[i] * bb
            a, bb = H[k, k], H[k + 1, k]
            den = math.hypot(a, bb)
            cs[k], sn[k] = (a / den, bb / den) if den > 0 else (1.0, 0.0)
            H[k, k], H[k + 1, k] = cs[k] * a + sn[k] * bb, 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            k_used = k + 1
            rel = abs(g[k + 1]) / bn
            if not math.isfinite(rel):
                status = "nonfinite"
                break
            if rel <= rtol:
                status = "ok"
                break
            if hn == 0.0:
                status = "breakdown"
                break
            V.append(w / hn)
            self._V("scale", n)
        y = np.linalg.solve(np.triu(H[:k_used, :k_used]), g[:k_used]) if k_used else np.zeros(0)
        x = None
        for i in range(k_used):
            x = float(y[i]) * V[i] if x is None else x + float(y[i]) * V[i]
            self._V("scale" if i == 0 else "axpy", n)
        if status == "maxit" and rel > R2.GMRES_STAG:
            status = "stagnation"
        return x, {"its": k_used, "rel": float(rel), "status": status}

    # ------------------------------------------------------------------------------------------- 1-D polynomial algebra
    def _comb(self, terms):
        """terms = [(coeffs, vector, scalar)] -> list c_i = sum scalar*coeffs[i]*vector (1-D RHEM2._comb, charged)"""
        xp = self.p.xp
        d = max(len(c) for c, _, _ in terms)
        out = [None] * d
        for c, v, a in terms:
            for i, ci in enumerate(c):
                w = (a * ci) * v
                out[i] = w if out[i] is None else out[i] + w
        n_ = _size(terms[0][1])
        ne = sum(len(c) for c, _, _ in terms)
        nfill = sum(o is not None for o in out)
        self._V("scale", n_, nfill)
        self._V("axpy", n_, ne - nfill)
        self._V("vop", n_, d - nfill)
        return [xp.zeros_like(terms[0][1]) if o is None else o for o in out]

    def _hornerX(self, h, cs):
        """sum_i (h L)^i c_i by Horner (1-D RHEM2._horner with Xv(v) = h L v)"""
        out = cs[-1]
        for c in reversed(cs[:-1]):
            out = h * self.Lap(out) + c
        self._V("axpy", _size(cs[-1]), len(cs) - 1)
        return out

    # ------------------------------------------------------------------------------------------- one three-step step
    def step(self, S, dt, tight=False):
        """S: {u, um, uq, f, fm, fq, Jf (= J f + f_t at u), t, e_prev, crate (Newton), crate_p (passes)}.
        Returns (new S, record).  StepFail on a failed attempt (its record appended to the exception)."""
        s0 = self.cnt.snap()
        l0 = self.led.snapshot()
        t0w = time.perf_counter()
        self._att = None
        base = {"kind": "three_step", "t": S["t"] + dt, "t_from": S["t"], "dt": dt, "tight": bool(tight)}
        try:
            S2, rec = self._step_body(S, dt, tight)
        except StepFail as ex:
            self._attempt_record(ex, s0, t0w, base)
            ex.records[-1]["ledger"] = _ckeys(self.led.diff(l0))
            raise
        rec.update(self.cnt.diff(s0))
        rec["ledger"] = _ckeys(self.led.diff(l0))
        rec["wall_s"] = time.perf_counter() - t0w
        return S2, rec

    def _fail3(self, msg, info):
        return self._fail(msg, info)

    def _step_body(self, S, h, tight):
        p, xp, o = self.p, self.p.xp, self.o
        un, um, uq, fn, fm, fq, Jfn, tn = S["u"], S["um"], S["uq"], S["f"], S["fm"], S["fq"], S["Jf"], S["t"]
        tn1 = tn + h
        n = _size(un)
        theta = self.theta
        e_prev = S.get("e_prev")
        crate_p, crate = S.get("crate_p", 1.0), S.get("crate", 1.0)
        first = e_prev is None
        if first and o["first"] == "tight":
            tight = True
        E, P, EW1, EW0, EWm1, EWm2, EWd, EWOM = (HEM3[k] for k in ("E", "P", "EW1", "EW0", "EWm1", "EWm2", "EWd", "EWom"))
        st = {"e_prev": e_prev, "crate_p": crate_p, "crate": crate, "q_meas": self._q_meas, "pass_buf": [],
              "dup_prev": None, "du_prev": None, "net_corr": 0.0, "tight_res": float("nan"), "stop": {}}
        e_prev_step = e_prev
        crate_start = crate_p
        Lpts = {}

        def setup(Lu):
            """L at the point Lu; r in the f-form (1-D setup(L) with fform=True)"""
            self.setL(Lu)
            d = {"L": self.L, "Lpt": Lu}
            r = self._hornerX(h, self._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0),
                                             (EWm1, fm, h), ([0.0] + list(EWm1), um, -1.0),
                                             (EWm2, fq, h), ([0.0] + list(EWm2), uq, -1.0)]))
            d["r"] = r
            return d

        def use(d):
            self.L = d["L"]
            self.Lpoint = d["Lpt"]
            return d

        def Nvec(d):
            if "Nn" not in d:
                use(d)
                d["Nn"] = fn - self.Lap(un)
                d["Nm"] = fm - self.Lap(um)
                d["Nq"] = fq - self.Lap(uq)
                d["Ndn"] = Jfn - self.Lap(fn)
                self._V("axpy", n, 4)
            return d

        Sd = [None]
        S0 = [None]

        def setup0():
            if S0[0] is None:
                S0[0] = setup(un)
            return use(S0[0])

        Fbox = [None]

        def G(u):
            with self.led.component("pass"):
                d = use(Sd[0])
                self.cnt.d["n_resid"] += 1
                fu = self.f(u, tn1)
                Fbox[0] = fu
                Jfu = self.jvp(u, fu, tn1) + self.ft(u, tn1)
                self._V("axpy", n, 3)
                return u - self.einv(d["r"] + self._hornerX(h, self._comb(
                    [(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Jfu, h * h), ([0.0] + list(EWd), fu, -h)])), h)

        G.Fbox = Fbox

        def rational_pred():
            with self.led.component("pred"):
                d = Nvec(setup0())
                Sd[0] = d
                NP = self._comb([([PRED3_N[0]], d["Nq"], 1.0), ([PRED3_N[1]], d["Nm"], 1.0),
                                 ([PRED3_N[2]], d["Nn"], 1.0), ([PRED3_N[3]], d["Ndn"], h)])[0]
                hNdP = self._comb([([PRED3_ND[0]], d["Nq"], 1.0), ([PRED3_ND[1]], d["Nm"], 1.0),
                                   ([PRED3_ND[2]], d["Nn"], 1.0), ([PRED3_ND[3]], d["Ndn"], h)])[0]
                self._V("axpy", n)
                use(d)
                return self.einv(d["r"] + self._hornerX(h, self._comb([(EW1, NP, h), (EWd, hNdP, h)])), h)

        # ---------------- predictor ----------------
        pmode = o["pred"]
        if first:
            pmode = "rational"
        free_pred = pmode in ("quintic", "ml3")
        with self.led.component("pred"):
            self._V("axpy", n, 5)
            self._V("scale", n)
            uQ = self._kern["quintic"](uq, fq, um, fm, un, fn, h, QUINTIC)
            if pmode == "quintic":
                uP = uQ
            elif pmode == "ml3":
                pred_channels3 = _features3d().pred_channels3        # local name = the builder's: ledger key feat[pred_channels3]
                net = self.pred_net
                kap, spd = self.kappa(un), self.speed(un)
                x, c, sQ = self._feat(lambda: pred_channels3(uq, um, un, fq, fm, fn, h, kap, spd,
                                                                self.fields.dx, consts=net.meta.get("consts"), xp=xp),
                                       key="feat[pred_channels3]")
                y = self._nn(net, x, c)
                self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
                uP = uQ + _bcast(xp, sQ, y) * y
                self._V("axpy", n)
            else:
                uP = None
        if uP is None:
            uP = rational_pred()
        guard_log = {}

        def guard(v):
            if not p.admissible(v):
                return True
            self._V("axpy", n, 2)
            lim = 3.0 * p.norm(un - um) + 0.5 * p.norm(un)
            dist = p.norm(v - un)
            guard_log.update(lim=lim, dist=dist)
            return dist > lim

        decision = pmode
        if guard(uP) and free_pred and o["pred_fallback"]:
            uP = rational_pred()
            self.cnt.d["n_predfb"] += 1
            free_pred = False
            decision = "rational (fallback)"
        if guard(uP):
            ul = 2.0 * un - um
            self._V("axpy", n)
            if p.admissible(ul):
                uP, decision = ul, "linear"
            else:
                uP, decision = un, "u_n"
            self.cnt.d["n_predguard"] += 1
        if tight and o["tight_guess"] == "u_n":
            uP, decision = un, "u_n (tight_guess)"
        uP0 = uP

        # ---------------- tight first step (3-D production) ----------------
        if tight:
            d = setup(uP)
            Sd[0] = d
            with self.led.component("newton"):
                u1, ninfo = self.newton(uP, tn1, h, d["r"], EW1, EWd, True, None, crate)
            use(d)
            for c_ in ninfo["corr"]:
                c_.setdefault("mode", "tight_newton")
            self.cnt.d["n_corr_newton"] += len(ninfo["corr"])
            cs = ninfo["corr"]
            crate = (cs[1]["du"] / cs[0]["du"]) if len(cs) >= 2 and cs[0]["du"] and cs[1]["du"] is not None else 1.0
            u = u1
            npass_step = 0
            stop_kind = ninfo.get("stop")
        else:
            # ---------------- first step (1-D semantics): estimate at the predictor ----------------
            first_est = False
            if first:
                d = Nvec(Sd[0] if Sd[0] is not None else setup0())
                Sd[0] = d
                with self.led.component("est"):
                    use(d)
                    fP = self.f(uP, tn1)
                    NP_ = fP - self.Lap(uP)
                    NdP_ = self.jvp(uP, fP, tn1) + self.ft(uP, tn1) - self.Lap(fP)
                    aP = (ALPHA3[0] * d["Nq"] + ALPHA3[1] * d["Nm"] + ALPHA3[2] * d["Nn"] + ALPHA3[3] * h * d["Ndn"]
                          + ALPHA3[4] * NP_ + ALPHA3[5] * h * NdP_)
                    self._V("axpy", n, 8)
                    self._V("scale", n, 2)
                    st["e_prev"] = float(p.norm(h * self.einv(self._hornerX(h, self._comb([(EWOM, aP, 1.0)])), h)))
                self.cnt.d["n_firstest"] += 1
                first_est = True
            e_prev_step = st["e_prev"]
            fb = free_pred and o["pred_fallback"]
            try:
                try:
                    u = self._solve_from(uP, fb or first_est, st, Sd, setup, setup0, use, G, un, h, tn, tn1, theta)
                except _PredFallback:
                    if free_pred and fb:
                        self.cnt.d["n_predfb"] += 1
                        uP = rational_pred()
                        uP0 = uP
                        decision = "rational (rate fallback)"
                    if first_est:
                        raise _NoContract("first step: corrections did not contract")
                    u = self._solve_from(uP, False, st, Sd, setup, setup0, use, G, un, h, tn, tn1, theta)
            except (_NoContract, _PredFallback) as ex:
                raise self._fail3(str(ex) or "corrections do not contract", {"k": None, "mode": "picard"})
            npass_step = st.get("npass_step", 0)
            stop_kind = st["stop"].get("kind")
            crate_p, crate = st["crate_p"], st["crate"]
            ninfo = {"corr": st.get("hist", []), "stop": stop_kind}
        xpall = xp.all
        if not bool(xpall(xp.isfinite(u))):
            raise self._fail3("nonfinite accepted state", {"k": None, "mode": "accept"})
        if not p.admissible(u):
            raise self._fail3("inadmissible accepted state", {"k": None, "mode": "accept"})
        self._att = None

        # ---------------- embedded estimate at the accepted state ----------------
        d = use(Sd[0])
        with self.led.component("est"):
            fu = self.f(u, tn1)
            Jfu = self.jvp(u, fu, tn1) + self.ft(u, tn1)
            self._nest += 1
            a_f, a_u = self._kern["alpha_parts"](fq, fm, fn, Jfn, fu, Jfu, uq, um, un, u, h, ALPHA3)
            alpha = a_f - self.Lap(a_u)
            self._V("axpy", n, 12)
            self._V("scale", n, 2)
            e_bound = float(EWOM[0] * h * p.norm(alpha))
            e_feat = None
            if o["est"] == "ml":
                est_features = _features3d().est_features            # local name = the builder's: ledger key feat[est_features]
                net = self.est_net
                kap = self.kappa(un)
                feats, eb, es = self._feat(lambda: est_features(alpha, h, kap, self.fields.dx, self.fields.w,
                                                                   ewom=EWOM[0], xp=xp),
                                                key="feat[est_features]")
                self.cnt.d["n_MAC"] += int(net.meta["macs"])
                import numpy as np
                z = (np.asarray(feats, dtype=float) - np.asarray(net.meta["mu"])) / np.asarray(net.meta["sd"])
                e_est = float(eb * 10 ** min(0.0, float(self._nn(net, z))))
                e_feat = [float(v) for v in np.asarray(feats)]
                if (self._nest % int(o["est_check"])) == 0:
                    ev = h * self.einv(self._hornerX(h, self._comb([(EWOM, alpha, 1.0)])), h)
                    self.e_check.append((tn1, float(p.norm(ev)), e_est))
                    self.cnt.d["n_est_check"] += 1
            else:
                e_vec = h * self.einv(self._hornerX(h, self._comb([(EWOM, alpha, 1.0)])), h)
                self._V("scale", n)
                e_est = float(p.norm(e_vec))
            self.e_log.append((tn1, e_est))

        rec = {"t": tn1, "dt": h, "status": "accepted", "kind": "three_step", "t_from": tn, "tight": bool(tight),
               "first": bool(first), "predictor": decision, "guard_detail": guard_log, "e_est": e_est,
               "e_bound": e_bound, "e_prev_used": e_prev_step, "e_features": e_feat, "npass": npass_step,
               "stop": stop_kind, "n_corr_step": len(ninfo["corr"]), "modes": [c.get("mode") for c in ninfo["corr"]],
               "rho": [c.get("rho") for c in ninfo["corr"]], "rates": [c.get("rate") for c in ninfo["corr"]],
               "krylov_per_corr": [c.get("gmres_its") for c in ninfo["corr"]], "crate_p": crate_p, "crate_n": crate,
               "refreshed": st.get("refreshed", 0), "L_at": o["L_at"], "fallback": o["fallback"]}
        rec.update({k: st["stop"].get(k, float("nan")) for k in ("rate0", "nd1", "rate_stop", "stop_fac")})
        rec["stop_bound"] = STOP_BOUND_CODE[o["stop_bound"]]
        rec["theta"] = theta
        if self.record is not None:
            self.record.append(dict(h=h, t=tn, un=un, um=um, uq=uq, fn=fn, fm=fm, fq=fq, uP=uP0, u1=u, alpha=alpha,
                                    e_sharp=e_est, e_bound=e_bound, kappa=self.kappa(un), upp=Jfn,
                                    dx=getattr(self.fields, "dx", None), ncorr=0, rate0=rec["rate0"], npass=npass_step,
                                    nd1=rec["nd1"], e_prev_used=e_prev_step if e_prev_step is not None else float("nan"),
                                    theta=theta, stop_bound=rec["stop_bound"], rate_stop=rec["rate_stop"],
                                    stop_fac=rec["stop_fac"], Jf1=Jfu, tight=bool(tight)))
        if self.record_passes is not None:
            ep = float(e_prev_step) if e_prev_step is not None else float("nan")
            # vel = the speed at the ITERATE u^(k) (the quantity the pass net is fed at run time); record-only, uncounted
            for q in st["pass_buf"]:
                q.pop("t_pass0", None)
                self.record_passes.append(dict(q, h=h, t_step=float(tn), ustar=u, un=un, dx=getattr(self.fields, "dx", None),
                                               npass=len(st["pass_buf"]), ustar_res=float(st["tight_res"]), e_prev=ep,
                                               vel=(q["vel"] if q.get("vel") is not None else
                                                    (self.fields.speed(q["u"]) if self.fields is not None else None)),
                                               crate_start=float(crate_start)))
        S2 = {"u": u, "um": un, "uq": um, "f": fu, "fm": fn, "fq": fm, "Jf": Jfu, "t": tn1, "e_prev": e_est,
              "crate": crate, "crate_p": crate_p}
        return S2, rec

    def _solve_from(self, uP, fb, st, Sd, setup, setup0, use, G, un, h, tn, tn1, theta):
        """1-D solve_from: L at the predictor (L_at pred / iterate / adaptive), then the pass loop; a failure there with
        no predictor fallback retries once with L(u_n) (the 1-D rule), else StepFail"""
        xp = self.p.xp
        if bool(xp.all(xp.isfinite(uP))):
            try:
                Sd[0] = setup(uP)
                return self._passes(uP, fb, st, Sd, setup, use, G, un, h, tn, tn1, theta)
            except _PredFallback:
                raise
            except _NoContract:
                if fb:
                    raise _PredFallback()
                Sd[0] = setup0()
                return self._passes(uP, fb, st, Sd, setup, use, G, un, h, tn, tn1, theta)
        Sd[0] = setup0()
        try:
            return self._passes(uP, fb, st, Sd, setup, use, G, un, h, tn, tn1, theta)
        except _NoContract:
            if fb:
                raise _PredFallback()
            raise

    def _passes(self, uP, fb_on_switch, st, Sd, setup, use, G, un, h, tn, tn1, theta):
        """the 1-D corrections loop (rhem3._step_core.corrections), with the 3-D 'predicted' Newton switch"""
        p, xp, o = self.p, self.p.xp, self.o
        n = _size(uP)
        st["stop"].clear()
        st["pass_buf"] = []
        st["hist"] = hist = []
        tmode = self.pass_tight is not None and self.record_passes is not None
        if tmode:
            st["tight_res"] = float("nan")
        e_prev = st["e_prev"]
        assert e_prev is not None and e_prev > 0.0, ("passes need the lagged estimate", e_prev)
        u = uP
        nu = 1.0 + p.norm(u)
        g = G(u)
        nd_prev = 0.0
        mode = "picard"
        refreshed = 0
        n_newton = 0
        picard_rate = o["picard_rate"]
        La = o["L_at"]
        st["refreshed"] = 0
        self._att = {"loop": "passes", "corr": hist, "fail_corr": None}
        for it in range(PASS_CAP):
            self.cnt.d["n_corr"] += 1
            rho_pred = None
            sw = False
            dup = None
            if mode == "picard":
                dup = -g
                ndp = p.norm(dup)
                self._V("scale", n)
                rho = (ndp / nd_prev if nd_prev > 0 else 0.0) if it > 0 else 0.0
                if o["fallback"] == "predicted":
                    if ndp > 0.0:
                        self.cnt.d["n_rho"] += 1
                        with self.led.component("pass"):
                            rho_pred = W1_0 * h * p.norm(self.jvp(u, dup, tn1) - self.Lap(dup)) / ndp
                            self._V("axpy", n)
                    else:
                        rho_pred = 0.0
                    if not math.isfinite(rho_pred):
                        raise self._fail3("nonfinite rho at pass %d" % it, {"k": it, "mode": mode, "rho": rho_pred})
                    if rho_pred > PICARD_RATE_PRED:
                        mode = "newton"
                        self.cnt.d["n_switch"] += 1
                        sw = True
                elif rho > picard_rate:
                    if tmode and nd_prev <= 1e3 * self.pass_tight * nu:
                        st["tight_res"] = nd_prev / nu
                        st["npass_step"] = it
                        return u
                    if fb_on_switch and rho > max(picard_rate, 2.0 * st["crate_p"]):
                        raise _PredFallback()
                    if La in ("iterate", "adaptive") and refreshed < o["max_refresh"] and (ndp < nd_prev * 4 or refreshed == 0):
                        refreshed += 1
                        self.cnt.d["n_Lrefresh"] += 1
                        Sd[0] = setup(u)
                        g = G(u)
                        dup = -g
                        ndp = p.norm(dup)
                        self._V("scale", n)
                    elif not o["newton_switch"]:
                        raise _NoContract("corrections do not contract")
                    else:
                        mode = "newton"
                        self.cnt.d["n_switch"] += 1
                        sw = True
            corr = None
            sc = None
            q_in = float("nan")
            if mode == "picard":
                du = dup
                self.cnt.d["n_corr_func"] += 1
                self.cnt.d["n_pass"] += 1
                rate = min(1.0, st["crate_p"]) if it == 0 else (p.norm(du) / nd_prev if nd_prev > 0 else 1.0)
                if self.pass_rules and it > 0:
                    dl = st["du_prev"]
                    rate = float(p.norm(dup - st["dup_prev"] + dl) / max(p.norm(dl), 1e-300))
                    rate = min(rate, 1.0)
                    self._V("axpy", n, 2)
                    st["q_meas"] = self._q_meas = rate
                if self.record_passes is not None:
                    st["pass_buf"].append(dict(t=float(tn), k=it, u=u, dup=dup, dup_prev=(None if it == 0 else st["dup_prev"]),
                                               rate=float(rate), t_pass0=time.perf_counter(),
                                               Lfresh=int(self.Lpoint is u), kappa=self.kappa(u)))
                if self.pass_net is not None:
                    pass_channels = _features3d().pass_channels      # local name = the builder's: ledger key feat[pass_channels]
                    net = self.pass_net
                    qin = rate if it > 0 else (st["q_meas"] if st["q_meas"] is not None else 1e-3)
                    q_in = max(float(qin), 1e-3)
                    kap, spd = self.kappa(u), self.speed(u)
                    dprev = None if it == 0 else st["dup_prev"]
                    x, c, sc = self._feat(lambda: pass_channels(dup, dprev, u, un, kap, spd, h, self.fields.dx,
                                                                   consts=net.meta.get("consts"), rate=qin, xp=xp),
                                            key="feat[pass_channels]")
                    y = self._nn(net, x, c)
                    if self.record_passes is not None and st["pass_buf"]:
                        st["pass_buf"][-1]["vel"] = spd          # the speed the net was fed (at the iterate)
                    corr = _bcast(xp, sc, y) * y
                    du = dup + corr
                    st["net_corr"] = float(p.norm(corr))
                    self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * _cells(x)
                    self._V("scale", n)
                    self._V("axpy", n)
                st["dup_prev"] = dup
                gi = None
            else:
                n_newton += 1
                if n_newton > R2.NEWTON_MAX:
                    raise self._fail3("no convergence in %d Newton corrections" % R2.NEWTON_MAX,
                                      {"k": it, "mode": "cap_reached", "cap": R2.NEWTON_MAX})
                with self.led.component("newton"):
                    fu_ = G.Fbox[0] if G.Fbox[0] is not None else self.f(u, tn1)
                    A = self.tangent(u, fu_, tn1, h, HEM3["EW1"], HEM3["EWd"])
                    du, gi = self.gmres(A, -g, 1e-9)
                if gi["status"] in ("stagnation", "nonfinite", "nonfinite_rhs"):
                    raise self._fail3("gmres %s at pass %d (rel %.3g)" % (gi["status"], it, gi["rel"]),
                                      {"k": it, "mode": mode, "gmres_its": gi["its"], "gmres_rel": gi["rel"],
                                       "gmres_status": gi["status"], "switch": sw})
                self.cnt.d["n_corr_newton"] += 1
                rate = min(1.0, st["crate"]) if it == 0 else (p.norm(du) / nd_prev if nd_prev > 0 else 1.0)
            u = u + du
            nd = p.norm(du)
            self._V("axpy", n)
            self._V("vop", n)
            if mode == "picard":
                st["du_prev"] = du
            if self.trace is not None:
                self.trace.append((float(tn), it, mode, float(rate), float(nd), float(theta * e_prev), refreshed))
            srate = rate
            fac = stop_factor(srate, o["stop_bound"])
            v3r = mode == "picard" and self.pass_rules
            nd_t = ndp if v3r else nd
            bound = fac * nd_t
            if v3r:
                bound += st["net_corr"]
            if self.record_passes is not None and mode == "picard" and st["pass_buf"] and "t_pass0" in st["pass_buf"][-1]:
                xz = xp.zeros_like(du)
                st["pass_buf"][-1].update(delta=du, corr=(xz if corr is None else corr), scale=(0.0 if sc is None else sc),
                                          bound=float(bound),
                                          thr=float(theta * e_prev), refreshed=int(refreshed),
                                          t_pass=time.perf_counter() - st["pass_buf"][-1].pop("t_pass0"), q_in=float(q_in))
            hist.append({"k": it, "mode": mode, "rho": rho_pred, "rho_meas": None if mode != "picard" else
                         (ndp / nd_prev if (it > 0 and nd_prev > 0) else 0.0), "du": nd, "rate": rate,
                         "gmres_its": gi["its"] if gi else 0, "switch": sw, "bound": bound})
            if it == 0:
                st["stop"]["rate0"] = float(srate)
                st["stop"]["nd1"] = float(nd)
            if it == 1:
                if mode == "picard":
                    st["crate_p"] = max(0.3 * st["crate_p"], rate)
                else:
                    st["crate"] = max(0.3 * st["crate"], rate)
            if not bool(xp.all(xp.isfinite(u))):
                raise self._fail3("corrections diverged at pass %d" % it, {"k": it, "mode": mode})
            if o["check_admissible"] and not p.admissible(u):
                raise self._fail3("inadmissible iterate at pass %d (%s)" % (it, mode), {"k": it, "mode": mode, "du": nd})
            tight = self.pass_tight
            if tmode:
                if nd <= tight * nu or it >= 58:
                    st["tight_res"] = nd / nu
                    st["npass_step"] = it + 1
                    st["refreshed"] = refreshed
                    st["stop"]["kind"] = "pass_tight"
                    return u
            elif bound <= theta * e_prev or nd_t <= o["newton_tol"] * nu:
                st["stop"].update(kind="theta" if bound <= theta * e_prev else "tight_abs", npass=it + 1,
                                  e_prev_used=float(e_prev), rate_stop=float(srate), stop_fac=float(fac))
                st["npass_step"] = it + 1
                st["refreshed"] = refreshed
                return u
            if mode == "picard" and (La == "iterate" or (La == "adaptive" and rate > o["refresh_rate"])):
                Sd[0] = setup(u)
            nd_prev = nd_t
            g = G(u)
        st["npass_step"] = PASS_CAP
        st["refreshed"] = refreshed
        st["stop"]["kind"] = "cap"
        if o["cap_action"] == "accept":
            return u
        raise self._fail3("no convergence in %d passes" % PASS_CAP, {"k": None, "mode": "cap_reached", "cap": PASS_CAP})

    # ------------------------------------------------------------------------------------------- start (three levels)
    def start_rule3(self, rule, u0, t0, dt):
        """two levels by the two-step package's start rule ('half2' | 'ramp<K>' | 'onestep', E3 denominator), one tight
        two-step step to t0 + 2 dt, then the three-level state (u_{n-2} = u0).  Returns (S at t0 + 2 dt, records)."""
        assert rule == "half2" or rule == "onestep" or (rule.startswith("ramp") and rule[4:].isdigit()), \
            ("three-step start rules: half2 | onestep | ramp<K>", rule)
        self._den = "E3"
        try:
            with self.led.component("start"):
                S1, recs = R2.RHEM2.start_rule(self, rule, u0, t0, dt)
                try:
                    S2, r2 = R2.RHEM2.step(self, S1, dt, tight=True)
                except StepFail as ex:
                    if ex.records:
                        ex.records[-1]["start_rule"], ex.records[-1]["start_part"] = rule, "two-step tight step to t0 + 2 dt"
                    disc = []
                    for r_ in recs:
                        r_ = dict(r_)
                        r_.update(status="discarded_substep", discarded_by=str(ex))
                        disc.append(r_)
                    ex.records[:0] = disc
                    raise
        finally:
            self._den = "Q23"
        r2["start_rule"], r2["start_part"] = rule, "two-step tight step to t0 + 2 dt"
        recs = list(recs) + [r2]
        S = {"u": S2["u"], "um": S2["um"], "uq": u0, "f": S2["f"], "fm": S2["fm"], "fq": S1["fm"], "Jf": S2["Jf"],
             "t": t0 + 2.0 * dt, "e_prev": None, "crate": S2.get("crate", 1.0), "crate_p": 1.0}
        return S, recs

    def exact_history(self, u0, u1, u2, t0, dt):
        """the 'exact' start: three given levels at t0, t0 + dt, t0 + 2 dt (f and J f + f_t evaluated, counted)"""
        with self.led.component("start"):
            f0, f1, f2 = self.f(u0, t0), self.f(u1, t0 + dt), self.f(u2, t0 + 2.0 * dt)
            Jf2 = self.jvp(u2, f2, t0 + 2.0 * dt) + self.ft(u2, t0 + 2.0 * dt)
        S = {"u": u2, "um": u1, "uq": u0, "f": f2, "fm": f1, "fq": f0, "Jf": Jf2, "t": t0 + 2.0 * dt, "e_prev": None,
             "crate": 1.0, "crate_p": 1.0}
        return S, [{"start": "exact (given history)", "t": t0 + 2.0 * dt, "status": "accepted"}]


def _ckeys(d):
    return {"%s|%s" % ck: n for ck, n in sorted(d.items())}


def _cells(x):
    s = getattr(x, "shape", ())
    out = 1
    for v in s[1:]:
        out *= int(v)
    return out


def _bcast(xp, s, y):
    """per-field scale (5,) broadcast against a (5, N, N, N) field"""
    s = xp.asarray(s)
    return s.reshape((s.shape[0],) + (1,) * (len(getattr(y, "shape", ())) - 1)) if s.ndim == 1 else s


_F3 = [None]


def _features3d():
    if _F3[0] is None:
        from ml3d import features3d
        _F3[0] = features3d
    return _F3[0]


def build(prob, **kw):
    return RHEM3(prob, **kw)
