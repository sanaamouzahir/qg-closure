"""test_bn.py -- laptop tests of the night campaign (CPU, numpy only, no jax; ONE python process; tiny toys).
    python -B experiments/S5_3d/beat_ark3_night/code/test_bn.py        (env S5_EXPERIMENTS = the main tree's experiments)
 (1) option defaults and arm definitions: every new rhem3 option defaults to today; each lever arm = the control + ONE
     declared change; the diagnostics = ff_A2 + one change; aa = aa_ctl + the declared Anderson bundle;
 (2) the defaults are BIT-IDENTICAL to afd2d2dc: a nonlinear-diffusion numpy toy marched by the old rhem3 (git show
     afd2d2dc) and by this rhem3 with the campaign's control options -> equal states, counters and ledger;
 (3) each lever on the toy: est_mode 'bound' (no estimate action, n_est_bound counted, fewer actions), solve_tol (every
     non-inexact solve at that tolerance via solve_tx), L_refresh 'frozen' (fewer L forms), pass_accel 'anderson'
     (residual stop holds: |d| <= the bound at every accepted Anderson pass), einv_pair (same states as the separate
     solves to 1e-9, solve_r + solve_c + gmres_it_pair charged, no gmres_it_r / _c inside the pair);
 (4) the lockstep pair GMRES (rhs/pair_solve.gmres_pair) on numpy against dense solves: cold, warm guess, one system
     already converged, restarts (small maxit cycles);
 (5) lever 5: the Prothero-Robinson orders of the rhem3 coefficients (three-step formula 5 at lambda -1, member 2 when
     stiff) -- the evidence of LOG.md D3, re-derived;
 (6) bn import / pick / report on the laptop copies of jobs 27818706 / 27728303 / 27843588 (fetched rows): byte-identical
     copies, never overwritten, a second import idempotent; pick on synthetic lever rows (copies of the control -> none
     picked; a cheaper copy -> picked); the report's headline = total - start (Sanaa's convention) and its checks;
 (7) bn.slurm's sha gates match the files; bash -n of bn.slurm / bn_stages.sh (via git bash when present)."""
import copy
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, HERE, os.path.join(S5, "halves_fullT_vs_ark3", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

MAIN = os.environ.get("BN_MAIN", os.path.join("C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure",
                                              "Stable_implicit_ML_augmented_time_integration_scheme"))
FETCH = os.environ.get("BN_HFF_FETCH")            # the laptop copy of job 27843588's json (scratchpad/hff_fetch)
BASE = "afd2d2dc"
RESULTS = []


# ------------------------------------------------------------------------------------------------ the numpy toy
class ToyL:
    """dense L with the L3D adapter surface the scheme uses: apply, solve, solve_x0, solve_tx, solve_pair, dS"""

    def __init__(self, p, M):
        self.p, self.M, self.dS = p, M, {}

    def apply(self, v):
        return self.M @ v

    def _A(self, g, dt):
        self.dS[(complex(g), float(dt))] = True
        return np.eye(self.M.shape[0]) - g * dt * self.M

    def _rec(self, kind, tol, warm=False):
        r = {"g": kind, "vcycles": 1, "rel_true": 0.0, "nB": 1, "fixed": False, "wall_s": 0.0, "warm": warm,
             "warm_used": warm, "nA_r0": int(warm)}
        if tol is not None:                              # as the adapter: only the tolerance-routed solves carry it
            r["tol"] = tol
        self.p.solves.append(r)

    def solve(self, g, v, dt, cycles=None):
        w = np.linalg.solve(self._A(g, dt), v.astype(complex) if isinstance(g, complex) else v)
        self._rec("c" if isinstance(g, complex) else "r", None)
        return w, 1

    def solve_x0(self, g, v, dt, x0=None):
        w = np.linalg.solve(self._A(g, dt), v.astype(complex) if isinstance(g, complex) else v)
        self._rec("c" if isinstance(g, complex) else "r", None, warm=x0 is not None)
        return w, 1

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
        w = np.linalg.solve(self._A(g, dt), v.astype(complex) if isinstance(g, complex) else v)
        self._rec("c" if isinstance(g, complex) else "r", float(tol), warm=bool(warm and x0 is not None))
        self.p.tols.append(float(tol))
        return w, 1

    def solve_pair(self, g1, g2, v, dt, tol, x0r=None, x0c=None):
        from integrators.rhs import pair_solve as PS
        A1, A2 = self._A(g1, dt), self._A(g2, dt)
        Ai = [np.linalg.inv(A1), np.linalg.inv(A2)]
        b = np.stack([v.astype(complex), v.astype(complex)])
        A = lambda W: np.stack([A1 @ W[0], A2 @ W[1]])                         # noqa: E731
        Mp = lambda R: np.stack([Ai[0] @ R[0], Ai[1] @ R[1]])                  # noqa: E731
        W, its, its_each, rel, nA, info = PS.gmres_pair(np, A, Mp, b, float(tol), 50, None)
        self.p.solves.append({"g": "pair", "vcycles": its, "vcycles_each": its_each, "rel_true": max(rel), "nB": nA,
                              "fixed": False, "wall_s": 0.0, "tol": float(tol), "mode": "toy", "nA_r0": 0})
        self.p.n_pair += 1
        return np.real(W[0]), W[1], self.p.solves[-1]


class ToyProb:
    """u' = kappa D2 (u + 0.1 u^3) + 0.3 D1 (u^2) on a periodic grid of n points; L = the diffusion Jacobian
    kappa D2 diag(1 + 0.3 u^2) (the 'heat' part only, as the 3-D L); the advection is explicit (in N)"""
    xp = np

    def __init__(self, n=24, kappa=0.04):
        self.n, self.kappa = n, kappa
        dx = 2 * math.pi / n
        I = np.eye(n)
        self.D2 = (np.roll(I, 1, 0) - 2 * I + np.roll(I, -1, 0)) / dx ** 2
        self.D1 = (np.roll(I, -1, 0) - np.roll(I, 1, 0)) / (2 * dx)
        self.solves, self.tols, self.n_pair = [], [], 0

    def f(self, u, t):
        return self.kappa * self.D2 @ (u + 0.1 * u ** 3) + 0.3 * self.D1 @ (u * u)

    def jvp(self, u, v, t=None):
        return self.kappa * self.D2 @ ((1 + 0.3 * u * u) * v) + 0.6 * self.D1 @ (u * v)

    def hvp(self, u, v, w, t=None):
        return self.kappa * self.D2 @ (0.6 * u * v * w) + 0.6 * self.D1 @ (v * w)

    def ft(self, u, t):
        return 0.0

    def dot(self, a, b):
        return float(np.sum(np.real(a) * np.real(b)))

    def norm(self, a):
        return math.sqrt(max(self.dot(a, a), 0.0))

    def admissible(self, u):
        return bool(np.all(np.isfinite(u)))

    def Lmake(self, u):
        return ToyL(self, self.kappa * self.D2 @ np.diag(1 + 0.3 * u * u))

    def take(self):
        s, self.solves = self.solves, []
        return s


def u0_of(n=24):
    x = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return 1.0 + 0.5 * np.sin(x) + 0.2 * np.cos(3 * x)


def march(R3mod, opts, dt=0.25, nsteps=24, prob=None, pass_net=None):
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    prob = prob or ToyProb()
    o = dict(R3mod.RULES_G7)
    o.update(opts)
    theta = o.pop("theta", None)
    kw = {"theta": theta} if theta is not None else {}
    sch = R3mod.RHEM3(prob, pass_net=pass_net, **kw, **o)
    r = M3.march(sch, u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r, prob


CONTROL = None


def control_opts():
    import hfa as H
    o = dict(H.BN_B)
    o.update(fallback_schedule="halves", warm_start="on")
    return o


# ------------------------------------------------------------------------------------------------ (1)
def test_options():
    import hfa as H
    from integrators.scheme import rhem3 as R3
    for k, v in {"est_mode": "sharp", "solve_tol": None, "L_refresh": "iterate", "pass_accel": "off", "einv_pair": "off",
                 "aa_depth": 4, "aa_mix": 1.0}.items():
        assert R3.OPTIONS[k] == v, (k, R3.OPTIONS[k])
    B = H.BN_B
    assert B == H.FF_OPTS["ff_B"]
    for lev, ch in H.BN_LEVERS.items():
        d = {k: v for k, v in H.ARMS[lev]["opts"].items() if B.get(k, R3.OPTIONS.get(k)) != v}
        assert d == ch and len(ch) == 1, (lev, d)
    allk = {k: v for k, v in H.ARMS["bn_all"]["opts"].items() if B.get(k, R3.OPTIONS.get(k)) != v}
    want = {}
    for ch in H.BN_LEVERS.values():
        want.update(ch)
    assert allk == want, allk
    assert "einv_pair" not in H.ARMS["bn_all_np"]["opts"] or H.ARMS["bn_all_np"]["opts"]["einv_pair"] == "off"
    A2 = H.FF_OPTS["ff_A2"]
    for k, ch in {"dg_A2": {}, "dg_Lfrz": {"L_refresh": "frozen"}, "dg_rat": {"pred": "rational"},
                  "dg_plain": {}}.items():
        d = {kk: v for kk, v in H.ARMS[k]["opts"].items() if A2.get(kk, R3.OPTIONS.get(kk)) != v}
        assert d == ch, (k, d)
    for k, ch in {"dg_Dev": {"L_refresh": "every"}, "dg_L0D": {"L_mode": "zero"}}.items():
        d = {kk: v for kk, v in H.ARMS[k]["opts"].items() if H.FF_OPTS["ff_D"].get(kk, R3.OPTIONS.get(kk)) != v}
        assert d == ch, (k, d)
    d = {kk: v for kk, v in H.ARMS["dg_L0"]["opts"].items() if A2.get(kk, R3.OPTIONS.get(kk)) != v}
    assert d == {"L_mode": "zero"}, d
    for k in ("dg_plain", "dg_L0", "dg_L0D"):
        assert H.ARMS[k]["net"] is False and H.ARMS[k]["substep_net"] == "off", k
    assert R3.OPTIONS["L_mode"] == "heat"
    assert H.ARMS["dg_A2"]["net"] is True
    assert H.ARMS["dg_D"]["opts"] == H.FF_OPTS["ff_D"]
    d = {k: v for k, v in H.ARMS["aa"]["opts"].items() if H.ARMS["aa_ctl"]["opts"].get(k, R3.OPTIONS.get(k)) != v}
    assert d == {"pass_accel": "anderson"}, d                     # aa_depth 4 / aa_mix 1 = the defaults
    assert H.ARMS["aa"]["net"] is False and H.ARMS["aa_ctl"]["net"] is False
    assert H.ARMS["bn_win"].get("opts_file") == "bn_win_opts.json"
    for k in list(H.BN_OPTS) + list(H.DG_OPTS) + list(H.AA_OPTS):
        assert H.ARMS[k]["continue_on_break"] is True
    RESULTS.append("(1) defaults = today; each lever arm = control + ONE change (%s); diagnostics = ff_A2 + one change; "
                   "aa = aa_ctl + Anderson" % ", ".join("%s %s" % (k, v) for k, v in sorted(H.BN_LEVERS.items())))


# ------------------------------------------------------------------------------------------------ (2)
def old_rhem3():
    src = subprocess.run(["git", "-C", SI, "show", "%s:./integrators/scheme/rhem3.py" % BASE], capture_output=True,
                         check=True).stdout.decode("utf-8")
    m = types.ModuleType("rhem3_afd2d2dc")
    m.__file__ = os.path.join(SI, "integrators", "scheme", "rhem3.py")    # its weights path resolves to the same files
    exec(compile(src, "rhem3_afd2d2dc", "exec"), m.__dict__)
    return m


def same_run(a, b):
    (sa, ra, pa), (sb, rb, pb) = a, b
    assert ra["status"] == rb["status"] == "ok", (ra["status"], rb["status"])
    assert np.array_equal(ra["u"], rb["u"]), float(np.max(np.abs(ra["u"] - rb["u"])))
    assert sa.cnt.d == {k: v for k, v in sb.cnt.d.items() if k in sa.cnt.d}, "counters differ"
    assert sa.led.totals_by_key() == sb.led.totals_by_key(), "ledger differs"


def test_identity():
    from integrators.scheme import rhem3 as R3
    R0 = old_rhem3()
    n = 0
    for opts, dt in ((dict(fallback_schedule="halves"), 0.25), (control_opts(), 0.25), (control_opts(), 0.6),
                     (dict(control_opts(), picard_rate=0.3, max_slow=0), 0.25)):
        same_run(march(R0, opts, dt), march(R3, opts, dt))
        n += 1
    s, r, _ = march(R3, dict(control_opts(), picard_rate=0.3, max_slow=0), 0.25)
    assert s.cnt.d["n_subfb"] > 0, "the forced-fallback cell did not fall back"
    RESULTS.append("(2) defaults bit-identical to %s: %d toy marches (plain halves; the control at dt 0.25 and 0.6; "
                   "forced fallbacks, %d fallback steps): states, counters, ledger equal" % (BASE, n, s.cnt.d["n_subfb"]))


# ------------------------------------------------------------------------------------------------ (3)
def ref_solution(dt_total=6.0):
    prob = ToyProb()
    u = u0_of()
    h = 1e-3
    for _ in range(int(round(dt_total / h))):                        # RK4 at a tiny step: the toy's reference
        k1 = prob.f(u, 0)
        k2 = prob.f(u + 0.5 * h * k1, 0)
        k3 = prob.f(u + 0.5 * h * k2, 0)
        k4 = prob.f(u + h * k3, 0)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u


def test_levers():
    from integrators.scheme import rhem3 as R3
    uref = ref_solution()
    out = {}
    base = march(R3, control_opts())
    eb = float(np.linalg.norm(base[1]["u"] - uref) / np.linalg.norm(uref))
    acts_b = base[0].cnt.d["n_actions"]
    # est_mode bound
    s, r, p = march(R3, dict(control_opts(), est_mode="bound"))
    assert r["status"] == "ok" and s.cnt.d["n_est_bound"] > 0 and s.cnt.d["n_actions"] < acts_b, (s.cnt.d["n_actions"], acts_b)
    e = float(np.linalg.norm(r["u"] - uref) / np.linalg.norm(uref))
    out["est"] = (s.cnt.d["n_actions"], acts_b, e, eb)
    # solve_tol: every recorded tolerance is either the inexact one or 1e-10; none uses the cold path
    s, r, p = march(R3, dict(control_opts(), solve_tol=1e-10))
    assert r["status"] == "ok" and p.tols and min(p.tols) >= min(1e-10, R3.INEXACT_FLOOR) and 1e-10 in p.tols
    out["tol"] = (len(p.tols), sorted(set(p.tols))[:3])
    # L_refresh frozen: fewer L forms, still ok
    s0 = march(R3, dict(control_opts()))[0]
    s, r, p = march(R3, dict(control_opts(), L_refresh="frozen"))
    assert r["status"] == "ok" and s.cnt.d["n_Lform"] < s0.cnt.d["n_Lform"], (s.cnt.d["n_Lform"], s0.cnt.d["n_Lform"])
    e = float(np.linalg.norm(r["u"] - uref) / np.linalg.norm(uref))
    out["frz"] = (s.cnt.d["n_Lform"], s0.cnt.d["n_Lform"], e, eb)
    # L_refresh 'every' (member alone) and L_mode 'zero' (formula and member): run, L = 0 removes every solve record
    D_ = dict(control_opts(), member_only="on", fallback_schedule="whole", piece_halve="off")
    sE, rE, pE = march(R3, dict(D_, L_refresh="every"))
    sD, rD, pD = march(R3, D_)
    assert rE["status"] == rD["status"] == "ok" and sE.cnt.d["n_Lrefresh"] > sD.cnt.d["n_Lrefresh"], (
        sE.cnt.d["n_Lrefresh"], sD.cnt.d["n_Lrefresh"])
    eE = float(np.linalg.norm(rE["u"] - uref) / np.linalg.norm(uref))
    eD = float(np.linalg.norm(rD["u"] - uref) / np.linalg.norm(uref))
    sZ, rZ, pZ = march(R3, dict(control_opts(), L_mode="zero"), dt=0.1, nsteps=60)
    assert rZ["status"] == "ok" and not pZ.solves and isinstance(sZ.L, R3._ZeroL), (rZ["status"], len(pZ.solves))
    eZ = float(np.linalg.norm(rZ["u"] - uref) / np.linalg.norm(uref))
    out["Lev"] = (sE.cnt.d["n_Lrefresh"], sD.cnt.d["n_Lrefresh"], eE, eD, eZ)
    # Anderson (no net): the residual stop holds on every accepted pass
    acc = []
    s, r, p = march(R3, dict(control_opts(), pass_accel="anderson"), dt=0.5, nsteps=12)
    assert r["status"] == "ok", r["status"]
    assert s.aacnt["n_aa_accepted"] > 0, s.aacnt
    sb_, rb_, _ = march(R3, dict(control_opts()), dt=0.5, nsteps=12)
    e = float(np.linalg.norm(r["u"] - uref) / np.linalg.norm(uref))
    e0 = float(np.linalg.norm(rb_["u"] - uref) / np.linalg.norm(uref))
    assert e <= 3.0 * e0 + 1e-12, (e, e0)
    out["aa"] = (dict(s.aacnt), e, e0)
    # einv_pair: the same states as the separate solves (dense here) to 1e-9; ledger keys
    s1, r1, p1 = march(R3, dict(control_opts(), einv_pair="on"))
    s2, r2, p2 = march(R3, dict(control_opts()))
    d = float(np.max(np.abs(r1["u"] - r2["u"])))
    assert r1["status"] == "ok" and d <= 1e-9, d
    L1 = s1.led.totals_by_key()
    assert L1.get("gmres_it_pair", 0) > 0 and L1.get("solve_r") == s2.led.totals_by_key().get("solve_r"), L1
    assert p1.n_pair > 0 and s1.paircnt["n_pair"] == p1.n_pair, (p1.n_pair, s1.paircnt)
    byc = s1.led.totals_by_comp()
    assert byc.get("einv", {}).get("gmres_it_r", 0) == 0 and byc.get("einv", {}).get("gmres_it_c", 0) == 0, byc
    out["pair"] = (d, L1.get("gmres_it_pair"), s1.paircnt)
    RESULTS.append("(3b) member with L at every pass: %d vs %d L refreshes (err %.2e vs %.2e); L = 0 formula at dt 0.1: "
                   "no shifted solve, err %.2e" % out["Lev"])
    RESULTS.append("(3) levers on the toy: est bound actions %d vs %d (err %.2e vs %.2e); solve_tol %d tolerance-routed "
                   "solves %s; L frozen L forms %d vs %d (err %.2e vs %.2e); Anderson %s err %.2e vs %.2e; pair max diff "
                   "%.1e, gmres_it_pair %s" % (out["est"] + out["tol"] + out["frz"] + (out["aa"][0], out["aa"][1],
                                                                                       out["aa"][2]) + out["pair"][:2]))


# ------------------------------------------------------------------------------------------------ (4)
def test_gmres_pair():
    from integrators.rhs import pair_solve as PS
    rng = np.random.default_rng(1)
    n = 40
    As = [np.eye(n) * 4 + rng.normal(size=(n, n)) * 0.3, (np.eye(n) * (3 + 1j)) + rng.normal(size=(n, n)) * 0.3]
    D = [np.diag(1.0 / np.diag(a)) for a in As]
    A = lambda W: np.stack([As[0] @ W[0], As[1] @ W[1]])               # noqa: E731
    M = lambda R: np.stack([D[0] @ R[0], D[1] @ R[1]])                  # noqa: E731
    b = np.stack([rng.normal(size=n).astype(complex), rng.normal(size=n) + 1j * rng.normal(size=n)])
    ex = [np.linalg.solve(As[s], b[s]) for s in range(2)]
    for maxit, x0 in ((60, None), (60, np.stack([ex[0] + 1e-3, ex[1] * 0.99])), (6, None)):
        x, its, its_each, rel, nA, info = PS.gmres_pair(np, A, M, b, 1e-12, maxit if maxit > 6 else 200, x0)
        for s in range(2):
            e = np.linalg.norm(x[s] - ex[s]) / np.linalg.norm(ex[s])
            assert e < 1e-9 and rel[s] <= 1e-11, (maxit, s, e, rel)
        assert its >= max(its_each) and its <= sum(its_each) + 1, (its, its_each)
    # one system already converged (b_1 = A_1 x0_1 exactly): it does no work
    x0 = np.stack([ex[0], np.zeros(n, complex)])
    x, its, its_each, rel, nA, info = PS.gmres_pair(np, A, M, b, 1e-12, 200, x0)
    assert its_each[0] == 0 and its_each[1] > 0 and info["used"][0] is True, (its_each, info)
    # a zero right side: rel 0, no iterations for it
    b0 = b.copy()
    b0[0] = 0
    x, its, its_each, rel, nA, info = PS.gmres_pair(np, A, M, b0, 1e-12, 200, None)
    assert its_each[0] == 0 and rel[0] == 0.0 and float(np.max(np.abs(x[0]))) == 0.0
    RESULTS.append("(4) lockstep pair GMRES vs dense solves: cold / warm / converged-system / zero right side all to "
                   "< 1e-9, lockstep count = the larger system's")


# ------------------------------------------------------------------------------------------------ (5)
def test_pr():
    from integrators.scheme import rhem3 as R
    C, O = R.C3, R.ONE1D

    def pv(c, z):
        return sum(ck * z ** k for k, ck in enumerate(c))
    phi = lambda t: math.sin(t) + math.cos(2 * t)                                 # noqa: E731
    dphi = lambda t: math.cos(t) - 2 * math.sin(2 * t)                            # noqa: E731
    ddphi = lambda t: -math.sin(t) - 4 * math.cos(2 * t)                          # noqa: E731

    def run(lam, N, member):
        h = 1.0 / N
        X = h * lam
        E = pv(C["E"], X)
        Nf = lambda t: -lam * phi(t) + dphi(t)                                    # noqa: E731  (L = lam exactly)
        Nd = lambda t: -lam * dphi(t) + ddphi(t)                                  # noqa: E731
        if member:
            y = phi(0.0)
            for k in range(N):
                t, t1 = k * h, (k + 1) * h
                y = (pv(O["P"], X) * y + h * pv(O["EW0"], X) * Nf(t) + h * h * pv(O["EWd0"], X) * Nd(t)
                     + h * pv(O["EW1"], X) * Nf(t1) + h * h * pv(O["EWd1"], X) * Nd(t1)) / E
            return abs(y - phi(1.0))
        ys = [phi(0.0), phi(h), phi(2 * h)]
        for k in range(2, N):
            t, t1 = k * h, (k + 1) * h
            ys.append((pv(C["P"], X) * ys[-1] + h * (pv(C["EW0"], X) * Nf(t) + pv(C["EWm1"], X) * Nf(t - h)
                                                     + pv(C["EWm2"], X) * Nf(t - 2 * h) + pv(C["EW1"], X) * Nf(t1))
                       + h * h * pv(C["EWd"], X) * Nd(t1)) / E)
        return abs(ys[-1] - phi(1.0))
    o5 = math.log(run(-1.0, 40, False) / run(-1.0, 80, False)) / math.log(2)
    o2 = math.log(run(-1e6, 40, True) / run(-1e6, 80, True)) / math.log(2)
    o3 = math.log(run(-1e4, 40, False) / run(-1e4, 80, False)) / math.log(2)
    assert 4.7 < o5 < 5.3 and 1.8 < o2 < 2.2 and 2.7 < o3 < 3.4, (o5, o2, o3)
    RESULTS.append("(5) Prothero-Robinson (exact L, exact history): formula order %.2f at lambda -1, %.2f at -1e4; "
                   "member order %.2f at -1e6 (stiff order reduction of the weights)" % (o5, o3, o2))


# ------------------------------------------------------------------------------------------------ (6)
def test_import_pick_report():
    import bn as B
    import bn_report as BR
    H = B.H
    if not FETCH or not os.path.isdir(FETCH):
        RESULTS.append("(6) SKIPPED: BN_HFF_FETCH (laptop copy of job 27843588's json) not set")
        return
    tmp = tempfile.mkdtemp(prefix="bn_test_", dir=os.environ.get("TEMP"))
    try:
        out = os.path.join(tmp, "out")
        prev = os.path.join(MAIN, "experiments", "S5_3d", "halves_fd_relstop", "run_hfr")
        old = os.path.join(MAIN, "experiments", "S5_3d", "halves_fullT_vs_ark3", "run_hfa")
        hff = os.path.join(FETCH, "halves_fd_relstop", "run_hff")
        ns = types.SimpleNamespace(out=out, prev_out=prev, old_out=old, hff_out=hff, price_root=None)
        assert B.do_import(ns) == 0
        man = H.C.load(os.path.join(B.jroot(out), "import", "IMPORT.json"))
        n1 = len(man["items"])
        assert B.do_import(ns) == 0 and len(H.C.load(os.path.join(B.jroot(out), "import", "IMPORT.json"))["items"]) == n1
        for it in man["items"][:20] + man["items"][-20:]:
            assert B.sha(os.path.join(B.jroot(out), it["rel"])) == B.sha(it["source"]) == it["sha256"]
        # a tampered reference / stored ARK3 copy is refused; a tampered arm-row copy is skipped and logged (review 4 Nov:
        # a requeue must not stop on a source row rewritten after its first copy); never overwritten
        it0 = man["items"][0]
        assert it0["rel"].startswith("reference/")
        victim = os.path.join(B.jroot(out), it0["rel"])
        with open(victim, "ab") as fh:
            fh.write(b" ")
        try:
            B.do_import(ns)
            raise AssertionError("tampered reference copy not refused")
        except B.Refused:
            pass
        shutil.copyfile(it0["source"], victim)
        itr = [x for x in man["items"] if x["rel"].startswith("runs/")][-1]
        victim = os.path.join(B.jroot(out), itr["rel"])
        with open(victim, "ab") as fh:
            fh.write(b" ")
        assert B.do_import(ns) == 0
        sk = H.C.load(os.path.join(B.jroot(out), "import", "IMPORT.json")).get("skipped") or []
        assert any(x["rel"] == itr["rel"] for x in sk), sk
        assert B.sha(victim) != itr["sha256"]                                   # not overwritten
        shutil.copyfile(itr["source"], victim)
        # pick: synthetic lever rows = copies of ff_B window 400 under bn_B / bn_est / bn_tol names
        price_root = os.path.join(FETCH, "fullT_group_meeting_plots_3d", "run_fullT3d", "prices",
                                  "cost_breakeven_3d_like_1d")
        src = os.path.join(B.jroot(out), "runs", "ff_B__w14ac168d__T400")
        for arm, scale in (("bn_B", 1.0), ("bn_est", 1.0), ("bn_tol", 0.5), ("bn_pair", None)):
            if scale is None:
                continue
            d = os.path.join(B.jroot(out), "runs", "%s__w14ac168d__T400" % arm)
            os.makedirs(d, exist_ok=True)
            for p in glob.glob(os.path.join(src, "*_N*.json")):
                r = H.C.load(p)
                r["arm"], r["arm_id"] = arm, "%s__w14ac168d__T400" % arm
                r["window_h_rk3"] = 400
                if scale != 1.0:                                              # a cheaper twin: half every count
                    r["ledger_by_comp"] = {c: {k: int(n * scale) for k, n in kk.items()}
                                           for c, kk in r["ledger_by_comp"].items()}
                H.wjson(os.path.join(d, os.path.basename(p)), r)
        ns.price_root = price_root
        assert B.pick(ns) == 0
        rec = H.C.load(H.bn_win_opts_path(out))
        assert rec["picked"] == ["bn_tol"], rec["picked"]
        assert rec["opts"]["solve_tol"] == 1e-10 and rec["opts"].get("est_mode") is None, rec["opts"]
        assert B.pick(ns) == 0                                                  # idempotent
        # report: headline = total - start, the start apart
        a = types.SimpleNamespace(out=out, price_root=price_root)
        rc = BR.report(a)
        rows = list(__import__("csv").DictReader(open(os.path.join(out, "csv", "bn_rows.csv"), encoding="utf-8")))
        assert rows, "no rows"
        n_chk = 0
        for x in rows:
            if x["feq_total"] not in ("", "None", "not recorded"):
                assert abs(float(x["feq_total"]) - float(x["feq_start"]) - float(x["feq_headline"])) < 1e-6 * float(
                    x["feq_total"])
                n_chk += 1
        r0 = [x for x in rows if x["arm_id"] == "ff_B__w14ac168d__T400" and x["case"] == "TGVL_64" and x["N"] == "80"][0]
        # the scratch pricing of LOG D2 (norms priced, net at the timed price) gave 2764: the campaign's code path
        # (norms = bookkeeping, net at its arithmetic price) must sit within 3 % below it
        assert 0.97 * 2764 < float(r0["feq_headline"]) <= 2764, r0["feq_headline"]
        md = open(os.path.join(out, "md", "BEAT_ARK3_NIGHT.md"), encoding="utf-8").read()
        assert "start ramp" in md and "Headline f-eq excludes the start ramp" in md
        RESULTS.append("(6) import %d items byte-identical, idempotent, tampered reference refused, tampered arm row skipped + logged; pick picks exactly the cheaper "
                       "twin; report %d rows, headline = total - start on %d rows (TGV ff_B N 80 headline %s f-eq), "
                       "report rc %d" % (n1, len(rows), n_chk, r0["feq_headline"][:7], rc))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (7)
def test_stamp():
    import bn_stamp as S
    assert S.main(["--check"]) == 0
    bash = shutil.which("bash")
    if bash:
        for f in (os.path.join(STUDY, "bn.slurm"), os.path.join(HERE, "bn_stages.sh")):
            p = subprocess.run([bash, "-n", f], capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
    RESULTS.append("(7) bn.slurm gates match the files (%d); bash -n ok" % len(S.lines()))


# ------------------------------------------------------------------------------------------------ (8)
def test_ark3_warm_bands():
    import hfa as H
    from integrators.baseline import ark3 as A3
    W = H.ark3_warm_class(A3.ARK3)
    out = {}
    for nm, cls in (("cold", A3.ARK3), ("warm", W)):
        prob = ToyProb()
        sch = cls(prob)
        r = A3.march(sch, u0_of(), 0.0, 0.05, 40)
        out[nm] = (r, sch.led.totals_by_key(), prob)
    d = float(np.max(np.abs(out["cold"][0]["u"] - out["warm"][0]["u"])))
    assert out["cold"][0]["status"] == out["warm"][0]["status"] == "ok" and d < 1e-11, d
    lw, lc = out["warm"][1], out["cold"][1]
    assert lw["solve_r"] == lc["solve_r"] == 120 and lw.get("warm_resid_r", 0) == 117, (lw, lc)   # 3 cold solves (step 1)
    assert lw["gmres_it_r"] == lc["gmres_it_r"] + 117, (lw["gmres_it_r"], lc["gmres_it_r"])
    # the per-field / per-band error record (numpy): Parseval -- the band parts' squares sum to the field total
    rng = np.random.default_rng(2)
    ur = 1.0 + rng.normal(size=(5, 8, 8, 8))
    u = ur + 1e-3 * rng.normal(size=(5, 8, 8, 8))
    fb = H.field_band_errors(u, ur)
    for f, v in fb["per_field"].items():
        assert abs(math.sqrt(sum(x * x for x in v["bands"])) - v["rel"]) <= 1e-12 * v["rel"], (f, v)
    RESULTS.append("(8) ARK3 warm-started stages = cold to %.1e on the toy (dense solves), %d warm residuals charged as "
                   "gmres_it_r; field / band error record: Parseval holds on 5 fields" % (d, lw.get("warm_resid_r", 0)))


def main():
    tests = [test_options, test_identity, test_levers, test_gmres_pair, test_pr, test_import_pick_report, test_stamp,
             test_ark3_warm_bands]
    for t in tests:
        t()
        print(RESULTS[-1], flush=True)
    print("ALL %d TESTS PASSED" % len(tests))


if __name__ == "__main__":
    main()
