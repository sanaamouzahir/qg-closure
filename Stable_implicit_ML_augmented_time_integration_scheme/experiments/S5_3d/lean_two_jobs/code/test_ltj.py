"""test_ltj.py -- laptop toys for the lean jobs (ONE python process, numpy only, no jax, no subprocess, no sims):
the scheduler's admission and preflight rules, the monitor + guard, the guard row, the q extraction, the reference
cross-check on tiny files, and the job-2 task graph.  The scheduler loop itself (subprocesses, signals, markers) is
exercised by the CPU dry run on ORCD (ltj_dry.slurm).
    S5_EXPERIMENTS=<laptop main tree>/experiments python -B test_ltj.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import ltj_sched as SC  # noqa: E402
import ltj_checks as LC  # noqa: E402

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name))


# ---- scheduler rules
D = {"a": 8000, "b": 10000}
TOT = 46068
ok, why = SC.admissible("a", [], D, {}, TOT, TOT, 0.92, 2048, 8)
check("admit on an empty card", ok)
ok, why = SC.admissible("a", [("a", 500)] * 5, D, {}, 40000, TOT, 0.92, 2048, 8)
check("budget refuses the 6th declared 8 GB task (5 x 8000 + 8000 > 0.92 x 46068)", not ok and why.startswith("budget"))
ok, why = SC.admissible("a", [("a", 500)] * 5, D, {"a": 3000}, 40000, TOT, 0.92, 2048, 8)
check("measured peak 3 GB admits the 6th", ok)
ok, why = SC.admissible("a", [("a", 500)] * 4, D, {"a": 3000}, 9000, TOT, 0.92, 2048, 8)
check("memory: free 9000 - reserve 4 x 2500 < 3000 + 2048 holds", not ok and why.startswith("memory"))
ok, why = SC.admissible("a", [("a", 3500)], D, {"a": 3000}, 40000, TOT, 0.92, 2048, 8)
check("est never below an alive task's use (3500 > 3000)", SC.est_of("a", D, {"a": 3000}, [3500]) == 3500 and ok)
ok, why = SC.admissible("a", [("a", 1)] * 8, D, {"a": 1}, 40000, TOT, 0.92, 0, 8)
check("max_procs", not ok and why.startswith("max_procs"))
env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
cfg = dict(budget=0.92, margin_mib=2048, max_procs=4, declared_mib=D,
           tasks=[dict(id="t%d" % i, type="a", deps=[], cmds=[["x"]]) for i in range(4)])
check("preflight ok (4 x 8000 first wave)", SC.check_config(cfg, TOT, env) == [])
check("preflight refuses budget 0.95", any("budget" in b for b in SC.check_config(dict(cfg, budget=0.95), TOT, env)))
check("preflight refuses a memory fraction", any("fraction" in b for b in SC.check_config(
    cfg, TOT, dict(env, XLA_PYTHON_CLIENT_MEM_FRACTION="0.22"))))
check("preflight refuses PREALLOCATE unset", any("PREALLOCATE" in b for b in SC.check_config(cfg, TOT, {})))
big = dict(cfg, max_procs=6, tasks=[dict(id="t%d" % i, type="b", deps=[], cmds=[["x"]]) for i in range(6)])
check("preflight refuses a first wave 6 x 10000 > 0.92 card", any("first wave" in b for b in SC.check_config(big, TOT, env)))
check("preflight refuses an unknown dependency", any("unknown dependency" in b for b in SC.check_config(
    dict(cfg, tasks=cfg["tasks"] + [dict(id="z", type="a", deps=["nope"], cmds=[])]), TOT, env)))
check("preflight refuses a declared peak > budget x card", any("declared" in b for b in SC.check_config(
    dict(cfg, declared_mib={"a": 45000, "b": 1}), TOT, env)))

# ---- monitor + guard (fake probe)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "smooth_flux_cmp", "code"))
import ltj as L  # noqa: E402


def probe(u):
    u = np.asarray(u)
    return np.array([float(np.all(np.isfinite(u))), 1.0, float(np.nanmin(u[0])), float(np.nanmin(u[4])),
                     float(np.sum(u[0] < 0.5)), 0.0])


tmp = tempfile.mkdtemp()
M = L.Monitor(probe, np, "toy", dump_dir=tmp)
u = np.ones((5, 2, 2, 2))
M.observe(0.1, u)
u2 = u.copy()
u2[0, 0, 0, 0] = 0.3
M.observe(0.2, u2)
u3 = u.copy()
u3[1, 1, 1, 1] = np.nan
try:
    M.observe(0.3, u3)
    check("guard aborts on NaN", False)
except L.GuardAbort as ex:
    check("guard aborts on NaN (a FloatingPointError: hfa's BREAK class)", isinstance(ex, FloatingPointError))
dm = M.fired["dumps"]
check("guard dumps last clean + first bad", dm["last_clean"]["saved"] and dm["first_bad"]["saved"])
z = np.load(dm["last_clean"]["path"])
check("last clean dump = the previous state at its t", np.array_equal(z["u"], u2) and float(z["t"]) == 0.2)
s = M.summary()
check("summary: 3 observed, theta census 1 step, min rho 0.3", s["n_observed"] == 3 and s["steps_with_theta_lt_1"] == 1
      and abs(s["rho_min"] - 0.3) < 1e-15 and s["guard"]["step_index"] == 2)
sv = M.save(os.path.join(tmp, "x", "s.npz"))
check("series saved", sv["saved"] and np.load(sv["path"])["series"].shape == (3, 7))
r, k = L.guard_row({"status": "error:GuardAbort", "error": "e", "traceback": "t", "N": 4}, "error", M.fired)
check("guard row: BREAK with hfa's break status, not a code error", k == "broke" and r["status"] == "broke:exception"
      and r.get("guard_break") and
      "error" not in r and r["guard_error"] == "e" and r["completed"] is False)
r2, k2 = L.guard_row({"status": "ok"}, "completed", None)
check("no guard: row unchanged", k2 == "completed" and r2 == {"status": "ok"})

# ---- q extraction, cross-check
row = {"steps_log": [{"attempt_rates": [0.1, 0.3]}, {"attempt_rates": [0.2]}],
       "steps_detail": [{"pieces": [{"rates": [0.5, 0.7]}]}, {"pieces": []}]}
a, p = LC.q_of(row)
check("q: attempts and pieces separately", a == [0.1, 0.3, 0.2] and p == [0.5, 0.7] and LC.med(a) == 0.2)
ur = np.ones((5, 2, 2, 2))
uf = ur * (1 + 1e-6)
np.save(os.path.join(tmp, "ref_T.npy"), ur)
np.savez(os.path.join(tmp, "lf.npz"), u=uf, t=1.0)
e = float(np.linalg.norm(uf - ur) / np.linalg.norm(ur))
runs = [("p", dict(case="C", comparator="rk3", completed=True, dt=0.01, N=10, err_T_rel_l2=e,
                   last_field=dict(saved=True, path=os.path.join(tmp, "lf.npz")))),
        ("q", dict(case="C", comparator="rk3", completed=True, dt=0.02, N=5, err_T_rel_l2=8 * e,
                   last_field=dict(saved=True, path="/nonexistent")))]
x = LC.cross_check("C", runs, os.path.join(tmp, "ref_T.npy"), {"self_convergence": {"richardson_err_h4_at_T": {
    "rel_l2": 1e-9}}}, np)
check("cross-check: finest RK3 picked, consistent, resolved -> PASS", x["N"] == 10 and x["verdict"] == "PASS")
x = LC.cross_check("C", runs, os.path.join(tmp, "ref_T.npy"), {"self_convergence": {"richardson_err_h4_at_T": {
    "rel_l2": 1e-7}}}, np)
check("cross-check: reference within 10x -> FLAG", x["verdict"].startswith("FLAG"))

# ---- job-2 task graph (no jax: sfc / foc import chain is jax-free)
os.environ["LTJ_JOB"] = "2"
L.wire("2")


class A:
    pass


a = A()
a.job, a.py, a.out, a.work, a.stock_work, a.code_root, a.price_root = "2", "py", "/o", "/w", "/wh", "/d", "/p"
a.net_a, a.net_sha_a, a.net_b, a.net_sha_b = "/na", "sa", "/nb", "sb"
a.budget, a.margin_mib, a.max_procs = 0.92, 2048, 8
cfg = L.task_config(a)
ids = [t["id"] for t in cfg["tasks"]]
check("job 2: 2 identities, 2 refs, 6 arm ladders, 8 comparator tasks", len(ids) == 18 and
      sum(i.startswith("arms:") for i in ids) == 6 and sum(i.startswith("cmp:") for i in ids) == 8)
cm = [t for t in cfg["tasks"] if t["id"] == "cmp:KHr_64:ark3"][0]
check("ark3 task: cold, both norms, after every arm of the case", len(cm["cmds"]) == 2 and "cold" in cm["cmds"][0] and
      set(cm["deps"]) == {"ref:KHr_64", "~arms:KHr_64:plain", "~arms:KHr_64:netA", "~arms:KHr_64:netB"})
check("no warm variant anywhere", not any(("--variant", "warm") == tuple(c[i:i + 2]) or ("--ark3-variant", "warm") ==
                                         tuple(c[i:i + 2]) for t in cfg["tasks"] for c in t["cmds"] for i in range(len(c))))
check("job 2: no warm-started search (9 Nov: the low-q job only)",
      not any("--search-start" in c for t in cfg["tasks"] for c in t["cmds"]))
a.job = "1"
cfg1 = L.task_config(a)
a.job = "2"
ws1 = {t["id"].split(":")[2]: all(c[-2:] == ["--search-start", "warm"] for c in t["cmds"]) for t in cfg1["tasks"]
       if t["id"].startswith("cmp:")}
nows1 = {t["id"].split(":")[2]: not any("--search-start" in c for c in t["cmds"]) for t in cfg1["tasks"]
         if t["id"].startswith("cmp:")}
check("job 1 (9 Nov, Sanaa option A): --search-start warm on ARK3 / ARK4 (both norms), RK3 / RK4 untouched",
      ws1["ark3"] and ws1["ark4"] and nows1["rk3"] and nows1["rk4"] and len(ws1) == 4)
check("job 1: ARK3 / ARK4 still the cold VARIANT", all(("--variant", "cold") in [tuple(c[i:i + 2]) for i in range(len(c))]
                                                       or ("--ark3-variant", "cold") in [tuple(c[i:i + 2])
                                                                                          for i in range(len(c))]
                                                       for t in cfg1["tasks"] if t["id"].startswith("cmp:")
                                                       for c in t["cmds"]))
_r = []
for _sch in ("rk3", "rk4"):
    try:
        L.search_start(["cmp", "--out", "/o", "--case", "KHr_64", "--scheme", _sch, "--norm", "rel_l2",
                        "--search-start", "warm"])
        _r.append(False)
    except L.Refused:
        _r.append(True)
check("search_start: RK3 / RK4 refuse --search-start warm", all(_r) and L.H.search.__name__ == "search")
_s0 = L.H.search
_av = L.search_start(["cmp", "--out", "/o", "--case", "KHr_64", "--scheme", "ark4", "--variant", "cold", "--norm",
                      "scheme", "--search-start", "warm"])
check("search_start: ARK4 warm swaps hfa.search, strips the flag, finished rungs = foc's cmpmatch folder",
      L.H.search.__name__ == "search_x" and "--search-start" not in _av and L._ORIG["search"] is _s0 and
      L.STATE["search_start"]["scheme"] == "ark4")
L.H.search = _s0
_av = L.search_start(["cmp", "--out", "/o", "--case", "KHr_64", "--scheme", "rk3", "--search-start", "cold"])
check("search_start: cold = no swap, flag stripped", L.H.search is _s0 and "--search-start" not in _av)
check("job 2 preflight ok", SC.check_config(cfg, TOT, env) == [])
check("scope: foc's cases = KH + TGV", sorted(L.F.ALL) == ["KHr_64", "TGVL_64"])
check("resolve_auto: rungs + window", L.resolve_auto(["arms", "--case", "KHr_64", "--rungs", "auto", "--window-h", "auto"])
      == ["arms", "--case", "KHr_64", "--rungs", "100,80,65,50,40,33,25,20", "--window-h", "2000"])
check("wire kept sfc's own install as _ORIG['install'] (the real module function)",
      L._ORIG["install"].__module__ == "sfc" and L._ORIG["install"].__name__ == "install_smooth_flux")
# ---- smooth-flux install verification (7 Nov: jobs 28112997 / 28121460 refused an ACTIVE patch)
# A 1-D Euler toy through the REAL sfc.install_smooth_flux / sfc.soft_flux and ltj.install_flux_verified: upwind-5
# reconstruction, an upwind-switch Riemann solve (stands for HLLC), plus a flux-independent viscous term (degree 0 in
# u, as the real f's viscous / heat terms).  The convective part is degree-1 homogeneous for both fluxes, so the EXACT
# hvp along v = u is blind to the patch.  Exact second derivatives by hyper-dual numbers (no jax on the laptop).
import math  # noqa: E402
import types  # noqa: E402


class HD:
    """a + b e1 + c e2 + d e1 e2 (e1^2 = e2^2 = 0): f(x + e1 v + e2 w) carries f''[v, w] in d exactly"""
    __slots__ = ("a", "b", "c", "d")

    def __init__(self, a, b=0.0, c=0.0, d=0.0):
        self.a, self.b, self.c, self.d = float(a), float(b), float(c), float(d)

    @staticmethod
    def of(x):
        return x if isinstance(x, HD) else HD(x)

    def __add__(self, o):
        o = HD.of(o)
        return HD(self.a + o.a, self.b + o.b, self.c + o.c, self.d + o.d)
    __radd__ = __add__

    def __neg__(self):
        return HD(-self.a, -self.b, -self.c, -self.d)

    def __sub__(self, o):
        return self + (-HD.of(o))

    def __rsub__(self, o):
        return HD.of(o) - self

    def __mul__(self, o):
        o = HD.of(o)
        return HD(self.a * o.a, self.a * o.b + self.b * o.a, self.a * o.c + self.c * o.a,
                  self.a * o.d + self.d * o.a + self.b * o.c + self.c * o.b)
    __rmul__ = __mul__

    def inv(self):
        a = self.a
        return HD(1 / a, -self.b / a ** 2, -self.c / a ** 2, -self.d / a ** 2 + 2 * self.b * self.c / a ** 3)

    def __truediv__(self, o):
        return self * HD.of(o).inv()

    def __rtruediv__(self, o):
        return HD.of(o) * self.inv()

    def __gt__(self, o):
        return self.a > HD.of(o).a

    def sqrt(self):
        s = math.sqrt(self.a)
        d1, d2 = 0.5 / s, -0.25 / (self.a * s)
        return HD(s, d1 * self.b, d1 * self.c, d1 * self.d + d2 * self.b * self.c)


tg, TNX = 1.4, 32
TDX = 2 * np.pi / TNX
TX = np.arange(TNX) * TDX
NU = 0.05


def t_rec(v):
    um2, um1, u0_, up1, up2, up3 = [np.roll(v, -k, axis=-1) for k in (-2, -1, 0, 1, 2, 3)]
    return ((2 * um2 - 13 * um1 + 47 * u0_ + 27 * up1 - 3 * up2) / 60,
            (2 * up3 - 13 * up2 + 47 * up1 + 27 * u0_ - 3 * um1) / 60)


def t_prim(cn):
    rho = cn[0]
    vel = cn[1:4] / rho
    p = (tg - 1.0) * (cn[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
    return np.stack([rho, vel[0], vel[1], vel[2], p])


class TEM:
    def get_fluxes_xi(self, prim, cons, axis):
        un = prim[1 + axis]
        return np.stack([cons[0] * un, cons[1] * un + (prim[4] if axis == 0 else 0), cons[2] * un + (
            prim[4] if axis == 1 else 0), cons[3] * un + (prim[4] if axis == 2 else 0), un * (cons[4] + prim[4])])


class TRsol:
    def __init__(self):
        self.equation_manager = TEM()

    def _solve_riemann_problem_xi_single_phase(self, pL, pR, cL_, cR_, axis, **kw):
        FL, FR = self.equation_manager.get_fluxes_xi(pL, cL_, axis), self.equation_manager.get_fluxes_xi(pR, cR_, axis)
        return np.where(0.5 * (pL[1] + pR[1]) > 0, FL, FR), None, None


class TProb:
    def __init__(self, rs):
        self.rs = rs
        self._hv = self.hv_exact

    def _f(self, v):
        uL, uR = t_rec(v)
        Fl = self.rs._solve_riemann_problem_xi_single_phase(t_prim(uL), t_prim(uR), uL, uR, 0)[0]
        conv = -(Fl - np.roll(Fl, 1, axis=-1)) / TDX
        vel = v[1:4] / v[0]                                              # degree 0: the viscous / heat stand-in
        lap = (np.roll(vel, -1, axis=-1) - 2 * vel + np.roll(vel, 1, axis=-1)) / TDX ** 2
        return conv + np.concatenate([0 * v[:1], NU * lap, 0 * v[4:]], axis=0)

    def jvp(self, v, w):
        e = 1e-6 / max(np.linalg.norm(w), 1e-300)
        return (self._f(v + e * w) - self._f(v - e * w)) / (2 * e)

    def hv_exact(self, u, v, w):
        X = np.empty(np.shape(u), dtype=object)
        for ix in np.ndindex(X.shape):
            X[ix] = HD(u[ix], v[ix], w[ix], 0.0)
        out = self._f(X)
        return np.array([[z.d if isinstance(z, HD) else 0.0 for z in row] for row in out])


def t_case():
    rs = TRsol()
    rho, ux, uy, p = 1 + 0.2 * np.sin(TX), 0.3 * np.sin(TX), 0.1 * np.cos(TX), 1 + 0.1 * np.cos(TX)
    u0 = np.stack([rho, rho * ux, rho * uy, 0 * TX, p / (tg - 1) + 0.5 * rho * (ux * ux + uy * uy)])
    cx = types.SimpleNamespace(gas=(tg,), ops=types.SimpleNamespace(RC=types.SimpleNamespace(ss=types.SimpleNamespace(
        convective_flux_solver=types.SimpleNamespace(riemann_solver=rs)))))
    return types.SimpleNamespace(name="toy", cx=cx, prob=TProb(rs), u0=u0)


def t_soft_f(u, d):
    uL, uR = t_rec(u)
    Fl = L.S.soft_flux(TEM(), tg, d, np.sqrt)(t_prim(uL), t_prim(uR), uL, uR, 0)[0]
    vel = u[1:4] / u[0]
    lap = (np.roll(vel, -1, axis=-1) - 2 * vel + np.roll(vel, 1, axis=-1)) / TDX ** 2
    return -(Fl - np.roll(Fl, 1, axis=-1)) / TDX + np.concatenate([0 * u[:1], NU * lap, 0 * u[4:]], axis=0)


FJ = types.SimpleNamespace(clear_caches=lambda: None)
tc = t_case()
fu = tc.prob._f(tc.u0)
vf, wf = fu / np.linalg.norm(fu), np.cos(2 * TX) * np.ones((5, 1))       # unit directions, not collinear with u
eh = 1e-3
hfd = (tc.prob._f(tc.u0 + eh * vf + eh * wf) - tc.prob._f(tc.u0 + eh * vf - eh * wf) - tc.prob._f(tc.u0 - eh * vf + eh * wf)
       + tc.prob._f(tc.u0 - eh * vf - eh * wf)) / (4 * eh * eh)
hx = tc.prob._hv(tc.u0, vf, wf)
check("toy: hyper-dual hvp = 4-point FD of f (1e-4 rel; %.1e)" % (np.linalg.norm(hx - hfd) / np.linalg.norm(hx)),
      np.linalg.norm(hx - hfd) < 1e-4 * np.linalg.norm(hx))
d0 = L.S.SOFT_D * L.S.mean_sound_speed(tc.u0, tg, np)
f0 = tc.prob._f(tc.u0)
try:
    L._ORIG["install"](tc, FJ, np, d0, tc.u0, verify=True)
    old_refused, old_msg = False, ""
except L.S.Refused as ex:
    old_refused, old_msg = True, str(ex)
dfo = np.linalg.norm(tc.prob._f(tc.u0) - f0) / np.linalg.norm(f0)
check("REPRODUCES the bug: sfc's own verify refuses an ACTIVE patch (f changed %.2g; %s)" % (dfo, old_msg),
      old_refused and dfo > 1e-6 and "not active" in old_msg)
tc = t_case()
info = L.install_flux_verified(tc, FJ, np, d0, tc.u0, L._ORIG["install"])
check("install_flux_verified ACCEPTS it: f %.2g, J v %.2g, hvp along f %.2g; along u %.2g (record only)" % (
    info["rel_change_of_f"], info["rel_change_of_jv"], info["rel_change_of_hvp"], info["rel_change_of_hvp_along_u"]),
      info["rel_change_of_f"] > 1e-6 and info["rel_change_of_hvp"] > 1e-6 and info["rel_change_of_hvp_along_u"] < 1e-10
      and info["d"] == d0 and tc.cx.ops.RC.ss.convective_flux_solver.riemann_solver._sfc_d == d0)
check("the toy's f IS sfc's soft flux (+ viscous) after install_flux_verified",
      np.allclose(tc.prob._f(tc.u0), t_soft_f(tc.u0, d0), rtol=0, atol=1e-12))
tc = t_case()
nw = len(L.S.STATE["warn"])
inf0 = L.install_flux_verified(tc, FJ, np, d0, tc.u0, lambda *a_: dict(noop=True))
check("a NO-OP patch is labelled FAIL + warned, never raised (record only, 7 Nov)", inf0["label"] == "FAIL"
      and len(L.S.STATE["warn"]) == nw + 1 and info["label"] == "PASS")
tc = t_case()
try:
    L.install_flux_verified(tc, FJ, np, d0, tc.u0, L._ORIG["install"])
    L.install_flux_verified(tc, FJ, np, d0, tc.u0, L._ORIG["install"])
    check("a second install is refused (sfc's own guard kept)", False)
except L.S.Refused as ex:
    check("a second install is refused (sfc's own guard kept)", "already installed" in str(ex))
_src = open(L.__file__, encoding="utf-8").read().split("def install_x")[1].split("\ndef ")[0]
check("install_x(verify=True) routes through install_flux_verified", "install_flux_verified(" in _src
      and '_ORIG["install"](case, jax, jnp, d, u_at, False)' in _src)

_isrc = open(L.__file__, encoding="utf-8").read().split("def ident(")[1].split("\ndef ")[0]
check("ident: the record-only smooth comparison catches Refused (never decides the identity gate)",
      "except (Refused, S.Refused, SP.Refused)" in _isrc and _isrc.index("verdict = ") < _isrc.index("try:"))

# ---- gate exit + reset-failed (scheduler)
gt = [dict(id="ident:A", gate=True), dict(id="setup:B"), dict(id="ref:B", gate=True), dict(id="arms:B")]
fin = lambda t: True                                                                   # noqa: E731
check("gate verdict: every gate failed / skipped -> all failed", SC.gate_verdict(
    gt, {"ident:A": 2, "setup:B": 0, "ref:B": 7, "arms:B": 7}, fin)[0])
check("gate verdict: one gate passed -> not all failed", not SC.gate_verdict(
    gt, {"ident:A": 0, "setup:B": 0, "ref:B": 7, "arms:B": 7}, fin)[0])
check("gate verdict: a gate not final -> not all failed", not SC.gate_verdict(
    gt, {"ident:A": 2, "setup:B": 0, "ref:B": 2, "arms:B": 7}, lambda t: t != "ref:B")[0])
check("gate verdict: no gate tasks -> never", not SC.gate_verdict([dict(id="x")], {"x": 2}, fin)[0])
at = [dict(id="ref:B", gate=True), dict(id="arms:B:p", arms=True), dict(id="arms:B:n", arms=True), dict(id="cmp:B")]
check("arms verdict: every arms task failed -> all failed (exit 13)", SC.arms_verdict(
    at, {"ref:B": 0, "arms:B:p": 1, "arms:B:n": 1, "cmp:B": 1}, fin)[0] and SC.RC_ARMS_FAILED == 13)
check("arms verdict: one arms task passed -> not all failed", not SC.arms_verdict(
    at, {"ref:B": 0, "arms:B:p": 0, "arms:B:n": 1}, fin)[0])
check("arms verdict: an arms task not final -> not all failed", not SC.arms_verdict(
    at, {"ref:B": 0, "arms:B:p": 1, "arms:B:n": 1}, lambda t: t != "arms:B:n")[0])
check("arms verdict: no arms tasks -> never", not SC.arms_verdict([dict(id="x")], {"x": 2}, fin)[0])
check("job 2 config: the 6 arms tasks carry arms=true (exit 13), nothing else does",
      sorted(t["id"] for t in cfg["tasks"] if t.get("arms")) == sorted(
          "arms:%s:%s" % (c, m) for c in ("KHr_64", "TGVL_64") for m in ("plain", "netA", "netB")))
# 7 Nov (job 28233542): the stamped tree root is sys.path[0]'s neighbour above site-packages / the .pth main root, and
# integrators / ml3d resolve to THIS tree (foc.py appends SI; the venv's .pth adds the main root ahead of it)
_sp = [os.path.normcase(os.path.realpath(x)) for x in sys.path if x]
_si = os.path.normcase(os.path.realpath(L.SI))
check("sys.path: the stamped root comes before every site-packages entry", _si in _sp and all(
    _sp.index(_si) < i for i, x in enumerate(_sp) if "site-packages" in x))
import integrators.scheme.rhem3 as _R3  # noqa: E402
check("integrators.scheme.rhem3 is this tree's (has preset_switches)", hasattr(_R3, "preset_switches") and
      os.path.normcase(os.path.realpath(_R3.__file__)).startswith(_si + os.sep))
_n, _bad = L.tree_check()
check("tree_check: every loaded integrators / ml3d module from this tree (%d)" % _n, _n > 0 and not _bad)
check("job 2 config: refs are the gates (exit 11), no task depends on an identity (record only)",
      sorted(t["id"] for t in cfg["tasks"] if t.get("gate")) == ["ref:KHr_64", "ref:TGVL_64"]
      and not any(d.lstrip("~").startswith("ident:") for t in cfg["tasks"] for d in t["deps"]))
st = tempfile.mkdtemp()
os.makedirs(os.path.join(st, "rc"))
for tid, r in (("setup__TGC_64", 0), ("prices__TGC_64", 0), ("ident__H1_64", 2), ("ref__TGC_64", 7)):
    with open(os.path.join(st, "rc", tid + ".rc"), "w") as fh:
        fh.write("%d\n" % r)
with open(os.path.join(st, "sched.json"), "w") as fh:
    json.dump({"tries": {"setup:TGC_64": 2, "prices:TGC_64": 1, "ident:H1_64": 2}, "measured_mib": {"setup": 2390}}, fh)
gone = SC.reset_failed(st)
sj = json.load(open(os.path.join(st, "sched.json")))
check("reset-failed: failures / skips removed, rc-0 markers + their tries + measured peaks kept",
      sorted(gone) == ["ident__H1_64", "ref__TGC_64"] and sorted(os.listdir(os.path.join(st, "rc"))) == [
          "prices__TGC_64.rc", "setup__TGC_64.rc"] and sj["tries"] == {"setup:TGC_64": 2, "prices:TGC_64": 1}
      and sj["measured_mib"] == {"setup": 2390} and sj["resets"][0]["removed"] == gone)

# ---- reference checkpoints (7 Nov): the REAL sfc.build_reference vs ltj.build_reference_ckpt, the REAL RK3 step
SI_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if SI_ROOT not in sys.path:
    sys.path.insert(0, SI_ROOT)
from integrators.baseline import rk3 as RK  # noqa: E402
import shutil  # noqa: E402

rng = np.random.default_rng(7)
KX = rng.standard_normal((5, 6, 6, 6)) * 0.3


def t_f(u):                                             # a nonlinear autonomous toy RHS (state: 5 x 6^3, as 3-D Euler)
    return -np.roll(u, 1, axis=1) * u + 0.1 * np.sin(u + KX) - 0.05 * u ** 3


class Killed(Exception):
    pass


def ref_proc(work, u_start, h, W, grid, ckdir=None, kill_at=None, every_steps=0, orig=False):
    """ONE emulated reference process (as sfc.ref + ltj's monitored step): a fresh Monitor (_MON['ref']), the
    'warm-up' redone from u_start (8 steps at h/4), then the reference triple.  kill_at: Killed at that process step
    (a preemption).  Returns (out, last state of each dt, monitor rows)"""
    mon = L.Monitor(probe, np, "ckt")
    L._MON["ref"] = dict(mon=mon, case="toy", t=[0.0])
    step0 = RK.make_rk3(t_f)
    n, last = [0], {}

    def step(u, dt):
        n[0] += 1
        if kill_at and n[0] == kill_at:
            raise Killed()
        u2 = step0(u, dt)
        L._MON["ref"]["t"][0] += float(dt)
        mon.observe(L._MON["ref"]["t"][0], u2, extra=(float(dt),))
        last[repr(float(dt))] = u2
        return u2
    u = u_start
    for _ in range(8):
        u = step(u, h / 4)
    u0 = np.array(u)
    ext = os.path.join(work, "h4")

    def save(c, uu):
        L.H._save_npy(os.path.join(ext, "h4_%06d.npy" % c), uu)

    def load(c):
        return np.load(os.path.join(ext, "h4_%06d.npy" % c))

    def norms(x, y):
        return dict(rel_l2=float(np.linalg.norm(x - y) / np.linalg.norm(x)), scheme_norm=float(np.max(np.abs(x - y))))
    fin = lambda x: bool(np.all(np.isfinite(x)))                                        # noqa: E731
    wave = lambda x: float(np.max(np.abs(x)))                                           # noqa: E731
    if orig:
        out = L.S.build_reference(step, u0, h, W, grid, save, load, norms, fin, wave=wave)
    else:
        ck = None if ckdir is None else L.RefCkpt(ckdir, np, every_s=1e9, every_steps=every_steps,
                                                  mon_get=L._mon_get, mon_set=L._mon_set)
        out = L.build_reference_ckpt(step, u0, h, W, grid, save, load, norms, fin, wave=wave, ckpt=ck)
    return out, last, mon.rows


def strip(o):
    return {k: v for k, v in o.items() if not k.startswith("wall_") and k != "ltj_ckpt"}


def h4_bytes(work, grid):
    return [open(os.path.join(work, "h4", "h4_%06d.npy" % c), "rb").read() for c in grid]


ustart = 1.0 + 0.2 * rng.standard_normal((5, 6, 6, 6))
hh, WW, GG = 0.05, 7, [2, 4, 7]
wA = tempfile.mkdtemp()
oA, lA, mA = ref_proc(wA, ustart, hh, WW, GG, orig=True)                # the REAL sfc.build_reference
wB = tempfile.mkdtemp()
oB, lB, mB = ref_proc(wB, ustart, hh, WW, GG)                           # ckpt version, no checkpoint
check("ckpt: build_reference_ckpt without a checkpoint == sfc.build_reference (record, grid files, states, monitor)",
      json.dumps(strip(oA), sort_keys=True) == json.dumps(strip(oB), sort_keys=True)
      and h4_bytes(wA, GG) == h4_bytes(wB, GG) and all(np.array_equal(lA[k], lB[k]) for k in lA)
      and np.array_equal(mA, mB) and oA["self_convergence"]["verdict"] == oB["self_convergence"]["verdict"])
wC = tempfile.mkdtemp()
ckC = os.path.join(wC, "ckpt")
oC, kills = None, []
for ka in (8 + 4 * 3 + 2, 8 + 4 * 5 + 8 * 2 + 1, 8 + 8 * 5 + 2 * 3 + 1, None):   # in h/4, then h/8, then h/2, then done
    try:
        oC, lC, mC = ref_proc(wC, ustart, hh, WW, GG, ckdir=ckC, kill_at=ka, every_steps=5)
    except Killed:
        mt = json.load(open(os.path.join(ckC, "meta.json")))
        kills.append((ka, (mt.get("cur") or {}).get("leg"), (mt.get("cur") or {}).get("c"), sorted(mt["done"])))
print("   kills (process step, checkpoint leg, c, legs done):", kills)
check("ckpt: interrupted 3 times (in the h/4, h/8 and h/2 legs) and resumed: record, grid files, final state and the "
      "monitor series are BIT-IDENTICAL to the uninterrupted run",
      oC is not None and json.dumps(strip(oA), sort_keys=True) == json.dumps(strip(oC), sort_keys=True)
      and h4_bytes(wA, GG) == h4_bytes(wC, GG) and np.array_equal(lA[repr(hh / 2)], lC[repr(hh / 2)])
      and np.array_equal(mA, mC))
check("ckpt: the resumed record keeps the grid order of its keys (same bytes as the uninterrupted record, unsorted)",
      json.dumps(strip(oA)) == json.dumps(strip(oC)))
check("ckpt: resumes counted (3), legs resumed in order h/4, h/8, h/2; finished legs kept",
      oC["ltj_ckpt"]["resumes"] == 3 and [s_["resumed_leg"] for s_ in oC["ltj_ckpt"]["segments"]] == [
          "ref", "fine", "coarse"] and [k[1] for k in kills] == ["ref", "fine", "coarse"]
      and kills[1][3] == ["ref"] and kills[2][3] == ["fine", "ref"])
check("ckpt: the walls are summed over segments (positive)", all(
    oC["wall_%s_s" % k] > 0 for k in ("ref", "fine", "coarse")))
fl = sorted(os.listdir(ckC))
check("ckpt: after the last leg only meta.json + the monitor series remain (no stale state / tmp)",
      fl[0] == "meta.json" and len(fl) == 2 and fl[1].startswith("mon_"))
# a corrupt state file / a stale tmp from a kill inside the write: ignored or refused -> fresh start, same result
wD = tempfile.mkdtemp()
ckD = os.path.join(wD, "ckpt")
try:
    ref_proc(wD, ustart, hh, WW, GG, ckdir=ckD, kill_at=8 + 4 * 4 + 1, every_steps=5)
except Killed:
    pass
open(os.path.join(ckD, "state_999999.npy.tmp.1234"), "wb").write(b"partial")
mt = json.load(open(os.path.join(ckD, "meta.json")))
sp = os.path.join(ckD, mt["cur"]["state_file"])
a_ = np.load(sp)
a_.flat[3] += 1e-12
np.save(sp, a_)
nw = len(L.S.STATE["warn"])
oD, lD, mD = ref_proc(wD, ustart, hh, WW, GG, ckdir=ckD, every_steps=5)
check("ckpt: a state file that fails its sha is NOT resumed (warned, fresh start), result still identical",
      len(L.S.STATE["warn"]) == nw + 1 and "sha mismatch" in L.S.STATE["warn"][-1] and oD["ltj_ckpt"]["resumes"] == 0
      and json.dumps(strip(oA), sort_keys=True) == json.dumps(strip(oD), sort_keys=True) and np.array_equal(mA, mD))
wE = tempfile.mkdtemp()
ckE = os.path.join(wE, "ckpt")
try:
    ref_proc(wE, ustart, hh, WW, GG, ckdir=ckE, kill_at=8 + 4 * 4 + 1, every_steps=5)
except Killed:
    pass
oE, _lE, _mE = ref_proc(wE, ustart * (1 + 1e-15), hh, WW, GG, ckdir=ckE, every_steps=5)
check("ckpt: a different warmed start (u0 sha) is never resumed", oE["ltj_ckpt"]["resumes"] == 0
      and "key" in (oE["ltj_ckpt"]["discarded"] or ""))
# finish: the resume record is written, THEN the checkpoint folder is deleted; nothing happens before the final record
outF = tempfile.mkdtemp()
L._CK["info"] = None
check("finish_ref_ckpt: no final record -> the checkpoint is kept", L.finish_ref_ckpt(outF, wC, "toyF") is None)
os.makedirs(L.ref_ckpt_dir(wC, "toyF"))
shutil.copy(os.path.join(ckC, "meta.json"), os.path.join(L.ref_ckpt_dir(wC, "toyF"), "meta.json"))
L.H.wjson(L.H.ref_json(outF, "toyF"), dict(complete=True))
fr = L.finish_ref_ckpt(outF, wC, "toyF")
check("finish_ref_ckpt: final record complete -> resume record (resumes 3) written, checkpoint folder deleted",
      fr is not None and fr["resumes"] == 3 and os.path.exists(L.ref_resume_json(outF, "toyF"))
      and not os.path.exists(L.ref_ckpt_dir(wC, "toyF")))
# a kill right after a resume (before any new checkpoint): the resume is still counted
wG = tempfile.mkdtemp()
ckG = os.path.join(wG, "ckpt")
for ka in (8 + 4 * 3 + 2, 8 + 1):
    try:
        ref_proc(wG, ustart, hh, WW, GG, ckdir=ckG, kill_at=ka, every_steps=5)
    except Killed:
        pass
check("ckpt: a kill right after a resume keeps the resume count on disk", json.load(open(
    os.path.join(ckG, "meta.json")))["resumes"] == 1)
# killed between the final record and the monitor record: the monitor record is rebuilt from the checkpoint series
outM = tempfile.mkdtemp()
os.makedirs(L.ref_ckpt_dir(wC, "toyM"))
for fn in os.listdir(ckC):
    shutil.copy(os.path.join(ckC, fn), os.path.join(L.ref_ckpt_dir(wC, "toyM"), fn))
L.H.wjson(L.H.ref_json(outM, "toyM"), dict(complete=True))
L._MON["ref"], L._CK["info"] = None, None
L.finish_ref_ckpt(outM, wC, "toyM")
mj = json.load(open(os.path.join(L.F.jroot(outM), "ltj_ref_monitor", "toyM.json")))
check("finish_ref_ckpt: a missing monitor record is rebuilt from the checkpoint series before the deletion",
      mj["n_observed"] == len(mA) and not os.path.exists(L.ref_ckpt_dir(wC, "toyM")))
_msrc = open(L.__file__, encoding="utf-8").read().split('if cmd == "ref":')[1].split("return rc")[0]
check("ltj ref: sfc.build_reference swapped for the checkpointed one; finish only after rc 0",
      "S.build_reference = build_reference_x" in _msrc and "if rc == 0 and wk and cs" in _msrc)
_ssrc = open(L.S.__file__, encoding="utf-8").read().split("def ref(a):")[1].split("\ndef ")[0]
check("sfc.ref calls build_reference by its module-global name (the swap reaches it)",
      "br = build_reference(step, u0, h, win, grid, save, load, norms" in _ssrc)


# ---- tries = rc markers written (7 Nov)
class FakeCard:
    kind, index, uuid, total = "fake", 0, "u", TOT


class FakeP:
    def __init__(self, r):
        self.r, self.pid = r, 999999

    def poll(self):
        return self.r


def mk_sched(st_):
    c = dict(budget=0.92, margin_mib=2048, max_procs=4, max_tries=2, declared_mib={"a": 1000},
             tasks=[dict(id="t:x", type="a", deps=[], cmds=[["x"]]), dict(id="t:y", type="a", deps=[], cmds=[["x"]])])
    return SC.Sched(c, st_, FakeCard())


def fake_end(s_, tid, r):
    s_.alive[tid] = dict(proc=FakeP(r), peak=0, used=0, t0=0, pids=set(), peakf=os.path.join(s_.state, "nope"),
                         cur=None)
    s_.reap()


st2 = tempfile.mkdtemp()
s1 = mk_sched(st2)
fake_end(s1, "t:x", 1)                                  # a real failure: marker rc 1 -> 1 try
os.remove(s1.rcf("t:x"))                                # its relaunch drops the marker ... then the JOB is preempted
s2 = mk_sched(st2)                                      # (hard kill: nothing reaped, no marker) -> a new segment
check("tries: a hard kill (no marker) does not use a try: 1 try after fail + kill, the task reruns",
      s2.tries.get("t:x") == 1 and not s2.final("t:x") and s2.ready("t:x"))
fake_end(s2, "t:x", 0)
check("tries: ... and its second try passes (old code: fail + kill used both tries)",
      s2.rc("t:x") == 0 and s2.tries["t:x"] == 2)
s2.stop = True
fake_end(s2, "t:y", -15)                                # the scheduler's own TERM stop: no marker, no try
check("tries: a task stopped by the scheduler (TERM / USR1) writes no marker and uses no try",
      s2.rc("t:y") is None and int(s2.tries.get("t:y", 0)) == 0 and s2.history[-1]["marker"] is False)
s3 = mk_sched(st2)
fake_end(s3, "t:y", 3)
fake_end(s3, "t:y", 3)
check("tries: two real failures (markers) -> final rc 3 (max_tries 2 kept)", s3.final("t:y") and s3.tries["t:y"] == 2)
_lsrc = open(SC.__file__, encoding="utf-8").read().split("def launch(")[1].split("\n    def ")[0]
check("tries: launch() no longer counts a try", "self.tries[" not in _lsrc)
st4 = tempfile.mkdtemp()
os.makedirs(os.path.join(st4, "rc"))
with open(os.path.join(st4, "rc", "t__y.rc"), "w") as fh:
    fh.write("2\n")
with open(os.path.join(st4, "sched.json"), "w") as fh:          # an OLD state (tries counted at launch)
    json.dump({"tries": {"t:x": 2, "t:y": 2}}, fh)
s4 = mk_sched(st4)
s4.save()
sj4 = json.load(open(os.path.join(st4, "sched.json")))
s5 = mk_sched(st4)
check("tries: an old-semantics state is migrated once (no marker -> 0, marker kept), then left alone",
      s4.tries == {"t:x": 0, "t:y": 2} and sj4["tries_semantics"] == "rc_markers"
      and sj4["tries_migrated"] == {"t:x": [2, 0]} and s5.tries == {"t:x": 0, "t:y": 2}
      and s5.tries_migrated == {"t:x": [2, 0]} and s4.final("t:y") and not s4.final("t:x"))
_bsrc = open(os.path.join(HERE, "ltj_body.sh"), encoding="utf-8").read()
check("restart cap: default 200, configurable (LTJ_MAX_RESTARTS), guard kept (exit 6)",
      "MAXRESTART=${LTJ_MAX_RESTARTS:-200}" in _bsrc and 'STOP: restart cap"; exit 6' in _bsrc)

n_bad = sum(1 for _n, v in OK if not v)
print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
sys.exit(1 if n_bad else 0)
