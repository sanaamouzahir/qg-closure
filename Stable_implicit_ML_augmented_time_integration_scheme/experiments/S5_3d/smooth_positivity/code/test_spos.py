"""test_spos.py -- laptop toys for the smooth positivity treatment (numpy only, ONE python process, no jax):
  1. the C-infinity step: exact 0 / 1 ends, monotone, smooth across the limit (third differences) vs the 0/1 mask;
  2. the smooth floor m(sigma) (PLAN numbers);
  3. a 1-D Euler toy (upwind-5 face values of a heater-like front: p x 1000, rho / 1000, front width < dx): production
     mask vs smooth blend: every face positive, never below m(sigma) x the first-order value, faces with both margins
     >= sigma bit-identical to the high-order value;
  4. smoothness of the toy f(U) (Rusanov with the smooth wave speed) along a line in state space that crosses the
     limit: third-difference ratio ~1 (smooth) vs ~8 (production jump);
  5. the JAX-Fluids wiring on a fake solver instance: install / second install refused / interpolation limiter off,
     two-phase, solid level set refused; velocity rows untouched unless limit_velocity; counter and census; reset;
  6. spv / spv_report import without jax; the report on synthetic records (PASS and FAIL paths).
    python -B test_spos.py"""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import spos as SP  # noqa: E402

N_OK = [0]


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)
    N_OK[0] += 1
    print("ok  %s" % msg)


# ------------------------------------------------------------------------------------------------ 1-D toy pieces
G = 1.4


def up5_L(v):
    """upwind-5 value at face i+1/2 from the left (cells i-2..i+2), periodic"""
    r = lambda k: np.roll(v, -k)                                                # noqa: E731  r(k)[i] = v[i+k]
    return (2 * r(-2) - 13 * r(-1) + 47 * r(0) + 27 * r(1) - 3 * r(2)) / 60.0


def up5_R(v):
    """upwind-5 value at face i+1/2 from the right (cells i-1..i+3), periodic"""
    r = lambda k: np.roll(v, -k)                                                # noqa: E731
    return (2 * r(3) - 13 * r(2) + 47 * r(1) + 27 * r(0) - 3 * r(-1)) / 60.0


def prims(U):
    rho = U[0]
    u = U[1] / rho
    p = (G - 1.0) * (U[2] - 0.5 * rho * u * u)
    return np.stack([rho, u, p])


def cons(W):
    return np.stack([W[0], W[0] * W[1], W[2] / (G - 1.0) + 0.5 * W[0] * W[1] ** 2])


def prod_limit(Whi, Wlo):
    """the production rule (single phase, limit_velocity False): rho < 1e-12 then p < 1e-10 -> first order on (rho, p)"""
    W = Whi.copy()
    for row, eps in ((0, 1e-12), (2, 1e-10)):
        m = (W[row] < eps).astype(float)
        for k in (0, 2):
            W[k] = W[k] * (1 - m) + Wlo[k] * m
    return W, None


def smooth_limit(Whi, Wlo, sigma=SP.SIGMA):
    th, smin = SP.face_theta(Whi[0], Wlo[0], Whi[2], Wlo[2], sigma, np)
    return SP.blend(Whi, Wlo, th, [1, 0, 1], np), th


def faces(U, limiter):
    W = prims(U)
    WL, WR = np.stack([up5_L(w) for w in W]), np.stack([up5_R(w) for w in W])
    WLlo, WRlo = W, np.roll(W, -1, axis=1)                                     # first order: the upwind cell
    (WL, thL), (WR, thR) = limiter(WL, WLlo), limiter(WR, WRlo)
    return WL, WR, (WLlo, WRlo), (thL, thR)


def f_toy(U, limiter, d=0.05, dx=1.0 / 64):
    WL, WR, _, _ = faces(U, limiter)
    UL, UR = cons(WL), cons(WR)

    def flux(W, Uc):
        return np.stack([Uc[1], Uc[1] * W[1] + W[2], (Uc[2] + W[2]) * W[1]])
    cL, cR = np.sqrt(G * WL[2] / WL[0]), np.sqrt(G * WR[2] / WR[0])
    a = 0.5 * (np.sqrt(WL[1] ** 2 + d * d) + cL + np.sqrt(WR[1] ** 2 + d * d) + cR)
    F = 0.5 * (flux(WL, UL) + flux(WR, UR)) - 0.5 * a * (UR - UL)
    return -(F - np.roll(F, 1, axis=1)) / dx


def heater_state(x0, n=64, width=0.4):
    """ambient rho 1, p 6e-4; a hot core (p x 1000, rho / 1000) with fronts sharper than dx at x0 +- width/2"""
    x = (np.arange(n) + 0.5) / n
    s = 1.0 / (1.0 + np.exp(-(width / 2 - np.abs(x - x0)) * 4.0 * n))        # front width 1/(4n) < dx
    p = 6e-4 * (1.0 + 999.0 * s)
    rho = 1.0 / (1.0 + 999.0 * s)
    u = 0.01 * np.sin(2 * np.pi * x)
    return cons(np.stack([rho, u, p]))


def d3_ratio(fs, h):
    def mx(v, hh):
        return max(np.linalg.norm(v[k + 3] - 3 * v[k + 2] + 3 * v[k + 1] - v[k]) / hh ** 3 for k in range(len(v) - 3))
    return mx(fs, h) / mx(fs[::2], 2 * h)


# ------------------------------------------------------------------------------------------------ fakes (wiring)
class FakeStencil:
    def reconstruct_xi(self, primitives, axis, j, dx=None):
        return primitives if j == 0 else np.roll(primitives, -1, axis=1)


class FakeEM:
    def get_conservatives_from_primitives(self, W):
        return W * 10.0                                  # any map: the test checks it is applied to the blended W


class FakeMM:
    def get_background_pressure(self):
        return 0.0


class FakeEps:
    density, pressure = 1e-12, 1e-10


class FakeLim:
    def __init__(self, limit_velocity=False, eqt="SINGLE-PHASE", solid=False):
        self.first_order_stencil = FakeStencil()
        self.material_manager = FakeMM()
        self.equation_manager = FakeEM()
        self.equation_type = eqt
        self.equation_information = type("EI", (), {"is_solid_levelset": solid})()
        self.ids_mass, self.ids_energy = 0, 4
        self.limit_velocity = limit_velocity
        self.eps = FakeEps()

    def limit_interpolation_xi(self, primitives, primitives_xi_j, j, cell_sizes, axis, apertures=None):
        """the production 0/1 rule (the class method the instance attribute shadows after install)"""
        lo = self.first_order_stencil.reconstruct_xi(primitives, axis, j)
        w = primitives_xi_j.copy()
        n = 0
        for row, eps in ((self.ids_mass, self.eps.density), (self.ids_energy, self.eps.pressure)):
            m = (w[row] < eps).astype(float)
            n += int(m.sum())
            for k in (self.ids_mass, self.ids_energy):
                w[k] = w[k] * (1 - m) + lo[k] * m
        return self.equation_manager.get_conservatives_from_primitives(w), w, n


class FakeJax:
    n_clear = 0

    def clear_caches(self):
        FakeJax.n_clear += 1


def fake_case(lim, interp_on=True):
    ph = type("PH", (), {"positivity_limiter_interpolation": lim})()
    cfs = type("CFS", (), {"is_interpolation_limiter": interp_on, "positivity_handler": ph})()
    ss = type("SS", (), {"convective_flux_solver": cfs, "is_flux_limiter": True})()
    RC = type("RC", (), {"ss": ss})()
    cx = type("CX", (), {"ops": type("OPS", (), {"RC": RC})()})()

    def f(u):                                              # calls the CURRENT instance method (as the jitted f would)
        W = np.stack([u[0], u[1], u[2], u[3], u[4]])
        c, w, n = lim.limit_interpolation_xi(W, W - 0.6 * np.roll(W, 1, axis=1), 0, (1.0, 1.0, 1.0), 0)
        return w
    prob = type("P", (), {"_f": staticmethod(f)})()
    return type("Case", (), {"cx": cx, "prob": prob})()


# ------------------------------------------------------------------------------------------------ tests
def t1_step():
    x = np.linspace(-1, 2, 3001)
    s = SP.smooth_step(x, np)
    ok(np.all(s[x <= 0] == 0.0) and np.all(s[x >= 1] == 1.0), "smooth step exactly 0 for x <= 0 and 1 for x >= 1")
    ok(np.all(np.diff(s) >= 0), "smooth step monotone")
    ok(abs(SP.smooth_step(np.array(0.5), np) - 0.5) < 1e-15, "smooth step(0.5) = 0.5")
    th = lambda s_: SP.smooth_step(s_ / 0.5, np)                               # noqa: E731
    mask = lambda s_: (s_ >= 1e-7).astype(float)                              # noqa: E731  the 0/1 rule
    rs, rm = [], []
    for h in (1e-3, 5e-4):
        ss = np.arange(-0.02, 0.6, h) + 0.37 * h
        rs.append(np.max(np.abs(np.diff(th(ss), 3))) / h ** 3)
        rm.append(np.max(np.abs(np.diff(mask(ss), 3))) / h ** 3)
    ok(abs(rs[1] / rs[0] - 1) < 0.05, "theta: third differences independent of the spacing (ratio %.3f, smooth)" % (
        rs[1] / rs[0]))
    ok(abs(rm[1] / rm[0] - 8) < 0.5, "0/1 mask: third differences x 8 when the spacing halves (%.2f, a jump)" % (
        rm[1] / rm[0]))


def t2_floor():
    m5, m25 = SP.floor_ratio(0.5), SP.floor_ratio(0.25)
    ok(abs(m5 - 0.4125) < 1e-3 and abs(m25 - 0.2148) < 1e-3, "smooth floor m(0.5) = %.4f, m(0.25) = %.4f" % (m5, m25))


def t3_toy_faces():
    U = heater_state(0.5)
    W = prims(U)
    WL = np.stack([up5_L(w) for w in W])
    WR = np.stack([up5_R(w) for w in W])
    neg = int(np.sum(WL[0] < 0) + np.sum(WL[2] < 0) + np.sum(WR[0] < 0) + np.sum(WR[2] < 0))
    ok(neg > 0, "toy: upwind-5 gives %d negative face values of rho / p at the heater fronts" % neg)
    for name, lim in (("production", prod_limit), ("smooth", smooth_limit)):
        L_, R_, _, _ = faces(U, lim)
        ok(np.all(L_[0] > 0) and np.all(L_[2] > 0) and np.all(R_[0] > 0) and np.all(R_[2] > 0),
           "toy %s: every face rho, p > 0" % name)
    L_, R_, (Llo, Rlo), (thL, thR) = faces(U, smooth_limit)
    m = SP.floor_ratio(0.5)
    ok(np.all(L_[0] >= m * Llo[0] * (1 - 1e-12)) and np.all(L_[2] >= m * Llo[2] * (1 - 1e-12))
       and np.all(R_[0] >= m * Rlo[0] * (1 - 1e-12)) and np.all(R_[2] >= m * Rlo[2] * (1 - 1e-12)),
       "toy smooth: every face >= m(0.5) x the first-order value")
    keep = (WL[0] / W[0] >= 0.5) & (WL[2] / W[2] >= 0.5)
    ok(np.array_equal(L_[:, keep], WL[:, keep]) and int(keep.sum()) > 0,
       "toy smooth: %d faces with both margins >= sigma are bit-identical to upwind-5" % int(keep.sum()))
    ok(np.array_equal(L_[1], WL[1]), "toy smooth: velocity rows untouched (limit_velocity False)")
    prodL, _, _, _ = faces(U, prod_limit)
    bad = (WL[0] < 1e-12) | (WL[2] < 1e-10)
    ok(np.allclose(L_[:, bad][[0, 2]], prodL[:, bad][[0, 2]], rtol=0, atol=0),
       "toy: faces with a non-positive margin get the first-order value, as production (%d faces)" % int(bad.sum()))
    # no-issue state: f identical to production
    U2 = cons(np.stack([1.0 + 0.1 * np.sin(2 * np.pi * (np.arange(64) + 0.5) / 64), 0.01 + 0 * np.arange(64),
                        1.0 + 0.1 * np.cos(2 * np.pi * (np.arange(64) + 0.5) / 64)]))
    ok(np.array_equal(f_toy(U2, smooth_limit), f_toy(U2, prod_limit)), "toy smooth state: f bit-identical to production")


def t4_toy_line():
    Ua, Ub = heater_state(0.5), heater_state(0.5 + 1.5 / 64)
    rat = {}
    for name, lim, ns in (("production", prod_limit, (2048,)), ("smooth", smooth_limit, (2048, 8192))):
        for n in ns:
            fs = [f_toy(Ua + (k / float(n)) * (Ub - Ua), lim) for k in range(n + 1)]
            ok(all(np.all(np.isfinite(x)) for x in fs), "toy %s: f finite along the line (n %d)" % (name, n))
            rat[(name, n)] = d3_ratio(fs, 1.0 / n)
    ok(rat[("production", 2048)] > 6.0, "toy production f: third-difference ratio %.2f (a jump: ~8 and growing)" % (
        rat[("production", 2048)]))
    r1, r2 = rat[("smooth", 2048)], rat[("smooth", 8192)]
    ok(r2 < r1 and abs(r2 - 1.0) < 0.35, "toy smooth f: third-difference ratio %.3f -> %.3f as h shrinks 4x (-> 1: "
       "smooth; pre-asymptotic at the coarser spacing)" % (r1, r2))


def t5_wiring():
    jx = FakeJax()
    lim = FakeLim()
    case = fake_case(lim)
    u = np.abs(np.random.default_rng(0).normal(1.0, 0.3, (5, 16))) + 0.1
    info = SP.install(case, jx, np, 0.5, u_at=u)
    ok(info["sigma"] == 0.5 and info["finite"] and FakeJax.n_clear == 1 and info["flux_limiter_on"],
       "install: sigma, finite, caches cleared, flux limiter recorded")
    W = u
    Whi = W - 0.6 * np.roll(W, 1, axis=1)
    c, w, n = lim.limit_interpolation_xi(W, Whi, 0, (1.0,), 0)
    th, _ = SP.face_theta(Whi[0], W[0], Whi[4], W[4], 0.5, np)
    ok(np.array_equal(w[1:4], Whi[1:4]) and np.array_equal(c, 10.0 * w), "wiring: velocity rows untouched; "
       "conservatives from the blended primitives")
    ok(int(n) == int(np.sum(th < 1)) and int(n) > 0, "wiring: counter = faces with theta < 1 (%d)" % int(n))
    try:
        SP.install(case, jx, np, 0.5)
        ok(False, "second install refused")
    except SP.Refused:
        ok(True, "second install refused")
    SP.reset(case, jx, np, census=0.25)
    _, _, n2 = lim.limit_interpolation_xi(W, Whi, 0, (1.0,), 0)
    smin = np.minimum(Whi[0] / W[0], Whi[4] / W[4])
    ok(int(n2) == int(np.sum(smin < 0.25)), "census mode: faces with min margin < 0.25 (%d)" % int(n2))
    SP.reset(case, jx, np, sigma=0.25)
    ok(SP.installed_sigma(case) == 0.25, "reset: sigma 0.25")
    lv = FakeLim(limit_velocity=True)
    SP.install(fake_case(lv), jx, np, 0.5)
    _, w3, _ = lv.limit_interpolation_xi(W, Whi, 0, (1.0,), 0)
    ok(not np.array_equal(w3[1:4], Whi[1:4]), "limit_velocity True: every primitive blended")
    for kw, why in ((dict(eqt="TWO-PHASE-LS"), "two-phase"), (dict(solid=True), "solid level set")):
        try:
            SP.install(fake_case(FakeLim(**kw)), jx, np, 0.5)
            ok(False, "%s refused" % why)
        except SP.Refused:
            ok(True, "%s refused" % why)
    try:
        SP.install(fake_case(FakeLim(), interp_on=False), jx, np, 0.5)
        ok(False, "interpolation limiter off refused")
    except SP.Refused:
        ok(True, "interpolation limiter off refused")
    try:
        SP.make_limiter(FakeLim(), np, 0.0)
        ok(False, "sigma 0 refused")
    except SP.Refused:
        ok(True, "sigma 0 refused")


def t6_driver_report():
    import spv
    import spv_report as R
    ok("jax" not in sys.modules, "spv / spv_report import without jax")
    ok(spv.ARMS["soft_sp"] == ("soft", 0.5) and spv.ARMS["lf0_sp"] == ("lf0", 0.5) and spv.WINDOW == {
        "H1_64": 3393, "Q1a_64": 1010}, "spv arms and windows = PLAN")
    tmp = tempfile.mkdtemp(prefix="spv_t_")
    try:
        def h3(form_slope, mem_slope):
            ms = (2.0, 4.0, 8.0)
            mk = lambda m, p, e0: dict(scheme=e0 * (m / 2.0) ** p, rel_l2=1.0, end_state=dict(  # noqa: E731
                finite=True, rho_min=1e-3, p_min=1e-4))
            mar = [dict(kind="formula", dt_over_h=m, status="ok", n_subfb=0, err=mk(m, form_slope, 1e-9)) for m in ms]
            mar += [dict(kind="member", dt_over_h=m, status="ok", err=mk(m, mem_slope, 1e-9)) for m in ms]
            mar += [dict(kind="formula_floorctl", dt_over_h=2.0, status="ok", err=mk(2.0, form_slope, 1e-9))]
            rk = [dict(dt_over_h=m, err=mk(m, 3.0, 1e-8)) for m in (0.5, 1.0, 2.0)]
            return dict(complete=True, marches=mar, rk3=rk, summary=dict(
                floor=dict(err_floor_used=2e-11, smallest_dt_formula_floored=False),
                march_formula=dict(scheme=None), march_member=dict(scheme=mem_slope), rk3=dict(scheme=3.0)))

        def write(p, d):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(d, open(p, "w"))
        for c in R.CASES:
            for arm in R.MARCH_ARMS:
                write(os.path.join(tmp, "march", arm, "json", "h3_%s_smooth.json" % c), h3(5.0, 4.0))
            for arm in R.POS_ARMS:
                write(os.path.join(tmp, "pos", "json", "pos_%s_%s.json" % (c, arm)), dict(
                    complete=True, all_positive=True, rho_min=1e-3, p_min=1e-4, max_interp_count=10.0,
                    max_flux_limiter_sum=0.0, series=[[0]], vs_stored_production_at_window=dict(rel_l2=1e-3)))
            for arm in R.LADDER_ARMS:
                write(os.path.join(tmp, "ladder", "json", "ladder_%s_%s.json" % (c, arm)), dict(
                    complete=True, status="ok", all_steps_positive=True, steps=[1] * 8, wall_s=1.0,
                    t_end_over_h={"H1_64": 3393.0, "Q1a_64": 1010.0}[c]))
        rc = R.main(["--out", tmp])
        v = json.load(open(os.path.join(tmp, "md", "verdict.json")))
        ok(rc == 0 and v["verdict"] == "PASS", "report: synthetic PASS (formula by the pair slope, member by LS)")
        write(os.path.join(tmp, "march", "lf0_sp", "json", "h3_H1_64_smooth.json"), h3(2.0, 1.5))
        rc = R.main(["--out", tmp])
        v = json.load(open(os.path.join(tmp, "md", "verdict.json")))
        ok(rc == 1 and v["verdict"] == "FAIL" and any("rule 2 H1_64 lf0_sp" in f for f in v["fails"]),
           "report: an order-2 formula FAILS rule 2")
        os.remove(os.path.join(tmp, "pos", "json", "pos_Q1a_64_soft_sp.json"))
        R.main(["--out", tmp])
        v = json.load(open(os.path.join(tmp, "md", "verdict.json")))
        ok(any("Q1a_64 soft_sp: incomplete" in f for f in v["fails"]), "report: a missing record is incomplete")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for t in (t1_step, t2_floor, t3_toy_faces, t4_toy_line, t5_wiring, t6_driver_report):
        t()
    print("ALL OK (%d checks)" % N_OK[0])
