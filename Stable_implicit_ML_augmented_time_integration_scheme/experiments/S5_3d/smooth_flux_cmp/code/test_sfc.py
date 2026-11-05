"""test_sfc.py -- laptop toys for the smooth-flux comparator driver (numpy only, no jax, no simulation; ONE process).
    python -B experiments/S5_3d/smooth_flux_cmp/code/test_sfc.py
(1) sfc + sfc_report import without jax; the plan gives the spec dt; the grid holds every 100 h_RK3 and T;
(2) wave_speed_max = max_d |v_d| + c by hand; a non-positive pressure is refused; pick_samples keeps c 0 and T, <= 64;
(3) lf_flux = (F_L + F_R)/2 - alpha0 (U_R - U_L)/2 exactly (fake equation manager);
(4) install_smooth_flux on a 1-D toy (upwind-5 Burgers with the upwind-switch Riemann solve): f changes, the alpha0 is
    recorded, a second install is refused;
(5) build_reference on the toy under the smooth flux (RK3 h/4, h/8, h/2): observed order 3 -> PASS; an Euler 'RK3' ->
    FLAG (the check is not vacuous); the live wave speed ratio recorded at every grid point;
(6) apply_smooth: u0 / t0 = the warmed start, the case tag, err_ref from the record; REFUSED on a changed start file, on
    an alpha0 that does not reproduce the recorded f fingerprint, on another stock t0;
(7) one_run_sf tags the row; sfc_report.smooth_checks flags a row without the tag / with another alpha0 and a FLAG
    reference, passes clean rows; the md rewrite replaces the reuse section and keeps foc_report's tables."""
import json
import math
import os
import shutil
import sys
import tempfile
import types

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import sfc as S  # noqa: E402
import sfc_report as SR  # noqa: E402

F, H, C = S.F, S.H, S.C
ok_all = True


def check(name, cond):
    global ok_all
    print("%-96s %s" % (name, "ok" if cond else "FAIL"))
    ok_all = ok_all and bool(cond)


def refused(fn):
    try:
        fn()
    except Exception as ex:                              # noqa: BLE001
        return "Refused" in type(ex).__name__
    return False


check("(1) no jax after importing sfc + sfc_report", "jax" not in sys.modules)
check("(1) the plan gives the spec dt", F.Q.check_plan() == [])
check("(1) grid: every 100 h_RK3 + T (strong heater T = 3393)", S.grid_of(3393)[-2:] == [3300, 3393] and S.grid_of(2000)[-1] == 2000
      and len(S.grid_of(2000)) == 20)

# (2) wave speed, samples
g = 1.4
u = np.zeros((5, 2, 2, 2))
u[0] = 1.0
u[1], u[2], u[3] = 0.3, -0.5, 0.1
u[4] = 1.0 / (g - 1.0) + 0.5 * (0.09 + 0.25 + 0.01)                       # p = 1
check("(2) wave_speed_max = 0.5 + sqrt(1.4)", abs(S.wave_speed_max(u, g, np) - (0.5 + math.sqrt(1.4))) < 1e-14)
ub = u.copy()
ub[4] = 0.0
try:
    S.wave_speed_max(ub, g, np)
    raised = False
except ValueError:
    raised = True
check("(2) non-positive pressure raises", raised)
ps = S.pick_samples(list(range(0, 6201)), 6200)
check("(2) pick_samples: <= 64 + {0, T}, includes 0 and T, sorted", ps[0] == 0 and ps[-1] == 6200 and len(ps) <= 66
      and ps == sorted(set(ps)))
ps2 = S.pick_samples(list(range(0, 401)) + list(range(500, 2001, 100)), 2000)
check("(2) pick_samples evenly in c: dense base 0..400 + every-100 extension -> %d samples, every extension file" % len(
    ps2), set(range(500, 2001, 100)) <= set(ps2) and len([c for c in ps2 if c <= 400]) <= 16)
check("(2) pick_samples: few files -> all of them", S.pick_samples([0, 5, 10, 1010, 2000], 1010) == [0, 5, 10, 1010])
check("(2) pick_samples: T missing -> refused", refused(lambda: S.pick_samples([0, 5], 1010)))


# (3) lf_flux
class EM:
    def get_fluxes_xi(self, prim, cons, axis):
        return 0.5 * cons ** 2


rng = np.random.default_rng(0)
cL, cR = rng.normal(size=7), rng.normal(size=7)
Fx, n1, n2 = S.lf_flux(EM(), 0.7)(cL, cR, cL, cR, 0)
check("(3) lf_flux formula exact", np.array_equal(Fx, 0.5 * (0.5 * cL ** 2 + 0.5 * cR ** 2) - 0.5 * 0.7 * (cR - cL))
      and n1 is None and n2 is None)


# (4) the 1-D toy: upwind-5 reconstruction + a Riemann solve that switches branch on the sign of the face speed
NX = 64
DX = 2 * np.pi / NX
X = np.arange(NX) * DX


def rec(v):
    um2, um1, u0_, up1, up2, up3 = [np.roll(v, -k) for k in (-2, -1, 0, 1, 2, 3)]
    return ((2 * um2 - 13 * um1 + 47 * u0_ + 27 * up1 - 3 * up2) / 60,
            (2 * up3 - 13 * up2 + 47 * up1 + 27 * u0_ - 3 * um1) / 60)


class Rsol:
    def __init__(self):
        self.equation_manager = EM()

    def _solve_riemann_problem_xi_single_phase(self, pL, pR, cL_, cR_, axis, **kw):
        FL, FR = self.equation_manager.get_fluxes_xi(pL, cL_, axis), self.equation_manager.get_fluxes_xi(pR, cR_, axis)
        return np.where(0.5 * (cL_ + cR_) > 0, FL, FR), None, None


class Prob:
    def __init__(self, rs):
        self.rs, self._hv = rs, None

    def _f(self, v):
        uL, uR = rec(v)
        Fl = self.rs._solve_riemann_problem_xi_single_phase(uL, uR, uL, uR, 0)[0]
        return -(Fl - np.roll(Fl, 1)) / DX

    def jvp(self, v, w):
        e = 1e-6 / max(np.linalg.norm(w), 1e-300)
        return (self._f(v + e * w) - self._f(v - e * w)) / (2 * e)

    def norm(self, a):
        return float(np.linalg.norm(a))


def toy_case(name="KHr_64", t0=0.25):
    rs = Rsol()
    cx = types.SimpleNamespace(ops=types.SimpleNamespace(RC=types.SimpleNamespace(ss=types.SimpleNamespace(
        convective_flux_solver=types.SimpleNamespace(riemann_solver=rs)))))
    return types.SimpleNamespace(name=name, cx=cx, prob=Prob(rs), u0=0.5 * np.sin(X) + 0.1, t0=t0, h=0.01, info={})


FJ = types.SimpleNamespace(clear_caches=lambda: None)
cs = toy_case()
a0 = float(np.max(np.abs(cs.u0)))
f_stock = cs.prob._f(cs.u0)
info = S.install_smooth_flux(cs, FJ, np, a0, cs.u0)
check("(4) install: f changed (%.2g), alpha0 recorded, rule text" % info["rel_change_of_f"],
      info["rel_change_of_f"] > 1e-10 and info["alpha0"] == a0 and "alpha0" in info["rule"])
check("(4) install: the toy's f IS the LF flux now", np.allclose(cs.prob._f(cs.u0), -(lambda Fl: Fl - np.roll(Fl, 1))(
    0.5 * (0.5 * rec(cs.u0)[0] ** 2 + 0.5 * rec(cs.u0)[1] ** 2) - 0.5 * a0 * (rec(cs.u0)[1] - rec(cs.u0)[0])) / DX,
    rtol=0, atol=1e-14) and not np.allclose(f_stock, cs.prob._f(cs.u0), atol=1e-12))
check("(4) a second install is refused", refused(lambda: S.install_smooth_flux(cs, FJ, np, a0, cs.u0)))


# (5) build_reference on the smooth toy
def rk3(f):
    def step(v, dt):
        k1 = v + dt * f(v)
        k2 = 0.75 * v + 0.25 * (k1 + dt * f(k1))
        return v / 3.0 + 2.0 / 3.0 * (k2 + dt * f(k2))
    return step


def euler(f):
    return lambda v, dt: v + dt * f(v)


tmp = tempfile.mkdtemp(prefix="sfc_test_")
try:
    store = {}
    norms = lambda ur, uo: dict(rel_l2=float(np.linalg.norm(ur - uo) / np.linalg.norm(uo)),       # noqa: E731
                                scheme_norm=float(np.max(np.abs(ur - uo))))
    br = S.build_reference(rk3(cs.prob._f), cs.u0, 0.05, 20, [10, 20], lambda c, v: store.__setitem__(c, v.copy()),
                           lambda c: store[c], norms, lambda v: bool(np.all(np.isfinite(v))),
                           wave=lambda v: float(np.max(np.abs(v))) / a0)
    sc = br["self_convergence"]
    check("(5) RK3 triple on the smooth toy: order at T %s -> %s" % (
        {k: round(v, 3) for k, v in sc["order_at_T"].items()}, sc["verdict"]), sc["verdict"] == "PASS")
    check("(5) Richardson error = 8/7 |h4 - h8|", abs(sc["richardson_err_h4_at_T"]["rel_l2"] -
                                                     8 / 7.0 * sc["h4_vs_h8_at_T"]["rel_l2"]) < 1e-20)
    check("(5) live wave ratio at every grid point", sorted(br["live_wave_over_alpha0"]) == ["10", "20"])
    store2 = {}
    be = S.build_reference(euler(cs.prob._f), cs.u0, 0.05, 20, [10, 20], lambda c, v: store2.__setitem__(c, v.copy()),
                           lambda c: store2[c], norms, lambda v: bool(np.all(np.isfinite(v))))
    check("(5) an order-1 'reference' is FLAGGED (order %.2f)" % be["self_convergence"]["order_at_T"]["rel_l2"],
          be["self_convergence"]["verdict"] == "FLAG")

    # (6) apply_smooth against a record written the way ref() writes it
    out = os.path.join(tmp, "out")
    work = os.path.join(tmp, "work")
    u_start = store[20]                                  # some smooth-flux state
    sp = S.start_path(work, "KHr_64")
    os.makedirs(os.path.dirname(sp))
    np.save(sp, u_start)
    fp = S.fingerprint(cs.prob, u_start)                 # cs is on the smooth flux (alpha0 a0)
    rec_ = dict(case="KHr_64", complete=True, code_commit=H.code_commit(), h_rk3=0.01, t0=0.25 + 48 * 0.01, window=2000,
                own_error_h4_vs_h8={"2000": dict(rel_l2=1e-12, scheme_norm=2e-12)},
                smooth_flux=dict(alpha0=a0, alpha0_repr=repr(a0), fingerprint_at_start=fp),
                start=dict(stock_t0=0.25, stock_t0_repr=repr(0.25), warm_h_rk3=48, t0=0.25 + 48 * 0.01, path=sp,
                           sha256=S.sha_file(sp)))
    H.wjson(H.ref_json(out, "KHr_64"), rec_)
    S.STATE["out"] = out
    c2 = toy_case()
    S.apply_smooth(c2, FJ, np, np)
    check("(6) apply_smooth: u0 = the warmed start, t0 shifted, tag with the record sha",
          np.array_equal(c2.u0, u_start) and c2.t0 == rec_["t0"] and c2.sfc["alpha0_repr"] == repr(a0)
          and c2.sfc["record_sha256"] == S.sha_file(H.ref_json(out, "KHr_64")) and c2.sfc["fingerprint_rel_diff"] <= 1e-12)
    check("(6) err_ref from the in-job record", c2.err_ref(2000)["e_h4_vs_h8"] == 2e-12 and "note" in c2.err_ref(100))
    check("(6) a stock t0 other than the record's is refused", refused(lambda: S.apply_smooth(toy_case(t0=0.3), FJ, np, np)))
    rec_b = dict(rec_, smooth_flux=dict(rec_["smooth_flux"], alpha0=a0 * 1.001, alpha0_repr=repr(a0 * 1.001)))
    H.wjson(H.ref_json(out, "KHr_64"), rec_b)
    check("(6) another alpha0 does not reproduce the f fingerprint: refused", refused(lambda: S.apply_smooth(toy_case(), FJ,
                                                                                                          np, np)))
    fp_stock = S.fingerprint(toy_case().prob, u_start)  # a fresh toy case = the production (switching) flux
    H.wjson(H.ref_json(out, "KHr_64"), dict(rec_, smooth_flux=dict(rec_["smooth_flux"], fingerprint_at_start=fp_stock)))
    check("(6) a record fingerprinted on the production flux is refused (stock vs smooth f told apart, diff %.2g)" %
          S.fp_diff(fp, fp_stock), refused(lambda: S.apply_smooth(toy_case(), FJ, np, np)))
    H.wjson(H.ref_json(out, "KHr_64"), rec_)
    np.save(sp, u_start * 1.0000001)
    check("(6) a changed start file is refused", refused(lambda: S.apply_smooth(toy_case(), FJ, np, np)))
    np.save(sp, u_start)

    # (7) row tag + report checks
    S._ORIG["one_run"] = lambda *a_: ({"case": "KHr_64"}, "completed")
    row, kind = S.one_run_sf(c2, "x", 1.0, 10, {}, {}, {})
    del S._ORIG["one_run"]
    check("(7) one_run_sf: row['smooth_flux'] carries alpha0 + the record sha", row["smooth_flux"]["installed"]
          and row["smooth_flux"]["alpha0_repr"] == repr(a0) and row["smooth_flux"]["record_sha256"] == c2.sfc["record_sha256"])
    j = F.jroot(out)
    good = dict(case="KHr_64", N=10, smooth_flux=row["smooth_flux"])
    H.wjson(os.path.join(j, "runs", "g10_plain", "KHr_64_N0010.json"), good)
    H.wjson(os.path.join(j, "cmp", "rk4", "KHr_64__T2000", "N01000.json"), dict(good, N=1000))
    rr = dict(rec_, self_convergence=dict(verdict="PASS", order_at_T=dict(rel_l2=3.0, scheme_norm=3.0)),
              smooth_flux=dict(rec_["smooth_flux"], samples=[1, 2], wave_at_stored_u0=0.5 * a0, f_wall_s={},
                               live_wave_over_alpha0_max=0.9))
    H.wjson(H.ref_json(out, "KHr_64"), rr)
    good["smooth_flux"] = dict(good["smooth_flux"], record_sha256=S.sha_file(H.ref_json(out, "KHr_64")))
    H.wjson(os.path.join(j, "runs", "g10_plain", "KHr_64_N0010.json"), good)
    H.wjson(os.path.join(j, "cmp", "rk4", "KHr_64__T2000", "N01000.json"), dict(good, N=1000))
    bad, notes, L = SR.smooth_checks(out)
    kh = [b for b in bad if b.startswith("KHr_64")]
    check("(7) clean KH rows + PASS record: no KH failure (others: no record -> listed)", kh == [] and
          any("TGVL_64: no reference record" in b for b in bad))
    H.wjson(os.path.join(j, "ark3", "KHr_64", "N00020.json"), dict(case="KHr_64", N=20))
    H.wjson(os.path.join(j, "runs", "g10_net__w66884ca4", "KHr_64_N0020.json"), dict(good, smooth_flux=dict(
        good["smooth_flux"], alpha0_repr=repr(a0 * 2))))
    H.wjson(H.ref_json(out, "TGVL_64"), dict(rr, case="TGVL_64", self_convergence=dict(verdict="FLAG", order_at_T={}),
                                             smooth_flux=dict(rr["smooth_flux"], live_wave_over_alpha0_max=1.2)))
    H.wjson(H.ref_json(out, "Q1a_64"), dict(rr, case="Q1a_64", smooth_flux=dict(rr["smooth_flux"],
                                                                              live_wave_over_alpha0_max=1.05)))
    bad, notes, L = SR.smooth_checks(out)
    check("(7) an ARK3 run without the tag and an arm row with another alpha0 are failures", sum(
        "NOT on the case's smooth flux" in b for b in bad) == 2)
    check("(7) a FLAG reference and live wave > 1.1 alpha0 are failures; 1.05 is a note",
          any("TGVL_64: reference self-convergence FLAG" in b for b in bad) and any("TGVL_64: the live max wave" in b
                                                                                    for b in bad)
          and any("Q1a_64" in n and "1.05" in n for n in notes))
    rec_c = dict(rec_, code_commit="0" * 40)
    H.wjson(H.ref_json(out, "KHr_64"), rec_c)
    check("(7) a reference record of another commit is refused", refused(lambda: S.load_record("KHr_64")))
    md = os.path.join(out, "md")
    os.makedirs(md)
    with open(os.path.join(md, SR.MD_FOC), "w", encoding="utf-8") as fh:
        fh.write("\n".join(["# Fourth-order comparators (RK4, ARK4) against g10 Picard at full T (64³, upwind-5)", "",
                            "Spec FOURTH_ORDER_COMPARATORS v2. Our arms ...", "", "## Reuse vs new", "", "- Imported ...",
                            "- Reused as they are ...", "", "## Identity stage", "", "- KH: PASS", "", "## Checks", "",
                            "- 0 check failures."]) + "\n")
    SR.rewrite(out, L, ["X failed"])
    t = open(os.path.join(md, SR.MD), encoding="utf-8").read()
    check("(7) md rewrite: smooth title + section, reuse lines gone, identity kept, the new failure listed",
          t.startswith("# Fourth-order comparators against g10 Picard at full T, SMOOTH") and "Reused as they are" not in t
          and "## Smooth flux, start state, references" in t and "- KH: PASS" in t and "- X failed" in t
          and "0 check failures" not in t and not os.path.exists(os.path.join(md, SR.MD_FOC)))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL OK" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
