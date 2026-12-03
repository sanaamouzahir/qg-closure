"""test_rc.py -- laptop unit tests of the radiative sweep's pure parts (numpy only, no jax):
  expected_table   rc_phys formulas reproduce every row of ref_2d_T3_expected_values.csv (K, Pr, alpha_cp, alpha_cv,
                   thermal time, Pe_a at 5.485, HERM N and heat number at the CFL targets; the explicit step of the 4th-order
                   stencil from rho(L) = (32/3) kappa_cv / dx^2)
  verdict          rc_legs.verdict_of / richardson on constructed differences (p 4 -> PASS; p 3 -> reduced; p 1 -> FLAG;
                   round-off -> floor; ARK3 window [2.5, 3.5])
  gen_marks        rc_legs.GEN_N / GEN_AT == lowq_recost rcs.GEN_N / GEN_AT (source text)
  ckpt             rc_ckpt save / load round trip (u, warm entries, key mismatch -> None)
  pool_admit       rc_pool.admit: count cap, memory budget, alone rule
  ratelog          rc_ratelog on a stored laptop HERM run (passes.csv): consistency with steps.csv / pieces.csv, run files
                   unchanged
    python -B test_rc.py [RUNFOLDER for ratelog]"""
import csv
import math
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "lecoanet_kh2d"))
RES = {}


def check(name, ok, **info):
    RES[name] = bool(ok)
    print("  %-15s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def t_expected():
    import rc_phys as RP
    rows = list(csv.DictReader(open(os.path.join(HERE, "ref_2d_T3_expected_values.csv"))))
    worst = {}
    for r in rows:
        lam, N, cf = float(r["lam"]), int(r["grid"]), float(r["cfl_target"])
        K = RP.K_of(RP.T0, RP.RHO0, lam)
        a_cp, a_cv = RP.alpha_of(RP.T0, RP.RHO0, lam), RP.kappa_cv(RP.T0, RP.RHO0, lam)
        vals = dict(K_T0=K, Pr_T0=RP.prandtl(RP.T0, RP.RHO0, lam), alpha_cp=a_cp, alpha_cv=a_cv, thermal_time=1.0 / a_cp,
                    Pe_a_at_S5p485=5.485 / N / a_cp,
                    h_rk3_4th_order_stencil=2.5127 / ((32.0 / 3.0) * a_cv * N * N))
        n = RP.herm_rungs(1.0, 5.485 * N, (cf,))[0][0]
        vals["N"] = n
        dt = 1.0 / n
        vals["heat_r_cv_scaled"] = dt * a_cv * RP.sigma_inv_dx2(N)
        for k, v in vals.items():
            e = rel(v, float(r[k]))
            worst[k] = max(worst.get(k, 0.0), e)
    tol = dict(N=5e-3, heat_r_cv_scaled=5e-3, h_rk3_4th_order_stencil=1e-4, Pe_a_at_S5p485=1e-4)   # the csv N used max(c+|u|) 5.475 (PLAN 3), the code 5.485
    bad = {k: v for k, v in worst.items() if v > tol.get(k, 1e-5)}
    check("expected_table", not bad and len(rows) == 80, rows=len(rows), worst={k: "%.1e" % v for k, v in worst.items()},
          bad=bad)


def t_verdict():
    import rc_legs as RL
    mk = lambda a, b: (dict(rel_l2=a, scheme_norm=a), dict(rel_l2=b, scheme_norm=b))   # noqa: E731
    out = {}
    for name, (a, b), want, lo, hi in (("p4", mk(1.6e-8, 1e-9), "PASS", 3.5, 4.5), ("p3", mk(8e-9, 1e-9),
                                       "PASS (reduced order)", 3.5, 4.5), ("p1", mk(2e-9, 1e-9), "FLAG", 3.5, 4.5),
                                      ("floor", mk(5e-14, 4e-14), "PASS (round-off floor)", 3.5, 4.5),
                                      ("ark3_p3", mk(8e-9, 1e-9), "PASS", 2.5, 3.5)):
        p, v = RL.verdict_of(a, b, lo, hi)
        out[name] = (v, v == want)
    p, v = RL.verdict_of(*mk(1.6e-8, 1e-9))
    E = RL.richardson(dict(rel_l2=1.6e-8, scheme_norm=1.6e-8), p)
    ok = all(x[1] for x in out.values()) and abs(E["rel_l2"] - 1.6e-8 / 15.0) < 1e-20
    check("verdict", ok, cases=out, E=E["rel_l2"])


def t_marks():
    import rc_legs as RL
    src = open(os.path.join(os.path.dirname(HERE), "lowq_recost", "code", "rcs.py")).read()
    gn = int(re.search(r"^GEN_N = (\d+)", src, re.M).group(1))
    ga = eval(re.search(r"^GEN_AT = (\([^)]*\))", src, re.M).group(1))
    check("gen_marks", gn == RL.GEN_N and tuple(ga) == tuple(RL.GEN_AT), rcs=(gn, ga), rc=(RL.GEN_N, RL.GEN_AT))


def t_ckpt():
    import numpy as np
    import rc_ckpt as CK
    d = tempfile.mkdtemp()
    u = np.random.default_rng(1).standard_normal((5, 4, 8, 5))
    ws = {(1, 0.25): u[0] * 2, (2, 0.25): u[1]}
    CK.save(d, dict(a=1), 7, 0.125, u, ws, np)
    r = CK.load(d, dict(a=1), np, np)
    r2 = CK.load(d, dict(a=2), np, np)
    ok = (r is not None and r[0] == 7 and r[1] == 0.125 and np.array_equal(r[2], u) and
          all(np.array_equal(r[3][k], ws[k]) for k in ws) and r2 is None)
    check("ckpt", ok)


def t_pool():
    import rc_pool as P
    card = 46068.0
    ok = (P.admit([], 0.85, card, 0.9 * card, 9) and not P.admit([0.1] * 9, 0.01, card, 0.9 * card, 9) and
          P.admit([0.2, 0.2], 0.2, card, 0.9 * card, 9) and not P.admit([0.4, 0.4], 0.2, card, 0.9 * card, 9))
    check("pool_admit", ok)


def t_ratelog(run):
    import rc_ratelog as RL
    if not run or not os.path.isdir(run):
        check("ratelog", True, skipped="no run folder given")
        return
    d = tempfile.mkdtemp()
    lv, rec = RL.write_run(run, os.path.join(d, "x"), "herm_lock6", "case", 12, dt=0.08)
    check("ratelog", rec["consistency"]["ok"] and rec["run_files_unchanged"] and lv,
          levels=[(x["level"], x["attempts"], x["accepted"], x["q_med"]) for x in lv], consistency=rec["consistency"])


def main():
    t_expected()
    t_verdict()
    t_marks()
    t_ckpt()
    t_pool()
    t_ratelog(sys.argv[1] if len(sys.argv) > 1 else None)
    bad = [k for k, v in RES.items() if not v]
    print("test_rc: %d checks, %d failed %s" % (len(RES), len(bad), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
