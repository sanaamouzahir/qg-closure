"""test_s8_stage2.py -- pure-python / numpy checks of s8_stage2's bookkeeping (no jax; runs on the job's CPU pre-flight and on
the laptop).  The numerical pieces (contexts, operators, HERM, RK3) are exercised by the WSL CPU smoke of the real modules
(s8_stage2.py pool at S8_TEST_NSCALE 0.25), not here.
Checks: (1) the ladder rule (N = ceil(t_f s0 / (dx C)), dt = t_f / N, Courant <= C, the 20-step rule) on the paper's
viscous levels; (2) table(): calibration values that reproduce Table 6(b) give no flag, a 3 % change flags exactly the
affected rows; (3) t_f = min(8, 1/(d nu)) gives the paper's 8, 0.7, 0.14, 0.028 (d = 3); (4) errors(): the floor formula
and the 3 x floor verdict on synthetic states, incl. the STOP verdict."""
import json
import math
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import s8_stage2 as S  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("OK" if cond else "FAIL", name, info), flush=True)
    if not cond:
        FAILS.append(name)


class A:
    pass


def fake_calib(out, d, law, s0, dx, rl, rm):
    S.wjson(os.path.join(out, "calib", "calib_d%d_%s.json" % (d, law)),
            dict(s0=s0, dx=dx, dt_max=S.C_MAX * dx / s0, rho_lambda0_per_unit=rl, rho_mu_per_unit=rm, grid=[64], ic_ok=True))


def main():
    s0, dx = 1.0 + math.sqrt(5.0 / 3.0 * 100.25), 2 * math.pi / 64
    dtm = S.C_MAX * dx / s0
    # (3) t_f
    tfs = [S.t_final(3, m) for m in S.PAPER[("viscous", 3)]["mu"]]
    check("(3) t_f d=3 paper mu: %s" % ["%.4g" % t for t in tfs],
          abs(tfs[0] - 8) < 1e-12 and all(abs(a - b) < 2e-3 for a, b in zip(tfs[1:], (0.706, 0.141, 0.0282))))
    # (1) ladder
    for mu in S.PAPER[("viscous", 3)]["mu"]:
        rg = S.rungs(3, mu, s0, dx)
        ok = all(abs(r["dt"] * r["N"] - r["t_f"]) < 1e-12 * r["t_f"] and r["courant_actual"] <= r["courant"] + 1e-12
                 and (r["status"] == "run") == (r["N"] >= 20) for r in rg)
        check("(1) ladder d=3 mu %g: N %s kept %d" % (mu, [r["N"] for r in rg], sum(r["status"] == "run" for r in rg)),
              ok and len(rg) == 10)
    # (2) table
    tmp = tempfile.mkdtemp(prefix="s8t_")
    try:
        a = A()
        a.out = tmp
        rl3 = 10.0 / (dtm * 4.72)
        rm3 = 0.01 / (dtm * 2.36e-3)
        rl2 = 10.0 / (dtm * 7.08)
        rm2 = 0.01 / (dtm * 3.54e-3)
        rlc = 10.0 / (dtm * 4.71)
        fake_calib(tmp, 3, "R", s0, dx, rl3, rm3)
        fake_calib(tmp, 2, "R", s0, dx, rl2, rm2)
        fake_calib(tmp, 3, "C", s0, dx, rlc, None)
        S.table(a)
        r = S.rjson(os.path.join(tmp, "report", "coefficients.json"))
        worst = max(abs(x["rel_diff"]) for x in r["rows"])
        check("(2) paper-consistent calibration: no flag (worst rel diff %.2e)" % worst, not r["flags"] and worst < 1e-3)
        fake_calib(tmp, 2, "R", s0, dx, rl2, rm2 * 1.03)
        S.table(a)
        r = S.rjson(os.path.join(tmp, "report", "coefficients.json"))
        check("(2) rho(L_mu) d=2 +3 %%: exactly the 4 d=2 mu rows flagged (%d flags)" % len(r["flags"]),
              len(r["flags"]) == 4 and all("d=2" in f and " mu" in f for f in r["flags"]))
        check("(2) rungs.csv written, 80 rows", len(r["rungs"]) == 80 and os.path.isfile(os.path.join(tmp, "report",
                                                                                                        "rungs.csv")))
        # (4) errors
        rng = np.random.default_rng(0)
        R = 1.0 + rng.standard_normal((5, 8, 8, 5))
        e = 1e-9
        Rh = R + e * rng.standard_normal(R.shape)
        for leg, U in (("h2", R), ("h", Rh)):
            dd = S.tdir(tmp, "ref:%s" % leg)
            os.makedirs(dd, exist_ok=True)
            np.save(os.path.join(dd, "state_tf.npy"), U)
        fl = (8.0 / 7.0) * np.linalg.norm(Rh - R) / np.linalg.norm(R)
        for i, fac in zip(S.PILOT_RUNGS, (100.0, 2.0, 0.5)):
            dd = S.tdir(tmp, "herm:%d" % i)
            os.makedirs(dd, exist_ok=True)
            dU = rng.standard_normal(R.shape)
            np.save(os.path.join(dd, "state_tf.npy"), R + fac * fl * np.linalg.norm(R) * dU / np.linalg.norm(dU))
            S.wjson(os.path.join(dd, "end.json"), dict(status="ok"))
        S.errors(a)
        v = S.rjson(os.path.join(tmp, "report", "pilot_verdict.json"))
        check("(4) floor formula: %.4e vs %.4e" % (v["floor_l2"], fl), abs(v["floor_l2"] / fl - 1) < 1e-12)
        check("(4) err/floor %s, at_floor %s, all three False" % ([round(x["err_over_floor"], 3) for x in v["rows"]],
                                                                  [x["at_floor"] for x in v["rows"]]),
              [x["at_floor"] for x in v["rows"]] == [False, True, True] and not v["all_three_at_floor"])
        dd = S.tdir(tmp, "herm:0")
        np.save(os.path.join(dd, "state_tf.npy"), R)
        S.errors(a)
        v = S.rjson(os.path.join(tmp, "report", "pilot_verdict.json"))
        check("(4) all three at the floor -> STOP verdict", v["all_three_at_floor"] and v["verdict"].startswith("STOP"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILS: %s" % FAILS if FAILS else "all OK")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
