"""rc_expected.py -- TO_LANE_2D_001 section 3: the code verifies the T^3 numbers before any run.  Reads
ref_2d_T3_expected_values.csv (the planning agent's file, copied unchanged into this folder; its sha256 recorded) and,
per case of the stage (grid x lambda), compares:
  K(T0, rho0)            RScalar.kf_of (the operator the solves use; rc_valid ties it to the RHS's flux to 1e-14) on a
                         uniform T0 = 10, rho0 = 1 field                                         vs K_T0      1e-12 rel
  law scaling            kf(2T, rho) / kf(T, rho) and kf(T, 2 rho) / kf(T, rho) at 3 random points   vs 8, 1/2    1e-12
  Pr, alpha, kappa_cv,   from the code's gamma, R (RScalar), nu (lk_phys.NU) and that K   vs Pr_T0, alpha_cp, alpha_cv,
  thermal time                                                                            thermal_time         1e-10 rel
  T at t0                min / max of T = p / rho in the start state (setup record)       stop if outside [9, 11]
  Pe_a                   setup smax_start x dx / alpha     vs Pe_a_at_S5p485 x smax / 5.485                 1e-8 rel
  explicit step          setup h_rk3 (0.9 x 2.51 / |lambda_max|)  vs h_rk3_4th_order_stencil   stop if ratio outside [0.5, 1.5]
  heat number            r_cv = dt K / (rho c_v) sum 1/dx^2 of each HERM rung   vs heat_r_cv_scaled          5 %
  acoustic CFL           of each HERM rung at the start state                                  stop if > 0.70
Writes RUN/checks/expected_check.json (or --out); exit 0 all ok, 2 a 'stop' check failed (no run may start).
ONE LAMBDA PER PROCESS (job 31120412, FROM_LANE_2D_014): make_ctx installs the law K = lambda T^3 / rho process-wide and
rc_patch's guard refuses a second lambda in the same process (correctly).  So --cases may name one lambda only (a second
one is refused here, exit 3, before any context is built); rc_job.expected starts one child per case with --out
RUN/checks/expected/<case>.json and --token, and merge() joins the parts into RUN/checks/expected_check.json with
verdict 'ok' | 'stop' | 'crash' (a child that did not exit 0 / 2 with its own fresh part is a CRASH, never a T^3 stop).
    <jax py> -B rc_chain.py entry rc_expected.py --run RUN --cases C [--out PART --token TOK]"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
CSV = os.path.join(HERE, "ref_2d_T3_expected_values.csv")
CSV_SHA = None          # filled by test_rc / the job from the file (recorded, not pinned: the planning agent owns it)


def rel(a, b):
    return abs(float(a) - float(b)) / max(abs(float(b)), 1e-300)


def table():
    rows = list(csv.DictReader(open(CSV)))
    out = {}
    for r in rows:
        out[(float(r["lam"]), int(r["grid"]), float(r["cfl_target"]))] = r
    return out


def check_case(lab, run, T, np, jnp, LC, LKC, PH, RP):
    c = LKC.case_of_label(lab)
    N, lam = c["N"], c["lam"]
    su = json.load(open(os.path.join(run, "cases", lab, "setup.json")))
    res = dict(case=lab, N=N, lam=lam, checks={}, stop=[])

    def ck(name, ok, stop=False, **info):
        res["checks"][name] = dict(ok=bool(ok), stop_rule=stop, **info)
        if stop and not ok:
            res["stop"].append(name)
    rows = {k[2]: v for k, v in T.items() if abs(k[0] - lam) < 1e-12 and k[1] == N}
    if not rows:
        lap = bool(os.environ.get("LK_CHAIN_TEST_GRIDS")) and not os.environ.get("SLURM_JOB_ID")
        ck("table_rows", False, not lap, why="no row for lambda %r grid %d%s" % (
            lam, N, " (laptop test grid: recorded, not a stop)" if lap else ""))
        res["ok"] = False
        return res
    r0 = rows[max(rows)]
    cx = LC.make_ctx(N, lam, flux="hllc")
    sc = cx.ops.sc
    sh = tuple(PH.shape_of(N))
    T0, R0 = RP.T0, RP.RHO0
    kf = sc.kf_of(jnp.full(sh, T0), jnp.full(sh, R0))
    K0 = float(kf[0][0, 0, 0])
    ck("K_T0", rel(K0, r0["K_T0"]) < 1e-12, code=K0, table=float(r0["K_T0"]))
    rng = np.random.default_rng(11)
    sc_ok, worst = True, 0.0
    for _ in range(3):
        t = float(rng.uniform(8.0, 12.0))
        rh = float(rng.uniform(0.5, 1.5))
        a = float(sc.kf_of(jnp.full(sh, t), jnp.full(sh, rh))[0][0, 0, 0])
        b = float(sc.kf_of(jnp.full(sh, 2 * t), jnp.full(sh, rh))[0][0, 0, 0])
        cc = float(sc.kf_of(jnp.full(sh, t), jnp.full(sh, 2 * rh))[0][0, 0, 0])
        worst = max(worst, rel(b / a, 8.0), rel(cc / a, 0.5))
    ck("law_scaling", worst < 1e-12, max_rel=worst)
    g, Rg, nu = float(sc.g), float(sc.R), float(PH.NU)
    cp, cv = g * Rg / (g - 1.0), Rg / (g - 1.0)
    vals = dict(Pr_T0=cp * R0 * nu / K0, alpha_cp=K0 / (R0 * cp), alpha_cv=K0 / (R0 * cv), thermal_time=R0 * cp / K0)
    for k, v in vals.items():
        ck(k, rel(v, r0[k]) < 1e-10, code=v, table=float(r0[k]))
    u = np.load(su["start"]["path"])
    rho = u[0]
    p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
    Tt = p / (rho * Rg)
    ck("T_at_t0", 9.0 <= float(Tt.min()) and float(Tt.max()) <= 11.0, True, T_min=float(Tt.min()),
       T_max=float(Tt.max()), rho_min=float(rho.min()), rho_max=float(rho.max()))
    smax = float(su["smax_start"])
    dx = 1.0 / N
    pe = smax * dx / vals["alpha_cp"]
    want = float(r0["Pe_a_at_S5p485"]) * smax / 5.485
    ck("Pe_a", rel(pe, want) < 1e-8, code=pe, table_scaled=want, smax=smax)
    h = float(su["h_rk3"])
    ratio = h / float(r0["h_rk3_4th_order_stencil"])
    ck("explicit_step", 0.5 <= ratio <= 1.5, True, h_rk3=h, table=float(r0["h_rk3_4th_order_stencil"]), ratio=ratio)
    Tw = float(su["window_rule"]["T_window"])
    rung = []
    for (n, dt, acfl) in RP.herm_rungs(Tw, float(su["acfl_per_dt"])):
        cfl_t = min(rows, key=lambda x: abs(x - acfl))
        rcv = dt * vals["alpha_cv"] * RP.sigma_inv_dx2(N)
        want = float(rows[cfl_t]["heat_r_cv_scaled"])
        rung.append(dict(N=n, dt=dt, acoustic_cfl=acfl, heat_r_cv=rcv, table=want, rel=rel(rcv, want),
                         table_N=int(rows[cfl_t]["N"])))
    ck("heat_number", all(x["rel"] < 0.05 for x in rung), rungs=rung)
    ck("acoustic_cfl", all(x["acoustic_cfl"] <= RP.CFL_CAP for x in rung), True,
       max_cfl=max(x["acoustic_cfl"] for x in rung))
    res["ok"] = all(v["ok"] for v in res["checks"].values())
    return res


EXIT_TWO_LAMBDAS = 3


def lam_of_label(lab):
    """the lambda of a case label, from rc_phys' own label table (no jax, no context)"""
    import rc_phys as RP
    for N in RP.GRIDS + tuple(int(x) for x in os.environ.get("LK_CHAIN_TEST_GRIDS", "").split(",") if x):
        for lam in RP.LAMS:
            if RP.label(N, lam) == lab:
                return float(lam)
    raise KeyError("rc_expected: %s is not a radiative case label" % lab)


def merge(run, parts, token=None):
    """parts = [(case, child rc, part json path)] -> RUN/checks/expected_check.json.  A case is a CRASH when its child rc
    is not 0 / 2, or its part is missing, unreadable, from another attempt (token) or not about that case.  Returns
    (record, verdict) with verdict 'crash' (any crash), else 'stop' (any stop rule failed), else 'ok'."""
    sha = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
    out = dict(csv=CSV, csv_sha256=sha, cases={}, rule=__doc__.split("\n")[0], one_lambda_per_process=True,
               children={}, crashed={})
    for lab, rc, p in parts:
        r = None
        try:
            with open(p) as fh:
                r = json.load(fh)
        except (OSError, ValueError) as ex:
            why = "part %s unreadable (%s)" % (p, type(ex).__name__)
        else:
            why = None
            if token is not None and r.get("token") != token:
                why = "part %s is from another attempt (token %r != %r)" % (p, r.get("token"), token)
            elif lab not in (r.get("cases") or {}):
                why = "part %s does not hold case %s" % (p, lab)
        if rc not in (0, 2):
            why = "child rc %s%s" % (rc, "; " + why if why else "")
        out["children"][lab] = dict(rc=rc, part=p, crashed=why is not None)
        if why is not None:
            out["crashed"][lab] = why
            continue
        out["cases"][lab] = r["cases"][lab]
    stops = {k: v["stop"] for k, v in out["cases"].items() if v["stop"]}
    verdict = "crash" if out["crashed"] else ("stop" if stops else "ok")
    out.update(ok=(verdict == "ok" and all(v.get("ok") for v in out["cases"].values())), stops=stops, stop=bool(stops),
               verdict=verdict)
    os.makedirs(os.path.join(run, "checks"), exist_ok=True)
    p = os.path.join(run, "checks", "expected_check.json")
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    os.replace(t, p)
    return out, verdict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", default=None, help="the json written (default RUN/checks/expected_check.json)")
    ap.add_argument("--token", default=None, help="recorded in the json (rc_job.expected: this attempt's id)")
    a = ap.parse_args(argv)
    labs = [x for x in a.cases.split(",") if x]
    lams = sorted(set(lam_of_label(x) for x in labs))
    if len(lams) > 1:
        print("rc_expected: REFUSED: cases %s span lambdas %s; the law install is process-wide and rc_patch refuses a "
              "second lambda (one child per lambda: rc_job.expected)" % (labs, lams), flush=True)
        return EXIT_TWO_LAMBDAS
    import numpy as np
    import lk_ctx as LC
    import lk_chain as LKC
    import lk_phys as PH
    import rc_phys as RP
    LC.enable_x64()
    import jax.numpy as jnp
    T = table()
    sha = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
    out = dict(csv=CSV, csv_sha256=sha, cases={}, rule=__doc__.split("\n")[0], token=a.token, pid=os.getpid(),
               lam=(lams[0] if lams else None))
    for lab in labs:
        out["cases"][lab] = check_case(lab, a.run, T, np, jnp, LC, LKC, PH, RP)
    stops = {k: v["stop"] for k, v in out["cases"].items() if v["stop"]}
    out.update(ok=all(v.get("ok") for v in out["cases"].values()), stops=stops, stop=bool(stops))
    dst = a.out or os.path.join(a.run, "checks", "expected_check.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("rc_expected: %d cases, all ok %s, stops %s" % (len(out["cases"]), out["ok"], stops), flush=True)
    return 2 if stops else 0


if __name__ == "__main__":
    sys.exit(main())
