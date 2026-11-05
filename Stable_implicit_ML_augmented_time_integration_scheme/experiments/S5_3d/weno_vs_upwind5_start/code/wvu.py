"""wvu.py -- start region, WENO5-Z f vs upwind-5 f, from the same start state u0 (Sanaa 5 Nov: "WENO is known to destroy
the order"; experiments/S5_3d/order_loss/AUDIT_PIPELINE.md finding 1).  Record only: nothing is priced, no scheme of ours.

The start states u0 of Kelvin-Helmholtz, Taylor-Green and the two heaters are lane states saved from a WENO5-Z run (the
stock context asserts f_WENO5Z(u0) = the stored lane f to 1e-12, E6 e6_worker.Ctx).  Every S5 run integrates the
upwind-5 f (E17 LinState, linear weights d = 1/10, 6/10, 3/10).  This job measures, over the first 100 h_RK3:

  run   --case C --recon UPWIND5|WENO5Z   RK3 at h_RK3 from u0 for 100 steps with that f; saves u(c), f(u(c)) for
                                          c = 0..100 (scratch); the RK3 one-step local error at every c = 0..99:
                                          |RK3_h(u(c)) - (RK3_{h/8})^8 (u(c))|; the error of u(c) against the stored
                                          RK3 h/4 reference of the SAME f where a file exists (consistency)
  cross --case C --recon R                (after both runs of the case) f_R on the OTHER trajectory's states:
                                          |f_R(u) - f_other(u)| / |f_other(u)| (same state, two operators); for
                                          R = WENO5Z also the trajectory gaps |u_W(c) - u_U(c)| / |u_U(c)| and
                                          |f_W(u_W(c)) - f_U(u_U(c))| / |f_U(u_U(c))|
  report                                  OUT/md/WVU.md (tables by c, consistency checks)

The UPWIND5 context is the S5 production prelude (s5 code/e31ctx.context, unchanged).  The WENO5Z context is the same
prelude with the E31 runner's own WENO5-Z arm (RUN recon WENO5Z -> k_comp.weno5z_switch -> the stock lane State); the
runner restricts that arm to WENO_CASES, so the case is added to that tuple IN MEMORY for this process only (Taylor-Green
64^3 and the strong heater are not in it); the live stencil is asserted WENO5Z (eps 1e-30) and f(u0) = stored lane f.
Norms: rel l2 over all 5 N^3 entries (= ft3d.rel_l2), per field, and the scheme norm S6.Norm(ref) for the local error.
Exit 0 ok, 1 failed.  One case and one reconstruction per process."""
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
for _d in (SI, os.path.join(S5, "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

CASES = ("KHr_64", "TGVL_64", "H1_64", "Q1a_64")
RECONS = ("UPWIND5", "WENO5Z")
NC = int(os.environ.get("WVU_NC", "100"))          # window: c = 0..NC (units of h_RK3)
SUB = 8                                            # local-error reference: 8 RK3 steps at h / 8
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")
STORED_REF_C = (1, 10, 50, 99, 100)                # consistency points against the stored h/4 file of the same f
RUNNER = "e31_run_x4r2_v3"


def say(msg):
    print("[wvu %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, p)


def done(p):
    try:
        return bool(json.load(open(p)).get("complete"))
    except (OSError, ValueError):
        return False


def other(recon):
    return RECONS[1 - RECONS.index(recon)]


def sdir(scr, case, recon):
    return os.path.join(scr, case, recon)


def rel(a, b):
    """|a - b| / |b| over every entry, and per field (numpy arrays (5, N, N, N))"""
    import numpy as np
    d = a - b
    nb = float(np.linalg.norm(b))
    out = {"all": float(np.linalg.norm(d)) / nb if nb > 0 else float("nan")}
    for i, k in enumerate(FIELDS):
        ni = float(np.linalg.norm(b[i]))
        out[k] = float(np.linalg.norm(d[i])) / ni if ni > 0 else None
    return out


# ------------------------------------------------------------------------------------------------ contexts
def context(case, recon):
    """(R31, cx).  UPWIND5: s5 e31ctx.context (the production prelude).  WENO5Z: the same statements with the runner's
    WENO5-Z arm (make_ctx31's own branch), the case added to WENO_CASES in memory"""
    import e31ctx as ID
    if recon == "UPWIND5":
        R31, cx = ID.context(RUNNER, case)
        assert cx.recon_info["flag"]["class"] == "UPWIND5", cx.recon_info["flag"]
        return R31, cx
    if ID.E31C not in sys.path:
        sys.path.insert(0, ID.E31C)
    import importlib
    R31 = importlib.import_module(RUNNER)
    R31.REFMODE["legacy"] = False
    R31.RUN["recon"] = "WENO5Z"
    added = case not in R31.WENO_CASES
    if added:
        R31.WENO_CASES = tuple(R31.WENO_CASES) + (case,)      # this process only; the runner's file is unchanged
    d0 = R31.setup_process(case)
    assert d0 is not None, "no GPU visible to JAX"
    cx = R31.make_ctx31(case)                                 # weno5z_switch; recon_info_wz: live WENO5Z, eps 1e-30,
    R31.forbid_rk3(cx)                                        # limiters on, f(u0) = stored lane f (<= 1e-12)
    cx.recon_info["weno_cases_added_in_memory"] = added
    assert cx.recon_info["flag"]["class"] == "WENO5Z", cx.recon_info["flag"]
    return R31, cx


# ------------------------------------------------------------------------------------------------ run
def run(a):
    out_p = os.path.join(a.out, "json", "run__%s__%s.json" % (a.case, a.recon))
    if done(out_p):
        say("run %s %s: done" % (a.case, a.recon))
        return 0
    R31, cx = context(a.case, a.recon)
    import numpy as np
    import jax
    from integrators.baseline import rk3 as RK
    f = cx.ops._f                                             # = Prob3D._f, the f every S5 scheme integrates
    step = RK.make_rk3(f, jit=jax.jit)                        # = s5_run.run_rk3's step
    fj = jax.jit(f)
    Norm = R31.Z.S6.Norm
    u0, t0, h = cx.S.u, float(cx.S.t), float(cx.S.h_rk3)
    assert u0.dtype == jax.numpy.float64
    d = sdir(a.scratch, a.case, a.recon)
    os.makedirs(d, exist_ok=True)
    rec = {"case": a.case, "recon": a.recon, "recon_info": cx.recon_info, "t0": t0, "h_rk3": h, "NC": NC, "sub": SUB,
           "u0_sha": __import__("hashlib").sha256(np.asarray(u0).tobytes()).hexdigest(), "job": os.environ.get(
               "SLURM_JOB_ID"), "device": jax.devices()[0].device_kind, "f": "cx.ops._f (Prob3D._f)",
           "stepper": "integrators/baseline/rk3.make_rk3 (SSP-RK3, = s5_run.run_rk3)", "rows": []}
    t1 = time.perf_counter()
    u = u0
    for c in range(NC + 1):
        fu = jax.block_until_ready(fj(u))
        ua = np.asarray(u)
        np.save(os.path.join(d, "u_%04d.npy" % c), ua)
        np.save(os.path.join(d, "f_%04d.npy" % c), np.asarray(fu))
        row = {"c": c, "t": t0 + c * h, "norm_u": float(np.linalg.norm(ua)), "norm_f": float(np.linalg.norm(np.asarray(fu))),
               "finite": bool(np.all(np.isfinite(ua)))}
        if c in STORED_REF_C:                                 # consistency: own-f stored reference (None = no file)
            try:
                uref = R31.load_ref(a.case, c, u.shape)
            except Exception as ex:                           # noqa: BLE001
                uref, row["stored_ref_error"] = None, "%s: %s" % (type(ex).__name__, ex)
            if uref is not None:
                row["vs_stored_h4_ref"] = rel(ua, np.asarray(uref))
                row["vs_stored_h4_ref_scheme_norm"] = float(Norm(uref)(u - uref))
                row["stored_ref_path"] = R31.ref_path(a.case, c)
        if c < NC:
            u1 = step(u, h)
            v = u
            for _ in range(SUB):
                v = step(v, h / SUB)
            u1, v = jax.block_until_ready(u1), jax.block_until_ready(v)
            row["local_err"] = rel(np.asarray(u1), np.asarray(v))
            row["local_err_scheme_norm"] = float(Norm(v)(u1 - v))
            u = u1
        rec["rows"].append(row)
        if c % 10 == 0:
            say("%s %s c %d: local err %s" % (a.case, a.recon, c, (row.get("local_err") or {}).get("all")))
        if not row["finite"]:
            rec["status"] = "nonfinite at c %d" % c
            break
    rec["wall_s"] = time.perf_counter() - t1
    rec.setdefault("status", "ok")
    rec["complete"] = rec["status"] == "ok"
    wjson(out_p, rec)
    say("run %s %s: %s, %.0f s" % (a.case, a.recon, rec["status"], rec["wall_s"]))
    return 0 if rec["complete"] else 1


# ------------------------------------------------------------------------------------------------ cross
def cross(a):
    out_p = os.path.join(a.out, "json", "cross__%s__%s.json" % (a.case, a.recon))
    if done(out_p):
        say("cross %s %s: done" % (a.case, a.recon))
        return 0
    for r in RECONS:
        if not done(os.path.join(a.out, "json", "run__%s__%s.json" % (a.case, r))):
            raise RuntimeError("cross %s: run %s not complete" % (a.case, r))
    R31, cx = context(a.case, a.recon)
    import numpy as np
    import jax
    fj = jax.jit(cx.ops._f)
    do, dm = sdir(a.scratch, a.case, other(a.recon)), sdir(a.scratch, a.case, a.recon)
    rec = {"case": a.case, "recon": a.recon, "other": other(a.recon), "job": os.environ.get("SLURM_JOB_ID"), "rows": []}
    for c in range(NC + 1):
        uo = np.load(os.path.join(do, "u_%04d.npy" % c))
        fo = np.load(os.path.join(do, "f_%04d.npy" % c))
        fm = np.asarray(jax.block_until_ready(fj(jax.numpy.asarray(uo))))
        row = {"c": c, "f_this_minus_f_other_on_other_traj": rel(fm, fo)}
        if a.recon == "WENO5Z":                              # trajectory gaps (W = this, U = other)
            uw = np.load(os.path.join(dm, "u_%04d.npy" % c))
            fw = np.load(os.path.join(dm, "f_%04d.npy" % c))
            row["u_W_minus_u_U"] = rel(uw, uo)
            row["fW_uW_minus_fU_uU"] = rel(fw, fo)
        rec["rows"].append(row)
    rec["status"], rec["complete"] = "ok", True
    wjson(out_p, rec)
    say("cross %s %s: ok" % (a.case, a.recon))
    return 0


# ------------------------------------------------------------------------------------------------ report
STORED_FLIN = {"KHr_64": 0.08771935442946292, "TGVL_64": 0.03578335158615199, "H1_64": 0.1750711931669611,
               "Q1a_64": 0.17371416146066054}     # E31 REF__<case>.json recon_info.f_lin_vs_stored_WZ_f_rel_l2
AUDIT_RK3_C1 = {"KHr_64": 8.34e-9, "TGVL_64": 4.79e-9}   # AUDIT_PIPELINE.md: 1 RK3 step at h from t0, scheme norm
SHOW_C = (0, 1, 2, 3, 5, 10, 20, 30, 50, 75, 99, 100)


def report(a):
    J = os.path.join(a.out, "json")

    def ld(n):
        p = os.path.join(J, n)
        return json.load(open(p)) if os.path.exists(p) else None
    g = lambda x: "-" if x is None else ("%.3g" % x if isinstance(x, float) and math.isfinite(x) else str(x))  # noqa
    L = ["# Start region: WENO5-Z f vs upwind-5 f from the same u0, RK3 at h_RK3, c = 0..%d" % NC, "",
         "Errors: relative l2 over all 5 N^3 entries unless 'scheme norm'.  c = (t - t0) / h_RK3.", ""]
    checks = []
    for case in CASES:
        ru, rw = ld("run__%s__UPWIND5.json" % case), ld("run__%s__WENO5Z.json" % case)
        cu, cw = ld("cross__%s__UPWIND5.json" % case), ld("cross__%s__WENO5Z.json" % case)
        L += ["## %s" % case, ""]
        if not (ru and rw and cu and cw and ru.get("complete") and rw.get("complete") and cu.get("complete")
                and cw.get("complete")):
            L += ["INCOMPLETE: run U %s, run W %s, cross U %s, cross W %s" % tuple(
                (x or {}).get("status") for x in (ru, rw, cu, cw)), ""]
            checks.append((case, "complete", False, "missing stage"))
            continue
        L += ["h_RK3 %.6g, t0 %.12g, u0 sha equal in both runs: %s" % (ru["h_rk3"], ru["t0"], ru["u0_sha"] == rw["u0_sha"]), "",
              "| c | u_W - u_U | f_W(u_W) - f_U(u_U) | f_W(u_U) - f_U(u_U) | f_U(u_W) - f_W(u_W) | RK3 local err U "
              "(rel l2 / scheme) | RK3 local err W (rel l2 / scheme) |", "|---|---|---|---|---|---|---|"]
        RU = {r["c"]: r for r in ru["rows"]}
        RW = {r["c"]: r for r in rw["rows"]}
        CU = {r["c"]: r for r in cu["rows"]}
        CW = {r["c"]: r for r in cw["rows"]}
        for c in SHOW_C:
            if c > NC:
                continue
            w, u_, xu, xw = RW.get(c, {}), RU.get(c, {}), CU.get(c, {}), CW.get(c, {})
            L.append("| %d | %s | %s | %s | %s | %s / %s | %s / %s |" % (
                c, g((xw.get("u_W_minus_u_U") or {}).get("all")), g((xw.get("fW_uW_minus_fU_uU") or {}).get("all")),
                g((xw.get("f_this_minus_f_other_on_other_traj") or {}).get("all")),
                g((xu.get("f_this_minus_f_other_on_other_traj") or {}).get("all")),
                g((u_.get("local_err") or {}).get("all")), g(u_.get("local_err_scheme_norm")),
                g((w.get("local_err") or {}).get("all")), g(w.get("local_err_scheme_norm"))))
        L += ["", "Per field at c = 0 and c = %d, f_W(u_U) - f_U(u_U): %s | %s" % (NC, json.dumps(
            CW[0]["f_this_minus_f_other_on_other_traj"]), json.dumps(CW[NC]["f_this_minus_f_other_on_other_traj"])),
              "Per field u_W - u_U at c = %d: %s" % (NC, json.dumps(CW[NC]["u_W_minus_u_U"])), ""]
        for nm, R in (("U", RU), ("W", RW)):
            for c in STORED_REF_C:
                r = R.get(c, {})
                if "vs_stored_h4_ref" in r:
                    L.append("- consistency %s: u(c = %d) at h vs the stored h/4 reference of the same f: %s (scheme %s), %s"
                             % (nm, c, g(r["vs_stored_h4_ref"]["all"]), g(r["vs_stored_h4_ref_scheme_norm"]),
                                r.get("stored_ref_path")))
        # checks (STOP-type): identity at c 0; stored f mismatch reproduced; stored-f of the WENO context
        d0 = CW[0]["u_W_minus_u_U"]["all"]
        checks.append((case, "u_W(0) == u_U(0)", d0 == 0.0, g(d0)))
        x0 = CW[0]["f_this_minus_f_other_on_other_traj"]["all"]
        # stored value = |f_U(u0) - f_W(u0)| / |f_W(u0)|; ours (cross W at c 0) = |f_W - f_U| / |f_U|: compare the
        # stored one with cross U at c 0 (= |f_U(u_W(0)) - f_W(u_W(0))| / |f_W|, the same quantity)
        xu0 = CU[0]["f_this_minus_f_other_on_other_traj"]["all"]
        sf = STORED_FLIN[case]
        live = (ru.get("recon_info") or {}).get("f_lin_vs_stored_WZ_f_rel_l2")
        checks.append((case, "f mismatch at u0 reproduces the stored E31 value and this job's UPWIND5 context check",
                       abs(xu0 / sf - 1.0) < 1e-6 and live is not None and abs(xu0 / live - 1.0) < 1e-6,
                       "%s vs stored %s, live %s (other normalisation %s)" % (g(xu0), g(sf), g(live), g(x0))))
        fr = (rw.get("recon_info") or {}).get("f_vs_stored_f_C_lane")
        checks.append((case, "WENO context f(u0) = stored lane f (u0 is a WENO5-Z state)", fr is not None and fr <= 1e-12,
                       g(fr)))
        if case in AUDIT_RK3_C1:
            e = RU[0].get("local_err_scheme_norm")
            checks.append((case, "U local err at c 0 ~ the audit's 1-step RK3 error (factor 1.5)",
                           e is not None and 1 / 1.5 < e / AUDIT_RK3_C1[case] < 1.5, "%s vs %s (ref h/8 here, h/4 there)"
                           % (g(e), g(AUDIT_RK3_C1[case]))))
        L.append("")
    L += ["## Consistency checks", "", "| case | check | pass | value |", "|---|---|---|---|"]
    L += ["| %s | %s | %s | %s |" % c for c in checks]
    ok = all(c[2] for c in checks)
    L += ["", "ALL CHECKS PASS" if ok else "STOP: a consistency check failed -- reconcile before reading the tables"]
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    with open(os.path.join(a.out, "md", "WVU.md"), "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    say("report written (%s)" % ("checks pass" if ok else "CHECK FAILED"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "cross", "report"))
    ap.add_argument("--case", choices=CASES)
    ap.add_argument("--recon", choices=RECONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "report":
            return report(a)
        if not (a.case and a.recon and a.scratch):
            raise SystemExit("run / cross need --case, --recon, --scratch")
        return run(a) if a.cmd == "run" else cross(a)
    except Exception:                                        # noqa: BLE001
        traceback.print_exc()
        if a.cmd != "report":
            wjson(os.path.join(a.out, "json", "%s__%s__%s.failed.json" % (a.cmd, a.case, a.recon)),
                  {"cmd": a.cmd, "case": a.case, "recon": a.recon, "traceback": traceback.format_exc()[-4000:]})
        return 1


if __name__ == "__main__":
    sys.exit(main())
