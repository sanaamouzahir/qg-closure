"""c3d_gaps.py -- the runs that are MISSING from the existing 3-D records (REUSE_PLAN.md section 3, Sanaa approval of
30 Oct): nothing that exists is regenerated.

  g7eval  gap 1: the pinned g7-port nets in the loop on the six 64^3 test cases (arms g7picard, g7newton), and plain g7
          Picard (arm base) on the hot bump and the slab (the only test cases nn12_job did not run).  EXACTLY the
          nn12_job evaluation path (nn12_job/code/nnj.py: case_of, scheme = rules g7 + warm start on, run_arm with its
          steps_log, S5R.cell = 1 cold run + `repeats` timed runs, error at T vs the case's RK3 h/4 reference), so the new
          rows sit beside nnj's base / nn2 rows cell for cell: the same rungs (nnj EVAL_M) and windows (nnj EVAL_CEND) on
          H1 / KHr / Q1a / TGVL; on HOT / SLABprm the cam.py LADDER rungs and the s5_run window.
          Output: OUT/json/cells/<arm>/<case>_M<tag>.json (the nnj layout; recost reads it as every S5 cell).
  rk3fam  gap 3: RK3 on the in-loop jobs' val family points (whole runs [0, T_end] of the point, the runs the g7port
          records cover), sub-steps M h_RK3 for M in RK3_FAM_M; each rung: 1 cold run + 1 timed run (device-synced);
          ledger = rk3.count_step per step; error at T_end against the point's own RK3 reference at h_RK3 / 4 (computed
          here once; its own error |h/4 - h/8| is NOT computed: stated in the row).  Output:
          OUT/json/rk3_family/<point>_M<tag>.json.
  (gap 2 = c3d.py select / measure on the scope set: the per-step Newton, Picard and Picard + NN2 measurement.)
    python -B c3d_gaps.py g7eval --out OUT --case C --arm base|g7picard|g7newton [--net DIR] [--repeats 2] [--Ms a,b]
    python -B c3d_gaps.py rk3fam --out OUT --point P [--repeats 1]
"""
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
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("S5_SOLVE_TOL", "1e-12")
import nnj as NJ  # noqa: E402  (imports s5_run -> e31ctx before jax: s5_run asserts jax is not imported yet)
import c3d as C  # noqa: E402

S5R = NJ.S5R
G7_ARMS = {"base": None, "g7picard": "picard", "g7newton": "newton"}
G7_WORDS = {"base": "three-step scheme, rules g7, no net (plain Picard)",
            "g7picard": "+ the pinned g7-port Picard-target net in the loop",
            "g7newton": "+ the pinned g7-port Newton-target net in the loop"}
SCOPE_M = {"HOT_64": [50, 100, 200, 400], "SLABprm_64": [2.5, 5, 10, 20]}        # cam.py LADDER (nnj has no HOT / SLAB eval)
RK3_FAM_M = (0.5, 1.0, 1.5, 2.0)
REF_FAM_M = 0.25                                                                 # the point's reference: RK3 at h_RK3 / 4


def say(msg):
    print("[c3d_gaps %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def rungs(case):
    return [float(m) for m in (NJ.EVAL_M.get(case) or SCOPE_M[case])]


def g7eval(a):
    if a.arm not in G7_ARMS:
        raise C.Refused("arm %s: %s" % (a.arm, sorted(G7_ARMS)))  # lesson-ok: L016 (sorted over the arm NAMES, strings)
    if a.arm == "base" and a.case not in SCOPE_M and not a.force:
        say("g7eval %s base: SKIP (nn12_job already has plain g7 Picard on this case; --force to rerun)" % a.case)
        return 0
    net, ninfo = None, None
    if G7_ARMS[a.arm]:
        net, ninfo = C.load_net(a.net, a.expect_sha)
        if ninfo["variant"] != G7_ARMS[a.arm]:
            raise C.Refused("arm %s needs a %s net; %s is %s" % (a.arm, G7_ARMS[a.arm], a.net, ninfo["variant"]))
    case = NJ.case_of(a.case, NJ.EVAL_CEND.get(a.case))
    cend = int(round(float(case.spec["cend"])))
    if case.ref_state(cend) is None:
        raise C.Refused("no reference at T = t0 + %d h_RK3 for %s" % (cend, a.case))
    err_all = case.err
    case.err = lambda c, u: err_all(c, u) if int(round(c)) == cend else None
    name = "g7_" + a.arm
    NJ.ARM_NETS[a.arm] = (None, name if net is not None else None)
    NJ.ARM_WORDS[a.arm] = G7_WORDS[a.arm]
    nets = {name: net} if net is not None else {}
    sname = "rhem3_c3d_" + a.arm
    S5R.RUNNERS[sname] = lambda c_, M_, obs=None: NJ.run_arm(c_, M_, a.arm, nets, obs=obs)
    rc = 0
    for M in ([float(x) for x in a.Ms.split(",")] if a.Ms else rungs(a.case)):
        final = os.path.join(a.out, "json", "cells", a.arm, "%s_M%s.json" % (a.case, NJ.tag(M)))
        if os.path.exists(final):
            continue
        t0 = time.time()
        try:
            row = S5R.cell(case, sname, M, int(a.repeats))
        except Exception as ex:                          # noqa: BLE001  (a failed cell is a recorded row)
            row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000],
                   "traceback": traceback.format_exc()[-5000:]}
            rc = 1
        row.update(case=a.case, arm=a.arm, arm_words=G7_WORDS[a.arm], M=M, net=ninfo, campaign=C.CAMPAIGN,
                   job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), device=C.device(),
                   solve_tol=os.environ.get("S5_SOLVE_TOL"), path="nn12_job/code/nnj.py run_arm + s5_run.cell")
        bad = str(row.get("status", "")).startswith("error")
        NJ.wjson(final.replace(".json", ".error.json") if bad else final, row)
        say("g7eval %s %s dt %.4g: %s, error at T %s, wall %s s, sub-step fallbacks %s (%.0f s)" % (
            a.case, a.arm, M * case.h, row.get("status"), row.get("err_T"), row.get("wall_s"), row.get("nsubfb"),
            time.time() - t0))
    return rc


def _rk3_run(prob, step, u0, hs, n, count=None):
    from integrators.baseline import rk3 as RK
    u = u0
    for _ in range(n):
        u = step(u, hs)
        if count is not None:
            RK.count_step(count, int(u0.size))
    return C._block(u)


def rk3fam(a):
    import jax
    import numpy as np
    from integrators.baseline import rk3 as RK
    from integrators.tools import ledger3d as LG
    from ml3d.g7 import data as D
    X = D.make_case(a.point, C.setup_root(a.out))                  # the point's context exactly as the g7port runs
    prob, u0, h = X["prob"], X["u0"], float(X["h_rk3"])
    T = float(X["plan"]["T_end"]) if a.T is None else float(a.T)
    d = os.path.join(a.out, "json", "rk3_family")
    if all(os.path.exists(os.path.join(d, "%s_M%s.json" % (a.point, NJ.tag(M)))) for M in RK3_FAM_M):
        say("rk3fam %s: SKIP (every rung done)" % a.point)
        return 0
    fz = getattr(prob, "_f", None) or (lambda u: prob.f(u, 0.0))
    step = RK.make_rk3(fz, jit=jax.jit)
    refp = os.path.join(d, "%s_reference.json" % a.point)
    refz = os.path.join(a.out, "work", "rk3_family_reference", "%s_T%s.npz" % (a.point, NJ.tag(T)))
    nref = max(1, int(math.ceil(T / (REF_FAM_M * h) - 1e-12)))
    if os.path.exists(refz):                              # resume: the reference is computed once per point
        with np.load(refz) as z:
            uref = prob.xp.asarray(z["u"])
            wref = float(z["wall_s"])
    else:
        t0 = time.perf_counter()
        uref = _rk3_run(prob, step, u0, T / nref, nref)
        wref = time.perf_counter() - t0
        os.makedirs(os.path.dirname(refz), exist_ok=True)
        tmp = refz + ".tmp.npz"
        np.savez(tmp, u=np.asarray(uref, dtype=np.float64), wall_s=wref)
        os.replace(tmp, refz)
    rc = 0
    for M in RK3_FAM_M:
        final = os.path.join(d, "%s_M%s.json" % (a.point, NJ.tag(M)))
        if os.path.exists(final):
            continue
        n = max(1, int(math.ceil(T / (M * h) - 1e-12)))
        hs = T / n
        led = LG.Ledger()
        try:
            t1 = time.perf_counter()
            u = _rk3_run(prob, step, u0, hs, n, count=led)
            cold = time.perf_counter() - t1
            walls = []
            for _ in range(int(a.repeats)):
                t1 = time.perf_counter()
                _rk3_run(prob, step, u0, hs, n)
                walls.append(time.perf_counter() - t1)
            ok = bool(np.all(np.isfinite(np.asarray(u))))
            w = sorted(walls)[len(walls) // 2] if walls else None
            row = dict(case=a.point, scheme="rk3", method="rk3_family", M=M, dt=hs, Nt=n, steps=n, T=T, h_rk3=h,
                       stable=ok, status="ok" if ok else "nonfinite", ledger=led.totals_by_key(),
                       ledger_by_comp=led.totals_by_comp(), f_count=led.totals_by_key().get("f"),
                       err_T=(float(prob.norm(u - uref)) if ok else None),
                       err_T_reference=dict(rule="RK3 at h_RK3/%g from the point's initial condition, %d steps" % (
                           1.0 / REF_FAM_M, nref), own_error="not computed (no h/8 run)", wall_s=wref),
                       wall_cold_s=cold, walls_s=walls, wall_s=w, compile_s=(max(0.0, cold - w) if w else None),
                       device=C.device(), job=os.environ.get("SLURM_JOB_ID"), campaign=C.CAMPAIGN,
                       fused_step="the step runs as ONE jitted kernel; its counted components x prices vs this wall")
        except Exception as ex:                          # noqa: BLE001
            row = dict(case=a.point, M=M, status="error:%s" % type(ex).__name__, error=str(ex)[:2000])
            rc = 1
        NJ.wjson(final.replace(".json", ".error.json") if str(row.get("status")).startswith("error") else final, row)
        say("rk3fam %s M %s dt %.4g: %s err_T %s wall %s s" % (a.point, M, row.get("dt", float("nan")), row.get("status"),
                                                              row.get("err_T"), row.get("wall_s")))
    NJ.wjson(refp, dict(point=a.point, T=T, n=nref, wall_s=wref))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("g7eval", "rk3fam"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", default=None)
    ap.add_argument("--point", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--Ms", default=None)
    ap.add_argument("--T", type=float, default=None, help=argparse.SUPPRESS)      # tests only: a short window
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    try:
        return g7eval(a) if a.cmd == "g7eval" else rk3fam(a)
    except C.Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
