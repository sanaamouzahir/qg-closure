"""GPU checks of the three-step scheme (integrators/scheme/rhem3.py) on the 3-D JAX-Fluids stack (one L40S, float64,
deterministic XLA).  Run by rhem3_3d.slurm; one python process per run.

    python rhem3_3d.py preflight
    python rhem3_3d.py run --case C --M M --nint K --out DIR [--opts k=v,k=v]
    python rhem3_3d.py prices --case C --M M --out ROOT
What a run checks (no reference comparison exists for a new scheme; these are the self-consistency gates):
  * the march completes (status ok / ok_halved recorded), every saved state finite and admissible, acoustic CFL in the
    envelope (else not run);
  * per step: passes, measured rates, predicted rho, modes, stop kind, e_est, e_bound, guard decision, Newton fallbacks,
    shifted solves real / complex with their V-cycles (prob.solves), the ledger diff of the step;
  * L008-style cross-check: ledger totals == scheme counters (f, jv, L_apply, solve_r, solve_c, L forms), one real and
    one complex solve per E^-1 action;
  * compile time apart from wall: the same march is run twice in the process (cold: compiles every primitive and kernel;
    warm: timed), compile_s = wall_cold - wall_warm, and the rhem3 kernels' traces must not grow in the warm run.
"""
import argparse
import json
import math
import os
import sys
import time

DETFLAG = "--xla_gpu_deterministic_ops=true"
assert "jax" not in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

GPU_DIR = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(GPU_DIR))
ROOT = os.path.dirname(PKG)
sys.path.insert(0, GPU_DIR)
import identity_3d as ID  # noqa: E402  (context(), REF_SHA, check_ref_files, jsonable, Out, pkg_files; jax-free import)


def preflight():
    ID.check_ref_files()
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from integrators.scheme import rhem3, march3  # noqa: F401
    from integrators.tools import ledger3d, prices3d  # noqa: F401
    assert "jax" not in sys.modules, "a module imported jax at import time"
    print("== preflight ok: rhem3 / march3 / ledger3d / prices3d import jax-free; poles g1 %.9f g2 %s"
          % (rhem3.G1, rhem3.G2))
    return 0


def parse_kv(s):
    out = {}
    for kv in [x for x in (s or "").split(",") if x]:
        k, v = kv.split("=", 1)
        if v in ("True", "False"):
            v = v == "True"
        else:
            try:
                v = float(v) if any(c in v for c in ".e") else int(v)
            except ValueError:
                pass
        out[k] = v
    return out


def _march(cx, prob, case, M, nint, opts, out=None):
    from integrators.scheme import rhem3 as R3, march3 as M3
    from integrators.rhs import jaxfluids_heat as JH
    import numpy as np
    h, u0, t0 = cx.S.h_rk3, cx.S.u, cx.S.t
    dt = M * h
    t_end = t0 + max(3, nint) * M * h
    rule = "ramp4" if case.startswith("HOT") else "half2"
    sch = R3.RHEM3(prob, **opts)
    steps = []

    def on_step(S, rec, u_prev):
        rec["solves_summary"] = JH.summarize_solves(prob.take())
        u = S["u"]
        a = np.asarray(u)
        rec["finite"] = bool(np.all(np.isfinite(a)))
        rec["admissible"] = bool(prob.admissible(u))
        if out is not None:
            out.state(u)
        steps.append(rec)

    t1 = time.perf_counter()
    res = M3.march(sch, u0, t0, dt, t_end, start=opts.get("start", rule), on_start=lambda S, r: prob.take(),
                   on_step=on_step, on_fail=lambda ex, info: prob.take())
    wall = time.perf_counter() - t1
    return sch, res, steps, wall


def run(a):
    R31, cx = ID.context("e31_run_x4r2_v3", a.case)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from integrators.rhs import jaxfluids_heat as JH
    M = ID.parse_M(a.M)
    h, u0 = cx.S.h_rk3, cx.S.u
    smax = R31.make_smax(cx)
    acfl0 = JH.acoustic_cfl(smax, u0, M * h, cx.ops.sc.dx)
    out = ID.Out(a.out)
    if acfl0 > JH.ACFL_MAX:
        res = {"status": "not_run:outside_envelope_acoustic_cfl", "acoustic_cfl_u0": acfl0}
        out.write("records.json", res)
        return res
    prob = JH.Prob3D(cx, JH.norm_weights(R31.Z, u0))
    opts = parse_kv(a.opts)
    sch_c, res_c, steps_c, wall_c = _march(cx, prob, a.case, M, a.nint, opts)          # cold: compiles
    tr_cold = dict(sch_c.retrace.traces)
    sch, res, steps, wall = _march(cx, prob, a.case, M, a.nint, opts, out=out)        # warm: the timed run
    tot = sch.led.totals_by_key()
    c = sch.cnt.d
    xcheck = {"f": (tot.get("f", 0), c["n_f"]), "jv": (tot.get("jv", 0), c["n_J"] - c["n_H"]),
              "hv": (tot.get("hv", 0), c["n_H"]), "L_apply": (tot.get("L_apply", 0), c["n_L"]),
              "solve_r": (tot.get("solve_r", 0), c["n_S_real"]), "solve_c": (tot.get("solve_c", 0), c["n_S_cplx"]),
              "L_form[3d]": (tot.get("L_form[3d]", 0), c["n_Lform"])}
    xok = all(x == y for x, y in xcheck.values())
    three = [r for r in steps if r.get("kind") == "three_step"]
    summary = {
        "status": res["status"], "halvings": res["halvings"], "acoustic_cfl_u0": acfl0, "M": M, "dt": M * h,
        "n_three_step": len(three), "all_finite": all(r.get("finite") for r in steps),
        "all_admissible": all(r.get("admissible") for r in steps),
        "passes_per_step": [r.get("npass") for r in three], "modes": [r.get("modes") for r in three],
        "rho_pred": [r.get("rho") for r in three], "rates": [r.get("rates") for r in three],
        "e_est": [r.get("e_est") for r in three], "e_bound": [r.get("e_bound") for r in three],
        "ledger_vs_counters": {k: list(v) for k, v in xcheck.items()}, "ledger_vs_counters_ok": xok,
        "one_real_one_complex_per_action": c["n_S_real"] == c["n_S_cplx"],
        "wall_cold_s": wall_c, "wall_warm_s": wall, "compile_s_estimate": wall_c - wall,
        "kernel_traces_cold": tr_cold, "kernel_traces_after_warm": dict(sch.retrace.traces),
        "retrace_in_warm_run": {k: v for k, v in sch.retrace.traces.items() if v > tr_cold.get(k, 0)},
        "ledger_totals": tot, "hess_mode": prob.hess_mode,
        "same_as_cold_run": bool(len(res_c["records"]) == len(res["records"]))}
    out.write("records.json", {"summary": summary, "records": res["records"]})
    print("== %s x%s: %s, %d three-step steps, passes %s, ledger==counters %s, compile ~%.1f s, warm wall %.1f s, "
          "retraces %s" % (a.case, a.M, summary["status"], len(three), summary["passes_per_step"], xok,
                           summary["compile_s_estimate"], wall, summary["retrace_in_warm_run"]))
    return summary


def prices(a):
    R31, cx = ID.context("e31_run_x4r2_v3", a.case)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from integrators.rhs import jaxfluids_heat as JH
    from integrators.tools import prices3d as PR
    M = ID.parse_M(a.M)
    u0 = cx.S.u
    prob = JH.Prob3D(cx, JH.norm_weights(R31.Z, u0))
    extra = {}
    try:                                                 # ml3d's net / feature price hook, when present
        from ml3d import nnprice
        extra = nnprice.price_callables(prob, u0) or {}
    except Exception as ex:                              # noqa: BLE001
        print("== no ml3d price hook (%s: %s)" % (type(ex).__name__, str(ex)[:200]))
    N = int(u0.shape[-1])
    path, pr = PR.build_price_table(prob, u0, M * cx.S.h_rk3, a.case, N, a.out, extra=extra,
                                    note="state = case u0 (the plan's mid-window reference state: a later decision)")
    print("== price table %s: %s" % (path, ", ".join("%s %.3g ms" % (k, 1e3 * v) for k, v in sorted(pr.items())
                                                   if not k.startswith("_"))))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("preflight")
    r = sp.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--M", default="1")
    r.add_argument("--nint", type=int, default=3)
    r.add_argument("--opts", default="")
    r.add_argument("--out", required=True)
    p = sp.add_parser("prices")
    p.add_argument("--case", required=True)
    p.add_argument("--M", default="1")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "preflight":
        sys.exit(preflight())
    ID.check_ref_files()
    if a.cmd == "prices":
        sys.exit(prices(a))
    try:
        s = run(a)
        ok = s.get("status", "").startswith("ok") or s.get("status", "").startswith("not_run")
        sys.exit(0 if ok and s.get("ledger_vs_counters_ok", True) and s.get("all_finite", True) else 1)
    except Exception:                                    # noqa: BLE001
        import traceback
        traceback.print_exc()
        sys.exit(2)


if __name__ == "__main__":
    main()
