"""bn_probe.py -- stage 0 of the night campaign: the timing + correctness gate of the fused real + complex solve
(integrators/rhs/pair_solve.py, rhem3 option einv_pair; R2 item FU).  On each case's start state u0 (window-400 case),
for dt = 5 h_RK3 and 20 h_RK3, with L = the exact heat Jacobian at u0 and v = f(u0) (a real right side of the scheme's
kind): the real shifted solve, the complex shifted solve and the fused pair, each at tol = S5_SOLVE_TOL (cold), timed
REPEATS times after one warm-up (device-synchronised walls), per-iteration wall = wall / iterations.
  rho = median pair per-iteration wall / median complex per-iteration wall      (the pair's price in complex iterations)
  gate PASS iff, for every (case, dt): rho <= RHO_MAX, the fused solutions equal the separate ones to <= DIFF_MAX
  (relative l2 of the energy row, both systems) at u0 AND at a second state u2 = u0 + 5 h f(u0) through the same cached
  kernels (whose separate solution differs from u0's by > 100 DIFF_MAX), mode 'vmap', every true residual <= 10 tol,
  the pair's iterations <= max(separate) + 1
Writes OUT/json/<campaign>/pair_probe.json (complete, gate, rho per case = the max over its dt, every measurement).
The price of gmres_it_pair in the report = rho(case) x price(gmres_it_c) of the case's L40S table (job 27564772).
    <jax python> -B bn_probe.py --out OUT
Exit 0 = probe ran (PASS or FAIL recorded); 1 = the probe itself failed (recorded as FAIL)."""
import argparse
import os
import statistics
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
HFA_CODE = os.path.join(S5, "halves_fullT_vs_ark3", "code")
if HFA_CODE not in sys.path:
    sys.path.insert(0, HFA_CODE)
import hfa as H  # noqa: E402

RHO_MAX = 1.3          # R2: go only if a pair iteration costs <= 1.3 complex iterations
DIFF_MAX = 1e-8
REPEATS = 5
DT_MULTS = (5.0, 20.0)
CASES = ("KHr_64", "TGVL_64")


def probe_path(out):
    return os.path.join(out, "json", H.CAMPAIGN, "pair_probe.json")


def smoothness(case_name):
    """lever 5 (d), record only: is f smooth along a scheme-like direction at the window start?  Central differences
    [f(u + e v) - f(u - e v)] / 2e against the exact J(u) v (prob.jvp = jax.jvp of f), v = f(u0), e = s (1 + |u|) / |v|
    for s = 1e-2 ... 1e-7.  A smooth f gives an error ~ e^2 (slope 2) down to the round-off floor; a limiter switch,
    WENO weights or a positivity fix inside the stencil break that (slope < 2 or a plateau above round-off).  Also the
    case's numerical setup as the runner reads it (every key that names a reconstruction, stencil, limiter, flux)."""
    import nnj as NJ
    import jax.numpy as jnp
    case = NJ.case_of(case_name, 400)
    prob, u = case.prob, case.u0
    v = prob.f(u, case.t0)
    jv = prob.jvp(u, v, case.t0)
    nj = float(jnp.sqrt(jnp.sum(jv * jv)))
    nu, nv = float(prob.norm(u)), float(prob.norm(v))
    rows = []
    for sc in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6, 1e-7):
        e = sc * (1.0 + nu) / nv
        fd = (prob.f(u + e * v, case.t0) - prob.f(u - e * v, case.t0)) * (0.5 / e)
        rows.append(dict(s=sc, eps=e, rel_err=float(jnp.sqrt(jnp.sum((fd - jv) ** 2))) / nj))
    for i in range(1, len(rows)):
        a_, b_ = rows[i - 1], rows[i]
        b_["slope"] = (__import__("math").log(a_["rel_err"] / b_["rel_err"]) / __import__("math").log(a_["eps"] / b_["eps"])
                       if a_["rel_err"] > 0 and b_["rel_err"] > 0 else None)

    def flat(d, pre=""):
        out = {}
        if isinstance(d, dict):
            for k, x in d.items():
                out.update(flat(x, pre + str(k) + "."))
        elif isinstance(d, (str, int, float, bool)) or d is None:
            out[pre[:-1]] = d
        return out
    keys = ("recon", "stencil", "limit", "weno", "flux", "riemann", "positiv", "upwind")
    spec = {k: x for k, x in flat(getattr(case, "spec", {}) or {}).items() if any(w in k.lower() for w in keys)}
    H.say("smoothness %s: FD-vs-exact J.v slopes %s" % (case_name, [None if r.get("slope") is None else round(r["slope"], 2)
                                                                    for r in rows[1:]]))
    return dict(rows=rows, spec_keys=spec, rule="central FD of f along v = f(u0) vs the exact jvp; slope 2 = smooth")


def one(case_name):
    import nnj as NJ                                    # FIRST (s5_run asserts jax is not imported yet)
    import jax
    import jax.numpy as jnp
    from integrators.rhs import pair_solve as PS
    from integrators.scheme import rhem3 as R3
    JH = PS.install()
    case = NJ.case_of(case_name, 400)
    H.A.need64(case.u0, "%s u0" % case_name)
    prob = case.prob
    u0 = case.u0
    v = prob.f(u0, case.t0)
    tol = float(JH.SOLVE_TOL)
    out = {"case": case_name, "tol": tol, "cells": []}
    for mlt in DT_MULTS:
        dt = mlt * case.h
        L = prob.Lmake(u0)
        cell = {"dt": dt, "dt_over_h_rk3": mlt}

        def timed(fn):
            prob.take()
            t1 = time.perf_counter()
            y = fn()
            jax.block_until_ready(y)
            w = time.perf_counter() - t1
            return y, w, prob.take()
        sep_r = lambda: L.solve_tx(R3.G1, v, dt, tol)[0]                        # noqa: E731
        sep_c = lambda: L.solve_tx(R3.G2, v, dt, tol)[0]                        # noqa: E731
        pair = lambda: L.solve_pair(R3.G1, R3.G2, v, dt, tol)[:2]               # noqa: E731
        for fn in (sep_r, sep_c, pair):                                         # warm-up (compile)
            timed(fn)
        res = {"r": [], "c": [], "pair": []}
        yr = yc = yp = None
        for _ in range(REPEATS):
            for nm, fn in (("r", sep_r), ("c", sep_c), ("pair", pair)):
                y, w, ss = timed(fn)
                its = int(ss[-1]["vcycles"]) if ss else 0
                rel = ss[-1].get("rel_true") if ss else None
                res[nm].append(dict(wall_s=w, its=its, rel_true=rel, per_it_s=(w / its) if its else None,
                                    mode=ss[-1].get("mode") if ss else None,
                                    its_each=ss[-1].get("vcycles_each") if ss else None))
                if nm == "r":
                    yr = y
                elif nm == "c":
                    yc = y
                else:
                    yp = y

        def rdiff(a, b):
            a4, b4 = jnp.asarray(a)[4], jnp.asarray(b)[4]
            return float(jnp.sqrt(jnp.sum(jnp.abs(a4 - b4) ** 2)) / jnp.sqrt(jnp.sum(jnp.abs(b4) ** 2)))
        med = {k: statistics.median([x["per_it_s"] for x in v_ if x["per_it_s"]]) for k, v_ in res.items()}
        # review 4 Nov: a SECOND linearisation point through the same cached kernels (u2 = u0 + 5 h f(u0)): the fused
        # solve must follow the new L (a stale-parameter cache would pass the first state and fail here)
        u2 = u0 + 5.0 * case.h * v
        L2 = prob.Lmake(u2)
        y2r = L2.solve_tx(R3.G1, v, dt, tol)[0]
        y2c = L2.solve_tx(R3.G2, v, dt, tol)[0]
        y2p = L2.solve_pair(R3.G1, R3.G2, v, dt, tol)[:2]
        prob.take()
        cell.update(diff2_real=rdiff(y2p[0], y2r), diff2_complex=rdiff(y2p[1], y2c),
                    diff_states_real=rdiff(y2r, yr))              # the two L really differ (must be >> DIFF_MAX)
        cell.update(measurements=res, median_per_it_s=med, rho=med["pair"] / med["c"],
                    rho_vs_real=med["pair"] / med["r"], diff_real=rdiff(yp[0], yr), diff_complex=rdiff(yp[1], yc),
                    its_r=res["r"][-1]["its"], its_c=res["c"][-1]["its"], its_pair=res["pair"][-1]["its"],
                    rel_true_pair=res["pair"][-1]["rel_true"], mode=res["pair"][-1]["mode"])
        cell["ok"] = bool(cell["rho"] <= RHO_MAX and cell["diff_real"] <= DIFF_MAX and cell["diff_complex"] <= DIFF_MAX
                          and cell["diff2_real"] <= DIFF_MAX and cell["diff2_complex"] <= DIFF_MAX
                          and cell["diff_states_real"] > 100 * DIFF_MAX and cell["mode"] == "vmap"
                          and cell["rel_true_pair"] is not None and float(cell["rel_true_pair"]) <= 10 * tol
                          and cell["its_pair"] <= max(cell["its_r"], cell["its_c"]) + 1)
        out["cells"].append(cell)
        H.say("probe %s dt/h %g: rho %.3f (vs real %.3f), its r/c/pair %d/%d/%d, diffs %.2e / %.2e, mode %s -> %s" % (
            case_name, mlt, cell["rho"], cell["rho_vs_real"], cell["its_r"], cell["its_c"], cell["its_pair"],
            cell["diff_real"], cell["diff_complex"], cell["mode"], "ok" if cell["ok"] else "FAIL"))
    out["rho"] = max(c["rho"] for c in out["cells"])
    out["ok"] = all(c["ok"] for c in out["cells"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    # import-order fix (job 27859760, stage 0): nnj asserts that jax is not imported yet (its XLA flag must precede the
    # jax import), but H.C.device() below imports jax -- so nnj comes FIRST, before anything that may import jax
    import nnj  # noqa: F401,E402
    p = probe_path(a.out)
    if os.path.exists(p) and H.C.load(p).get("complete"):
        H.say("probe: done (%s)" % H.C.load(p).get("gate"))
        return 0
    rec = {"rule": "rho = median per-iteration wall of the fused pair / of the complex solve; PASS iff rho <= %g, "
                   "solution diffs <= %g, true residual <= 10 tol, pair iterations <= max(separate) + 1, every (case, dt)"
                   % (RHO_MAX, DIFF_MAX), "repeats": REPEATS, "dt_over_h_rk3": list(DT_MULTS), "cases": {},
           "job": os.environ.get("SLURM_JOB_ID"), "device": H.C.device(), "code_commit": H.code_commit()}
    rc = 0
    try:
        rec["smoothness"] = {}
        for c in CASES:                                  # lever 5 (d), record only (never part of the gate)
            try:
                rec["smoothness"][c] = smoothness(c)
            except Exception as ex:                      # noqa: BLE001
                rec["smoothness"][c] = {"error": "%s: %s" % (type(ex).__name__, str(ex)[:300])}
        for c in CASES:
            rec["cases"][c] = one(c)
        rec["gate"] = "PASS" if all(v["ok"] for v in rec["cases"].values()) else "FAIL"
        rec["rho"] = {c: v["rho"] for c, v in rec["cases"].items()}
    except Exception as ex:                              # noqa: BLE001  recorded: the gate fails, the job goes on
        rec["gate"] = "FAIL"
        rec["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:1000])
        rec["traceback"] = traceback.format_exc()[-4000:]
        rc = 1
    rec["complete"] = True
    rec["utc"] = H.C.utc()
    H.wjson(p, rec)
    H.say("probe gate: %s%s" % (rec["gate"], (" (%s)" % rec.get("error")) if rec.get("error") else ""))
    return rc


if __name__ == "__main__":
    sys.exit(main())
