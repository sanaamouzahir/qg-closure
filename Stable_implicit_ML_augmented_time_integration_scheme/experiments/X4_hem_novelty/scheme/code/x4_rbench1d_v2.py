"""X4R2 laptop identity cells for the PRODUCTION-FORM rHEM2(E3) step x4_rhem2_v2.py (E31 ruling 35), against the
21:10 deploy spec (inputs/RHEM2_DEPLOY_SPEC_rev2110_20261015.md, sha256 ba3dda80...) section 9 and against the 1-D
reference implementation bench1d (bench1d_bundle_v2.zip, class RHEM2 = 'rHEM2-E3', hybrid functional loop).

  a      L = 0 heater vs an INDEPENDENT Enright k=2 implementation (x4_rbench1d.enright2_independent), target 1e-14
  b      linear amplification: 4x4 step map of x4_rhem2_v2.step on u' = (zL + zN) u vs the companion polynomial and
         the rev-21:10 table (9 cells, 6 digits)
  c      heater P1a, N = 16 / 32 / 64 / 128, exact-history start, production loop: error (2 digits), solves / step
         (+-20 %), functional / Newton corrections per step; + ablation newtonk (spec: 48 / 25.5 / 24 solves)
  d      hot spot P1b, N = 16 / 32 / 64, exact start (1.67e-4 / 3.76e-5 / 8.25e-6)
  start  heater and hot spot, N = 16 / 32 / 64 / 128, start rules exact / half2 / ramp4 / ramp6 / ramp4ts / onestep
         (ruling 30: ramp within 1-2 % of the reference start on the hot spot, half2 1.2-1.7x, K = 6 no better than
         K = 4; heater: every start within 2 %)
  mg     production loop with the 1-D multigrid as the shifted solver (converged 1e-10): errors vs direct, V-cycles
  burg   Burgers-conduction (convective N): steep front kappa0 0.2 and the convective case kappa0 0.02 -- the
         Newton-GMRES fallback path (spec 5: engages at dt >= T/16 on the convective case, rho > 0.5)
  abl    the four 3-D ablations nohess / nopred / embnd / gstop on heater and hot spot, N = 16 / 32 / 64

Run:  python -I x4_rbench1d_v2.py <cell> <out.json>        (numpy / scipy only; peak RAM < 0.5 GB)
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x4_rhem2_v2 as R  # noqa: E402
import x4_rbench1d as B1  # noqa: E402   (problem classes, reference, independent Enright-2; v1 step not used)

Cond1D, LDirect, LMG1D, reference = B1.Cond1D, B1.LDirect, B1.LMG1D, B1.reference

# spec rev 21:10 section 9
SPEC_C = {16: (2.38e-5, 15.4, 1.9, 0), 32: (2.00e-6, 13.4, 2.0, 0), 64: (1.41e-7, 12.3, 2.0, 0),
          128: (9.2e-9, 10.1, 1.3, 0)}
SPEC_C_NEWTONK = {16: 48.0, 32: 25.5, 64: 24.0}
SPEC_D = {16: 1.67e-4, 32: 3.76e-5, 64: 8.25e-6}
SPEC_9B = [((0, -1), 0.369919), ((0, 50j), 0.091077), ((-10, -1), 0.019042), ((-10, 9.9), 0.904834),
           ((-10, 10.5), 1.644513), ((-1000, -20), 0.000659), ((-1000, 20j), 0.000653), ((-1000, 999), 0.322873),
           ((-1000, 1001), 2.393275)]
# bench1d's own production RHEM2 (rHEM2-E3), run on this laptop from bench1d_bundle_v2.zip (sha256 76f3aed4...) by
# drv/x4_bench_ref.py, exact start, KrylovRational backend: err, solves per step (all two-step steps), Newton-or-
# functional corrections per step, functional per step, switches
BENCH = {
    "heater128": {16: (2.3772824392708384e-05, 16.4, 2.0667, 1.8667, 0), 32: (2.004589208197805e-06, 13.8387, 2.0323, 1.9355, 0),
                  64: (1.4078996810852477e-07, 12.4762, 2.0, 1.9683, 0), 128: (9.194533871733387e-09, 10.2047, 1.3386, 1.3228, 0)},
    "hotspot128": {16: (1.6691557166414778e-04, 32.8, 2.2, 1.7333, 1), 32: (3.768087693100975e-05, 18.4839, 1.8065, 1.6129, 0),
                   64: (8.261156373655547e-06, 12.6667, 1.4762, 1.3968, 0), 128: (1.66704253337606e-06, 10.5354, 1.2756, 1.2441, 0)},
}


# ------------------------------------------------------------------------------------------------ Burgers-conduction
class Burgers1D(Cond1D):
    """u_t + (u^2/2)_x = (k0 u^3 u_x)_x, periodic, M cells; left-biased 5-point linear reconstruction of u at i+1/2
    (u > 0), written independently of bench1d from its docstring (weights (2, -13, 47, 27, -3)/60).  L = conduction
    Jacobian only (the convective Jacobian stays in N)."""

    def __init__(self, M=128, k0=0.2, case="steep"):
        Cond1D.__init__(self, M=M, S=0.0, kind="heater")
        self.k0, self.case = k0, case
        self.S = 0.0

    def u0(self):
        return 1.5 + 0.5 * np.sin(self.x) if self.case == "smooth" else 1.1 + 0.9 * np.tanh(3.0 * np.sin(self.x))

    def _uf(self, u):
        return (2 * np.roll(u, 2) - 13 * np.roll(u, 1) + 47 * u + 27 * np.roll(u, -1) - 3 * np.roll(u, -2)) / 60.0

    def cond(self, u):
        return self.k0 * Cond1D.cond(self, u)

    def f(self, u, t):
        F = 0.5 * self._uf(u) ** 2
        return -(F - np.roll(F, 1)) / self.dx + self.cond(u)

    def ft(self, u, t):
        return 0.0 * u

    def jvp(self, u, w, t=None):
        dF = self._uf(u) * self._uf(w)
        return -(dF - np.roll(dF, 1)) / self.dx + self.k0 * Cond1D.jvp(self, u, w)

    def hvp(self, u, v, w, t=None):
        e = 1e-100
        return np.imag(self.jvp(u + 1j * e * v, w)) / e

    def Jmat(self, u):                                   # L = conduction Jacobian (k0 scaled)
        return self.k0 * Cond1D.Jmat(self, u)

    def Jfull(self, u):
        M = self.M
        return sps.csc_matrix(np.column_stack([self.jvp(u, np.eye(M)[j]) for j in range(M)]))


def reference_full(prob, T, t_eval):
    sol = solve_ivp(lambda t, u: prob.f(u, t), (0.0, T), prob.u0(), method="Radau", rtol=1e-12, atol=1e-14,
                    jac=lambda t, u: prob.Jfull(u), t_eval=sorted(set(t_eval)))
    assert sol.success, sol.message
    return {float(t): sol.y[:, i].copy() for i, t in enumerate(sol.t)}


# ------------------------------------------------------------------------------------------------ ladder
def make_prob(kind, mg=False):
    if kind in ("heater", "hotspot"):
        prob = Cond1D(kind=kind)
        T = 0.3 if kind == "heater" else 0.1
        ref_fn = reference
    else:
        prob = Burgers1D(k0=0.2 if kind == "burg_steep" else 0.02, case="steep" if kind == "burg_steep" else "smooth")
        T = 1.0
        ref_fn = reference_full
    if mg:
        prob.Lmake = lambda u, _p=prob: LMG1D(_p, _p.Jmat(u))
    return prob, T, ref_fn


_REF = {}


def ladder(kind, Ns, start="exact", mg=False, **opts):
    prob, T, ref_fn = make_prob(kind, mg)
    key = (kind, tuple(Ns))
    if key not in _REF:
        _REF[key] = ref_fn(prob, T, [T] + [T / N for N in Ns])
    ref = _REF[key]
    out = []
    for N in Ns:
        dt = T / N
        sch = R.RHEM2(prob, **opts)
        ex = (lambda t, _r=ref, _dt=dt: _r[min(_r, key=lambda s: abs(s - _dt))]) if start == "exact" else None
        t1 = time.perf_counter()
        try:
            S, recs, info = R.march(sch, prob.u0(), 0.0, T, N, exact_u1=ex, start="half2" if start == "exact"
                                    else start)
        except R.StepFail as exc:
            out.append({"N": N, "status": "failed: %s" % exc})
            continue
        wall = time.perf_counter() - t1
        uref = ref[min(ref, key=lambda s: abs(s - T))]
        err = float(np.linalg.norm(S["u"] - uref) / np.linalg.norm(uref))
        steps = [r for r in recs if "n_S" in r]
        two = [r for r in steps if r.get("start") is None]
        reg = [r for r in two if not r["tight"]]
        st = [r for r in steps if r.get("start") is not None]
        mean = lambda xs: float(np.mean(xs)) if xs else None     # noqa: E731
        out.append({
            "N": N, "dt": dt, "status": "ok", "error_relL2": err, "halvings": info["halvings"],
            "two_step_steps": len(two),
            "solves_per_step_all_twostep": mean([r["n_S"] for r in two]),
            "solves_per_step_regular": mean([r["n_S"] for r in reg]),
            "corr_per_step_all": mean([r["n_corr_step"] for r in two]),
            "func_per_step_all": mean([r["n_corr_func"] for r in two]),
            "newton_per_step_all": mean([r["n_corr_newton"] for r in two]),
            "func_per_step_regular": mean([r["n_corr_func"] for r in reg]),
            "newton_per_step_regular": mean([r["n_corr_newton"] for r in reg]),
            "switches": int(sum(r["n_switch"] for r in two)),
            "rho_max_regular": max([x for r in reg for x in r["rho"] if x is not None], default=None),
            "krylov_total_regular": int(sum(r["n_krylov"] for r in reg)),
            "cost_C_total": float(sum(r["cost_C"] for r in steps)),
            "cost_C_per_step_all": mean([r["cost_C"] for r in two]),
            "start_solves": int(sum(r["n_S"] for r in st)), "start_steps": len(st),
            "counters_total": {k: int(sum(r[k] for r in steps)) for k in (
                "n_f", "n_J", "n_H", "n_L", "n_S", "n_actions", "n_krylov", "n_corr", "n_corr_func", "n_corr_newton",
                "n_switch", "n_rho")},
            "stops": sorted(set(str(r.get("stop")) for r in reg)),
            "guards": sorted(set(str(r.get("guard")) for r in two)),
            "vcycles_per_solve_mean": mean([c for r in steps for c in r["vcycles"] if c is not None]) if mg else None,
            "vcycles_per_solve_max": max([c for r in steps for c in r["vcycles"] if c is not None], default=None)
            if mg else None,
            "e_est_last": two[-1]["e_est"] if two else None, "wall_s": wall,
            "fails": [r for r in recs if "fail" in r]})
    return out


# ------------------------------------------------------------------------------------------------ cells
def cell_a():
    T = 0.3
    out = []
    for N in (32, 64):
        prob = Cond1D(kind="heater", Lzero=True)
        ref = reference(Cond1D(kind="heater"), T, [T / N])
        u1 = ref[min(ref, key=lambda s: abs(s - T / N))]
        old = R.TIGHT
        R.TIGHT = 1e-15
        try:
            sch = R.RHEM2(prob, gmres_max=prob.M + 8)
            S = {"u": u1, "um": prob.u0(), "f": prob.f(u1, T / N), "fm": prob.f(prob.u0(), 0.0),
                 "Jf": prob.jvp(u1, prob.f(u1, T / N)) + prob.ft(u1, T / N), "t": T / N, "e_prev": None, "crate": 1.0}
            for _ in range(N - 1):
                S, rec = sch.step(S, T / N, tight=True)
        finally:
            R.TIGHT = old
        ue = B1.enright2_independent(prob, T, N, u1)
        d = float(np.max(np.abs(S["u"] - ue)))
        out.append({"N": N, "max_abs_diff": d, "rel_diff": d / float(np.max(np.abs(ue))),
                    "pass_1e-14": d <= 1e-14 * max(1.0, float(np.max(np.abs(ue))))})
    return {"cell": "a", "rows": out, "pass": all(r["pass_1e-14"] for r in out)}


def cell_b():
    rows = []
    for (zl, zn), want in SPEC_9B:
        prob = B1.Scalar2(zl, zn)
        sch = R.RHEM2(prob, polewise=True)                # the cancellation cells need the pole-wise route (v1 report)
        Mx = np.zeros((4, 4))
        for j in range(4):
            e = np.zeros(4)
            e[j] = 1.0
            un, um = e[:2], e[2:]
            S = {"u": un, "um": um, "f": prob.f(un, 0), "fm": prob.f(um, 0), "Jf": prob.jvp(un, prob.f(un, 0)),
                 "t": 0.0, "e_prev": None, "crate": 1.0}
            S2, rec = sch.step(S, 1.0, tight=True)
            Mx[:, j] = np.concatenate([S2["u"], S2["um"]])
        amp_step = float(np.max(np.abs(np.linalg.eigvals(Mx))))
        x, s = complex(zl), complex(zn)
        a = R.pev(R.C["E"], x) - s * R.pev(R.C["EW1"], x) - s * (x + s) * R.pev(R.C["EWd"], x)
        b = -(R.pev(R.C["P"], x) + s * R.pev(R.C["EW0"], x))
        c = -s * R.pev(R.C["EWm"], x)
        amp_poly = float(max(abs(np.roots([a, b, c]))))
        rows.append({"zL": str(zl), "zN": str(zn), "max_zeta_step_code": amp_step, "max_zeta_companion": amp_poly,
                     "spec_rev2110": want, "companion_vs_spec_abs": abs(amp_poly - want),
                     "step_vs_companion_rel": abs(amp_step - amp_poly) / amp_poly})
    return {"cell": "b", "rows": rows,
            "companion_matches_spec_6digits": all(r["companion_vs_spec_abs"] <= 6e-7 for r in rows),
            "step_matches_companion_1e-8": all(r["step_vs_companion_rel"] <= 1e-8 for r in rows)}


def cell_c():
    Ns = (16, 32, 64, 128)
    prod = ladder("heater", Ns, "exact")
    nk = ladder("heater", (16, 32, 64), "exact", newtonk=True)
    rows = []
    for r in prod:
        N = r["N"]
        e, s, cf, cn = SPEC_C[N]
        b = BENCH["heater128"][N]
        rows.append({"N": N, "err": r["error_relL2"], "spec_err": e, "bench_err": b[0],
                     "err_2digits_vs_spec": abs(r["error_relL2"] / e - 1) <= 0.05,
                     "err_vs_bench_rel": abs(r["error_relL2"] / b[0] - 1),
                     "solves_per_step_all": r["solves_per_step_all_twostep"],
                     "solves_per_step_regular": r["solves_per_step_regular"], "spec_solves": s, "bench_solves_all": b[1],
                     "solves_within_20pct_spec": abs(r["solves_per_step_all_twostep"] / s - 1) <= 0.2,
                     "func_per_step_all": r["func_per_step_all"], "newton_per_step_all": r["newton_per_step_all"],
                     "func_per_step_regular": r["func_per_step_regular"],
                     "newton_per_step_regular": r["newton_per_step_regular"],
                     "spec_func_newton": (cf, cn), "bench_corr_func_switch": (b[2], b[3], b[4]),
                     "switches": r["switches"], "rho_max_regular": r["rho_max_regular"]})
    nkr = [{"N": r["N"], "err": r["error_relL2"], "solves_per_step_all": r["solves_per_step_all_twostep"],
            "spec_solves": SPEC_C_NEWTONK[r["N"]],
            "within_20pct": abs(r["solves_per_step_all_twostep"] / SPEC_C_NEWTONK[r["N"]] - 1) <= 0.2} for r in nk]
    return {"cell": "c", "rows": rows, "newtonk_rows": nkr, "raw": prod, "raw_newtonk": nk,
            "pass_err": all(x["err_2digits_vs_spec"] for x in rows),
            "pass_solves": all(x["solves_within_20pct_spec"] for x in rows),
            "pass_no_newton_regular": all((x["newton_per_step_regular"] or 0) == 0 for x in rows)}


def cell_d():
    Ns = (16, 32, 64, 128)
    prod = ladder("hotspot", Ns, "exact")
    rows = []
    for r in prod:
        N = r["N"]
        b = BENCH["hotspot128"][N]
        rows.append({"N": N, "err": r["error_relL2"], "spec_err": SPEC_D.get(N), "bench_err": b[0],
                     "err_vs_spec_rel": abs(r["error_relL2"] / SPEC_D[N] - 1) if N in SPEC_D else None,
                     "err_vs_bench_rel": abs(r["error_relL2"] / b[0] - 1),
                     "solves_per_step_all": r["solves_per_step_all_twostep"], "bench_solves_all": b[1],
                     "func_per_step_all": r["func_per_step_all"], "newton_per_step_all": r["newton_per_step_all"],
                     "bench_corr_func_switch": (b[2], b[3], b[4]), "switches": r["switches"],
                     "rho_max_regular": r["rho_max_regular"]})
    return {"cell": "d", "rows": rows, "raw": prod,
            "pass_err_spec_2digits": all(x["err_vs_spec_rel"] <= 0.05 for x in rows if x["err_vs_spec_rel"] is not None)}


def cell_start():
    out = {}
    for kind, Ns in (("heater", (16, 32, 64, 128)), ("hotspot", (16, 32, 64, 128))):
        arms = ("half2", "ramp4", "ramp6", "ramp4ts", "onestep")
        res = {s: ladder(kind, Ns, s) for s in ("exact",) + arms}
        rows = []
        for i, N in enumerate(Ns):
            e0 = res["exact"][i]["error_relL2"]
            row = {"N": N, "err_exact": e0}
            for s in arms:
                r = res[s][i]
                row["err_" + s] = r.get("error_relL2")
                row["ratio_" + s] = (r["error_relL2"] / e0) if r.get("error_relL2") else None
                row["start_solves_" + s] = r.get("start_solves")
                row["start_steps_" + s] = r.get("start_steps")
            rows.append(row)
        out[kind] = {"rows": rows, "raw": res}
    return {"cell": "start", **out}


def cell_mg():
    out = {}
    for kind, Ns in (("heater", (16, 32, 64)), ("hotspot", (16, 32, 64))):
        d = ladder(kind, Ns, "exact")
        m = ladder(kind, Ns, "exact", mg=True)
        out[kind] = [{"N": a["N"], "err_direct": a["error_relL2"], "err_mg": b["error_relL2"],
                      "rel_diff": abs(b["error_relL2"] / a["error_relL2"] - 1),
                      "solves_per_step_mg": b["solves_per_step_all_twostep"],
                      "vcycles_mean": b["vcycles_per_solve_mean"], "vcycles_max": b["vcycles_per_solve_max"]}
                     for a, b in zip(d, m)]
    return {"cell": "mg", **out, "pass_3digits": all(r["rel_diff"] <= 5e-3 for v in out.values() for r in v)}


def cell_burg():
    out = {}
    for kind, Ns in (("burg_steep", (16, 32, 64, 128)), ("burg_conv", (8, 16, 32, 64, 128))):
        prod = ladder(kind, Ns, "exact")
        nk = ladder(kind, Ns, "exact", newtonk=True)
        out[kind] = [{"N": a["N"], "err_prod": a.get("error_relL2"), "err_newtonk": b.get("error_relL2"),
                      "status": (a["status"], b["status"]),
                      "func_per_step": a.get("func_per_step_regular"), "newton_per_step": a.get("newton_per_step_regular"),
                      "switches": a.get("switches"), "rho_max_regular": a.get("rho_max_regular"),
                      "solves_per_step_prod": a.get("solves_per_step_all_twostep"),
                      "solves_per_step_newtonk": b.get("solves_per_step_all_twostep")} for a, b in zip(prod, nk)]
        out[kind + "_raw"] = prod
    return {"cell": "burg", **out}


def cell_abl():
    out = {}
    for kind in ("heater", "hotspot"):
        Ns = (16, 32, 64)
        base = ladder(kind, Ns, "exact")
        rows = {"spec": [(r["N"], r["error_relL2"], r["cost_C_per_step_all"]) for r in base]}
        for arm in ("nohess", "nopred", "embnd", "gstop"):
            a = ladder(kind, Ns, "exact", **{arm: True})
            rows[arm] = [(r["N"], r.get("error_relL2"), r.get("cost_C_per_step_all"), r.get("status")) for r in a]
        out[kind] = rows
    return {"cell": "abl", **out}


CELLS = {"a": cell_a, "b": cell_b, "c": cell_c, "d": cell_d, "start": cell_start, "mg": cell_mg, "burg": cell_burg,
         "abl": cell_abl}


def main():
    cell, outp = sys.argv[1], sys.argv[2]
    t1 = time.perf_counter()
    res = CELLS[cell]()
    res["wall_s"] = time.perf_counter() - t1
    res["module_sha256"] = {n: __import__("hashlib").sha256(open(os.path.join(HERE, n), "rb").read()).hexdigest()
                            for n in ("x4_rhem2_v2.py", "x4_rbench1d_v2.py", "x4_rbench1d.py")}
    with open(outp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o if not isinstance(o, complex) else str(o))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("raw") and not k.endswith("_raw")},
                     default=str)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
