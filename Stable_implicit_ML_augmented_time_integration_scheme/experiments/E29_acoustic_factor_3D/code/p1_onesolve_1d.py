"""E29 program item 1 (1D part): mu(B_P)^-1 by ONE complex shifted solve vs the TWO-shift partial fractions.

Identity under test (real B, real r; a = r1 = 29/12 + i sqrt(8 - (29/12)^2), a2 = W_d(0) negated = 1/8):
    two : mu(B)^-1 r = [(B - r1)^-1 r - (B - r2)^-1 r] / (a2 (r1 - r2))
    one : mu(B)^-1 r = Im[(B - r1)^-1 r] / (a2 Im r1)  (= (8 / Im a) Im[(B - a)^-1 r] for option B)
On the E28 1D test operators (imported READ-ONLY from E28 code/e28_precond.py; nothing in E28 is written):
  for each of the 9 E28 states and CFL (c+|u|) in {1, 4, 8, 16, 32}: Step28 at (u_{n-1}, u_n) = start_pair,
  F1 (heat-consistent at rest, central-6) with the scalar solve (a) exact sparse LU, (b) Jacobi-COCG at tau_S 1e-6;
  F2 (Doppler, T6 elimination) with exact scalar LU.  Right sides: the step's own heat-preconditioned residual
  q = H^-1 G0 (production heat block) and a fixed white-noise real vector.
  Reported: max-norm relative difference one vs two; the dense reference |mu(B) z - q| / |q| for both (backward error);
  shifted solves, scalar S matvecs and wall seconds for each mode (median of 5 repeats).
  Then a full isolated inner solve (GCRO(10), tau_in of the state, cap 100) with F1 (COCG 1e-6) in both modes:
  iteration counts must be equal and the solutions agree to round-off.
Output: results/P1/onesolve_1d.json and .md.  Weight set: E28_WEIGHTS env (unset = option B).
Usage: OMP_NUM_THREADS=1 python p1_onesolve_1d.py"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
EXP = os.path.dirname(E29)
E28C = os.path.join(EXP, "E28_acoustic_factor_F123", "code")
sys.path.insert(0, E28C)
import e28_precond as P  # noqa: E402  (read-only)

OUT = os.path.join(E29, "results", "P1")
os.makedirs(OUT, exist_ok=True)


def mu_two(prec, q):
    qc = q.astype(complex)
    y1, _ = prec.sh[0].solve(qc, prec.scalar, prec.tau_S)
    y2, _ = prec.sh[1].solve(qc, prec.scalar, prec.tau_S)
    return np.real((y1 - y2) * prec.pf)


def mu_one(prec, q):
    qc = q.astype(complex)
    y1, _ = prec.sh[0].solve(qc, prec.scalar, prec.tau_S)
    return np.imag(y1) / (prec.ws.a2 * np.imag(prec.r1))


class OnePrec:
    """Wrap an E28 Precond so that its mu^-1 uses the one-solve form (everything else identical)."""

    def __init__(self, prec, mode):
        self.p, self.mode = prec, mode

    def apply(self, v):
        p = self.p
        z = p.heat_inv(v)
        p.s.cnt["Minv"] += 1
        return mu_one(p, z) if self.mode == "one" else mu_two(p, z)


def timed(fn, cnt, reps=5):
    walls, c0 = [], dict(cnt)
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        walls.append(time.perf_counter() - t0)
    dc = {k: (cnt[k] - c0.get(k, 0)) / reps for k in ("shift", "S", "lu_c", "P_inv") if k in cnt}
    return out, float(np.median(walls)), dc


def main():
    ws = P.get_ws()
    rows = []
    rng = np.random.default_rng(29)
    for name in P.STATE_NAMES:
        st = P.build_state(name)
        for cfl in (1.0, 4.0, 8.0, 16.0, 32.0):
            dt = P.dt_of_cfl(st, cfl)
            un1, un, _ = P.start_pair(st, dt)
            fn, fn1 = P.f_lin(un, st["dx"], st["kap0"]), P.f_lin(un1, st["dx"], st["kap0"])
            s = P.Step28(un, un1, fn, fn1, dt, st["dx"], st["kap0"], ws)
            G0, _, _ = s.first_residual()
            hq = P.Precond(s, "H").heat_inv(G0)
            qn = rng.standard_normal(un.shape)
            for form, opts in (("F1", {"scalar": "lu"}), ("F1", {"scalar": "cocg", "tau_S": 1e-6}),
                               ("F2", {"scalar": "lu", "f2_route": "t6"})):
                prec = s.make_prec(form, **opts)
                Bd = prec.Bm.toarray()
                muB = np.eye(Bd.shape[0]) - ws.a1 * Bd + ws.a2 * Bd @ Bd
                for qname, q in (("H^-1 G0", hq), ("white", qn)):
                    z2, w2, c2 = timed(lambda: mu_two(prec, q), s.cnt)
                    z1, w1, c1 = timed(lambda: mu_one(prec, q), s.cnt)
                    qv = q.ravel()
                    rows.append({
                        "state": name, "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "form": prec.label, "rhs": qname,
                        "rel_diff_max": float(np.max(np.abs(z1 - z2)) / np.max(np.abs(z2))),
                        "bwd_two": float(np.linalg.norm(muB @ z2.ravel() - qv) / np.linalg.norm(qv)),
                        "bwd_one": float(np.linalg.norm(muB @ z1.ravel() - qv) / np.linalg.norm(qv)),
                        "two": {"wall_s": w2, **c2}, "one": {"wall_s": w1, **c1}})
                    print(json.dumps({k: rows[-1][k] for k in ("state", "cfl", "form", "rhs", "rel_diff_max",
                                                                 "bwd_two", "bwd_one")}), flush=True)
            # full isolated inner solve, F1 COCG 1e-6, both modes
            prec = s.make_prec("F1", scalar="cocg", tau_S=1e-6)
            res = {}
            for mode in ("two", "one"):
                c0 = dict(s.cnt)
                t0 = time.perf_counter()
                d, rec = s.inner_solve(OnePrec(prec, mode), st["tau_in"], 100, b=G0)
                res[mode] = {"its": rec["its"], "status": rec["status"], "true_rel": rec["true_rel"],
                             "wall_s": time.perf_counter() - t0, "f": s.cnt["f"] - c0["f"],
                             "shift": s.cnt["shift"] - c0["shift"], "S": s.cnt["S"] - c0["S"], "d": d}
            dd = float(np.max(np.abs(res["one"]["d"] - res["two"]["d"])) / np.max(np.abs(res["two"]["d"])))
            for m in res:
                res[m].pop("d")
            rows.append({"state": name, "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "form": "GCRO+" + prec.label,
                         "rhs": "G0", "inner": res, "rel_diff_delta": dd})
            print(json.dumps({"state": name, "cfl": cfl, "inner": res, "rel_diff_delta": dd}), flush=True)
            json.dump({"weights": ws.name, "doc": __doc__, "rows": rows}, open(os.path.join(OUT, "onesolve_1d.json"), "w"),
                      indent=1)
    write_md(ws, rows)


def write_md(ws, rows):
    pr = [r for r in rows if "rel_diff_max" in r]
    gr = [r for r in rows if "inner" in r]
    md = ["# E29 P1: one complex shifted solve vs two (1D, E28 operators)", "",
          "Weight set %s; a = %.15f + %.15fi; a2 = %.6f." % (ws.name, ws.mu_roots[0].real, ws.mu_roots[0].imag, ws.a2), "",
          "Worst max-norm relative difference one vs two over %d cells: %.2e." % (len(pr), max(r["rel_diff_max"] for r in pr)),
          "Worst backward error |mu(B) z - q|/|q|: two %.2e, one %.2e." % (max(r["bwd_two"] for r in pr),
                                                                       max(r["bwd_one"] for r in pr)), "",
          "| state | CFL | M | form | rhs | one vs two | bwd two | bwd one | shifted solves two/one | S matvecs two/one | wall two/one (ms) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in pr:
        md.append("| %s | %g | %.1f | %s | %s | %.1e | %.1e | %.1e | %g / %g | %g / %g | %.2f / %.2f |" % (
            r["state"], r["cfl"], r["M"], r["form"], r["rhs"], r["rel_diff_max"], r["bwd_two"], r["bwd_one"],
            r["two"].get("shift", 0), r["one"].get("shift", 0), r["two"].get("S", 0), r["one"].get("S", 0),
            1e3 * r["two"]["wall_s"], 1e3 * r["one"]["wall_s"]))
    md += ["", "## Full isolated inner solve (GCRO(10), F1 with COCG 1e-6), both modes", "",
           "| state | CFL | its two/one | status two/one | delta one vs two | shifted solves two/one | S two/one | wall two/one (s) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in gr:
        a, b = r["inner"]["two"], r["inner"]["one"]
        md.append("| %s | %g | %d / %d | %s / %s | %.1e | %d / %d | %d / %d | %.2f / %.2f |" % (
            r["state"], r["cfl"], a["its"], b["its"], a["status"], b["status"], r["rel_diff_delta"], a["shift"],
            b["shift"], a["S"], b["S"], a["wall_s"], b["wall_s"]))
    open(os.path.join(OUT, "onesolve_1d.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
