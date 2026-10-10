"""E28 T4 task 4: the tau_ac ladder.
--tau_cg 1e-10 runs the heat block H with an essentially exact CG (heat CG 1e-10, T1's 'exH'): HEADLINE isolation of
tau_ac, because with the production heat CG (1e-3) H is a nonlinear operator and the outer count scatters by up to 2-3x
under ANY perturbation of mu^-1 (even a 1e-6 one; see LOG).  The production-H rows are kept as the secondary column.  How loosely may the two complex-shifted scalar solves inside mu(B)^-1 be solved
before the OUTER GCRO(10) iteration count of the isolated inner solve A delta = G0 grows?

Harness = the T1 library (code/e28_precond.py, read-only): T1's states, start pair, linear-weight chord on FD
products (c = 1e-7), the step's first residual G0, the heat-only kappa' 6c block H, GCRO(10) with an empty kept space
(production pass 1; flexible: Z stored, so a variable M^-1 is legal), outer tolerance tau_in as production (3e-2 at
rest, 3e-3 flowing), inner cap 100.  Preconditioner = F1 or F2 product mu(B)^-1 [H^-1 r] (order 'spec'); ONE change
per row: the way mu(B)^-1 is applied.
  mu(B)^-1 q = [x1 - x2] / (a2 (r1 - r2)),  x_i = (B - r_i)^-1 q by the T6 elimination (code/t6_f2_elim.py _Shift:
  rhs, scalar S solve, back-substitution; F2 has one nested P^-1 by banded LU per S application), r_i = ws.mu_roots.
  'exact' : scalar S solved by LU (direct) = T1's exact-mu^-1 reference count.
  tau_ac in {1e-1, 3e-2, 1e-2, 1e-3, 1e-6}: scalar S solved by a Krylov method to relative residual tau_ac, with a
  conditioner: gmres+{none, jacobi, fft, rsK} for F1 and F2, cocg+{jacobi, fft} for F1 only (COCG assumes complex-
  symmetric S; it fails on F2's advective Schur complement).  Definitions of the conditioners: t4_iters.py.
Criterion "keeps T1's counts": outer its <= max(ref + 1, 1.1 ref) AND status ok (ref = the exact-mu^-1 count in the
same harness).  Cost per M^-1 application: S matvecs (complex), real surrogate matvecs, P^-1 applications, wall.
States: T1's STATE_NAMES; CFL (c + |u|) in {0.5, 1, 2, 3, 4, 6, 8, 12, 16}; F2 only on moving states.
Usage: python t4_tau.py [--states a,b] [--cfls ..] [--tag X] -> results/T4/tau_<tag>.jsonl (resumable)."""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e28_precond as P1  # noqa: E402
import t6_f2_elim as T6  # noqa: E402
from t4_iters import Conditioners  # noqa: E402

RES = os.path.join(E28, "results", "T4")
CFLS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16)
TAUS = (1e-1, 1e-2, 1e-3, 1e-6)   # 3e-2 dropped after the first cells (wall budget; 3e-2 rows already written are kept)
COMBOS_F1 = [("gmres", c) for c in ("none", "fft", "rsK")] + [("cocg", c) for c in ("jacobi", "fft")]   # gmres+jacobi dropped (= none within 0-3 its on the first cells)
COMBOS_F2 = [("gmres", c) for c in ("none", "fft", "rsK")]


class MuInv:
    """Replacement for Precond.mu_inv: the two-shift partial-fraction application with a chosen scalar route."""

    def __init__(self, co, ws, method, cond, tau):
        self.co, self.ws, self.method, self.cond, self.tau = co, ws, method, cond, tau
        self.r = ws.mu_roots
        self.pf = 1.0 / (ws.a2 * (self.r[0] - self.r[1]))
        self.sh = [T6._Shift(co, r) for r in self.r]
        self.cd = [Conditioners(co, r) for r in self.r]
        self.C = []
        for sh, cd in zip(self.sh, self.cd):
            if tau == "exact":
                Sm = sh.Smat()
                self.C.append(spla.splu(sp.csc_matrix(Sm)) if sp.issparse(Sm) else np.linalg.inv(Sm))
            elif cond == "none":
                self.C.append(None)
            elif cond == "jacobi":
                self.C.append(cd.jacobi(sh))
            elif cond == "fft":
                self.C.append(cd.fft())
            elif cond == "rsK":
                self.C.append(cd.rsK())
            else:
                raise ValueError(cond)
        self.n_apply = 0
        self.its = []
        self.wall = 0.0
        self.breakdowns = 0
        self.caps = 0

    def counts(self):
        return {"nS": sum(s.n_S for s in self.sh), "nP": sum(s.n_P for s in self.sh),
                "nSr": sum(c.n_Sr for c in self.cd)}

    def __call__(self, q):
        t0 = time.perf_counter()
        qc = np.asarray(q, complex)
        xs = []
        its = []
        for sh, C in zip(self.sh, self.C):
            b = sh.rhs(qc)
            if self.tau == "exact":
                m = C.solve(b) if hasattr(C, "solve") else C @ b
                it = 0
            elif self.method == "cocg":
                m, it, rel = T6._cocg(sh.S, b, self.tau, C, 2000)
            else:
                m, it, rel = T6._gmres(sh.S, b, self.tau, C, 30, 2000)
            if it < 0:
                self.breakdowns += 1
            if abs(it) >= 2000:
                self.caps += 1
            its.append(int(it))
            xs.append(sh.back(qc, m))
        z = np.real((xs[0] - xs[1]) * self.pf)
        self.its.append(its)
        self.n_apply += 1
        self.wall += time.perf_counter() - t0
        return z


def free_ram_gb():
    import subprocess
    try:
        o = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                           capture_output=True, text=True, timeout=60).stdout.strip()
        return float(o) / 2 ** 20
    except Exception:
        return None


def ram_gate(min_gb=1.5):
    """Coordinator RAM rule: start a new cell only with >= 1.5 GB free; otherwise poll every 60 s."""
    while True:
        g = free_ram_gb()
        if g is None or g >= min_gb:
            return g
        print("RAM gate: %.2f GB free < %.1f, waiting" % (g, min_gb), flush=True)
        time.sleep(60)


def load_done(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=",".join(P1.STATE_NAMES))
    ap.add_argument("--cfls", default=",".join(str(c) for c in CFLS))
    ap.add_argument("--tag", default="a")
    ap.add_argument("--outer_tol", default="prod")
    ap.add_argument("--true_check", action="store_true", help="GCRO(true_check=True): verify every convergence claim with the true residual (T1 fix for kept-space drift); key suffix |tc")
    ap.add_argument("--skip_capped", action="store_true", help="skip a cell's inexact arms when its EXACT reference is not ok (cap/nonfinite): such cells are excluded from the verdict")
    ap.add_argument("--conds", default=None, help="restrict conditioners (comma list, e.g. fft); exact always run")
    ap.add_argument("--cells", default=None, help="only these cells: state:cfl:form,...")
    ap.add_argument("--tau_cg", default="prod", help="heat-block CG tolerance: prod (1e-3) or a float (1e-10 = exact heat block, isolates tau_ac)")
    a = ap.parse_args()
    ws = P1.get_ws()
    only = None if a.cells is None else {(c.split(":")[0], float(c.split(":")[1]), c.split(":")[2]) for c in a.cells.split(",")}
    out = os.path.join(RES, "tau_%s.jsonl" % a.tag)
    done = load_done(out)
    fh = open(out, "a")
    for sname in a.states.split(","):
        st = P1.build_state(sname, 128)
        tau_out = st["tau_in"] if a.outer_tol == "prod" else float(a.outer_tol)
        forms = ("F1", "F2") if st["moving"] else ("F1",)
        for cfl in [float(c) for c in a.cfls.split(",")]:
            dt = P1.dt_of_cfl(st, cfl)
            built = None
            if only is None or any((sname, cfl, f) in only for f in forms):
                ram_gate()
            for form in forms:
                combos = [("direct", "exact", "exact")] + [(m, c, t) for t in TAUS
                                                          for (m, c) in (COMBOS_F1 if form == "F1" else COMBOS_F2)]
                ref = None
                if a.conds is not None:
                    combos = [c for c in combos if c[1] == "exact" or c[1] in a.conds.split(",")]
                ref_status = None
                for (meth, cond, tau) in combos:
                    if a.skip_capped and tau != "exact" and ref_status is not None and ref_status != "ok":
                        continue
                    key = "|".join(str(x) for x in (sname, cfl, form, tau_out, meth, cond, tau) + (() if a.tau_cg == "prod" else ("tcg" + a.tau_cg,)) + (("tc",) if a.true_check else ()))
                    if only is not None and (sname, cfl, form) not in only:
                        continue
                    if key in done and tau != "exact":
                        continue
                    if built is None:
                        un1, un, _ = P1.start_pair(st, dt)
                        fn, fn1 = P1.f_lin(un, st["dx"], st["kap0"]), P1.f_lin(un1, st["dx"], st["kap0"])
                        built = (un, un1, fn, fn1)
                    un, un1, fn, fn1 = built
                    s = P1.Step28(un, un1, fn, fn1, dt, st["dx"], st["kap0"], ws)
                    G0, _, _ = s.first_residual()
                    prec = s.make_prec(form, scalar="lu", **({} if a.tau_cg == "prod" else {"tau_cg": float(a.tau_cg)}))
                    co = T6.build_lac(un, dt, st["dx"], form, ws, kap0=st["kap0"])
                    mi = MuInv(co, ws, meth, cond, tau)
                    prec.mu_inv = mi
                    t0 = time.perf_counter()
                    try:
                        _, rec = s.inner_solve(prec, tau_out, cap=100, b=G0, true_check=a.true_check)
                        status, its, true_rel = rec["status"], rec["its"], rec["true_rel"]
                    except Exception as ex:
                        status, its, true_rel = "error: %r" % ex, None, None
                        rec = {}
                    wall = time.perf_counter() - t0
                    if tau == "exact":
                        ref = its
                        ref_status = status
                        if key in done:
                            continue
                    cnt = mi.counts()
                    na = max(mi.n_apply, 1)
                    row = {"key": key, "weights": ws.name, "state": sname, "cfl": cfl, "form": form,
                           "tau_cg": a.tau_cg, "true_check": a.true_check, "true_restarts": rec.get("true_restarts", 0), "dt": dt, "dt_over_hrk3": dt / st["h_rk3"], "dx": st["dx"], "tau_out": tau_out,
                           "method": meth, "cond": cond, "tau_ac": tau, "outer_its": its, "status": status,
                           "true_rel": true_rel, "ref_exact_its": ref,
                           "keeps": (status == "ok" and ref is not None and its is not None
                                     and its <= max(ref + 1, 1.1 * ref)),
                           "n_minv": mi.n_apply, "S_per_minv": cnt["nS"] / na, "P_per_minv": cnt["nP"] / na,
                           "Sr_per_minv": cnt["nSr"] / na, "wall_mu_per_minv": mi.wall / na,
                           "max_scalar_its": int(np.max(np.abs(mi.its))) if mi.its else 0,
                           "breakdowns": mi.breakdowns, "scalar_caps": mi.caps, "wall_inner_solve": wall,
                           "cnt": rec.get("cnt"), "tim": rec.get("tim")}
                    fh.write(json.dumps(row, default=float) + "\n"); fh.flush()
                    print("%s outer %s (ref %s) %s  S/Minv %.1f" % (key, its, ref, status, row["S_per_minv"]),
                          flush=True)
    fh.close()


if __name__ == "__main__":
    main()
