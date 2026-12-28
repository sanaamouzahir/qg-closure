"""test_s8_verify.py -- spec Section 8 rule 1.5 verification of the NEW comparators through THIS package's code path
(s8_methods: the same classes the 2-D / 3-D runs use), numpy, laptop CPU, seconds to minutes.

    python -B test_s8_verify.py [OUTDIR]          -> OUTDIR/slopes_stage0.csv, OUTDIR/runs_stage0.csv

(a) scalar split problem u' = lam_L u + lam_N u + g(t), lam_L = -1 (implicit L), lam_N = -1/2 (explicit), exact
    solution cos(4 t) (g = -4 sin 4t - (lam_L + lam_N) cos 4t), t in [0, 1], N = 16 .. 2048.  Pass: slope within 0.2 of
    the order.
(b') a small 1-D nonlinear heat equation (M = 256, periodic, conservative 2nd-order FD, kappa(u) = k0 (1 + u^2),
    k0 = 0.1, u0 = 1 + sin(x)/2 + 3 cos(2x)/10, steady source 3 cos(x)/10), L = the exact Jacobian of the diffusion
    term at u_n (dense), t in [0, 5], N = 8 .. 512, reference
    scipy Radau (rtol 1e-13).  This is NOT the spec's 1.5(b) (the 1-D agent runs that one on the final job's case in the
    lab code); it checks that the d = 2/3 implementation keeps its order on a stiff nonlinear problem.  Band: slope
    within 0.3 of the order (rule 1.5(b)'s band) over >= 4 step sizes -- RECORD ONLY (exit code ignores it).
Slope rule (Section 8.3): least squares of log err against log dt over the runs with 1e-11 < err < 1e-2 (>= 3 runs).
Starting values of the multistep methods: the 'reference' switch (exact / Radau values at the first levels) -- the
start-up provider of the production runs is the HERM(1,2) ramp (s8_herm31new.ramp_levels); here the order of the
method itself is verified, so the start is exact (stated in the report)."""
import csv
import math
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s8_methods as SM  # noqa: E402


class DenseL:
    def __init__(self, A):
        self.A = A
        self.I = np.eye(A.shape[0])

    def apply(self, v):
        return self.A @ v

    def solve(self, g, v, dt):
        return np.linalg.solve(self.I - g * dt * self.A, v), 0


class ScalarProb:
    xp = np
    lamL, lamN = -1.0, -0.5

    def g(self, t):
        return -4.0 * math.sin(4 * t) - (self.lamL + self.lamN) * math.cos(4 * t)

    def gt(self, t):
        return -16.0 * math.cos(4 * t) + 4.0 * (self.lamL + self.lamN) * math.sin(4 * t)

    def exact(self, t):
        return np.array([math.cos(4 * t)])

    def f(self, u, t):
        return (self.lamL + self.lamN) * u + self.g(t)

    def jvp(self, u, v, t=None):
        return (self.lamL + self.lamN) * v

    def ft(self, u, t):
        return np.array([self.gt(t)])

    def norm(self, v):
        return float(np.sqrt(np.sum(np.abs(v) ** 2)))

    def admissible(self, u):
        return bool(np.all(np.isfinite(u)))

    def Lmake(self, u):
        return DenseL(np.array([[self.lamL]]))


class Heat1D:
    xp = np

    def __init__(self, M=256, k0=0.1):
        self.M, self.k0 = M, k0
        self.x = 2 * np.pi * np.arange(M) / M
        self.dx = 2 * np.pi / M
        self.s = 0.3 * np.cos(self.x)                     # steady heater
        self.u0 = 1.0 + 0.5 * np.sin(self.x) + 0.3 * np.cos(2.0 * self.x)

    def kap(self, u):
        return self.k0 * (1.0 + u * u)

    def dkap(self, u):
        return 2.0 * self.k0 * u

    def diff(self, u):
        up = np.roll(u, -1)
        m = 0.5 * (u + up)
        fl = self.kap(m) * (up - u) / self.dx                 # flux at i+1/2
        return (fl - np.roll(fl, 1)) / self.dx

    def f(self, u, t):
        return self.diff(u) + self.s

    def Jdiff(self, u):
        M, dx = self.M, self.dx
        up = np.roll(u, -1)
        m = 0.5 * (u + up)
        k, dk, g = self.kap(m), self.dkap(m), (up - u) / dx
        dfl_dui = 0.5 * dk * g - k / dx                       # d flux_(i+1/2) / d u_i
        dfl_dup = 0.5 * dk * g + k / dx                       # d flux_(i+1/2) / d u_(i+1)
        A = np.zeros((M, M))
        idx = np.arange(M)
        ip, im = (idx + 1) % M, (idx - 1) % M
        A[idx, idx] += dfl_dui / dx
        A[idx, ip] += dfl_dup / dx
        A[idx, im] -= np.roll(dfl_dui, 1) / dx
        A[idx, idx] -= np.roll(dfl_dup, 1) / dx
        return A

    def jvp(self, u, v, t=None):
        return self.Jdiff(u) @ v

    def ft(self, u, t):
        return 0.0 * u

    def norm(self, v):
        return float(np.sqrt(np.sum(np.abs(v) ** 2)))

    def admissible(self, u):
        return bool(np.all(np.isfinite(u)))

    def Lmake(self, u):
        return DenseL(self.Jdiff(u))


def heat_reference(P, ts):
    from scipy.integrate import solve_ivp
    sol = solve_ivp(lambda t, y: P.f(y, t), (0.0, max(ts)), P.u0, method="Radau", rtol=1e-13, atol=1e-14,
                    jac=lambda t, y: P.Jdiff(y), t_eval=sorted(set(ts)), dense_output=False)
    assert sol.success, sol.message
    return {round(t, 14): sol.y[:, i] for i, t in enumerate(sol.t)}


def slope(rows, last=None):
    """Section 8.3 rule; last = k: the same fit over the k finest runs of the window only (record: asymptotic order)"""
    pts = [(math.log(r["dt"]), math.log(r["err"])) for r in rows if r["status"] == "ok" and 1e-11 < r["err"] < 1e-2]
    if last:
        pts = sorted(pts)[:last]
    if len(pts) < 3:
        return None, len(pts)
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0]), len(pts)


NS_SCALAR = [16, 32, 64, 128, 256, 512, 1024, 2048]          # step halving (the spec's ladders double N)
NS_HEAT = [8, 16, 32, 64, 128, 256, 512, 1024]


def run(name, P, T, Ns, ref):
    rows = []
    for N in Ns:
        h = T / N
        sch = SM.make(name, P)
        t1 = time.perf_counter()
        if name == "ARK5":
            r = SM.march_onestep(sch, ref(0.0), 0.0, h, N)
        else:
            lv = [(j * h, ref(j * h)) for j in range(sch.steps_needed)]
            r = SM.march_multistep(sch, lv, h, N)
        u = r["u"]
        ue = ref(T)
        err = P.norm(u - ue) / P.norm(ue) if r["status"] == "ok" else float("nan")
        rows.append(dict(scheme=name, N=N, dt=h, status=r["status"], err=err, wall_s=time.perf_counter() - t1,
                         **{k: v for k, v in sch.c.items()}))
    return rows


def main(out):
    os.makedirs(out, exist_ok=True)
    allrows, srows = [], []
    fails = []
    # (a) scalar
    P = ScalarProb()
    for name in SM.NAMES:
        rows = run(name, P, 1.0, NS_SCALAR, P.exact)
        s, n = slope(rows)
        s3, _ = slope(rows, 3)
        order = SM.make(name, P).order
        ok = s is not None and abs(s - order) <= 0.2
        print("(a) scalar %-15s order %d slope %s (%d pts) finest3 %s %s  errs %s" % (
            name, order, None if s is None else "%.3f" % s, n, None if s3 is None else "%.3f" % s3, "PASS" if ok else "FAIL",
            " ".join("%.2e" % r["err"] for r in rows)), flush=True)
        srows.append(dict(problem="scalar_split", scheme=name, order=order, slope=s, npts=n, slope_finest3=s3, band=0.2, pass_=ok))
        allrows += [dict(r, problem="scalar_split") for r in rows]
        if not ok:
            fails.append("scalar " + name)
    # (b') 1-D heat
    H = Heat1D()
    T = 5.0
    Ns = NS_HEAT
    ts = [j * T / N for N in Ns for j in range(6)] + [T]
    refd = heat_reference(H, ts)
    ref = lambda t: refd[round(t, 14)]                                    # noqa: E731
    rhoL = float(np.max(np.abs(np.linalg.eigvals(H.Jdiff(H.u0)))))
    print("(b') heat M=%d: rho(L(u0)) = %.4g; dt rho(L) from %.3g to %.3g" % (H.M, rhoL, rhoL * T / Ns[0], rhoL * T / Ns[-1]))
    for name in SM.NAMES:
        rows = run(name, H, T, Ns, ref)
        s, n = slope(rows)
        s3, _ = slope(rows, 3)
        order = SM.make(name, H).order
        ok = s is not None and abs(s - order) <= 0.3 and n >= 4
        print("(b') heat %-15s order %d slope %s (%d pts) finest3 %s %s  errs %s" % (
            name, order, None if s is None else "%.3f" % s, n, None if s3 is None else "%.3f" % s3, "PASS" if ok else "FAIL",
            " ".join("%.2e" % r["err"] for r in rows)), flush=True)
        srows.append(dict(problem="heat1d_M256_s8path", scheme=name, order=order, slope=s, npts=n, slope_finest3=s3, band=0.3, pass_=ok))
        allrows += [dict(r, problem="heat1d_M256_s8path") for r in rows]
        if not ok:
            fails.append("heat(record only) " + name)
    with open(os.path.join(out, "slopes_stage0.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(srows[0]))
        w.writeheader()
        w.writerows(srows)
    keys = sorted({k for r in allrows for k in r})
    with open(os.path.join(out, "runs_stage0.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)
    print("FAILS: %s" % fails if fails else "all PASS")
    return 1 if any(not f.startswith("heat(record only)") for f in fails) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "_out")))
