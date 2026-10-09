"""E8b Step 1b (laptop, CPU only): which piece of the production step costs the order on the 8^3 toy.
Same tests as e8b_step1.py (one-step from u_n at t0 + 8h; global to t0 + 64h; M = 1, 2, 4, 8; arm T9, cap 50;
reference RK3 h/16 Richardson vs h/8, error estimates A and B in the scheme-error norm).

Variants (each a minimal subclass of the production e8_step.Step8; nothing else changes):
  prod         production Step8 unchanged (FD slope, eps = 1e-7 (1 + |u|_2)/|f(u)|_2)
  exact        ONLY the slope's directional derivative replaced: J f(u) = jax.jvp(f, (u,), (f(u),))[1]
               (Ndot = J f - L f as before, via e8_formulas.NNd)
  eps<c>       ONLY the slope's FD size changed: e = c (1 + |u|_2)/|f(u)|_2 (the chord matrix keeps EPS_C = 1e-7)
  L0[_exact]   L replaced by the zero operator (e8_scheme.Lop mode 'zero'): x = 0, N = f; the step reduces to
               u_{n+1} = u_n + dt[(29/48) N_{n+1} + (5/12) N_n - (1/48) N_{n-1}] - (dt^2/8) Ndot_{n+1}
Diff of the slope subclass against production e8_step.Step8.Geval (e8_step.py:183-191):
  -        e = EPS_C * (1.0 + f_(_n2(u))) / nfu if nfu > 0 else 0.0
  -        Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
  +        e = self.eps_slope * (1.0 + f_(_n2(u))) / nfu if nfu > 0 else 0.0        # eps variants
  +        Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
  +   or   Jfu = self.ops._jC(u, fu)                                                # exact variant (e kept for the S2 floor)
Usage: python e8b_step1b.py --variants prod exact eps1e-5 eps1e-6 eps1e-8 eps1e-9
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e8b_toy as TOY
from e8b_toy import P, S6, S8, WK, jax, jnp
import e8_formulas as FM
from e8_scheme import _n2, f_
import e8b_step1 as B1

OUT = os.path.join(TOY.E8B, "results", "step1b")
MULTS = B1.MULTS


def ref_traj_kahan(cx, u0, T, h, k):
    """Same RK3 (SSP-RK3, the e6_core.make_rk3 method written in increment form u + dt/6 (k0 + k1 + 4 k2)) with the
    state accumulated in compensated (TwoSum) arithmetic, so the reference's own round-off does not grow with the number
    of fine steps.  Returns the same structure as e8b_step1.ref_traj."""
    f = cx.ops.RC.f

    def step(hi, lo, dt):
        k0 = f(hi + lo)
        k1 = f(hi + (lo + dt * k0))
        k2 = f(hi + (lo + 0.25 * dt * (k0 + k1)))
        inc = (dt / 6.0) * (k0 + k1 + 4.0 * k2)
        s = hi + inc
        bb = s - hi
        err = (hi - (s - bb)) + (inc - bb)
        lo = lo + err
        s2 = s + lo
        lo = lo - (s2 - s)
        return s2, lo
    stepj = jax.jit(step)
    out = {}
    for kk in (k, k // 2, k // 4):
        hi, lo = u0, jnp.zeros_like(u0)
        traj = [u0]
        for j in range(T):
            for _ in range(kk):
                hi, lo = stepj(hi, lo, h / kk)
            traj.append(S6.sync(hi + lo))
        out[kk] = traj
    return out


def make_step(slope, eps=None, zeroL=False):
    class StepV(S8.Step8):
        def __init__(self, cx, hist, dt, c):
            super().__init__(cx, hist, dt, c)
            if zeroL:
                self.L = S6.Lop(self.ops, self.un, "zero")

        def Geval(self, u, F):
            if slope == "fd" and eps is None:
                return S8.Step8.Geval(self, u, F)                 # production, untouched
            fu = self.f(u)
            nfu = f_(_n2(fu))
            e = (S8.EPS_C if eps is None else eps) * (1.0 + f_(_n2(u))) / nfu if nfu > 0 else 0.0
            if slope == "exact":
                self.nf += 1
                Jfu = self.ops._jC(u, fu)
            else:
                Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
            N, Nd = FM.NNd(self.L, u, fu, Jfu)
            lhs = FM.Lhs8(self.L, self.dt, u, N, Nd)
            return F - lhs, {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e}
    return StepV


def parse(v):
    zeroL = v.startswith("L0")
    core = v[3:] if zeroL and v.startswith("L0_") else ("prod" if zeroL else v)
    if core == "prod":
        return make_step("fd", None, zeroL)
    if core == "exact":
        return make_step("exact", None, zeroL)
    if core.startswith("eps"):
        return make_step("fd", float(core[3:]), zeroL)
    raise ValueError(v)


def run_step(cls, cx, hist, dt):
    st = cls(cx, hist, dt, P.cfg(P.NEW, arm="T9", outer_cap=50))
    u1, f1, _, info = st.run(phase_diag=False)
    return u1, f1, {"status": info["status"], "passes": info["m_outer"], "capped": bool(info["capped"]),
                    "stalled": bool(info["stalled"]), "G_final_over_G0": info["G_final_over_G0"]}


def delta_ndot(cx, u, eps_list):
    """dNdot = |Ndot_FD - Ndot_exact| / |Ndot_exact| at u (L = J_G(u)), plain L2 and scheme norm."""
    L = S6.Lop(cx.ops, u, "exact")
    fu = cx.ops._f(u)
    nfu = f_(_n2(fu))
    Jex = cx.ops._jC(u, fu)
    Nd_ex = Jex - L(fu)
    nrm = S6.Norm(u)
    out = {"norm_Ndot_exact_l2": f_(_n2(Nd_ex)), "norm_Ndot_exact_scheme": nrm(Nd_ex)}
    for c in eps_list:
        e = c * (1.0 + f_(_n2(u))) / nfu
        Jfd = (cx.ops._f(u + e * fu) - fu) / e
        out["%g" % c] = {"e": e, "rel_l2": f_(_n2(Jfd - Jex)) / f_(_n2(Nd_ex)),
                         "rel_scheme_norm": nrm(Jfd - Jex) / nrm(Nd_ex)}
    return out


def main():
    global MULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["prod", "exact", "eps1e-5", "eps1e-6", "eps1e-8", "eps1e-9"])
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--tag", default="slope")
    ap.add_argument("--kahan", action="store_true", help="compensated-summation reference march")
    ap.add_argument("--mults", type=int, nargs="+", default=list(MULTS))
    a = ap.parse_args()
    t_start = time.time()
    cx = TOY.FakeCtx(0.05)
    h, u0, T, k = cx.S.h_rk3, cx.S.u, a.T, a.k
    MULTS = tuple(a.mults)
    B1.MULTS = MULTS
    tr = (ref_traj_kahan if a.kahan else B1.ref_traj)(cx, u0, T, h, k)
    Rend, nend, eA_end, eB_end = B1.ref_at(tr, k, T)
    res = {"reference": "RK3 at h/%d, Richardson p=3 against h/%d%s" % (k, k // 2, " (compensated summation)" if a.kahan else ""),
           "mults": list(MULTS), "h_rk3": h, "T_end_over_h": T,
           "ref_global_estA": eA_end, "ref_global_estB": eB_end, "variants": {}}
    jn = max(8, max(MULTS))
    res["delta_Ndot_at_u_n_t0+8h"] = delta_ndot(cx, B1.richardson(tr, k, jn), [1e-5, 1e-6, 1e-7, 1e-8, 1e-9])
    print(json.dumps(res["delta_Ndot_at_u_n_t0+8h"], indent=1), flush=True)
    for v in a.variants:
        cls = parse(v)
        loc = {}
        for m in MULTS:
            hist = cx.start_hist(B1.richardson(tr, k, jn - m), B1.richardson(tr, k, jn))
            u1, _, si = run_step(cls, cx, hist, m * h)
            R, nrm, eA, eB = B1.ref_at(tr, k, jn + m)
            loc[str(m)] = dict(si, err=nrm(u1 - R), ref_estA=eA, ref_estB=eB)
        glob = {}
        for m in MULTS:
            hist = cx.start_hist(u0, B1.richardson(tr, k, m))
            steps, u = [], None
            for _ in range(T // m - 1):
                u1, f1, si = run_step(cls, cx, hist, m * h)
                steps.append(si)
                if not bool(S6._isfin(u1)):
                    break
                hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1,
                        "fn": f1}
                u = u1
            fin = u is not None and len(steps) == T // m - 1
            glob[str(m)] = {"err_end": nend(u - Rend) if fin else None, "steps": T // m - 1,
                            "passes_mean": float(np.mean([s["passes"] for s in steps])),
                            "passes_max": max(s["passes"] for s in steps),
                            "n_capped": sum(s["capped"] for s in steps), "n_stalled": sum(s["stalled"] for s in steps),
                            "n_not_ok": sum(s["status"] != "ok" for s in steps),
                            "n_nonfinite": sum(s["status"] == "nonfinite" for s in steps) + (0 if fin else 1)}
        lerr = {s: loc[s]["err"] for s in loc}
        gerr = {s: glob[s]["err_end"] for s in glob}
        res["variants"][v] = {"local": loc, "local_slopes": B1.slopes(lerr), "global": glob,
                              "global_slopes": B1.slopes(gerr)}
        print(v, "local", [loc[s]["err"] for s in loc], B1.slopes(lerr), flush=True)
        print(v, "global", [glob[s]["err_end"] for s in glob], B1.slopes(gerr), flush=True)
    res["wall_s"] = time.time() - t_start
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "step1b_%s.json" % a.tag)
    with open(p + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)
    print("->", p)


if __name__ == "__main__":
    main()
