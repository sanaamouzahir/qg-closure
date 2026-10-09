"""E28 T7: dissipation-matched L_ac - constant-coefficient symbols (no march).

Definition set = T0's surviving set (code/t0_symbols.py DEFAULT, imported, not edited).  ONE change from the T0 baseline
per candidate: the derivative inside L_ac.  With the Fourier symbols s6, d6 of t0_symbols:
  base : L_ac = -(i s6/dx) Ahat                                   (T0: central-6, no dissipation)
  (a)  : L_ac = -(i s6/dx) Ahat - (d6/dx) |Ahat|                  (linear-weight upwind-5 flux-split derivative of the
         operator's OWN flux Ahat x, Roe dissipation |Ahat| = R|Lambda|R^-1 of Ahat; at w = 0, F2: = J exactly)
  (b)  : L_ac = -(i s6/dx) Ahat - (d6/dx) |A_J|                   (central-6 + J's dissipation: |A_J| = Roe |A| of the
         Euler Jacobian at the operator's velocity: u for F2 / F3-F2, 0 for F1 / F3-F1.  Scale: exactly J's d6, i.e.
         -(d6/dx)|A| = |A| dx^5 D^6 / 60 (since d6 = -(1/60) x symbol of the 6th undivided difference))
  (c)  : L_ac = -(i s6/dx) Ahat - (d6/dx) rho I                   (scalar Rusanov-type matched term, rho = spectral
         radius of Ahat: c_e at rest (F1), |u| + c_e boosted (F2); c_e^2 = w cT^2 + (1-w)(gamma-1)((1-w)h + w e))
  (cJ) : as (c) with rho = J's spectral radius c + |u| (F2) / c (F1)   [sub-variant of (c), labelled]
F3 = F3-adiabatic per ruling 1 (w = 0 in B, heat only through X): B = dt L_ac(candidate) at w = 0.
Number: min over theta in (0, pi] (1024 points) of min Re eig(M^-1 A), plus max|eig| and spread (as T0).
Usage: python t7_symbols.py -> results/T7/T7_symbols.json + T7_symbols.md"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
import t0_symbols as T0  # noqa: E402  (read-only)
import e28_weights as WTS  # noqa: E402

E28 = os.path.dirname(HERE)
RES = os.path.join(E28, "results", "T7")
CANDS = ("base", "a", "b", "c", "cJ")
FORMS = ("F1", "F2", "F3/F1", "F3/F2")
MACHS = (0.0, 0.3, 0.7)
RHS = (0, 30, 1000)
CFLS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def diss_matrix(sym, Ah, kind, cand):
    if cand == "base":
        return np.zeros((3, 3))
    if cand == "a":
        return T0.absA(Ah)
    if cand == "b":
        uJ = sym.u if kind == "F2" else 0.0
        return T0.absA(T0.euler_A(uJ, sym.gam, sym.rho, sym.p))
    if cand == "c":
        return np.max(np.abs(np.linalg.eigvals(Ah))) * np.eye(3)
    if cand == "cJ":
        return (sym.c + (abs(sym.u) if kind == "F2" else 0.0)) * np.eye(3)
    raise ValueError(cand)


class Sym7(T0.Sym):
    cand = "base"

    def Bsym(self, th, dt, kind, w):
        Ah = self.Ahat(dt, kind, w)
        Dm = diss_matrix(self, Ah, kind, self.cand)
        return dt * (-(1j * T0.s6(th) / T0.DXS)[:, None, None] * Ah[None]
                     - (T0.d6(th) / T0.DXS)[:, None, None] * Dm[None])

    def ops(self, th, dt, kind, w=None):
        Jt, Lt = self.J(th), self.L(th)
        X = dt * Lt
        ws = self.ws
        E, W1, Wd = T0.pv(ws.E, X), T0.pv(ws.Wnp1, X), T0.pv(ws.Wd, X)
        A = E - dt * W1 @ Jt - dt * dt * Wd @ Jt @ (Jt + Lt)
        Bm = self.Bsym(th, dt, kind, w)
        I = np.broadcast_to(np.eye(3), Bm.shape)
        mu = I - ws.a1 * Bm + ws.a2 * Bm @ Bm
        Alin = E - W1 @ Bm - Wd @ Bm @ (X + Bm)
        return A, E, mu, Alin


def grid(cands=CANDS, machs=MACHS, rhs=RHS, cfls=CFLS, forms=FORMS):
    out = {}
    for cd in cands:
        for m in machs:
            for r in rhs:
                st = Sym7(m, r)
                st.cand = cd
                for c in cfls:
                    for f in forms:
                        out["%s|%g|%g|%g|%s" % (cd, m, r, c, f)] = st.number(c, f)
    return out


def checks():
    """Identities: base == T0 surviving table; (a) at w=0 F2 == J (F3/F2(a) == 1 exactly: A_lin == A); F1 == F2 at rest;
    the dissipation scale: -(d6/dx) == (1/60) x (6th undivided difference symbol)/dx."""
    out = {}
    th = np.linspace(0, np.pi, 257)[1:]
    d6sym = (2 * np.cos(th) - 2) ** 3
    out["d6_vs_delta6_over_60"] = float(np.max(np.abs(-T0.d6(th) - d6sym / 60.0)))
    t0t = json.load(open(os.path.join(E28, "results", "T0", "T0_tables.json")))["surviving"]
    worst = 0.0
    for m in MACHS:
        for r in RHS:
            st = Sym7(m, r)
            for c in T0.CFLS:
                for f in FORMS:
                    worst = max(worst, abs(st.number(c, f)["minre"] - t0t["%g|%g|%g|%s" % (m, r, c, f)]["minre"]))
    out["base_vs_T0_table_maxdiff"] = worst
    # (a), F2 kind, w = 0: B == dt J
    e = 0.0
    for m in MACHS:
        st = Sym7(m, 0)
        st.cand = "a"
        dt = st.dt_of(8)
        e = max(e, float(np.max(np.abs(st.Bsym(th, dt, "F2", 0.0) - dt * st.J(th)))))
    out["a_F2_w0_minus_dtJ"] = e
    return out


def fmt(v):
    return T0.fmt(v)


def md_tables(g, key="minre", cands=CANDS, title=""):
    md = ["## " + title, ""]
    for m in MACHS:
        md += ["### Mach %g (cell = %s)" % (m, " / ".join(FORMS)), "",
               "| r_h | cand | " + " | ".join("%g" % c for c in CFLS) + " |", "|---|---|" + "---|" * len(CFLS)]
        for r in RHS:
            for cd in cands:
                md.append("| %g | %s | " % (r, cd) + " | ".join(
                    " / ".join(fmt(g["%s|%g|%g|%g|%s" % (cd, m, r, c, f)][key]) for f in FORMS) for c in CFLS) + " |")
        md.append("")
    return md


def main():
    t0 = time.perf_counter()
    os.makedirs(RES, exist_ok=True)
    ws = WTS.WeightSet.from_env()
    chk = checks()
    print("checks", chk, flush=True)
    g = grid()
    out = {"doc": __doc__, "weights": ws.name, "checks": chk, "grid": g, "wall_s": time.perf_counter() - t0}
    json.dump(out, open(os.path.join(RES, "T7_symbols.json"), "w"), indent=0)
    hdr = ["# E28 T7 symbol tables (code/t7_symbols.py), weight set %s" % ws.name, "",
           "Constant-coefficient 1D symbols, T0's surviving definition set; CFL = (c+|u|) dt/dx. ONE change per "
           "candidate (the derivative inside L_ac): base = central-6 (T0); a = upwind-5 flux-split with |Ahat|; "
           "b = central-6 + J's |A| d6; c = central-6 + rho I d6 (rho = spectral radius of Ahat); cJ = same with "
           "rho = c+|u| (J's). F3/F1, F3/F2 = F3-adiabatic (w = 0 in B).", "",
           "Checks: %s" % json.dumps(chk), ""]
    md = hdr + md_tables(g, "minre", title="min Re eig(M^-1 A)") + md_tables(g, "maxabs", title="max |eig|") \
        + md_tables(g, "spread", title="spread max|eig|/min|eig|")
    open(os.path.join(RES, "T7_symbols.md"), "w", encoding="utf-8").write("\n".join(md))
    print("done %.1f s" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
