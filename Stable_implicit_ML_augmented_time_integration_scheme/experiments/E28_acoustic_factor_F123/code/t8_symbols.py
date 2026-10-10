"""E28 T8 item 1: symbol of candidate (a) with the ADIABATIC sound speed in its Roe dissipation only (variant 'ac':
|Ahat|_c = R diag|u + (lam - u) c/c_e| R^-1, Ahat's heat-consistent eigenvectors kept; central part unchanged).
Same definition set and grid as t7_symbols (T0's surviving set), one change from candidate (a).
Usage: python t8_symbols.py -> results/T8/T8_symbols.json + .md"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import t0_symbols as T0, t7_symbols as T7S, e28_weights as WTS  # noqa
RES = os.path.join(os.path.dirname(HERE), "results", "T8"); os.makedirs(RES, exist_ok=True)
_orig = T7S.diss_matrix


def diss_matrix(sym, Ah, kind, cand):
    if cand != "ac":
        return _orig(sym, Ah, kind, cand)
    lam, R = np.linalg.eig(Ah)
    lam = np.real(lam)
    uu = sym.u if kind == "F2" else 0.0
    ce = np.max(np.abs(lam - uu))
    lam2 = uu + (lam - uu) * sym.c / ce
    return np.real(R @ np.diag(np.abs(lam2)) @ np.linalg.inv(R))


T7S.diss_matrix = diss_matrix          # this process only
CFLS = (1, 4, 8, 12, 16, 24, 32)
FORMS = ("F1", "F2", "F3/F2")


def main():
    t0 = time.perf_counter()
    ws = WTS.WeightSet.from_env()
    g = T7S.grid(cands=("a", "ac"), cfls=CFLS, forms=FORMS)
    chk = {}
    st = T7S.Sym7(0.3, 0); st.cand = "ac"; th = np.linspace(0, np.pi, 65)[1:]
    chk["ac_eq_a_at_w0"] = float(np.max(np.abs(st.Bsym(th, st.dt_of(8), "F2", 0.0) - (lambda s: (setattr(s, "cand", "a"), s.Bsym(th, s.dt_of(8), "F2", 0.0))[1])(T7S.Sym7(0.3, 0)))))
    json.dump({"doc": __doc__, "weights": ws.name, "grid": g, "checks": chk}, open(os.path.join(RES, "T8_symbols.json"), "w"), indent=0)
    md = ["# T8 item 1 symbol (code/t8_symbols.py), weights %s" % ws.name, "", "Check (ac == a at w = 0): %.1e" % chk["ac_eq_a_at_w0"], "",
          "min Re eig(M^-1 A), cell = (a) / (a with adiabatic c in the dissipation); CFL = (c+|u|) dt/dx", ""]
    for f in FORMS:
        md += ["### %s" % f, "", "| Mach | r_h | " + " | ".join("CFL %g" % c for c in CFLS) + " |", "|---|---|" + "---|" * len(CFLS)]
        for m in T7S.MACHS:
            for r in T7S.RHS:
                md.append("| %g | %g | " % (m, r) + " | ".join(" / ".join(T0.fmt(g["%s|%g|%g|%g|%s" % (cd, m, r, c, f)]["minre"]) for cd in ("a", "ac")) for c in CFLS) + " |")
        md.append("")
    open(os.path.join(RES, "T8_symbols.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("done %.0f s" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
