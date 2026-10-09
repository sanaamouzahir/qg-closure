"""E27 A3 read-out tables (laptop): one table per 1D case, every weight arm side by side, from results/A2/*.json.
    python a3_tables.py  ->  ../report/A3_tables.md
Per |x|_max rung: dt as M x h_RK3 and absolute, acoustic CFL, then per arm: error after 20 steps (end time 21 dt), error
with 41 steps of dt/2 to the same end time, pair order log2(e(dt)/e(dt/2)), f calls (20-step march, raw), wall s,
step clauses.  Ladder slope (fixed 20 steps; order = slope - 1) under each arm.  Population: all 128 cells x 3 fields,
scheme norm (production weights of u_0); reference RK4 at h_RK3/32 (self-error vs h/16 and the RK3 h/4 error listed)."""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
RES = os.path.join(E27, "results", "A2")
OUT = os.path.join(E27, "report", "A3_tables.md")
ARMS = ["rational", "rational_u", "exact_u", "krylov_u", "rational_tight", "rational_u_tight", "exact_u_tight",
        "rational_u_tight_kconst", "exact_u_tight_kconst", "rational_u_tight_klin", "exact_u_tight_klin",
        "rational_u_tight_start3d", "exact_u_tight_start3d"]
DESC = {"rational": "running weights, production form, adopted solver",
        "rational_u": "running weights, unmultiplied form (form check), adopted solver",
        "exact_u": "EXACT phi-weights (dense matrix functions), unmultiplied form, adopted solver",
        "krylov_u": "exact weights through the Krylov code of A4 (3D code path check), adopted solver",
        "rational_tight": "running weights, tight solve (floor-limited, tau_in 1e-8)",
        "rational_u_tight": "running weights, unmultiplied, tight solve",
        "exact_u_tight": "exact weights, tight solve",
        "rational_u_tight_kconst": "DIAGNOSTIC constant kappa = kap0 Tmax^3 (kappa(T) nonlinearity removed), running, tight",
        "exact_u_tight_kconst": "DIAGNOSTIC constant kappa, exact weights, tight",
        "rational_u_tight_klin": "DIAGNOSTIC LINEAR heat (constant kappa and T = E/(rho0 c_v) in the heat term: L exact, "
                                 "N = flow only), running weights, tight",
        "exact_u_tight_klin": "DIAGNOSTIC LINEAR heat, exact weights, tight",
        "rational_u_tight_start3d": "DIAGNOSTIC start interval as in 3D (RK3 at h_RK3), running, tight",
        "exact_u_tight_start3d": "DIAGNOSTIC start as in 3D, exact weights, tight"}
NAME = {"ewave": "1D entropy wave with conduction (E13 'spot': rho = 1 + 0.2 exp(-(d/0.05)^2), u = 0.3, p = 0.6)",
        "hpulse": "1D heated pulse (E13 'pulse': p = 0.6 (1 + 0.5 exp(-(d/0.05)^2)), rho = 1, u = 0)"}


def load(case, arm):
    p = os.path.join(RES, "%s_%s.json" % (case, arm))
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, s="%.3e"):
    return "-" if x is None else s % x


def main():
    L = ["# E27 A3 — 1D order read-out: rational (running) vs exact weights", "",
         "N = 128, Δx = 1/128, γ = 5/3, R = 0.6, κ = κ0 T³; κ0 chosen so |x|max = 600 at acoustic CFL 0.5 (heat ratio 478). "
         "Scheme = adopted heat-only step mirrored in 1D (E18 StepA: L = exact heat Jacobian at u_n, sound out of L, 6c "
         "preconditioner, chord at u_n, FD slope 1e-7, SBDF2 exact-L predictor, E1 + guard 1e-3 + ruled fail-safe, caps "
         "10/100, τ_in 3e-2; FGMRES(10) instead of GCRO — declared) with LINEAR reconstruction weights (1/10, 6/10, 3/10). "
         "Start: u_0 and u_1 = u(Δt) from fine RK3 (exact start). Errors: scheme norm, all 128 cells × 3 fields.", ""]
    for case in ("ewave", "hpulse"):
        base = load(case, "rational") or load(case, "exact_u")
        if base is None:
            continue
        L += ["## %s" % NAME[case], "",
              "κ0 = %.4g, h_RK3 = %.4e (heat-limited; h_ac = %.4e), |λ(L_EE)|max = %.4e at u_0." % (
                  base["kap0"], base["h_rk3"], base["h_ac"], base["lambda_max"]), ""]
        arms = [a for a in ARMS if load(case, a)]
        L += ["Arms: " + "; ".join("**%s** = %s" % (a, DESC[a]) for a in arms), ""]
        hdr = "| \\|x\\|max | Δt = M × h_RK3 (abs.) | ac. CFL | " + " | ".join(
            "%s: e(Δt) / e(Δt/2) / order" % a for a in arms) + " |"
        L += [hdr, "|---|---|---|" + "---|" * len(arms)]
        xs = sorted({float(k) for a in arms for k in load(case, a)["cells"]})
        for X in xs:
            key = "%g" % X
            c0 = next((load(case, a)["cells"][key] for a in arms if key in load(case, a)["cells"]), None)
            cells = []
            for a in arms:
                c = load(case, a)["cells"].get(key)
                if c is None:
                    cells.append("pending")
                    continue
                cells.append("%s / %s / %s" % (f(c["full"]["err"], "%.2e"), f((c.get("half") or {}).get("err"), "%.2e"),
                                               f(c.get("order_pair"), "%.2f")))
            L.append("| %g | %.2f × (%.3e) | %.3f | %s |" % (X, c0["dt_over_hRK3"], c0["dt"], c0["acoustic_CFL"],
                                                            " | ".join(cells)))
        L += ["", "Ladder slope over |x| (fixed 20 steps; order = slope − 1):", "",
              "| arm | " + " | ".join("%g→%g" % (xs[i - 1], xs[i]) for i in range(1, len(xs))) + " |",
              "|---|" + "---|" * (len(xs) - 1)]
        for a in arms:
            sl = {(s["from_x"], s["to_x"]): s["order_slope_minus_1"] for s in load(case, a).get("ladder_slopes", [])}
            L.append("| %s | " % a + " | ".join(f(sl.get((xs[i - 1], xs[i])), "%.2f") for i in range(1, len(xs))) + " |")
        L += ["", "Cost and solver (20-step march at Δt): f calls raw / wall s / clauses; reference self-error, RK3 h/4 error:", "",
              "| \\|x\\|max | " + " | ".join(arms) + " | ref self-err (RK4 h/16 vs h/32) | RK3 h/4 err |",
              "|---|" + "---|" * (len(arms) + 2)]
        for X in xs:
            key = "%g" % X
            row = []
            refs = (None, None)
            for a in arms:
                c = load(case, a)["cells"].get(key)
                if c is None:
                    row.append("-")
                    continue
                row.append("%d / %.0f / %s" % (c["full"]["f_calls"], c["full"]["wall_s"], c["full"]["clauses"]))
                refs = (c.get("ref_selferr_rk4_h16_vs_h32"), c.get("rk3_h4_err_vs_ref"))
            L.append("| %g | %s | %s | %s |" % (X, " | ".join(row), f(refs[0], "%.1e"), f(refs[1], "%.1e")))
        L.append("")
    sc = os.path.join(RES, "scalar.json")
    if os.path.exists(sc):
        d = json.load(open(sc))
        L += ["## Scalar model (Prothero–Robinson: u' = λL u + λN u + g(t), exact u = cos(ωt), λL = −1e4)", "",
              "| set | λN | " + " | ".join("x=%g: e20 / pair order" % x for x in (2, 8, 34, 150, 600)) + " |",
              "|---|---|" + "---|" * 5]
        for name, s in d["sets"].items():
            for lam, st in s.items():
                L.append("| %s | %s | " % (name, lam.split("=")[1]) + " | ".join(
                    "%.2e / %s" % (r["err20"], f(r["order_pair"], "%.2f")) for r in st["ladder"]) + " |")
        L.append("")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("written", OUT)


if __name__ == "__main__":
    main()
