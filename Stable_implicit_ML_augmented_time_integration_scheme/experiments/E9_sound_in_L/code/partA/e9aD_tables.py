"""E9 Part A2 (DIAGNOSTIC arm) + A2.5 tables.  Pure python + numpy (no jax).
    python e9aD_tables.py [partA_entries] [partA_diag_entries] [out.md]
Converged step = status ok, not capped, not stalled (e8_worker.run_march definition).  Amplitude ratio of step k =
a_k / a_{k-1} (e8_worker.wave_amp), averaged over CONVERGED steps only.  Scalar rho = max |root| of the new scheme's
scalar model e8_formulas.scalar_roots(z_L = 0, z_N = z) (read-only import).  Slope = FD (c = 1e-7) everywhere.
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
EXPS = os.path.dirname(E9)
sys.path.insert(0, HERE)
from e9a_gpu import ytag  # noqa: E402
from e9aD_gpu import CELLS, ORDER, X_STATES  # noqa: E402

ENT_A = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E9, "results", "partA", "entries")
ENT_D = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E9, "results", "partA_diag", "entries")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(E9, "results", "partA_diag", "tables_diag.md")
sys.path.insert(0, os.path.join(EXPS, "E8_implicit_slope_first_march", "code"))
try:
    import e8_formulas as FM

    def rho(z):
        return float(max(abs(r) for r in FM.scalar_roots(0.0, z)))
except Exception as ex:                                     # noqa: BLE001
    print("scalar model unavailable: %s" % ex)

    def rho(z):
        return float("nan")


def ld(d, eid):
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def conv_stats(row):
    if row is None:
        return None
    if "steps" not in row:
        return {"status": row.get("status")}
    a_prev = row.get("wave_amp0")
    rat, gf = [], []
    for s in row["steps"]:
        a = s.get("wave_amp")
        if s.get("converged") and a is not None and a_prev:
            rat.append(a / a_prev)
        if s.get("G_final_over_G0") is not None:
            gf.append(s["G_final_over_G0"])
        if a is not None:
            a_prev = a
    return {"n_conv": sum(1 for s in row["steps"] if s.get("converged")), "done": len(row["steps"]),
            "ratio": (statistics.mean(rat), min(rat), max(rat)) if rat else None,
            "gf_med": statistics.median(gf) if gf else None, "gf_max": max(gf) if gf else None,
            "status": row.get("status")}


def fmt(s):
    if s is None:
        return "missing", "-", "-"
    if "n_conv" not in s:
        return str(s.get("status")), "-", "-"
    r = "%.4f [%.4f, %.4f]" % s["ratio"] if s["ratio"] else "none converged"
    c = "%d/%d%s" % (s["n_conv"], 20, "" if s["done"] == 20 else " (%d done, %s)" % (s["done"], s["status"]))
    g = "%.1e / %.1e" % (s["gf_med"], s["gf_max"]) if s["gf_med"] is not None else "-"
    return r, c, g


L = ["# E9 Part A2: DIAGNOSTIC arm (not a production rule change) and A2.5", "",
     "Slope = FD (c = 1e-7); production norm; new scheme = E8 production configuration.  Diagnostic caps: 50 passes / "
     "300 inner iterations, FGMRES restart 30, S0 tolerances unchanged.  Production caps: 10 / 100, restart 10.", "",
     "## 1. Amplitude ratio over converged steps only: production caps vs diagnostic caps", "",
     "| n | y | M | production: ratio (converged steps) | production: converged | production: final abs(G)/abs(G0) "
     "median / max | diagnostic: ratio (converged steps) | diagnostic: converged | diagnostic: final abs(G)/abs(G0) "
     "median / max | RK3 reference ratio (mean) |", "|---|---|---|---|---|---|---|---|---|---|"]
for n in ORDER:
    for y in CELLS[n]:
        pa = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        di = ld(ENT_D, "D|diag|n%d|y%s" % (n, ytag(y)))
        rr = [s["amp_ratio_ref"] for s in (pa or {}).get("per_step", []) if s.get("amp_ratio_ref") is not None]
        M = (pa or di or {}).get("M")
        L.append("| %d | %g | %s | %s | %s | %s | %s | %s | %s | %s |" % ((n, y, "%.3f" % M if M else "-") + fmt(conv_stats(pa))
                                                                      + fmt(conv_stats(di)) + (
            "%.4f" % statistics.mean(rr) if rr else "-",)))
L.append("")
L.append("4-cell wave, production caps re-marched in this job with the projection (same start history; check against "
         "Part A):\n")
L.append("| y | ratio (converged steps) | converged | final abs(G)/abs(G0) median / max |")
L.append("|---|---|---|---|")
for y in CELLS[4]:
    L.append("| %g | %s | %s | %s |" % ((y,) + fmt(conv_stats(ld(ENT_D, "D|prod|n4|y%s" % ytag(y))))))
L.append("")

# ------------------------------------------------------------------------------------------------ 2
L += ["## 2. Scalar prediction from the actual operator eigenvalue of the seeded mode", "",
      "z = M * z1, z1 = Ritz value of h_RK3 (J - L) closest to the seeded mode (Arnoldi from the seeded perturbation, "
      "real part included); rho = new scheme's scalar rho at z (z_L = 0).", "",
      "| n | k (Arnoldi vectors) | z1 (Re, Im) | Ritz residual |", "|---|---|---|---|"]
z1s = {}
for n in ORDER:
    r = ld(ENT_D, "D|arn|n%d" % n)
    b = ld(ENT_A, "A1|build|n%d" % n)
    if b:
        z1s[n] = {"2 (Part A build)": complex(*b["z1_arnoldi"])}
        L.append("| %d | 2 (Part A build) | (%.5f, %.5f) | %.1e |" % (n, b["z1_arnoldi"][0], b["z1_arnoldi"][1],
                                                                    b["arnoldi_residual"]))
    if r and "arnoldi" in r:
        for k, d in r["arnoldi"].items():
            z1s.setdefault(n, {})[k] = complex(*d["seeded"])
            L.append("| %d | %s | (%.5f, %.5f) | %.1e |" % (n, k, d["seeded"][0], d["seeded"][1], d["seeded_residual"]))
L.append("")
L.append("| n | y | M | rho at z = i M y1_lin (formula) | rho at z = M z1 (2 vec) | rho at z = M z1 (8 vec) | measured, "
         "diagnostic, converged steps | measured, production, converged steps | RK3 reference |")
L.append("|---|---|---|---|---|---|---|---|---|")
for n in ORDER:
    b = ld(ENT_A, "A1|build|n%d" % n)
    for y in CELLS[n]:
        pa = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        if not b or not pa:
            continue
        M = pa["M"]
        zs = z1s.get(n, {})
        r8 = rho(M * zs["8"]) if "8" in zs else float("nan")
        rr = [s["amp_ratio_ref"] for s in pa.get("per_step", []) if s.get("amp_ratio_ref") is not None]
        sd, sp = conv_stats(ld(ENT_D, "D|diag|n%d|y%s" % (n, ytag(y)))), conv_stats(pa)
        L.append("| %d | %g | %.3f | %.4f | %.4f | %.4f | %s | %s | %s |" % (
            n, y, M, rho(1j * M * b["y1_lin"]), rho(M * complex(*b["z1_arnoldi"])), r8,
            fmt(sd)[0], fmt(sp)[0], "%.4f" % statistics.mean(rr) if rr else "-"))
L.append("")

# ------------------------------------------------------------------------------------------------ 3
L += ["## 3. Where the growth lives: projection on the seeded wavevector (+-kx, 0, 0) vs the rest", "",
      "Scaled perturbation (rho/rho0, m/(rho0 c0), E/(p0/(gamma-1)), mean removed), Fourier energy.  a_seed, a_rest = "
      "root energies; ratios per step.", ""]
for tag, eid in (("production caps", "D|prod|n4|y2"), ("diagnostic caps", "D|diag|n4|y2"),
                 ("production caps", "D|prod|n4|y1p5"), ("diagnostic caps", "D|diag|n4|y1p5")):
    r = ld(ENT_D, eid)
    L.append("### 4-cell wave, y = %s, %s\n" % (eid.split("|y")[1].replace("p", "."), tag))
    if not r or "steps" not in r:
        L.append("%s\n" % ("missing" if r is None else r.get("status")))
        continue
    L.append("| step | converged | passes | final abs(G)/abs(G0) | a_seed | a_seed ratio | a_rest | a_rest ratio | "
             "a_rest / a_seed | largest non-seeded wavevector (cells/wavelength, amp) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    pv = r["proj0"]
    L.append("| 0 | - | - | - | %.3e | - | %.3e | - | %.3e | %s |" % (pv["a_seed"], pv["a_rest"], pv["a_rest"] / pv["a_seed"],
                                                                     pv["top_rest"][0]["k"]))
    for s in r["steps"]:
        pj = s.get("proj")
        if not pj:
            L.append("| %d | %s | %d | %s | non-finite | | | | | |" % (s["step"], s["converged"], s["passes"],
                                                                       s["G_final_over_G0"]))
            break
        t = pj["top_rest"][0]
        L.append("| %d | %s | %d | %s | %.3e | %.3f | %.3e | %.3f | %.3e | %s (%s, %.2e) |" % (
            s["step"], "yes" if s["converged"] else ("capped" if s["capped"] else ("stalled" if s["stalled"] else "no")),
            s["passes"], "%.1e" % s["G_final_over_G0"] if s["G_final_over_G0"] is not None else "-", pj["a_seed"],
            pj["a_seed"] / pv["a_seed"], pj["a_rest"], pj["a_rest"] / max(pv["a_rest"], 1e-300),
            pj["a_rest"] / max(pj["a_seed"], 1e-300), t["k"], "%.2f" % t["cells_per_wavelength"]
            if t["cells_per_wavelength"] else "-", t["amp"]))
        pv = pj
    L.append("")

# ------------------------------------------------------------------------------------------------ 4
L += ["## 4. Cap check: M_cap = 2 sqrt2 / max|Im| (pure imaginary) and Re a(M z_d) = 0 (real part included)", "",
      "a(z) = 1 - (29/48) z + z^2/8 (inner operator of the new scheme's scalar model at z_L = 0); z_d = largest-abs(Im) "
      "Ritz value of h_RK3 (J - L) on the wave state (Part A acoustic-extremes entry, 40 vectors, random start).", "",
      "| n | z_d (Re, Im) | Ritz rel. residual | M where Re a = 0, pure imaginary | M where Re a = 0, real part included "
      "| measured: first M with > 50 inner its | measured: first M with > 50 inner its on >= half the steps |",
      "|---|---|---|---|---|---|---|"]
for n in (16, 8, 4):
    r = ld(ENT_A, "A3|WAVEn%d_64" % n)
    if not r or "routes" not in r:
        continue
    d = r["routes"]["FD"]["max_im"]
    x, yv = d["lambda"][0], abs(d["lambda"][1])
    m_im = 2 * math.sqrt(2) / yv
    qa, qb, qc = (x * x - yv * yv) / 8.0, -(29.0 / 48.0) * x, 1.0      # Re a(M z) = qa M^2 + qb M + qc
    disc = qb * qb - 4 * qa * qc
    roots = sorted(m for m in ((-qb + s * math.sqrt(disc)) / (2 * qa) for s in (1, -1)) if m > 0) if disc >= 0 and qa != 0 else []
    first, half = None, None
    for y in sorted(set([0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])):
        pa = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        if not pa or "per_step" not in pa:
            continue
        k = sum(1 for p in pa["per_step"] if p["over50"])
        if k and first is None:
            first = pa["M"]
        if k >= 0.5 * len(pa["per_step"]) and half is None:
            half = pa["M"]
    L.append("| %d | (%.3f, %.3f) | %.2f | %.3f | %s | %s | %s |" % (n, x, yv, d["rel_residual"], m_im,
                                                                 "%.3f" % roots[0] if roots else "none",
                                                                 "%.3f" % first if first else "-",
                                                                 "%.3f" % half if half else "-"))
L.append("")

# ------------------------------------------------------------------------------------------------ A2.5
L += ["## A2.5. Deciding-run states: Arnoldi from a random and a checkerboard start; acoustic CFL of h_RK3", "",
      "| state | start | largest abs(Im) (Re, Im) | rel. res. | largest abs(Re) (Re, Im) | rel. res. | largest abs(lambda) | "
      "rel. res. |", "|---|---|---|---|---|---|---|---|"]
for st, gr, Ms in X_STATES:
    r = ld(ENT_D, "X|%s_%d" % (st, gr))
    if not r or "arnoldi" not in r:
        L.append("| %s_%d | %s | | | | | | |" % (st, gr, "missing" if r is None else r.get("status")))
        continue
    for nm, a in r["arnoldi"].items():
        L.append("| %s_%d | %s | (%.4g, %.4g) | %.2e | (%.4g, %.4g) | %.2e | %.4g | %.2e |" % (
            st, gr, nm, a["max_im"]["lambda"][0], a["max_im"]["lambda"][1], a["max_im"]["rel_residual"],
            a["max_re"]["lambda"][0], a["max_re"]["lambda"][1], a["max_re"]["rel_residual"], a["max_abs"]["abs"],
            a["max_abs"]["rel_residual"]))
L.append("")
L.append("| state | h_RK3 | acoustic CFL per direction (x, y, z) | diagonal (sum over directions) | max abs(Im) over "
         "starts (incl. Part A) | y_max = M max abs(Im) | > 2 sqrt2 = 2.828? |")
L.append("|---|---|---|---|---|---|---|")
for st, gr, Ms in X_STATES:
    r = ld(ENT_D, "X|%s_%d" % (st, gr))
    if not r or "arnoldi" not in r:
        continue
    a3 = ld(ENT_A, "A3|%s_%d" % (st, gr))
    mim = r["max_abs_im_over_starts"]
    if a3 and "routes" in a3:
        mim = max([mim] + [abs(v["max_im"]["lambda"][1]) for v in a3["routes"].values()])
    L.append("| %s_%d | %.4g | %s | %.3f | %.4g | %s | %s |" % (
        st, gr, r["h_rk3"], ", ".join("%.3f" % c for c in r["acoustic_CFL_per_direction"]), r["acoustic_CFL_diagonal_sum"],
        mim, ", ".join("M=%d: %.3f" % (M, M * mim) for M in Ms),
        ", ".join("M=%d: %s" % (M, "yes" if M * mim > 2 * math.sqrt(2) else "no") for M in Ms)))
L.append("")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT + ".tmp", "w", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
os.replace(OUT + ".tmp", OUT)
print("wrote %s" % OUT)
