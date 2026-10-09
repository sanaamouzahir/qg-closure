"""E7 task C report (pure python): report/E7_spectra.md (+ .json) from results/entries/E7Z__*.json.
    python e7_zreport.py
z_N = dt (J - L), z_L = dt L at the saved state u of each case, dt = m h_RK3 (m = 20, 30).  J = Jacobian of the full f
(lane limiters, heater), L = heat Jacobian, both at u.  Primary route: one-sided FD products (eps = 1e-7 (1+|u|)/|v|);
second route: AD JVPs (stable tangent for f), the route of the earlier measured spectra.  Statistics over ALL Ritz
values of a 60-step Arnoldi run (Ritz values approximate the extreme eigenvalues; interior ones are not claimed).
Earlier measured spectra (READ-ONLY; same states): E2 M4 (B2, H1), E4 L7 M4 (Q1a), E4 L4 M4 (TGVr 64), E6b SPEC
(TGVr 128): z_N = top-10 Ritz of the convection+viscosity Jacobian J_E (stable tangent), z_L = power iteration on J_G;
the 30x values are 1.5 x the 20x values (exact scaling)."""
import glob
import json
import math
import os

import e7_paths as P


def fmt(x, f="%.3g"):
    if x is None:
        return "-"
    if isinstance(x, float):
        return str(x) if not math.isfinite(x) else f % x
    return str(x)


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def earlier(st, g, m):
    """(max|z_N|, max|Im z_N|, min Re z_N, z_L) from the earlier measured spectra at multiple m (20 or 30)."""
    m0, sc = (20, 1.0) if m == 20 else (20, 1.5)
    src = P.STATE_SOURCE.get(st, "e2")
    if st == "H1":
        src = "e2"
    if (st, g) == ("TGVr", 128):
        d = load(os.path.join(P.E6B_ENTRIES, "SPEC__TGVr_128.json"))
        try:
            z = d["row"]["z"][str(m)]
            zn = [complex(a, b) for a, b in z["z_N"]]
            return (max(abs(x) for x in zn), max(abs(x.imag) for x in zn), min(x.real for x in zn), z["z_L"],
                    "E6b SPEC (60-step Arnoldi J_E, power J_G) at %dx" % m)
        except Exception:
            return None
    if src == "e2":
        base, pre = P.E2_ENTRIES, ""
    else:
        base = os.path.join(P.E4_ROOT, "results", "L7" if src == "e4L7" else "L4", "entries")
        pre = "L7__" if src == "e4L7" else "L4__"
    dN = load(os.path.join(base, "%sM4__%s__%d__E__on__zN_stable_tangent__%d.json" % (pre, st, g, m0)))
    dL = load(os.path.join(base, "%sM4__%s__%d__G__on__zL__%d.json" % (pre, st, g, m0)))
    try:
        zn = [sc * complex(a, b) for a, b in dN["row"]["count_detail"]["z10"]]
        zl = sc * float(dL["row"]["count_detail"]["z_re"])
        return (max(abs(x) for x in zn), max(abs(x.imag) for x in zn), min(x.real for x in zn), zl,
                "%s M4 at 20x%s" % ("E2" if src == "e2" else "E4 " + pre[:2], "" if m == 20 else " x 1.5"))
    except Exception:
        return None


def main():
    L = ["# E7 task C: extreme eigenvalues z_N = dt (J - L) and z_L = dt L", "", __doc__.split("\n", 2)[2], "",
         "Ratios are to the band |z_N| = 3 and 5 named in the question (does any case put wave modes above 3-5?).", "",
         "| case | grid | dt / h_RK3 | max abs z_N (FD) | max abs Im z_N (FD) | min Re z_N (FD) | max abs z_N / 3, / 5 | "
         "max abs Im z_N / 3, / 5 | max abs z_N (AD route) | max abs Im z_N (AD route) | max abs z_L (FD Arnoldi) | "
         "min Re z_L | earlier: max abs z_N, max abs Im z_N, min Re z_N, z_L (source) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    js = []
    checks = []
    for st, g in P.Z_STATES:
        d = load(P.entry_path("E7Z|%s" % P.sg(st, g)))
        if d is None:
            L.append("| %s | %d | - | not recorded yet |  |  |  |  |  |  |  |  |  |" % (P.Z_DESC[st], g))
            continue
        r = d["row"]
        if r.get("status") != "ok":
            L.append("| %s | %d | - | status %s |  |  |  |  |  |  |  |  |  |" % (P.Z_DESC[st], g, r.get("status")))
            continue
        S = r["summary"]
        for m in r["mults"]:
            n = (S.get("N_fd") or {}).get(str(m)) or {}
            a = (S.get("N_jvp") or {}).get(str(m)) or {}
            l = (S.get("L_fd") or {}).get(str(m)) or {}
            ea = earlier(st, g, m)
            es = ("%s, %s, %s, %s (%s)" % (fmt(ea[0]), fmt(ea[1]), fmt(ea[2]), fmt(ea[3]), ea[4])) if ea else "-"
            L.append("| %s | %d | %d | %s | %s | %s | %s, %s | %s, %s | %s | %s | %s | %s | %s |" % (
                P.Z_DESC[st], g, m, fmt(n.get("max_abs_z")), fmt(n.get("max_abs_im_z")), fmt(n.get("min_re_z")),
                fmt(n.get("max_abs_z_over_3")), fmt(n.get("max_abs_z_over_5")), fmt(n.get("max_abs_im_z_over_3")),
                fmt(n.get("max_abs_im_z_over_5")), fmt(a.get("max_abs_z")), fmt(a.get("max_abs_im_z")),
                fmt(l.get("max_abs_z")), fmt(l.get("min_re_z")), es))
            js.append({"state": st, "grid": g, "m": m, "N_fd": n, "N_jvp": a, "L_fd": l, "earlier": ea})
        ops = r["ops"]
        sc = (ops.get("N_fd") or {}).get("shift_check") or {}
        pw = (ops.get("N_fd") or {}).get("power") or {}
        ar = (ops.get("N_fd") or {}).get("arnoldi") or {}
        checks.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            P.Z_DESC[st], g, fmt(ar.get("orth_loss")), ar.get("steps"), json.dumps(sc.get("target_ritz")),
            json.dumps(sc.get("lambda_estimate")), sc.get("status"), json.dumps([pw.get("lambda_re"), pw.get("lambda_im")]),
            json.dumps(r.get("cross_check_random_vector"))))
    L += ["", "Checks (eigenvalues in units of 1/time, before the dt factor): Arnoldi orthogonality loss; shift check on "
          "the extreme imaginary part (power iteration on A - sigma I with sigma = Re of the Ritz value of largest |Im|; "
          "estimate = result + sigma; it confirms that value when the estimate matches the target); plain power "
          "iteration; FD vs AD product on one random vector.", "",
          "| case | grid | orth loss | Arnoldi steps | target Ritz (largest Im) | shift-check estimate | status | "
          "power iteration lambda | FD vs AD (random vector, rel l2) |", "|---|---|---|---|---|---|---|---|---|"] + checks
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    for path, txt in ((os.path.join(P.REPORT_DIR, "E7_spectra.md"), "\n".join(L) + "\n"),
                      (os.path.join(P.REPORT_DIR, "E7_spectra.json"), json.dumps(js, indent=1, default=str))):
        tmp = path + ".tmp.%d" % os.getpid()
        with open(tmp, "w") as fh:
            fh.write(txt)
        os.replace(tmp, path)
    print("\n".join(L))



def write(**kw):
    """Driver refresh hook (same call signature as e7_report.write)."""
    main()


if __name__ == "__main__":
    main()
