"""t1_report.py -- TEST1_REPORT.md (one page) from test1_by_band.csv only (spec 5 / 7: every number from the csvs).
Reading = spec section 6, applied mechanically to the band 0.6-1, first gate-open iteration, all cases, medians."""
import csv
import math
import os

COLS = ("r_1", "r_5", "r_2", "r_10", "r_AA", "r_AA5", "r_lin", "r_lin_band", "a", "a_mono", "qhat", "cos_e_d",
        "cos_d_dprev", "rho_AA", "sav_AA")
BANDS = ("0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-0.95", "0.95-1", ">=1", "0.6-1", "all")
APPROX = (0.8, 1.25)          # "a approx qhat/(1-qhat)": ratio of medians inside this range (declared tolerance)
COS_ONE = 0.9                 # "cos(e, d_k) approx +1": median >= this (declared tolerance)


def load(out):
    with open(os.path.join(out, "test1_by_band.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    T = {}
    for r in rows:
        T[(r["band"], r["iteration"], r["case"], r["column"])] = r
    return T


def f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not math.isfinite(v) else ("%.3g" % v)


def table(T, it):
    lines = ["| band | n | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 2)]
    for b in BANDS:
        k = (b, it, "all", "a")
        if k not in T:
            continue
        lines.append("| %s | %s | " % (b, T[k]["n_records"]) +
                     " | ".join(f(T.get((b, it, "all", c), {}).get("median")) for c in COLS) + " |")
    return lines


def med(T, c, b="0.6-1", it="first"):
    try:
        return float(T[(b, it, "all", c)]["median"])
    except (KeyError, ValueError):
        return math.nan


def reading(T):
    m = {c: med(T, c) for c in COLS}
    out = []
    out.append(("r_AA <= 0.3", m["r_AA"] <= 0.3, "r_AA = %s" % f(m["r_AA"])))
    out.append(("r_1 >= 0.7 and r_10 >= 0.7", m["r_1"] >= 0.7 and m["r_10"] >= 0.7,
                "r_1 = %s, r_10 = %s" % (f(m["r_1"]), f(m["r_10"]))))
    out.append(("r_lin <= 0.3 (held-out steps)", m["r_lin"] <= 0.3, "r_lin = %s" % f(m["r_lin"])))
    out.append(("r_lin >= 0.7", m["r_lin"] >= 0.7, "r_lin = %s" % f(m["r_lin"])))
    ratio = m["a"] / m["a_mono"] if m["a_mono"] else math.nan
    out.append(("a approx qhat/(1-qhat), cos(e,d_k) approx +1",
                APPROX[0] <= ratio <= APPROX[1] and m["cos_e_d"] >= COS_ONE,
                "a = %s, qhat/(1-qhat) (median per record) = %s, ratio %s; cos(e,d_k) = %s"
                % (f(m["a"]), f(m["a_mono"]), f(ratio), f(m["cos_e_d"]))))
    out.append(("a <= 1, cos(d_k,d_k-1) < 0", m["a"] <= 1.0 and m["cos_d_dprev"] < 0.0,
                "a = %s, cos(d_k,d_k-1) = %s" % (f(m["a"]), f(m["cos_d_dprev"]))))
    return out


def write_report(out, rm):
    T = load(out)
    L = ["# Test 1: geometry of the target on the arm-A records", "",
         "Records %d (first gate-open %d), steps %d. Code commit %s. Runtime %.0f s (pass 1 %.0f s, pass 2 %.0f s). "
         "Q8 seed %d, %d points per record. Identity check: see identity_check.json (passed before this run)."
         % (rm["records"], rm["first"], rm["steps"], rm["commit"], rm["wall_s"], rm["pass1_s"], rm["pass2_s"],
            rm["seed"], rm["n_points"]), "",
         "Medians, all cases. r_lin / r_lin_band: held-out steps (step % 5 == 0) only; r_lin = one fit over all bands, "
         "r_lin_band = the fit of the record's own band. a_mono = qhat/(1-qhat) per record. rho_AA = r_AA qhat; "
         "sav_AA = ln(1/r_AA)/ln(1/qhat). Quartiles in test1_by_band.csv.", "",
         "## First gate-open iteration", ""] + table(T, "first") + \
        ["", "## Later iteration (Q7 not exact here: flagged)", ""] + table(T, "later") + \
        ["", "## Section 6 reading (band 0.6-1, first gate-open, all cases, medians)", "",
         "| result | holds | values |", "|---|---|---|"]
    for name, ok, vals in reading(T):
        L.append("| %s | %s | %s |" % (name, "yes" if ok else "no", vals))
    L += ["", "Tolerances for the two approximate rows (declared, not in the spec): ratio a / (qhat/(1-qhat)) in "
          "[%.2f, %.2f]; cos(e, d_k) >= %.2f." % (APPROX[0], APPROX[1], COS_ONE)]
    with open(os.path.join(out, "TEST1_REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
