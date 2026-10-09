"""E27 A4 tables (no jax; CPU end job or laptop): one row per (arm, M) of Taylor-Green 128^3 with linear weights.
    python e27_a4_tables.py [RES] [OUT.md]
Columns: dt as M x h_RK3 and absolute, steps, status, clauses, passes, inner its, error at T = 400 h (scheme norm vs E17's
linear-weight RK3 h/4 reference), order between 10x and 20x at the common end time (log2 e20/e10), raw f calls, wall s,
Krylov calls / L applications / max m / max estimate.  Also copies E26's order-diagnostic table when it exists."""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E27, "results", "A4")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E27, "report", "A4_tables.md")
H = 1.019992646953953e-04
E26_DIAG = os.path.join(os.path.dirname(E27), "E26_linear_weights_fair", "results", "order_diag")


def row(eid):
    p = os.path.join(RES, "entries", eid.replace("|", "__") + ".json")
    try:
        return json.load(open(p))["row"]
    except Exception:
        return None


def fmt(x, f="%.3e"):
    return "-" if x is None else (f % x)


def err_at(r, T):
    e = r.get("errs") or {}
    return e.get(str(T), e.get(T))


def main():
    L = ["# E27 A4 — Taylor–Green 128³, linear weights: exact (Krylov) vs rational weights", "",
         "Case: Taylor–Green 128³, Δx = 1/128, h_RK3 = 1.0200e-4 (heat-limited), t0 = 1.2000250, window 400 h_RK3; "
         "scheme = E26 arm 'gt' (adopted config) with ONE change per arm. Error = scheme norm vs E17's certified "
         "linear-weight RK3 h/4 reference at T = 400 h. Order = log2(e(20×)/e(10×)) at the common end time.", "",
         "| arm | M × h_RK3 (Δt) | steps | status | clauses | passes | inner its | err at 400 h | f raw (steps+start) "
         "| wall s | Krylov calls / L / m max / est max |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    errs = {}
    for arm in ("rat", "kex", "ratu"):
        for M in (10, 20):
            r = row("A4|TGVL_128|x%d|%s" % (M, arm))
            if r is None:
                L.append("| %s | %d (%.3e) | - | pending | | | | | | | |" % (arm, M, M * H))
                continue
            t = r.get("totals") or {}
            e = err_at(r, 400)
            errs[(arm, M)] = e if r.get("completed") else None
            ks = r.get("krylov_stats") or {}
            L.append("| %s | %d (%.3e) | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s / %s |" % (
                arm, M, M * H, t.get("steps_done"), str(r.get("status")) + ("" if r.get("completed") else " (incomplete)"),
                t.get("clauses"), t.get("passes"), t.get("inner_its"), fmt(e), t.get("f_raw_total"),
                fmt(t.get("wall_total_s"), "%.0f"), ks.get("calls"), ks.get("L"), ks.get("m_max"),
                fmt(ks.get("est_max_rel"), "%.1e")))
    L += ["", "| arm | order 10× → 20× |", "|---|---|"]
    for arm in ("rat", "kex", "ratu"):
        a, b = errs.get((arm, 10)), errs.get((arm, 20))
        L.append("| %s | %s |" % (arm, ("%.2f" % math.log2(b / a)) if (a and b) else "-"))
    L += ["", "Errors along the window (every 20 h):", "", "| arm | M | " + " | ".join(str(T) for T in range(40, 401, 40)) + " |",
          "|---|---|" + "---|" * 10]
    for arm in ("rat", "kex", "ratu"):
        for M in (10, 20):
            r = row("A4|TGVL_128|x%d|%s" % (M, arm))
            if r is None:
                continue
            L.append("| %s | %d | " % (arm, M) + " | ".join(fmt(err_at(r, T), "%.2e") for T in range(40, 401, 40)) + " |")
    sm = [row(e) for e in ("SMOKE|KRY|TGVL_128", "SMOKE|STEP|TGVL_128|x20|kex", "SMOKE|STEP|TGVL_128|x20|ratu")]
    L += ["", "## Smoke", "", "```", json.dumps(sm, indent=1, default=str)[:6000], "```"]
    dg = sorted(glob.glob(os.path.join(E26_DIAG, "*.md")))
    if dg:
        L += ["", "## E26 order diagnostic (read-only copy)", ""] + [open(p, encoding="utf-8").read() for p in dg]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:24]))


if __name__ == "__main__":
    main()
