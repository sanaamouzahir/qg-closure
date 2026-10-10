"""E27 lane O1 tables: results/O1/entries (fetched) + the A4 reference arms -> report/O1_tables.md.
Per arm: error at 400 h (10x, 20x), order 10->20, raw f calls (steps + start), wall s (steps + start), clauses, passes,
inner its, preconditioner solves; errors along the window; consistency line (order recomputed from the printed errors).
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
O1 = os.path.join(E27, "results", "O1")
A4 = os.path.join(E27, "results", "A4", "entries")
OUT = os.path.join(E27, "report", "O1_tables.md")
DESC = {"rat": "running rational weights (A4; E26 'gt')", "kex": "exact phi-weights by Krylov (A4)"}


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def cells():
    rows = {}
    for arm in ("rat", "kex"):
        for M in (10, 20):
            r = load(os.path.join(A4, "A4__TGVL_128__x%d__%s.json" % (M, arm)))
            if r:
                rows[(arm, M)] = r["row"]
    sets = {}
    for p in glob.glob(os.path.join(O1, "sets", "*.json")):
        d = load(p)
        if d:
            sets[d["name"]] = d
    for p in glob.glob(os.path.join(O1, "entries", "O1__TGVL_128__x*__*.json")):
        r = load(p)
        b = os.path.basename(p)[:-5].split("__")
        rows[(b[3], int(b[2][1:]))] = r["row"]
    return rows, sets


def err_end(r):
    e = r.get("errs") or {}
    if isinstance(e, dict) and "400" in e:
        return e["400"]
    return None


def main():
    rows, sets = cells()
    order = ["rat", "kex"] + [s for _, s in sorted((d.get("order", 1e9), n) for n, d in sets.items())]
    L = ["# E27 lane O1 — candidate weight sets in the 3D cell (Taylor–Green 128³, linear weights)", "",
         "Cell = E27 A4: Δx = 1/128, h_RK3 = 1.0200e-4, t0 = 1.2000250, window 400 h_RK3; scheme = E26 'gt' (adopted) "
         "with ONE change, the weight set (applied cheaply: production Horner form; preconditioner factors follow the "
         "denominator: real 6c factor per real pole, one complex 6c solve per pole pair). Error = scheme norm vs E17's "
         "RK3 h/4 reference at 400 h. Order = log2(e(20×)/e(10×)). f raw = counted f calls (scheme steps + RK3 start); "
         "wall = measured seconds (steps + start).", "",
         "| arm | what | 10× err (1.020e-3, 39 steps) | 20× err (2.040e-3, 19 steps) | order | f raw 10× / 20× | wall s 10× / 20× | clauses 10× ; 20× | passes / inner its 10× ; 20× | prec. solves real+cplx (CG its) 20× |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a in order:
        r10, r20 = rows.get((a, 10)), rows.get((a, 20))
        if not (r10 or r20):
            continue
        e10 = err_end(r10) if r10 else None
        e20 = err_end(r20) if r20 else None
        o = "%.2f" % math.log2(e20 / e10) if (e10 and e20) else "-"

        def tot(r, k):
            return (r or {}).get("totals", {}).get(k)

        def fmt(v, f="%.3e"):
            return f % v if isinstance(v, (int, float)) else "-"
        f10, f20 = tot(r10, "f_raw_total"), tot(r20, "f_raw_total")
        w10, w20 = tot(r10, "wall_total_s"), tot(r20, "wall_total_s")
        if a in DESC:
            what = DESC[a]
        else:
            what = sets.get(a, {}).get("design", "")[:140]
        mc = (r20 or {}).get("mheat_counts") or {}
        prec = ("%d+%d (%d+%d)" % (mc["n_real_solves"], mc["n_cplx_solves"], mc["real_cg_its"], mc["cplx_cg_its"])
                if mc else "5 real per apply (production)")
        L.append("| %s | %s | %s | %s | %s | %s / %s | %s / %s | %s ; %s | %s / %s ; %s / %s | %s |" % (
            a, what, fmt(e10), fmt(e20), o, fmt(f10, "%d"), fmt(f20, "%d"), fmt(w10, "%.0f"), fmt(w20, "%.0f"),
            tot(r10, "clauses"), tot(r20, "clauses"), tot(r10, "passes"), tot(r10, "inner_its"), tot(r20, "passes"),
            tot(r20, "inner_its"), prec))
    L += ["", "Errors along the window (every 40 h):", "", "| arm | M | " + " | ".join(str(k) for k in range(40, 401, 40)) + " |",
          "|---|---|" + "---|" * 10]
    for a in order:
        for M in (10, 20):
            r = rows.get((a, M))
            if not r:
                continue
            e = r.get("errs") or {}
            L.append("| %s | %d | " % (a, M) + " | ".join(("%.2e" % e[str(k)]) if str(k) in e else "-"
                                                         for k in range(40, 401, 40)) + " |")
    open(OUT, "w", newline="\n", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
