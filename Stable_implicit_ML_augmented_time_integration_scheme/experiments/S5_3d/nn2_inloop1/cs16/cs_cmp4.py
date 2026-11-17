"""cs_cmp4.py -- the 4-arm comparison of the conduction sweep (Sanaa 17 Nov): HERM, HERMES (floor-only pieces, RUN/) and
HERM+Eref, HERMES+Eref (RUN/eref/), each priced by wp_report5b on its own run tree (same V2 tables).  No jax.
  equal error   per case, both norms, both net pricings (measured = HEADLINE, arithmetic = UNRELIABLE): the cost of each
                arm on its Pareto lower envelope (wp_report6.front / envelope, unchanged) at every half decade
                1e-3 .. 1e-10; ratios HERMES / HERM, HERM+Eref / HERM, HERMES+Eref / HERMES, HERMES+Eref / HERM
  per run       side by side per (case, N): eps both norms, cost (measured), passes, full rejected, pieces, piece stop
                kinds (theta / floor / other) and passes per piece (mean / max) from pieces.csv, net calls
Writes RUN/report/equal_error_4arm.csv / .md, runs_4arm.csv.
    python -B cs_cmp4.py --out RUN"""
import csv
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wp16"))
import wp_report6 as W6  # noqa: E402

NORMS = (("eps_scheme", "scheme norm"), ("eps_rel_l2", "relative l2"))
PRICINGS = (("C_measured_nn", "measured (HEADLINE)"), ("C_arith_nn", "arithmetic (UNRELIABLE)"))
ARMS = ("HERM", "HERMES", "HERM+Eref", "HERMES+Eref")
RATIOS = (("HERMES", "HERM"), ("HERM+Eref", "HERM"), ("HERMES+Eref", "HERMES"), ("HERMES+Eref", "HERM"))
GRID = [10 ** (-j / 2.0) for j in range(6, 21)]                    # 1e-3 .. 1e-10, half decades


def rcsv(p):
    try:
        return list(csv.DictReader(open(p, newline="")))
    except OSError:
        return []


def src_counts(d):
    """the Eref runs' e_ref source counts per fallback piece (row v3_counters cs_src_*); floor-only runs: empty"""
    import json
    try:
        v3 = json.load(open(os.path.join(d or "", "row.json"))).get("v3_counters") or {}
    except (OSError, ValueError):
        return {}
    return {"src_" + k[7:]: v for k, v in v3.items() if k.startswith("cs_src_")}


def piece_stats(d):
    R = rcsv(os.path.join(d or "", "pieces.csv"))
    kinds, npass = {}, []
    for r in R:
        k = r.get("stop_kind") or ("failed" if str(r.get("ok")) == "False" else "none")
        kinds[k] = kinds.get(k, 0) + 1
        try:
            npass.append(int(float(r["npass"])))
        except (KeyError, ValueError, TypeError):
            pass
    return dict(pieces=len(R), piece_theta=kinds.get("theta", 0), piece_floor=kinds.get("floor", 0),
                piece_other=sum(v for k, v in kinds.items() if k not in ("theta", "floor")),
                passes_per_piece_mean=(statistics.mean(npass) if npass else None),
                passes_per_piece_max=max(npass, default=None))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = argv[argv.index("--out") + 1]
    rows = []
    for tree, suffix in ((out, ""), (os.path.join(out, "eref"), "+Eref")):
        for r in rcsv(os.path.join(tree, "report", "runs_all.csv")):
            if r.get("arm") in ("HERM", "HERMES"):
                rows.append(dict(r, arm=r["arm"] + suffix, **piece_stats(r.get("dir")), **src_counts(r.get("dir"))))
    eq = []
    for case in sorted(set(r["case"] for r in rows)):
        arms = {a: [r for r in rows if r["case"] == case and r["arm"] == a] for a in ARMS}
        for ek, en in NORMS:
            for ck, pn in PRICINGS:
                env = {a: W6.front(arms[a], ek, ck) for a in ARMS}
                for eps in GRID:
                    cell = {a: W6.envelope(*env[a], eps) for a in ARMS}
                    rec = dict(case=case, norm=en, pricing=pn, eps=eps)
                    for a in ARMS:
                        rec["C_" + a], rec["how_" + a] = cell[a][0], cell[a][1]
                    for x, y in RATIOS:
                        cx, cy = cell[x][0], cell[y][0]
                        rec["%s / %s" % (x, y)] = (cx / cy) if (cx and cy) else None
                    eq.append(rec)
    R = os.path.join(out, "report")
    os.makedirs(R, exist_ok=True)
    if eq:
        with open(os.path.join(R, "equal_error_4arm.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(eq[0]))
            w.writeheader()
            w.writerows(eq)
    cols = ("case", "N", "arm", "eps_scheme", "eps_rel_l2", "C_measured_nn", "C_arith_nn", "passes_per_step",
            "full_rejected", "n_full_attempts", "n_pieces", "pieces", "piece_theta", "piece_floor", "piece_other",
            "passes_per_piece_mean", "passes_per_piece_max", "src_last_full", "src_last_piece", "src_capped_fallback",
            "src_none", "net_calls", "completed", "dir")
    rows.sort(key=lambda r: (r["case"], int(float(r["N"])), ARMS.index(r["arm"])))
    with open(os.path.join(R, "runs_4arm.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def g(v):
        return "-" if v in (None, "") else ("%.3g" % v if isinstance(v, float) else str(v))
    md = ["# 4 arms: HERM, HERMES (floor-only pieces) vs HERM+Eref, HERMES+Eref", "",
          "Cost on each arm's Pareto lower envelope (V2 table of the case); measured net price = HEADLINE; every new "
          "kappa0 is OUTSIDE the net's training range.", "",
          "| case | norm | eps | C HERM | C HERMES | C HERM+Eref | C HERMES+Eref | HERMES/HERM | HERM+Eref/HERM | "
          "HERMES+Eref/HERMES | HERMES+Eref/HERM |", "|" + "---|" * 11]
    for e in eq:
        if not e["pricing"].startswith("measured"):
            continue
        md.append("| %s | %s | %.0e | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            e["case"], e["norm"], e["eps"], g(e["C_HERM"]), g(e["C_HERMES"]), g(e["C_HERM+Eref"]),
            g(e["C_HERMES+Eref"]), g(e["HERMES / HERM"]), g(e["HERM+Eref / HERM"]), g(e["HERMES+Eref / HERMES"]),
            g(e["HERMES+Eref / HERM"])))
    open(os.path.join(R, "equal_error_4arm.md"), "w").write("\n".join(md) + "\n")
    print("[cs_cmp4] %d runs, %d equal-error cells -> %s" % (len(rows), len(eq), R), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
