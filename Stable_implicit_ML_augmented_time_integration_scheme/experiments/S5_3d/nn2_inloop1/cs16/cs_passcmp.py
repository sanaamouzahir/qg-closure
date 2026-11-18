"""cs_passcmp.py -- passes with Eref vs floor-only (Sanaa 17 Nov).  No jax.  Reads the per-run summaries / rows of the
floor-only tree (RUN/solver) and the Eref tree (RUN/eref/solver) through the two runs_all.csv (dir, eps, cost, completed).
  per run         (case, N): total passes, passes per step, piece passes, theta stops (Eref: v3_counters
                  cs_piece_theta; floor-only: 0 by construction), accepted / rejected full steps, pieces, eps both norms
                  -- floor-only and Eref SIDE BY SIDE (HERM vs HERM+Eref, HERMES vs HERMES+Eref), + Eref e_ref sources
  at equal error  each arm's Pareto lower envelope of (eps, total passes) (wp_report6.front / envelope with the passes as
                  the 'cost'), every half decade 1e-3 .. 1e-10, both norms; ratio Eref / floor-only
Writes RUN/report/passes_side_by_side.csv / .md and passes_equal_error.csv / .md.
    python -B cs_passcmp.py --out RUN"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wp16"))
import wp_report6 as W6  # noqa: E402

NORMS = (("eps_scheme", "scheme norm"), ("eps_rel_l2", "relative l2"))
GRID = [10 ** (-j / 2.0) for j in range(6, 21)]
PAIRS = (("HERM", "HERM+Eref"), ("HERMES", "HERMES+Eref"))
F = ("passes_total", "passes_per_step", "piece_passes", "theta_stops", "full_accepted", "full_rejected", "pieces",
     "eps_scheme", "eps_rel_l2", "C_measured_nn")
SRC = ("src_last_full", "src_last_piece", "src_capped_fallback", "src_none")


def rj(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def rcsv(p):
    try:
        return list(csv.DictReader(open(p, newline="")))
    except OSError:
        return []


def run_rec(r, arm):
    d = r.get("dir") or ""
    sm = rj(os.path.join(d, "summary.json")) or {}
    rw = rj(os.path.join(d, "row.json")) or {}
    v3 = rw.get("v3_counters") or {}
    nfa, nfr = sm.get("n_full_attempts"), sm.get("full_attempts_rejected")
    rec = dict(case=r["case"], arm=arm, N=int(float(r["N"])), completed=str(r.get("completed")),
               passes_total=sm.get("passes_total"), passes_per_step=sm.get("passes_per_step"),
               piece_passes=sm.get("passes_pieces"), theta_stops=(v3.get("cs_piece_theta", 0) if arm.endswith("+Eref")
                                                                    else 0),
               full_accepted=(nfa - nfr) if (nfa is not None and nfr is not None) else None, full_rejected=nfr,
               pieces=sm.get("n_pieces"), eps_scheme=r.get("eps_scheme"), eps_rel_l2=r.get("eps_rel_l2"),
               C_measured_nn=r.get("C_measured_nn"))
    for k in SRC:
        rec[k] = v3.get("cs_" + k)
    return rec


def g(v):
    try:
        return "%.3g" % float(v)
    except (TypeError, ValueError):
        return "-"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = argv[argv.index("--out") + 1]
    runs = []
    for tree, suf in ((out, ""), (os.path.join(out, "eref"), "+Eref")):
        for r in rcsv(os.path.join(tree, "report", "runs_all.csv")):
            if r.get("arm") in ("HERM", "HERMES"):
                runs.append(run_rec(r, r["arm"] + suf))
    R = os.path.join(out, "report")
    os.makedirs(R, exist_ok=True)
    by = {(x["case"], x["arm"], x["N"]): x for x in runs}
    side = []
    for case, N in sorted(set((x["case"], x["N"]) for x in runs)):
        for a, b in PAIRS:
            x, y = by.get((case, a, N)), by.get((case, b, N))
            if not (x or y):
                continue
            rec = dict(case=case, N=N, pair="%s vs %s" % (a, b))
            for k in F:
                rec[k + "__floor"] = (x or {}).get(k)
                rec[k + "__eref"] = (y or {}).get(k)
            for k in SRC:
                rec[k + "__eref"] = (y or {}).get(k)
            side.append(rec)
    if side:
        with open(os.path.join(R, "passes_side_by_side.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(side[0]))
            w.writeheader()
            w.writerows(side)
    md = ["# Passes: floor-only vs Eref, per run", "",
          "| case | N | pair | passes floor / Eref | per step | piece passes | theta stops (Eref) | full acc / rej floor |"
          " full acc / rej Eref | eps scheme floor / Eref | eps rel floor / Eref |", "|" + "---|" * 11]
    for s in side:
        md.append("| %s | %d | %s | %s / %s | %s / %s | %s / %s | %s | %s / %s | %s / %s | %s / %s | %s / %s |" % (
            s["case"], s["N"], s["pair"], g(s["passes_total__floor"]), g(s["passes_total__eref"]),
            g(s["passes_per_step__floor"]), g(s["passes_per_step__eref"]), g(s["piece_passes__floor"]),
            g(s["piece_passes__eref"]), g(s["theta_stops__eref"]), g(s["full_accepted__floor"]),
            g(s["full_rejected__floor"]), g(s["full_accepted__eref"]), g(s["full_rejected__eref"]),
            g(s["eps_scheme__floor"]), g(s["eps_scheme__eref"]), g(s["eps_rel_l2__floor"]), g(s["eps_rel_l2__eref"])))
    open(os.path.join(R, "passes_side_by_side.md"), "w").write("\n".join(md) + "\n")
    eq = []
    for case in sorted(set(x["case"] for x in runs)):
        for ek, en in NORMS:
            for a, b in PAIRS:
                env = {arm: W6.front([x for x in runs if x["case"] == case and x["arm"] == arm], ek, "passes_total")
                       for arm in (a, b)}
                for eps in GRID:
                    pa, pb = W6.envelope(*env[a], eps), W6.envelope(*env[b], eps)
                    eq.append(dict(case=case, norm=en, pair="%s vs %s" % (a, b), eps=eps, passes_floor=pa[0],
                                   how_floor=pa[1], passes_eref=pb[0], how_eref=pb[1],
                                   eref_over_floor=(pb[0] / pa[0]) if (pa[0] and pb[0]) else None))
    if eq:
        with open(os.path.join(R, "passes_equal_error.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(eq[0]))
            w.writeheader()
            w.writerows(eq)
        md = ["# Passes at equal error (Pareto lower envelope of eps vs total passes)", "",
              "| case | norm | pair | eps | passes floor | passes Eref | Eref / floor |", "|" + "---|" * 7]
        for e in eq:
            if e["passes_floor"] or e["passes_eref"]:
                md.append("| %s | %s | %s | %.0e | %s | %s | %s |" % (e["case"], e["norm"], e["pair"], e["eps"],
                                                                      g(e["passes_floor"]), g(e["passes_eref"]),
                                                                      g(e["eref_over_floor"])))
        open(os.path.join(R, "passes_equal_error.md"), "w").write("\n".join(md) + "\n")
    print("[cs_passcmp] %d runs, %d side-by-side rows, %d equal-error cells -> %s" % (len(runs), len(side), len(eq), R),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
