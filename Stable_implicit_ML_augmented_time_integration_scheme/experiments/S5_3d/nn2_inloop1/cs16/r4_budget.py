"""r4_budget.py -- the exit rule's pass BUDGET, derived from the sweep's recorded HERM runs (Sanaa 18 Nov: "derive it from
data", one global number, no per-case hard-coding).  No jax.

Question: beyond how many passes does FINISHING a full step cost more than splitting it into two dt/2 pieces?

Cost model (V2 component tables, run_1/tables/<case>__main.json, wp_report.price_run: every key at its f-eq mean, each
solve family at its fit a + b kbar + c2 kbar^2, start / bookkeeping / feature builds excluded; HERM has no net):
  b_F   = V2 cost per FULL-step pass   = sum V2(full-attempt solve ledgers) / sum full-attempt passes      (per cell)
  b_P   = V2 cost per dt/2 PIECE pass  = sum V2(depth-0 piece solve ledgers) / sum depth-0 piece passes    (per cell)
  nbar  = measured mean passes per depth-0 (dt/2) piece of that cell (same run => the matching h = dt/2)
  o_F, o_P = the per-attempt / per-piece work OUTSIDE the pass ledgers (predictor, estimate, piece-start f and J.f,
          the piece's extra L forms and guess, after-fallback f / J.f): the run's non-pass ledger (run ledger - start -
          sum of solves.csv ledgers), V2-priced, fitted per case by least squares over the case's HERM runs as
          o_F x n_full_attempts + o_P x n_pieces
  C_full(P) = o_F + b_F P                      C_split = 2 (o_P + b_P nbar)
  P*  = (C_split - o_F) / b_F  = the total pass count at which finishing costs as much as splitting.
Global: P*_glob = the MEDIAN of P* over the cells that have dt/2 pieces (no pieces -> no measured split cost; listed).
The rule (Sanaa's text): reject when k + passes_needed > BUDGET, k = the 0-based pass index (k >= 2 = the third pass),
k + passes_needed = the predicted index of the stopping pass, i.e. predicted TOTAL passes = k + passes_needed + 1.
Finishing is predicted dearer than splitting when that total exceeds floor(P*_glob) -> BUDGET = floor(P*_glob) - 1.
Cross-check (consistency rule): the same P* with the in-run locked L40S kernel prices (recost.py's booking rule /
prices/<case>/N64 csv) instead of V2.
    python -B r4_budget.py --sweep RUN_1 --cells r4_cells.json --out OUT.json [--md OUT.md]"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
WP = os.path.join(os.path.dirname(CODE), "wp16")
sys.path.insert(0, WP)
import wp_report as WR  # noqa: E402  (no jax)

csv.field_size_limit(2 ** 31 - 1)
LOCKED_INFO = ("vcycle_r", "vcycle_c", "vcycle_pair_r", "vcycle_pair_c", "warm_resid_r", "warm_resid_c")


def plain_ledger(led):
    """'comp|key' -> key counts"""
    out = {}
    for k, n in (led or {}).items():
        kk = k.split("|", 1)[1] if "|" in k else k
        out[kk] = out.get(kk, 0) + n
    return out


def sub(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) - v
    return {k: v for k, v in out.items() if v}


def ag_of(T):
    """wp_report.agree's verdict for the hermes families, computed in memory (nothing written)"""
    fits = WR.fam_fits(T)
    Ns = sorted(int(n) for n in T["main"]["dts"]["hermes"])
    base = Ns[len(Ns) // 2]
    ok = all(WR.agree_of(fits, fam, "joint", Ns, base)[0] for fam in ("hermes_r", "hermes_c"))
    return {"hermes": dict(one_fit=ok, base_N=base, Ns=Ns)}


class V2:
    def __init__(self, sweep, case):
        self.T = WR.load_tables(sweep, case)
        if "main" not in self.T:
            raise SystemExit("r4_budget: no V2 table for %s under %s/tables" % (case, sweep))
        self.pr, self.nnp = WR.price_keys(self.T)
        self.fits = WR.fam_fits(self.T)
        self.ag = ag_of(self.T)

    def cost(self, led, N):
        c = WR.price_run("hermes", None, N, led, {}, None, self.fits, self.ag, self.pr, self.nnp)
        if c["missing"]:
            raise SystemExit("r4_budget: unpriced keys %s" % c["missing"])
        return c["C_v2_kbar"]


class Locked:
    """recost.py's booking rule on the locked L40S kernel table (prices/<case>/N64), the in-run price"""
    def __init__(self, sweep, case):
        p = os.path.join(sweep, "prices", case, "N64", "csv", "prices3d_%s_N64_gpu_NVIDIA_L40S.csv" % case)
        self.P = {r["key"]: float(r["median_s"]) for r in csv.DictReader(open(p))}
        for k, v in list(self.P.items()):
            if k.startswith("norm["):
                self.P["fd" + k] = v

    def cost(self, led, N):
        t = 0.0
        for k, n in led.items():
            k2 = "f" if k in ("f_fd", "f_fd_base") else k
            if not n or k2 in ("kappa", "speed") or k2.startswith("norm[") or k2.startswith("feat[") or \
                    k2 in LOCKED_INFO or k2.startswith("nn[") or k2.startswith("fdnorm"):
                continue
            t += n * self.P[k2]
        return t / self.P["f"]


def run_dir(sweep, case, N):
    return os.path.join(sweep, "solver", "HERM", case, "N%04d" % N, "plain")


def run_stats(sweep, case, N, pricers):
    d = run_dir(sweep, case, N)
    sm = WR.rjson(os.path.join(d, "summary.json"))
    rw = WR.rjson(os.path.join(d, "row.json"))
    if not (sm and rw and sm.get("completed")):
        return None
    sol = list(csv.DictReader(open(os.path.join(d, "solves.csv"), newline="")))
    st = (rw.get("ledger_by_comp") or {}).get("start") or {}
    run_led = sub(rw["ledger"], st)
    out = dict(case=case, N=N, n_full=0, n_piece=0, n_piece0=0, passes_full=0, passes_piece0=0,
               n_fallback_steps=sm.get("steps_fell_back"))
    acc = {nm: dict(full=0.0, piece0=0.0, pieceall=0.0) for nm in pricers}
    solves_led = {}
    for s in sol:
        L = plain_ledger(json.loads(s["ledger"]))
        for k, v in L.items():
            solves_led[k] = solves_led.get(k, 0) + v
        npass = int(s["npass"])
        if s["kind"] == "full":
            out["n_full"] += 1
            out["passes_full"] += npass
            for nm, P in pricers.items():
                acc[nm]["full"] += P.cost(L, N)
        elif s["kind"] == "piece":
            out["n_piece"] += 1
            for nm, P in pricers.items():
                acc[nm]["pieceall"] += P.cost(L, N)
            if int(s["depth"]) == 0:
                out["n_piece0"] += 1
                out["passes_piece0"] += npass
                for nm, P in pricers.items():
                    acc[nm]["piece0"] += P.cost(L, N)
    ovl = sub(run_led, solves_led)
    neg = {k: v for k, v in ovl.items() if v < 0}
    if neg:
        raise SystemExit("r4_budget: %s N%d: solve ledgers exceed the run ledger %s" % (case, N, neg))
    for nm, P in pricers.items():
        out[nm] = dict(acc[nm], overhead=P.cost(ovl, N), run_total=P.cost(run_led, N))
        tot = acc[nm]["full"] + acc[nm]["pieceall"] + out[nm]["overhead"]
        out[nm]["closure"] = tot / out[nm]["run_total"] - 1.0        # must be ~0 (identity check)
    return out


def lsq2(rows, nm):
    """overhead = o_F n_full + o_P n_piece (no intercept), least squares over the case's runs"""
    a11 = sum(r["n_full"] ** 2 for r in rows)
    a12 = sum(r["n_full"] * r["n_piece"] for r in rows)
    a22 = sum(r["n_piece"] ** 2 for r in rows)
    b1 = sum(r["n_full"] * r[nm]["overhead"] for r in rows)
    b2 = sum(r["n_piece"] * r[nm]["overhead"] for r in rows)
    det = a11 * a22 - a12 * a12
    if a22 == 0 or abs(det) < 1e-12 * max(a11 * a22, 1.0):
        return b1 / a11, None
    return (b1 * a22 - b2 * a12) / det, (a11 * b2 - a12 * b1) / det


def derive(sweep, cells):
    cases = cells["cases"]
    per_cell, fits = [], {}
    for case, d in cases.items():
        pricers = dict(v2=V2(sweep, case), locked=Locked(sweep, case))
        allN = sorted(int(x[1:]) for x in os.listdir(os.path.join(sweep, "solver", "HERM", case)) if x.startswith("N"))
        rows = [r for r in (run_stats(sweep, case, N, pricers) for N in allN) if r is not None]
        fits[case] = {}
        for nm in pricers:
            oF, oP = lsq2(rows, nm)
            res = [r[nm]["overhead"] - (oF * r["n_full"] + (oP or 0.0) * r["n_piece"]) for r in rows]
            fits[case][nm] = dict(o_F=oF, o_P=oP, n_runs=len(rows), Ns=[r["N"] for r in rows],
                                  max_abs_resid_over_overhead=max(abs(x) / max(r[nm]["overhead"], 1e-300)
                                                                 for x, r in zip(res, rows)))
        for r in rows:
            if r["N"] not in d["N"]:
                continue
            c = dict(case=case, N=r["N"], n_full=r["n_full"], passes_full=r["passes_full"], n_piece0=r["n_piece0"],
                     passes_piece0=r["passes_piece0"], n_piece_all=r["n_piece"],
                     nbar_piece0=(r["passes_piece0"] / r["n_piece0"]) if r["n_piece0"] else None,
                     mean_passes_full=(r["passes_full"] / r["n_full"]) if r["n_full"] else None)
            for nm in pricers:
                f = fits[case][nm]
                bF = r[nm]["full"] / r["passes_full"] if r["passes_full"] else None
                bP = r[nm]["piece0"] / r["passes_piece0"] if r["passes_piece0"] else None
                if bP is not None and bF and f["o_P"] is not None:
                    csplit = 2.0 * (f["o_P"] + bP * c["nbar_piece0"])
                    ps = (csplit - f["o_F"]) / bF
                else:
                    csplit = ps = None
                c[nm] = dict(b_F=bF, b_P=bP, o_F=f["o_F"], o_P=f["o_P"], C_split=csplit, P_star=ps,
                             closure=r[nm]["closure"])
            per_cell.append(c)
    have = [c for c in per_cell if c["v2"]["P_star"] is not None]
    pg = statistics.median(c["v2"]["P_star"] for c in have)
    pl = statistics.median(c["locked"]["P_star"] for c in have)
    budget = int(math.floor(pg)) - 1
    return dict(per_cell=per_cell, overhead_fits=fits, P_star_global_v2=pg, P_star_global_locked=pl,
                n_cells_with_pieces=len(have), n_cells=len(per_cell),
                cells_without_pieces=["%s N%d" % (c["case"], c["N"]) for c in per_cell if c["v2"]["P_star"] is None],
                P_star_v2_min=min(c["v2"]["P_star"] for c in have), P_star_v2_max=max(c["v2"]["P_star"] for c in have),
                BUDGET=budget,
                rule=("reject a full step at pass k >= 2 (0-based) when k + passes_needed > BUDGET, i.e. when the "
                      "predicted TOTAL passes k + passes_needed + 1 exceed floor(P*) = %d; P* = the median over the "
                      "%d cells with dt/2 pieces of (C_split - o_F) / b_F, V2-priced" % (budget + 1, len(have))),
                sweep=os.path.abspath(sweep), source="the sweep's HERM floor-only runs (solves.csv per-solve ledgers, "
                                                     "row.json run ledger), V2 tables run_1/tables/<case>__main.json")


def md_of(R):
    L = ["# Exit-rule pass budget (derived from the sweep's HERM runs)", "",
         "P* = (C_split - o_F) / b_F: the total full-step pass count at which finishing costs as much as two dt/2 "
         "pieces (V2 f-eq; locked in-run prices beside as a cross-check).", "",
         "| case | N | full attempts | mean passes / full | dt/2 pieces | mean passes / dt/2 piece | b_F (V2) | b_P (V2) |"
         " o_F | o_P | C_split (V2) | P* V2 | P* locked | ledger closure |", "|" + "---|" * 14]

    def g(x, f="%.3g"):
        return "-" if x is None else f % x
    for c in R["per_cell"]:
        v, l = c["v2"], c["locked"]
        L.append("| %s | %d | %d | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            c["case"], c["N"], c["n_full"], g(c["mean_passes_full"]), c["n_piece0"], g(c["nbar_piece0"]), g(v["b_F"]),
            g(v["b_P"]), g(v["o_F"]), g(v["o_P"]), g(v["C_split"]), g(v["P_star"], "%.2f"), g(l["P_star"], "%.2f"),
            g(v["closure"], "%.1e")))
    L += ["", "Overhead fits (per case, least squares over the case's HERM runs): " + "; ".join(
        "%s V2 o_F %.3g o_P %s (max |resid| / overhead %.2g, %d runs)" % (
            k, f["v2"]["o_F"], "-" if f["v2"]["o_P"] is None else "%.3g" % f["v2"]["o_P"],
            f["v2"]["max_abs_resid_over_overhead"], f["v2"]["n_runs"]) for k, f in R["overhead_fits"].items()), "",
          "Global P* (median over %d cells with dt/2 pieces): V2 %.2f (range %.2f .. %.2f), locked %.2f." % (
              R["n_cells_with_pieces"], R["P_star_global_v2"], R["P_star_v2_min"], R["P_star_v2_max"],
              R["P_star_global_locked"]),
          "Cells without dt/2 pieces (no measured split cost, not in the median): %s." % (
              ", ".join(R["cells_without_pieces"]) or "none"),
          "", "**BUDGET = %d** -- %s." % (R["BUDGET"], R["rule"])]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    R = derive(a.sweep, json.load(open(a.cells)))
    with open(a.out, "w") as fh:
        json.dump(R, fh, indent=1)
    md = md_of(R)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as fh:
            fh.write(md)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
