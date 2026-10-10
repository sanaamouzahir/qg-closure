"""E27 Part B' (lane O2) tables from results/O2/entries/*.json (no jax).  Usage: python o2_tables.py ENTRIES_DIR OUT.md"""
import glob
import json
import math
import os
import sys


def load(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(p, encoding="utf-8"))
        out[r["entry_id"]] = r["row"]
    return out


def fe(x):
    return "—" if x is None else "%.3e" % x


def main(d, outp):
    R = load(d)
    L = ["# E27 Part B′ (lane O2) — tables", "",
         "Case: Taylor–Green (128³: Δx = 1/128, h_RK3 = 1.0200e-4, end 400 h_RK3; 64³: Δx = 1/64, h_RK3 = 4.0802e-4, "
         "end 200 h_RK3), linear reconstruction weights, E26 arm 'gt' scheme. Start c0 = 0: from u0 at t0 (exactly the A4 "
         "setup); c0 > 0: from the reference state at t0 + c0 h_RK3 (RK3 over the first interval, as always). Error = scheme "
         "norm vs the RK3 h/4 reference at the common end time. Band split: share of |error|² in |k|∞ ≤ N/16 / ≤ N/4 / > N/4. "
         "f raw = measured full-f calls (start + steps), wall = measured s (steps + start, compile excluded).", ""]
    L += ["| case | c0 | M (Δt) | weights | variant | status | err at end | low/mid/high at end | clauses | passes | f raw | "
          "wall s | Krylov L |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cells = {k: v for k, v in R.items() if k.startswith("CELL")}
    for k, r in sorted(cells.items(), key=lambda kv: (kv[1].get("case", ""), kv[1].get("c0", 0), kv[1].get("arm", ""),
                                                      kv[1].get("var", ""), kv[1].get("M", 0))):
        if "case" not in r:
            L.append("| %s | | | | | %s | | | | | | | |" % (k, r.get("status")))
            continue
        t = r["totals"]
        end = str(r["end_over_h"])
        b = (r.get("bands") or {}).get(end) or {}
        bs = "%.2f/%.2f/%.2f" % (b["low"], b["mid"], b["high"]) if b else "—"
        L.append("| %s | %d | %d (%.3e) | %s | %s | %s | %s | %s | %s | %d | %d | %.0f | %d |" % (
            r["case"], r["c0"], r["M"], r["dt"], r["arm"], r["var"], r["status"], fe(r["errs"].get(end)), bs,
            t["clauses"], t["passes"], t["f_raw_total"], t["wall_total_s"], (r.get("krylov_stats") or {}).get("L", 0)))
    # orders
    L += ["", "Orders log2 e(2M)/e(M) at the common end time (same case, start, weights, variant):", "",
          "| case | c0 | weights | variant | e(5) | e(10) | e(20) | order 5→10 | order 10→20 |", "|---|---|---|---|---|---|---|---|---|"]
    grp = {}
    for r in cells.values():
        if "case" in r:
            grp.setdefault((r["case"], r["c0"], r["arm"], r["var"]), {})[r["M"]] = r["errs"].get(str(r["end_over_h"]))
    for g, e in sorted(grp.items()):
        def od(a, b):
            return "%.2f" % math.log2(e[b] / e[a]) if e.get(a) and e.get(b) else "—"
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (g[0], g[1], g[2], g[3], fe(e.get(5)), fe(e.get(10)),
                                                                   fe(e.get(20)), od(5, 10), od(10, 20)))
    # per-band orders at the end time: band error = |e| sqrt(share)
    L += ["", "Per-band error at the end time (|e| √share) and per-band order 10→20 (and 5→10):", "",
          "| case | c0 | weights | variant | band | e(5) | e(10) | e(20) | order 5→10 | order 10→20 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    bgrp = {}
    for r in cells.values():
        if "case" in r:
            b = (r.get("bands") or {}).get(str(r["end_over_h"]))
            if b:
                bgrp.setdefault((r["case"], r["c0"], r["arm"], r["var"]), {})[r["M"]] = b
    for g, bm in sorted(bgrp.items()):
        for band in ("low", "mid", "high"):
            e = {M: b["norm"] * math.sqrt(max(b[band], 0.0)) for M, b in bm.items()}

            def od(a, c):
                return "%.2f" % math.log2(e[c] / e[a]) if e.get(a) and e.get(c) else "—"
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                g[0], g[1], g[2], g[3], band, fe(e.get(5)), fe(e.get(10)), fe(e.get(20)), od(5, 10), od(10, 20)))
    # kept-space drift / false claims / FD-product accuracy
    dl = [(k, r) for k, r in sorted(cells.items()) if "case" in r and any(s.get("o2_drift") for s in r["steps"])]
    if dl:
        L += ["", "GCRO kept space and FD products (instrumented cells; claim = a solve returned 'converged'; false = "
              "true |b − Aδ|/|b| > 1.5 τ; drift = |A U_i − C_i|/|C_i|, max over sampled kept vectors, by pass index; FD "
              "error = |Jv − Jv_ref|/|Jv_ref| vs a 4th-order central product at ε 1e-5, median over passes):", "",
              "| cell | status | steps | passes | f raw | wall s | claims | false | worst true/τ | drift max by pass 1,2,3,4,5+ | "
              "FD one-sided kept / random | central kept / random | floor fails |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in dl:
            t = r["totals"]
            ncl = nfa = 0
            worst = 0.0
            bypass = {}
            fk, fr, ck, cr = [], [], [], []
            for s in r["steps"]:
                for p_, d in enumerate(s.get("o2_drift") or []):
                    tau = d.get("tau") or 3e-2
                    if d.get("status") == "ok":
                        ncl += 1
                        if d.get("true_lin_rel") is not None and d["true_lin_rel"] > 1.5 * tau:
                            nfa += 1
                    if d.get("true_lin_rel") is not None:
                        worst = max(worst, d["true_lin_rel"] / tau)
                    if d.get("drift_max") is not None:
                        q = min(p_ + 1, 5)
                        bypass[q] = max(bypass.get(q, 0.0), d["drift_max"])
                    for a in d.get("fdacc") or []:
                        (fk if a["dir"].startswith("kept") else fr).append(a["one_sided"])
                        (ck if a["dir"].startswith("kept") else cr).append(a["central_c"])

            def med(x):
                x = sorted(x)
                return "%.1e" % x[len(x) // 2] if x else "—"
            L.append("| %s | %s | %d/%d | %d | %d | %.0f | %d | %d | %.2f | %s | %s / %s | %s / %s | %d |" % (
                k.replace("CELL|", "").replace("|", "/"), r["status"], t["steps_done"], t["steps_planned"], t["passes"], t["f_raw_total"],
                t["wall_total_s"], ncl, nfa, worst, ", ".join("%.1e" % bypass[q] if q in bypass else "—" for q in range(1, 6)),
                med(fk), med(fr), med(ck), med(cr), t["clauses"].get("FAIL_floor_gt_1e-3", 0)))
    # error histories
    L += ["", "Errors along the window (every 20 h_RK3 from the start) and band shares at the first error point:", ""]
    for k, r in sorted(cells.items()):
        if "case" not in r:
            continue
        es = sorted((int(c), v) for c, v in r["errs"].items())
        es = [x for x in es if (x[0] - r["c0"]) % 20 == 0 or x[0] == r["c0"] + r["M"]]
        bfirst = (r.get("bands") or {})
        bf = bfirst[sorted(bfirst, key=int)[0]] if bfirst else None
        L.append("- %s: %s%s" % (k.replace("CELL|", ""), ", ".join("%d: %.2e" % x for x in es),
                                  ("  | first band low/mid/high %.2f/%.2f/%.2f" % (bf["low"], bf["mid"], bf["high"]))
                                  if bf else ""))
    # derivative profiles
    for k, r in sorted(R.items()):
        if not k.startswith("DERIV") or r.get("status") != "ok":
            continue
        L += ["", "Time-derivative norms along the reference trajectory, %s (forward differences, δ = h_RK3/4; scheme norm "
              "of u(t); per unit time; 'hi' = share of |·|² in |k|∞ > N/4). Machine checks: |D1 − f(u)|/|f(u)| = O(δ); "
              "marched vs stored reference (bitwise 0 expected):" % r["case"], "",
              "| t/h_RK3 | |u'| | |u''| (hi) | |u'''| (hi) | |u''''| (hi) | D1 vs f | march vs ref |", "|---|---|---|---|---|---|---|"]
        for x in r["rows"]:
            L.append("| %d | %.3e | %.3e (%.2f) | %.3e (%.2f) | %.3e (%.2f) | %.1e | %s |" % (
                x["t_over_h"], x["D1"]["norm"], x["D2"]["norm"], x["D2"]["high"], x["D3"]["norm"], x["D3"]["high"],
                x["D4"]["norm"], x["D4"]["high"], x["D1_vs_f_rel"], x.get("ref_vs_march_rel")))
        rc = r.get("ref_check") or {}
        L += ["", "Reference check (RK3 h/8 vs the h/4 reference): " + "; ".join(
            "c = %d: |h8 − h4| = %.2e ⇒ h/4 error ≈ %.2e" % (y["c"], y["h8_minus_h4"], y["h4_err_est"])
            for y in rc.get("rows", [])) + " (wall %.0f s, %d RK3 steps)." % (rc.get("wall_s", 0), rc.get("rk3_steps", 0))]
    open(outp, "w", newline="\n", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote %s (%d cells)" % (outp, len(cells)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
