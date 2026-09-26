"""P3_DESIGN sec. 2: pre-registered kappa0 selection from the three 32^3 scans of each family (pure python).
Reads cases/<case>/runs/N32_t<t_end>/{tables/summary.json, tables/diagnostics.csv, preflight/N32/tables/preflight.json}
under --p3 (default: the P3 folder above this file) and writes family_jobs/selection_32.json + prints a per-try table.
Rule: PASS = in_band >= 0.5 AND moves AND steps128_est <= 120000 (run complete to t_end); choose the passing try with the
largest in_band, tie (|diff| <= 0.05) -> smaller kappa0; none passes -> 'not meeting the criterion' (largest in_band
try goes to 64^3 only if it moves).  The supervisor makes the final choice.
"""
import argparse, csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3_cases as P  # noqa: E402

COLS = ("t", "ratio_cv_over_ac_3vmag", "max_mach", "mass_rel", "E_total_rel")


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3", default=os.path.dirname(HERE))
    a = ap.parse_args()
    res = {}
    for fam in P.FAMILIES:
        tries = []
        for i in (1, 2, 3):
            sp = P.spec(fam, i)
            rd = os.path.join(a.p3, "cases", sp["case"], "runs", P.run_name(fam, 32))
            s = load(os.path.join(rd, "tables", "summary.json"))
            pf = load(os.path.join(rd, "preflight", "N32", "tables", "preflight.json"))
            d = {"lane": sp["lane"], "case": sp["case"], "kappa0": sp["kappa0"],
                 "preflight_all_pass": pf.get("all_pass") if pf else None,
                 "preflight_failed": [k for k, v in (pf or {}).get("verdicts", {}).items() if not v]}
            if s is None:
                d["missing"] = "no summary.json"
                tries.append(d)
                continue
            sel = s["selection_32"]
            d.update({k: sel.get(k) for k in ("in_band", "moves", "steps_N", "steps128_est", "PASS",
                                              "max_mach_over_t_gt_0", "max_mach_at_last_output", "ratio64_est")})
            d.update({"status": s["status"], "t_final": s["t_final"], "complete": s["complete"],
                      "binding_counts_outputs": s["binding_counts_outputs"],
                      "binding_counts_steps": s["binding_counts_steps_csv"],
                      "first_dt_rel": s["first_dt"]["rel_dev_dt0_vs_expected"],
                      "limiters": s["limiters"], "conservation": s["conservation_max_abs_over_outputs"],
                      "n_checks_failed": s["n_checks_failed"],
                      "failed_checks": sorted({c["name"] for c in s["consistency_checks"] if c.get("pass") is False}),
                      "nonfinite_outputs": s["nonfinite_outputs"],
                      "slab": s.get("slab_shock_meeting"), "blobs": s.get("blobs_evaporation"),
                      "clouds": s.get("clouds"),
                      "wall_step_s": s.get("wall_step_s_mean_step_ge10")})
            tries.append(d)
        passing = [t for t in tries if t.get("PASS") is True]
        if passing:
            best = max(passing, key=lambda t: t["in_band"])
            tied = [t for t in passing if abs(t["in_band"] - best["in_band"]) <= 0.05]
            pick = min(tied, key=lambda t: t["kappa0"])
            verdict = f"pick {pick['lane']} (kappa0 {pick['kappa0']}): passes, in_band {pick['in_band']:.3f}"
        else:
            cand = [t for t in tries if t.get("in_band") is not None]
            if cand:
                best = max(cand, key=lambda t: t["in_band"])
                verdict = (f"NO try passes; largest in_band {best['lane']} ({best['in_band']:.3f}) -> 64^3 only if it "
                           f"moves (moves = {best.get('moves')})")
            else:
                verdict = "no summaries"
        res[fam] = {"tries": tries, "rule_pick": verdict}
        print(f"== {fam}: {verdict}")
        for t in tries:
            r = t.get("ratio64_est") or {}
            print(f"   {t['lane']:9s} k0={t['kappa0']:<8g} PASS={t.get('PASS')} in_band={t.get('in_band')} "
                  f"moves={t.get('moves')} Mmax={t.get('max_mach_over_t_gt_0')} steps32={t.get('steps_N')} "
                  f"steps128_est={t.get('steps128_est')} r64 t0/min/med/max/end={r.get('t0')}/{r.get('min')}/"
                  f"{r.get('median')}/{r.get('max')}/{(r.get('at_last_output') or {}).get('value')} "
                  f"status={t.get('status')} pre={t['preflight_all_pass']}")
    out = os.path.join(a.p3, "family_jobs", "selection_32.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
