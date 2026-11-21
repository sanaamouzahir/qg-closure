"""r4_report5d.py -- cs_report5c.py (unchanged) with two additive fixes found on the rules4 job 29517505 (18 Nov):
  1. pricing_only: a rc-6 run whose problems include 'step pricing error: PricingError: axpy_slope: ...' (the in-run
     arithmetic net price refused, the run itself complete) was NOT counted completed (that text has none of 'cost' /
     'refused' / 'not finite'), so 14 HERMES runs per tree (TGV kappa0 0.317 and 0.4, every N) were left out of the
     envelope -- in the new arms AND in the sweep baselines.  Here a problem mentioning 'PricingError' or 'pricing
     error' also counts as pricing-only.  Their cost stays the V2 one (the headline), independent of the in-run price.
  2. wp_report5.effect (hermes_pricing_effect.csv, information only) divided a None C_nn_arith (those same runs) and
     crashed the tree's report after runs_all.csv was written; here a None arithmetic price gives None in that table.
Commands as cs_report5c.py.
    python -B r4_report5d.py report --plan P --out TREE --census C"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cs_report5c as R5C  # noqa: E402  (installs its new_rows on wp_report)

_po0 = R5C.pricing_only


def pricing_only(sm):
    if _po0(sm):
        return True
    if not sm or sm.get("rc") != 6 or sm.get("kind") != "completed":
        return False
    probs = sm.get("cost_problems") or []
    return all(("cost" in str(p)) or ("refused" in str(p)) or ("not finite" in str(p)) or ("PricingError" in str(p))
               or ("pricing error" in str(p)) for p in probs)


R5C.pricing_only = pricing_only
W5 = R5C.W5
WR = R5C.WR


def effect():
    out = []
    for r in W5.ROWS:
        if r.get("arm") == "HERMES" and WR.fnum(r.get("C_nn_arith")) is None:
            r["C_nn_arith"] = None
    rows0 = W5.ROWS
    try:
        W5.ROWS = [dict(r, C_nn_arith=(r.get("C_nn_arith") if WR.fnum(r.get("C_nn_arith")) is not None else 0.0))
                   for r in rows0]
        out = W5_effect0()
        for e in out:                                    # the substituted 0.0 is reported as missing, never as a price
            src = next((r for r in rows0 if r["case"] == e["case"] and r["N"] == e["N"] and r.get("arm") == "HERMES"), {})
            if WR.fnum(src.get("C_nn_arith")) is None:
                for k in ("C_nn_arith_UNRELIABLE", "nn_per_call_arith_UNRELIABLE", "C_HERMES_arith_UNRELIABLE",
                          "HERMES_over_HERM_arith_UNRELIABLE", "change_in_ratio_arith_minus_measured"):
                    e[k] = None
    finally:
        W5.ROWS = rows0
    return out


W5_effect0 = W5.effect
W5.effect = effect

if __name__ == "__main__":
    sys.exit(W5.main())
