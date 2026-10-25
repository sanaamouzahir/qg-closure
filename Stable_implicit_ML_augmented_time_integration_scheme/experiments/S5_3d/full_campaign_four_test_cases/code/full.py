"""full.py -- the FULL campaign on the four agreed TEST cases (Sanaa 25 Oct, Step 5): Kelvin-Helmholtz (KHr_64),
Taylor-Green (TGVL_64), strong heater (H1_64), weak heater (Q1a_64), all held out from training.

The ML piece of the accepted scheme (the learned error estimate) is RE-TRAINED here on other cases / variants only:
  train  hot bump (HOT_64), slab with pressure (SLABprm_64), Kelvin-Helmholtz variant (KHm_64)
  val    Taylor-Green variant (TGVm_64)
  test   the four (a-priori estimate quality + in-loop + cost to tolerance vs RK3 / ARK3; never used for fitting/selection)
This module only re-configures the tested campaign-2 code (wle.py: data / train) for that split; the in-loop and
comparator cells run through cost_at_matched_accuracy/code/cam.py (same S5 cell path).

    python -B full.py data  --out OUT --case C --Ms m1,m2,...
    python -B full.py train --out OUT [--epochs 600]
    python -B full.py split                      (prints the split; jax-free)
"""
import argparse
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
for _d in (os.path.join(S5, "warm_start_and_learned_estimate", "code"),):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import wle as W  # noqa: E402  (s5_run -> e31ctx before jax)

S5R = W.S5R
CAMPAIGN = "full_campaign_four_test_cases_20261025"
W.CAMPAIGN = CAMPAIGN
SPLIT = {"HOT_64": "train", "SLABprm_64": "train", "KHm_64": "train", "TGVm_64": "val",
         "KHr_64": "test", "TGVL_64": "test", "H1_64": "test", "Q1a_64": "test"}
VARIANTS = {"KHm_64": {"M": [10, 5], "cend": 200, "start": "half2", "name": "Kelvin-Helmholtz 64^3 (E31 variant KHm)"},
            "TGVm_64": {"M": [10, 5], "cend": 200, "start": "half2", "name": "Taylor-Green 64^3 (E31 variant TGVm)"}}
for _k, _v in VARIANTS.items():
    S5R.CASES.setdefault(_k, _v)
W.CASE_WORDS.update({"KHm_64": "Kelvin–Helmholtz variant", "TGVm_64": "Taylor–Green variant"})
W.SPLIT.clear()
W.SPLIT.update(SPLIT)
W.PROD_RUNGS.clear()
W.PROD_RUNGS.update({c: list(S5R.CASES[c]["M"]) for c in SPLIT})


def apriori_table(a):
    """md/tables/ESTIMATE_A_PRIORI.md: the learned estimate on every case of the split, per (case, M)"""
    import json
    tj = os.path.join(a.out, "json", W.NET, "training.json")
    T = json.load(open(tj))
    L = ["# Learned estimate, a-priori, per case and M (%s)" % CAMPAIGN, "",
         "Trained on %d steps (%s), validated on %d (%s). TEST = %s (never used for fitting or selection). Run-time "
         "estimate e = e_bound 10^min(0, net); an under-estimate loosens the stop test." % (
             T["n_train"], ", ".join(W.CASE_WORDS.get(c, c) for c, s in SPLIT.items() if s == "train"), T["n_val"],
             ", ".join(W.CASE_WORDS.get(c, c) for c, s in SPLIT.items() if s == "val"),
             ", ".join(W.CASE_WORDS.get(c, c) for c, s in SPLIT.items() if s == "test")), "",
         "| set | case | M | n | median log10(est/exact) | rms | under 2x | under 10x | worst |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s_ in sorted(T["summary"], key=lambda d: ({"test": 0, "val": 1, "train": 2}[d["split"]], d["case"], float(d["M"]))):
        L.append("| %s | %s | %s | %d | %+.3f | %.3f | %.0f%% | %.0f%% | %+.2f |" % (
            s_["split"], W.CASE_WORDS.get(s_["case"], s_["case"]), s_["M"], s_["n"], s_["median_log10_ratio"],
            s_["rms_log10_ratio"], 100 * s_["share_underestimate_2x"], 100 * s_["share_underestimate_10x"],
            s_["min_log10_ratio"]))
    p = os.path.join(a.out, "md", "tables", "ESTIMATE_A_PRIORI.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("saved %s" % p)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("data")
    d.add_argument("--out", required=True)
    d.add_argument("--case", required=True, choices=sorted(SPLIT))
    d.add_argument("--Ms", required=True)
    t = sp.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", default=600)
    sp.add_parser("split")
    q = sp.add_parser("apriori")
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "split":
        for c, s in SPLIT.items():
            print("%-11s %-5s %s" % (c, s, W.CASE_WORDS.get(c, c)))
        return 0
    if a.cmd == "apriori":
        return apriori_table(a)
    if a.cmd == "train":
        return W.train(a)
    rc = 0
    for m in a.Ms.split(","):
        rc |= W.data(argparse.Namespace(out=a.out, case=a.case, M=m))
    return rc


if __name__ == "__main__":
    sys.exit(main())
