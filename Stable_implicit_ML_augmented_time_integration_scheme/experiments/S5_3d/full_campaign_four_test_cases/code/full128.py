"""full128.py -- FULL campaign 2 on the four TEST cases, at 128^3 (25-26 Oct 2026).  One change vs full.py (job 26872976):
the learned estimate is re-trained with a 128^3 training case added (hot bump 128^3), and the four test cases are run on
their 128^3 twins (Kelvin-Helmholtz KHr_128, Taylor-Green TGVL_128, strong heater H1_128, weak heater Q1a_128), all held
out from training.  Same CLI as full.py (data / train / apriori / split)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import full as FU  # noqa: E402  (configures wle for the four-test-case split)

W = FU.W
FU.CAMPAIGN = W.CAMPAIGN = "full_campaign_four_test_cases_128_20261026"
SPLIT = {"HOT_64": "train", "SLABprm_64": "train", "KHm_64": "train", "HOT_128": "train", "TGVm_64": "val",
         "KHr_128": "test", "TGVL_128": "test", "H1_128": "test", "Q1a_128": "test"}
FU.SPLIT.clear()
FU.SPLIT.update(SPLIT)
W.SPLIT.clear()
W.SPLIT.update(SPLIT)
W.PROD_RUNGS.clear()
W.PROD_RUNGS.update({c: list(FU.S5R.CASES[c]["M"]) for c in SPLIT})
W.CASE_WORDS.update({"HOT_128": "hot conduction bump 128^3", "KHr_128": "Kelvin-Helmholtz 128^3",
                     "TGVL_128": "Taylor-Green 128^3", "H1_128": "strong heater 128^3", "Q1a_128": "weak heater 128^3"})

if __name__ == "__main__":
    sys.exit(FU.main())
