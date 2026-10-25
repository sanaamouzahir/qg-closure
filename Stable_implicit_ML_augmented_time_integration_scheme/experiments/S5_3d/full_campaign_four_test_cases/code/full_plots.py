"""full_plots.py -- the learned-estimate a-priori plot of the full campaign (OUT/png/learned_estimate_a_priori/), jax-free:
the campaign-2 plot code (plots_wle.estimate_apriori) on this campaign's a_priori.json; captions in md."""
import argparse
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(CODE)), "warm_start_and_learned_estimate", "code"))
import plots_wle as PW  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    say = lambda m: print(m, flush=True)               # noqa: E731
    F = PW.Folder(a.out, "learned_estimate_a_priori", say)
    PW.estimate_apriori(F, a.out, "learned_estimate", {})
    n = F.close()
    if n == 0:
        say("ZERO-PNG FAILURE: learned_estimate_a_priori")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
