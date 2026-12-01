"""cmp20_table.py -- the ARK3 / ARK4 solve-family price table of one case for the cost-at-target job = wp16's
wp_table.py UNCHANGED (rcs.py 1b542438 V2 protocol: the case's 5 sample states -- the SAME states as the case's own V2
table, staged into OUT/work/samples -- every component key, the shifted-solve families at each given N, the net forward),
ALONE on the card, with the case wired first by its group (cmp20_cmp.prewire).  Written to OUT/tables/<case>__cmp20.json.
    <jax py> -B cmp20_table.py --plan P --case C -- table|dry --case C --out OUT --work W --dts ark3:N,.. ark4:N,.. --tag cmp20"""
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(1, CODE)
import cmp20_cmp as CC  # noqa: E402  (paths; no jax at import)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 5 or argv[0] != "--plan" or argv[2] != "--case" or argv[4] != "--":
        raise SystemExit("usage: cmp20_table.py --plan P --case C -- <wp_table args>")
    P = json.load(open(argv[1]))
    CC.prewire(P["cases"][argv[3]]["group"])
    import wp_table
    return wp_table.main(argv[5:])


if __name__ == "__main__":
    sys.exit(main())
