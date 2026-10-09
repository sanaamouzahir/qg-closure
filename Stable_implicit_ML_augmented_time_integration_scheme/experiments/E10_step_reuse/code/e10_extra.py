"""E10 extra entry (user ruling 2026-10-06: the ERROR-RELATIVE answer check decides).  Runs the 50-step weak heater
128^3 20x lockstep cell for baseline + one named variant, with exactly the e10_gpu.run_cell code the chain uses.
Imports jax only in run -> Slurm GPU job only.  Never edits or re-runs any chain entry.
    python e10_extra.py --variant <name>
Entry id: X|Q1a_128|x20|n50|<name> (results/entries/X__Q1a_128__x20__n50__<name>.json)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e10_gpu as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    a = ap.parse_args()
    assert a.variant in G.VARIANTS and a.variant not in ("B", "V13"), a.variant
    eid = "X|Q1a_128|x20|n50|%s" % a.variant
    if G.done(eid):
        print("already recorded", eid)
        return
    G._jax_imports()
    G.log("start %s" % eid)
    cx = G.WK.Ctx("Q1a", 128)
    row = G.guarded(G.run_cell, cx, eid, 20.0, 50, ["B", a.variant], "Q1a_128")
    row["note"] = ("user ruling 2026-10-06: error-relative check decides; this is the 50-step run of the error-relative "
                   "winner on the weak-heater 20x 10-step cell")
    G.write(eid, row)


if __name__ == "__main__":
    main()
