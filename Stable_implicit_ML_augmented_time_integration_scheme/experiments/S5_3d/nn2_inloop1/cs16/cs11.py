"""cs11.py -- the Eref arms as their OWN job (Sanaa 17 Nov: hold lifted): HERM+Eref and HERMES+Eref on the 7 cases x the
approved ladders (302 runs) in RUN/eref/ (cs7's tasks: cs_solver_eref.py, CS_PIECE_EREF=on, the ruled e_ref source), with
cs9's packing check (card total) and OOM-aware retries.  Refused unless RUN/done/eref_gate_v2.json says ok (the off arm
bit-identical to base under the fixed comparator).
    python -B cs11.py runs --out RUN"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402
import cs9  # noqa: E402,F401  (packing check + OOM-aware tries installed on cs)
import cs7  # noqa: E402


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("runs",))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    g = cs.rjson(os.path.join(a.out, "done", "eref_gate_v2.json")) or {}
    if not g.get("ok"):
        cs.say("REFUSED: the Eref gate (done/eref_gate_v2.json) is not ok")
        return 2
    T = cs7.tasks(a.out)
    return cs.run_dag(a.out, T, int(os.environ.get("CS_NPROC", "9")), "Eref arms, %d runs" % len(T))


if __name__ == "__main__":
    sys.exit(main())
