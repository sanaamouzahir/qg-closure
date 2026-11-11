"""hq_lowq_gen.py -- addition 1 (Sanaa 11 Nov): out-of-loop records with clean q in (0.2, 0.4) -- the band where the net
runs (gate 0.2) but was never trained or scored.  The EXISTING nn2_data_v3 generator of the data tree (n2d3.run_lane ->
n2d3_core.run_step, plain g10p, no net) with ONE change, made in memory and recorded in every record (q_band_useful) and
meta.json (useful.q): the useful-pass window Q_LO, Q_HI = 0.2, 0.4 (exclusive) instead of 0.4, 1.  Everything else
(budget 10, k >= 2, floor drop, recording stop at the first q > 1, labels, splits) unchanged.  Small subset: per case and
rung, PER_RUNG steps of the reduced plan evenly spread (K.pick), split over NLANES lanes (lane = this process).
  python hq_lowq_gen.py lane --case C --lane i --nlanes n --per-rung m     (N2D3_OUT = output; GPU; resumable)
  python hq_lowq_gen.py assemble                                           (trainer layout under $N2D3_OUT/trainer_root)
  python hq_lowq_gen.py list --per-rung m                                  (the selected sample ids, no jax)"""
import argparse
import os
import sys

TREE = os.environ["S5_CODE_ROOT"]
CODE = os.path.join(TREE, "experiments", "S5_3d", "nn2_data_v3", "code")
sys.path.insert(0, CODE)
import n2d3_names as NM  # noqa: E402

NM.Q_LO, NM.Q_HI = 0.2, 0.4 - 1e-12             # THE one change (in memory; n2d3_core.useful reads NM at call time)
import n2d3_core as K  # noqa: E402


def selected(case, per_rung):
    rows = K.plan_list("reduced", [case])
    out = []
    for N in NM.RUNGS[case]:
        rr = sorted([r for r in rows if int(r["N"]) == int(N)], key=lambda r: r["step"])
        out += K.pick(rr, per_rung, "even")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("lane", "assemble", "list"))
    ap.add_argument("--case")
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--nlanes", type=int, default=1)
    ap.add_argument("--per-rung", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "list":
        for c in NM.CASES:
            for r in selected(c, a.per_rung):
                print(r["sid"], r["split"], r["priority"])
        return 0
    if a.cmd == "assemble":
        out = os.environ["N2D3_OUT"]
        K.assemble(out, os.path.join(out, "trainer_root"))
        return 0
    import n2d3 as D                              # the generator driver (path setup, jax side, CaseCtx, run_lane)
    assert D.NM is NM and D.K is K and NM.Q_LO == 0.2, "the patched names module must be the one the driver uses"
    sel = selected(a.case, a.per_rung)
    only = set(r["sid"] for i, r in enumerate(sel) if i % a.nlanes == a.lane)
    print("[lowq] %s lane %d/%d: %d steps, Q band [%g, %g]" % (a.case, a.lane, a.nlanes, len(only), NM.Q_LO, NM.Q_HI),
          flush=True)
    return D.run_lane(a.case, "reduced", os.environ["N2D3_OUT"], only=only)


if __name__ == "__main__":
    sys.exit(main() or 0)
