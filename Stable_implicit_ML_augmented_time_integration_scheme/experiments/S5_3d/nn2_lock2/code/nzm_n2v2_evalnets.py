"""nzm_n2v2_evalnets.py -- lock 2 ENTRY POINT for the offline scorer n2v2 evalnets with zero-mean nets.
    <jax py> -B experiments/S5_3d/nn2_lock2/code/nzm_n2v2_evalnets.py [extra n2v2 arguments]
= experiments/S5_3d/nn2_retrain_v2/code/n2v2.py evalnets, UNCHANGED, after nzm.activate() + nzm.patch_predictor:
  - a STAMPED net dir among the nets evalnets scores (the job's nets + N2V2_COMPARE_NETS) loads as a ZeroMeanNet, and
    n2v2_train.predictor of it returns the inner net's prediction with each (sample, field)'s mean removed
    (nzm.remove_mean on the raw net output, before evalnets' own q-free scale: a per-field constant, so the projection
    commutes with it);  every other net is scored exactly as by n2v2.py.
  - only 'evalnets' runs here (the trainer and its selection are unchanged, Sanaa 11 Nov: the target is zero-mean).
Label the stamped net distinctly in N2V2_COMPARE_NETS (e.g. out_zm=<stamped dir>)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
N2V2 = os.path.join(S5, "nn2_retrain_v2", "code")
for _d in (CODE, N2V2):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import nzm  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "evalnets":
        argv = argv[1:]
    if any(not a.startswith("-") for a in argv):
        print("[nzm_n2v2_evalnets] REFUSED: only the evalnets command runs here (got %s)" % argv, flush=True)
        return 2
    rec = nzm.activate()
    import n2v2
    import n2v2_train as TR
    nzm.patch_predictor(TR)
    print("[nzm_n2v2_evalnets] lock 2 zero-mean entry: %s; n2v2_train.predictor -> nzm (ZeroMeanNet only)" % rec,
          flush=True)
    return n2v2.main(["evalnets"] + argv)


if __name__ == "__main__":
    sys.exit(main())
