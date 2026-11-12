"""nzm_n2d3.py -- lock 2 ENTRY POINT for the NN2 data generator with the zero-mean net (in-loop records).
    <jax py> -B experiments/S5_3d/nn2_lock2/code/nzm_n2d3.py <the n2d3.py arguments, unchanged>
= experiments/S5_3d/nn2_data_v3/code/n2d3.py, UNCHANGED, run in this process after nzm.activate():
  - N2D3_NET must be a STAMPED zero-mean checkpoint (nzm.stamp_dir) for every command that runs the scheme (lane, worker,
    smoke, toy16); anything else is refused (exit 2): an unprojected net goes through n2d3.py itself;
  - n2d3.make_scheme_net loads the net with ml3d.g7.models.load_net -> nzm's hook -> a ZeroMeanNet, and builds the scheme
    with nnj.scheme -> rhem3.RHEM3 -> nzm's subclass, which installs the projection (C2's, nzm.install) at construction.
Records: n2d3 writes the net input as dict(net=<the stamped dir>, net_weights_sha256=<its own sha>, ...) into every
record's provenance and the in-loop meta.json 'net', so these records name the zero-mean net and n2v2 combine refuses to
mix them with records of the unprojected net (different sha).  N2D3_NET_SHA256 = the STAMPED dir's weights sha.
Job bodies that start n2d3.py workers must start this file instead (not provided: nothing deployed)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
GEN = os.path.join(S5, "nn2_data_v3", "code")
for _d in (CODE, GEN):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import nzm  # noqa: E402

SCHEME_CMDS = ("lane", "worker", "smoke", "toy16")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SCHEME_CMDS:
        nzm.require_stamped(os.environ.get("N2D3_NET"), "N2D3_NET")
    rec = nzm.activate()
    print("[nzm_n2d3] lock 2 zero-mean entry: %s" % rec, flush=True)
    import n2d3                                                 # its own path setup (stamped tree first) on import
    return n2d3.main(argv)


if __name__ == "__main__":
    sys.exit(main())
