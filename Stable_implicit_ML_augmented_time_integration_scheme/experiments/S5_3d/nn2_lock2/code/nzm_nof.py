"""nzm_nof.py -- lock 2 ENTRY POINT for the net on / off acceptance run (nof -> hfa.one_run) with the zero-mean net.
    <jax py> -B experiments/S5_3d/nn2_lock2/code/nzm_nof.py <the nof.py arguments, unchanged>
= experiments/S5_3d/nn2_netonoff/code/nof.py, UNCHANGED, run in this process after nzm.activate():
  - 'run --arm net': N2D3_NET must be a STAMPED zero-mean checkpoint (nzm.stamp_dir), N2D3_NET_SHA256 its own sha;
    anything else is refused (exit 2).  'run --arm plain', 'compare', 'reprice' run exactly as nof.py;
  - nof loads the net with ml3d.g7.models.load_net -> nzm's hook -> a ZeroMeanNet; nnj.run_arm -> nnj.scheme ->
    rhem3.RHEM3 -> nzm's subclass installs the projection at construction, BEFORE nof's own instrumentation
    (nof_core.install: pass recorder + net timing), the order of the diag recorder's C2 arm.
The row records the net as nof does (path = the stamped dir, sha = its own); use a separate NOF_OUT / --out for
zero-mean runs (nof's arm folders are named by arm, not by net)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
NOF = os.path.join(S5, "nn2_netonoff", "code")
for _d in (CODE, NOF):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import nzm  # noqa: E402


def net_arm(argv):
    if not argv or argv[0] != "run":
        return False
    for i, a in enumerate(argv):
        if a == "--arm" and i + 1 < len(argv):
            return argv[i + 1] != "plain"
        if a.startswith("--arm="):
            return a.split("=", 1)[1] != "plain"
    return False


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if net_arm(argv):
        nzm.require_stamped(os.environ.get("N2D3_NET"), "N2D3_NET")
    rec = nzm.activate()
    print("[nzm_nof] lock 2 zero-mean entry: %s" % rec, flush=True)
    import nof
    return nof.main(argv)


if __name__ == "__main__":
    sys.exit(main())
