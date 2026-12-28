"""hp_table3.py -- 3-D child entry of the HERM-family tables (28 Dec, fix of job 34995713).  ADDITIVE: it runs
tgv_price_fix_20261228/tcp_table.py's main UNCHANGED, after putting THIS deployed tree's root first on sys.path.

Why (job 34995713, all 5 3-D TGV tables, 5 s each, rc 1):
    tcp_axpy.py line 51  orig = C3.axpy_slope
    AttributeError: module 'integrators.tools.cost3d' has no attribute 'axpy_slope'
  tcp_table.main imports integrators.tools.cost3d BEFORE wp_table is imported.  wp_table moves the tree root to
  sys.path[0] at its import (wp_table.py lines 36-38), so cmp20_table alone (the comparator's 3-D tables) always got the
  tree's cost3d.  In a 3-D child, sp_v2_chain.entry3 sets sys.path[0] = the script's folder (which drops the tree root
  that cs_case had put there), so the import fell through to the venv's jax_fvm_parent.pth = the OLD home code copy
  (~/Stable_implicit_ML_augmented_time_integration_scheme, cost3d.py of 29 Oct, no axpy_slope).  The 2-D children never
  hit it: lk_chain.entry keeps the tree root first.
Fix: the tree root first (wp_table's own rule, done earlier), then a hard check that integrators.tools.cost3d is THIS
tree's file (else STOP, rc 2) -- a stale package can never price a table silently -- then tcp_table.main.
    <jax py> -B sp_v2_chain.py entry hp_table3.py --plan P --case C -- table --case C --out OUT ... (as tcp_table.py)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
FIX = os.path.join(S5, "tgv_price_fix_20261228")


def under(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


def wire():
    """tree root first; cost3d imported and checked to be this tree's.  Returns the cost3d module."""
    while SI in sys.path:
        sys.path.remove(SI)
    sys.path.insert(0, SI)
    m = sys.modules.get("integrators")
    if m is not None and not under(getattr(m, "__file__", "") or "", SI):
        raise SystemExit("hp_table3: STOP: integrators already imported from %s (not this tree %s)" % (m.__file__, SI))
    if FIX not in sys.path:
        sys.path.insert(1, FIX)
    from integrators.tools import cost3d as C3
    if not under(C3.__file__, SI):
        raise SystemExit("hp_table3: STOP: integrators.tools.cost3d is %s, not this tree's (%s)" % (C3.__file__, SI))
    if not callable(getattr(C3, "axpy_slope", None)):
        raise SystemExit("hp_table3: STOP: %s has no axpy_slope" % C3.__file__)
    print("[hp_table3] cost3d %s (tree root first)" % C3.__file__, flush=True)
    return C3


def main(argv=None):
    wire()
    import tcp_table
    return tcp_table.main(argv)


if __name__ == "__main__":
    sys.exit(main())
