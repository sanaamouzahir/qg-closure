"""cs_samples.py -- the V2 price table's sample states of one sweep case (rcs.gen_states: c 0, W/4, W/2, 3W/4 by an
UNTIMED RK3 at h_RK3/4 under the case's smooth flux, saved under WORK/samples/<case>/), computed in the PACKED phase of
the job so the table step that runs ALONE (cs_table.py, rcs.gen_states reuses the saved files) only times.  Exactly the
wiring of wp_table.table (g10p.wire after cs_wire; foc._wire on this sweep's reference record) and rcs's own function.
    <jax py> -B cs_samples.py --case C --work W"""
import argparse
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"), os.path.join(S5, "lowq_recost", "code"),
           os.path.join(INL, "code"), os.path.join(S5, "nn2_lock2", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import cs_wire  # noqa: E402
import cs_case  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args(argv)
    cs_wire.wire()
    cs_case._peak_at_exit("samples:" + a.case)
    while SI in sys.path:
        sys.path.remove(SI)
    sys.path.insert(0, SI)
    mf0 = {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    import rcs as R                                     # rcs sets the table's 0.95 cap at import: this process is PACKED
    for k, v in mf0.items():                            # -> the job's cap restored before any jax backend exists
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    import g10p as G1
    L, H = G1.wire()
    R.CASE_OF[0] = a.case
    ns = argparse.Namespace(out=os.environ["G10P_SRC_OUT"], work=os.environ["G10P_SRC_WORK"], case=a.case, window=None,
                            toy_base=None, grid_every=None)
    case, rf, rrec, rel = L.F._wire(ns)
    from integrators.tools import ledger3d as LG
    import jax
    import numpy as np
    W = float(case.spec["cend"])
    states, info = R.gen_states(case, rf, LG, np, jax, a.work, n_gen=int(4 * W))
    print("[cs_samples] %s: %d states, gen wall %.0f s -> %s" % (a.case, len(states), info.get("gen_wall_s", -1),
                                                                 os.path.join(a.work, "samples", a.case)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
