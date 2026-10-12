"""E31 lane R: errors of saved end / last-good states against the references, computed AFTER the run (for cells that
ran before their reference states existed).  Pure numpy, no jax.  The norm is the scheme norm of e8_scheme.Norm
VERBATIM in numpy: scales s_i = max|u_ref,i| (0 -> 1), w_i = 1 / (s_i sqrt(5 N_cells)), err = sqrt(sum ((u - u_ref) w)^2).
The reference folder / key / reconstruction come from e31_run.refs() with the entry's reconstruction arm; a state is
scored only if the reference file exists and its reconstruction equals the arm.
Output: results/<lane>/rescore/<entry>.json {"errs": {c: err}, "ref": registry row, ...}; never touches the entry.
    python e31_rescore.py <lane> [entry-id ...]       (default: every entry of the lane with saved states)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
POOL_STATES = "/orcd/pool/005/sanaamz/E31/states"


def norm_err(u, uref):
    s = np.max(np.abs(uref.reshape(5, -1)), axis=1)
    s = np.where(s == 0.0, 1.0, s)
    ncell = int(np.prod(uref.shape[1:]))
    w = (1.0 / (s * np.sqrt(5.0 * ncell))).reshape((5,) + (1,) * (uref.ndim - 1))
    return float(np.sqrt(np.sum(((u - uref) * w) ** 2)))


def main():
    lane = sys.argv[1]
    os.environ["E31_LANE"] = lane
    sys.path.insert(0, HERE)
    import e31_run as R                                      # pure python at import (no jax)
    ids = sys.argv[2:]
    if not ids:
        ids = [os.path.basename(p)[:-5].replace("__", "|") for p in glob.glob(os.path.join(R.ENT, "*.json"))]
    out_dir = os.path.join(R.LRES, "rescore")
    os.makedirs(out_dir, exist_ok=True)
    for eid in sorted(ids):
        kind, case, M, mode = R.parse(eid)
        opts = eid.split("|")[3].split("+")[1:]
        R.RUN["recon"] = "WENO5Z" if "weno5z" in opts else "UPWIND5"
        R.REFMODE["legacy"] = kind in ("SMOKE", "IDCHK")
        d = os.path.join(POOL_STATES, lane, eid.replace("|", "__"))
        if not os.path.isdir(d):
            continue
        errs, miss = {}, []
        for p in sorted(glob.glob(os.path.join(d, "*.npy"))):
            tag, c = os.path.basename(p)[:-4].split("_", 1)
            cf = float(c.replace("p", "."))
            rp = R.ref_path(case, cf)
            if rp is None:
                miss.append(c)
                continue
            u, ur = np.load(p), np.load(rp)
            assert u.dtype == np.float64 and ur.shape == u.shape, (p, rp)
            errs["%s@%s" % (tag, c)] = norm_err(u, ur)
        rec = {"entry_id": eid, "errs": errs, "missing_ref_units": miss, "recon_arm": R.RUN["recon"],
               "ref": R.refs().get(R.ref_key(case)), "norm": "e8_scheme.Norm (scales of u_ref) in numpy"}
        q = os.path.join(out_dir, eid.replace("|", "__") + ".json")
        with open(q + ".tmp", "w") as fh:
            json.dump(rec, fh, indent=1)
        os.replace(q + ".tmp", q)
        print(eid, errs, "missing:", miss)


if __name__ == "__main__":
    main()
