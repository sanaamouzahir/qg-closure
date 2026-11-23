"""test_lk_slab.py -- Lecoanet 2-D KH lane, feasibility gate (23 Nov): does the LOCKED 3-D HERM heat-solve path accept a
thin periodic slab (Nx != Ny != Nz)?  Real module, numpy twin (x3_heatpc is backend-generic: the GPU kernel runs the
same build_levels through jax.numpy inside L3D.solve -> jax_kernels.mg_apply).  Pure python + numpy, no jax.
  cubic      the production 64^3 / 128^3 hierarchy builds (control)
  slab       128x256x4, 256x512x4, 512x1024x4, 128x256x5 (box 1 x 2, square cells, dz = 4 dx): refused?  (the lane
             now runs Nz = 5 through the x-y MG of lk_mg.py: ruling 1; this test documents the locked MG unchanged)
  any_noncubic 128x256x16, 128x256x128, 2-D (Nz = 1): refused?
  cubic_box  the only accepted alternative for a 1 x 2 box: N^3 with dy = 2 dx (non-square cells) -- cell count
Exit 0 = every expectation below held (the slab IS refused; that is the finding, not a pass of the lane)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
X3 = os.path.join(SI, "experiments", "X3_numerics_lane", "code", "item1_heatpc")
sys.path.insert(0, X3)
import x3_heatpc as X  # noqa: E402

X3_SHA = "3151edd6f28a0f2089dc71e6e0de1c55f87f0435c17d8a2d6275a65d6dafd15f"   # = ORCD main tree copy (checked 23 Nov)


def levels(shape, L=(1.0, 2.0, None)):
    nx, ny, nz = shape
    dx = (L[0] / nx, L[1] / ny, (4.0 * L[0] / nx) if L[2] is None else L[2] / nz)
    D = np.ones(shape)
    kf = tuple(np.full(shape, 2e-5) for _ in range(3))
    return X.build_levels(np, kf, D, dx)


def outcome(shape):
    try:
        levs = levels(shape)
        return "accepted (%d levels: %s)" % (len(levs), [tuple(l["D"].shape) for l in levs])
    except AssertionError as ex:
        return "REFUSED: %s" % (ex.args[0],)
    except Exception as ex:  # noqa: BLE001
        return "ERROR %s: %s" % (type(ex).__name__, ex)


def main():
    import hashlib
    got = hashlib.sha256(open(os.path.join(X3, "x3_heatpc.py"), "rb").read()).hexdigest()
    print("x3_heatpc.py sha256 %s (%s ORCD main tree)" % (got, "==" if got == X3_SHA else "!="))
    ok = got == X3_SHA
    exp = {(64, 64, 64): "accepted", (128, 128, 128): "accepted",
           (128, 256, 4): "REFUSED", (256, 512, 4): "REFUSED", (512, 1024, 4): "REFUSED", (128, 256, 5): "REFUSED",
           (128, 256, 16): "REFUSED", (128, 256, 128): "REFUSED", (128, 256, 1): "REFUSED"}
    for sh, want in exp.items():
        o = outcome(sh)
        good = o.startswith(want)
        ok = ok and good
        print("  %-16s %s   [expected %s: %s]" % (sh, o, want, "ok" if good else "MISMATCH"))
    for n in (128, 256, 512):
        print("  cubic-box alternative N=%d: %d^3 = %.1f M cells (slab Nz=4: %.2f M) -> x%d cells, dy = 2 dx" % (
            n, n, n ** 3 / 1e6, n * 2 * n * 4 / 1e6, n ** 3 // (n * 2 * n * 4)))
    print("RESULT: %s" % ("expectations held (slab refused by the locked MG preconditioner)" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
