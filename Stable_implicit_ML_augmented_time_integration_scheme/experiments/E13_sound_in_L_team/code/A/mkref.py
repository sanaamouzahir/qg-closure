"""E13 PART_A: reference states for order.py.  Usage: python mkref.py <prob>  -> results/A/refs/<prob>.npz
Stores u(T) and, per M, u(k dt) for k = 0..3 (Richardson RK3, probs.ref_to) with the self-error estimates."""
import json
import os
import sys
import time

import numpy as np

import probs as P
import remedies as R

E13 = os.path.abspath(os.path.join(R.HERE, "..", ".."))
OUT = os.path.join(E13, "results", "A", "refs")
os.makedirs(OUT, exist_ok=True)
prob = sys.argv[1]
import flswitch                         # '<prob>_fl<k>': reference for the floored WENO5-Z eps operator
S = P.setup(flswitch.flinstall(prob)[0])
dx, h, T, smax, u0 = S["dx"], S["h"], S["T"], S["smax"], S["u0"]
t0 = time.time()
d = {}
uT, eT = P.ref_to(u0, T, dx, smax)
d["uT"], d["errT"] = uT, eT
scale = float(np.linalg.norm(uT - S["ubg"]))
errs = {"T": eT / scale}
for M in (0.125, 0.25, 0.5, 1, 2, 4, 8):
    dt = M * h
    d["M%g_t0" % M] = u0.copy()
    for k in (1, 2, 3):
        u, e = P.ref_to(u0, k * dt, dx, smax)
        d["M%g_t%d" % (M, k)] = u
        errs["M%g_t%d" % (M, k)] = e / scale
np.savez(os.path.join(OUT, prob + ".npz"), **d)
json.dump({"prob": prob, "rel_self_errors": errs, "scale": scale, "wall": time.time() - t0},
          open(os.path.join(OUT, prob + "_info.json"), "w"), indent=1)
print(prob, errs, time.time() - t0)
