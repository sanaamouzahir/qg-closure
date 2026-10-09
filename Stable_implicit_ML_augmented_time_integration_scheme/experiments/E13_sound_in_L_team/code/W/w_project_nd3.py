"""PART_W: project a weight set onto the q == 0 family with n_d of degree 3 (n_{d,4} = 0, like option B), all other
numerators degree 4: minimal change (least squares in the scaled coefficients c_k / 0.3^k).  Asserts the order
conditions, q == 0 and production compatibility; writes results/W/weights_<name>_nd3.json.
Why: a degree-4 n_d with n_{d,4} < 0 always has a growing-mode pole far out on the heat axis (b -> |n_d4|/gamma^5 > 0,
a = -W_d -> 0); with n_{d,4} > 0, W_d > 0 there.  n_{d,4} = 0 removes the sign question (asymptotics then set by n_{d,3}).
Usage: python w_project_nd3.py <weights json>"""
import json, os, sys
import numpy as np
import w_lin as WL
src = WL.load_set(sys.argv[1])
fam = WL.FamilyQ0(4, q0=True, scale=0.3, degs=(4, 4, 4, 3))
cp, Nb, A, b = fam.basis(WL.G0)
c0 = WL.pack({k: (list(src[k]) + [0.0] * 5)[:5] for k in ("n1", "nn", "nm", "nd")}, 4)
D = np.tile(0.3 ** np.arange(5), 4)
t = np.linalg.lstsq(Nb / D[:, None], (c0 - cp) / D, rcond=None)[0]
c = cp + Nb @ t
ws = WL.unpack(c, 4, WL.G0, 0.0, name=src["name"] + "_nd3")
WL.assert_set(ws, need_q0=True)
WL.assert_prod_compatible(ws)
assert abs(ws["nd"][4]) < 1e-15
ws["doc"] = "PART_W: %s projected onto q==0, n_d degree 3 (w_project_nd3.py); max coefficient change %.3e" % (
    src["name"], float(np.max(np.abs(c - c0))))
print(ws["doc"])
WL.dump("weights_%s.json" % ws["name"], ws)
