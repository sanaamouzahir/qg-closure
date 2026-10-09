"""E13 coordinator, U11: option B's max rho inside |z_N| <= 2 is 2.099 in the scalar map (E9 part B) and 2.106 in the
weight search (E9 part E-b).  Hypothesis: grid density.  Test: the true supremum by local maximisation of rho(z_L, z_N)
from many starts over the box z_L = x_h + i y (x_h in [-100, 0], y in [0, 100]), z_N = r e^{i phi}, r <= 2,
phi in [90, 270] deg, with OPTION B weights (production e8_weights, imported read-only; relaxed weights NOT installed).
rho = max |root| of the production scalar_roots."""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "base"))
import bc_common as B  # noqa: E402

assert abs(B.W.WNP1[1] - (-0.6274543117664)) < 1e-12, "option B weights expected"


def rho(p):
    xh, y, r, ph = p
    zL = xh + 1j * y
    zN = r * np.exp(1j * ph)
    a, b = B.FM.scalar_roots(np.array([zL]), np.array([zN]))
    return float(max(abs(a[0]), abs(b[0])))


def clip(p):
    return np.array([min(0.0, max(-100.0, p[0])), min(100.0, max(0.0, p[1])), min(2.0, max(0.0, p[2])),
                     min(1.5 * np.pi, max(0.5 * np.pi, p[3]))])


# coarse scan to seed
xs = np.concatenate([[0], -np.geomspace(0.01, 100, 40)])
ys = np.geomspace(0.01, 100, 400)
rs = np.linspace(0.05, 2, 40)
phs = np.linspace(0.5 * np.pi, 1.5 * np.pi, 73)
best = []
for xh in xs[:12]:
    ZL = xh + 1j * ys[:, None, None]
    ZN = rs[None, :, None] * np.exp(1j * phs[None, None, :])
    a, b = B.FM.scalar_roots(ZL * np.ones_like(ZN), ZN * np.ones_like(ZL))
    R = np.maximum(abs(a), abs(b))
    idx = np.unravel_index(np.argsort(R.ravel())[-5:], R.shape)
    for i, j, k in zip(*idx):
        best.append((R[i, j, k], [xh, ys[i], rs[j], phs[k]]))
best.sort(key=lambda t: -t[0])
grid_max = best[0][0]
res = []
for r0, p0 in best[:20]:
    o = minimize(lambda p: -rho(clip(p)), np.array(p0), method="Nelder-Mead",
                 options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 20000})
    pc = clip(o.x)
    res.append({"start_rho": r0, "start": p0, "rho": rho(pc), "at": pc.tolist()})
res.sort(key=lambda t: -t["rho"])
out = {"doc": __doc__, "grid_max": grid_max, "local_max": res[0], "top5": res[:5]}
print(json.dumps(out | {"doc": ""}, indent=1))
json.dump(out, open(os.path.join(HERE, "..", "..", "results", "COORD", "u11_optionB_maxrho.json"), "w"), indent=1)
