"""E-a scalar follow-up: the remainder delta with Re delta > 0 is a truly growing mode (|e^z| > 1), so rho > 1 there is
not an instability.  Report (i) max rho over remainders with Re delta <= 0 and (ii) max rho / max(1, |e^{zL+zN}|) over
all remainders.  Same grid as partE_a_scalar.py."""
import json, os
import numpy as np
import ewlib as L
B = L.B
def rho_mu(zL, zN):
    w = B.weights(zL)
    a = 1.0 - w["Wnp1"] * zN - w["Wd"] * zN * (zL + zN); b = w["R"] + w["Wn"] * zN; c = w["Wnm1"] * zN
    d = np.sqrt(b * b + 4 * a * c)
    return np.maximum(np.abs((b + d) / (2 * a)), np.abs((b - d) / (2 * a))), a
th = np.linspace(1e-3, np.pi, 1500)
s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
cst = {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60}
ReG = (sum(v * np.exp(1j * k * th) for k, v in cst.items()) * (1 - np.exp(-1j * th))).real
out = {}
for rmax in (0.1, 0.3, 1.0):
    ds = [r * np.exp(1j * p) for r in (0.1, 0.3, 1.0) if r <= rmax for p in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    m1, m2, at1, at2 = -1, -1, None, None
    for xh in (0, -0.1, -0.5, -1, -2, -5, -10, -22, -50, -100.0):
        for C in np.concatenate([np.linspace(0.05, 12, 120), np.linspace(12.5, 64, 60)]):
            for sg in (1, -1):
                zL = xh - 1j * sg * s6 * C
                k = np.abs(s6 * C) <= 100
                for d in ds:
                    zN = -ReG * C + d
                    r, _ = rho_mu(zL[k], zN[k])
                    ex = np.maximum(1.0, np.abs(np.exp(zL[k] + zN[k])))
                    if d.real <= 1e-12 and r.max() > m1:
                        m1, at1 = float(r.max()), (xh, float(C), [d.real, d.imag])
                    q = (r / ex).max()
                    if q > m2:
                        m2, at2 = float(q), (xh, float(C), [d.real, d.imag])
    out["|delta|<=%g" % rmax] = {"max_rho_Re_delta<=0": m1, "at": at1, "max_rho_over_max(1,|e^z|)": m2, "at2": at2}
    print(rmax, out["|delta|<=%g" % rmax], flush=True)
json.dump(out, open(os.path.join(B.E9, "results", "partE", "partE_a_remainder.json"), "w"), indent=1, default=str)
