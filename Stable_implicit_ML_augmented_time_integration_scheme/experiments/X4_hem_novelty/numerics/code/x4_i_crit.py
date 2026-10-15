"""X4 (i) addendum: critical angle phi_D for sum-stability (Theorem D): largest phi such that for every |x| the boundary
locus deficit min_theta Re z(theta) + Re x >= -1e-10*max(1,|x|). Bisection; r scanned on logspace(-2, 3, 801) with
1440-angle locus + refinement (x4_ijk.deficit), and direct |zeta| confirmation at the worst point. Run: python -I -B x4_i_crit.py"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_ijk as K
import x4_exact as X
R = np.logspace(-2, 3, 801)
def worst(phi):
    best = (1.0, None)
    for r in R:
        x = r * (-math.cos(math.radians(phi)) + 1j * math.sin(math.radians(phi)))
        d = K.deficit(x, n=1440)
        if d["rel_deficit"] < best[0]: best = (d["rel_deficit"], d)
    return best
out = {"scan": {}}
for phi in (70, 75, 78, 80, 81, 82, 83, 84, 85):
    w = worst(phi); out["scan"][str(phi)] = {"min_rel_deficit": w[0], "at": w[1]}
lo, hi = 0.0, 85.0
for phi in sorted(float(p) for p in out["scan"]):
    if out["scan"][str(int(phi)) if phi.is_integer() else str(phi)]["min_rel_deficit"] < -1e-10: hi = phi; break
    lo = phi
while hi - lo > 1e-4:
    mid = 0.5 * (lo + hi)
    if worst(mid)[0] < -1e-10: hi = mid
    else: lo = mid
out["phi_D_deg"] = [lo, hi]
w = worst(hi); d = w[1]
x = complex(*d["x"])
out["at_phi_D_plus"] = d
# direct confirmation: |zeta| at z just inside Re(x+z) < 0 near the locus minimum
C = K.C_at(x)
z1, z2 = K.locus_z(C, x, np.array([d["theta_at_min"]]))
zl = z1[0] if abs(z1[0].real - d["min_Re_z"]) < abs(z2[0].real - d["min_Re_z"]) else z2[0]
zin = complex(-x.real - 1e-3 * max(1, abs(x)) * 0 + (zl.real + x.real) * 0.5 - x.real * 0, zl.imag)  # placeholder
zin = complex(zl.real + 0.5 * (-x.real - zl.real), zl.imag)
out["direct_rho_inside_halfplane_near_locus"] = {"z": [zin.real, zin.imag], "Re(x+z)": zin.real + x.real,
                                                  "rho": float(K.rho(C, x, np.array([zin]))[0])}
json.dump(out, open(os.path.join(X.NUM, "out", "x4_i_crit.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
