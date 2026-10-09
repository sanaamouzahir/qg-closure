"""E9 Part B: the scheme with sound in L, scalar model u' = (lamL + lamN) u, z_L = x_h + i y_ac complex.
Production weights imported (bc_common -> e8_weights).  CPU only.
  B1  |R(iy)| on y in (0, 200];  |W_{n+1}|, |W_n|, |W_{n-1}|, |W_d| on x = iy and x = -d + iy, d in {0.5, 2, 5, 22}
  B2  a xi^2 - b xi - c = 0, a = 1 - W_{n+1} zN - W_d zN (zL + zN), b = R + W_n zN, c = W_{n-1} zN:
      max rho, Schur-Cohn margins, |a| >= 1, over x_h in [-100, 0], y_ac in [0, 100], |zN| <= 3, arg zN in [pi/2, 3pi/2]
  B3  mu = a (M = E(zL) exactly): min Re mu for |zN| <= 2 and <= 3.
Cross-check: rho from the production FM.scalar_roots (independent code path) must equal rho here."""
import time

import numpy as np

import bc_common as B

T0 = time.time()
out = {"provenance_sha256": B.PROV, "weights": B.W.summary(), "slope": "FD (c = 1e-7) in production; not used here"}

# ------------------------------------------------------------------ B1
y = np.concatenate([np.logspace(-6, 0, 60001)[:-1], np.linspace(1.0, 200.0, 199001)])
w = B.weights(1j * y)
aR = np.abs(w["R"])
b1 = {"y_min": float(y[0]), "y_max": float(y[-1]), "n_y": int(y.size), "max_absR": float(aR.max()),
      "argmax_y": float(y[aR.argmax()]), "absR_le_1_everywhere": bool(np.all(aR <= 1.0 + 1e-15)),
      "max_absR_minus_1": float(aR.max() - 1.0)}
# monotone decrease of |R(iy)| in y?
d = np.diff(aR)
b1["absR_monotone_nonincreasing"] = bool(np.all(d <= 1e-15))
b1["absR_first_increase_y"] = float(y[1:][d > 1e-15][0]) if np.any(d > 1e-15) else None
# small-y behaviour: 1 - |R(iy)| ~ C y^k
ys = np.array([1e-3, 1e-2, 1e-1])
oneminus = 1.0 - np.abs(B.weights(1j * ys)["R"])
b1["one_minus_absR_small_y"] = {str(a): float(v) for a, v in zip(ys, oneminus)}
b1["small_y_order_fit"] = float(np.log(oneminus[1] / oneminus[0]) / np.log(10.0))
EXP_R = {2.0: 0.989, 5.0: 0.845, 20.0: 0.329, 100.0: 0.069}
b1["absR_table"] = [{"y": yy, "expected": e, "computed": float(abs(B.weights(1j * yy)["R"])),
                     "rel_diff": float(abs(B.weights(1j * yy)["R"]) / e - 1.0)} for yy, e in EXP_R.items()]
EXP_W = {"Wnp1": {1.0: 0.60, 5.0: 0.28, 10.0: 0.06, 50.0: 0.02}, "Wd": {1.0: 0.12, 5.0: 0.054, 10.0: 0.014,
                                                                         50.0: 0.0004}}
b1["W_imag_axis_expected_table"] = []
for k, tab in EXP_W.items():
    for yy, e in tab.items():
        c = float(abs(B.weights(1j * yy)[k]))
        b1["W_imag_axis_expected_table"].append({"weight": k, "y": yy, "expected": e, "computed": c,
                                                 "rel_diff": c / e - 1.0})
yw = np.concatenate([[0.0], np.logspace(-3, np.log10(200.0), 40001)])
scan = {}
for dd in (0.0, 0.5, 2.0, 5.0, 22.0):
    ww = B.weights(-dd + 1j * yw)
    ent = {}
    for k in ("Wnp1", "Wn", "Wnm1", "Wd", "R"):
        a = np.abs(ww[k])
        ip = int(a.argmax())
        tail = a[ip:]
        ent[k] = {"sup": float(a.max()), "y_at_sup": float(yw[ip]),
                  "at_y": {str(v): float(abs(B.weights(-dd + 1j * v)[k])) for v in (0.0, 1.0, 5.0, 10.0, 50.0, 200.0)},
                  "monotone_decay_after_peak": bool(np.all(np.diff(tail) <= 1e-15 * max(1.0, tail.max()))),
                  "finite": bool(np.all(np.isfinite(a)))}
        if not ent[k]["monotone_decay_after_peak"]:
            dz = np.diff(tail)
            ent[k]["first_rise_after_peak_y"] = float(yw[ip + 1:][dz > 1e-15 * max(1.0, tail.max())][0])
    scan["d=%g" % dd] = ent
b1["W_scans"] = scan
out["B1"] = b1


# ------------------------------------------------------------------ B2 / B3
def coeffs(zL, zN):
    ww = B.weights(zL)
    a = 1.0 - ww["Wnp1"] * zN - ww["Wd"] * zN * (zL + zN)
    b = ww["R"] + ww["Wn"] * zN
    c = ww["Wnm1"] * zN
    return a, b, c


def analyse(xh, ya, r, ph, tag):
    """Grid (xh, ya, r, ph); returns per-(xh, ya) reductions and global extremes."""
    res = {"tag": tag, "n_xh": len(xh), "n_ya": len(ya), "n_r": len(r), "n_phi": len(ph)}
    zN = (r[:, None] * np.exp(1j * ph[None, :])).ravel()
    rN = np.repeat(r, len(ph))
    phN = np.tile(ph, len(r))
    rho_map = np.zeros((len(ya), len(xh)))
    remu2_map = np.zeros_like(rho_map)
    glob = {"max_rho": -1.0, "min_SC_m1": np.inf, "min_SC_m2": np.inf, "min_abs_a": np.inf, "min_remu_r2": np.inf,
            "min_remu_r3": np.inf, "rho_gt1_count": 0, "a_lt1_count": 0, "sc_root_disagree": 0, "maxdiff_vs_FM": 0.0,
            "max_rho_away": -1.0}
    for i, x in enumerate(xh):
        zL = (x + 1j * ya)[:, None]
        a, b, c = coeffs(zL, zN[None, :])
        disc = np.sqrt(b * b + 4.0 * a * c)
        x1 = (b + disc) / (2.0 * a)
        x2 = (b - disc) / (2.0 * a)
        rho = np.maximum(np.abs(x1), np.abs(x2))
        # cross-check with the production scalar_roots (xi^2 - a' xi - b', a' = b/a, b' = c/a)
        q1, q2 = B.FM.scalar_roots(np.broadcast_to(zL, rho.shape), np.broadcast_to(zN[None, :], rho.shape))
        rhoF = np.maximum(np.abs(q1), np.abs(q2))
        glob["maxdiff_vs_FM"] = max(glob["maxdiff_vs_FM"], float(np.max(np.abs(rhoF - rho))))
        A2 = np.abs(a) ** 2
        m1 = (A2 - np.abs(c) ** 2) / A2
        m2 = (A2 - np.abs(c) ** 2 - np.abs(np.conj(a) * b + c * np.conj(b))) / A2
        remu = a.real
        sel2 = rN[None, :] <= 2.0 + 1e-12
        rho_map[:, i] = rho.max(axis=1)
        remu2_map[:, i] = np.where(sel2, remu, np.inf).min(axis=1)
        dist = np.abs(zL) + rN[None, :]
        away = dist > 1e-2
        for key, arr, fn in (("max_rho", rho, np.argmax), ("min_SC_m1", m1, np.argmin), ("min_SC_m2", m2, np.argmin),
                             ("min_abs_a", np.abs(a), np.argmin)):
            j = np.unravel_index(fn(arr), arr.shape)
            v = float(arr[j])
            if (fn is np.argmax and v > glob[key]) or (fn is np.argmin and v < glob[key]):
                glob[key] = v
                glob[key + "_at"] = {"x_h": float(x), "y_ac": float(ya[j[0]]), "zN": [float(zN[j[1]].real),
                                                                                      float(zN[j[1]].imag)]}
        ra = np.where(away, rho, -1.0)
        j = np.unravel_index(np.argmax(ra), ra.shape)
        if ra[j] > glob["max_rho_away"]:
            glob["max_rho_away"] = float(ra[j])
            glob["max_rho_away_at"] = {"x_h": float(x), "y_ac": float(ya[j[0]]), "zN": [float(zN[j[1]].real),
                                                                                       float(zN[j[1]].imag)]}
        # SC margins away from the origin (they are 0 at the origin by consistency)
        for key, arr in (("min_SC_m1_away", m1), ("min_SC_m2_away", m2)):
            aa = np.where(away, arr, np.inf)
            j = np.unravel_index(np.argmin(aa), aa.shape)
            if aa[j] < glob.get(key, np.inf):
                glob[key] = float(aa[j])
                glob[key + "_at"] = {"x_h": float(x), "y_ac": float(ya[j[0]]),
                                     "zN": [float(zN[j[1]].real), float(zN[j[1]].imag)]}
        for key, rmax in (("min_remu_r2", 2.0), ("min_remu_r3", 3.0)):
            sel = rN[None, :] <= rmax + 1e-12
            aa = np.where(np.broadcast_to(sel, remu.shape), remu, np.inf)
            j = np.unravel_index(np.argmin(aa), aa.shape)
            if aa[j] < glob[key]:
                glob[key] = float(aa[j])
                glob[key + "_at"] = {"x_h": float(x), "y_ac": float(ya[j[0]]),
                                     "zN": [float(zN[j[1]].real), float(zN[j[1]].imag)]}
        glob["rho_gt1_count"] += int(np.sum(rho > 1.0 + 1e-12))
        glob["a_lt1_count"] += int(np.sum(np.abs(a) < 1.0 - 1e-12))
        inside_sc = (m1 > 1e-10) & (m2 > 1e-10)
        inside_rt = rho < 1.0 - 1e-8
        outside_rt = rho > 1.0 + 1e-8
        glob["sc_root_disagree"] += int(np.sum(inside_sc & outside_rt) + np.sum((m2 < -1e-10) & inside_rt))
        # per-half statistics of rho: Im zN >= 0 vs <= 0
        for half, s in (("upper", phN <= np.pi / 2 + 1e-12 + np.pi / 2), ("lower", phN >= np.pi - 1e-12)):
            v = float(rho[:, s].max())
            glob["max_rho_" + half] = max(glob.get("max_rho_" + half, -1.0), v)
    res["global"] = glob
    return res, rho_map, remu2_map


r = np.concatenate([[1e-4, 1e-3, 1e-2, 0.05], np.linspace(0.1, 3.0, 30)])
ph = np.linspace(np.pi / 2, 3 * np.pi / 2, 37)
xh_lin = np.linspace(-100.0, 0.0, 101)
ya_lin = np.linspace(0.0, 100.0, 101)
lin, rho_map, remu_map = analyse(xh_lin, ya_lin, r, ph, "linear grid, step 1")
xh_log = np.concatenate([-np.logspace(2, -3, 61), [0.0]])
ya_log = np.concatenate([[0.0], np.logspace(-3, 2, 61)])
lg, _, _ = analyse(xh_log, ya_log, r, ph, "log grid near the origin")
out["B2_B3"] = {"zN_r": r.tolist(), "zN_phi_deg": np.degrees(ph).tolist(), "linear": lin, "log": lg}
# B3 spot values
spot = {}
for zn in (3j, 2j, 2.8j, -3.0, -2.0, 2 * np.exp(1j * 3 * np.pi / 4)):
    a, _, _ = coeffs(np.array(0.0 + 0j), np.array(zn))
    spot[str(zn)] = {"Re_mu": float(np.real(a)), "abs_mu": float(abs(a))}
out["B3_spot_x0"] = spot
# convective cap: smallest |zN| on the imaginary axis (z_L = 0) where Re mu = 0  -> 1 - s^2/8 = 0 -> s = 2 sqrt 2
out["B3_imag_axis_cap_zL0"] = float(np.sqrt(8.0))
# min Re mu over z_L for zN = s i, s from 0 to 3: the |zN| where Re mu first crosses zero over all z_L in the grid
ss = np.linspace(0.0, 3.0, 301)
zLg = (xh_lin[None, :] + 1j * ya_lin[:, None]).ravel()
zLg = np.concatenate([zLg, (xh_log[None, :] + 1j * ya_log[:, None]).ravel()])
minre = []
for s in ss:
    worst = np.inf
    for phi in ph:
        a, _, _ = coeffs(zLg, s * np.exp(1j * phi))
        worst = min(worst, float(a.real.min()))
    minre.append(worst)
minre = np.array(minre)
neg = np.where(minre <= 0)[0]
out["B3_min_Re_mu_vs_absZN"] = {"s": ss[::10].tolist(), "min_Re_mu": minre[::10].tolist(),
                               "first_absZN_with_Re_mu_le_0": float(ss[neg[0]]) if neg.size else None}
out["wall_s"] = time.time() - T0
B.dump("partB_results.json", out)
np.save(B.RES + "/partB_rho_map.npy", rho_map)
np.save(B.RES + "/partB_remu2_map.npy", remu_map)

# ------------------------------------------------------------------ plots
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
yy = np.logspace(-2, np.log10(200), 2000)
ww = B.weights(1j * yy)
for k, lab in (("R", "|R(iy)|"), ("Wnp1", "|W_{n+1}|"), ("Wn", "|W_n|"), ("Wnm1", "|W_{n-1}|"), ("Wd", "|W_d|")):
    ax[0].loglog(yy, np.abs(ww[k]), label=lab)
ax[0].set_xlabel("y"); ax[0].set_ylabel("modulus"); ax[0].set_title("weights on x = iy"); ax[0].legend(fontsize=8)
for dd in (0.5, 2.0, 5.0, 22.0):
    ax[1].loglog(yy, np.abs(B.weights(-dd + 1j * yy)["Wnp1"]), label="|W_{n+1}|, d=%g" % dd)
    ax[1].loglog(yy, np.abs(B.weights(-dd + 1j * yy)["Wd"]), "--", label="|W_d|, d=%g" % dd)
ax[1].set_xlabel("y"); ax[1].set_title("weights on x = -d + iy"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(B.RES + "/partB_B1_weights.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
v = np.max(np.abs(rho_map - 1.0))
im = ax[0].imshow(rho_map - 1.0, origin="lower", extent=[-100, 0, 0, 100], cmap="seismic", vmin=-v, vmax=v,
                  interpolation="gaussian", aspect="equal")
ax[0].set_xlabel("x_h"); ax[0].set_ylabel("y_ac"); ax[0].set_title("max over |z_N|<=3 of rho, minus 1")
fig.colorbar(im, ax=ax[0])
v = np.max(np.abs(remu_map))
im = ax[1].imshow(remu_map, origin="lower", extent=[-100, 0, 0, 100], cmap="seismic", vmin=-v, vmax=v,
                  interpolation="gaussian", aspect="equal")
ax[1].set_xlabel("x_h"); ax[1].set_ylabel("y_ac"); ax[1].set_title("min over |z_N|<=2 of Re mu")
fig.colorbar(im, ax=ax[1])
fig.tight_layout(); fig.savefig(B.RES + "/partB_B2_B3_maps.png", dpi=130); plt.close(fig)
print("done", out["wall_s"])
