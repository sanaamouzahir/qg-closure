"""E7b part 2: checks for the joint-condition refits (all numerators free) + the user's items (4) and (5).

    python e7b_joint.py       # writes results/e7b_joint_weights.json (conditions, candidates)
    python e7b_joint_run.py   # writes results/e7b_joint_results.json, check2j_*.csv/png

Schemes evaluated (checked scheme = slope at u_{n+1}, no top rung; only numerators differ):
  J1 = lowest W_d degree that meets every constraint (degree 1; W_{n+1} numerator degree 3), least-squares fit
  J2 = degree-2 W_d, W_{n+1} x^4 coefficient = gamma^5/2, least-squares fit
  B  = degree-3 W_d (x^3 coefficient gamma^5), every other numerator = today's (= 'option B' of part 1)
  exact, refitA (part 1), runWd (today's W_d), running (E6b step) for comparison.
Population / tolerance / window definitions: as e7b_run.py (mode family of the E6b gate; rho <= 1 + 1e-6).
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e7b_core as K           # noqa: E402
import e7b_run as R            # noqa: E402

RES = R.RES
FIG = R.FIG
JW = json.load(open(os.path.join(RES, "e7b_joint_weights.json")))
PICK = {"J1": "LS_deg1_W1tail0.0", "J2": "LS_deg2_W1tail0.5", "B": "B_deg3_running_others"}
SETS = {k: tuple(tuple(float(c) for c in JW["candidates"][v]["numerators"][n]) for n in ("Wnp1", "Wn", "Wnm1", "Wd"))
        for k, v in PICK.items()}
for k, v in PICK.items():
    c = JW["candidates"][v]
    assert c["joint_conditions_ok"] and c["Wd_negative_on_x<0"] and not c["growing_mode_poles"]["any_pole_zL_in_[-100,0]"], k
W = K.W
_ab_orig = K.ab
_wo_orig = K.weights_over_E


def ab_set(zL, zN, s):
    n1, nn, nm, nd = s
    zL = np.asarray(zL, dtype=complex)
    zN = np.asarray(zN, dtype=complex)
    D = K.pv(W.ECO, zL) - K.pv(n1, zL) * zN - K.pv(nd, zL) * zN * (zL + zN)
    return (K.pv(W.PCO, zL) + K.pv(nn, zL) * zN) / D, K.pv(nm, zL) * zN / D


def ab_patched(scheme, zL, zN, nums):
    if scheme in SETS:
        return ab_set(zL, zN, SETS[scheme])
    return _ab_orig(scheme, zL, zN, nums)


def wo_patched(scheme, zL, nums):
    if scheme in SETS:
        zL = np.asarray(zL, dtype=float)
        E = K.pv(W.ECO, zL)
        return K.pv(SETS[scheme][0], zL) / E, K.pv(SETS[scheme][3], zL) / E
    return _wo_orig(scheme, zL, nums)


K.ab = ab_patched
K.weights_over_E = wo_patched
NUMS = R.NUMS
# B must coincide with part 1's option B (same numerators): cross-check through two code paths
_z = np.array([-0.3 + 0.5j, -4 + 2j, 3.0, -30 + 7j])
assert np.allclose(K.rho("B", np.array([-1.0, -10, -32, -70]), _z, NUMS),
                   K.rho("optB", np.array([-1.0, -10, -32, -70]), _z, NUMS), rtol=1e-12)
OUT = {"schemes": PICK, "doc": __doc__}
NEW = ("J1", "J2", "B")
ALL = NEW + ("exact", "refitA", "runWd", "running")


def fin(v):
    v = float(v)
    assert np.isfinite(v)
    return v


def tables():
    out = {"Wd": [], "Wnp1": []}
    for xv in (0.0, -2.0, -5.0, -10.0, -22.0, -50.0, -100.0, -1000.0):
        ex = W.exact_weights(xv)
        rd, r1 = {"x": xv, "exact": ex["Wd"]}, {"x": xv, "exact": ex["Wnp1"]}
        E = K.pv(W.ECO, xv)
        for s in NEW:
            rd[s] = fin(K.pv(SETS[s][3], xv) / E)
            r1[s] = fin(K.pv(SETS[s][0], xv) / E)
        rd["today"] = fin(K.pv(W.WD, xv) / E)
        r1["today"] = fin(K.pv(W.WNP1, xv) / E)
        out["Wd"].append(rd)
        out["Wnp1"].append(r1)
    return out


def windows():
    out = {}
    for s in NEW:
        Rm = R.radius_map(s)
        np.save(os.path.join(RES, "check2j_radius_map_%s.npy" % s), Rm)
        out[s] = {"min_over_map": R.fmt_r(Rm.min()), "fraction_stable_to_100": float(np.isinf(Rm).mean())}
        for zL in (0.0, -0.5, -1.0, -2.0, -5.0, -11.0, -22.0, -50.0, -100.0):
            i = int(np.argmin(abs(R.ZL_GRID - zL)))
            row = Rm[i]
            out[s]["%g" % zL] = {"flow_axis": R.fmt_r(row[-1]), "imaginary_axis": R.fmt_r(row[0]),
                                 "sector": R.fmt_r(row.min())}
    with open(os.path.join(RES, "check2j_windows.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scheme", "z_L", "flow_axis", "imaginary_axis", "sector"])
        for s in NEW:
            for k, v in out[s].items():
                if isinstance(v, dict):
                    w.writerow([s, k, v["flow_axis"], v["imaginary_axis"], v["sector"]])
    return out


def measured():
    rows = []
    for key, zL, zNs in R.cases():
        row = {"case": key, "exact_max|e^z|": max(float(np.abs(np.exp(R.S_GRID ** 2 * zL + R.S_GRID * z)).max())
                                                for z in zNs)}
        for s in NEW:
            row[s] = fin(max(float(K.rho(s, R.S_GRID ** 2 * zL, R.S_GRID * z, NUMS).max()) for z in zNs))
        rows.append(row)
    with open(os.path.join(RES, "check2j_measured_spectra.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "exact_max|e^z|"] + list(NEW))
        for r in rows:
            w.writerow([r["case"], r["exact_max|e^z|"]] + [r[s] for s in NEW])
    return rows


def family(key, zL, zNs):
    zLs = np.concatenate([R.S_GRID ** 2 * zL for _ in zNs])
    zNf = np.concatenate([R.S_GRID * z for z in zNs])
    return np.concatenate([zLs, zLs]), np.concatenate([zNf, np.conj(zNf)])


def inner():
    rows = []
    for key, zL, zNs in R.cases():
        c, st, g, mult = key.split("_")
        if c not in ("TGV", "blast") or mult not in ("x10", "x20"):
            continue
        zLs, zNf = family(key, zL, zNs)
        row = {"case": key}
        for s in NEW:
            w1, wd = K.weights_over_E(s, zLs, NUMS)
            mu = 1 - w1 * zNf - wd * zNf * (zLs + zNf)
            row[s] = R.spectrum_stats(mu)
            row[s + "_gmres10"] = R.gmres_iters(mu, restart=10)[0]
        rows.append(row)
    return rows


def item4():
    """large-|z_L| limit of the implicit slope term: -W_d z_N (z_L + z_N) ~ -(W_d z_L) z_N for |z_N| << |z_L|."""
    out = {}
    c4 = float(R.json.load(open(os.path.join(RES, "e7b_weights.json")))["refit_A_numerator"][4]) \
        if False else -59 / 50000
    out["|c4|/gamma^5"] = abs(c4) / W.GAMMA ** 5
    for s in ("refitA", "B", "J1", "J2", "exact"):
        rows = []
        for zL in (-22.0, -50.0, -100.0, -1000.0, -1e4):
            w1, wd = [float(np.ravel(v)[0]) for v in K.weights_over_E(s, np.array([zL]), NUMS)]
            # effective implicit weight on z_N: D ~ 1 - (W1 + W_d z_L) z_N
            weff = w1 + wd * zL
            # decaying mode z_N = -1 and growing mode z_N = +p: exact D
            Dm = 1 - w1 * (-1) - wd * (-1) * (zL - 1)
            rows.append({"z_L": zL, "W_{n+1}": w1, "W_d": wd, "W_d*z_L": wd * zL, "effective weight W1 + W_d z_L": weff,
                         "D at z_N = -1": Dm, "pole estimate 1/(W1 + W_d z_L)": 1 / weff if weff > 0 else None})
        out[s] = rows
    return out


def item5():
    """quadratic-factor flow preconditioner.  At z_L = 0: 1 - (29/48) z + z^2/8 = (1 - z/a)(1 - z/conj(a)),
    a = 4 (29/48 + i sqrt(1/2 - (29/48)^2)).  M = M_heat x prod_d (I - dt B_d/a)(I - dt B_d/conj a); eigenvalue per
    mode: mu(z_L, z) / [E-normalised heat factor = 1] / prod_d q(z_d), q(w) = (1 - w/a)(1 - w/conj a), z = sum_d z_d.
    Idealised: B_d exact; a mode split equally over k directions (k = 1, 2, 3): z_d = z/k."""
    a = 4 * (29 / 48 + 1j * np.sqrt(0.5 - (29 / 48) ** 2))
    q = lambda w: (1 - w / a) * (1 - w / np.conj(a))
    out = {"a": [a.real, a.imag], "|a|^2": abs(a) ** 2}
    y = np.array([1, 2, 3, 5, 10, 20, 35.0])
    adv = {}
    for k in (1, 2, 3):
        z = 1j * y
        mu = (1 - (29 / 48) * z + z * z / 8) / q(z / k) ** k
        adv["k=%d" % k] = {"Re": mu.real.tolist(), "Im": mu.imag.tolist(), "abs": np.abs(mu).tolist()}
        gm = {}
        for ymax in (3.0, 5.0, 10.0, 20.0, 35.0):
            yy = np.linspace(-ymax, ymax, 1401)
            zz = 1j * yy
            m = (1 - (29 / 48) * zz + zz * zz / 8) / q(zz / k) ** k
            gm["%g" % ymax] = {"gmres10": R.gmres_iters(m, restart=10)[0], "spectrum": R.spectrum_stats(m)}
        adv["k=%d" % k]["gmres_by_ymax"] = gm
    out["advection_axis_zL0"] = {"y": y.tolist(), **adv}
    # measured spectra, z_L != 0 (Ritz values carry no direction: k = 1 and k = 3)
    meas = []
    for key, zL, zNs in R.cases():
        c, st, g, mult = key.split("_")
        if c not in ("TGV", "blast") or mult not in ("x10", "x20"):
            continue
        zLs, zNf = family(key, zL, zNs)
        row = {"case": key}
        for s in ("B", "J1", "exact"):
            w1, wd = K.weights_over_E(s, zLs, NUMS)
            mu = 1 - w1 * zNf - wd * zNf * (zLs + zNf)
            for k in (1, 3):
                m = mu / q(zNf / k) ** k
                row["%s_k%d" % (s, k)] = R.spectrum_stats(m)
                row["%s_k%d_gmres10" % (s, k)] = R.gmres_iters(m, restart=10)[0]
            row["%s_heat_only_gmres10" % s] = R.gmres_iters(mu, restart=10)[0]
        meas.append(row)
    out["measured"] = meas
    return out


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xr = np.linspace(-50, 10, 601)
    yi = np.linspace(0, 50, 501)
    Z = xr[None, :] + 1j * yi[:, None]
    for s in NEW:
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.3), constrained_layout=True, sharey=True)
        for ax, zL in zip(axs, (0.0, -5.0, -22.0, -100.0)):
            r = K.rho(s, np.full(Z.shape, zL), Z, NUMS)
            im = ax.imshow(np.log10(np.clip(r, 1e-3, 1e3)), origin="lower", cmap="seismic", vmin=-3, vmax=3,
                           extent=[xr[0], xr[-1], yi[0], yi[-1]], interpolation="gaussian")
            ax.contour(xr, yi, r, levels=[1 + R.TOL], colors="k", linewidths=0.7)
            ax.set_aspect("equal")
            ax.set_xlabel("Re z_N")
        axs[0].set_ylabel("Im z_N")
        fig.colorbar(im, ax=axs, label="log10 rho")
        fig.savefig(os.path.join(FIG, "check2j_rho_zN_plane_%s.png" % s), dpi=110)
        plt.close(fig)
    # weights vs exact
    xs = -np.logspace(-2, 2, 400)
    ex = np.array([[W.exact_weights(v)[k] for k in ("Wnp1", "Wd")] for v in xs])
    E = K.pv(W.ECO, xs)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for j, (ax, nm) in enumerate(zip(axs, ("W_{n+1}", "W_d"))):
        ax.plot(-xs, ex[:, j], "k", lw=2, label="exact")
        for s in NEW:
            ax.plot(-xs, K.pv(SETS[s][3 if j else 0], xs) / E, label=s)
        ax.plot(-xs, K.pv(W.WD if j else W.WNP1, xs) / E, "--", label="today")
        ax.set_xscale("log")
        ax.set_xlabel("-x")
        ax.set_ylabel(nm)
        ax.legend()
    fig.savefig(os.path.join(FIG, "check1j_weights_vs_exact.png"), dpi=120)
    plt.close(fig)


def main():
    OUT["tables"] = tables()
    print("tables", flush=True)
    OUT["item4"] = item4()
    OUT["item5"] = item5()
    print("items 4-5", flush=True)
    OUT["inner"] = inner()
    OUT["measured"] = measured()
    print("measured", flush=True)
    OUT["windows"] = windows()
    print("windows", flush=True)
    figs()
    with open(os.path.join(RES, "e7b_joint_results.json"), "w", newline="\n") as fh:
        json.dump(OUT, fh, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print("done", flush=True)


if __name__ == "__main__":
    main()
