"""pa_anchor_post.py -- anchor checks of the paper-anchored campaign against the three papers, from the SAVED STATES only
(pa_run.save_state: RUN/runs/<case>/<rung k | ref_h | ref_h2>/state_t<t>.npy, t with '.' -> 'p').  numpy + matplotlib, CPU.
No jax, no solver import: safe in a CPU job.

A  Johnsen et al. 2010 JCP 229:1213, sec. 3.1, eq. (6) and Table 3 (64^3, gamma 5/3):
     mean kinetic energy  KE = < rho u_i u_i > / 2      ("<rho u_i u_i>/2", Fig. 1 text)
     mean enstrophy       Z  = < w_i w_i > / 2,  w = curl u (velocity u = (rho u)/rho, NOT density-weighted)
     <q> = (1/L^3) int q dV = the plain cell average on the uniform grid (midpoint rule, exact for the FV cell means)
     curl u by two discrete derivatives, both reported: 'c4' = 4th-order central differences (periodic) -- the solver's
     CENTRAL4 derivative stencil; 'spec' = Fourier spectral.  The paper does not say how each code differentiated.
     Table 3 checks: KE(5)/KE(0) in [0.916, 1.00] and Z(3.5)/Z(0) in [3.13, 3.34] (range over the paper's five codes;
     Brachet's 1.00 / 3.46 printed beside).  Analytic t = 0 (rho = 1): KE0 = 1/8, Z0 = 3/8 (used by the test).
B  San & Maulik 2018 NPG 25:457, Fig. 9a: "normalized root mean square values of velocity" vs t (3-D, 512^3, t <= 5),
     "the domain-integrated velocity amplitude"; no formula in the paper, so two readings are reported:
     'rms'  = sqrt(<|u|^2>) / its t = 0 value;  'rms_fluct' = sqrt(<|u - <u>|^2>) / its t = 0 value.
     Qualitative only (no 3-D table).  Plus density on the mid plane z = 0 at t = 1 and 5 (their Figs. 6-8 times).
C  Lecoanet et al. 2016 MNRAS 455:4274, Fig. 8 (drho/rho0 = 1): dye c = (rho c)/rho, rows t = 2, 4, 6, 8, columns = the
     case's runs (reference leg h/2, then HERM rungs 0..3), lower half x in [0,1), z in [0,1) as square panels, colour
     limits 0..1, seismic, interpolation gaussian, aspect preserved, titles 't = T' only, one colourbar 'c' (the style of
     lecoanet_kh2d_sweep256_20261206/V_4_fields_512/fig8_layout_512.png).  Missing states -> the panel says so.
    python -B pa_anchor_post.py --run RUN --family A|B|C --out DIR [--case A0]"""
import argparse
import glob
import json
import os

import numpy as np

T_A = (0.0, 3.5, 5.0)
T_B = (0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 8.0)
T_C = (2.0, 4.0, 6.0, 8.0)
TABLE3 = dict(KE5=(0.916, 1.00), Z35=(3.13, 3.34), brachet=dict(KE5=1.00, Z35=3.46))


def sname(t):
    return "state_t%s.npy" % (("%g" % t).replace(".", "p"))


def runs_of(run, case):
    root = os.path.join(run, "runs", case)
    out = [os.path.join(root, "ref_h2")] if os.path.isdir(os.path.join(root, "ref_h2")) else []
    out += sorted(glob.glob(os.path.join(root, "rung[0-9]")))
    out += [os.path.join(root, "ref_h")] if os.path.isdir(os.path.join(root, "ref_h")) else []
    return out


def load(d, t):
    p = os.path.join(d, sname(t))
    return np.load(p) if os.path.isfile(p) else None


def velocity(U):
    return U[1] / U[0], U[2] / U[0], U[3] / U[0]


def d_c4(f, ax, dx):
    return (np.roll(f, 2, ax) - 8.0 * np.roll(f, 1, ax) + 8.0 * np.roll(f, -1, ax) - np.roll(f, -2, ax)) / (12.0 * dx)


def d_spec(f, ax, dx):
    n = f.shape[ax]
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    sh = [1] * f.ndim
    sh[ax] = n
    return np.real(np.fft.ifft(1j * k.reshape(sh) * np.fft.fft(f, axis=ax), axis=ax))


def ke_enstrophy(U, dx):
    """Johnsen eq. (6) means: KE = <rho u.u>/2, Z = <w.w>/2 for both derivatives"""
    rho = U[0]
    u, v, w = velocity(U)
    ke = float(np.mean(0.5 * rho * (u * u + v * v + w * w)))
    out = dict(KE=ke)
    for name, d in (("c4", d_c4), ("spec", d_spec)):
        wx = d(w, 1, dx) - d(v, 2, dx)
        wy = d(u, 2, dx) - d(w, 0, dx)
        wz = d(v, 0, dx) - d(u, 1, dx)
        out["Z_" + name] = float(np.mean(0.5 * (wx * wx + wy * wy + wz * wz)))
    return out


def family_A(a):
    rows = []
    for case in ([a.case] if a.case else ("A0", "A1", "A2", "A3", "A4", "A5")):
        for d in runs_of(a.run, case):
            got = {}
            for t in T_A:
                U = load(d, t)
                if U is not None:
                    got[t] = ke_enstrophy(U, 2.0 * np.pi / U.shape[1])
            r = dict(case=case, run=os.path.basename(d), values={str(k): v for k, v in got.items()})
            if 0.0 in got and 5.0 in got:
                r["KE5_over_KE0"] = got[5.0]["KE"] / got[0.0]["KE"]
                r["KE5_in_range"] = TABLE3["KE5"][0] <= r["KE5_over_KE0"] <= TABLE3["KE5"][1]
            if 0.0 in got and 3.5 in got:
                for nm in ("c4", "spec"):
                    q = got[3.5]["Z_" + nm] / got[0.0]["Z_" + nm]
                    r["Z35_over_Z0_" + nm] = q
                    r["Z35_in_range_" + nm] = TABLE3["Z35"][0] <= q <= TABLE3["Z35"][1]
            rows.append(r)
    res = dict(family="A", paper="Johnsen et al. 2010 Table 3", table3=TABLE3, rows=rows,
               definitions="KE = <rho u.u>/2, Z = <w.w>/2 (w = curl of u = rho u / rho), <.> = cell average; "
                           "curl by 4th-order central (c4) and spectral (spec)")
    return res


def family_B(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for case in ([a.case] if a.case else ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "V2")):
        for d in runs_of(a.run, case):
            ser = {}
            for t in T_B:
                U = load(d, t)
                if U is None:
                    continue
                u, v, w = velocity(U)
                m = [float(np.mean(c)) for c in (u, v, w)]
                ser[t] = dict(rms=float(np.sqrt(np.mean(u * u + v * v + w * w))),
                              rms_fluct=float(np.sqrt(np.mean((u - m[0]) ** 2 + (v - m[1]) ** 2 + (w - m[2]) ** 2))))
                if t in (1.0, 5.0):
                    k = U.shape[3] // 2
                    fig, ax = plt.subplots(figsize=(5, 4.4))
                    im = ax.imshow(U[0][:, :, k].T, origin="lower", extent=(-0.5, 0.5, -0.5, 0.5), cmap="seismic",
                                   interpolation="gaussian", aspect="equal")
                    ax.set_title("t = %g" % t)
                    fig.colorbar(im, ax=ax, label=r"$\rho$")
                    fig.savefig(os.path.join(a.out, "B_density_%s_%s_t%g.png" % (case, os.path.basename(d), t)), dpi=150,
                                bbox_inches="tight")
                    plt.close(fig)
            if 0.0 in ser:
                for t in ser:
                    ser[t]["rms_norm"] = ser[t]["rms"] / ser[0.0]["rms"]
                    ser[t]["rms_fluct_norm"] = ser[t]["rms_fluct"] / ser[0.0]["rms_fluct"]
            rows.append(dict(case=case, run=os.path.basename(d), series={str(k): v for k, v in ser.items()}))
    return dict(family="B", paper="San & Maulik 2018 Fig. 9a (qualitative)", rows=rows,
                definitions="rms = sqrt(<|u|^2>), rms_fluct = sqrt(<|u - <u>|^2>), u = rho u / rho, normalised by t = 0")


def col_label(d):
    """column title in words: the reference leg, or the HERM rung's acoustic CFL (from the run's meta.json)"""
    if d is None:
        return ""
    if os.path.basename(d) == "ref_h2":
        return "reference (RK3, h/2)"
    try:
        with open(os.path.join(d, "meta.json")) as fh:
            return "HERM, CFL %g" % json.load(fh)["cfl"]
    except (OSError, ValueError, KeyError):
        return "HERM, rung %s" % os.path.basename(d)[-1]


def family_C(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    case = a.case or "C0"
    cols = runs_of(a.run, case)
    cols = [c for c in cols if os.path.basename(c) != "ref_h"]
    nc = max(1, len(cols))
    TC = tuple(float(x) for x in a.times.split(",")) if a.times else T_C
    fig, axs = plt.subplots(len(TC), nc, figsize=(3.0 * nc + 1.2, 3.0 * len(TC)), squeeze=False)
    im, found = None, {}
    for j, d in enumerate(cols or [None]):
        for i, t in enumerate(TC):
            ax = axs[i][j]
            U = load(d, t) if d else None
            name = os.path.basename(d) if d else "none"
            if U is None:
                ax.text(0.5, 0.5, "no state at t = %g" % t, ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                c = (U[5] / U[0])[:, :, 0]
                n = c.shape[0]
                im = ax.imshow(c[:, :n].T, origin="lower", extent=(0, 1, 0, 1), cmap="seismic", vmin=0.0, vmax=1.0,
                               interpolation="gaussian", aspect="equal")
                found["%s_t%g" % (name, t)] = dict(c_min=float(c.min()), c_max=float(c.max()))
            ax.set_title("t = %g" % t if j == 0 else "")
            if i == 0:
                ax.set_title(("t = %g\n" % t) + col_label(d))
    if im is not None:
        fig.colorbar(im, ax=axs, label="c", shrink=0.25)
    p = os.path.join(a.out, "C_fig8_layout_%s.png" % case)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dict(family="C", paper="Lecoanet et al. 2016 Fig. 8 (drho 1)", png=p, columns=[os.path.basename(c) for c in cols],
                panels=found)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--family", choices=("A", "B", "C"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", default=None)
    ap.add_argument("--times", default=None, help="C only: override the Fig. 8 rows (tests: t = 0)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = dict(A=family_A, B=family_B, C=family_C)[a.family](a)
    with open(os.path.join(a.out, "anchor_%s.json" % a.family), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
