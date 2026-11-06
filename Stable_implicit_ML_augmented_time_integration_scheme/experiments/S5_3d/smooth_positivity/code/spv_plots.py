"""spv_plots.py -- mid-plane temperature maps of the validation (laptop or ORCD job; numpy + matplotlib, no jax):
T = p / (rho R) at c = window on the three mid-planes, for each heater and flux variant: the production limiter run,
the smooth positivity run (sigma 0.5), and their difference (same start, same flux).  PNG only.
    python -B spv_plots.py --out OUT [--png DIR]"""
import argparse
import os

WORDS = {"H1_64": "Strong heater 64³", "Q1a_64": "Weak heater 64³"}
FLUX = {"soft": "Rusanov flux, smooth local wave speed", "lf0": "Lax–Friedrichs flux, frozen $\\alpha_0$"}
WIN = {"H1_64": 3393, "Q1a_64": 1010}


def temp(z, plane, R):
    return z["p_" + plane] / (z["rho_" + plane] * R)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default=None)
    a = ap.parse_args(argv)
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wd = os.path.join(a.out, "pos", "work")
    pd = a.png or os.path.join(a.out, "png")
    os.makedirs(pd, exist_ok=True)
    made = []
    for c in WORDS:
        for fl in FLUX:
            pp, ps = (os.path.join(wd, "planes_%s_%s_%s.npz" % (c, fl, t)) for t in ("prod", "sp"))
            if not (os.path.exists(pp) and os.path.exists(ps)):
                continue
            zp, zs = np.load(pp), np.load(ps)
            gas = zp["gas"]
            R = float(gas[1]) if len(gas) > 1 else 1.0
            fig, ax = plt.subplots(3, 3, figsize=(12, 11.5))
            for j, pl in enumerate(("x", "y", "z")):
                Tp, Ts = temp(zp, pl, R), temp(zs, pl, R)
                lo, hi = min(Tp.min(), Ts.min()), max(Tp.max(), Ts.max())
                for i, (F_, lab) in enumerate(((Tp, "production limiter"), (Ts, "smooth positivity, $\\sigma = 0.5$"))):
                    im = ax[i, j].imshow(F_.T, origin="lower", cmap="seismic", interpolation="gaussian", vmin=lo,
                                         vmax=hi, aspect="equal")
                    ax[i, j].set_title("%s, mid-plane %s" % (lab, pl), fontsize=10)
                    fig.colorbar(im, ax=ax[i, j], fraction=0.046)
                d = Ts - Tp
                m = float(np.max(np.abs(d))) or 1.0
                im = ax[2, j].imshow(d.T, origin="lower", cmap="seismic", interpolation="gaussian", vmin=-m, vmax=m,
                                     aspect="equal")
                ax[2, j].set_title("$T_{smooth} - T_{production}$, mid-plane %s" % pl, fontsize=10)
                fig.colorbar(im, ax=ax[2, j], fraction=0.046)
            for x in ax.ravel():
                x.set_xticks([])
                x.set_yticks([])
            fig.suptitle("%s, %s: temperature $T = p/(\\rho R)$ at $t_0 + %d\\,h_{RK3}$" % (WORDS[c], FLUX[fl], WIN[c]),
                         fontsize=12)
            fig.tight_layout()
            fn = os.path.join(pd, "temperature_midplanes_%s_%s_flux.png" % (WORDS[c].split()[0].lower() + "_heater", fl))
            fig.savefig(fn, dpi=130)
            plt.close(fig)
            made.append(fn)
    for f in made:
        print("saved %s" % f)
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
