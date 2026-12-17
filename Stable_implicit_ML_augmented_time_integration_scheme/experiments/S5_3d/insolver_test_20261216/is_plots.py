"""is_plots.py -- field plots of the in-solver screen (CPU, numpy + matplotlib; no jax).  Standing plot rules: cmap
'seismic', aspect kept (aspect 'equal', no stretching), imshow interpolation 'gaussian', NO text on the canvases (no
titles, no annotations; colour bars only), captions in RUN/report/plots/captions.md.
Per case TG2k0p2_64 / TG2k0p4_64 (2-D slab, z = 0 plane) and TGVk0p2_64 / TGVk0p4_64 (3-D, midplane z = 32), for the
LONG run at t = 8 and the long run's rung over the window (window end): one PNG per (case, run, field rho):
rows = the 4 arms, columns = [the arm's state, the arm's error vs the reference h/2 at the same time]; + one PNG of the
reference state.  State maps are centred on the reference mean (seismic, symmetric range); error maps symmetric about 0,
one range per figure (all arms share it).
    python is_plots.py --run RUN"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
for _d in (HERE, os.path.join(S5, "hermes_test_eqs_20261207"), os.path.join(S5, "paper_anchored_herm_20261206")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import is_spec as GS  # noqa: E402

PLOT_CASES = ("TG2k0p2_64", "TG2k0p4_64", "TGVk0p2_64", "TGVk0p4_64")


def plane(u, dim):
    return u[0][:, :, 0] if dim == 2 else u[0][:, :, u.shape[3] // 2]


def main(argv=None):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import is_pool as IP
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    od = os.path.join(a.run, "report", "plots")
    os.makedirs(od, exist_ok=True)
    caps = ["# Field plots: captions", ""]
    for cid in PLOT_CASES:
        dim = GS.g(cid)["dim"]
        il = len(GS.g_rungs(cid)) - 1                        # the long rung
        iw = GS.long_index(cid)                              # its rung over the window
        for i, tau, what in ((il, GS.save_taus(cid, il)[-1], "long run, t = 8"),
                             (iw, GS.save_taus(cid, iw)[-1], "window end")):
            ref = IP._ref_state(np, a.run, cid, "h2", tau)
            if ref is None:
                caps.append("- %s %s: reference state missing, no plot" % (cid, what))
                continue
            r2 = plane(ref, dim)
            us = {}
            for arm in GS.ARMS:
                f = os.path.join(IP.tdir(a.run, arm, "herm:%s:%d" % (cid, i)), "state_t%s.npy" % GS.tag(tau))
                if os.path.isfile(f):
                    us[arm] = plane(np.load(f), dim)
            m = float(np.mean(r2))
            sv = max([float(np.max(np.abs(x - m))) for x in [r2] + list(us.values())] or [1.0])
            ev = max([float(np.max(np.abs(x - r2))) for x in us.values()] or [1.0]) or 1.0
            base = "%s_%s_rho" % (cid, "long_t8" if i == il else "window_end_N%s" % GS.g_rungs(cid)[i][0])
            fig, ax = plt.subplots(len(GS.ARMS), 2, figsize=(7.0, 3.2 * len(GS.ARMS)))
            for j, arm in enumerate(GS.ARMS):
                for k in (0, 1):
                    ax[j, k].set_axis_off()
                if arm not in us:
                    continue
                im0 = ax[j, 0].imshow(us[arm].T, origin="lower", cmap="seismic", interpolation="gaussian",
                                      aspect="equal", vmin=m - sv, vmax=m + sv)
                im1 = ax[j, 1].imshow((us[arm] - r2).T, origin="lower", cmap="seismic", interpolation="gaussian",
                                      aspect="equal", vmin=-ev, vmax=ev)
                fig.colorbar(im0, ax=ax[j, 0], fraction=0.046)
                fig.colorbar(im1, ax=ax[j, 1], fraction=0.046)
            fig.tight_layout()
            fig.savefig(os.path.join(od, base + ".png"), dpi=110)
            plt.close(fig)
            fig, ax = plt.subplots(1, 1, figsize=(3.6, 3.2))
            ax.set_axis_off()
            im = ax.imshow(r2.T, origin="lower", cmap="seismic", interpolation="gaussian", aspect="equal",
                           vmin=m - sv, vmax=m + sv)
            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(os.path.join(od, base + "_reference.png"), dpi=110)
            plt.close(fig)
            caps.append("- `%s.png`: %s, %s (N %s, dt %.6g, t = %.4f), density %s. Rows top to bottom: %s. Left: the "
                        "arm's density; right: the arm's density minus the SSP-RK3 reference (h/2) at the same time. "
                        "State colour range centred on the reference mean, %.3g either side; error range +-%.3g (shared "
                        "by all arms). Missing panels = run not finished or failed. `%s_reference.png`: the reference "
                        "density, same range." % (base, cid, what, GS.g_rungs(cid)[i][0], GS.g_rungs(cid)[i][1],
                                                  GS.g(cid)["t0"] + tau, "z = 0 plane of the slab" if dim == 2 else
                                                  "midplane z = 32", ", ".join(GS.ARM_NAMES[x] for x in GS.ARMS), sv,
                                                  ev, base))
    with open(os.path.join(od, "captions.md"), "w") as fh:
        fh.write("\n".join(caps) + "\n")
    print("[is_plots] %d captions -> %s" % (len(caps) - 2, od), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
