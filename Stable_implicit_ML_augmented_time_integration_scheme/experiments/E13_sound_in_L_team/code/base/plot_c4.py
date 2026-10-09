"""C4 figures: per-step amplitude ratio, measured vs the linear (companion) prediction and abs R(iy), for the sound wave
at rest and in a Mach-0.3 flow against the stream (linear-weight runs, momentum-scale floor); and inner iterations per
pass vs y for every C4 configuration."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import bc_common as B  # noqa: E402

a = json.load(open(os.path.join(B.RES, "partC4_results.json")))["runs"]
b = json.load(open(os.path.join(B.RES, "partC4b_results.json")))["runs"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k, (name, src) in enumerate((("wave_rest_linear5_amp1e-4_mfloor", b),
                                 ("wave_Mach0.3_against_flow_linear5_amp1e-4_mfloor", b))):
    for r in src[name]:
        if r["y"] not in (1.0, 2.0, 3.5):
            continue
        rat = np.array(r["ratios"], float)
        ax[k].plot(np.arange(1, rat.size + 1), rat, "o-", ms=3, label="measured, y=%g" % r["y"])
        ax[k].plot(np.arange(1, len(r["pred_ratios"]) + 1), r["pred_ratios"], "k:", lw=1)
        ax[k].axhline(r["absR_iy"], color="gray", lw=0.8, ls="--")
    ax[k].set_xlabel("step"); ax[k].set_ylabel("amplitude ratio per step")
    ax[k].set_title("at rest" if k == 0 else "Mach 0.3, against the flow")
    ax[k].legend(fontsize=7)
    ax[k].set_ylim(0.85, 1.3)
for name, src, st in (("wave_rest_wenoz_amp1e-4 (spec)", a, "o-"), ("wave_rest_linear5_amp1e-4 (diagnostic)", a, "s-"),
                      ("wave_rest_wenoz_amp1e-2 (diagnostic)", a, "^-"), ("wave_rest_linear5_amp1e-4_mfloor", b, "x-"),
                      ("wave_rest_wenoz_amp1e-4_mfloor", b, "d-")):
    ys = [r["y"] for r in src[name]]
    ii = [r["inner_its_per_pass_mean"] if r["inner_its_per_pass_mean"] is not None else np.nan for r in src[name]]
    ax[2].semilogx(ys, ii, st, ms=4, label=name)
ax[2].set_xlabel("y = frequency x dt"); ax[2].set_ylabel("inner iterations per pass (mean)")
ax[2].legend(fontsize=6)
fig.tight_layout()
fig.savefig(os.path.join(B.RES, "partC4_amplitude_and_iterations.png"), dpi=130)
print("ok")
