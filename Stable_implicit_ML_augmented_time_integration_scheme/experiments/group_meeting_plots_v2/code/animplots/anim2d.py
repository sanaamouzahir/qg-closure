"""2D animation, layout A (physics): slices T, rho, p / M, theta, S and the history traces, one PNG per output, then an mp4.

    python -m animplots.anim2d <run_dir> --out <dir> [--fps 2] [--beta 15] [--every 1] [--plane z] [--at 0.5]

Row 1: T (log), rho, p (log). Row 2: M = |v|/c, theta = div v, S = exp(-beta |grad rho| / max |grad rho|) (numerical
Schlieren). Right column: lambda_diff/lambda_ac, max|v|/c and M_s from diagnostics.csv (runplots history) with a moving
marker (past dark, future light); a trace the lane does not define is left out (P1: no ratio, no M_s; TGV/KH: no M_s).
The slice is the cell plane normal to --plane nearest the coordinate --at (default: the box centre); its coordinate is
printed in the footer.  Limits fixed over the run (first pass, json/limits_animation2d.json); imshow "gaussian".
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from . import plotstyle as ps
from . import loaders, fields

AXIS = {"x": 0, "y": 1, "z": 2}
AXLAB = {"x": (r"$y$", r"$z$"), "y": (r"$x$", r"$z$"), "z": (r"$x$", r"$y$")}
OWN = [r"$M=|\mathbf{v}|/c$",
       r"$\theta=\nabla\!\cdot\mathbf{v}$",
       r"$\partial_xf|_j\approx(-f_{j+2}+8f_{j+1}-8f_{j-1}+f_{j-2})/(12\Delta x)$",
       r"$S=\exp(-\beta|\nabla\rho|/\max|\nabla\rho|)$"]
DROP = {"M", "\\theta", "S", "\\beta"}


def slices(F, run, beta, axis, idx):
    th = fields.dilatation(F)
    sl = lambda a: fields.slice_at(a, axis, idx)
    return {"T": sl(F["T"]), "rho": sl(F["rho"]), "p": sl(F["p"]), "M": sl(fields.mach(F, run)), "theta": sl(th),
            "S": sl(fields.schlieren(F, beta))}


def run_limits(run, outputs, beta, axis, idx):
    lim = {k: [np.inf, -np.inf] for k in ("T", "rho", "p", "M", "theta")}
    for t, path in outputs:
        F = loaders.load_output(path, run)
        S = slices(F, run, beta, axis, idx)
        for k in ("T", "rho", "p", "M"):
            lim[k][0] = min(lim[k][0], float(S[k].min())); lim[k][1] = max(lim[k][1], float(S[k].max()))
        a = float(np.percentile(np.abs(S["theta"]), 99.5))
        lim["theta"] = [-max(-lim["theta"][0], a), max(lim["theta"][1], a)]
    lim["M"][0] = 0.0
    lim["S"] = [0.0, 1.0]
    return lim


TRACES = [("ratio", r"$\lambda_{\mathrm{diff}}/\lambda_{\mathrm{ac}}$", True), ("maxmach", r"$\max|\mathbf{v}|/c$", False),
          ("Ms", r"$M_s$", False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=ps.FPS)
    ap.add_argument("--beta", type=float, default=15.0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--plane", choices=["x", "y", "z"], default="z", help="normal of the slice plane")
    ap.add_argument("--at", type=float, default=None, help="plane coordinate (default: box centre)")
    a = ap.parse_args()
    run = loaders.load_run(a.run_dir)
    outputs = loaders.list_outputs(run)[::a.every]
    H = loaders.load_history(run)
    frames = os.path.join(a.out, "frames2d")
    os.makedirs(frames, exist_ok=True)
    axis = AXIS[a.plane]
    F0 = loaders.load_output(outputs[0][1], run)
    coord = F0["xyz"[axis]]
    b = F0["box"]
    at = a.at if a.at is not None else 0.5 * (b[2 * axis] + b[2 * axis + 1])
    idx = int(np.argmin(np.abs(coord - at)))
    pval = float(coord[idx])
    lim = run_limits(run, outputs, a.beta, axis, idx)
    tr = [(k, lab, lg) for k, lab, lg in TRACES if H is not None and k in H
          and (not lg or np.any(np.asarray(H[k], dtype=float) > 0))]   # log trace with no positive value (e.g. ratio at kappa0=0): skip
    print("history traces:", [k for k, _, _ in tr], flush=True)
    order = [("T", 0, 0), ("rho", 0, 1), ("p", 0, 2), ("M", 1, 0), ("theta", 1, 1), ("S", 1, 2)]
    ext = {"x": (b[2], b[3], b[4], b[5]), "y": (b[0], b[1], b[4], b[5]), "z": (b[0], b[1], b[2], b[3])}[a.plane]
    own = OWN + [r"$\beta=%g$" % a.beta, r"$%s=%.4g$" % (a.plane, pval)]
    W, BODY = (13.5 if tr else 10.5), 6.0

    def build(t, F, footer):
        nf = len(footer) if footer else 8
        fig = plt.figure(figsize=(W, BODY + ps.head_h() + ps.foot_h(nf)))
        ps.layout(fig, nf)
        gs = fig.add_gridspec(2, 4 if tr else 3, width_ratios=([1, 1, 1, 1.15] if tr else [1, 1, 1]))
        S = slices(F, run, a.beta, axis, idx)
        for name, r_, c_ in order:
            ax = fig.add_subplot(gs[r_, c_])
            cmap, norm = ps.norm_for(name, *lim[name])
            im = ax.imshow(S[name], origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation=ps.INTERP)
            ax.set_xlabel(AXLAB[a.plane][0]); ax.set_ylabel(AXLAB[a.plane][1])
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(ps.FIELD_LABEL[name])
        if tr:
            gt = gs[:, 3].subgridspec(len(tr), 1, hspace=0.35)
            axs = [fig.add_subplot(gt[j]) for j in range(len(tr))]
            for axx, (k, lab, lg) in zip(axs, tr):
                ps.trace(axx, H["t"], H[k], t, lab, log=lg)
                axx.set_xlim(outputs[0][0], outputs[-1][0])
            axs[-1].set_xlabel(r"$t$")
        ps.add_header(fig, run, t=t)
        if footer:
            ps.add_footer(fig, footer)
        return fig

    fig = build(outputs[0][0], F0, None)
    footer, rec = ps.definitions(fig, run, own, DROP)
    plt.close(fig)
    jd = ps.json_dir(a.out)
    json.dump(dict(limits=lim, beta=a.beta, plane=a.plane, plane_coordinate=pval, plane_index=idx,
                   times=[t for t, _ in outputs], files=[os.path.relpath(p, run["dir"]) for _, p in outputs],
                   traces=[k for k, _, _ in tr], history_source=(H or {}).get("source"), **rec),
              open(os.path.join(jd, "limits_animation2d.json"), "w"), indent=1)
    for i, (t, path) in enumerate(outputs):
        F = F0 if i == 0 else loaders.load_output(path, run)
        fig = build(t, F, footer)
        ps.save(fig, os.path.join(frames, "frame2d_%04d.png" % i))
        print("frame %d/%d  t=%.4f" % (i + 1, len(outputs), t), flush=True)
    mp4 = ps.assemble_mp4(frames, "frame2d_%04d.png", os.path.join(a.out, "animation2d.mp4"), fps=a.fps)
    print("frames in", frames, "| mp4:", mp4)


if __name__ == "__main__":
    main()
