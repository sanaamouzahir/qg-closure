"""Collapse animation (blast family): shell-averaged profiles in the similarity variable against the exact Sedov
solution, one PNG per output, then an mp4.

    python -m animplots.anim_collapse <run_dir> --out <dir> [--fps 2] [--every 1] [--reference ref.npz]

Pilot conventions 2026-09-30 (D): every Sedov quantity carries the superscript Sedov (rho^Sedov, v^Sedov, p^Sedov,
T^Sedov, r_s^Sedov; subscript s only for sphere/shock properties); the shock speed D is written v^Sedov; the post-shock
values rho_1, p_1, T_1 are rho^Sedov, p^Sedov, T^Sedov; the post-shock velocity is v_r^* = 2 v^Sedov/(gamma+1)
(all-folder decision 2026-09-30: axis v_r/v_r^*, footer defines v_r^*);
right panel: R_s and r_s^Sedov are legend labels, no y-label.  Plotted numbers are unchanged from v1.0.
Panels: rho/rho1, v_r/v1, T/T1, p/p1 against xi = r/r_s^Sedov(t) (T and p on log-log); the exact profile (black line)
stays fixed while the computed symbols move.  Right: the measured pressure-jump radius R_s(t) of the run (runplots
history, its definition from the lane's diagnostics column is printed in the footer) on log-log against the Sedov law,
with the moving marker.  The exact solution is computed by animplots.sedov (self-checked: xi0 = 1.1517 for
gamma = 5/3).  On a conduction or heater lane the same figure shows the departure from the Sedov profile.
Output: <out>/frames_collapse/frame_collapse_<iiii>.png, <out>/animation_collapse.mp4.
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from . import plotstyle as ps
from . import loaders, fields, sedov

DROP = {"r_s", "\\xi", "\\xi_0", "f", "E_0", "\\rho_0", "v_r"}


def post_shock(run, t, xi0):
    rs = xi0 * (run["E0"] * t ** 2 / run["rho0"]) ** 0.2
    D = 0.4 * rs / t
    g = run["gamma"]
    rho1 = (g + 1) / (g - 1) * run["rho0"]; v1 = 2 * D / (g + 1); p1 = 2 * run["rho0"] * D ** 2 / (g + 1); T1 = p1 / (rho1 * run["R"])
    return rs, D, rho1, v1, p1, T1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=ps.FPS)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--reference", default=None, help="npz with xi, rho, v, p, T (normalised) to use instead of the built-in solution")
    a = ap.parse_args()
    run = loaders.load_run(a.run_dir)
    if "E0" not in run:
        raise KeyError("run.json needs E0 (deposited energy) for the Sedov scaling")
    outputs = [(t, p) for t, p in loaders.list_outputs(run)[::a.every]]
    H = loaders.load_history(run)
    frames = os.path.join(a.out, "frames_collapse")
    os.makedirs(frames, exist_ok=True)
    xi_ex = np.linspace(0.005, 1.4, 600)
    S = sedov.solve(run["gamma"])
    xi0 = S["xi0"]
    if a.reference:
        ref = np.load(a.reference)
        ex = {k: np.interp(xi_ex, ref["xi"], ref[k], right=np.nan) for k in ("rho", "v", "p", "T")}
    else:
        rho_e, v_e, p_e, T_e = sedov.normalised_profiles(S, xi_ex)
        ex = dict(rho=rho_e, v=v_e, p=p_e, T=T_e)
    # t = 0 has no similarity scaling (r_s^Sedov = 0): the frame shows the initial state without symbols
    has_rs = H is not None and "r_shock" in H
    Tmin, Tmax, pmin = np.inf, -np.inf, np.inf
    for t, path in outputs:
        if t <= 0:
            continue
        F = loaders.load_output(path, run)
        r, XYZ, centre = fields.radius(F)
        rs, D, rho1, v1, p1, T1 = post_shock(run, t, xi0)
        rmax = 0.5 * (F["box"][1] - F["box"][0])
        _, mT, _, _ = fields.shell_stats(r, F["T"], F["dx"], rmax)
        _, mp, _, _ = fields.shell_stats(r, F["p"], F["dx"], rmax)
        Tmin = min(Tmin, float((mT / T1).min())); Tmax = max(Tmax, float((mT / T1).max())); pmin = min(pmin, float((mp / p1).min()))
    ts = np.array([t for t, _ in outputs if t > 0])
    own = [r"$r_s^{\mathrm{Sedov}}(t)=\xi_0(E_0t^2/\rho_0)^{1/5}$", r"$\xi_0=%.4f$" % xi0,
           r"$E_0=%s$" % ps._fmt(float(run["E0"])), r"$\rho_0=\rho(\mathbf{x},0)=%s$" % ps._fmt(float(run["rho0"])),
           r"$v^{\mathrm{Sedov}}=\mathrm{d}r_s^{\mathrm{Sedov}}/\mathrm{d}t$ (shock speed)",
           r"$\rho^{\mathrm{Sedov}}=\frac{\gamma+1}{\gamma-1}\rho_0$",
           r"$p^{\mathrm{Sedov}}=\frac{2\rho_0(v^{\mathrm{Sedov}})^2}{\gamma+1}$",
           r"$T^{\mathrm{Sedov}}=\frac{p^{\mathrm{Sedov}}}{\rho^{\mathrm{Sedov}}R}$ (post-shock Sedov values)",
           r"$v_r^{*}=2v^{\mathrm{Sedov}}/(\gamma+1)$ (post-shock Sedov velocity)",
           r"$v_r=\mathbf{v}\cdot(\mathbf{x}-\mathbf{x}_c)/r$", r"$\xi=r/r_s^{\mathrm{Sedov}}(t)$",
           r"$\langle f\rangle(r)=\frac{1}{n_r}\sum_{|r_i-r|\leq\Delta x/2}f_i$",
           r"$-$: Sedov similarity solution, $\circ$: $\langle f\rangle$, $f\in\{\rho,v_r,T,p\}$"]

    def build(i, t, F, footer):
        nf = len(footer) if footer else 8
        fig = plt.figure(figsize=(12, 4.6 + ps.head_h() + ps.foot_h(nf)))
        ps.layout(fig, nf)
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9])
        axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
        r, XYZ, centre = fields.radius(F)
        vr = fields.radial_velocity(F, XYZ, centre, r)
        rmax = 0.5 * (F["box"][1] - F["box"][0])
        sc = post_shock(run, t, xi0) if t > 0 else None
        for ax, key, f, lab, j in [(axs[0], "rho", F["rho"], r"$\rho/\rho^{\mathrm{Sedov}}$", 2),
                                   (axs[1], "v", vr, r"$v_r/v_r^{*}$", 3),
                                   (axs[2], "T", F["T"], r"$T/T^{\mathrm{Sedov}}$", 5),
                                   (axs[3], "p", F["p"], r"$p/p^{\mathrm{Sedov}}$", 4)]:
            ax.plot(xi_ex, ex[key], "k-", lw=1.2)
            if sc is not None:
                rc, m, _, _ = fields.shell_stats(r, f, F["dx"], rmax)
                xi = rc / sc[0]; sel = xi < 1.4
                ax.plot(xi[sel], m[sel] / sc[j], "o", ms=3.5, mfc="none", color=ps.PAST)
            ax.set_ylabel(lab); ax.set_xlabel(r"$\xi=r/r_s^{\mathrm{Sedov}}(t)$")
        axs[0].set_xlim(0, 1.4); axs[0].set_ylim(-0.02, 1.1); axs[1].set_xlim(0, 1.4); axs[1].set_ylim(-0.05, 1.1)
        for ax in axs[2:]:
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.05, 1.4)
        axs[2].set_ylim(max(Tmin, 1e-3) * 0.5, max(Tmax, 1.0) * 2); axs[3].set_ylim(max(pmin, 1e-6) * 0.5, 2.0)
        axr = fig.add_subplot(gs[:, 2])
        axr.plot(ts, xi0 * (run["E0"] * ts ** 2 / run["rho0"]) ** 0.2, "k-", lw=1.0)
        from matplotlib.lines import Line2D
        hdl = [Line2D([], [], color="k", lw=1.0, label=r"$r_s^{\mathrm{Sedov}}(t)$")]
        if has_rs:
            ps.trace(axr, H["t"], H["r_shock"], t, "")
            hdl.append(Line2D([], [], color=ps.PAST, lw=1.6, label=r"$R_s(t)$"))
        axr.set_ylabel("")                                   # pilot D: legend labels, no y-label
        axr.legend(handles=hdl, loc="upper left")
        axr.set_xscale("log"); axr.set_yscale("log"); axr.set_xlabel(r"$t$")
        from matplotlib.ticker import NullFormatter
        axr.xaxis.set_minor_formatter(NullFormatter()); axr.yaxis.set_minor_formatter(NullFormatter())
        axr.set_xlim(ts.min() * 0.8, ts.max() * 1.2)
        ps.add_header(fig, run, t=t)
        if footer:
            ps.add_footer(fig, footer)
        return fig

    F0 = loaders.load_output(outputs[-1][1], run)
    fig = build(len(outputs) - 1, outputs[-1][0], F0, None)
    footer, rec = ps.definitions(fig, run, own, DROP)
    plt.close(fig)
    json.dump(dict(xi0=xi0, xi0_runjson=run.get("xi0"), times=[t for t, _ in outputs],
                   files=[os.path.relpath(p, run["dir"]) for _, p in outputs], history_source=(H or {}).get("source"),
                   ylim=dict(T=[Tmin, Tmax], pmin=pmin), **rec),
              open(os.path.join(ps.json_dir(a.out), "limits_animation_collapse.json"), "w"), indent=1)
    for i, (t, path) in enumerate(outputs):
        F = loaders.load_output(path, run)
        fig = build(i, t, F, footer)
        ps.save(fig, os.path.join(frames, "frame_collapse_%04d.png" % i))
        print("frame %d/%d  t=%.4f" % (i + 1, len(outputs), t), flush=True)
    mp4 = ps.assemble_mp4(frames, "frame_collapse_%04d.png", os.path.join(a.out, "animation_collapse.mp4"), fps=a.fps)
    print("frames in", frames, "| mp4:", mp4)


if __name__ == "__main__":
    main()
