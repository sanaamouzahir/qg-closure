"""Grid-convergence profile figures, pilot conventions C (Sanaa 2026-09-30): never mix quantities in one figure.

    python gm_gridconv.py --runs <coarse run> ... <finest run> --lane Q1 --out <dir> [--times 0.4 0.8 1.2] [--fields ...]

One PNG per quantity (profiles_<q>_<lane>_grids.png); panels = output times; in each panel the profile of every grid
overlaid (64^3 solid, 128^3 dashed, 256^3 dash-dot).  Every panel is ONE quantity at ONE time and only the grid varies
(all-folder rule 2026-09-30).  Data: the runs' own h5 outputs.
  P1/P2 runs (no run.json geometry): shell-mean radial profile <f>(r) as animplots.fields.shell_stats (cells with
      |r_i - r| <= dx/2 of the run's own grid); fields rho, v_r, T, p (pilot).
  P3 runs (run.json geometry, all-folder extension 2026-09-30): the runplots geometry profile of each run
      (runplots.loaders.Run.geo_profile, the code path of the earlier P3 *_grids figures):
      planar_x <f>_yz(x); shear_y <f>_xz(y) and <v^2>_xz^(1/2); periodic_3d f along the x-line (y_c, z_c);
      fields per geometry = runplots.figures.GEO_PROFILE_FIELDS.
The output nearest each requested time is used; its time is printed in the panel title.  Pairing (fail loud):
|t_i - t_j| <= 0.15 dt_save of the coarsest run (the pilot's 1e-4 held for Q1 only; the other adaptive re-runs write their
outputs up to 2.3e-3 = 0.12 dt_save after the save time; stated in the footer, exact times in the sidecar).
The 128/64 stiffness-ratio figure (grid_law_<lane>.png) is made by convergence_plots/code/grid_plots.py and is not
redrawn here.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from animplots import plotstyle as ps, loaders, fields  # noqa: E402

FLAB = {"rho": r"$\langle\rho\rangle$", "vr": r"$\langle v_r\rangle$", "T": r"$\langle T\rangle$", "p": r"$\langle p\rangle$"}
LOGY = {"T", "p"}
GSTY = {32: dict(color="#009E73", ls=":", lw=1.5), 64: dict(color="#0072B2", ls="-", lw=1.5),
        128: dict(color="#D55E00", ls="--", lw=1.5), 256: dict(color="#CC79A7", ls="-.", lw=1.5)}
LSNAME = {"-": "solid", "--": "dashed", "-.": "dash-dot", ":": "dotted"}


def field_of(F, name):
    if name == "vr":
        r, XYZ, c = fields.radius(F)
        return fields.radial_velocity(F, XYZ, c, r)
    return F[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", nargs="+", type=float, default=[0.4, 0.8, 1.2])
    ap.add_argument("--fields", nargs="+", default=None)
    a = ap.parse_args()
    if len(a.runs) < 2:
        raise SystemExit("need >= 2 runs")
    runs = [loaders.load_run(d) for d in a.runs]
    Ns = [int(r["N"]) for r in runs]
    if Ns != sorted(Ns) or len(set(Ns)) != len(Ns):
        raise SystemExit("runs must be on distinct grids, coarse to fine: %s" % Ns)
    geos = {r["raw"].get("geometry") for r in runs}
    if len(geos) != 1:
        raise SystemExit("runs differ in geometry: %s" % geos)
    geo = geos.pop()
    if geo:
        from runplots import figures as FIG
        flds = a.fields or list(FIG.GEO_PROFILE_FIELDS[geo])
    else:
        flds = a.fields or ["rho", "vr", "T", "p"]
    outs = [loaders.list_outputs(r) for r in runs]
    dsave = float(np.median(np.diff([t for t, _ in outs[0]])))
    ptol = 0.15 * dsave        # adaptive-step outputs land up to ~0.12 dt_save after the save time (C3/S re-runs)
    sel = []
    for t in a.times:
        pick = []
        for o in outs:
            j = int(np.argmin([abs(tt - t) for tt, _ in o])); pick.append(o[j])
        ts = [p[0] for p in pick]
        if max(ts) - min(ts) > ptol or abs(pick[0][0] - t) > max(0.011, 0.5 * dsave):
            raise SystemExit("grids not paired at t=%g: %s (tol %g)" % (t, ts, ptol))
        sel.append(pick)
    prof = {q: [] for q in flds}
    line_loc = {}
    for pick in sel:
        per = {q: [] for q in flds}
        for run, (t, path) in zip(runs, pick):
            if geo:
                rp = run["rp"]
                i = rp.files.index(path)
                for q in flds:
                    x, f, info = rp.geo_profile(i, q)
                    per[q].append(dict(N=int(run["N"]), t=t, r=np.asarray(x), f=np.asarray(f), info=info))
                if geo == "periodic_3d":
                    line_loc[int(run["N"])] = rp.line_location()
            else:
                F = loaders.load_output(path, run)
                r, _, _ = fields.radius(F)
                rmax = 0.5 * (F["box"][1] - F["box"][0])
                for q in flds:
                    rc, m, _, _ = fields.shell_stats(r, field_of(F, q), F["dx"], rmax)
                    per[q].append(dict(N=int(run["N"]), t=t, r=rc, f=m))
        for q in flds:
            prof[q].append(per[q])
    hrun = dict(runs[-1]); hrun["N_label"] = r"N\in\{%s\}" % ",".join("%d^{3}" % n for n in Ns)
    os.makedirs(a.out, exist_ok=True)
    jd = os.path.join(os.path.dirname(os.path.abspath(a.out)), "json"); os.makedirs(jd, exist_ok=True)
    styl = ", ".join(r"%s: $N=%d^{3}$" % (LSNAME[GSTY[n]["ls"]], n) for n in Ns)
    if geo == "planar_x":
        own = [r"$\langle f\rangle_{yz}(x)=N^{-2}\sum_{j,k}f(x,y_j,z_k)$ on the run's own grid"]
        xlab, drop = r"$x$", {"f"}
    elif geo == "shear_y":
        own = [r"$\langle f\rangle_{xz}(y)=N^{-2}\sum_{i,k}f(x_i,y,z_k)$ on the run's own grid"]
        xlab, drop = r"$y$", {"f"}
    elif geo == "periodic_3d":
        own = [r"$f(x,y_c,z_c)$: $f$ on the cell-centre $x$-line nearest $(y,z)=(0.5,0.5)$ of the run's own grid",
               r"$(y_c,z_c)\in\{%s\}$" % ",\\ ".join("(%.4f,%.4f)" % line_loc[n] for n in Ns)]
        xlab, drop = r"$x$", {"f", "y_c", "z_c"}
    else:
        own = [r"$\langle f\rangle(r)=\frac{1}{n_r}\sum_{|r_i-r|\leq\Delta x/2}f_i$ on the run's own grid ($n_r$ cells)",
               r"$v_r=\mathbf{v}\cdot(\mathbf{x}-\mathbf{x}_c)/r$"]
        xlab, drop = r"$r$", {"v_r", "f", "n_r"}
    drop = set(drop) | {r"\Delta t_save"}
    own.append(styl)
    own.append(r"each panel: output nearest the panel time on each grid, times within $0.15\,\Delta t_{\mathrm{save}}$, "
               r"$\Delta t_{\mathrm{save}}=%s$" % ps._fmt(round(dsave, 6)))
    written = []
    for q in flds:
        if geo:
            from runplots import figures as FIG
            ylab = FIG.geo_profile_label(geo, q)
            logy = FIG._GEO_LOG.get(q, False) and all(np.all(d["f"] > 0) for per in prof[q] for d in per)
        else:
            ylab, logy = FLAB[q], q in LOGY

        def draw(footer):
            nf = len(footer) if footer else 6
            npn = len(a.times)
            fig = plt.figure(figsize=(4.3 * npn + 1.0, 3.9 + ps.head_h() + ps.foot_h(nf)))
            ps.layout(fig, nf)
            axs = fig.subplots(1, npn, sharey=True, squeeze=False)[0]
            rec = []
            for ax, per in zip(axs, prof[q]):
                for d in per:
                    y = d["f"]
                    ax.plot(d["r"], y, label=r"$N=%d^{3}$" % d["N"], **GSTY.get(d["N"], {}))
                    rec.append(dict(N=d["N"], t=d["t"], r=np.asarray(d["r"]).tolist(), f=np.asarray(y).tolist(),
                                    **({"info": d["info"]} if "info" in d else {})))
                if logy:
                    ax.set_yscale("log")
                ax.set_xlim(0, 1.0 if geo else 0.5)
                ax.set_xlabel(xlab)
                ax.set_title(r"$t=%.2f$" % per[0]["t"], fontsize=10)
            axs[0].set_ylabel(ylab)
            axs[-1].legend(loc="best")
            ps.add_header(fig, hrun, t=None)
            if footer:
                ps.add_footer(fig, footer)
            return fig, rec
        fig, _ = draw(None)
        footer, srec = ps.definitions(fig, hrun, own, drop=drop, rps=[r["rp"] for r in runs])
        plt.close(fig)
        fig, rec = draw(footer)
        stem = "profiles_%s_%s_grids" % (q, a.lane)
        written.append(ps.save(fig, os.path.join(a.out, stem + ".png")))
        json.dump(dict(field=q, geometry=geo, times=[[p[0] for p in pick] for pick in sel], runs=[r["dir"] for r in runs],
                       pairing_tol=ptol, profiles=rec,
                       source=("runplots Run.geo_profile" if geo else
                               "h5 outputs via animplots.loaders; shell means animplots.fields.shell_stats"), **srec),
                  open(os.path.join(jd, stem + ".json"), "w"), indent=1)
        print(written[-1], flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
