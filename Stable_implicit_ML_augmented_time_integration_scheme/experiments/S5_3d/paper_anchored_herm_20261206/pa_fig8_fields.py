"""pa_fig8_fields.py -- dye fields of the 2-D HERM campaign in the layout of Lecoanet et al. 2016 (MNRAS 455:4274) Fig. 8
(Sanaa 9 Dec).  From the SAVED STATES only (pa_run.save_state: RUN/runs/<case>/<task>/state_t<t>.npy).  numpy + matplotlib,
CPU, no jax, no solver import.  Reads nothing else and changes no run file.

Fig. 8 (drho/rho0 = 1): dye concentration c = (rho c)/rho; one row per time (t = 2, 4, 6, 8, top to bottom), one column per
run; the lower half of the domain, x in [0, 1), z in [0, 1) (square panels); colour limits 0 to 1; RdBu-type map with
red = 1 (here 'RdBu_r').  Our extra rows: t = 0 (the initial state) where saved.  Gaussian interpolation, aspect preserved,
raw units, and no text on the canvas (no titles, no axis labels, no tick labels); one colour bar.  Times, case and run go
in the filename and in index.json (README material).

  1. one figure per task (RUN/runs/<case>/<ref_h | ref_h2 | rungK>): rows = its saved times, one column;
  2. C0 comparison: rows t = 4 and 8, columns ref_h2, ref_h, rung0..3; a run without that time -> blank panel (listed in
     index.json under 'blank').
    python -B pa_fig8_fields.py --run RUN [RUN ...] --out DIR"""
import argparse
import glob
import json
import os
import re

import numpy as np

CMAP, VMIN, VMAX = "RdBu_r", 0.0, 1.0
PANEL_IN = 2.6
CMP_CASE, CMP_TIMES = "C0", (4.0, 8.0)


def task_order(name):
    return {"ref_h2": 0, "ref_h": 1}.get(name, 2 + int(name[-1]) if re.fullmatch(r"rung\d", name) else 99)


def saved_times(d):
    ts = []
    for p in glob.glob(os.path.join(d, "state_t*.npy")):
        m = re.fullmatch(r"state_t([0-9p]+)\.npy", os.path.basename(p))
        if m:
            ts.append(float(m.group(1).replace("p", ".")))
    return sorted(ts)


def sname(t):
    return "state_t%s.npy" % (("%g" % t).replace(".", "p"))


def dye(d, t):
    p = os.path.join(d, sname(t))
    if not os.path.isfile(p):
        return None
    U = np.load(p, mmap_mode="r")
    c = np.asarray(U[5][:, :, 0]) / np.asarray(U[0][:, :, 0])
    n = c.shape[0]
    return c[:, :n]                       # lower half: x in [0,1), z in [0,1)


def meta(d):
    try:
        with open(os.path.join(d, "meta.json")) as fh:
            m = json.load(fh)
    except (OSError, ValueError):
        return {}
    return {k: m.get(k) for k in ("case", "cfl", "dt", "leg", "rung", "law", "K", "coef", "nu")}


def tag(d, m):
    b = os.path.basename(d)
    if m.get("cfl") is not None:
        return "%s_CFL%s" % (b, ("%g" % m["cfl"]).replace(".", "p"))
    return b


def panel(ax, c):
    im = None
    if c is not None:
        im = ax.imshow(c.T, origin="lower", extent=(0, 1, 0, 1), cmap=CMAP, vmin=VMIN, vmax=VMAX,
                       interpolation="gaussian", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if c is None:
        ax.set_axis_off()
    return im


def grid_fig(plt, cols, times, path):
    """cols: list of task dirs; one row per time.  Returns blank (dir, t) pairs and the per-panel c range."""
    fig, axs = plt.subplots(len(times), len(cols), figsize=(PANEL_IN * len(cols) + 0.6, PANEL_IN * len(times)),
                            squeeze=False)
    im, blank, rng = None, [], {}
    for j, d in enumerate(cols):
        for i, t in enumerate(times):
            c = dye(d, t)
            r = panel(axs[i][j], c)
            im = r or im
            if c is None:
                blank.append(["%s/%s" % (os.path.basename(os.path.dirname(d)), os.path.basename(d)), t])
            else:
                rng["%s_t%g" % (os.path.basename(d), t)] = [float(c.min()), float(c.max())]
    if im is not None:
        cb = fig.colorbar(im, ax=axs, shrink=min(0.9, 0.6 / len(times) + 0.25), ticks=[0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return blank, rng


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    index = dict(paper="Lecoanet et al. 2016 MNRAS 455:4274 Fig. 8 (drho/rho0 = 1)", field="c = (rho c)/rho",
                 crop="x in [0,1), z in [0,1) (lower half)", cmap=CMAP, clim=[VMIN, VMAX], interpolation="gaussian",
                 figures=[])
    tasks = {}
    for run in a.run:
        for d in sorted(glob.glob(os.path.join(run, "runs", "*", "*"))):
            if os.path.isdir(d) and saved_times(d):
                case = os.path.basename(os.path.dirname(d))
                tasks.setdefault(case, []).append((run, d))
    for case in sorted(tasks):
        for run, d in sorted(tasks[case], key=lambda x: task_order(os.path.basename(x[1]))):
            m = meta(d)
            ts = saved_times(d)
            name = "%s_%s_t%s.png" % (case, tag(d, m), "-".join("%g" % t for t in ts))
            blank, rng = grid_fig(plt, [d], ts, os.path.join(a.out, name))
            index["figures"].append(dict(png=name, kind="task", case=case, run=os.path.basename(run),
                                         task=os.path.basename(d), times=ts, meta=m, c_range=rng))
            print("wrote", name, flush=True)
    if CMP_CASE in tasks:
        cols = [d for _, d in sorted(tasks[CMP_CASE], key=lambda x: task_order(os.path.basename(x[1])))]
        name = "%s_compare_t%s.png" % (CMP_CASE, "-".join("%g" % t for t in CMP_TIMES))
        blank, rng = grid_fig(plt, cols, CMP_TIMES, os.path.join(a.out, name))
        index["figures"].append(dict(png=name, kind="compare", case=CMP_CASE, times=list(CMP_TIMES),
                                     columns=[dict(task=os.path.basename(d), meta=meta(d)) for d in cols],
                                     blank=blank, c_range=rng))
        print("wrote", name, flush=True)
    with open(os.path.join(a.out, "index.json"), "w") as fh:
        json.dump(index, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
