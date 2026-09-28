"""Static figures for one run and for a family of runs.  File names say what is plotted:

    slice_<field>_z<planes>_t<val>.png  horizontal slice(s) of one field at one time: one panel per plane of run.json
                                        slice_planes_z (P2: z0.5, the blast centre; P1: z0.30_0.40_0.70, the hot-spot centres)
    slices_<field>_sequence.png         the slices at t = 0, early, middle, end (one row per plane), shared colourbar
    profiles_<field>.png                 radial profiles at four times (+ exact curve when given); P3 runs (run.json
                                         "geometry"): plane averages <f>_yz vs x (planar_x), <f>_xz vs y (shear_y), the
                                         x-line through (y_c, z_c) (periodic_3d) -- geo_profiles_figure
    history_<quantity>.png               time history of one diagnostic (family figures overlay lanes)
    history_dt_limits.png                dt used and the three explicit limits
Each figure <stem> is written as png/<stem>.png, pdf/<stem>.pdf, json/<stem>.json under its plots root (runplots/paths.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from . import conventions as C
from .loaders import HIST_LABELS


def _extent(x, y):
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]

def _ticks(ax, x, y):
    e = _extent(x, y)
    ax.set_xticks([e[0], 0.5 * (e[0] + e[1]), e[1]]); ax.set_yticks([e[2], 0.5 * (e[2] + e[3]), e[3]])


def _limits(run, name, indices):
    """fixed colour limits over the whole run (percentiles over the sampled outputs)"""
    lo, hi = np.inf, -np.inf
    for i in indices:
        a = run.fields(i)[name]
        lo = min(lo, np.nanpercentile(a, 0.5)); hi = max(hi, np.nanpercentile(a, 99.9))
    if C.FIELDS[name]["log"]: lo = max(lo, hi * 1e-4)
    return lo, hi


def _planes(run, i, name):
    """the field `name` at output i on every slice plane of the run (conventions.zslice: linear in z between the two
    bracketing cell-centre planes); returns (list of 2-D arrays, list of plane records)"""
    F = run.fields(i); z = run.grid()[2]
    out = [C.zslice(F[name], z, zz) for zz in C.slice_planes(run.params)]
    return [o[0] for o in out], [o[1] for o in out]


def slice_figure(run, i, name, P, stem, limits=None):
    x, y, _ = run.grid(); t = float(run.times[i])
    arrs, planes = _planes(run, i, name)
    lo, hi = limits or (min(np.nanmin(A) for A in arrs), max(np.nanmax(A) for A in arrs))
    n = len(arrs)
    if n == 1:
        fig, ax = plt.subplots(figsize=(4.6, 3.8)); axes = [ax]
    else:
        fig, axes = plt.subplots(1, n, figsize=(2.75 * n + 0.9, 3.9), constrained_layout=True); axes = list(axes)
    interp = []
    for ax, A, pl in zip(axes, arrs, planes):
        im = ax.imshow(A.T, origin="lower", extent=_extent(x, y), cmap=C.FIELDS[name]["cmap"], norm=C.norm_for(name, lo, hi),
                       interpolation=C.FIELD_INTERPOLATION)
        interp.append(im.get_interpolation())                    # read back from the drawn image (L008)
        ax.set_xlabel(r"$x$"); _ticks(ax, x, y)
        if n > 1: ax.set_title(C.plane_label(pl["z"]), fontsize=8)
    axes[0].set_ylabel(r"$y$")
    for ax in axes[1:]: ax.set_yticklabels([])
    if n == 1:
        cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03); C.header(axes[0], run.params, t=t)
    else:
        cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02); C.header(fig, run.params, t=t, sup=True, fontsize=7.5)
    cb.set_label(C.FIELDS[name]["label"])
    C.save(fig, P, stem, runs=[run], data=dict(t=t, x=x, y=y, field=name, planes=planes, values=arrs,
                                               vmin=float(im.norm.vmin), vmax=float(im.norm.vmax),
                                               interpolation=interp[0] if n == 1 else interp))


def slices_sequence(run, name, P, stem, indices, limits):
    x, y, _ = run.grid()
    per_t = [_planes(run, i, name) for i in indices]             # [(arrays, planes)] per time
    planes = per_t[0][1]; nz = len(planes); nt = len(indices)
    if nz == 1:
        fig, axes = plt.subplots(1, nt, figsize=(6.9, 2.5), constrained_layout=True); axes = np.asarray(axes).reshape(1, nt)
    else:
        fig, axes = plt.subplots(nz, nt, figsize=(6.9, 1.75 * nz + 0.9), constrained_layout=True)
    interp = []
    for c, (i, (arrs, _)) in enumerate(zip(indices, per_t)):
        for r_ in range(nz):
            ax = axes[r_, c]
            im = ax.imshow(arrs[r_].T, origin="lower", extent=_extent(x, y), cmap=C.FIELDS[name]["cmap"],
                           norm=C.norm_for(name, *limits), interpolation=C.FIELD_INTERPOLATION)
            interp.append(im.get_interpolation())                # per panel, read back from the drawn image (L008)
            _ticks(ax, x, y)
            if r_ == nz - 1: ax.set_xlabel(r"$x$")
            else: ax.set_xticklabels([])
            if c == 0: ax.set_ylabel(r"$y$")
            else: ax.set_yticklabels([])
            if nz == 1:
                ax.text(0.03, 0.95, f"({'abcdef'[c]})  $t={run.times[i]:.2f}$", transform=ax.transAxes, va="top", ha="left",
                        color="white", fontsize=8)
            else:
                if r_ == 0: ax.set_title(rf"$t={run.times[i]:.2f}$", fontsize=8)
                ax.text(0.03, 0.95, C.plane_label(planes[r_]["z"]), transform=ax.transAxes, va="top", ha="left",
                        color="black", fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0))
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02); cb.set_label(C.FIELDS[name]["label"])
    C.header(fig, run.params, sup=True, fontsize=7.5)
    C.save(fig, P, stem, runs=[run], data=dict(times=[float(run.times[i]) for i in indices], field=name, planes=planes,
                                               vmin=float(im.norm.vmin), vmax=float(im.norm.vmax), interpolation=interp))


def profiles_figure(run, name, P, stem, indices, exact=None, exact_label=None, overlay=None, vline=None):
    """radial profiles at several times; `exact(r, t)` optional callable; `overlay` = another Run drawn in its own colour"""
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    alphas = np.linspace(0.35, 1.0, len(indices))
    color = C.lane_color(run.lane)
    data = dict(field=name, curves=[])
    for i, a in zip(indices, alphas):
        r, prof = run.radial(i, name)
        t = float(run.times[i])
        ax.plot(r, prof, color=color, ls=C.grid_ls(run.params["N"]), alpha=a, label=rf"${C.kappa_line(run.params)},\ t={t:.2f}$")
        data["curves"].append(dict(t=t, r=r, values=prof))
        if overlay is not None:
            j = int(np.argmin(abs(overlay.times - t))); r2, p2 = overlay.radial(j, name)
            ax.plot(r2, p2, color=C.lane_color(overlay.lane), ls=C.grid_ls(overlay.params["N"]), alpha=a, lw=1.0,
                    label=rf"${C.kappa_line(overlay.params)},\ t={overlay.times[j]:.2f}$")
        if exact is not None:
            ax.plot(r, exact(r, t), alpha=a, label=exact_label if i == indices[-1] else None, **C.EXACT_KW)
        if vline is not None and t > 0:                          # e.g. Sedov r_s(t) marker
            rv = float(vline(t)); ax.axvline(rv, alpha=a, label=exact_label if i == indices[-1] else None, **C.EXACT_KW)
            data["curves"][-1]["r_exact"] = rv
    ax.set_xlabel(r"$r$"); ax.set_ylabel(C.FIELDS[name]["label"]); ax.set_xlim(0, None)
    if C.FIELDS[name]["log"]: ax.set_yscale("log")
    C.header(ax, run.params)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    C.save(fig, P, stem, data=data, runs=[run] + ([overlay] if overlay is not None else []))


def history_figure(runs, key, P, stem, logy=False, reference=None, extra_keys=None, ylabel=None, exact=None):
    """one diagnostic against t for one or several runs (lanes by colour, grids by line style)"""
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    data = dict(key=key, curves=[])
    for run in runs:
        H = run.history
        if H is None or key not in H: continue
        N = int(run.params["N"])
        lab = rf"${C.kappa_line(run.params)}$" + (rf",  $\gamma={C._fmt(run.params['gamma'])}$" if len({r.params['gamma'] for r in runs}) > 1 else "") + rf",  $N={N}^{{3}}$"
        if len({str(r.params.get("mu")) for r in runs}) > 1: lab += rf",  $\mu={C._fmt(run.params['mu'])}$"          # disambiguate family legends
        if len({str(r.params.get("T0")) for r in runs}) > 1: lab += rf",  $T_0={C._fmt(run.params['T0'])}$"
        if len({float(r.params.get("Q_power") or 0.0) for r in runs}) > 1: lab += ",  " + C.q_power_term(run.params)
        ax.plot(H["t"], H[key], color=C.lane_color(run.lane), ls=C.grid_ls(N), label=lab)   # NaN = gap, never 0
        iso = _isolated(H[key])                                  # a finite point between gaps is invisible as a line
        if iso.any(): ax.plot(np.asarray(H["t"])[iso], np.asarray(H[key])[iso], ls="none", marker="o", ms=2.5, color=C.lane_color(run.lane))
        cur = dict(run=run.name, run_dir=run.dir, t=H["t"], values=H[key])      # values: NaN -> null in the sidecar
        if key in getattr(run, "history_source", {}): cur["source"] = run.history_source[key]
        if key in getattr(run, "front_flags", {}): cur["flags"] = run.front_flags[key]
        if key == "shock_mach":                                  # the radius differentiated, c_0 and the method (order C)
            cur["R_s"] = H[run.shock_mach_info.get("radius_key", "r_pjump")]      # P3 planar_x: the front x_s
            cur.update({k: v for k, v in run.shock_mach_info.items() if k != "method"})
            data["method"] = run.shock_mach_info["method"]
        data["curves"].append(cur)
        for k2, ls in (extra_keys or {}).items():
            if k2 in H:
                ax.plot(H["t"], H[k2], color=C.lane_color(run.lane), ls=ls, lw=0.8, label=HIST_LABELS.get(k2, k2))
    if reference is not None:
        ax.axhline(reference[0], label=reference[1], **C.REF_KW)
    if exact is not None:                                        # (callable t -> value, label), e.g. Sedov r_s(t)
        te = np.asarray(runs[0].history["t"], dtype=float); ve = exact[0](te)
        ax.plot(te, ve, label=exact[1], **C.EXACT_KW); data["exact"] = dict(t=te, values=ve)
    if logy and any(np.any(np.asarray(c["values"], dtype=float) > 0) for c in data["curves"]):   # all-zero (lane S ratio) stays linear
        ax.set_yscale("log")
    ax.set_xlabel(r"$t$"); ax.set_ylabel(ylabel or HIST_LABELS.get(key, key)); ax.set_xlim(0, None)
    common = {k: v for k, v in runs[0].params.items()}
    for k in ("kappa0", "kappa_exponent", "N", "gamma"):
        if len({r.params[k] for r in runs}) > 1 and k in common: common[k] = None
    hdr = dict(runs[0].params); hdr.update({k: v for k, v in common.items() if v is not None})
    ax.set_title(C.eq_lines(any(C.is_forced(r.params) for r in runs)) + "\n" + _common_par_line(runs), fontsize=7, pad=6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    drawn = [r for r in runs if r.history is not None and key in r.history]
    C.save(fig, P, stem, data=data, runs=drawn or runs)


def _isolated(v):
    """finite entries whose neighbours are both non-finite (or absent)"""
    f = np.isfinite(np.asarray(v, dtype=float))
    left = np.r_[False, f[:-1]]; right = np.r_[f[1:], False]
    return f & ~left & ~right


def _common_par_line(runs):
    parts = []
    def same(k): return len({str(r.params.get(k)) for r in runs}) == 1
    if same("gamma"): parts.append(rf"$\gamma={C._fmt(runs[0].params['gamma'])}$")
    if same("kappa0") and same("kappa_exponent"): parts.append(rf"${C.kappa_line(runs[0].params)}$")
    if same("mu"): parts.append(rf"$\mu={C._fmt(runs[0].params['mu'])}$")
    if same("T0") and runs[0].params.get("T0") not in (None, 1.0): parts.append(rf"$T_0={C._fmt(runs[0].params['T0'])}$")
    if len({float(r.params.get("Q_power") or 0.0) for r in runs}) == 1 and runs[0].params.get("Q_power"):
        parts.append(C.q_power_term(runs[0].params))
    if same("N"): parts.append(rf"$N={int(runs[0].params['N'])}^{{3}}$")
    return ",  ".join(parts)


def dt_limits_figure(run, P, stem):
    H = run.history
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    color = C.lane_color(run.lane)
    ax.plot(H["t"], H["dt"], color=color, label=HIST_LABELS["dt"])
    for k2, ls in (("dt_ac", "--"), ("dt_heat", ":"), ("dt_visc", "-.")):
        if k2 in H: ax.plot(H["t"], H[k2], color="0.35", ls=ls, lw=0.9, label=HIST_LABELS[k2])
    ax.set_yscale("log"); ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$\Delta t$"); ax.set_xlim(0, None)
    C.header(ax, run.params)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    C.save(fig, P, stem, data={k: H[k] for k in H if k.startswith("dt") or k == "t"}, runs=[run])


# ---- P3 geometries ---------------------------------------------------------------------------------------------------
# fields drawn per geometry (make_plots), their symbols and log axes (T, p when positive); label forms in geo_profile_label
GEO_PROFILE_FIELDS = {
    "planar_x":    ("rho", "p", "T", "u"),
    "shear_y":     ("rho", "T", "u", "vrms"),
    "periodic_3d": ("T", "rho", "speed"),
}
_GEO_SYM = {"rho": r"\rho", "p": "p", "T": "T", "u": "u", "v": "v", "w": "w", "speed": r"|\mathbf{v}|"}
_GEO_LOG = {"p": True, "T": True}


def geo_profile_label(geo, name):
    """y-axis label of a geometry profile (math only): <f>_yz, <f>_xz, <v^2>_xz^(1/2), f(x, y_c, z_c)"""
    if geo == "planar_x": return rf"$\langle {_GEO_SYM[name]}\rangle_{{yz}}$"
    if geo == "shear_y":
        if name == "vrms": return r"$\langle v^{2}\rangle_{xz}^{1/2}$"
        return rf"$\langle {_GEO_SYM[name]}\rangle_{{xz}}$"
    return rf"${_GEO_SYM[name]}(x,y_c,z_c)$"


def geo_profiles_figure(run, name, P, stem, indices, overlays=()):
    """geometry profiles of one field at several times for one run, optionally with other runs of the SAME geometry
    overlaid (each in its own colour and grid line style).  Mixing geometries on one profile figure is refused."""
    from .conventions import check_geometry
    geo = check_geometry(run.params)
    for o in overlays:
        if check_geometry(o.params) != geo:
            raise ValueError(f"profile figure {stem}: geometries {geo!r} and {o.params['geometry']!r} cannot share axes")
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    alphas = np.linspace(0.35, 1.0, len(indices))
    data = dict(field=name, geometry=geo, abscissa="y" if geo == "shear_y" else "x", curves=[],
                run_dirs=[run.dir] + [o.dir for o in overlays])
    for i, a in zip(indices, alphas):
        t = float(run.times[i])
        for r_, lw in [(run, None)] + [(o, 1.0) for o in overlays]:
            j = i if r_ is run else int(np.argmin(abs(r_.times - t)))   # overlays: nearest output (recorded, t_actual)
            c, prof, info = r_.geo_profile(j, name)
            tj = float(r_.times[j])
            lab = rf"${C.kappa_line(r_.params)},\ N={int(r_.params['N'])}^{{3}},\ t={tj:.2f}$" if overlays else \
                  rf"${C.kappa_line(r_.params)},\ t={tj:.2f}$"
            kw = dict(color=C.lane_color(r_.lane), ls=C.grid_ls(r_.params["N"]), alpha=a, label=lab)
            if lw: kw["lw"] = lw
            ax.plot(c, prof, **kw)
            data["curves"].append(dict(run=r_.name, t=tj, t_requested=t, coord=c, values=prof, **info))
    ax.set_xlabel(r"$y$" if geo == "shear_y" else r"$x$"); ax.set_ylabel(geo_profile_label(geo, name))
    if _GEO_LOG.get(name) and all(np.all(np.asarray(cu["values"]) > 0) for cu in data["curves"]): ax.set_yscale("log")
    C.header(ax, run.params)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    C.save(fig, P, stem, data=data, runs=[run] + list(overlays))


# ---- P1/P2 grid comparison (make_plots --grids) ------------------------------------------------------------------------
GRID_PROFILE_FIELDS = ("T", "rho", "p", "vr")                    # shell-averaged radial profiles, as profiles_<field>
GRID_TIME_TOL = 1e-4                                             # |t_output - t_requested| allowed: the outputs land one step past
                                                                 # the nominal time (P2 Q10: up to 2e-5 after t = 0.2); 1e-4 = 0.2% of the 0.05 cadence


def matched_index(run, t, tol=GRID_TIME_TOL):
    """index of the output of `run` at time t (nearest output, refused when farther than tol: no silent substitution)"""
    ts = np.asarray(run.times, dtype=float)
    j = int(np.argmin(abs(ts - t)))
    if abs(ts[j] - t) > tol:
        raise ValueError(f"{run.name}: no output at t={t} (nearest {ts[j]}, tol {tol})")
    return j


def _grid_par_line(runs):
    """parameters common to every run of a grid comparison (N is on the legend); values compared as printed"""
    p0 = runs[0].params
    def same(get): return len({get(r.params) for r in runs}) == 1
    parts = []
    if same(lambda p: C._fmt(p["gamma"])): parts.append(rf"$\gamma={C._fmt(p0['gamma'])}$")
    if same(lambda p: C.kappa_line(p)): parts.append(rf"${C.kappa_line(p0)}$")
    if same(lambda p: C._fmt(p["mu"])): parts.append(rf"$\mu={C._fmt(p0['mu'])}$")
    if p0.get("T0") not in (None, 1.0) and same(lambda p: C._fmt(p["T0"])): parts.append(rf"$T_0={C._fmt(p0['T0'])}$")
    if p0.get("Q_power") and same(lambda p: C.q_power_term(p)): parts.append(C.q_power_term(p0))
    return ",  ".join(parts)


def _fixed_limits(curves, log):
    """axis limits covering every drawn curve: y padded 5% (log: in log10), x = [0, max r]"""
    v = np.concatenate([np.asarray(c["values"], dtype=float) for c in curves]); v = v[np.isfinite(v)]
    if log:
        v = v[v > 0]; a, b = np.log10(v.min()), np.log10(v.max()); pad = 0.05 * max(b - a, 1e-3)
        ylim = (10 ** (a - pad), 10 ** (b + pad))
    else:
        a, b = float(v.min()), float(v.max()); pad = 0.05 * max(b - a, 1e-12 * max(1.0, abs(b)))
        ylim = (a - pad, b + pad)
    xlim = (0.0, max(float(np.max(c["r"])) for c in curves))
    return [float(x) for x in xlim], [float(y) for y in ylim]


def grid_profiles_figure(runs, name, P, stem, times, tol=GRID_TIME_TOL):
    """radial profiles of one field of one case on several grids, overlaid at matched output times (every run must have
    an output within tol of every requested time).  Colour = grid (conventions.GRID_COLORS), line style = grid
    (GRID_LS), alpha = time; axis limits fixed over all curves of the figure and recorded in the sidecar."""
    runs = sorted(runs, key=lambda r: int(r.params["N"]))
    curves = []
    for t in times:
        for r in runs:
            j = matched_index(r, t, tol); rr, prof = r.radial(j, name); N = int(r.params["N"])
            curves.append(dict(run=r.name, run_dir=r.dir, N=N, t=float(r.times[j]), t_requested=float(t),
                               color=C.grid_color(N), ls=C.grid_ls(N), r=rr, values=prof))
    log = bool(C.FIELDS[name]["log"])
    xlim, ylim = _fixed_limits(curves, log)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    alphas = dict(zip([float(t) for t in times], np.linspace(0.35, 1.0, len(times))))
    for c in curves:
        ax.plot(c["r"], c["values"], color=c["color"], ls=c["ls"], alpha=alphas[c["t_requested"]],
                label=rf"$N={c['N']}^{{3}},\ t={c['t']:.2f}$")
    ax.set_xlabel(r"$r$"); ax.set_ylabel(C.FIELDS[name]["label"])
    if log: ax.set_yscale("log")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_title(C.eq_lines(any(C.is_forced(r.params) for r in runs)) + "\n" + _grid_par_line(runs), fontsize=7, pad=6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    data = dict(field=name, kind="radial_grids", yscale="log" if log else "linear", xlim=xlim, ylim=ylim,
                xlim_drawn=[float(x) for x in ax.get_xlim()], ylim_drawn=[float(y) for y in ax.get_ylim()],
                times_requested=[float(t) for t in times], tol=tol, run_dirs=[r.dir for r in runs],
                grid_colors={str(int(r.params["N"])): C.grid_color(r.params["N"]) for r in runs}, curves=curves)
    C.save(fig, P, stem, data=data, runs=runs)
