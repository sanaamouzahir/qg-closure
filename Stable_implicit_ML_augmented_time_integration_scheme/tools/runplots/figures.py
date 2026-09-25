"""Static figures for one run and for a family of runs.  File names say what is plotted:

    slice_<field>_z0.5_t<val>.png       mid-plane slice of one field at one time
    slices_<field>_sequence.png         four mid-plane slices at t = 0, early, middle, end, shared colourbar
    profiles_<field>.png                 radial profiles at four times (+ exact curve when given)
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


def slice_figure(run, i, name, P, stem, limits=None, plane="z"):
    F = run.fields(i); x, y, z = run.grid()
    k = len(z) // 2
    A = F[name][:, :, k] if plane == "z" else F[name][:, k, :]
    lo, hi = limits or (np.nanmin(A), np.nanmax(A))
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(A.T, origin="lower", extent=_extent(x, y), cmap=C.FIELDS[name]["cmap"], norm=C.norm_for(name, lo, hi),
                   interpolation=C.FIELD_INTERPOLATION)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(C.FIELDS[name]["label"])
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$"); _ticks(ax, x, y)
    C.header(ax, run.params, t=float(run.times[i]))
    if name == "mach": C.footer(fig)
    C.save(fig, P, stem, data=dict(t=float(run.times[i]), x=x, y=y, field=name, values=A,
                                    vmin=float(im.norm.vmin), vmax=float(im.norm.vmax),
                                    interpolation=im.get_interpolation()))      # read back from the drawn image (L008)


def slices_sequence(run, name, P, stem, indices, limits):
    x, y, z = run.grid(); k = len(z) // 2
    fig, axes = plt.subplots(1, len(indices), figsize=(6.9, 2.5), constrained_layout=True)
    interp = []
    for ax, i, lab in zip(axes, indices, "abcdef"):
        A = run.fields(i)[name][:, :, k]
        im = ax.imshow(A.T, origin="lower", extent=_extent(x, y), cmap=C.FIELDS[name]["cmap"], norm=C.norm_for(name, *limits),
                       interpolation=C.FIELD_INTERPOLATION)
        interp.append(im.get_interpolation())                    # per panel, read back from the drawn image (L008)
        ax.set_xlabel(r"$x$"); _ticks(ax, x, y)
        ax.text(0.03, 0.95, f"({lab})  $t={run.times[i]:.2f}$", transform=ax.transAxes, va="top", ha="left", color="white", fontsize=8)
    axes[0].set_ylabel(r"$y$")
    for ax in axes[1:]: ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02); cb.set_label(C.FIELDS[name]["label"])
    C.header(fig, run.params, sup=True, fontsize=7.5)
    C.save(fig, P, stem, data=dict(times=[float(run.times[i]) for i in indices], field=name,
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
    C.save(fig, P, stem, data=data)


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
    ax.set_title(C.EQ_LINES + "\n" + _common_par_line(runs), fontsize=7, pad=6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    if key in ("ratio", "lam_diff", "lam_ac", "maxmach", "dt"): C.footer(fig, y=-0.04)
    C.save(fig, P, stem, data=data)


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
    C.header(ax, run.params); C.footer(fig, y=-0.04)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    C.save(fig, P, stem, data={k: H[k] for k in H if k.startswith("dt") or k == "t"})
