"""Technical slide (equations, parameters, initial condition, stiffness ratio, visualization definitions) and the
physical-diagnostics stills of each case.  Histories come from tables/diagnostics.csv (runplots Run.history or the raw
column) and tables/profiles_t*.csv; the few quantities the pipeline does not compute (energy spectra, dense-gas mass,
cold-gas centroids) are passed in by the case modules."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from . import style as st

EQ = [r"$\partial_t\rho+\nabla\!\cdot(\rho\mathbf{v})=0,\qquad \partial_t(\rho\mathbf{v})+\nabla\!\cdot(\rho\mathbf{v}\otimes\mathbf{v}+p\mathbf{I})=\nabla\!\cdot\boldsymbol{\tau}$",
      r"$\partial_tE+\nabla\!\cdot((E+p)\mathbf{v})=\nabla\!\cdot(\boldsymbol{\tau}\mathbf{v})+\nabla\!\cdot(\kappa(T)\nabla T),\quad p=(\gamma-1)(E-\frac{1}{2}\rho|\mathbf{v}|^2),\quad T=p/(\rho R)$"]


def _fmt(x):
    if x == 0:
        return "0"
    ax = abs(x)
    if 1e-3 <= ax < 1e4:
        return "%.4g" % x
    e = int(np.floor(np.log10(ax))); m = x / 10 ** e
    return (r"10^{%d}" % e) if abs(m - 1) < 1e-9 else (r"%.3g\cdot10^{%d}" % (m, e))


def params_line(run, t_end):
    g = run.get("gamma", 5 / 3)
    gt = "5/3" if abs(g - 5 / 3) < 1e-6 else _fmt(g)
    k0, b = run.get("kappa0", 0.0), run.get("kappa_exponent", 3)
    kt = r"\kappa=0" if k0 == 0 else (r"\kappa=%s\,T^{%s}" % (_fmt(k0), _fmt(b)))
    return "$" + r",\ ".join([r"\gamma=%s" % gt, kt, r"\mu=%s" % _fmt(run.get("mu", 0.0)),
                              r"N=%d^{3}" % int(run.get("N", 0)), r"t\in[0,%.3g]" % t_end]) + "$"


def _items(lines):
    out = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("$") and s.endswith("$") and s.count("$") == 2:
            out += ["$" + p.strip() + "$" for p in s[1:-1].split(r",\quad ") if p.strip()]
        else:
            out.append(s)
    return out


def _rewrap(items, maxlen=150):
    lines, cur, n = [], [], 0
    for it in items:
        L = len(it) * 0.55 if it.startswith("$") else len(it)
        if cur and n + L > maxlen:
            lines.append(",   ".join(cur)); cur, n = [], 0
        cur.append(it); n += L + 3
    if cur:
        lines.append(",   ".join(cur))
    return lines


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _logticks(ax, axis="y"):
    lim = ax.get_ylim() if axis == "y" else ax.get_xlim()
    ticks = st.nice_log_ticks(max(lim[0], 1e-300), lim[1])
    if len(ticks) >= 2:
        (ax.set_yticks if axis == "y" else ax.set_xticks)(ticks)
        (ax.set_yticklabels if axis == "y" else ax.set_xticklabels)([st.fmt_tick(v) for v in ticks])
    (ax.yaxis if axis == "y" else ax.xaxis).set_minor_formatter(mticker.NullFormatter())


def slide(C, key, case_title, path, extra=()):
    W, H = st.LANDSCAPE
    with plt.rc_context({"mathtext.fontset": "stix", "font.family": "STIXGeneral"}):
        fig = plt.figure(figsize=(W, H))
        fig.text(0.03, 0.965, case_title + ": technical summary", fontsize=22, fontweight="bold", va="top")
        y = 0.89
        fig.text(0.03, y, "Governing equations (compressible Navier–Stokes with nonlinear heat conduction)", fontsize=13,
                 va="top", fontweight="bold"); y -= 0.045
        for ln in EQ:
            fig.text(0.03, y, ln, fontsize=12.5, va="top"); y -= 0.05
        fig.text(0.03, y, "Parameters: " + params_line(C.run, float(C.times[-1])), fontsize=12.5, va="top"); y -= 0.05
        fig.text(0.03, y, r"Units: lengths in $L$ (box side), time in $L/c_0$ ($c_0$ = reference sound speed = 1); "
                 "every field nondimensional", fontsize=12, va="top"); y -= 0.055
        fig.text(0.03, y, "Initial condition and symbols", fontsize=13, va="top", fontweight="bold"); y -= 0.04
        for ln in _rewrap(_items(C.v2_definitions(key)), maxlen=120):
            try:
                fig.text(0.03, y, ln, fontsize=8.6, va="top")
            except Exception:
                pass
            y -= 0.032
        y -= 0.015
        fig.text(0.03, y, "What the videos show", fontsize=13, va="top", fontweight="bold"); y -= 0.04
        for ln in extra:
            fig.text(0.03, y, ln, fontsize=10.5, va="top", wrap=True); y -= 0.036
        h = C.hist("ratio")
        if h is not None and np.isfinite(h[1]).any() and np.nanmax(h[1]) > 0:
            ax = fig.add_axes([0.70, 0.60, 0.27, 0.25])
            ok = np.isfinite(h[1]) & (h[1] > 0)
            ax.plot(h[0][ok], h[1][ok], color=st.PAST, lw=2.0)
            ax.set_yscale("log"); _logticks(ax)
            ax.set_xlabel(r"time $t\,c_0/L$", fontsize=12)
            ax.set_ylabel(r"$\lambda_{\mathrm{diff}}/\lambda_{\mathrm{ac}}$  (log scale)", fontsize=12)
            ax.set_title("Diffusion / acoustic stiffness ratio", fontsize=13, loc="left")
            ax.xaxis.set_major_locator(mticker.MaxNLocator(4)); _clean(ax)
        try:
            fig.savefig(path, dpi=st.DPI)
        except Exception as e:                                   # a definitions line mathtext cannot parse: drop it
            print("technical slide: mathtext error, retry without the definitions block:", e, flush=True)
            for txt in list(fig.texts):
                if txt.get_fontsize() == 8.6:
                    txt.remove()
            fig.savefig(path, dpi=st.DPI)
        plt.close(fig)
    return path


def tg_diagnostics(C, spectra, path):
    W, H = st.LANDSCAPE
    fig = plt.figure(figsize=(W, H))
    fig.text(0.03, 0.965, "Taylor–Green vortex: energy, enstrophy and spectra", fontsize=20, fontweight="bold", va="top")
    a1 = fig.add_axes([0.08, 0.53, 0.36, 0.32]); a2 = fig.add_axes([0.08, 0.10, 0.36, 0.32])
    for ax, key, lab, ttl in ((a1, "ekin_ratio", r"$E_{\mathrm{kin}}(t)/E_{\mathrm{kin}}(0)$", "Kinetic energy (normalized)"),
                              (a2, "enstrophy", r"$\Omega(t)/\Omega(0)$", "Enstrophy (normalized)")):
        h = C.hist(key)
        if h is not None and np.isfinite(h[1]).any():
            y = h[1] / (h[1][np.isfinite(h[1])][0] if key == "enstrophy" else 1.0)
            ax.plot(h[0], y, color=st.PAST, lw=2.4)
        ax.set_ylabel(lab); ax.set_title(ttl, loc="left", fontsize=15, fontweight="bold")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(5)); ax.yaxis.set_major_locator(mticker.MaxNLocator(4)); _clean(ax)
    a2.set_xlabel(r"time $t\,c_0/L$")
    a3 = fig.add_axes([0.56, 0.10, 0.40, 0.75])
    cm = plt.get_cmap("viridis")
    ts = sorted(spectra)
    for q, tt in enumerate(ts):
        k, E = spectra[tt]
        ok = (k >= 1) & (k <= C.N // 2) & (E > 0)       # complete spherical shells only
        a3.loglog(k[ok], E[ok], color=cm(q / max(len(ts) - 1, 1)), lw=2.2, label=r"$t\,c_0/L$ = %.2f" % tt)
    a3.set_xlabel(r"wavenumber $k$ (units of $2\pi/L$)  (log scale)")
    a3.set_ylabel(r"$E(k)$  (log scale)")
    a3.set_title("Kinetic-energy spectrum at six times", loc="left", fontsize=15, fontweight="bold")
    kt = [v for v in (1, 2, 5, 10, 20, 50) if v <= C.N // 2 * 1.75]
    a3.set_xticks(kt); a3.set_xticklabels([str(v) for v in kt]); a3.xaxis.set_minor_formatter(mticker.NullFormatter())
    a3.yaxis.set_major_locator(mticker.LogLocator(numticks=5)); a3.yaxis.set_minor_formatter(mticker.NullFormatter())
    emax = max(float(np.max(spectra[tt][1])) for tt in ts) if ts else 1.0
    a3.set_ylim(bottom=emax * 1e-14)
    a3.legend(fontsize=12, frameon=False); _clean(a3)
    st.save(fig, path)


def kh_diagnostics(C, path):
    W, H = st.LANDSCAPE
    fig = plt.figure(figsize=(W, H))
    fig.text(0.03, 0.965, "Kelvin–Helmholtz: shear-layer diagnostics", fontsize=20, fontweight="bold", va="top")
    ax = [fig.add_axes([0.07, 0.53, 0.38, 0.32]), fig.add_axes([0.57, 0.53, 0.38, 0.32]),
          fig.add_axes([0.07, 0.09, 0.38, 0.32]), fig.add_axes([0.57, 0.09, 0.38, 0.32])]
    for key, lab, col in (("theta", r"momentum thickness $\theta$", st.PAST), ("theta_T", r"thermal thickness $\theta_T$", "#D55E00")):
        h = C.hist(key)
        if h is not None:
            ax[0].plot(h[0], h[1], color=col, lw=2.4, label=lab)
    ax[0].set_ylabel("thickness / L"); ax[0].set_title("Shear-layer thickness", loc="left", fontsize=15, fontweight="bold")
    ax[0].legend(frameon=False, fontsize=12)
    h = C.hist("v_rms")
    if h is not None:
        ok = np.isfinite(h[1]) & (h[1] > 0)
        ax[1].plot(h[0][ok], 0.5 * h[1][ok] ** 2, color=st.PAST, lw=2.4)
        ax[1].set_yscale("log"); _logticks(ax[1])
    ax[1].set_ylabel(r"$\frac{1}{2}\langle v^2\rangle$  (log scale)")
    ax[1].set_title("Cross-stream kinetic energy (perturbation)", loc="left", fontsize=15, fontweight="bold")
    h = C.hist("enstrophy")
    if h is not None and np.isfinite(h[1]).any():
        ax[2].plot(h[0], h[1] / h[1][np.isfinite(h[1])][0], color=st.PAST, lw=2.4)
    ax[2].set_ylabel(r"$\Omega(t)/\Omega(0)$"); ax[2].set_title("Enstrophy (normalized)", loc="left", fontsize=15, fontweight="bold")
    for a in ax[:3]:
        a.set_xlabel(r"time $t\,c_0/L$"); a.xaxis.set_major_locator(mticker.MaxNLocator(5)); _clean(a)
    prof = C.profiles()
    cm = plt.get_cmap("viridis")
    ts = sorted(prof)
    for q, tt in enumerate(ts):
        df = prof[tt]
        if "y" in df.columns and "T_mean_xz" in df.columns:
            ax[3].plot(df["y"], df["T_mean_xz"], color=cm(q / max(len(ts) - 1, 1)), lw=2.2, label=r"$t\,c_0/L$ = %.2f" % tt)
    ax[3].set_xlabel("y/L"); ax[3].set_ylabel(r"$\langle T\rangle_{xz}$ (nondimensional)")
    ax[3].set_title("Temperature across the layers (x-z average)", loc="left", fontsize=15, fontweight="bold")
    ax[3].legend(frameon=False, fontsize=11); ax[3].xaxis.set_major_locator(mticker.MaxNLocator(5)); _clean(ax[3])
    st.save(fig, path)


def clouds_diagnostics(C, T, dense, disp, path):
    W, H = st.LANDSCAPE
    fig = plt.figure(figsize=(W, H))
    fig.text(0.03, 0.965, "Shock–cloud interaction: what happens to the clouds", fontsize=20, fontweight="bold", va="top")
    ax = [fig.add_axes([0.07, 0.53, 0.38, 0.32]), fig.add_axes([0.57, 0.53, 0.38, 0.32]),
          fig.add_axes([0.07, 0.09, 0.38, 0.32]), fig.add_axes([0.57, 0.09, 0.38, 0.32])]
    h = C.hist("M_cold")
    if h is not None:
        ax[0].plot(h[0], h[1], color="k", lw=2.6, label=r"cold gas, $T<0.6$")
    cols = ["#0072B2", "#009E73", "#D55E00"]
    for (L, v), col in zip(sorted(dense.items()), cols):
        ax[0].plot(T, v, color=col, lw=2.0, ls="--", label=r"dense gas, $\rho>%g$" % L)
    ax[0].set_ylabel("mass (nondimensional)")
    ax[0].set_title("Cold-gas mass and dense-gas mass", loc="left", fontsize=15, fontweight="bold")
    ax[0].legend(frameon=False, fontsize=11)
    tm = C.col("T_min_cloud"); tt = C.col("t")
    if tm is not None and tt is not None:
        ax[1].plot(tt, tm, color=st.PAST, lw=2.4)
    ax[1].set_ylabel(r"$\min_{\mathbf{x}}T$ (nondimensional)")
    ax[1].set_title("Coldest temperature (cloud cores)", loc="left", fontsize=15, fontweight="bold")
    for k, v in disp.items():
        ax[2].plot(T, v, lw=2.4, color=cols[k % 3], label="cloud %d" % (k + 1))
    ax[2].set_ylabel(r"$\Delta x/L$ of the cold-gas centroid")
    ax[2].set_title("Cloud displacement along the shock direction", loc="left", fontsize=15, fontweight="bold")
    ax[2].legend(frameon=False, fontsize=11)
    h = C.hist("x_s")
    if h is not None:
        ax[3].plot(h[0], h[1], color=st.PAST, lw=2.4)
    ax[3].set_ylabel(r"$x_s/L$")
    ax[3].set_title("Shock position (until it wraps around)", loc="left", fontsize=15, fontweight="bold")
    for a in ax:
        a.set_xlabel(r"time $t\,c_0/L$"); a.xaxis.set_major_locator(mticker.MaxNLocator(5)); _clean(a)
    st.save(fig, path)
