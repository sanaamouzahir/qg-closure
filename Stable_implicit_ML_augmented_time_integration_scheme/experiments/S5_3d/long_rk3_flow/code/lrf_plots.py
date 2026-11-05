"""lrf_plots.py -- the plots of the long RK3 flow runs (no jax; numpy + matplotlib; run on the GPU node by lrf.slurm).

    python -B lrf_plots.py --out OUT --plots PLOTS [--copy-to DIR]
Reads OUT/<case>/{meta.json, scalars.jsonl, frames/u_*.npy} (lrf.py).  Writes PNG only under PLOTS/<plain case name>/
(no text on the canvases beyond titles, axis labels, colour bars, legends) and the frame sequence under
PLOTS/<plain case name>/frames/; the caption .txt of every figure and checks.json go to PLOTS/<plain case name>_captions/
(PNG-only figure folders).  checks.json (Parseval: sum_k E(k) = the kinetic energy scalar at the same
step; mass / total-energy drift).  --copy-to: the small figures (not the frame sequence) + captions + checks + the
scalar series + meta are copied there.  Temperature from ml3d.fields3d.Fields with the case's own gamma, R (meta).
Plot rules: imshow interpolation 'gaussian', equal aspect, origin lower, extent = the unit box, PNG only.
Every figure is its own try / except: a failure is written to errors.txt and the next figure is made."""
import argparse
import json
import os
import shutil
import sys
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
for _d in (CODE, SI):
    if _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import lrf_ops as O  # noqa: E402
from ml3d.fields3d import Fields  # noqa: E402

CASES = (("KHr_64", "Kelvin-Helmholtz", "kelvin_helmholtz"), ("TGVL_64", "Taylor-Green", "taylor_green"))
N_SAMPLES = 8
CMAP = "seismic"
DPI = 130
ERR = []


def load_case(out, case):
    cdir = os.path.join(out, case)
    mp = os.path.join(cdir, "meta.json")
    if not os.path.exists(mp):
        return None
    with open(mp, encoding="utf-8") as fh:
        meta = json.load(fh)
    rows = []
    sp = os.path.join(cdir, "scalars.jsonl")
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    fd = os.path.join(cdir, "frames")
    ks = sorted(int(f[2:9]) for f in os.listdir(fd) if f.startswith("u_") and f.endswith(".npy") and len(f) == 13) \
        if os.path.isdir(fd) else []
    return dict(cdir=cdir, meta=meta, rows=rows, ks=ks)


def frame(C, k):
    return np.load(os.path.join(C["cdir"], "frames", "u_%07d.npy" % k))


def t_of(C, k):
    m = C["meta"]
    return m["t0"] + k * m["dt"]


def fields_of(C):
    g = C["meta"]["gas"]
    return Fields.from_constants(g["gamma"], g["R"], None, C["meta"]["dx"])


def plane(a, axis, idx):
    """2-D slice of a (N, N, N) array, oriented [horizontal, vertical] for imshow of its transpose"""
    return np.take(a, idx, axis=axis)


def quantities(C, u):
    F = fields_of(C)
    wx, wy, wz = O.vorticity(u, C["meta"]["dx"], np)
    return dict(rho=u[0], T=np.asarray(F.temperature(u)), wmag=np.sqrt(wx * wx + wy * wy + wz * wz), wz=wz)


QWORDS = {
    "T": (r"temperature $T = (\gamma - 1)(E - \rho|\mathbf{u}|^2/2)/(\rho R)$", "temperature T"),
    "rho": (r"density $\rho$", "density rho"),
    "wmag": (r"vorticity magnitude $|\omega|$, $\omega = \nabla\times\mathbf{u}$",
             "vorticity magnitude |omega|, omega = curl u (4th-order central differences of u = momentum / rho)"),
    "wz": (r"vorticity $\omega_z = \partial_x v - \partial_y u$", "vorticity component omega_z = dv/dx - du/dy"),
}
PLANES = {  # (axis, index, words, horizontal label, vertical label)
    "z_mid": (2, None, "z = 1/2", "x", "y"),
    "y_quarter": (1, None, "y = 1/4", "x", "z"),
}


def plane_index(C, key):
    N = C["meta"]["N"]
    return N // 2 if key == "z_mid" else N // 4


def plane_words(C, key):
    N = C["meta"]["N"]
    i = plane_index(C, key)
    ax = "z" if key == "z_mid" else "y"
    return "%s = %.4f (cell index %d of %d, cell centre)" % (ax, (i + 0.5) / N, i, N)


def capdir(pdir):
    """captions / checks live beside the PNG folder: <plain>_captions/ (figure folders stay PNG-only)"""
    d = pdir.rstrip("/") + "_captions"
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, path, caption):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    with open(os.path.join(capdir(os.path.dirname(path)), os.path.basename(path)[:-4] + ".txt"), "w",
              encoding="utf-8") as fh:
        fh.write(caption.strip() + "\n")


def lim(q, arrs):
    lo = min(float(np.min(a)) for a in arrs)
    hi = max(float(np.max(a)) for a in arrs)
    if q == "wz":
        m = max(abs(lo), abs(hi))
        return -m, m
    if q == "wmag":
        return 0.0, hi
    return lo, hi


def fig_slices(C, title, plain, pdir, samples, q, pkey):
    axis, _, _, hl, vl = PLANES[pkey]
    idx = plane_index(C, pkey)
    sl = [(k, plane(quantities(C, frame(C, k))[q], axis, idx)) for k in samples]
    vmin, vmax = lim(q, [s for _, s in sl])
    ncol = 4
    nrow = int(np.ceil(len(sl) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol + 1.0, 3.2 * nrow + 0.6), squeeze=False,
                            constrained_layout=True)
    im = None
    for i, ax in enumerate(axs.ravel()):
        if i >= len(sl):
            ax.axis("off")
            continue
        k, s = sl[i]
        im = ax.imshow(s.T, origin="lower", extent=(0, 1, 0, 1), interpolation="gaussian", cmap=CMAP,
                       vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(r"$t = %.3f$" % t_of(C, k))
        ax.set_xlabel(r"$%s$" % hl)
        ax.set_ylabel(r"$%s$" % vl)
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.suptitle("%s $64^3$: %s, plane $%s$" % (title, QWORDS[q][0], PLANES[pkey][2]))
    m = C["meta"]
    cap = ("%s 64^3, RK3 at dt = h_RK3/4 = %.6g (float64). %s on the plane %s, at %d times between t = %.4f and "
           "t = %.4f (panel titles). One colour scale for all panels (seismic, %s). Raw units. Array axes (x, y, z); "
           "the box is the unit cube, periodic. Each panel is one saved state (no averaging)."
           % (title, m["dt"], QWORDS[q][1], plane_words(C, pkey), len(sl), t_of(C, samples[0]), t_of(C, samples[-1]),
              "symmetric about 0" if q == "wz" else "from %.4g to %.4g" % (vmin, vmax)))
    save(fig, os.path.join(pdir, "%s_%s_%s_slices.png" % (plain, q, pkey)), cap)


def fig_scalars(C, title, plain, pdir):
    rows = C["rows"]
    t = np.array([r["t"] for r in rows])
    g = lambda n: np.array([r[n] for r in rows])  # noqa: E731
    ke = g("kinetic_energy")
    fx = [e for e in C["meta"].get("frame_extras", []) if "diffusion_number" in e]
    fig, axs = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
    a = axs.ravel()
    a[0].plot(t, ke)
    a[0].set_title(r"kinetic energy $E_k = \int \rho|\mathbf{u}|^2/2\,dV$")
    a[1].plot(t, -np.gradient(ke, t))
    a[1].set_title(r"$-dE_k/dt$")
    a[2].plot(t, g("enstrophy"))
    a[2].set_title(r"enstrophy $\int |\omega|^2/2\,dV$")
    a[3].plot(t, g("max_speed"))
    a[3].set_title(r"$\max|\mathbf{u}|$")
    a[4].plot(t, g("T_min"), label=r"$\min T$")
    a[4].plot(t, g("T_max"), label=r"$\max T$")
    a[4].legend()
    a[4].set_title(r"temperature range")
    a[5].plot(t, g("acfl_wave"))
    a[5].set_title(r"acoustic CFL $\Delta t\,\max(|\mathbf{u}| + c)/\Delta x$")
    if fx:
        a[6].plot([e["t"] for e in fx], [e["diffusion_number"] for e in fx])
    a[6].set_title(r"diffusion number $\Delta t\,\max\kappa\,\sum_d 4/\Delta x_d^2$")
    m0, e0 = rows[0]["mass"], rows[0]["total_energy"]
    dm = np.abs(g("mass") / m0 - 1.0)
    de = np.abs(g("total_energy") / e0 - 1.0)
    a[7].semilogy(t, np.maximum(dm, 1e-17), label=r"mass $|M/M_0 - 1|$")
    a[7].semilogy(t, np.maximum(de, 1e-17), label=r"total energy $|\mathcal{E}/\mathcal{E}_0 - 1|$")
    a[7].legend()
    a[7].set_title(r"conservation drift")
    for ax in a:
        ax.set_xlabel(r"$t$")
    fig.suptitle(r"%s $64^3$, RK3 at $\Delta t = h_{RK3}/4$: scalar time series" % title)
    m = C["meta"]
    cap = ("%s 64^3, RK3 at dt = h_RK3/4 = %.6g, t from %.4f to %.4f, one row every %d steps (%d rows). Panels: kinetic "
           "energy (domain volume 1); its decay rate -dE_k/dt (numpy.gradient of the series); enstrophy from the "
           "velocity curl (4th-order central differences); maximum speed; minimum and maximum cell temperature; the "
           "acoustic CFL number dt max(|u| + c)/dx; the diffusion number dt max(kappa(T)/(rho c_v)) sum_d 4/dx_d^2 "
           "(at the saved states; RK3's real-axis stability limit is about 2.5); the relative drift of total mass and "
           "total energy (conserved by the periodic finite-volume scheme up to roundoff; floored at 1e-17 for the log "
           "axis)." % (title, m["dt"], t[0], t[-1], m["scalar_every"], len(rows)))
    if "TGV" in C["meta"]["case"]:
        cap += " Taylor-Green time unit: t* = t k V0 = 2 pi 0.35 t = 2.199 t."
    save(fig, os.path.join(pdir, "%s_scalars.png" % plain), cap)


def fig_spectra(C, title, plain, pdir, samples, checks):
    rowk = {r["step"]: r for r in C["rows"]}
    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    cols = plt.get_cmap("viridis")(np.linspace(0, 1, len(samples)))
    par = []
    for col, k in zip(cols, samples):
        u = frame(C, k)
        kk, E = O.ke_spectrum(u)
        ax.loglog(kk[1:], np.maximum(E[1:], 1e-30), color=col, label=r"$t = %.3f$" % t_of(C, k))
        r = rowk.get(k)
        if r is not None:
            par.append(dict(step=k, sum_E=float(np.sum(E)), kinetic_energy=r["kinetic_energy"],
                            rel_diff=float(abs(np.sum(E) / r["kinetic_energy"] - 1.0))))
    ax.set_xlabel(r"shell wavenumber $k$ (box units; physical $2\pi k$)")
    ax.set_ylabel(r"$E(k)$")
    ax.legend(fontsize=8)
    ax.set_title(r"%s $64^3$: kinetic-energy spectrum of $\sqrt{\rho}\,\mathbf{u}$" % title)
    checks["parseval"] = par
    cap = ("%s 64^3: shell-summed spectrum E(k) = sum over |k| in [k - 1/2, k + 1/2) of |q_hat|^2/2, q = sqrt(rho) u, "
           "q_hat = FFT(q)/N^3, at %d saved states (legend). sum_k E(k) equals the kinetic energy scalar at the same "
           "step (checks.json 'parseval'). k = 0 (mean flow) omitted from the log axes; the grid's Nyquist shell is "
           "k = 32, shells above 32 are the cube's corners." % (title, len(samples)))
    save(fig, os.path.join(pdir, "%s_spectra.png" % plain), cap)


def frame_sequence(C, title, plain, pdir, every=1):
    ks = C["ks"][::every]
    probe = ks[::max(1, len(ks) // 40)]
    idx = plane_index(C, "z_mid")
    Ts, Ws = [], []
    for k in probe:
        q = quantities(C, frame(C, k))
        Ts.append(plane(q["T"], 2, idx))
        Ws.append(plane(q["wmag"], 2, idx))
    tl, th = lim("T", Ts)
    _, wh = lim("wmag", Ws)
    d = os.path.join(pdir, "frames")
    os.makedirs(d, exist_ok=True)
    for i, k in enumerate(ks):
        p = os.path.join(d, "%s_frame_%04d.png" % (plain, i))
        if os.path.exists(p):
            continue
        q = quantities(C, frame(C, k))
        fig, axs = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
        for ax, a_, lo, hi, w in ((axs[0], q["T"], tl, th, r"$T$"), (axs[1], q["wmag"], 0.0, wh,
                                                                        r"$|\omega|$")):
            im = ax.imshow(plane(a_, 2, idx).T, origin="lower", extent=(0, 1, 0, 1), interpolation="gaussian",
                           cmap=CMAP, vmin=lo, vmax=hi, aspect="equal")
            fig.colorbar(im, ax=ax, shrink=0.85)
            ax.set_title(w)
            ax.set_xlabel(r"$x$")
            ax.set_ylabel(r"$y$")
        fig.suptitle(r"%s $64^3$, plane $z = 1/2$, $t = %.3f$" % (title, t_of(C, k)))
        fig.savefig(p, dpi=100)
        plt.close(fig)
    with open(os.path.join(capdir(pdir), "frames_CAPTION.txt"), "w", encoding="utf-8") as fh:
        fh.write("%s 64^3 frame sequence: temperature T (left) and vorticity magnitude |omega| (right) on the plane %s, "
                 "one PNG per saved state (%d frames, every %d steps of h_RK3/4 = %.4g in t). Fixed colour scales over "
                 "the whole sequence: T from %.4g to %.4g, |omega| from 0 to %.4g (taken from %d probe frames; values "
                 "beyond are clipped). Raw units.\n" % (title, plane_words(C, "z_mid"), len(ks),
                                                        every * C["meta"]["frame_every"],
                                                        every * C["meta"]["frame_dt"], tl, th, wh, len(probe)))


def guarded(what, fn, *a):
    try:
        fn(*a)
        print("== plot ok: %s" % what, flush=True)
    except Exception:                                            # noqa: BLE001
        ERR.append("%s\n%s" % (what, traceback.format_exc()))
        print("== plot FAILED: %s\n%s" % (what, traceback.format_exc()), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--plots", required=True)
    p.add_argument("--copy-to", default=None)
    p.add_argument("--no-frames", action="store_true")
    a = p.parse_args(argv)
    os.makedirs(a.plots, exist_ok=True)
    for case, title, plain in CASES:
        C = load_case(a.out, case)
        if C is None or len(C["ks"]) < 2 or len(C["rows"]) < 2:
            print("== %s: no run data (meta / frames / scalars missing): skipped" % case, flush=True)
            continue
        pdir = os.path.join(a.plots, plain)
        os.makedirs(pdir, exist_ok=True)
        ks = C["ks"]
        samples = sorted(set(ks[int(round(i))] for i in np.linspace(0, len(ks) - 1, N_SAMPLES)))
        checks = dict(case=case, frames=len(ks), last_step=ks[-1], last_t=t_of(C, ks[-1]),
                      done=os.path.exists(os.path.join(C["cdir"], "DONE.json")),
                      failed=os.path.exists(os.path.join(C["cdir"], "FAILED.json")),
                      identity=C["meta"].get("identity"),
                      orientation_u_profile_std=C["meta"].get("orientation_u_profile_std"))
        rows = [r for r in C["rows"] if all(isinstance(r.get(n), (int, float)) and np.isfinite(r[n])
                                            for n in O.SCALAR_NAMES)]     # the guard's bad row excluded
        C["rows"] = rows
        checks["max_rel_mass_drift"] = max(abs(r["mass"] / rows[0]["mass"] - 1.0) for r in rows)
        checks["max_rel_total_energy_drift"] = max(abs(r["total_energy"] / rows[0]["total_energy"] - 1.0) for r in rows)
        guarded("%s scalars" % case, fig_scalars, C, title, plain, pdir)
        for q in ("T", "rho", "wmag", "wz"):
            guarded("%s %s z_mid" % (case, q), fig_slices, C, title, plain, pdir, samples, q, "z_mid")
        for q in ("wmag", "T"):
            guarded("%s %s y_quarter" % (case, q), fig_slices, C, title, plain, pdir, samples, q, "y_quarter")
        guarded("%s spectra" % case, fig_spectra, C, title, plain, pdir, samples, checks)
        with open(os.path.join(capdir(pdir), "checks.json"), "w", encoding="utf-8") as fh:
            json.dump(checks, fh, indent=1, default=str)
        if not a.no_frames:
            guarded("%s frame sequence" % case, frame_sequence, C, title, plain, pdir)
        if a.copy_to:
            dst = os.path.join(a.copy_to, plain)
            dcap = dst + "_captions"
            os.makedirs(dst, exist_ok=True)
            os.makedirs(dcap, exist_ok=True)
            for f in os.listdir(pdir):
                if f.endswith(".png"):
                    shutil.copy2(os.path.join(pdir, f), os.path.join(dst, f))
            for f in os.listdir(capdir(pdir)):
                shutil.copy2(os.path.join(capdir(pdir), f), os.path.join(dcap, f))
            for f in ("meta.json", "scalars.jsonl", "DONE.json", "FAILED.json"):
                s = os.path.join(C["cdir"], f)
                if os.path.exists(s):
                    shutil.copy2(s, os.path.join(dcap, "run_" + f))
    with open(os.path.join(a.plots, "errors.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(ERR) if ERR else "no plot errors\n")
    if a.copy_to:
        shutil.copy2(os.path.join(a.plots, "errors.txt"), os.path.join(a.copy_to, "errors.txt"))
    with open(os.path.join(a.plots, "PLOTS_DONE.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(errors=len(ERR)), fh)
    return 1 if ERR else 0


if __name__ == "__main__":
    sys.exit(main())
