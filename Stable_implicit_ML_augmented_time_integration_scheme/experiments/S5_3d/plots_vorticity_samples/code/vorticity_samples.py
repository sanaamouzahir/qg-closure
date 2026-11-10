"""One sample figure per 3-D case: the three mid-plane slices of omega_z (as in the combined_wz video frames) beside a
3-D view of the unit cube with the three slice planes drawn in place, plus equations, case parameters and numerics.

Field convention (same as the video frame renderer): u = (rho u)/rho from the conserved state [rho, rho u, rho v, rho w, E]
(array axes x, y, z), omega_z = dv/dx - du/dy by 4th-order periodic central differences, mid-planes at cell index 32 of 64
(cell centre 0.5078), seismic colour map symmetric about 0, imshow interpolation 'gaussian', origin lower, aspect equal.

    python vorticity_samples.py FIELD_DIR OUT_DIR

FIELD_DIR holds the final-field .npz files (keys u, t) of the runs listed in RUNS; their sha256 is checked against the
run records.  All numbers on the canvas (dt, h_RK3, dt/h_RK3, max acoustic CFL, t) are copied from the run records.
"""
import hashlib
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors, cm, ticker  # noqa: E402

N_GRID = 64
IDX = 32
XC = (IDX + 0.5) / N_GRID

NS = (r"$\partial_t\rho+\nabla\cdot(\rho\mathbf{u})=0,\quad "
      r"\partial_t(\rho\mathbf{u})+\nabla\cdot(\rho\mathbf{u}\otimes\mathbf{u}+p\mathbf{I}-\tau)=0,\quad "
      r"\partial_t E+\nabla\cdot[(E+p)\mathbf{u}-\tau\cdot\mathbf{u}-\lambda(T)\nabla T]=%s,\quad p=\rho RT$")

TGV_IC = [r"$u(0,\mathbf{x})=V_0\sin 2\pi x\,\cos 2\pi y\,\cos 2\pi z,\quad v(0,\mathbf{x})=-V_0\cos 2\pi x\,\sin 2\pi y\,"
          r"\cos 2\pi z,\quad w(0,\mathbf{x})=0,\quad V_0=0.35$",
          r"$T(0,\mathbf{x})=1+\frac{1}{2}\cos 2\pi x\,\cos 2\pi y\,\cos 2\pi z,\quad p(0,\mathbf{x})=0.6+\frac{V_0^2}{16}"
          r"(\cos 4\pi x+\cos 4\pi y)(\cos 4\pi z+2),\quad \rho=p/(RT)$"]

RUNS = [
    dict(name="Kelvin-Helmholtz", file="KHr_64__W2000__N00020__fc096141c3.npz",
         sha="b8306ea934330fd638bf959f6776665ea3d9fe678ad30887bf034c53ba1f2a92",
         rhs="0", lam=r"\lambda(T)=3\times10^{-3}\,T^3",
         ic=[r"$u(0,\mathbf{x})=s(y)-\frac{1}{2},\quad v(0,\mathbf{x})=10^{-2}\sin 4\pi x\,(1+\frac{1}{4}\cos 2\pi z)\,"
             r"[e^{-(y-1/4)^2/2\sigma^2}+e^{-(y-3/4)^2/2\sigma^2}],\quad w(0,\mathbf{x})=0,\quad \sigma=0.05$",
             r"$T(0,\mathbf{x})=1+3\,s(y),\quad p(0,\mathbf{x})=0.6,\quad s(y)=\frac{1}{2}[\tanh\frac{y-1/4}{0.03}"
             r"-\tanh\frac{y-3/4}{0.03}],\quad \rho=p/(RT)$"],
         t0=1.6187622828852974, N=20, nsteps=17, dt=0.03834593551573516, h=0.0003834593551573516, M=100.0,
         acfl=5.10705584463548, t=2.3856809932000007, regime="high"),
    dict(name="Taylor-Green", file="TGVL_64__W2000__N00020__a3414b4f44.npz",
         sha="a86d39afbb343a4c368ade04022f6527150917ea67af0a4c5fe43f88499a4d40",
         rhs="0", lam=r"\lambda(T)=0.05\,T^3", ic=TGV_IC,
         t0=1.2195872238256145, N=20, nsteps=17, dt=0.040801502738578, h=0.00040801502738578, M=100.0,
         acfl=3.555483621554159, t=2.035617278597174, regime="high"),
    dict(name="Conduction-dominated Taylor-Green", file="TGC_64__W29130__N00474__068263810e.npz",
         sha="86ce0d23ac8e9e1daa1d028944c1ea467c08fe6cfd1b3254aa714e89d88a1e0f",
         rhs="0", lam=r"\lambda(T)=1.242\,T^3", ic=TGV_IC,
         t0=1.2013446369570862, N=474, nsteps=471, dt=0.0017215750070287428, h=2.8013269939293653e-05,
         M=61.45569620253165, acfl=0.15919378970840148, t=2.017371190288712, regime="low"),
    dict(name="Strong heater with variable density", file="SHV_64__W56129__N00011__700f21e54b.npz",
         sha="9902acec12ab99e0874a31b2996d7083b0bc3fa73cc091840372793f14791366",
         rhs="Q(\\mathbf{x})", lam=r"\lambda(T)=0.216\,T^3",
         ic=[r"$Q(\mathbf{x})=8.36\,e^{-|\mathbf{x}-\mathbf{x}_c|^2/0.005},\quad \mathbf{x}_c=(\frac{1}{2},\frac{1}{2},"
             r"\frac{1}{2})$",
             r"$\mathbf{u}(0,\mathbf{x})=0,\quad p(0,\mathbf{x})=0.6,\quad T(0,\mathbf{x})=1+\frac{3}{2}[1-\tanh(128\,"
             r"(r-0.08))],\quad r=|\mathbf{x}-\mathbf{x}_c|,\quad \rho=p/(RT)$"],
         t0=3.2349730008473286e-05, N=11, nsteps=8, dt=0.003438935597813631, h=6.739527085098602e-07,
         M=5102.636363636364, acfl=0.36565552692584197, t=0.037860641305958405, regime="low"),
]


def sci(x, nd=3):
    m, e = ("%.*e" % (nd, x)).split("e")
    return r"%s\times10^{%d}" % (m, int(e))


def num(x, nd=4):
    """A canvas number with nd significant digits (mathtext): 0 -> "0"; 1e-3 <= |x| < 10^nd -> plain "%.<nd>g";
    otherwise m x 10^e with nd significant digits.  Never python's raw e-notation and never digits lost to fixed
    decimals (10 Nov: the hot-bump movie frames printed t = 2.423e-06)."""
    x = float(x)
    if x == 0:
        return "0"
    s = "%.*g" % (nd, x)
    if 1e-3 <= abs(x) and "e" not in s:   # %g is fixed-point below 10^nd (after rounding: 999.96 -> '1e+03')
        return s
    return sci(x, nd - 1)


def d4(f, ax, dx):
    return (-np.roll(f, -2, ax) + 8 * np.roll(f, -1, ax) - 8 * np.roll(f, 1, ax) + np.roll(f, 2, ax)) / (12 * dx)


def omega_z(U):
    rho = U[0]
    u, v = U[1] / rho, U[2] / rho
    dx = 1.0 / N_GRID
    return d4(v, 0, dx) - d4(u, 1, dx)


GAMMA, R_GAS = 5.0 / 3.0, 0.6        # every case on the canvas (gamma = 5/3, R = 0.6); the movie drivers assert meta["gas"]


def temperature(U, g=GAMMA, R=R_GAS):
    """T = (gamma - 1)(E - ke) / (rho R), the cell-centre temperature (= ml3d.Fields.temperature without the clamp)"""
    rho = U[0]
    ke = 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho
    return (g - 1.0) * (U[4] - ke) / (rho * R)


def wave_speed_max(U, g=GAMMA):
    """max over cells of |u| + c, c = sqrt(gamma p / rho): the formula of nn12_job/code/nnj.py acfl (case.smax =
    e31_run make_smax) and of lrf's max_wave_speed; a frame's acoustic CFL = wave_speed_max(U) * dt / min(dx)"""
    rho = U[0]
    v2 = (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / (rho * rho)
    p = (g - 1.0) * (U[4] - 0.5 * rho * v2)
    return float(np.max(np.sqrt(np.maximum(g * p / rho, 0.0)) + np.sqrt(v2)))


def acoustic_cfl(U, dt, dx=1.0 / N_GRID):
    return wave_speed_max(U) * float(dt) / float(dx)


FIELDS = {"wz": dict(fn=lambda U: omega_z(U), label=r"$\omega_z$", tag="vorticity", symmetric=True),
          "T": dict(fn=lambda U: temperature(U), label=r"$T$", tag="temperature", symmetric=False)}


def views(U, field="wz"):
    """(mids, faces) of one field: mids = the three mid-planes (f[IDX,:,:], f[:,IDX,:], f[:,:,IDX]); faces = the three
    cube faces seen in the 3-D view (elev 24, azim -58: x = 1, y = 0, z = 1), cells (f[-1,:,:], f[:,0,:], f[:,:,-1])"""
    f = FIELDS[field]["fn"](U)
    return ((f[IDX, :, :].copy(), f[:, IDX, :].copy(), f[:, :, IDX].copy()),
            (f[-1, :, :].copy(), f[:, 0, :].copy(), f[:, :, -1].copy()))


def mid_slices(U):
    """omega_z on the three mid-planes, array order: (wz[IDX,:,:], wz[:,IDX,:], wz[:,:,IDX])."""
    return views(U, "wz")[0]


def scale_of(arrays, field):
    """colour range over displayed arrays: vorticity symmetric (-vmax, vmax), vmax = max |f|; temperature (min, max)"""
    if FIELDS[field]["symmetric"]:
        v = float(max(np.abs(a).max() for a in arrays))
        return -v, v
    return float(min(a.min() for a in arrays)), float(max(a.max() for a in arrays))


CFL_MODES = ("run", "ref", "both")      # plus "none": no CFL box (render_slices)


def cfl_line(run):
    """(text, value that sets the box colour) of the CFL box.  Without run["cfl_mode"]: run["acfl"] under
    run["cfl_label"] (default "max acoustic CFL"), as before.  With cfl_mode (the movies; Sanaa decides which):
      'run'  the frame's CFL at the run's own step: run["smax"] * run["dt"] / dx;
      'ref'  the frame's CFL at a named reference step run["ref_dt"] (e.g. a scheme rung's dt, named run["ref_name"]):
             run["smax"] * ref_dt / dx, smax = max(|u| + c) of THAT frame's state;
      'both' both numbers; the colour follows the reference one."""
    mode = run.get("cfl_mode")
    if mode is None:
        a = float(run["acfl"])
        return r"%s $=\ %s$  (%s 1)" % (run.get("cfl_label", "max acoustic CFL"), num(a, 3), ">" if a > 1 else "<"), a
    assert mode in CFL_MODES, mode
    dx = 1.0 / N_GRID
    a_run = float(run["smax"]) * float(run["dt"]) / dx
    if mode == "run":
        return r"acoustic CFL $=\ %s$  (%s 1)" % (num(a_run, 3), ">" if a_run > 1 else "<"), a_run
    a_ref = float(run["smax"]) * float(run["ref_dt"]) / dx
    ref = r"acoustic CFL at $\Delta t_{ref}=%s$ (%s) $=\ %s$  (%s 1)" % (sci(run["ref_dt"]), run["ref_name"],
                                                                       num(a_ref, 3), ">" if a_ref > 1 else "<")
    if mode == "ref":
        return ref, a_ref
    return r"acoustic CFL $=\ %s$ (run $\Delta t$);   %s" % (num(a_run, 3), ref), a_ref


def render(run, U, t_file, out, field="wz"):
    assert abs(t_file - run["t"]) < 1e-12, (t_file, run["t"])
    mids, faces = views(U, field)
    return render_slices(run, *mids, out, faces=faces, field=field)


def render_slices(run, s_x, s_y, s_z, out, vmax=None, faces=None, field="wz", lim=None):
    """Draw the approved layout: the three mid-plane slices (imshow, interpolation 'gaussian') and the plain 3-D box (its
    three visible faces x = 1, y = 0, z = 1 coloured by the field; no cut-away planes; faces None: the box edges only).
    Colour range: lim = (lo, hi), or for vorticity vmax (symmetric); None: this frame's own range (the stills).
    The CFL box reads run["acfl"] under run["cfl_label"] (default "max acoustic CFL": the HERMES sample stills, whose
    number is the max over the run; the movies pass "acoustic CFL" with the frame's own value)."""
    sx = s_x.T     # x = 1/2: horizontal y, vertical z
    sy = s_y.T     # y = 1/2: horizontal x, vertical z
    sz = s_z.T     # z = 1/2: horizontal x, vertical y
    if lim is None:
        lim = (-vmax, vmax) if vmax is not None else scale_of((sx, sy, sz), field)
    norm = colors.Normalize(*lim)
    cmap = plt.get_cmap("seismic")

    fig = plt.figure(figsize=(30, 12), dpi=100)
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.975, run["name"], ha="center", va="top", fontsize=22)
    fig.text(0.5, 0.925, NS % run["rhs"], ha="center", va="top", fontsize=15)
    fig.text(0.5, 0.885, r"$%s,\quad \gamma=5/3,\quad R=0.6,\quad \mu=10^{-6},\quad \tau=\mu[\nabla\mathbf{u}+"
             r"\nabla\mathbf{u}^{T}-\frac{2}{3}(\nabla\cdot\mathbf{u})\mathbf{I}]$" % run["lam"],
             ha="center", va="top", fontsize=15)
    fig.text(0.5, 0.835, run["ic"][0], ha="center", va="top", fontsize=15)
    fig.text(0.5, 0.795, run["ic"][1], ha="center", va="top", fontsize=15)

    W0, PW, GAP, B = 0.03, 0.205, 0.022, 0.155
    box = run.get("box", True)
    if not box:          # no 3-D panel (Sanaa 10 Nov, heaters / hot bump): the same panel sizes (no stretching),
        W0 = 0.5 - (3 * PW + 2 * GAP + 0.018 + 0.03) / 2 + 0.015   # the slices + colorbar block centred on the canvas
    PH = PW * 30 / 12
    titles = [(sx, r"$x=1/2$", r"$y$", r"$z$"), (sy, r"$y=1/2$", r"$x$", r"$z$"), (sz, r"$z=1/2$", r"$x$", r"$y$")]
    for i, (img, tt, xl, yl) in enumerate(titles):
        ax = fig.add_axes([W0 + i * (PW + GAP), B, PW, PH])
        ax.imshow(img, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, norm=norm, interpolation="gaussian",
                  aspect="equal")
        ax.set_title(tt, fontsize=17)
        ax.set_xlabel(xl, fontsize=15)
        ax.set_ylabel(yl, fontsize=15)
        ax.tick_params(labelsize=12)
    fig.text(W0 + 1.5 * PW + GAP, B + PH + 0.045, r"$t=%s$" % num(run["t"]), ha="center", va="bottom", fontsize=18)
    cax = fig.add_axes([W0 + 3 * PW + 2 * GAP + 0.008, B + 0.04 * PH, 0.010, 0.92 * PH])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.formatter = ticker.ScalarFormatter(useMathText=True)   # colorbar offset as x10^e, not raw "1e-5" (hot bump)
    cb.update_ticks()
    cb.set_label(FIELDS[field]["label"], fontsize=18)
    cb.ax.tick_params(labelsize=12)

    if box:
        # the plain 3-D box: its three visible faces (x = 1, y = 0, z = 1), coloured by the boundary cells
        ax3 = fig.add_axes([W0 + 3 * PW + 2 * GAP + 0.045, B - 0.03, 0.235, PH + 0.06], projection="3d")
        e = np.linspace(0, 1, N_GRID + 1)
        kw = dict(rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
        if faces is not None:
            for axis, val, img in ((0, 1.0, faces[0]), (1, 0.0, faces[1]), (2, 1.0, faces[2])):
                A, Bm = np.meshgrid(e, e, indexing="ij")
                xyz = [None, None, None]
                xyz[axis] = np.full_like(A, val)
                rest = [k for k in range(3) if k != axis]
                xyz[rest[0]], xyz[rest[1]] = A, Bm
                ax3.plot_surface(*xyz, facecolors=cmap(norm(img)), **kw)
        for a in (0, 1):
            for b in (0, 1):
                ax3.plot([0, 1], [a, a], [b, b], "k-", lw=1)
                ax3.plot([a, a], [0, 1], [b, b], "k-", lw=1)
                ax3.plot([a, a], [b, b], [0, 1], "k-", lw=1)
        ax3.set_xlim(0, 1); ax3.set_ylim(0, 1); ax3.set_zlim(0, 1)
        ax3.set_box_aspect((1, 1, 1))
        ax3.view_init(elev=24, azim=-58)
        ax3.set_xlabel(r"$x$", fontsize=15); ax3.set_ylabel(r"$y$", fontsize=15); ax3.set_zlabel(r"$z$", fontsize=15)
        ax3.set_xticks([0, 0.5, 1]); ax3.set_yticks([0, 0.5, 1]); ax3.set_zticks([0, 0.5, 1])
        ax3.tick_params(labelsize=11)

    line = (r"periodic cube $[0,1]^3$,  $64^3$ cells,  linear upwind-5 finite volumes;   %s   " % run.get("method", "HERMES (plain Picard)") +
           r"$N=%d$ steps,  $\Delta t=%s$,  $\Delta t/h_{RK3}=%s$  ($h_{RK3}=%s$);   run from $t_0=%s$, shown at "
           r"$t=%s$" % (run["N"], sci(run["dt"]), num(run["M"]), sci(run["h"]), num(run["t0"]), num(run["t"])))
    fig.text(0.5, 0.08, line, ha="center", va="center", fontsize=15)
    if run.get("cfl_mode") != "none":          # 'none' (Sanaa, final movies 10 Nov): no CFL anywhere on the canvas
        cfl_text, shown = cfl_line(run)
        above = shown > 1
        fig.text(0.5, 0.035, cfl_text,
                 ha="center", va="center", fontsize=19, weight="bold", color="#b00000" if above else "#0030a0",
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#b00000" if above else "#0030a0", lw=1.5))
    fig.savefig(out, dpi=100, facecolor="white")
    plt.close(fig)
    return lim[1]


HEATER_IC2 = (r"$\mathbf{u}(0,\mathbf{x})=0,\quad \rho(0,\mathbf{x})=1,\quad p(0,\mathbf{x})=0.6\,[10^{-3}+0.999\,"
              r"\frac{1}{2}(1-\tanh(128\,(r-0.08)))],\quad r=|\mathbf{x}-\mathbf{x}_c|,\quad T=p/(\rho R)$")


# LATEST states (Sanaa 8 Nov: show the flow as late as possible, from the long RK3 runs made for the videos).  The
# latest stored states of the five long-run cases are the last frames of the long SSP-RK3 runs (dt = h_RK3/4, stock flux; jobs 27934483 / 28003881,
# run_lrf/<case>/frames/u_<step>.npy, raw conserved state, axes (x, y, z)); t = the run's T_end, max acoustic CFL = the
# max of acfl_wave (smax dt / dx) over its scalars.jsonl.  Selected with --late.
RUNS_LATE = [
    dict(RUNS[0], file="KHr_64_u_0160000.npy", sha="9d0d9723cd4b2f91e15ce9ef7996d564c23c8f7e445bf26c01711fd6497dfbf6",
         method="SSP-RK3 (explicit)", t0=1.6003562338377446, N=160000, dt=9.58648387893379e-05,
         h=0.0003834593551573516, M=0.25, acfl=0.013848760872154026, t=16.93873044013181),
    dict(RUNS[1], file="TGVL_64_u_0100000.npy", sha="1843077adc6a3cfbfafafbef6eda7013f4bb728e458c7d79af1ddbad2b9b4fac",
         method="SSP-RK3 (explicit)", t0=1.200002502511097, N=100000, dt=0.000102003756846445,
         h=0.00040801502738578, M=0.25, acfl=0.00933641756945815, t=11.400378187155598),
    dict(name="Strong heater", file="H1_64_u_0013572.npy",
         sha="ceb18f201f56dceb0e934210f8c390ee3fae6eebe3e8b92611f8b645519c52ac",
         rhs=r"Q(\mathbf{x})", lam=r"\lambda(T)=0.216\,T^3",
         ic=[r"$Q(\mathbf{x})=8.36\,e^{-|\mathbf{x}-\mathbf{x}_c|^2/0.005},\quad \mathbf{x}_c=(\frac{1}{2},"
             r"\frac{1}{2},\frac{1}{2})$", HEATER_IC2],
         method="SSP-RK3 (explicit)", t0=1.1000093072655746, N=13572, dt=2.787244331609834e-06,
         h=1.1148977326439335e-05, M=0.25, acfl=0.00015451340415854038, t=1.1378377873341832),
    dict(name="Weak heater", file="Q1a_64_u_0004040.npy",
         sha="332315604e27725d1e45284fcd9fef2f36b4afb59d994260576a9eb8208deadf",
         rhs=r"Q(\mathbf{x})", lam=r"\lambda(T)=0.216\,T^3",
         ic=[r"$Q(\mathbf{x})=0.836\,e^{-|\mathbf{x}-\mathbf{x}_c|^2/0.005},\quad \mathbf{x}_c=(\frac{1}{2},"
             r"\frac{1}{2},\frac{1}{2})$", HEATER_IC2],
         method="SSP-RK3 (explicit)", t0=0.6000233500242771, N=4040, dt=2.316931590076185e-05,
         h=9.26772636030474e-05, M=0.25, acfl=0.0009574994576523819, t=0.693627386263355),
    dict(name="Hot conduction bump", file="HOT_64_u_0372000.npy",
         sha="f8d724833c8a11996cd01711413e3dda798af59a3eb44b07f4c92b499e5ea435",
         rhs="0", lam=r"\lambda(T)=0.216\,T^3",
         ic=[r"$\mathbf{u}(0,\mathbf{x})=0,\quad p(0,\mathbf{x})=6\times10^{-4},\quad \rho=p/(RT),\quad "
             r"\mathbf{x}_c=(\frac{1}{2},\frac{1}{2},\frac{1}{2})$",
             r"$T(0,\mathbf{x})=T_b\,(1+3\,e^{-|\mathbf{x}-\mathbf{x}_c|^2/2\sigma^2}),\quad T_b=0.392556,\quad "
             r"\sigma=0.09375$"],
         method="SSP-RK3 (explicit)", t0=0.0, N=372000, dt=8.076197536638303e-09,
         h=3.2304790146553213e-08, M=0.25, acfl=6.451690661544461e-07, t=0.003004345483629449),
]


def main():
    fdir, odir = sys.argv[1], sys.argv[2]
    late = "--late" in sys.argv
    os.makedirs(odir, exist_ok=True)
    for run in (RUNS_LATE if late else RUNS):
        p = os.path.join(fdir, run["file"])
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        assert h == run["sha"], (p, h)
        if p.endswith(".npy"):
            U, t = np.asarray(np.load(p), dtype=np.float64), run["t"]
        else:
            z = np.load(p)
            U, t = np.asarray(z["u"], dtype=np.float64), float(z["t"])
        assert U.shape == (5, N_GRID, N_GRID, N_GRID) and np.isfinite(U).all()
        name = "%s_vorticity_slices_and_box_N%d.png" % (run["name"].replace(" ", "-"), run["N"])
        if late:
            name = "%s_vorticity_slices_and_box_latest_t%s_RK3.png" % (run["name"].replace(" ", "-"), ("%.4g" % run["t"]))
        vmax = render(run, U, t, os.path.join(odir, name))
        print(name, "omega_z range +-%.4g" % vmax)


if __name__ == "__main__":
    main()
