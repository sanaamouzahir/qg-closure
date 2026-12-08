"""nn3d_plots.py (v2) -- 3-D box plots of the inputs and targets of NN1 (learned starting iterate), NN2 (pass correction,
g7 port) and NN3 (learned error estimate) of the 3-D lane.  Field list: ../FIELD_LIST.md.  Rulings: Sanaa 28 Oct round 1
(3-D boxes, one panel per vector, full case equation as the title, raw units) and round 2 (v2):
  * INPUTS and TARGETS blocks, each under a header, a separator line between them, targets in the LAST column;
  * three PNGs per case, one per conserved variable: <case>_rho.png, <case>_rhov.png, <case>_E.png; the
    variable-independent inputs (chi, the acoustic speed, the constants) are repeated in every PNG's INPUTS block;
  * no axis labels / tick labels on the boxes, no label text at the colour bars; each quantity's name is the LaTeX
    subplot title above the panel;
  * Delta t (not h) in everything displayed; NN1 time levels: one panel per kind, generic subscript n-i, the most recent
    level i = 0 plotted (the existing levels named in the caption); NN2 keeps d_k and d_{k-1} (pass levels);
  * the acoustic speeds a_i = |v_i| + c (all positive) are shown as ONE scalar box of max_i a_i, no arrows; arrows only
    for true vectors (the momentum parts).
Display: every field is a 64^3 box seen from the (+x, -y, +z) corner, the three outer faces coloured (gaussian-interpolated), the
octant x >= 1/2, y < 1/2, z >= 1/2 cut away (inner faces shown, thin black edges); signed scalars seismic symmetric
about 0 (+/- max over the whole cube); magnitudes and positive scalars viridis; momentum: box = magnitude + black
arrows every 8th cell.  RAW units on every canvas (the network's scales are listed in CAPTIONS.md).  PNG only.
Interpolation (standing order, 29 Oct v3): the faces are gaussian-interpolated, UPS texels per cell (draw_box, gauss_upsample;
the kernel of imshow(interpolation='gaussian')).  Fields at the END of each run, one case per family (make_all.py).
Formulas are reused from the pipeline: ml3d.g7.features, ml3d.g7.families, ml3d.nn12 (--si-root: a tree with ml3d/).

  python -B nn3d_plots.py sample --si-root SI --data DIR --est EST_RUN_DIR --out OUTROOT
"""
import argparse
import json
import math
import re
import os
import sys

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm, colors  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

N_HALF = 32
QSTRIDE = 8
VIEW = dict(elev=24.0, azim=-56.0)
DPI = 130
PW, PH = 3.3, 3.45           # inches per panel
TITLE_IN, HEAD_IN = 1.55, 0.65
VARS = (('rho', r'\rho', 0), ('rhov', r'\rho\mathbf{v}', None), ('E', r'E', 4))
VAR_WORDS = {'rho': 'density rho', 'rhov': 'momentum rho v (the 3-D vector)', 'E': 'total energy E'}

# ------------------------------------------------------------------------------------------------ the case equations
PDE = [r'$\partial_t\rho+\nabla\cdot(\rho\mathbf{v})=0,\quad '
       r'\partial_t(\rho\mathbf{v})+\nabla\cdot(\rho\mathbf{v}\otimes\mathbf{v}+p\mathbf{I})=\nabla\cdot\tau,\quad '
       r'\partial_t E+\nabla\cdot((E+p)\mathbf{v})=\nabla\cdot(\tau\mathbf{v})+\nabla\cdot(\kappa(T)\nabla T)$',
       r'$\tau=\mu(\nabla\mathbf{v}+\nabla\mathbf{v}^{T}-\frac{2}{3}(\nabla\cdot\mathbf{v})\mathbf{I}),\quad p=\rho RT,'
       r'\quad E=\frac{p}{\gamma-1}+\frac{1}{2}\rho|\mathbf{v}|^{2},\quad \kappa(T)=\kappa_0T^{3},\quad \gamma=5/3,'
       r'\quad R=0.6,\quad \mu=%s,\quad (x,y,z)\in[0,1]^{3}\ \mathrm{periodic}$']


def g4(v):
    return ('%.4g' % float(v)).replace('e-0', 'e-').replace('e+0', 'e')


def tex_num(v):
    s = '%.4g' % float(v)
    if 'e' in s:
        m, e = s.split('e')
        return r'%s\times10^{%d}' % (m, int(e))
    return s


def tgv_ic(V0, kappa0, extra):
    return [r'$u=V_0\sin 2\pi x\cos 2\pi y\cos 2\pi z,\quad v=-V_0\cos 2\pi x\sin 2\pi y\cos 2\pi z,\quad w=0,'
            r'\quad T=1+0.5\cos 2\pi x\cos 2\pi y\cos 2\pi z$',
            r'$p=0.6+\frac{V_0^{2}}{16}(\cos 4\pi x+\cos 4\pi y)(\cos 4\pi z+2),\quad \rho=\frac{p}{RT}$',
            r'$V_0=%s,\quad \kappa_0=%s,\quad %s$' % (tex_num(V0), tex_num(kappa0), extra)]


def kh_ic(dU, a, kappa0, extra, A=0.01, sig=0.05, Th=4.0, Tc=1.0):
    return [r'$S(y)=\frac{1}{2}(\tanh\frac{y-0.25}{a}-\tanh\frac{y-0.75}{a}),\quad T=T_c+(T_h-T_c)S,\quad '
            r'u=\Delta U(S-\frac{1}{2}),\quad w=0,\quad p=0.6,\quad \rho=\frac{p}{RT}$',
            r'$v=A\sin 4\pi x\,(1+0.25\cos 2\pi z)\,(e^{-(y-0.25)^{2}/2\sigma^{2}}+e^{-(y-0.75)^{2}/2\sigma^{2}})$',
            r'$\Delta U=%s,\ a=%s,\ T_h=%s,\ T_c=%s,\ A=%s,\ \sigma=%s,\ \kappa_0=%s,\quad %s$' % (
                tex_num(dU), tex_num(a), tex_num(Th), tex_num(Tc), tex_num(A), tex_num(sig), tex_num(kappa0), extra)]


def slab_ic(Ts, w, kappa0, extra, T0=1e-3):
    return [r'$S(x)=\frac{1}{2}(\tanh\frac{x-(0.5-w)}{\delta}-\tanh\frac{x-(0.5+w)}{\delta}),\quad '
            r'T=T_0+(T_s-T_0)S,\quad \rho=1,\quad \mathbf{v}=0,\quad p=\rho RT$',
            r'$T_s=%s,\ w=%s,\ T_0=%s,\ \delta=1/128,\ \kappa_0=%s,\quad %s$' % (
                tex_num(Ts), tex_num(w), tex_num(T0), tex_num(kappa0), extra)]


def hot_ic(A, sig, kappa0, extra):
    return [r'$T=1+A\,e^{-((x-0.5)^{2}+(y-0.5)^{2}+(z-0.5)^{2})/2\sigma^{2}},\quad p=0.6,\quad \rho=\frac{p}{RT},'
            r'\quad \mathbf{v}=0$',
            r'$A=%s,\ \sigma=%s,\ \kappa_0=%s,\quad %s$' % (tex_num(A), tex_num(sig), tex_num(kappa0), extra)]


def title(fig, lines, mu, fontsize=11, pde0=None):
    fig.suptitle('\n'.join([pde0 or PDE[0], PDE[1] % tex_num(mu)] + lines), fontsize=fontsize, y=0.997)


# the heater cases: the energy equation carries the case's custom forcing q_h (JAX-Fluids custom_forcing, 'p' slot)
PDE_HEATER = PDE[0][:-1] + r'+q_h(\mathbf{x})$'


def heater_ic(Aq, kappa0, extra):
    return [r'$\rho=1,\quad \mathbf{v}=0,\quad p=0.6(10^{-3}+0.999\cdot\frac{1}{2}(1-\tanh 128(r-0.08))),\quad '
            r'r=|\mathbf{x}-(0.5,0.5,0.5)|,\quad q_h=A_q\,e^{-r^{2}/0.005}$',
            r'$A_q=%s,\quad \kappa_0=%s,\quad %s$' % (tex_num(Aq), tex_num(kappa0), extra)]


def nn2_title_and_name(FA, fam, params, nb, tail, h, k):
    """title lines, PNG name STEM (no suffix) and mu, read from the point's OWN case JSON (families.case_json); the IC
    and conductivity strings must contain this point's parameter values (assert: the template matches the case)"""
    c, _ = FA.case_json(fam, params)
    mu = float(c['material_properties']['transport']['dynamic_viscosity']['value'])
    ic = json.dumps(c['initial_condition'])
    kap = c['material_properties']['transport']['thermal_conductivity']['value']
    assert repr(float(params['kappa0'])) in kap, (kap, params)
    for key in [k_ for k_ in params if k_ != 'kappa0']:
        v = float(params[key])
        tok = {('HOT', 'sigma'): repr(2.0 * v * v),                  # the bump enters as 2 sigma^2
               ('SLABp', 'w'): repr(0.5 - v)}.get((fam, key), repr(v))  # the slab edges as x_c - w (p3_cases.py:73)
        assert tok in ic, ('IC template check', fam, key, v)
    if fam == 'TGV':
        extra = r'\mathrm{Pe}=V_0L/\chi_{\max}=%s,\ L=1/2\pi;\quad %s' % (tex_num(nb['Pe']), tail)
        stem = 'TGV_V0-%s_Pe-%s_dt-%s_k%d' % (g4(params['V0']), g4(nb['Pe']), g4(h), k)
        return tgv_ic(params['V0'], params['kappa0'], extra), stem, mu
    if fam == 'KH':
        extra = r'\mathrm{Pe}=\Delta U a/\chi_{\max}=%s;\quad %s' % (tex_num(nb['Pe']), tail)
        stem = 'KH_dU-%s_a-%s_Pe-%s_dt-%s_k%d' % (g4(params['dU']), g4(params['a']), g4(nb['Pe']), g4(h), k)
        return kh_ic(params['dU'], params['a'], params['kappa0'], extra), stem, mu
    if fam == 'SLABp':
        extra = r'R_\chi=\chi_{\max}/(wc)=%s;\quad %s' % (tex_num(nb['R']), tail)
        stem = 'SLABp_Ts-%s_w-%s_R-%s_dt-%s_k%d' % (g4(params['Ts']), g4(params['w']), g4(nb['R']), g4(h), k)
        return slab_ic(params['Ts'], params['w'], params['kappa0'], extra), stem, mu
    if fam == 'HOT':
        extra = r'R_\chi=\chi_{\max}/(\sigma c)=%s;\quad %s' % (tex_num(nb['R']), tail)
        stem = 'HOT_A-%s_sigma-%s_R-%s_dt-%s_k%d' % (g4(params['A']), g4(params['sigma']), g4(nb['R']), g4(h), k)
        return hot_ic(params['A'], params['sigma'], params['kappa0'], extra), stem, mu
    raise SystemExit('no title template for family %s' % fam)


# E30 case table (experiments/E30_case_breadth/code/e30_gpu.py:55-75; E30_spec.md:40-41): TGVm = the P3 Taylor-Green case
# (V0 0.35, kappa0 0.05) at its largest-Mach state; KHr / KHm = the P3 KH case (dU 1, kappa0 3e-3) at its lowest-
# stiffness / largest-Mach state.  TGVL, SLABprm, H1, Q1a: from the E2 / E4 state folders on ORCD (setup/case.json and
# output/state.json, read 28 Oct by the launcher preflight, sample_data/preflight_out.txt): t0 = the state's t, h = its
# h_RK3.  HOT_64 (state HOTCOND): no state folder found -> no verified equations, skipped (listed in the plan json).
E31_CASES = {'TGVm_64': dict(family='TGV', V0=0.35, kappa0=0.05, mu=1e-6, t0=0.3001465470681463,
                             h=0.0002730562676330205,
                             words='Taylor-Green case (the P3 Taylor-Green state of largest Mach, V0 = 0.35, kappa0 = 0.05)'),
             'KHr_64': dict(family='KH', dU=1.0, a=0.03, kappa0=3e-3, mu=1e-6, t0=1.6003562338377446,
                            h=0.0003834593551573516,
                            words='Kelvin-Helmholtz case (the P3 KH state of lowest stiffness, dU = 1, kappa0 = 3e-3)'),
             'KHm_64': dict(family='KH', dU=1.0, a=0.03, kappa0=3e-3, mu=1e-6, t0=0.3000022232441948,
                            h=0.00011266830175945046,
                            words='Kelvin-Helmholtz case (the P3 KH state of largest Mach, dU = 1, kappa0 = 3e-3)'),
             'TGVL_64': dict(family='TGV', V0=0.35, kappa0=0.05, mu=1e-6, t0=1.200002502511097,
                             h=0.00040801502738578,
                             words='Taylor-Green case (the P3 Taylor-Green state of lowest stiffness, V0 = 0.35, '
                                   'kappa0 = 0.05)'),
             'SLABprm_64': dict(family='SLAB', Ts=1.0, w=0.05, kappa0=0.648, mu=1e-6, t0=0.7204285517947614,
                                h=0.001229579318116269,
                                words='slab with pressure (the P3 slab, Ts = 1, w = 0.05, kappa0 = 0.648, state at '
                                      't = 0.72)'),
             'H1_64': dict(family='HEATER', Aq=8.36, kappa0=0.216, mu=1e-6, t0=1.1000093072655746,
                           h=1.1148977326439335e-05,
                           words='strong heater (P2 point explosion with a Gaussian heater, A_q = 8.36, kappa0 = 0.216, '
                                 'state at t = 1.1)'),
             'Q1a_64': dict(family='HEATER', Aq=0.836, kappa0=0.216, mu=1e-6, t0=0.6000233500242771,
                            h=9.26772636030474e-05,
                            words='weak heater (P2 point explosion with a Gaussian heater, A_q = 0.836, kappa0 = 0.216, '
                                  'state at t = 0.6)')}


def e31_title_and_name(case, extra, h, tail_name):
    """(title lines, PNG stem, mu, PDE first line or None = the standard one)"""
    cs = E31_CASES[case]
    c = case.replace('_64', '')
    if cs['family'] == 'TGV':
        return (tgv_ic(cs['V0'], cs['kappa0'], extra), '%s_V0-%s_kappa0-%s_dt-%s%s' % (
            c, g4(cs['V0']), g4(cs['kappa0']), g4(h), tail_name), cs['mu'], None)
    if cs['family'] == 'KH':
        return (kh_ic(cs['dU'], cs['a'], cs['kappa0'], extra), '%s_dU-%s_kappa0-%s_dt-%s%s' % (
            c, g4(cs['dU']), g4(cs['kappa0']), g4(h), tail_name), cs['mu'], None)
    if cs['family'] == 'SLAB':
        return (slab_ic(cs['Ts'], cs['w'], cs['kappa0'], extra), '%s_Ts-%s_w-%s_kappa0-%s_dt-%s%s' % (
            c, g4(cs['Ts']), g4(cs['w']), g4(cs['kappa0']), g4(h), tail_name), cs['mu'], None)
    if cs['family'] == 'HEATER':
        return (heater_ic(cs['Aq'], cs['kappa0'], extra), '%s_Aq-%s_kappa0-%s_dt-%s%s' % (
            c, g4(cs['Aq']), g4(cs['kappa0']), g4(h), tail_name), cs['mu'], PDE_HEATER)
    raise SystemExit('no verified equations for %s' % case)


# ------------------------------------------------------------------------------------------------ the 3-D box
EDGES = [  # visible outer edges of the box (the corner (1, 0, 1) is cut away) and the notch edges
    [(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(1, 0, 0), (1, 0, 0.5)], [(1, 1, 0), (1, 1, 1), (0, 1, 1)],
    [(0, 0, 0), (0, 0, 1), (0.5, 0, 1)], [(0, 0, 1), (0, 1, 1)], [(1, 1, 1), (1, 0.5, 1)],
    [(1, 0.5, 1), (1, 0.5, 0.5), (1, 0, 0.5)], [(0.5, 0, 1), (0.5, 0, 0.5), (1, 0, 0.5)],
    [(0.5, 0, 1), (0.5, 0.5, 1), (1, 0.5, 1)],
    [(0.5, 0.5, 0.5), (1, 0.5, 0.5)], [(0.5, 0.5, 0.5), (0.5, 0, 0.5)], [(0.5, 0.5, 0.5), (0.5, 0.5, 1)]]


def _face(ax, axis, pos, lo, hi, fc, n):
    """one rectangular face: coordinate[axis] = pos over texels lo..hi of the two other axes (index order) on an n-texel
    edge of [0, 1]; fc rgba (one colour per texel)"""
    o = [i for i in range(3) if i != axis]
    A, B = np.meshgrid(np.arange(lo[0], hi[0] + 1) / float(n), np.arange(lo[1], hi[1] + 1) / float(n), indexing='ij')
    P = [None, None, None]
    P[axis] = np.full_like(A, pos)
    P[o[0]], P[o[1]] = A, B
    ax.plot_surface(P[0], P[1], P[2], facecolors=fc, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)


# Standing order (Sanaa 2026-09-25, repeated 29 Oct): interpolation='gaussian' on every image.  The ONE definition is
# tools/runplots/conventions.py FIELD_INTERPOLATION (L009).  The cube faces are plot_surface quads (an imshow cannot be
# drawn on a perspective 3-D face), so the equivalent is applied: each face plane is resampled UPS x per axis with the
# kernel imshow(interpolation='gaussian') uses (Agg image_filter_gaussian: w(x) = exp(-2 x^2), support |x| <= 2 input
# cells, weights normalised, reflected at the plane edges), in DATA space, then colour-mapped.  The kernel is positive,
# so every texel is a convex combination of cell values: the colour limits (from the raw cells) are never exceeded.
# test_nn3d_plots.py compares gauss_upsample with matplotlib's own resampler (GAUSSIAN) to ~1e-4 of the data range.
_TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), *(['..'] * 4), 'tools')
if os.path.isdir(_TOOLS) and os.path.abspath(_TOOLS) not in [os.path.abspath(p) for p in sys.path]:
    sys.path.insert(0, os.path.abspath(_TOOLS))
from runplots.conventions import FIELD_INTERPOLATION  # noqa: E402

UPS = 4                       # texels per cell per axis on the faces (64 -> 256 per face edge); a power of 2:
#                               Agg matches gauss_upsample to 6e-5 of the range at U = 2, 4, 8 (1.4e-3 at U = 3, 5)
GAUSS_RADIUS = 2.0            # Agg image_filter_gaussian::radius()


def _gauss_matrix(n, U):
    """(n U, n) matrix: texel j of an n-cell axis upsampled U x = sum_i W[j, i] cell_i (Agg gaussian, reflect edges)"""
    p = (np.arange(n * U) + 0.5) / U                                   # texel centres in cell units
    j = np.arange(-3, n + 3)
    x = p[:, None] - (j[None, :] + 0.5)
    W = np.where(np.abs(x) <= GAUSS_RADIUS, np.exp(-2.0 * x * x), 0.0)
    W /= W.sum(axis=1, keepdims=True)
    src = np.where(j < 0, -j - 1, np.where(j > n - 1, 2 * n - 1 - j, j))   # reflect (Agg's edge rule; tested)
    M = np.zeros((n * U, n))
    for k, t in enumerate(src):
        M[:, t] += W[:, k]
    return M


def gauss_upsample(A, U=UPS):
    """the gaussian-interpolated U x upsampling of a 2-D cell array (separable; the imshow 'gaussian' kernel)"""
    assert FIELD_INTERPOLATION == 'gaussian', FIELD_INTERPOLATION
    A = np.asarray(A, dtype=np.float64)
    if U == 1:
        return A.copy()
    return _gauss_matrix(A.shape[0], U) @ A @ _gauss_matrix(A.shape[1], U).T


def draw_box(ax, F, cmap, norm, ups=None):
    U = UPS if ups is None else ups
    n, h = F.shape[0], N_HALF
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    G = lambda P: sm.to_rgba(gauss_upsample(P, U))                      # noqa: E731  whole plane, then the blocks
    nu, hu = n * U, h * U
    X1, Y0, Z1 = G(F[-1, :, :]), G(F[:, 0, :]), G(F[:, :, -1])
    CX, CY, CZ = G(F[h - 1, :, :]), G(F[:, h, :]), G(F[:, :, h - 1])
    for (y0, y1), (z0, z1) in (((0, hu), (0, hu)), ((hu, nu), (0, hu)), ((hu, nu), (hu, nu))):       # x = 1
        _face(ax, 0, 1.0, (y0, z0), (y1, z1), X1[y0:y1, z0:z1], nu)
    for (x0, x1), (z0, z1) in (((0, hu), (0, hu)), ((hu, nu), (0, hu)), ((0, hu), (hu, nu))):       # y = 0
        _face(ax, 1, 0.0, (x0, z0), (x1, z1), Y0[x0:x1, z0:z1], nu)
    for (x0, x1), (y0, y1) in (((0, hu), (0, hu)), ((0, hu), (hu, nu)), ((hu, nu), (hu, nu))):       # z = 1
        _face(ax, 2, 1.0, (x0, y0), (x1, y1), Z1[x0:x1, y0:y1], nu)
    _face(ax, 0, 0.5, (0, hu), (hu, nu), CX[0:hu, hu:nu], nu)       # cut x = 1/2, facing +x
    _face(ax, 1, 0.5, (hu, hu), (nu, nu), CY[hu:nu, hu:nu], nu)     # cut y = 1/2, facing -y
    _face(ax, 2, 0.5, (hu, 0), (nu, hu), CZ[hu:nu, 0:hu], nu)       # cut z = 1/2, facing +z
    for seg in EDGES:
        P = np.asarray(seg, dtype=float)
        ax.plot(P[:, 0], P[:, 1], P[:, 2], color='k', linewidth=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(**VIEW)
    ax.set_axis_off()                              # ruling 3: no axis labels / tick labels on the boxes
    return sm


def _cbar(fig, ax, sm):
    cb = fig.colorbar(sm, ax=ax, shrink=0.66, pad=0.0, fraction=0.05)    # ruling 3: no label text at the bar
    cb.ax.tick_params(labelsize=7)
    cb.formatter.set_powerlimits((-2, 3))
    cb.update_ticks()


def scalar_panel(fig, ax, F, name, signed):
    F = np.asarray(F, dtype=np.float64)
    if signed:
        m = float(np.max(np.abs(F))) or 1.0
        norm, cmap = colors.Normalize(-m, m), 'seismic'
    else:
        lo, hi = float(F.min()), float(F.max())
        norm, cmap = colors.Normalize(lo, hi if hi > lo else lo + 1.0), 'viridis'
    _cbar(fig, ax, draw_box(ax, F, cmap, norm))
    ax.set_title(name, fontsize=12, pad=-2)
    return dict(name=name, kind='scalar', cmap=cmap, min=float(F.min()), max=float(F.max()))


def vector_panel(fig, ax, V, name):
    """V (3, N, N, N): box = |V| (viridis), arrows every QSTRIDE-th cell, longest = 0.9 x the arrow spacing"""
    V = np.asarray(V, dtype=np.float64)
    mag = np.sqrt(np.sum(V * V, axis=0))
    m = float(mag.max()) or 1.0
    sm = draw_box(ax, mag, 'viridis', colors.Normalize(0.0, m))
    idx = np.arange(QSTRIDE // 2, V.shape[1], QSTRIDE)
    I, J, K = np.meshgrid(idx, idx, idx, indexing='ij')
    s = 0.9 * QSTRIDE / 64.0 / m
    keep = mag[I, J, K] > 1e-3 * m
    ax.quiver(((I + 0.5) / 64.0)[keep], ((J + 0.5) / 64.0)[keep], ((K + 0.5) / 64.0)[keep],
              (V[0][I, J, K] * s)[keep], (V[1][I, J, K] * s)[keep], (V[2][I, J, K] * s)[keep], color='k',
              linewidth=0.5, arrow_length_ratio=0.35, normalize=False)
    _cbar(fig, ax, sm)
    ax.set_title(name, fontsize=12, pad=-2)
    return dict(name=name, kind='vector', max_mag=m, n_arrows=int(keep.sum()))


def var_panel(fig, ax, D, var, base, suffix=''):
    """the part `var` of a 5-field state difference D: rho / E -> signed scalar box, rhov -> vector panel"""
    key, tex, i = var
    top = re.sub(r'\{[^{}]*\}', '', base)                       # a sum / difference at top level gets parentheses
    name = (r'$(%s)[%s]%s$' if ('-' in top or '+' in top) else r'$%s[%s]%s$') % (base, tex, suffix)
    if i is None:
        return vector_panel(fig, ax, D[1:4], name)
    return scalar_panel(fig, ax, D[i], name, signed=True)


def bar_panel(ax, vals, ticks, name):
    x = np.arange(len(vals))
    ax.bar(x, vals, color=['0.35' if v >= 0 else '0.65' for v in vals], width=0.7)
    ax.axhline(0.0, color='k', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, rotation=60, ha='right', fontsize=9)
    ax.tick_params(axis='y', labelsize=7)
    ax.set_title(name, fontsize=12)


class Layout:
    """INPUTS block (n_in columns) | TARGETS block (n_tg columns), nrow rows; headers above each block and a vertical
    separator line between them; the case title above everything"""

    def __init__(self, n_in, n_tg, nrow, title_in=TITLE_IN):
        self.n_in, self.n_tg, self.nrow = n_in, n_tg, nrow
        self.ncol = n_in + n_tg
        self.gap = 0.35                                            # inches between the blocks
        W = self.ncol * PW + self.gap + 0.75                       # right margin: the last colour bar's ticks
        H = nrow * PH + title_in + HEAD_IN
        self.fig = plt.figure(figsize=(W, H))
        self.W, self.H = W, H
        self.top = 1.0 - (title_in + HEAD_IN) / H
        x_sep = (n_in * PW + 0.15 + self.gap / 2) / W
        yh = 1.0 - (title_in + 0.5 * HEAD_IN) / H
        self.fig.text((0.15 + n_in * PW / 2) / W, yh, r'$\mathbf{INPUTS}$', ha='center', va='center', fontsize=15)
        self.fig.text((0.15 + n_in * PW + self.gap + n_tg * PW / 2) / W, yh, r'$\mathbf{TARGETS}$', ha='center',
                      va='center', fontsize=15)
        self.fig.add_artist(Line2D([x_sep, x_sep], [0.01, self.top + 0.5 * HEAD_IN / H], color='0.5', linewidth=1.2,
                                   transform=self.fig.transFigure))

    def _rect(self, r, c, d2=False):
        x0 = 0.15 + c * PW + (self.gap if c >= self.n_in else 0.0)
        y0 = self.top * self.H - (r + 1) * PH
        if d2:
            return [(x0 + 0.55) / self.W, (y0 + 0.85) / self.H, (PW - 0.8) / self.W, (PH - 1.45) / self.H]
        return [x0 / self.W, y0 / self.H, PW / self.W, (PH - 0.35) / self.H]

    def ax3d(self, r, c):
        ax = self.fig.add_axes(self._rect(r, c), projection='3d', computed_zorder=False)
        ax.set_facecolor('none')
        return ax

    def ax2d(self, r, c):
        return self.fig.add_axes(self._rect(r, c, d2=True))


def _si(si_root):
    if si_root not in sys.path:
        sys.path.insert(0, si_root)


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name), dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ NN2
TINY = np.finfo(np.float64).tiny     # the absolute floor of every relative check (lessons L008 / L016)


class SkipRecord(Exception):
    """a record that is legitimately not plottable (raised before anything is drawn; make_all logs + lists the reason)"""


def rel_err_floor(a, b, per_field=True):
    """NaN-safe relative error of a recomputed value a against the STORED artifact b (L008), with an absolute floor
    (L016): |a - b|_max / max(|b|_max, TINY).  per_field: the formula per field (axis 0 of a 1-D per-field scale
    vector, so a small field is not measured against a large one), then the max over the fields.  A field whose
    stored value is exactly 0 must be recomputed as (within 1e-12 x TINY of) 0.  Raises on any non-finite input or
    result: a NaN is never compared."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise RuntimeError('check shape mismatch: recomputed %s vs stored %s' % (a.shape, b.shape))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise RuntimeError('non-finite value in a check: %d recomputed, %d stored (of %d)'
                           % (int(np.sum(~np.isfinite(a))), int(np.sum(~np.isfinite(b))), a.size))
    if per_field:
        e = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), TINY)))
    else:
        e = float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), TINY))
    if not math.isfinite(e):
        raise RuntimeError('non-finite relative error %r (recomputed vs stored)' % e)
    return e


def nn2_checks(sd, su, sc, ch, r, yP, S):
    """the four NN2 consistency checks; raise loudly (RuntimeError, not assert: survives python -O) when any fails or
    is non-finite.  sd, su: the per-field scales recomputed from the record's fields; sc: the record's stored scalars."""
    raw = r['ustar'] - r['u'] - r['dup']
    chk = dict(sd_vs_stored=rel_err_floor(sd, sc['sd_field']),
               su_vs_stored=rel_err_floor(su, sc['su_field']),
               channel0_4_times_sd=rel_err_floor(ch[0:5] * np.asarray(sd)[:, None, None, None], r['dup'],
                                                 per_field=False),
               picard_raw=rel_err_floor(yP * S, raw, per_field=False))
    tol = dict(sd_vs_stored=1e-12, su_vs_stored=1e-12, channel0_4_times_sd=1e-12, picard_raw=1e-10)
    bad = {k_: v for k_, v in chk.items() if not v < tol[k_]}
    if bad:
        raise RuntimeError('NN2 check failed %r (tolerances %r): %r' % (bad, tol, chk))
    return chk


def plot_nn2(si_root, record, meta_path, point, split, out_dir):
    _si(si_root)
    from ml3d.g7 import features as F
    from ml3d.g7 import families as FA
    with np.load(record, allow_pickle=False) as z:
        r = {k: np.array(z[k]) for k in z.files if k != '_scalars'}
        sc = json.loads(str(z['_scalars']))
    meta = json.load(open(meta_path))
    k = int(sc['k'])
    dprev = None if k == 0 else r['dup_prev']
    h, dx, gam, q = float(sc['h']), tuple(sc['dx']), float(sc['gamma']), float(sc['q_in'])
    ch, s = F.pass_channels(r['dup'], dprev, r['u'], r['un'], r['kappa'], gam, h, dx, None, rate=q, xp=np)
    s = np.asarray(s)
    S = s[:, None, None, None]
    yP = F.target(r['ustar'], r['u'], r['dup'], s, xp=np)
    yN = (r['xN'] - r['dup']) / S
    sd = np.max(np.abs(r['dup']), axis=(1, 2, 3))
    su = np.max(np.abs(r['u'] - r['un']), axis=(1, 2, 3))
    if not np.any(sd > 0.0) and not np.any(np.asarray(sc['sd_field'], dtype=np.float64) != 0.0):
        # only when the STORED scales agree (otherwise nn2_checks below fails loudly)
        raise SkipRecord('d_k = Phi(u_k) - u_k is identically zero in all 5 fields (nothing to plot): %s' % record)
    chk = nn2_checks(sd, su, sc, ch, r, yP, S)
    vel = F.axis_speeds(r['u'], gam, np)
    craw = np.asarray(F.raw_consts(h, float(np.max(r['kappa'])), vel, dx, max(q, 1e-3), np))
    cfix = craw / np.asarray(F.FIXED_DIV)
    amax = np.max(vel, axis=0)                                    # max_i a_i per cell (ruling 8: no arrows)
    fam, params = FA.find_point(point)
    nb = FA.numbers(fam, params)
    tail = (r'\Delta t=%s,\quad \mathrm{pass}\ k=%d,\quad t=%s,\quad q_{\mathrm{in}}=%s'
            % (tex_num(h), k, tex_num(sc['t_step']), tex_num(q)))
    lines, stem, mu = nn2_title_and_name(FA, fam, params, nb, tail, h, k)
    dpv = np.zeros_like(r['dup']) if dprev is None else dprev
    names = []
    ticks = [r'$\log_{10}\Delta t$', r'$\log_{10}\sigma$', r'$\log_{10}C$', r'$\log_{10}q$',
             r'$\log_{10}\Delta t/3$', r'$\log_{10}\sigma/5$', r'$\log_{10}C/3$', r'$\log_{10}q/3$']
    for var in VARS:
        L = Layout(3, 1, 2)
        fig = L.fig
        var_panel(fig, L.ax3d(0, 0), r['dup'], var, r'd_k')
        var_panel(fig, L.ax3d(0, 1), dpv, var, r'd_{k-1}')
        var_panel(fig, L.ax3d(0, 2), r['u'] - r['un'], var, r'u_k-u_n')
        scalar_panel(fig, L.ax3d(1, 0), r['kappa'], r'$\chi=\kappa(T)/(\rho c_v)$', signed=False)
        scalar_panel(fig, L.ax3d(1, 1), amax, r'$\max_i a_i,\ a_i=|v_i|+c$', signed=False)
        bar_panel(L.ax2d(1, 2), list(craw) + list(cfix), ticks, r'$\mathrm{constant\ channels}$')
        var_panel(fig, L.ax3d(0, 3), yP * S, var, r'u^{*}-\Phi(u_k)')
        var_panel(fig, L.ax3d(1, 3), yN * S, var, r'x_N-d_k')
        title(fig, lines[:-1] + [lines[-1][:-1] + r',\quad \mathrm{shown}:\ %s$' % var[1]], mu)
        name = '%s_%s.png' % (stem, var[0])
        _save(fig, out_dir, name)
        names.append(name)
    return dict(names=names, kind='nn2', point=point, split=split, family=fam, params=params, numbers=nb,
                record=record, k=k, h=h, t_step=sc['t_step'], third=sc.get('third'), q_in=q,
                accepted=sc.get('accepted'), reason=sc.get('reason'), attempt=sc.get('attempt'),
                step_fallback=sc.get('step_fallback'), divergent=sc.get('divergent'), q_exact=sc.get('q_exact'),
                newton_rel=sc.get('newton_rel'), s_d=sd.tolist(), s_u=su.tolist(), s=s.tolist(),
                chi_max=float(np.max(r['kappa'])), a_max=np.max(vel, axis=(1, 2, 3)).tolist(), consts_raw=craw.tolist(),
                consts_fixed_div=cfix.tolist(), checks=chk, run_dt=meta.get('dt'), run_Nt=meta.get('Nt'),
                run_T_end=meta.get('T_end'), rung_cfl=(meta.get('rung') or {}).get('acoustic_cfl'))


# ------------------------------------------------------------------------------------------------ NN1
def plot_nn1(si_root, record, manifest, case, out_dir):
    _si(si_root)
    from ml3d import nn12
    assert len(nn12.NN1_CHANNELS) == 37
    with np.load(record, allow_pickle=False) as z:
        x, craw, s, y = (np.asarray(z[k], np.float64) for k in ('x', 'craw', 's', 'y'))
        meta = json.loads(str(z['meta']))
    nbad = {k_: int(np.sum(~np.isfinite(v))) for k_, v in (('x', x), ('craw', craw), ('s', s), ('y', y))}
    if any(nbad.values()):                    # raised before anything is drawn; make_all takes the next older anchor
        raise SkipRecord('non-finite inputs / target %r: %s' % (nbad, record))
    S = s[:, None, None, None]
    cs = E31_CASES[case]
    M, c0, h = int(meta['M']), int(meta['c0']), float(meta['h'])
    assert abs(M * cs['h'] - h) <= 1e-9 * h, (M, cs['h'], h)          # the case table matches the record's dt
    tn = cs['t0'] + (c0 + 2 * M) * cs['h']                            # nnj.history: t_n = t0 + (c0 + 2M) h_RK3
    mf = json.load(open(manifest)) if manifest else {}
    cst = mf.get('consts')
    cstd = ((craw - np.asarray(cst[0])) / np.maximum(np.asarray(cst[1]), 1e-12)) if cst else None
    grp = lambda g: x[5 * g:5 * g + 5] * S                             # noqa: E731  raw = channel x s (nn12.py:99-100)
    # nn12.NN1_CHANNELS groups: 0 uR-un, 1 uQ-uR, 2 un-um, 3 um-uq, 4 h fn, 5 h(fn-fm), 6 h(fm-fq); the time-level kinds
    # are shown at their most recent level i = 0 (groups 2, 4, 5), ruling 6
    kinds = [(0, r'u_R-u_n'), (1, r'u_Q-u_R'), (2, r'u_{n-i}-u_{n-i-1}'), (4, r'\Delta t\,f_{n-i}'),
             (5, r'\Delta t\,(f_{n-i}-f_{n-i-1})')]
    vals, ticks = list(craw), [r'$c_%d$' % (i + 1) for i in range(4)]
    if cstd is not None:
        vals += list(cstd)
        ticks += [r'$\tilde{c}_%d$' % (i + 1) for i in range(4)]
    extra = r'\mathrm{state\ at}\ t_n=%s,\quad \Delta t=%s\ (\mathrm{start\ of\ the\ step})' % (tex_num(tn), tex_num(h))
    lines, stem, mu, pde0 = e31_title_and_name(case, extra, h, '_t-%s' % g4(tn))
    names = []
    for var in VARS:
        L = Layout(4, 1, 2)
        fig = L.fig
        pos = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
        for (g, base), (rr, cc) in zip(kinds, pos):
            var_panel(fig, L.ax3d(rr, cc), grp(g), var, base, r',\ i=0' if 'n-i' in base else '')
        scalar_panel(fig, L.ax3d(1, 1), 5.0 * x[35], r'$\log_{10}(\Delta t\,\chi\sum_d 4/\Delta x_d^{2})$', signed=False)
        scalar_panel(fig, L.ax3d(1, 2), x[36], r'$\Delta t\,(|\mathbf{v}|+c)/\min\Delta x$', signed=False)
        bar_panel(L.ax2d(1, 3), vals, ticks, r'$\mathrm{FiLM\ constants}$')
        var_panel(fig, L.ax3d(0, 4), y * S, var, r'u^{*}-u_R')
        title(fig, lines[:-1] + [lines[-1][:-1] + r',\quad \mathrm{shown}:\ %s$' % var[1]], mu, pde0=pde0)
        name = '%s_%s.png' % (stem, var[0])
        _save(fig, out_dir, name)
        names.append(name)
    return dict(names=names, kind='nn1', case=case, record=record, meta=meta, t_n=tn, s=s.tolist(), craw=craw.tolist(),
                consts=cst, craw_std=None if cstd is None else cstd.tolist())


# ------------------------------------------------------------------------------------------------ NN3
NN3_TICKS = [r'$\log_{10}e_{\mathrm{bound}}$', r'$\log_{10}\frac{e_{\mathrm{spec}}}{e_{\mathrm{bound}}}$',
             r'$\log_{10}\Delta t$', r'$\log_{10}x_{\max}$', r'$\log_{10}x_{\mathrm{mean}}$', r'$\log_{10}\phi$',
             r'$\log_{10}b_0$', r'$\log_{10}b_1$', r'$\log_{10}b_2$']


def plot_nn3(data_json, apriori_json, manifest, case, out_dir):
    d = json.load(open(data_json))
    M = d['M']
    rows = [r for r in d['rows'] if r.get('y') is not None and all(math.isfinite(v) for v in r['feats'])
            and math.isfinite(r['y'])]
    ap = [a for a in json.load(open(apriori_json))['rows'] if a['case'] == case and float(a['M']) == float(M)]
    assert len(ap) == len(rows), (len(ap), len(rows))
    gap = max(abs(a['y'] - r['y']) for a, r in zip(ap, rows))
    assert gap < 1e-9, gap                                             # the a-priori rows pair with the data rows
    mf = json.load(open(manifest))
    mu_f, sd_f = np.asarray(mf['mu']), np.asarray(mf['sd'])
    t = np.array([r['t'] for r in rows])
    i = int(np.argmax(t))                                              # the LATEST step with a target (29 Oct)
    n_later_dropped = sum(1 for r in d['rows'] if r.get('t') is not None and r['t'] > t[i])
    z = (np.asarray(rows[i]['feats']) - mu_f) / sd_f
    h = float(rows[i]['h'])
    W, H = 14.0, 7.6
    fig = plt.figure(figsize=(W, H))
    top = 0.70
    fig.text(0.27, top + 0.05, r'$\mathbf{INPUTS}$', ha='center', fontsize=15)
    fig.text(0.76, top + 0.05, r'$\mathbf{TARGETS}$', ha='center', fontsize=15)
    fig.add_artist(Line2D([0.525, 0.525], [0.02, top + 0.08], color='0.5', linewidth=1.2, transform=fig.transFigure))
    ax = fig.add_axes([0.06, 0.17, 0.43, top - 0.24])
    bar_panel(ax, list(z), NN3_TICKS, r'$z=(f-\mu_f)/\sigma_f\ \mathrm{at\ the\ shown\ step}$')
    ax2 = fig.add_axes([0.58, 0.17, 0.38, top - 0.24])
    ax2.plot(t, [r['y'] for r in rows], 'k-', linewidth=1.2)
    ax2.plot(t, [a['y_net'] for a in ap], 'k--', linewidth=1.0)
    ax2.axvline(t[i], color='0.6', linewidth=0.8)
    ax2.set_xlabel(r'$t$')
    ax2.set_title(r'$y=\log_{10}(e_{\mathrm{sharp}}/e_{\mathrm{bound}})\ \mathrm{and}\ \hat{y}$', fontsize=12)
    cs = E31_CASES[case]
    extra = (r'\mathrm{steps\ from}\ t_0=%s,\quad \Delta t=%s,\quad \mathrm{shown\ step}\ t=%s'
             % (tex_num(cs['t0']), tex_num(h), tex_num(t[i])))
    lines, stem, mu, pde0 = e31_title_and_name(case, extra, h, '')
    title(fig, lines, mu, fontsize=9, pde0=pde0)
    name = stem + '.png'
    _save(fig, out_dir, name)
    return dict(names=[name], kind='nn3', case=case, M=M, n_rows=len(rows), shown_t=float(t[i]), z=z.tolist(),
                feats=rows[i]['feats'], y=rows[i]['y'], y_net=ap[i]['y_net'], e_sharp=rows[i]['e_sharp'],
                e_bound=rows[i]['e_bound'], pair_gap=gap, split=d.get('split'), dt=h, t_first=float(t.min()),
                n_later_dropped=n_later_dropped, n_rows_file=len(d['rows']))


# ------------------------------------------------------------------------------------------------ captions
MAPPING = (
    "**Layout.** Each case gives three PNGs, one per conserved variable: `_rho` (density), `_rhov` (momentum, the 3-D "
    "vector) and `_E` (total energy). In each, the INPUTS block is on the left and the TARGETS block is the last "
    "column, under their headers and split by a grey line. The variable-independent inputs (diffusivity chi, the "
    "acoustic speed, the constant channels) are repeated in every PNG so each figure is complete. The quantity of "
    "each panel is its title. The boxes have no axes: each is the 64^3 periodic cube [0,1]^3 seen from the corner "
    "(+x, -y, +z), the three outer faces coloured, the octant x >= 1/2, y < 1/2, z >= 1/2 cut away so "
    "the inner faces through the centre show (thin black lines = box and notch edges). Interpolation: gaussian, as "
    "imshow(interpolation='gaussian'): each face plane is resampled {ups} texels per cell per axis with the same kernel "
    "(exp(-2 x^2), support 2 cells, normalised weights; a convex combination of the cell values, so the colour limits "
    "are unchanged), then coloured. The arrows sit at the cell centres.\n\n"
    "**Colours.** rho and E parts: seismic, symmetric about 0, limits +/- the max over the whole cube. Momentum "
    "part: ONE panel, box coloured by the magnitude |(q_x, q_y, q_z)| (viridis from 0), black arrows every 8th cell "
    "(8^3 sites) for the direction, the longest arrow = 0.9 x the arrow spacing; arrows are drawn over the faces. "
    "Positive scalars (chi, max_i a_i, the local numbers): viridis from their min to their max. The acoustic speeds "
    "a_i = |v_i| + c are all positive, so they carry no direction: shown as ONE box of max_i a_i, no arrows.\n\n"
    "**Units.** RAW units on every canvas; the network sees each channel divided by one scalar per field (listed "
    "below: channel = panel / scale). The momentum arrows are raw directions (the per-component scaling of the "
    "network would tilt them). Constant channels are bars. Time step = Delta t throughout.")


def _passed(lst):
    return '; '.join('%s (%s)' % (q['record'], ', '.join(q['reasons'])) for q in lst) or 'none'


def selection_lines(c):
    """the caption's Selection paragraph: which point / case, rung, Delta t, t, pass k, and the records passed over"""
    sel = c.get('selection')
    if not sel:
        return ['Selection: sample mode (selection.json of sample_data), not the per-family end-of-run rule.', '']
    if c['kind'] == 'nn2':
        return ['Selection (%s family): rule = %s. Shown: point %s (val split), rung %s, Delta t = %s, pass k = %d, '
                't = %s; the run ends at T_end = %s; record %s, the latest eligible of the %d records of the run. Newer '
                'records passed over: %s. Val points tried before this one: %s.' % (
                    sel['family'], sel['rule'], c['point'], sel['rung'], g4(c['h']), c['k'], g4(c['t_step']),
                    g4(c['run_T_end']) if c.get('run_T_end') is not None else None, os.path.basename(c['record']),
                    sel['n_records'], _passed(sel['passed_over']),
                    '; '.join('%s (%s)' % (q['point'], q['reason']) for q in sel['points_tried']) or 'none'), '']
    if c['kind'] == 'nn1':
        return ['Selection (%s family): rule = %s. Shown: case %s, dt folder %s (middle of %s), Delta t = %s, '
                't_n = %s, anchor c0 = %d = the latest of %d complete anchors; no rung (NN1 records are per dt '
                'folder; acoustic CFL above) and no pass k (the net acts before the first pass). Newer anchors passed '
                'over: %s. Other cases of the family (latest t_n): %s.' % (
                    sel['family'], sel['rule'], c['case'], sel['dt_folder'], ', '.join(sel['dt_folders']),
                    g4(c['meta']['h']), g4(c['t_n']), sel['c0'], sel['n_anchors'], _passed(sel['passed_over']),
                    '; '.join('%s (t_n = %s)' % (q['case'], g4(q['t_n'])) for q in sel['other_cases']) or 'none'), '']
    return ['Selection (%s family): rule = %s. Shown: case %s, M = %s, Delta t = %s, step t = %s = the latest of the '
            '%d steps with a finite target (run from t = %s; %d later rows of the file without one); no rung and no '
            'pass k (one scalar estimate per accepted step). Other cases of the family (latest t): %s.' % (
                sel['family'], sel['rule'], c['case'], g4(c['M']), g4(c['dt']), g4(c['shown_t']), c['n_rows'],
                g4(c['t_first']), c['n_later_dropped'],
                '; '.join('%s (t = %s)' % (q['case'], g4(q['t_last'])) for q in sel['other_cases']) or 'none'), '']


def write_captions(out_dir, caps):
    L = ['# Captions', '', MAPPING.replace('{ups}', str(UPS)), '']
    for c in caps:
        L.append('## %s' % ', '.join(c['names']))
        L += selection_lines(c)
        if c['kind'] == 'nn2':
            L += ['Pass-correction network (NN2, the g7 port), %s point of the %s family, parameters %s, numbers %s; '
                  'rung %s (acoustic CFL %s at t = 0); Delta t = %s; pass k = %d at t = %s (time third %s of the run); '
                  'q_in = %s (the secant the net is fed); this attempt: accepted %s, reason %r, attempt %r, step fell '
                  'back to sub-steps %s, divergent %s; exact contraction q_exact = %s.' % (
                      c['split'], c['family'], {k_: g4(v) for k_, v in c['params'].items()},
                      {k_: g4(v) for k_, v in c['numbers'].items()}, c.get('rung', 'r1'),
                      g4(c['rung_cfl']) if c.get('rung_cfl') is not None else '1.0', g4(c['h']), c['k'], g4(c['t_step']),
                      c['third'],
                      g4(c['q_in']), c['accepted'], c.get('reason'), c.get('attempt'), c.get('step_fallback'),
                      c.get('divergent'), g4(c['q_exact']) if c.get('q_exact') is not None else None),
                  '',
                  'The NN2 output has 5 channels (rho, rho v_x, rho v_y, rho v_z, E): one correction per conserved '
                  'field. Each PNG shows one variable (its momentum PNG shows the three momentum channels as one '
                  'vector).',
                  '',
                  'INPUTS, first row: d_k = Phi(u_k) - u_k (the Picard increment of pass k), d_{k-1} (that of the '
                  'previous pass), u_k - u_n; second row: chi = kappa(T)/(rho c_v) (the diffusivity of L at u_k), '
                  'max_i a_i with a_i = |v_i| + c (the net sees the three a_i, each divided by its own max), and the 4 '
                  'constant channels (raw log10 Delta t, log10 sigma, log10 C, log10 q, then the same divided by the '
                  'fixed divisors 3, 5, 3, 3 that the code uses without a trained manifest; no trained manifest exists '
                  'yet). TARGETS (last column): top, the Picard target times s: u* - Phi(u_k) = u* - u_k - d_k; bottom, '
                  'the Newton target times s: x_N - d_k = (I - Phi\')^-1 Phi\' d_k, x_N = (I - Phi\'(u_k))^-1 d_k (full '
                  'Jacobian, GMRES rel %s).' % (g4(c['newton_rel']) if c.get('newton_rel') is not None else None),
                  '',
                  'Network scales (per field rho, rho v_x, rho v_y, rho v_z, E): s_d = %s; s_u = %s; target scale '
                  's = max(q_in, 1e-3) s_d = %s; max chi = %s; max a_i (i = x, y, z) = %s. Constants raw = %s; '
                  'fixed-divisor = %s.' % (
                      [g4(v) for v in c['s_d']], [g4(v) for v in c['s_u']], [g4(v) for v in c['s']], g4(c['chi_max']),
                      [g4(v) for v in c['a_max']], [g4(v) for v in c['consts_raw']],
                      [g4(v) for v in c['consts_fixed_div']]),
                  '',
                  'Checks (relative, must be ~0): recomputed s_d vs stored %.1e, s_u vs stored %.1e, channel x s_d vs '
                  'd_k %.1e, Picard target x s vs u* - u_k - d_k %.1e; the title\'s initial condition and kappa0 were '
                  'checked against the point\'s own case JSON. Record: %s.' % (
                      c['checks']['sd_vs_stored'], c['checks']['su_vs_stored'], c['checks']['channel0_4_times_sd'],
                      c['checks']['picard_raw'], c['record'].replace('\\', '/'))]
        elif c['kind'] == 'nn1':
            m = c['meta']
            L += ['Learned starting iterate (NN1), %s, %s split; Delta t = %s (acoustic CFL %s); the step starts at '
                  't_n = %s (anchor %d of the reference, in RK3-step units); no pass index (the net acts once, before '
                  'the first pass).' % (E31_CASES[c['case']]['words'], m.get('split'), g4(m['h']), g4(m['cfl']),
                                        g4(c['t_n']), m['c0']),
                  '',
                  'INPUTS, first row: u_R - u_n (rational predictor), u_Q - u_R (quintic minus rational), '
                  'u_{n-i} - u_{n-i-1} and Delta t f_{n-i}; second row: Delta t (f_{n-i} - f_{n-i-1}), log10 of the '
                  'local conduction number Delta t chi sum_d 4/dx_d^2 (the net sees it /5), the local acoustic number '
                  'Delta t (|v| + c) / min dx, and the 4 FiLM constants c_1 = log10 CFL_max, c_2 = log10 x_max, '
                  'c_3 = log10(|u_Q - u_R|_w / |u_n - u_{n-1}|_w), c_4 = the carried rate p (raw), then c~_1 .. c~_4 = '
                  'the same standardised by the trained manifest\'s mean / std. TARGET (last column): u* - u_R in '
                  'raw units (the net predicts (u* - u_R)/s).',
                  '',
                  'Time levels: the net has u_{n-i} - u_{n-i-1} for i = 0, 1 (u_n - u_{n-1}, u_{n-1} - u_{n-2}), '
                  'Delta t f_{n-i} for i = 0 only (Delta t f_n), and Delta t (f_{n-i} - f_{n-i-1}) for i = 0, 1; each '
                  'kind is shown once, at its most recent level i = 0.',
                  '',
                  'Network scale s (RMS of u_n - u_{n-1} per field, floored) = %s. FiLM constants raw = %s, '
                  'standardised = %s. Record: %s.' % ([g4(v) for v in c['s']], [g4(v) for v in c['craw']],
                                                      None if c['craw_std'] is None else [g4(v) for v in c['craw_std']],
                                                      c['record'].replace('\\', '/'))]
        else:
            L += ['Learned error estimate (NN3), %s, %s split; Delta t = %s; %d accepted steps. SCALAR inputs only '
                  '(no field is stored for this net), so ONE PNG per case (no per-variable split).' % (
                      E31_CASES[c['case']]['words'], c['split'], g4(c['dt']), c['n_rows']),
                  '',
                  'INPUTS: the 9 inputs of the step at t = %s, standardised z = (f - mu_f)/sigma_f with the trained '
                  'manifest: log10 e_bound, log10 e_spec/e_bound, log10 Delta t, log10 x_max, log10 x_mean, log10 '
                  'flatness phi of the ALPHA3 combination, log10 of its spectral shares b0, b1, b2 (dark bars >= 0, '
                  'light < 0). TARGETS: y = log10(e_sharp/e_bound) (solid) over every step of the run, with the net\'s '
                  'output y-hat (dashed) for comparison; the grey line marks the step of the INPUTS panel (y = %s, '
                  'y-hat = %s there). Run-time estimate = e_bound 10^min(0, y-hat).' % (
                      g4(c['shown_t']), g4(c['y']), g4(c['y_net']))]
        if c['kind'] != 'nn2' and E31_CASES[c['case']]['family'] == 'HEATER':
            L += ['', 'Heater: q_h in the title is the case\'s JAX-Fluids custom forcing, written in its case.json on the '
                  'pressure slot: "%s * exp(-r^2 / 0.005)" (r = distance to the centre); the title shows it as a source '
                  'of the energy equation.' % g4(E31_CASES[c['case']]['Aq'])]
        L.append('')
    with open(os.path.join(out_dir, 'CAPTIONS.md'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L))


# ------------------------------------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('sample')
    p.add_argument('--si-root', required=True)
    p.add_argument('--data', required=True, help='the fetched sample_data folder (selection.json + orcd/...)')
    p.add_argument('--est', required=True, help='warm_start_and_learned_estimate/run_20261025 folder')
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    sel = json.load(open(os.path.join(a.data, 'selection.json')))

    def loc(p_):
        return os.path.join(a.data, p_.lstrip('/'))
    n2 = sel['nn2']
    c2 = plot_nn2(a.si_root, loc(n2['record']), loc(n2['meta']), n2['point'], n2['split'], os.path.join(a.out, 'NN2'))
    write_captions(os.path.join(a.out, 'NN2'), [c2])
    n1 = sel['nn1']
    c1 = plot_nn1(a.si_root, loc(n1['record']), loc(n1['model_manifest']) if n1.get('model_manifest') else None,
                  n1['meta']['case'], os.path.join(a.out, 'NN1'))
    write_captions(os.path.join(a.out, 'NN1'), [c1])
    c3 = plot_nn3(os.path.join(a.est, 'json', 'estimate_data', 'KHr_64_M5.json'),
                  os.path.join(a.est, 'json', 'learned_estimate', 'a_priori.json'),
                  os.path.join(a.est, 'models', 'learned_estimate', 'manifest.json'), 'KHr_64', os.path.join(a.out, 'NN3'))
    write_captions(os.path.join(a.out, 'NN3'), [c3])
    print(json.dumps(c2['names'] + c1['names'] + c3['names']))


if __name__ == '__main__':
    main()
