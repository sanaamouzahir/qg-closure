"""Sample figures for the four conventions (PLOT_CONVENTIONS_TEST.md).
F-S is computed from the real coefficients (no mock). F-M, F-E, F-D use fake but self-consistent ladders and carry a mock tag."""
import sys, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, '/home/claude/pkg/HighOrderIntegration')
from HighOrderIntegration.integrators.sanaa.coefficients import HEM3
OUT = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5,
                     'legend.fontsize': 8, 'axes.linewidth': 0.8, 'savefig.dpi': 220})
HUE = {'SANAA5-ML': '#1f77b4', 'ARK3': '#ff7f0e', 'ARK3-NI': '#9467bd', 'ETDRK4': '#2ca02c', 'EXPRB43': '#e377c2',
       'ROS3P': '#8c564b', 'SDIRK3': '#17becf', 'BDF4': '#d62728', 'SSPRK3': '#bcbd22'}
LW = {k: 1.4 for k in HUE}; LW['SANAA5-ML'] = 2.6
ORDER = ['SANAA5-ML', 'ARK3', 'ARK3-NI', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'BDF4', 'SSPRK3']
def mock_tag(fig): fig.text(0.995, 0.995, 'MOCK DATA', ha='right', va='top', fontsize=7, color='0.55')
def legend(ax, names, **kw):
    names = [n for n in names if n in getattr(ax, '_present', names)]
    ax.legend([Line2D([0], [0], color=HUE[n], lw=LW[n]) for n in names], names, frameon=False, **kw)

# ============================================================ F-S: stability regions (real coefficients) ================
E, P, EW1, EW0, EWd = (np.array(HEM3[k]) for k in ('E', 'P', 'EW1', 'EW0', 'EWd')); EWm1, EWm2 = HEM3['EWm1'][0], HEM3['EWm2'][0]
pv = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))
def maxroot_poly(coefs):
    """coefs: list of arrays (highest degree first), same shape -> max |root| per point via batched companion matrices"""
    a = np.stack([np.broadcast_to(c, coefs[0].shape) for c in coefs], -1).astype(complex); d = a.shape[-1] - 1
    C = np.zeros(a.shape[:-1] + (d, d), complex); C[..., 1:, :-1] = np.eye(d - 1)
    C[..., 0, :] = -a[..., 1:] / a[..., :1]          # companion of a0 z^d + a1 z^{d-1} + ... + ad (numpy.roots convention)
    return np.abs(np.linalg.eigvals(C)).max(-1)
def sanaa5(x, s):
    return maxroot_poly([pv(E, x) - s * pv(EW1, x) - s * (x + s) * pv(EWd, x), -(pv(P, x) + s * pv(EW0, x)), -s * EWm1 * np.ones_like(s), -s * EWm2 * np.ones_like(s)])
def ark3(x, s):
    g = 0.4358665215; b1 = -1.5 * g * g + 4 * g - 0.25; b2 = 1.5 * g * g - 5 * g + 1.25
    AI = [[0, 0, 0, 0], [0, g, 0, 0], [0, (1 - g) / 2, g, 0], [0, b1, b2, g]]
    AE = [[0, 0, 0, 0], [g, 0, 0, 0], [0.3212788860, 0.3966543747, 0, 0], [-0.105858296, 0.5529291479, 0.5529291479, 0]]
    b = [0, b1, b2, g]; U = [np.ones_like(s)]
    for i in range(1, 4):
        rhs = 1 + sum(AE[i][j] * s * U[j] for j in range(i)) + sum(AI[i][j] * x * U[j] for j in range(1, i)); U.append(rhs / (1 - g * x))
    return np.abs(1 + sum(b[i] * (s + x) * U[i] for i in range(4)))
def phis(z):
    ez = np.exp(z); p1 = (ez - 1) / z; p2 = (ez - 1 - z) / z ** 2; p3 = (ez - 1 - z - z ** 2 / 2) / z ** 3; return ez, p1, p2, p3
def etdrk4(x, s):
    e0h, p1h, p2h, _ = phis(x / 2); e0, p1, p2, p3 = phis(x); Nn = s
    a = e0h + 0.5 * p1h * Nn; Na = s * a; b = a + p2h * (Na - Nn); Nb = s * b
    c = e0 + p1 * Nn + 2 * p2 * (Nb - Nn); Nc = s * c
    return np.abs(e0 + (p1 - 3 * p2 + 4 * p3) * Nn + 2 * (p2 - 2 * p3) * (Na + Nb) + (4 * p3 - p2) * Nc)
def exprb43(x, s): return np.where((x + s).real <= 0, 0.5, 1.5)
def ros3p(x, s):
    z = x + s; g = 7.886751345948129e-01; a = [[0, 0, 0], [1.267949192431123, 0, 0], [1.267949192431123, 0, 0]]
    cc = [[0, 0, 0], [-1.607695154586736, 0, 0], [-3.464101615137755, -1.732050807568877, 0]]; b = [2.0, 0.5773502691896258, 0.4226497308103742]
    K = []
    for i in range(3):
        Ui = 1 + sum(a[i][j] * K[j] for j in range(i)); rhs = z * Ui + sum(cc[i][j] * K[j] for j in range(i)); K.append(rhs / (1 / g - z))
    return np.abs(1 + sum(b[i] * K[i] for i in range(3)))
def sdirk3(x, s):
    z = x + s; g = 0.4358665215084590; b1 = -(6 * g * g - 16 * g + 1) / 4; b2 = (6 * g * g - 20 * g + 5) / 4
    A = [[g, 0, 0], [(1 - g) / 2, g, 0], [b1, b2, g]]; F = []
    for i in range(3):
        base = 1 + sum(A[i][j] * F[j] for j in range(i)); U = base / (1 - g * z); F.append(z * U)
    return np.abs(1 + b1 * F[0] + b2 * F[1] + g * F[2])
def bdf4(x, s):
    z = x + s; o = np.ones_like(z); return maxroot_poly([25 / 12 - z, -4 * o, 3 * o, -4 / 3 * o, 0.25 * o])
def ssprk3(x, s): z = x + s; return np.abs(1 + z + z ** 2 / 2 + z ** 3 / 6)
REGION = {'SANAA5-ML': sanaa5, 'ARK3': ark3, 'ETDRK4': etdrk4, 'EXPRB43': exprb43, 'ROS3P': ros3p, 'SDIRK3': sdirk3, 'BDF4': bdf4, 'SSPRK3': ssprk3}

def fig_S(n=301):
    zLs = [-1.0, -10.0, -100.0, -1000.0]; names = list(REGION)
    fig, axes = plt.subplots(len(names), len(zLs), figsize=(10.5, 2.3 * len(names)), constrained_layout=True)
    for j, zL in enumerate(zLs):
        a = abs(zL); re = np.linspace(-2 * a, 2 * a, n); im = np.linspace(-4 * a, 4 * a, 2 * n); R, I = np.meshgrid(re, im); s = R + 1j * I; x = zL * np.ones_like(s)
        rho_s = sanaa5(x, s)
        for i, nm in enumerate(names):
            ax = axes[i, j]; rho = REGION[nm](x, s); ax.contourf(R, I, (rho <= 1.0 + 1e-9).astype(float), levels=[0.5, 1.5], colors=[HUE[nm]], alpha=0.35)
            ax.contour(R, I, rho, levels=[1.0], colors=[HUE[nm]], linewidths=0.9)
            ax.axvline(a, color='k', ls='--', lw=0.7)                                # Re(z_L + z_N) = 0  <=>  Re z_N = -z_L
            if nm != 'SANAA5-ML': ax.contour(R, I, rho_s, levels=[1.0], colors=[HUE['SANAA5-ML']], linestyles='--', linewidths=0.9)
            ax.set_xlim(re[0], re[-1]); ax.set_ylim(im[0], im[-1]); ax.tick_params(labelsize=7)
            if i == 0: ax.set_title(rf'$z_L={zL:g}$')
            if j == 0: ax.set_ylabel(rf'$\mathrm{{Im}}\,z_N$'); ax.text(-0.42, 0.5, nm, transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=8.5, color=HUE[nm])
            if i == len(names) - 1: ax.set_xlabel(r'$\mathrm{Re}\,z_N$')
    fig.savefig(f'{OUT}/F-S_sample.png'); plt.close(fig)

# ============================================================ mock ladders for F-M, F-E, F-D ============================
T = 0.3
def sigma_of(M, kmax): return 4 * kmax / (2 * np.pi / M) ** 2
SCHEME = {   # order p, error constant c (err = c h^p), cost per step (C5), start-up cost, stability model
    'SANAA5-ML': dict(p=5, c=3.0e2, cps=25.0, start=800.0, stab='cap'),
    'ARK3':      dict(p=3, c=8.0e1, cps=23.0, start=90.0, stab='imex', K=78.0),
    'ARK3-NI':   dict(p=3, c=6.0e1, cps=38.0, start=110.0, stab='cap'),
    'ETDRK4':    dict(p=4, c=2.0e2, cps=48.0, start=100.0, stab='imex', K=620.0),
    'EXPRB43':   dict(p=4, c=1.5e2, cps=55.0, start=110.0, stab='imex', K=1100.0),
    'ROS3P':     dict(p=3, c=1.2e3, cps=20.0, start=60.0, stab='cap'),
    'SDIRK3':    dict(p=3, c=2.5e2, cps=70.0, start=150.0, stab='cap'),
    'BDF4':      dict(p=4, c=1.2e3, cps=30.0, start=120.0, stab='cap'),
    'SSPRK3':    dict(p=3, c=2.0e1, cps=3.0, start=0.0, stab='explicit'),
}
def ladder(nm, M, kmax=10.0, Nmin=4, Nmax=2 ** 15, floor=1e-9, currency=5.0):
    d = SCHEME[nm]; sig = sigma_of(M, kmax); rows = []
    dtmax = {'cap': T / 4, 'imex': d.get('K', 1) / sig, 'explicit': 2.51 / sig}[d['stab']]
    N = Nmin; nstable = 0
    while N <= Nmax:
        h = T / N; stable = h <= dtmax * 1.0001
        err = d['c'] * h ** d['p'] * (1 + 0.3 * np.sin(3.1 * np.log(N)))         # a wobble so curves are not straight lines
        cps = d['cps'] if currency == 5 else d['cps'] - 0.8 * (d['cps'] - 3) * (nm != 'SSPRK3')   # 1-D price: solves at 1 f
        cost = N * cps + d['start'] * (currency / 5)
        rows.append(dict(N=N, dt=h, err=err if stable else np.inf, stable=stable, cost=cost))
        if stable:
            nstable += 1
            if err <= floor and nstable >= 2: break
        N *= 2
    return rows, dtmax
def cost_at(rows, target):
    st = sorted([r for r in rows if r['stable']], key=lambda r: r['dt'], reverse=True)
    if not st: return None, 'unstable'
    if st[0]['err'] <= target: return st[0]['cost'], ('cap' if abs(st[0]['dt'] - T / 4) < 1e-12 else 'stability-limited')
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb, lt = np.log(a['err']), np.log(b['err']), np.log(target); w = (la - lt) / (la - lb)
            return float(np.exp((1 - w) * np.log(a['cost']) + w * np.log(b['cost']))), 'interp'
    return None, 'not reached'
def dt_at(rows, target):
    st = sorted([r for r in rows if r['stable']], key=lambda r: r['dt'], reverse=True)
    if not st or st[-1]['err'] > target: return None
    if st[0]['err'] <= target: return st[0]['dt']
    for a, b in zip(st[:-1], st[1:]):
        if a['err'] > target >= b['err']:
            la, lb, lt = np.log(a['err']), np.log(b['err']), np.log(target); w = (la - lt) / (la - lb); return float(np.exp((1 - w) * np.log(a['dt']) + w * np.log(b['dt'])))
TITLE_F1 = r'$u_t=(\kappa_0u^3u_x)_x+S\,g(x)\,(1-e^{-t/\tau})$'
TITLE_F2 = r'$u_t=(\kappa_0u^3u_x)_x,\ u_0=1+A\,g(x)$'
TARGETS = (1e-3, 1e-6, 1e-8)

def fig_M(currency=5):
    Ms = [128, 256, 512, 1024, 2048, 4096]; fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True, constrained_layout=True)
    for ax, tgt in zip(axes, TARGETS):
        for nm in ORDER:
            xs, ys, how = [], [], []
            for M in Ms:
                if nm in ('ETDRK4', 'EXPRB43') and M > 512: continue
                rows, _ = ladder(nm, M, currency=currency); v, h = cost_at(rows, tgt)
                xs.append(M); ys.append(v if v else np.nan); how.append(h)
            xs, ys = np.array(xs, float), np.array(ys, float)
            # solid where set by accuracy, dashed where stability-limited (segment style follows its left point)
            if np.isfinite(ys).any(): ax._present = getattr(ax, '_present', []) + [nm]
            for k in range(len(xs)):
                if np.isnan(ys[k]): continue
                nxt = k + 1 < len(xs) and not np.isnan(ys[k + 1]); prv = k > 0 and not np.isnan(ys[k - 1])
                if nxt: ax.plot(xs[k:k + 2], ys[k:k + 2], color=HUE[nm], lw=LW[nm], ls='--' if how[k] == 'stability-limited' else '-', solid_capstyle='round')
                elif not prv: ax.plot([xs[k] / 1.12, xs[k] * 1.12], [ys[k], ys[k]], color=HUE[nm], lw=LW[nm], ls='--' if how[k] == 'stability-limited' else '-')   # isolated point: short tick
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms]); ax.minorticks_off()
        ax.set_xlabel(r'$M$'); ax.set_title(rf'$\|e\|=10^{{{int(np.log10(tgt))}}}$')
    axes[0].set_ylabel(rf'$C_{{{currency:.0f}}}$'); axes[-1]._present = sorted(set(sum([getattr(a, '_present', []) for a in axes], [])), key=ORDER.index); legend(axes[-1], ORDER, loc='upper left', bbox_to_anchor=(1.02, 1.0), ncol=1)
    fig.suptitle(TITLE_F1[:-1] + r',\ S=50,\ \kappa_0=1$', fontsize=10); mock_tag(fig)
    fig.savefig(f'{OUT}/F-M_sample_C{currency:.0f}.png'); plt.close(fig)

def fig_E(M=128, currency=5):
    fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True)
    for nm in ORDER:
        if nm in ('ETDRK4', 'EXPRB43') and M > 512: continue
        rows, _ = ladder(nm, M, currency=currency); st = [r for r in rows if r['stable']]
        if st: ax._present = getattr(ax, '_present', []) + [nm]
        ax.plot([r['err'] for r in st], [r['cost'] for r in st], color=HUE[nm], lw=LW[nm])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\|e\|$'); ax.set_ylabel(rf'$C_{{{currency:.0f}}}$')
    ax.set_title(TITLE_F1[:-1] + rf',\ M={M}$'); legend(ax, ORDER, loc='upper right'); mock_tag(fig)
    fig.savefig(f'{OUT}/F-E_sample_M{M}_C{currency:.0f}.png'); plt.close(fig)

def fig_D():
    settings = [('F1', 10.0, [128, 256, 512, 1024, 2048, 4096]), ('F1', 125.0, [128, 256, 512, 1024, 2048, 4096]), ('F2', 64.0, [128, 256, 512, 1024])]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharex=True, sharey=True, constrained_layout=True)
    sig_all = np.logspace(4, 8.5, 50); axes[0].plot(sig_all, 2.51 / sig_all, color='0.6', lw=0.8)
    for nm in ORDER:
        for fam, kmax, Ms in settings:
            sig = np.array([sigma_of(M, kmax) for M in Ms]); rows = [ladder(nm, M, kmax) for M in Ms]
            dtm = np.array([r[1] for r in rows]); axes[0].plot(sig, dtm, color=HUE[nm], lw=LW[nm])
            for ax, tgt in zip(axes[1:], TARGETS):
                d = np.array([dt_at(r[0], tgt) or np.nan for r in rows], float); ax.plot(sig, d, color=HUE[nm], lw=LW[nm])
    axes[0].set_ylabel(r'$\Delta t_{\max}$'); axes[0].set_title(r'$\Delta t_{\max}$')
    for ax, tgt in zip(axes[1:], TARGETS): ax.set_title(rf'$\Delta t\,(\|e\|=10^{{{int(np.log10(tgt))}}})$'); ax.set_ylabel(r'$\Delta t$')
    for ax in axes: ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'$\sigma=\max_t 4\kappa_{\max}/\Delta x^2$')
    axes[0]._present = ORDER; legend(axes[0], ORDER, loc='lower left', fontsize=7); axes[0].set_xlim(8e3, 4e8); fig.suptitle(TITLE_F1 + '  ;  ' + TITLE_F2, fontsize=10); mock_tag(fig)
    fig.savefig(f'{OUT}/F-D_sample.png'); plt.close(fig)

if __name__ == '__main__':
    fig_S(); print('F-S done'); fig_M(5); fig_M(1); print('F-M done'); fig_E(128); fig_E(2048); print('F-E done'); fig_D(); print('F-D done')
