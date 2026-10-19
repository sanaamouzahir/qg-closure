"""bench1d/stability.py — F1: two-parameter stability regions of the split schemes on u' = (lamL + lamN) u, computed by
running each scheme's OWN step() on the scalar problem (the same code path as the PDE runs). For a k-step scheme the
step is linear in the history: k unit-history runs give the companion matrix; stable iff its spectral radius <= 1."""
import numpy as np, sys, pickle, time
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import DenseExact
from problems import Linear2
from schemes import REGISTRY
from plots import FAMILY_COLOR, FAMILY_OF, FAMILY_LS, LABEL, MARKERS, _style, MUTED, TXT

def amplification(name, zL, zN):
    """spectral radius of the one-step map of scheme 'name' on u' = (zL + zN) u with h = 1."""
    p = Linear2(zL, zN, T=1.0); s = REGISTRY[name](p, backend=DenseExact)
    k = s.nhist + 1
    cols = []
    for j in range(k):
        s = REGISTRY[name](p, backend=DenseExact)     # a fresh instance per unit history (schemes cache f at the history times)
        hist = []
        for m in range(k):
            e = np.array([1.0 + 0.0j]) if m == j else np.array([0.0 + 0.0j])
            hist.append((float(m - (k - 1)), e))
        s.hist = hist
        try:
            u1 = s.step(0.0, 1.0)
        except Exception:
            return np.inf
        if not np.all(np.isfinite(u1)): return np.inf
        cols.append(complex(u1[0]))
    if k == 1: return abs(cols[0])
    C = np.zeros((k, k), dtype=complex); C[0, :] = cols[::-1]      # u_{n+1} = sum_j a_j u_{n+1-j}: row 0 = [a_1 ... a_k]
    for i in range(1, k): C[i, i - 1] = 1.0
    return max(abs(np.linalg.eigvals(C)))

def region(name, zL, re_rng, im_rng, nre=121, nim=81):
    re = np.linspace(*re_rng, nre); im = np.linspace(*im_rng, nim)
    R = np.empty((nim, nre))
    for i, y in enumerate(im):
        for j, x in enumerate(re):
            R[i, j] = amplification(name, zL, complex(x, y))
    return re, im, R

SCHEMES = ['SBDF2', 'ARK3', 'ETDRK4', 'EAB3', 'EAM4', 'HEM2', 'rHEM2-E5', 'rHEM2-E3', 'ROS3P', 'SDIRK3', 'BDF4', 'EXPRB43', 'Enright2', 'SSPRK3']   # 16 Oct: + the 3rd/4th-order implicit and exponential-Rosenbrock schemes

def compute_all(zLs=(-1.0, -10.0, -100.0, -1000.0), out='F1_regions.pkl'):
    import os
    data = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
    for zL in zLs:
        span = max(4.0, 1.5 * abs(zL)); re_rng = (-span - 4.0, span + 4.0); im_rng = (0.0, span + 4.0)
        for name in SCHEMES:
            if (zL, name) in data: continue
            t0 = time.time(); re, im, R = region(name, zL, re_rng, im_rng); data[(zL, name)] = (re, im, R)
            print(f"  zL={zL:7.1f} {name:9s} done in {time.time()-t0:.0f}s; stable fraction {np.mean(R <= 1 + 1e-9):.2f}", flush=True)
            pickle.dump(data, open(out, 'wb'))
    return data

def fig_regions(data, zLs=(-1.0, -10.0, -100.0, -1000.0), out='F1_regions.png'):
    fig, axes = plt.subplots(1, len(zLs), figsize=(4.2 * len(zLs), 4.6), dpi=160)
    for ax, zL in zip(axes, zLs):
        if (zL, 'rHEM2-E3') in data:     # light fill of OUR stable set, so the reader sees which side is stable
            re, im, R = data[(zL, 'rHEM2-E3')]
            for sgn in (1, -1):
                ax.contourf(re, sgn * im, (R <= 1 + 1e-9).astype(float), levels=[0.5, 1.5], colors=[FAMILY_COLOR['ours']], alpha=0.10)
        for name in SCHEMES:
            if (zL, name) not in data: continue
            re, im, R = data[(zL, name)]; fam = FAMILY_OF[name]
            ax.contour(re, im, R, levels=[1.0 + 1e-9], colors=[FAMILY_COLOR[fam]], linewidths=[2.2 if fam == 'ours' else 1.3], linestyles=[FAMILY_LS[fam]])
            ax.contour(re, -im, R, levels=[1.0 + 1e-9], colors=[FAMILY_COLOR[fam]], linewidths=[2.2 if fam == 'ours' else 1.3], linestyles=[FAMILY_LS[fam]])
        ax.axvline(-zL, color=TXT, lw=1.0, ls=(0, (3, 2))); ax.text(-zL, ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] > 0 else 0, r'  $\mathrm{Re}(z_L+z_N)=0$', fontsize=7, color=TXT, va='top', rotation=90)
        ax.axhline(0, color=MUTED, lw=0.5); ax.axvline(0, color=MUTED, lw=0.5)
        ax.set_title(f'$z_L = {zL:g}$', fontsize=10); ax.set_xlabel(r'$\mathrm{Re}\,z_N$'); _style(ax)
    axes[0].set_ylabel(r'$\mathrm{Im}\,z_N$')
    handles = [plt.Line2D([], [], color=FAMILY_COLOR[FAMILY_OF[s]], ls=FAMILY_LS[FAMILY_OF[s]], lw=2.2 if FAMILY_OF[s] == 'ours' else 1.3, label=LABEL.get(s, s)) for s in SCHEMES]
    fig.legend(handles=handles, loc='lower center', ncol=len(SCHEMES), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(r"F1 — stability boundaries $\max|\zeta|=1$ in the $z_N$ plane at fixed real $z_L$. Light blue: the stable set of rHEM$_2$ ($E_3$) — everything left of the dashed line $\mathrm{Re}(z_L+z_N)=0$ (the unsplit problem's boundary), the blue island beyond it is unstable."
                 "\nFor the schemes explicit in $N$ (SBDF2, ARK3, ETDRK4, exp-AB3) the closed curves enclose their stable sets, which shrink relative to $|z_L|$; exp-AM4 is unbounded but not lossless.", fontsize=8.5, x=0.5, y=1.03)
    fig.tight_layout(); fig.savefig(out, bbox_inches='tight'); plt.close(fig)

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'plot':
        data = pickle.load(open('F1_regions.pkl', 'rb')); fig_regions(data); print('F1 written')
    else:
        # sanity: a few known values
        print("SBDF2 zL=0, zN=-0.5 (AB2-like):", amplification('SBDF2', 0.0, -0.5), " zN=-1.5:", amplification('SBDF2', 0.0, -1.5))
        print("rHEM2-E3 zL=-10: zN=+9.9 ->", amplification('rHEM2-E3', -10.0, 9.9), " zN=+10.5 ->", amplification('rHEM2-E3', -10.0, 10.5), " zN=20 ->", amplification('rHEM2-E3', -10.0, 20.0))
        print("ARK3 zL=-10: zN=-1 ->", amplification('ARK3', -10.0, -1.0), " zN=-5 ->", amplification('ARK3', -10.0, -5.0))
        compute_all()
