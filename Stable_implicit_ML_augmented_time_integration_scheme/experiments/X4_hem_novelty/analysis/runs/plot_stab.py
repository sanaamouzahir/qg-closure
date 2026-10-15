import sys; sys.path.insert(0, r"C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/inputs/novelty")
import numpy as np, csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
num=numerators()
def coef(zL,zN):
    E=pev(E_C,zL);P=pev(num['P'],zL);W1=pev(num['W1'],zL);W0=pev(num['W0'],zL);Wm=pev(num['Wm'],zL);Wd=pev(num['Wd'],zL)
    return E-zN*W1-zN*(zL+zN)*Wd, -(P+zN*W0), -zN*Wm
def roots(zL,zN):
    a,b,c=coef(zL,zN); d=np.sqrt(b*b-4*a*c+0j); return (-b+d)/(2*a),(-b-d)/(2*a)
def rho(zL,zN):
    r1,r2=roots(zL,zN); return np.maximum(abs(r1),abs(r2))
zLs=[0,-1,-10,-100,-1e4]
mag=np.logspace(-3,5,2000); y=np.concatenate([-mag[::-1],mag])
fig,axs=plt.subplots(1,5,figsize=(20,4.5)); th=np.linspace(0,2*np.pi,400)
for ax,zL in zip(axs,zLs):
    r1,r2=roots(zL,1j*y)
    ax.plot(np.cos(th),np.sin(th),'k',lw=0.8,label='unit circle')
    ax.plot(r1.real,r1.imag,'.',ms=1.5,label='root 1'); ax.plot(r2.real,r2.imag,'.',ms=1.5,label='root 2')
    ax.set_aspect('equal'); ax.set_title('zL=%g'%zL,fontsize=9); ax.set_xlabel('Re zeta'); ax.set_ylabel('Im zeta'); ax.legend(fontsize=6)
fig.tight_layout(); fig.savefig('plots/root_loci.png',dpi=150); plt.close(fig)
yy=np.logspace(-4,6,6000); yim=np.concatenate([-yy[::-1],yy])
re=-np.geomspace(1e-3,1e5,150); im=np.concatenate([[0],np.geomspace(1e-3,1e5,150)])
ZR,ZI=np.meshgrid(re,im); G=ZR+1j*ZI
def full(zL): return max(rho(zL,1j*yim).max(), rho(zL,G).max()), rho(zL,1j*yim).max(), rho(zL,G).max()
zl=-np.logspace(-4,6,81); rows=[(z,)+full(z) for z in zl]
with open('rho_vs_zL.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['zL','rho_max','rho_imag_axis','rho_lhp_grid']); w.writerows(rows)
z0=full(0.0); print('zL=0: rho_max=%.9f imag=%.9f grid=%.9f'%z0)
a=np.array(rows)
fig,ax=plt.subplots(figsize=(6.5,4.5))
ax.loglog(abs(a[:,0]),a[:,1],label='max over imag axis and LHP grid')
ax.set_xlabel('|zL|'); ax.set_ylabel('max |zeta|'); ax.set_title('Spectral radius vs zL'); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig('plots/rho_vs_zL.png',dpi=150); plt.close(fig)
