"""X3 lead: constrained best (4,5) with E(0)=1, P=trunc4(E e^x) (5 Taylor conds), parameterised by
poles (1 real + 2 complex pairs, as pe_pfloor); also unconstrained (4,5) with free P (10 params).
Minimises sup_{(-inf,0]}|P/E-e^x| by Nelder-Mead on log(sup) over a dense mapped grid. float64."""
import json, os, numpy as np
from math import factorial
from scipy.optimize import minimize
here=os.path.dirname(os.path.abspath(__file__))
S=json.load(open(os.path.join(here,'../../E27_order4_recovery/results/O1/sets/pe_pfloor.json')))
ev=lambda c,x: np.polynomial.polynomial.polyval(x,c)
ex=np.array([1/factorial(k) for k in range(6)])
xg=-np.concatenate([np.linspace(0,30,6001),np.logspace(np.log10(30),6,3001)])
def E_of(q):
    r,a1,b1,a2,b2=q; E=np.array([1.0])
    E=np.polynomial.polynomial.polymul(E,[1,-1/r])
    for a,b in ((a1,b1),(a2,b2)):
        p=a+1j*b; E=np.polynomial.polynomial.polymul(E,np.real(np.polynomial.polynomial.polymul([1,-1/p],[1,-1/np.conj(p)])))
    return E
def supc(q):
    E=E_of(q); P=np.polynomial.polynomial.polymul(E,ex)[:5]
    d=ev(E,xg)
    if np.any(d<=0): return 1e3
    return np.abs(ev(P,xg)/d-np.exp(xg)).max()
q0=np.array([4.157020644472195,1.112756461670451,5.139273716300031,3.449532353441982,2.5053971978458396])
print("pe_pfloor sup on grid: %.4e"%supc(q0))
best=(supc(q0),q0); rng=np.random.default_rng(0)
for trial in range(12):
    qs=best[1]*(1+0.3*rng.standard_normal(5)) if trial else q0
    r=minimize(lambda q: np.log(supc(q)),qs,method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-10,'fatol':1e-12})
    r=minimize(lambda q: np.log(supc(q)),r.x,method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-12,'fatol':1e-13})
    v=supc(r.x)
    if v<best[0]: best=(v,r.x); print(" trial %d: %.5e  poles r=%.4f, %.4f±%.4fi, %.4f±%.4fi"%((trial,v)+tuple(r.x)))
v,q=best; E=E_of(q); P=np.polynomial.polynomial.polymul(E,ex)[:5]
e=ev(P,xg)/ev(E,xg)-np.exp(xg); d=np.diff(e); k=np.where(np.sign(d[1:])!=np.sign(d[:-1]))[0]+1
print("CONSTRAINED best found: sup=%.4e ; ratio pe_pfloor/best = %.2f"%(v,supc(q0)/v))
print(" extrema:",["%.3g:%+.3e"%(xg[i],e[i]) for i in k if abs(e[i])>1e-2*v])
print(" E =",E.tolist())
y=np.linspace(0,50,200001); print(" max|R(iy)| = %.4f"%np.abs(ev(P,1j*y)/ev(E,1j*y)).max())
# dense re-check of the winner and of pe_pfloor
xg=-np.concatenate([np.linspace(0,30,300001),np.logspace(np.log10(30),7,100001)])
print("DENSE: pe_pfloor %.5e   constrained best %.5e   ratio %.2f"%(supc(q0),supc(q),supc(q0)/supc(q)))
