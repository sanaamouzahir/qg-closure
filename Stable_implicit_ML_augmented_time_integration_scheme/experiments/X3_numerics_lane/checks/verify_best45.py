"""X3 lead: plausibility of best (4,5) on (-inf,0]: constrained (5 Taylor conds) and unconstrained.
Epigraph minimax by SLSQP on a mapped grid, then dense re-evaluation. Pure math, float64."""
import json, os, numpy as np
from math import factorial
from scipy.optimize import minimize
here=os.path.dirname(os.path.abspath(__file__))
S=json.load(open(os.path.join(here,'../../E27_order4_recovery/results/O1/sets/pe_pfloor.json')))
E0=np.array(S['E']); P0=np.array(S['P'])
ev=lambda c,x: np.polynomial.polynomial.polyval(x,c)
ex=np.array([1/factorial(k) for k in range(6)])
def P_of(E): return np.polynomial.polynomial.polymul(E,ex)[:5]
s=np.linspace(0,1,3001)[:-1]; xg=-np.tan(0.5*np.pi*s)**2*4  # (-inf,0]
xd=-np.concatenate([np.linspace(0,50,500001),np.logspace(np.log10(50),7,200001)])
def err(P,E,x): return ev(P,x)/ev(E,x)-np.exp(x)
def solve(constrained, iters=6):
    E=E0.copy(); P=P0.copy(); x=xg.copy()
    for it in range(iters):
        if constrained:
            z0=np.r_[E[1:],np.abs(err(P,E,x)).max()]
            def e(z): E_=np.r_[1,z[:5]]; return err(P_of(E_),E_,x)
        else:
            z0=np.r_[P,E[1:],np.abs(err(P,E,x)).max()]
            def e(z): return err(z[:5],np.r_[1,z[5:10]],x)
        sc=1e4
        cons=[{'type':'ineq','fun':lambda z: sc*(z[-1]-e(z))},{'type':'ineq','fun':lambda z: sc*(z[-1]+e(z))}]
        r=minimize(lambda z: sc*z[-1],z0,constraints=cons,method='SLSQP',options={'maxiter':500,'ftol':1e-14})
        z=r.x
        if constrained: E=np.r_[1,z[:5]]; P=P_of(E)
        else: P=z[:5]; E=np.r_[1,z[5:10]]
        # add dense worst points to grid
        ed=err(P,E,xd); top=xd[np.argsort(-np.abs(ed))[:50]]; x=np.unique(np.r_[x,top])
    ed=err(P,E,xd)
    roots=np.roots(E[::-1])
    return P,E,np.abs(ed).max(),roots,ed
for c in (True,False):
    P,E,m,rt,ed=solve(c)
    d=np.diff(ed); k=np.where(np.sign(d[1:])!=np.sign(d[:-1]))[0]+1
    ext=sorted([(xd[i],ed[i]) for i in k if abs(ed[i])>1e-3*m],key=lambda t:-t[0])
    print("constrained(5 Taylor)" if c else "unconstrained (4,5)", " sup err = %.4e"%m)
    print("  E =",E.tolist()); print("  poles:",np.round(rt,4))
    print("  extrema:",["%.3g:%+.3e"%t for t in ext])
