"""X3 lead: verify Sanaa's quoted numbers for pe_pfloor (pure math, float64)."""
import json, numpy as np, os
here=os.path.dirname(os.path.abspath(__file__))
S=json.load(open(os.path.join(here,'../../E27_order4_recovery/results/O1/sets/pe_pfloor.json')))
E=np.array(S['E']);P=np.array(S['P'])
ev=lambda c,x: np.polynomial.polynomial.polyval(x,c)
R=lambda x: ev(P,x)/ev(E,x)
# (1) imaginary axis
y=np.linspace(0,60,600001); a=np.abs(R(1j*y))
above=y[a>1+1e-14]
print("imag axis: |R(iy)|>1 on [%.4f, %.4f]"%(above.min(),above.max()))
i=np.argmax(a); print("peak |R(iy)| = %.6f at y=%.4f"%(a[i],y[i]))
# refine edges
from scipy.optimize import brentq
f=lambda t: abs(R(1j*t))-1
lo=brentq(f,above.min()-1e-3,above.min()+1e-4) if f(above.min()-1e-3)<0 else above.min()
hi=brentq(f,above.max()-1e-4,above.max()+1e-3)
print("edges refined: (%.5f, %.5f)"%(lo,hi))
print("|R(i inf)| -> |P4/E5|*... = 0 (deg P<deg E); |R(i*1e3)|=",abs(R(1e3j)))
# wedge: |R| on rays arg = pi - theta
for th in [80,85,88,89,90]:
    r=np.logspace(-3,4,200001); z=r*np.exp(1j*np.pi*(1-th/180))
    print(" ray at %d deg from neg real axis: max|R|=%.6f"%(th,np.abs(R(z)).max()))
# A(alpha): largest alpha such that |R|<=1 on wedge |arg(-z)|<=alpha
def wedge_max(al):
    r=np.logspace(-3,4,20001); m=0
    for t in np.linspace(0,al,181):
        m=max(m,np.abs(R(r*np.exp(1j*(np.pi-np.deg2rad(t))))).max())
    return m
lo_a,hi_a=0.,90.
for _ in range(30):
    mid=.5*(lo_a+hi_a)
    if wedge_max(mid)<=1+1e-12: lo_a=mid
    else: hi_a=mid
print("A(alpha) angle: alpha = %.3f deg"%lo_a)
# (2) error on (-inf,0]
x=-np.concatenate([np.linspace(0,10,200001),np.logspace(1,6,200001)])
err=R(x)-np.exp(x)
print("sup_{[-1e6,0]} |R-e^x| = %.4e at x=%.4f"%(np.abs(err).max(),x[np.argmax(np.abs(err))]))
xs=-np.concatenate([np.linspace(0,2000,4000001)])
e2=R(xs)-np.exp(xs); print("sup_{[-2000,0]} = %.4e"%np.abs(e2).max())
# local extrema of err
d=np.diff(err); idx=np.where(np.sign(d[1:])!=np.sign(d[:-1]))[0]+1
ext=[(x[k],err[k]) for k in idx if abs(err[k])>1e-9]
print("local extrema of R-e^x (x, err):")
for xx,ee in sorted(ext,key=lambda t:-t[0]): print("   %12.5f  %+.4e"%(xx,ee))
print("R(-inf) = P4/E5 coefficient ratio ->0; R(-1e6)=%.3e"%R(-1e6))
# Taylor conditions at 0
from math import factorial
c=np.polynomial.polynomial.polymul(E,[1/factorial(k) for k in range(12)])[:10]
print("E*exp - P coefficients 0..6:",np.round(c[:7]-np.r_[P,0,0,0][:7],17))
