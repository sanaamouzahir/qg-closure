"""E27 O1 probe (negative result): can the step (same data N_{n-1}, N_n, N_{n+1}, Ndot_{n+1}, u_n) be exact on QUARTIC-in-time
solutions for every x (E D_J == 0, J = 0..4, E free)?  Joint homogeneous linear system in (E, P, numerators)."""
import numpy as np, o1_design as D, a2_scalar as A2, json
def joint_pe(d, Jmax, degs=None, dd=None):
    # unknowns: E (d+1), P, n1, nn, nm, nd ; homogeneous identities E*D_J == 0, J=0..Jmax, plus e0 = 1
    if degs is None: degs=(d, d-1, d-1, d-1, d-1, d-2)
    sizes=[k+1 for k in degs]; off=np.cumsum([0]+sizes); nz=off[-1]
    rows=[];rhs=[]
    for J in range(Jmax+1):
        d0=1.0 if J==0 else 0.0; d1_=1.0 if J==1 else 0.0
        cm=(J*(-1.0)**(J-1) if J>0 else 0.0)
        polys={0:[1.0],1:[-d0],2:[-J,1.0],3:[-d1_,d0],4:[-cm,(-1.0)**J],5:[-J*(J-1),J]}
        for k in range(d+3):
            r=np.zeros(nz)
            for b in range(6):
                for i in range(sizes[b]):
                    for j,fj in enumerate(polys[b]):
                        if i+j==k: r[off[b]+i]+=fj
            rows.append(r); rhs.append(0.0)
    r=np.zeros(nz); r[0]=1; rows.append(r); rhs.append(1.0)
    A=np.array(rows); b=np.array(rhs)
    z=np.linalg.lstsq(A,b,rcond=None)[0]
    sv=np.linalg.svd(A,compute_uv=False)
    S={}
    for bb,nm in enumerate(("E","P","Wnp1","Wn","Wnm1","Wd")): S[nm]=list(z[off[bb]:off[bb]+sizes[bb]])
    return S, np.linalg.norm(A@z-b), nz, np.linalg.matrix_rank(A), sv[-3:]
for d in (5,6,7):
    S,res,nz,rk,sv=joint_pe(d,4)
    print("d",d,"res %.1e unknowns %d rank %d"%(res,nz,rk), "smallest sv",sv)
    if res<1e-10:
        print("  E roots", np.roots(S["E"][::-1]))
        print("  x0", [S[k][0] for k in ("Wnp1","Wn","Wnm1","Wd")])
        xs=np.array([-0.5,-2,-10,-50,-600,-2000.]); dd=D.defects(S,xs)
        print("  R=P/E",dd["w"]["R"]," e^x",np.exp(xs)); print("  D5", D.D_of(dd["w"],xs,5) if hasattr(D,'D_of') else None)
        json.dump(S, open(__import__('os').path.join(D.OUT, 'quartic_probe_d%d.json' % d), 'w', newline=chr(10)))
