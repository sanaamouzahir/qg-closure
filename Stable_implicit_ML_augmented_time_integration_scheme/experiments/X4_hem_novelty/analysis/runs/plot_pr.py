import sys; sys.path.insert(0, r"C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/inputs/novelty")
import numpy as np, csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from c2_pr_scaling import run
lamNs = -np.logspace(0,7,36); hs=[0.1,0.05,0.025]; S=['HER','EAM4','RAT','EAM3']
rows=[]
for h in hs:
    for l in lamNs:
        rows.append([h,l,1/(h*abs(l))]+[run(s,0.0,l,h,T=2.0) for s in S])
with open('pr_err_vs_eps.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['h','lamN','eps']+S); w.writerows(rows)
R=np.array(rows); cols={0.1:'C0',0.05:'C1',0.025:'C2'}; ls={'HER':'-','EAM4':'--'}
for scaled,name in [(False,'pr_err_vs_eps.png'),(True,'pr_scaled.png')]:
    fig,ax=plt.subplots(figsize=(6.5,4.5))
    for h in hs:
        m=R[:,0]==h
        for s in ['HER','EAM4']:
            y=R[m,3+S.index(s)]; y=y/h**5 if scaled else y
            y=np.where(y>0,y,np.nan)
            ax.loglog(R[m,2],y,ls[s],color=cols[h],label='%s h=%g'%(s,h))
    ax.set_xlabel('eps = 1/(h|lamN|)'); ax.set_ylabel('error / h^5' if scaled else 'error at T=2')
    ax.set_title('Prothero-Robinson, scaled' if scaled else 'Prothero-Robinson error vs eps'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig('plots/'+name,dpi=150); plt.close(fig)
