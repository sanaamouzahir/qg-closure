import time, numpy as np, remedies as R
G, SF, EU = R.G, R.SF, R.EU
N=128; dx=1/N; x=(np.arange(N)+.5)*dx
def st(t, w=0.05):
    xx=(x-0.3*t)%1.0; dd=np.minimum(abs(xx-.5),1-abs(xx-.5))
    return EU.cons(1+0.2*np.exp(-(dd/w)**2),0.3*np.ones(N),0.6*np.ones(N))
dt=1.0*dx/0.3
un2,un1,un=st(-2*dt),st(-dt),st(0)
fn2,fn1,fn=[EU.f_euler(v,dx) for v in (un2,un1,un)]
uref=G.rk3_to(un.copy(),dt,dx,1.56)
R.use_tight_a(True)
base=G.with_predictor(SF.make_step_g('un'),'tauP1e-3')(un,un1,fn,fn1,dt,dx,mfloor=1.0).run()[0]
for a in R.ARMS:
    t=time.time()
    S=R.with_pred(R.ARMS[a],'tauP1e-3',G.TIGHT)
    u,f,i=S(un,un1,fn,fn1,dt,dx,mfloor=1.0,hist={'un2':un2,'fn2':fn2}).run()
    e=np.linalg.norm(u-uref)/np.linalg.norm(uref-un)
    print(a,i['status'],i['stop'],i['passes'],'post',{k:v for k,v in i['post'].items() if k!='inner'},'err %.4e'%e,'vsR1base %.2e'%(np.linalg.norm(u-base)/np.linalg.norm(uref-un)),i['cnt'],i['nAf'],'%.1fs'%(time.time()-t))
