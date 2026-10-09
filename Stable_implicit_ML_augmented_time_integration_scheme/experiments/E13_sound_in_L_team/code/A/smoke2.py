import sys, time, numpy as np, remedies as R, cells as C, probs as P
G, SF, EU = R.G, R.SF, R.EU
c=C.cell(sys.argv[1]); dt,dx=c['dt'],c['dx']
un2,un1,un=(c['state'](-k*dt) for k in (2,1,0))
fn2,fn1,fn=(EU.f_euler(v,dx) for v in (un2,un1,un))
uref=c['state'](dt)
R.use_tight_a(True)
base=None
for a in sys.argv[2].split(','):
    t=time.time()
    S=R.with_pred(R.ARMS[a],'tauP1e-3',G.TIGHT)
    u,f,i=S(un,un1,fn,fn1,dt,dx,mfloor=1.0,hist={'un2':un2,'fn2':fn2}).run()
    if a=='R1':
        b=G.with_predictor(SF.make_step_g('un'),'tauP1e-3')(un,un1,fn,fn1,dt,dx,mfloor=1.0).run()[0]
        print('R1 vs base make_step_g(un): %.2e'%(np.linalg.norm(u-b)/np.linalg.norm(uref-un)))
    print(a,i['status'],i['stop'],i['passes'],{k:v for k,v in i['post'].items() if k!='inner'},'err %.4e'%(np.linalg.norm(u-uref)/np.linalg.norm(uref-un)),i['cnt'],i['nAf'],'%.1fs'%(time.time()-t),flush=True)
