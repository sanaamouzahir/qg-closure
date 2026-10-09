import sys; sys.path.insert(0, r".")
import numpy as np, jax, jax.numpy as jnp
import test_weno5z_jvp as T
fp=T._faces(T.WENO5Z(nh=3,inactive_axes=["y","z"])); fs=T._faces(T._StockWENO5Z(nh=3,inactive_axes=["y","z"]))
for kind,noise in (("step",True),("stepclean",False)):
    L=T.N+6; x=(np.arange(L)-3+0.5)/T.N
    u=np.where(x<0.5,1.0,0.125)+(1e-14*np.random.default_rng(1000).standard_normal(L) if noise else 0)
    u=jnp.asarray(u)
    for nm,f in (("stable",fp),("stock",fs)):
        y=f(u); errs=[]; lins=[]
        for s in range(10):
            r=np.random.default_rng(200+s); v,w=T._unit(r,u.shape),T._unit(r,y.shape)
            Jv=jax.jvp(f,(u,),(v,))[1]; JTw=jax.vjp(f,u)[1](w)[0]
            errs.append(abs(float(jnp.vdot(w,Jv)-jnp.vdot(JTw,v)))/float(jnp.linalg.norm(Jv)))
            Jw2=jax.jvp(f,(u,),(T._unit(r,u.shape),))[1]
        # per-face contribution: max |Jv| and index of max dot defect
        print(kind,nm,"dot max",max(errs),"maxabs Jv",float(jnp.max(jnp.abs(Jv))), "finite",bool(jnp.all(jnp.isfinite(Jv))))
    # locate: per-face exact transposition check using basis
    Jf=jax.jacfwd(fp)(u); Jr=jax.jacrev(fp)(u)
    d=np.abs(np.asarray(Jf-Jr)); i,j=np.unravel_index(d.argmax(),d.shape)
    print("  jacfwd vs jacrev max diff",d.max(),"at face",i,"input",j,"val",float(Jf[i,j]),float(Jr[i,j]))
    Jfs=jax.jacfwd(fs)(u); Jrs=jax.jacrev(fs)(u); print("  stock jacfwd vs jacrev",np.abs(np.asarray(Jfs-Jrs)).max())
