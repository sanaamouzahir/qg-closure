import sys, types; sys.path.insert(0, r".")
import numpy as np, jax, jax.numpy as jnp
import test_weno5z_jvp as T
import jaxfluids.stencils.reconstruction.shock_capturing.weno.weno5_z as M
src=open(M.__file__).read()
old="""    domega_z_0 = (dalpha_z_0 - omega_z_0 * dalpha_z) * one_alpha_z
    domega_z_2 = (dalpha_z_2 - omega_z_2 * dalpha_z) * one_alpha_z"""
new="""    domega_z_0 = ((omega_z_1 + omega_z_2) * dalpha_z_0 - omega_z_0 * (dalpha_z_1 + dalpha_z_2)) * one_alpha_z
    domega_z_2 = ((omega_z_0 + omega_z_1) * dalpha_z_2 - omega_z_2 * (dalpha_z_0 + dalpha_z_1)) * one_alpha_z"""
assert old in src; src=src.replace(old,new)
m=types.ModuleType("w5alt"); m.__file__="w5alt"; exec(compile(src,"w5alt","exec"),m.__dict__)
fa=T._faces(m.WENO5Z(nh=3,inactive_axes=["y","z"])); fp=T._faces(T.WENO5Z(nh=3,inactive_axes=["y","z"])); fs=T._faces(T._StockWENO5Z(nh=3,inactive_axes=["y","z"]))
for kind in ("flat","smooth","step"):
  for nm,f in (("patch",fp),("alt",fa),("stock",fs)):
    dots=[];lins=[]
    for s in range(10):
        u=T._line(kind,s); y=f(u); r=np.random.default_rng(200+s); v,w=T._unit(r,u.shape),T._unit(r,y.shape)
        jv=lambda t: jax.jvp(f,(u,),(t,))[1]
        Jv=jv(v); JTw=jax.vjp(f,u)[1](w)[0]
        dots.append(abs(float(jnp.vdot(w,Jv)-jnp.vdot(JTw,v)))/float(jnp.linalg.norm(Jv)))
        lins.append(T._rel(jv(v+w[:u.shape[0]]*0+T._unit(r,u.shape)), Jv+jv(T._unit(np.random.default_rng(200+s).__class__(0),u.shape))) if False else 0)
        v2=T._unit(r,u.shape); lins.append(T._rel(jv(v+v2),Jv+jv(v2)))
    u=T._line(kind); prim=bool(np.array_equal(np.asarray(fa(u)),np.asarray(fs(u))))
    Jf=jax.jacfwd(f)(u); Jr=jax.jacrev(f)(u)
    print(kind,nm,"dot %.2e lin %.2e fwd-rev %.2e primal_eq_stock %s"%(max(dots),max(lins),float(jnp.max(jnp.abs(Jf-Jr))),prim))
u=T._line("smooth")
for s in range(3):
    v=T._unit(np.random.default_rng(100+s),u.shape)
    print("smooth alt vs stock",T._rel(jax.jvp(fa,(u,),(v,))[1],jax.jvp(fs,(u,),(v,))[1]),"alt vs patch",T._rel(jax.jvp(fa,(u,),(v,))[1],jax.jvp(fp,(u,),(v,))[1]))
