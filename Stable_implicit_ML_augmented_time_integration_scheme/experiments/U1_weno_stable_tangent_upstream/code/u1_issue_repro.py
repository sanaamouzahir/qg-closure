import numpy as np, jax, jax.numpy as jnp, mpmath as mp
jax.config.update("jax_enable_x64", True)

# One WENO5-Z face, written as in jaxfluids WENO5Z.reconstruct_xi (eps = 1e-30, d = (0.1, 0.6, 0.3))
D, EPS = (1/10, 6/10, 3/10), 1e-30
CR = ((1/3, -7/6, 11/6), (-1/6, 5/6, 1/3), (1/3, 5/6, -1/6))

def face(u, abs_=jnp.abs):
    u0, u1, u2, u3, u4 = (u[i] for i in range(5))
    b0 = 13/12*(u0 - 2*u1 + u2)**2 + 1/4*(u0 - 4*u1 + 3*u2)**2
    b1 = 13/12*(u1 - 2*u2 + u3)**2 + 1/4*(u1 - u3)**2
    b2 = 13/12*(u2 - 2*u3 + u4)**2 + 1/4*(3*u2 - 4*u3 + u4)**2
    tau = abs_(b0 - b2)
    a = [D[k]*(1 + tau/(b + EPS)) for k, b in enumerate((b0, b1, b2))]
    s = 1/(a[0] + a[1] + a[2])
    p = (CR[0][0]*u0 + CR[0][1]*u1 + CR[0][2]*u2, CR[1][0]*u1 + CR[1][1]*u2 + CR[1][2]*u3,
         CR[2][0]*u2 + CR[2][1]*u3 + CR[2][2]*u4)
    return a[0]*s*p[0] + a[1]*s*p[1] + a[2]*s*p[2]

u = jnp.asarray(0.4 + np.array([2.0, -2.6, 0.4, -0.6, -0.5])*1e-14)   # a nearly flat stencil
rng = np.random.default_rng(0)
v, w = (jnp.asarray(x/np.linalg.norm(x)) for x in rng.standard_normal((2, 5)))
J = lambda t: float(jax.jvp(face, (u,), (t,))[1])
print("J(v) =", J(v), " J(w) =", J(w), " J(v+w) =", J(v + w), " J(3v) =", J(3*v))
print("additivity  |J(v+w)-Jv-Jw|/|Jv+Jw| =", abs(J(v + w) - J(v) - J(w))/abs(J(v) + J(w)))
print("homogeneity |J(3v)-3Jv|/|3Jv|      =", abs(J(3*v) - 3*J(v))/abs(3*J(v)))

# reference: derivative of the same formula at the same float inputs, 60 digits (central difference in mpmath)
mp.mp.dps = 60
uf = [mp.mpf(float(x)) for x in u]
def face_mp(t, vv):
    return face([uf[i] + t*mp.mpf(float(vv[i])) for i in range(5)], abs_=abs)
h = mp.mpf("1e-40")
print("60-digit J(v) =", mp.nstr((face_mp(h, v) - face_mp(-h, v))/(2*h), 17))
