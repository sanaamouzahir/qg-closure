"""L-A1 code check WITHOUT Arnoldi (allowed before the L1 gate): setup + one application of each arm's M^-1 and of A
on G0 at 16^3 CFL 1 (base) and setup of the zerovel / rip1e-2 variants; prints norms and walls.  Writes nothing."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import a1_lib as AL
ST = AL.ST
t0 = time.perf_counter()
ctx = AL.setup(16, 8, 1.0)
st, su, w, ops, un, dt = ctx["st"], ctx["su"], ctx["w"], ctx["ops"], ctx["un"], ctx["dt"]
print("setup %.0fs" % (time.perf_counter() - t0), "G0 norm", float(st.norm(su["G0"])), "M", ctx["M"], flush=True)
A = AL.A_exact(ctx); sy = AL.symbols(ctx); Xi = AL.X_apply(np.linalg.inv(sy["Ah"]), 16)
b = su["G0"]
mh = ST.heat_block_class()(ops, un, dt, 1e-10)
for arm in ("H", "P", "P2", "X"):
    t = time.perf_counter()
    P = {"H": lambda: ST.AcPrec(st, mh, "HT", k=1, tau_cg=1e-10).Pinv, "P": lambda: ST.AcPrec(st, mh, "AC", k=1, tau_cg=1e-10, tau_ac=1e-10).Pinv,
         "P2": lambda: ST.AcPrec(st, mh, "AC", k=1, tau_cg=1e-10, tau_ac=1e-10, bp="f2k").Pinv, "X": lambda: Xi}[arm]()
    z = P(b); y = A(z)
    print(arm, "|M^-1 b|", float(st.norm(z)), "|A M^-1 b - b|/|b|", float(st.norm(y - b) / st.norm(b)), "%.1fs" % (time.perf_counter() - t), flush=True)
fd = st.A(b); ex = A(b)
print("FD chord vs exact-JVP chord on G0:", float(st.norm(fd - ex) / st.norm(ex)), flush=True)
for var in ("zerovel", "rip0.01"):
    c2 = AL.setup(16, 8, 2.0, variant=var)
    print(var, "M", c2["M"], "smax", c2["smax"], "G0", float(c2["st"].norm(c2["su"]["G0"])), flush=True)
