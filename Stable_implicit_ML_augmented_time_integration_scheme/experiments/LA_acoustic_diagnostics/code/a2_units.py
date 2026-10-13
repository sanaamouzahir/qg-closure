"""L-A2 unit costs: wall of one f, one M^-1 application per arm (H heat block T form tau_cg 1e-3; P product COCG 1e-6;
X per-mode FFT inverse; X3 = X + one chord product (2 f) + X), interleaved rounds, median of 11, same process, at the
16^3 and 32^3 states at CFL 2.  Costs are reported as f-equivalents (wall / wall of one f in the same round).
Usage: python a2_units.py N ks -> results/A2/units_N<N>.json"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1_lib as AL
import jax
ST = AL.ST
N, ks = int(sys.argv[1]), float(sys.argv[2])
OUT = os.path.join(os.path.dirname(AL.RES), "A2"); os.makedirs(OUT, exist_ok=True)
ctx = AL.setup(N, ks, 2.0, light=True)
st, ops, un, dt = ctx["st"], ctx["ops"], ctx["un"], ctx["dt"]
sy = AL.symbols(ctx)
Xi = AL.X_apply(np.linalg.inv(sy["Ah"]), N)
mh = ST.heat_block_class()(ops, un, dt, 1e-3)
H = ST.AcPrec(st, mh, "HT", k=1)
P = ST.AcPrec(st, mh, "AC", k=1)
v = jax.numpy.asarray(np.random.default_rng(0).standard_normal(un.shape)) * 1e-3 * jax.numpy.max(jax.numpy.abs(un))
fns = {"f": lambda: ops._f(un + v), "X": lambda: Xi(v), "H": lambda: H.apply(v), "P": lambda: P.apply(v),
       "X3": lambda: (lambda z0: z0 + Xi(v - st.A(z0)))(Xi(v)), "chord": lambda: st.A(v)}
for k, fn in fns.items():
    jax.block_until_ready(fn())                       # warm-up / compile, not timed
rounds = {k: [] for k in fns}
for r in range(11):
    for k, fn in fns.items():
        t = time.perf_counter(); jax.block_until_ready(fn()); rounds[k].append(time.perf_counter() - t)
fe = {k: [rounds[k][i] / rounds["f"][i] for i in range(11)] for k in fns}
rec = {"N": N, "ks": ks, "cfl": 2, "median_s": {k: float(np.median(v_)) for k, v_ in rounds.items()},
       "f_equiv_median": {k: float(np.median(v_)) for k, v_ in fe.items()},
       "f_equiv_range": {k: [float(np.min(v_)), float(np.max(v_))] for k, v_ in fe.items()}}
json.dump(rec, open(os.path.join(OUT, "units_N%d.json" % N), "w"), indent=1)
print(json.dumps(rec["f_equiv_median"]), json.dumps(rec["f_equiv_range"]), flush=True)
