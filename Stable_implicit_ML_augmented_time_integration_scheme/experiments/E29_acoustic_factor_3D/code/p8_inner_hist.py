"""E29: residual history of plain (non-restarted) GMRES on A_lin z = b, right-preconditioned by P^-1 (linear: heat CG
1e-10, COCG 1e-10), b = step-1 right side G0 and b = white noise, up to m iterations, at a given CFL.
Usage: python p8_inner_hist.py CASE N KS CFL "popts;popts" [m] -> results/P8/inner_hist.jsonl"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e29_step as ST, e29_jxf as JX, p4_ladder as P4
import jax.numpy as jnp
case, N, ks, cfl = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
m = int(sys.argv[6]) if len(sys.argv) > 6 else 40
S = JX.developed_state(case, N, ks); ops = JX.make_ops(S); cx = ST.Cx(S, ops); ws = ST.WeightSet.from_env()
cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3); M = cfl / cfl_h; dt = M * S.h_rk3
ns = int(math.ceil(M - 1e-12)); un = ST.rk3(ops, S.u, dt / ns, ns); fn, fn1 = ops._f(un), ops._f(S.u)
e = ST.S8.EPS_C * (1.0 + ST.S6.f_(ST.S6._n2(un))) / ST.S6.f_(ST.S6._n2(fn))
st = ST.Step29(cx, {"un": un, "un1": S.u, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}, dt, ws, "TGV"); ops.un = un
setup = ST.isolated_setup(st); w = st.norm.w
rng = np.random.default_rng(3)
os.makedirs(os.path.join(E29, "results", "P8"), exist_ok=True)
for sp in sys.argv[5].split(";"):
    form, popts = P4.parse_form("AC:" + sp if sp else "AC")
    popts.setdefault("tau_cg", 1e-10); popts.setdefault("tau_ac", 1e-10); popts["k"] = 1
    mh = ST.heat_block_class()(ops, un, dt, 1e-10)
    pc = ST.AcPrec(st, mh, form, **popts)
    for bname, b in (("G0", setup["G0"] * w), ("white", jnp.asarray(rng.standard_normal(un.shape)))):
        bn = float(jnp.linalg.norm(b)); V = [b / bn]; H = np.zeros((m + 1, m)); hist = []
        for j in range(m):
            q = pc.alin(pc.Pinv(V[j] / w)) * w
            for _ in range(2):
                for i in range(j + 1):
                    h = float(jnp.vdot(V[i], q)); H[i, j] += h; q = q - h * V[i]
            H[j + 1, j] = float(jnp.linalg.norm(q)); V.append(q / H[j + 1, j])
            e1 = np.zeros(j + 2); e1[0] = bn
            y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], e1, rcond=None)
            hist.append(float(np.linalg.norm(e1 - H[:j + 2, :j + 1] @ y)) / bn)
        rec = {"cfl": cfl, "popts": sp, "rhs": bname, "hist": hist}
        open(os.path.join(E29, "results", "P8", "inner_hist.jsonl"), "a", newline="\n").write(json.dumps(rec) + "\n")
        print("CFL %g %-24s %-5s rel after 2/5/10/20/40: %s" % (cfl, sp, bname, ["%.2e" % hist[i - 1] for i in (2, 5, 10, 20, 40) if i <= m]), flush=True)
