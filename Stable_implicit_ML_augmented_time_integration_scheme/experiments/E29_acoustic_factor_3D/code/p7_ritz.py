"""E29: Ritz values (40-step Arnoldi, scaled space, start = step-1 right side) of the inner operator A_lin P^-1 and of the
outer A P^-1 / A A_lin^-1-proxy at a given CFL, with LINEAR preconditioners (heat CG 1e-10, COCG 1e-10) so that the
Ritz values describe operators.  Usage: python p7_ritz.py CASE N KS CFL "spec;spec" -> results/P7/ritz.jsonl"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e29_step as ST, e29_jxf as JX, p4_ladder as P4
import jax.numpy as jnp
case, N, ks, cfl = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
S = JX.developed_state(case, N, ks); ops = JX.make_ops(S); cx = ST.Cx(S, ops); ws = ST.WeightSet.from_env()
cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3); M = cfl / cfl_h; dt = M * S.h_rk3
ns = int(math.ceil(M - 1e-12)); un = ST.rk3(ops, S.u, dt / ns, ns); fn, fn1 = ops._f(un), ops._f(S.u)
e = ST.S8.EPS_C * (1.0 + ST.S6.f_(ST.S6._n2(un))) / ST.S6.f_(ST.S6._n2(fn))
st = ST.Step29(cx, {"un": un, "un1": S.u, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}, dt, ws, "TGV"); ops.un = un
setup = ST.isolated_setup(st); w = st.norm.w
def arnoldi(op, b, m=40):
    bn = float(jnp.linalg.norm(b)); V = [b / bn]; H = np.zeros((m + 1, m)); k = 0
    for j in range(m):
        q = op(V[j])
        for _ in range(2):
            for i in range(j + 1):
                h = float(jnp.vdot(V[i], q)); H[i, j] += h; q = q - h * V[i]
        H[j + 1, j] = float(jnp.linalg.norm(q)); k = j + 1
        if H[j + 1, j] < 1e-12 * bn: break
        V.append(q / H[j + 1, j])
    return np.linalg.eigvals(H[:k, :k])
os.makedirs(os.path.join(E29, "results", "P7"), exist_ok=True)
for sp in sys.argv[5].split(";"):
    which, rest = sp.split("@")
    form, popts = P4.parse_form(rest)
    popts.setdefault("tau_cg", 1e-10); popts.setdefault("tau_ac", 1e-10); popts.setdefault("k", 1)
    mh = ST.heat_block_class()(ops, un, dt, 1e-10)
    pc = ST.AcPrec(st, mh, form, **popts) if form != "H" else None
    Pinv = (lambda v: mh.apply(v)) if pc is None else pc.Pinv
    if which == "inner":
        alin = pc.alin if pc is not None else ST.AcPrec(st, mh, "AC", k=1, tau_cg=1e-10, llin=popts.get("llin", "cell")).alin
        op = lambda v: alin(Pinv(v / w)) * w
    else:
        Pfull = Pinv if pc is None else pc.apply
        op = lambda v: st.A(Pfull(v / w)) * w
    rz = arnoldi(op, setup["G0"] * w)
    rec = {"case": case, "N": N, "cfl": cfl, "M": M, "spec": sp, "minRe": float(rz.real.min()), "maxabs": float(np.abs(rz).max()),
           "n_negRe": int((rz.real < 0).sum()), "minabs": float(np.abs(rz).min()), "ritz": [[float(z.real), float(z.imag)] for z in rz]}
    open(os.path.join(E29, "results", "P7", "ritz.jsonl"), "a", newline="\n").write(json.dumps(rec) + "\n")
    print("CFL %g %-40s minRe %.3f maxabs %.2f minabs %.3f nneg %d" % (cfl, sp, rec["minRe"], rec["maxabs"], rec["minabs"], rec["n_negRe"]), flush=True)
