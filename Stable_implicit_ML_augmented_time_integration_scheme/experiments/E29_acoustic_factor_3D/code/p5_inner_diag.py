"""E29 diagnosis of the inner solve at a given acoustic CFL (isolated GCRO(10) on A delta = G0 of step 1, tau 3e-3, cap
100), many preconditioner variants on the SAME right side.  Usage: python p5_inner_diag.py CASE N KS CFL "spec;spec" [tag]
Output: results/P5/<tag>.jsonl"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e29_step as ST, e29_jxf as JX, p4_ladder as P4
case, N, ks, cfl = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
specs = sys.argv[5].split(";"); tag = sys.argv[6] if len(sys.argv) > 6 else "diag"
S = JX.developed_state(case, N, ks); ops = JX.make_ops(S); cx = ST.Cx(S, ops); ws = ST.WeightSet.from_env()
cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3); M = cfl / cfl_h; dt = M * S.h_rk3
ns = int(math.ceil(M - 1e-12)); un = ST.rk3(ops, S.u, dt / ns, ns); fn, fn1 = ops._f(un), ops._f(S.u)
e = ST.S8.EPS_C * (1.0 + ST.S6.f_(ST.S6._n2(un))) / ST.S6.f_(ST.S6._n2(fn))
hist = {"un": un, "un1": S.u, "fn": fn, "fn1": fn1, "Jfn": (ops._f(un + e * fn) - fn) / e}
st = ST.Step29(cx, hist, dt, ws, "TGV" if case == "TGV" else "Q1a"); ops.un = un
setup = ST.isolated_setup(st)
os.makedirs(os.path.join(E29, "results", "P5"), exist_ok=True)
for sp in specs:
    tcg = 1e-3
    if sp.endswith("|exH"):
        sp, tcg = sp[:-4], 1e-10
    form, popts = P4.parse_form(sp)
    P4.wait_ram()
    r = ST.isolated_solve(st, setup, form, popts, tau_cg=tcg)
    r["true_checks"] = r.get("true_checks"); r.update(case=case, N=N, ks=ks, cfl=cfl, M=M, g0=setup["g0"], spec=sp)
    open(os.path.join(E29, "results", "P5", tag + ".jsonl"), "a", newline="\n").write(json.dumps(r, default=float) + "\n")
    print("CFL %g M %.1f %-30s tcg=%g its %3d %-9s true %.1e f %4d L %5d wall %6.1f  S %s Llin %s" % (
        cfl, M, sp, r.get("prec", {}).get("tau_cg", tcg), r["its"], r["status"], r["true_rel"], r["f"], r["L"], r["wall_s"],
        r.get("prec", {}).get("S_matvecs"), r.get("prec", {}).get("Llin")), "inner_rel med %s max %s" % (r.get("prec", {}).get("inner_rel_median"), r.get("prec", {}).get("inner_rel_max")), flush=True)
