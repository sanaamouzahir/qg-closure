"""E29 smoke: one case, a few CFLs, forms H and AC, 2 steps each; prints the per-step summary.
Usage: python p3_smoke.py CASE N "cfl1,cfl2" "H;AC:k=2" [nsteps] [kappa_scale]"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e29_step as ST  # noqa: E402
import e29_jxf as JX  # noqa: E402

case = sys.argv[1]
N = int(sys.argv[2])
cfls = [float(x) for x in sys.argv[3].split(",")]
forms = sys.argv[4].split(";")
nsteps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
ks = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
t0 = time.perf_counter()
S = JX.developed_state(case, N, ks) if os.environ.get("E29_DEV", "1") == "1" else JX.LapState(case, N, kappa_scale=ks)
ops = JX.make_ops(S)
cx = ST.Cx(S, ops)
ws = ST.WeightSet.from_env()
cfl1, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3)
print("case %s N %d kappa_scale %g h_rk3 %.4e  acoustic CFL of h_rk3 %.3f  vmax %.3f  build %.0f s" % (
    case, N, ks, S.h_rk3, cfl1, vmax, time.perf_counter() - t0), flush=True)
key = "TGV" if case == "TGV" else "Q1a"
for cfl in cfls:
    M = cfl / cfl1
    for fs in forms:
        parts = fs.split(":")
        form = parts[0]
        popts = {}
        if len(parts) > 1:
            for kv in parts[1].split(","):
                a, b = kv.split("=")
                popts[a] = int(b) if a in ("k", "ac_maxit") else (float(b) if a == "tau_ac" else b)
        out = ST.march(cx, ws, key, M, nsteps, form, popts)
        for s in out["steps"]:
            pr = s.get("prec", {})
            print("CFL %5.2f M %7.2f %-14s step %d %-16s %-18s passes %2d inner %s f %4d L %5d wall %6.1f s | "
                  "S %s brk %s Alin %s Llin %s Sits %s" % (
                      cfl, M, fs, s["j"], s["status"], s["stop"], s["passes"], s["inner_its"], s["n_f"], s["n_L"],
                      s["wall_s"], pr.get("S_matvecs"), pr.get("cocg_breakdown"), pr.get("Alin"), pr.get("Llin"),
                      (pr.get("S_its_per_solve") or [])[:6]), flush=True)
            print("    G/G0 per pass:", ["%.2e" % o["G_over_G0"] for o in s["outer"]], "clauses", [o["clause"] for o in s["outer"]],
                  "G0 %.3e" % s["G0"], "pred_its", s["pred_its"], flush=True)
