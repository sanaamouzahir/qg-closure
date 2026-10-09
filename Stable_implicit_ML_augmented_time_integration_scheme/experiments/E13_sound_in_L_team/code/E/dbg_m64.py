"""E13 PART_E (successor) DIAGNOSTIC: why does the sound-in-L step with option-B weights and the exact factor (arm SxB)
fail step 1 on the wave at M = 64 (floor 1.4e-3 G0, pass 2 INCREASES G)?
Problem: sound wave at rest with heat (heat binds h_RK3 by 30), N = 128.  Step 1 only (u_0 = initial state, u_1 = RK3).
Variants (each one change from SxB; tolerances changed ONLY in this diagnostic, never in a comparison march):
  base      : SxB as marched (tau_in 1e-3, inner cap 100, tau_cg 1e-3)                   -> must reproduce 1.4e-3, 2.0e-3
  tight_in  : tau_in 1e-8, inner cap 400                                                 (inexact chord solve?)
  tight_cg  : tau_cg 1e-8 (exact factor solves, i.e. M^-1 = F^-5 exactly)                 (inexact preconditioner?)
  tight_all : both
Chord-consistency check at the iterate after pass 1 (base): d = A^-1 G (tight), then the directional derivative of the
residual J_G d by central FD of G (steps 1e-2..1e-5 of |d|) vs A d:  mismatch = |J_G d - A d| / |A d| (floored norm).
If pass 2 is to contract, |(A - J_G) A^-1 G| < |G| is needed, i.e. mismatch < 1 along the Newton direction.
Also: the share of G after pass 1 in grid-scale modes (k >= N/3), per field.
Writes results/E/dbg_m64_wave_SxB.json."""
import json
import os
import sys

import numpy as np

import e4_march as EM
import problems as PB
import stepE as SE

EH, CS = SE.EH, SE.CS
prob, arm, M = (sys.argv[1], sys.argv[2], float(sys.argv[3])) if len(sys.argv) > 3 else ("wave", "SxB", 64.0)
P = PB.build(prob, 128); T = EM.TEND[prob]; nst = int(round(T / (M * P["h_rk3"]))); dt = T / nst
dx, k0 = P["dx"], P["kap0"]
cfg0 = dict(EM.ARMS[arm]); SE.set_weights(cfg0["weights"])
u0 = P["U0"].copy(); u1, _ = EM.rk3_sub(u0.copy(), dt, P)
fn, fn1 = EH.f_full(u1, dx, k0), EH.f_full(u0, dx, k0)
out = {"doc": __doc__, "problem": prob, "arm": arm, "M": M, "dt": dt, "CFL": dt * P["smax"] / dx, "variants": {}}


def gs(v):
    F = np.abs(np.fft.rfft(v - v.mean(axis=1, keepdims=True), axis=1)) ** 2
    return [float(F[i, 43:].sum() / max(F[i].sum(), 1e-300)) for i in range(3)]


for lab, ch in (("base", {}), ("tight_in", {"tau_in": 1e-8, "inner_cap": 400}), ("tight_cg", {"tau_cg": 1e-8}),
                ("tight_all", {"tau_in": 1e-8, "inner_cap": 400, "tau_cg": 1e-8})):
    s = SE.StepE(u1, u0, fn, fn1, dt, dx, k0, dict(cfg0, **ch))
    _, _, info = s.run()
    out["variants"][lab] = {k: info[k] for k in ("status", "stop", "Ghist", "inner_its", "G0", "cg_its_mean", "fx_its_mean")}
    print(lab, info["status"], info["stop"], ["%.2e" % g for g in info["Ghist"]], info["inner_its"], flush=True)
    json.dump(out, open(os.path.join(EM.RES, "dbg_m64_%s_%s.json" % (prob, arm)), "w"), indent=1)

# chord consistency after one base pass
s = SE.StepE(u1, u0, fn, fn1, dt, dx, k0, dict(cfg0, tau_cg=1e-8))
L, nrm, w = s.L, s.norm, s.norm.w
Nn, Nn1 = s.fn - L(s.un), s.fn1 - L(s.un1)
uP, _ = s.predictor(Nn, Nn1)
F = SE.FM.F8(L, dt, s.un, Nn, Nn1)
G0, _ = s.Geval(uP, F)
xs, _ = CS.fgmres(lambda x: s.A(x / w) * w, lambda y: s.Minv(y / w) * w, G0 * w, 10, 1e-3, 100)
u = uP + xs / w
G1, _ = s.Geval(u, F)
xs, rec = CS.fgmres(lambda x: s.A(x / w) * w, lambda y: s.Minv(y / w) * w, G1 * w, 10, 1e-10, 400)
d = xs / w
Ad = s.A(d)
res = {"G0": nrm(G0), "G1": nrm(G1), "G1_over_G0": nrm(G1) / nrm(G0), "G1_gridscale": gs(G1), "d_gridscale": gs(d),
       "Ad_vs_G1": nrm(Ad - G1) / nrm(G1), "fgmres_tight_its": rec["its"], "fd": []}
for h in (1e-2, 1e-3, 1e-4, 1e-5):
    Gp, _ = s.Geval(u + h * d, F)
    Gm, _ = s.Geval(u - h * d, F)
    JGd = -(Gp - Gm) / (2 * h)            # G = F - Lhs, step solves A d = G, Newton wants J_G d = -dG/du d
    mm = nrm(JGd - Ad) / nrm(Ad)
    Gfull, _ = s.Geval(u + d, F)
    res["fd"].append({"h": h, "mismatch": mm, "mismatch_gridscale": gs(JGd - Ad)})
    print("h %.0e mismatch |J_G d - A d|/|A d| = %.3e" % (h, mm), flush=True)
Gfull, _ = s.Geval(u + d, F)
res["G_after_exact_chord_step_over_G1"] = nrm(Gfull) / nrm(G1)
print("G1/G0 %.3e  G(u+d)/G1 %.3e  G1 gridscale %s" % (res["G1_over_G0"], res["G_after_exact_chord_step_over_G1"],
                                                      ["%.2f" % x for x in res["G1_gridscale"]]), flush=True)
out["chord_check"] = res
json.dump(out, open(os.path.join(EM.RES, "dbg_m64_%s_%s.json" % (prob, arm)), "w"), indent=1)
