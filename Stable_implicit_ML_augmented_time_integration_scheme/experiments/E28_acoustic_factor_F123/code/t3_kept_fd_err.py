"""E28 T3 diagnostic: after 4 production passes (H, GCRO kept space carried) at the first step of a cell, the relative
error of the FD chord products against the dense linear-weight chord on the RECYCLED U directions vs on random
directions, and the condition number of the scaled dense chord.  Usage: python t3_kept_fd_err.py <state> <cfl>
-> appends to results/T3/kept_fd_err.json"""
import sys, json, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t2_common as TC, e28_precond as P
st = TC.build_state(sys.argv[1]); cfl = float(sys.argv[2]); ws = P.get_ws(); dx, k0 = st["dx"], st["kap0"]
dt = P.dt_of_cfl(st, cfl); un1, un, _ = P.start_pair(st, dt)
fn1, fn = P.f_lin(un1, dx, k0), P.f_lin(un, dx, k0)
s = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
Ad = s.Adense(); w = (s.w * np.ones(un.shape)).ravel(); W = np.diag(w); Ads = W @ Ad @ np.diag(1 / w)    # scaled dense chord
G0, uP, F = s.first_residual(); prec = s.make_prec("H"); kept = P.Kept(); u, G = uP.copy(), G0
out = {"state": sys.argv[1], "cfl": cfl}
sv = np.linalg.svd(Ads, compute_uv=False); out["cond_scaled_chord"] = float(sv[0] / sv[-1])
for k in range(4):
    d, rec = s.inner_solve(prec, st["tau_in"], cap=100, b=G, kept=kept); u = u + d; G = s.Geval(u, F)[0]
errs, gains = [], []
for uu in kept.U:
    afd = (s.A(uu / s.w) * s.w).ravel(); ad = Ads @ uu.ravel()
    errs.append(np.linalg.norm(afd - ad) / np.linalg.norm(ad)); gains.append(np.linalg.norm(uu) / np.linalg.norm(ad))
rng = np.random.default_rng(1); rerr = []
for i in range(10):
    v = rng.standard_normal(un.size); afd = (s.A(v.reshape(un.shape) / s.w) * s.w).ravel(); ad = Ads @ v
    rerr.append(np.linalg.norm(afd - ad) / np.linalg.norm(ad))
out.update({"kept_n": kept.n, "fd_relerr_on_keptU_median": float(np.median(errs)), "fd_relerr_on_keptU_max": float(np.max(errs)),
            "keptU_norm_over_AU_max": float(np.max(gains)), "fd_relerr_random_median": float(np.median(rerr))})
print(json.dumps(out))
fn = os.path.join(TC.RES3, "kept_fd_err.json")
allr = json.load(open(fn)) if os.path.exists(fn) else {}
allr["%s@%g" % (sys.argv[1], cfl)] = out
json.dump(allr, open(fn, "w"), indent=1)
