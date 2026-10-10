"""E28 T8: reconcile the 1D heat-block defect with the 3D number (coordinator request).  For the heated wave at rest
(heat 30): ||E(X) H v - v|| / ||v|| in (i) the production-weighted norm (step norm: per-field weights w = s.w, v = noise/w)
and (ii) the raw Euclidean norm with v = noise scaled to the state's field magnitudes; |x|max = dt |lambda_heat|max;
rho-only and all-field noise; production 6c and temperature form (CG 1e-10); and the dense exact E(X)^-1 applied to the
same v (independent check, must reproduce the temperature form to round-off).  CFL sweep 0.05..8 to show the stiffness
scaling.  Usage: python t8_heatblock_reconcile.py -> results/T8/T8_heatblock_reconcile.json/.md"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e28_precond as P, e28_weights as EW, t8_heatblock as HB  # noqa
RES = os.path.join(os.path.dirname(HERE), "results", "T8")
ws = P.get_ws(); st = P.build_state("wave_rest_h30"); rows = []
for cfl in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8):
    dt = P.dt_of_cfl(st, cfl); un1, un, _ = P.start_pair(st, dt); dx, k0 = st["dx"], st["kap0"]
    s = P.Step28(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws)
    n = un.size
    Ld = s.Ldense(); Ed = EW.polymat_asc(ws.E, dt * Ld, np.eye(n)); Einv = np.linalg.inv(Ed)
    Ex = lambda y: (Ed @ y.ravel()).reshape(y.shape)  # noqa
    h = s.make_prec("H", tau_cg=1e-10)
    mag = np.abs(un).max(axis=1)[:, None]
    rng = np.random.default_rng(5)
    for field in ("rho", "all"):
        z = rng.standard_normal(un.shape)
        if field == "rho":
            z[1:] = 0.0
        for normname, v, wt in (("weighted", z / s.w, s.w), ("raw-state-scaled", z * mag * 1e-3, np.ones_like(s.w))):
            nr = lambda a: np.linalg.norm(a * wt)  # noqa
            d6 = nr(Ex(h.apply(v)) - v) / nr(v)
            zt = HB.H_tform(s, v, 1e-10)
            dT = nr(Ex(zt) - v) / nr(v)
            zd = (Einv @ v.ravel()).reshape(v.shape)
            rows.append({"cfl": cfl, "x_max": dt * st["lambda_heat_max"], "field": field, "norm": normname,
                         "defect_6c": float(d6), "defect_Tform": float(dT),
                         "dense_vs_Tform_fwd": float(nr(zt - zd) / nr(zd)), "6c_vs_dense_fwd": float(nr(h.apply(v) - zd) / nr(zd)),
                         "cond_E": float(np.linalg.cond(Ed)), "dense_resid": float(nr(Ex(zd) - v) / nr(v))})
    print(cfl, ["%s/%s 6c %.1e T %.1e fwd6c %.1e fwdT %.1e" % (r["field"], r["norm"], r["defect_6c"], r["defect_Tform"], r["6c_vs_dense_fwd"], r["dense_vs_Tform_fwd"]) for r in rows[-4:]], "x %.1f cond %.1e" % (rows[-1]["x_max"], rows[-1]["cond_E"]), flush=True)
json.dump({"doc": __doc__, "rows": rows}, open(os.path.join(RES, "T8_heatblock_reconcile.json"), "w"), indent=1)
md = ["# T8 heat-block defect reconciliation (code/t8_heatblock_reconcile.py); heated wave at rest, heat 30, N 128", "",
      "| CFL | x_max | field | norm | residual defect 6c | residual T-form | forward err 6c vs dense E^-1 | forward err T-form vs dense | cond E(X) |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append("| %g | %.1f | %s | %s | %.1e | %.1e | %.1e | %.1e | %.1e |" % (r["cfl"], r["x_max"], r["field"], r["norm"], r["defect_6c"], r["defect_Tform"], r["6c_vs_dense_fwd"], r["dense_vs_Tform_fwd"], r["cond_E"]))
open(os.path.join(RES, "T8_heatblock_reconcile.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
