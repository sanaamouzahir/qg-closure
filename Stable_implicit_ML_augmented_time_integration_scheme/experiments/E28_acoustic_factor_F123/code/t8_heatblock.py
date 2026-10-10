"""E28 T8 new item (a): accuracy of the 1D heat block H (e28_precond Precond 'H' = production kappa' 6c mirror: per
factor (I - g L) of E(X), energy-row frozen-kappa CG + ONE exact-L Richardson correction) as an inverse of E(X):
  defect = ||E(X) H v - v|| / ||v||, E(X) by Horner with the EXACT heat Jacobian (X = dt L, L acting on T(rho, m, E)),
for v = rho-only, m-only, E-only and all-field noise (scaled variables of the step norm: v = noise / w, fixed seed),
heat CG tau_cg 1e-3 and 1e-10.  Also the temperature-form block 'Tform' (exact block-triangular inverse per factor:
rho, m kept; dE = M_EE^-1 (r_E - e_T) + e_T, e_T = u dm - u^2/2 drho + c_v T drho, M_EE^-1 by the same CG; the
kappa' part of M_EE handled by the same one Richardson correction on the E row only).
States: wave_rest_h30, wave_m03_h30, spot_rest_h30, spot_m03_h30; CFL 2/4/8.
Usage: python t8_heatblock.py -> results/T8/T8_heatblock.json/.md"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e28_precond as P, e28_weights as EW  # noqa
EH = P.EH
RES = os.path.join(os.path.dirname(HERE), "results", "T8")


def e_T(s, v):
    rho, u, p = EH.prim(s.un)
    T = p / (rho * EH.RGAS)
    return u * v[1] - 0.5 * u * u * v[0] + EH.CV * T * v[0]


def tform_factor(s, r, g, tol):
    """Exact block-triangular inverse of (I - g L): rho, m kept; E row through T."""
    z = r.astype(np.result_type(r, g)).copy()
    eT = e_T(s, r)
    rhs = r[2] - eT
    y = s.Dcv * s.cg_heat(rhs, g, tol)                  # frozen-kappa M_EE^-1
    # one Richardson correction on the E row with the exact E-row operator (kappa' included): M y = y - g LEE(y)
    My = y - g * (s.hj.LEE(y.real) + (1j * s.hj.LEE(y.imag) if np.iscomplexobj(y) else 0))
    y = y + s.Dcv * s.cg_heat(rhs - My, g, tol)
    z[2] = y + eT
    return z


def H_tform(s, v, tol):
    z = v
    for g in P.heat_factor_shifts(s.ws, s.dt):
        z = tform_factor(s, z, g, tol)
    return np.real(z) if np.iscomplexobj(z) else z


def main():
    ws = P.get_ws(); rows = []
    for name in ("wave_rest_h30", "wave_m03_h30", "spot_rest_h30", "spot_m03_h30"):
        st = P.build_state(name)
        for cfl in (2, 4, 8):
            dt = P.dt_of_cfl(st, cfl); un1, un, _ = P.start_pair(st, dt); dx, k0 = st["dx"], st["kap0"]
            s = P.Step28(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws)
            X = lambda y: s.dt * s.L(y)  # noqa
            Ex = lambda y: EW.polymat_asc(ws.E, X, y)  # noqa
            rng = np.random.default_rng(5)
            for lab in ("rho", "m", "E", "all"):
                v = rng.standard_normal(un.shape) / s.w
                if lab != "all":
                    k = {"rho": 0, "m": 1, "E": 2}[lab]; v = np.where(np.arange(3)[:, None] == k, v, 0.0)
                for tol in (1e-3, 1e-10):
                    h = s.make_prec("H", tau_cg=tol)
                    d6 = np.linalg.norm((Ex(h.apply(v)) - v) * s.w) / np.linalg.norm(v * s.w)
                    dT = np.linalg.norm((Ex(H_tform(s, v, tol)) - v) * s.w) / np.linalg.norm(v * s.w)
                    rows.append({"state": name, "cfl": cfl, "x_heat": dt * st["lambda_heat_max"], "field": lab, "tau_cg": tol,
                                 "defect_6c": float(d6), "defect_Tform": float(dT)})
            print(name, cfl, [("%s %g: 6c %.1e T %.1e" % (r["field"], r["tau_cg"], r["defect_6c"], r["defect_Tform"])) for r in rows[-8:]], flush=True)
    json.dump({"doc": __doc__, "weights": ws.name, "rows": rows}, open(os.path.join(RES, "T8_heatblock.json"), "w"), indent=1)
    md = ["# T8 heat-block accuracy ||E(X) H v - v|| / ||v|| (code/t8_heatblock.py), weights %s" % ws.name, "",
          "| state | CFL | x_heat | field | 6c, CG 1e-3 | 6c, CG 1e-10 | T-form, CG 1e-3 | T-form, CG 1e-10 |", "|---|---|---|---|---|---|---|---|"]
    for i in range(0, len(rows), 2):
        a, b = rows[i], rows[i + 1]
        md.append("| %s | %g | %.0f | %s | %.1e | %.1e | %.1e | %.1e |" % (a["state"], a["cfl"], a["x_heat"], a["field"], a["defect_6c"], b["defect_6c"], a["defect_Tform"], b["defect_Tform"]))
    open(os.path.join(RES, "T8_heatblock.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
