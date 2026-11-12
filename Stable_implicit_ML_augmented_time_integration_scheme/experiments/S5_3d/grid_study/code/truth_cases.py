"""truth_cases.py -- the truth-run campaign definition (TRUTH_RUNS_SPEC.md sections A, D, E, F inputs).  numpy only.

  verify_params(gs)        section A: every parameter of the spec table recomputed FROM THE CASE CONFIGS (case JSON +
                           the TGC kappa replacement) and compared; rows (quantity, case, spec, config, rel_diff, status)
  E_CASES                  section E runs that need NO code change, as case-JSON edits of the production setups
  E_NEEDS_CODE             section E items that need a code change (reported, not made)
  register(gs, work)       writes the E case JSONs (+ numerical_setup.json copy) under work/cases/<name>/ and registers them
                           as extra gs.CASES entries (+ gs.D_RECORD, see D_NOTE); grid_study.py itself is not edited
  campaign()               the run list (sections C/D/E) with priority tags, grid, dt factor, fraction, integrator, tol
  family(case)             'TG' | 'KH'; params(case) the physical parameters the recorders need

    python -B truth_cases.py verify [--out params_check.csv]      (needs the P3 case files: INTEGRATORS_EXPERIMENTS)
    python -B truth_cases.py list
"""
import copy
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

PI = math.pi
TC = (1.0 / (2.0 * PI)) / 0.35                     # TG t_c = L_ref / V0
# spec section A (verbatim values)
SPEC_A = {
    "gamma": dict(TGC=5 / 3, TGV=5 / 3, KH=5 / 3), "R": dict(TGC=0.6, TGV=0.6, KH=0.6), "mu": dict(TGC=1e-6, TGV=1e-6, KH=1e-6),
    "c_p": dict(TGC=1.5, TGV=1.5, KH=1.5), "c_v": dict(TGC=0.9, TGV=0.9, KH=0.9),
    "c_lambda": dict(TGC=1.242, TGV=0.05, KH=3e-3), "velocity_scale": dict(TGC=0.35, TGV=0.35, KH=1.0),
    "L_ref_or_delta": dict(TGC=0.1592, TGV=0.1592, KH=0.03), "delta_omega": dict(KH=0.06),
    "time_scale": dict(TGC=0.4547, TGV=0.4547, KH=0.03),
    "sound_speed_T1": dict(TGC=1.0, TGV=1.0, KH=1.0), "sound_speed_hot": dict(KH=2.0),
    "mach": dict(TGC=0.35, TGV=0.35, KH=1 / 3), "mach_min_T": dict(TGC=0.29, TGV=0.29), "mach_max_T": dict(TGC=0.49, TGV=0.49),
    "reynolds": dict(TGC=5.57e4, TGV=5.57e4, KH=6.0e4),
    "prandtl_T1": dict(TGC=1.21e-6, TGV=3.0e-5, KH=5.0e-4), "prandtl_T4": dict(KH=7.8e-6),
    "alpha_T1": dict(TGC=0.828, TGV=0.0333, KH=0.002), "alpha_hot": dict(KH=0.512),
    "rho_min_t0": dict(TGC=0.67, TGV=0.67, KH=0.25), "rho_max_t0": dict(TGC=2.0, TGV=2.0, KH=1.0),
    "T_min_t0": dict(TGC=0.5, TGV=0.5, KH=1.0), "T_max_t0": dict(TGC=1.5, TGV=1.5, KH=4.0),
    "domain": dict(TGC="[0,1]^3 periodic", TGV="[0,1]^3 periodic", KH="[0,1]^3 periodic"),
}
# the spec's numbers carry 2-3 significant digits: a relative difference up to TOL_A is a match
TOL_A = 0.02
D_NOTE = ("the smooth-flux d of an E case is the production value of its family (TG 0.098212, KH 0.131503): no 64^3 "
          "reference record exists for these setups; d enters the numerical dissipation (open item for Sanaa)")


def family(case):
    if case in ("TGV", "TGC") or case.startswith("TG") or case in ("E1", "E2", "E5"):
        return "TG"
    return "KH"


def _ic_eval(cj, N=64):
    """evaluate the case file's initial-condition lambdas (jnp -> numpy) on the N^3 cell centres"""
    import numpy as np
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    out = {}
    for k, v in cj["initial_condition"].items():
        if isinstance(v, str):
            out[k] = np.broadcast_to(eval(v, {"jnp": np, "np": np})(X, Y, Z), X.shape) * 1.0   # noqa: S307 (own config)
        else:
            out[k] = np.full(X.shape, float(v))
    return out


def _kappa_c(cj):
    s = cj["material_properties"]["transport"]["thermal_conductivity"]["value"]
    return float(s.split(":")[1].split("*")[0])


def case_json(gs, case):
    """the case JSON exactly as grid_study.build() would write it (TGC: kappa0 replaced)"""
    c = gs.CASES[case]
    cj = json.load(open(os.path.join(c["dir"], c["case"])))
    if c.get("kappa0") is not None:
        cj = copy.deepcopy(cj)
        cj["material_properties"]["transport"]["thermal_conductivity"]["value"] = "lambda T: %r * T**3" % float(c["kappa0"])
    return cj


def derived(cj, fam):
    """every section-A quantity recomputed from the config"""
    import numpy as np
    mp = cj["material_properties"]
    g = float(mp["equation_of_state"]["specific_heat_ratio"])
    R = float(mp["equation_of_state"]["specific_gas_constant"])
    mu = float(mp["transport"]["dynamic_viscosity"]["value"])
    lam = _kappa_c(cj)
    cp, cv = g * R / (g - 1.0), R / (g - 1.0)
    ic = _ic_eval(cj)
    rho, p = ic["rho"], ic["p"]
    T = p / (rho * R)
    u = ic["u"]
    dom = cj["domain"]
    per = all(cj["boundary_conditions"][s]["type"] == "PERIODIC" for s in cj["boundary_conditions"])
    box = all(dom[a]["range"] == [0.0, 1.0] for a in "xyz")
    out = dict(gamma=g, R=R, mu=mu, c_p=cp, c_v=cv, c_lambda=lam, domain="[0,1]^3 periodic" if (per and box) else
               "OTHER %s" % ({a: dom[a]["range"] for a in "xyz"},),
               sound_speed_T1=math.sqrt(g * R * 1.0), rho_min_t0=float(rho.min()), rho_max_t0=float(rho.max()),
               T_min_t0=float(T.min()), T_max_t0=float(T.max()), prandtl_T1=mu * cp / lam)
    if fam == "TG":
        V0 = float(np.max(np.abs(u)))                 # amplitude of the sin cos cos field on the grid (<= V0)
        V0 = float(np.max(np.abs(np.asarray(u))) / np.max(np.abs(np.sin(2 * PI * (np.arange(64) + 0.5) / 64))) ** 3)
        Lr = 1.0 / (2.0 * PI)
        rho_ref = float(np.mean(rho))
        out.update(velocity_scale=V0, L_ref_or_delta=Lr, time_scale=Lr / V0, mach=V0 / math.sqrt(g * R),
                   mach_min_T=V0 / math.sqrt(g * R * float(T.max())), mach_max_T=V0 / math.sqrt(g * R * float(T.min())),
                   reynolds=1.0 * V0 * Lr / mu, alpha_T1=lam / (1.0 * cp), rho_mean_t0=rho_ref)
    else:
        dU = float(u.max() - u.min())
        y = (np.arange(64) + 0.5) / 64
        ub = u.mean(axis=(0, 2))
        # delta from the tanh profile in the config text (the 64^3 grid under-resolves the slope)
        txt = cj["initial_condition"]["u"]
        delta = float(txt.split("/")[1].split(")")[0]) if "tanh" in txt else float("nan")
        Th, Tc = float(T.max()), float(T.min())
        out.update(velocity_scale=dU, L_ref_or_delta=delta, delta_omega=2.0 * delta, time_scale=delta / dU,
                   sound_speed_hot=math.sqrt(g * R * Th),
                   mach=dU / (math.sqrt(g * R * Tc) + math.sqrt(g * R * Th)), reynolds=dU * 2.0 * delta / mu,
                   prandtl_T4=mu * cp / (lam * 4.0 ** 3), alpha_T1=lam * Tc ** 3 / (float(rho.max()) * cp),
                   alpha_hot=lam * Th ** 3 / (float(rho.min()) * cp), u_profile_resolved_dU=float(ub.max() - ub.min()),
                   kh_v_z_modulation=("cos(2.0*jnp.pi*z)" in cj["initial_condition"]["v"]))
        del y
    return out


def verify_params(gs):
    rows = []
    for case in ("TGC", "TGV", "KH"):
        cj = case_json(gs, case)
        d = derived(cj, family(case))
        for q, per in SPEC_A.items():
            if case not in per:
                continue
            sv, cv = per[case], d.get(q)
            if isinstance(sv, str):
                st = "MATCH" if sv == cv else "MISMATCH"
                rows.append(dict(quantity=q, case=case, spec=sv, config=cv, rel_diff="", status=st))
                continue
            rd = abs(cv - sv) / abs(sv) if cv is not None else float("nan")
            rows.append(dict(quantity=q, case=case, spec=sv, config=cv, rel_diff=rd,
                             status="MATCH" if rd <= TOL_A else "MISMATCH"))
        for q in ("rho_mean_t0", "u_profile_resolved_dU", "kh_v_z_modulation"):
            if q in d:
                rows.append(dict(quantity=q, case=case, spec="(not in spec)", config=d[q], rel_diff="", status="INFO"))
    return rows


# ------------------------------------------------------------------------------------------------ section E
TG_P = ("lambda x, y, z: ({p0} + ({r0}*{V0}**2/16.0)*(jnp.cos(4.0*jnp.pi*x) + jnp.cos(4.0*jnp.pi*y))"
        "*(jnp.cos(4.0*jnp.pi*z) + 2.0))")
TG_U = "lambda x, y, z: {V0}*jnp.sin(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)"
TG_V = "lambda x, y, z: -{V0}*jnp.cos(2.0*jnp.pi*x)*jnp.sin(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)"
KH_BAND = "(0.5*(jnp.tanh((y - 0.25)/0.03) - jnp.tanh((y - 0.75)/0.03)))"
KH_V = ("lambda x, y, z: {A}*jnp.sin(4.0*jnp.pi*x)*(jnp.exp(-(y - 0.25)**2/(2.0*0.05**2)) + "
        "jnp.exp(-(y - 0.75)**2/(2.0*0.05**2)))")


def _tg_uniformT(V0, p0=0.6, R=0.6):
    """TG with T = 1 uniform: rho = p / (R * 1), so rho0 = p0 / R = 1"""
    pr = TG_P.format(p0=p0, r0=p0 / R, V0=V0)
    return {"rho": pr.replace("lambda x, y, z: (", "lambda x, y, z: ((", 1) + ")/%r" % R, "u": TG_U.format(V0=V0),
            "v": TG_V.format(V0=V0), "w": 0.0, "p": pr}


def _kh_uniformT(dU, A):
    return {"rho": 1.0, "u": "lambda x, y, z: %r*(%s - 0.5)" % (dU, KH_BAND), "v": KH_V.format(A=A), "w": 0.0, "p": 0.6}


# name: (base production case, IC, mu, lambda c, t0 (phase split only), T end, smax bound, family params, priority, grids)
E_CASES = {
    "E1": dict(base="TGV", ic=_tg_uniformT(0.1), mu=9.947e-6, lam=2.10e-5, t0=15.915, T=31.83, smax=1.15,
               params=dict(V0=0.1, L_ref=1 / (2 * PI)), tag="P1", grids=(64, 128, 256),
               words="TG Re 1600 Mach 0.1, T = 1 uniform (van Rees 2011; Wang 2013; DeBonis 2013)"),
    "E2": dict(base="TGV", ic=_tg_uniformT(0.1), mu=3.979e-5, lam=8.41e-5, t0=15.915, T=31.83, smax=1.15,
               params=dict(V0=0.1, L_ref=1 / (2 * PI)), tag="P2", grids=(64, 128),
               words="TG Re 400 (Brachet et al. 1983)"),
    "E3": dict(base="KH", ic=_kh_uniformT(0.2, 2e-5), mu=1e-6, lam=3e-3, t0=6.0, T=12.0, smax=1.15,
               params=dict(dU=0.2, T_cold=1.0, T_hot=1.0, rho0=1.0), tag="P1", grids=(64, 128),
               words="KH linear growth, T = 1 uniform, dU 0.2, v amplitude 2e-5, no z modulation (Michalke 1964)"),
    "E4": dict(base="KH", ic=_kh_uniformT(0.667, 2e-5), mu=1e-6, lam=3e-3, t0=2.0, T=4.0, smax=1.45,
               params=dict(dU=0.667, T_cold=1.0, T_hot=1.0, rho0=1.0), tag="P3", grids=(64, 128),
               words="KH compressible, M_c 0.33 (Sandham and Reynolds 1990)"),
    "E5": dict(base="TGV", ic=_tg_uniformT(0.35), mu=1e-6, lam=0.05, t0=1.2, T=2.016032557, smax=1.45,
               params=dict(V0=0.35, L_ref=1 / (2 * PI)), tag="P2", grids=(64, 128),
               words="TG production V0 0.35, T = 1 uniform (isolates the temperature field)"),
}
E_ASSUMED = {
    "E3": "lambda not given in the spec: the production KH value 3e-3 T^3 is used",
    "E4": "lambda not given in the spec: the production KH value 3e-3 T^3 is used",
    "E5": "lambda not given in the spec: the high-q TG value 0.05 T^3 is used; window = the production TG window 0 -> 2.016",
    "E1": "256^3 is in the spec but takes ~23 400 steps (~16-20 h on one H200): NOT in the overnight job",
}
E_NEEDS_CODE = {
    "E6": ("isentropic vortex: c = 0 CAN be set in the config ('lambda T: 0.0 * T**3'), but grid_study.make_diag divides by "
           "the mean conductivity (Pe, Pr, Pe_cell: inf / nan) and the checker then fails; also a new IC family. Needs a "
           "code change in the diagnostics: reported, not made (P3)."),
}


def register(gs, work, names=None):
    """write the E case JSONs and register them in gs.CASES / gs.D_RECORD (grid_study.py unchanged)"""
    out = {}
    for name, e in E_CASES.items():
        if names is not None and name not in names:
            continue
        base = gs.CASES[e["base"]]
        cj = copy.deepcopy(json.load(open(os.path.join(base["dir"], base["case"]))))
        cj["initial_condition"] = dict(e["ic"])
        cj["material_properties"]["transport"]["dynamic_viscosity"]["value"] = e["mu"]
        cj["material_properties"]["transport"]["thermal_conductivity"]["value"] = "lambda T: %r * T**3" % e["lam"]
        cj["general"]["case_name"] = "truth_%s" % name
        cj["general"]["end_time"] = e["T"]
        d = os.path.join(work, "cases", name)
        os.makedirs(d, exist_ok=True)
        # atomic (tmp + os.replace): several truth_run processes of one E case (64^3 and 128^3 start together in the
        # pool) re-register the same files; a reader must never see a half-written case.json
        tmp = os.path.join(d, "case.json.tmp%d" % os.getpid())
        with open(tmp, "w") as fh:
            json.dump(cj, fh, indent=1)
        os.replace(tmp, os.path.join(d, "case.json"))
        tmp = os.path.join(d, "numerical_setup.json.tmp%d" % os.getpid())
        with open(os.path.join(base["dir"], "numerical_setup.json"), "rb") as a, open(tmp, "wb") as b:
            b.write(a.read())
        os.replace(tmp, os.path.join(d, "numerical_setup.json"))
        gs.CASES[name] = dict(dir=d, case="case.json", kappa0=None, t0=e["t0"], T=e["T"], smax_bound=e["smax"],
                              words=e["words"], study_case=None)
        gs.D_RECORD[name] = gs.D_RECORD[e["base"]]
        out[name] = d
    return out


def params(case):
    """physical parameters the recorders need (rec_steps / rec_fields **params)"""
    if case in E_CASES:
        return dict(E_CASES[case]["params"])
    if family(case) == "TG":
        return dict(V0=0.35, L_ref=1 / (2 * PI))
    return dict(dU=1.0, T_cold=1.0, T_hot=4.0, rho0=1.0)


# ------------------------------------------------------------------------------------------------ the campaign (C, D, E)
def campaign(priorities=("P1",)):
    """[dict(name, case, N, dtx, frac, integrator, solve_tol, tag, item)]; name = the run directory tag"""
    R = []

    def add(case, N, dtx, tag, item, frac=1.0, integrator="ark3", solve_tol=None):
        if tag not in priorities:
            return
        sfx = "" if (frac == 1.0 and integrator == "ark3" and solve_tol is None) else "_" + "_".join(
            s for s in (("f%g" % frac).replace(".", "p") if frac != 1.0 else "", integrator if integrator != "ark3" else "",
                        ("tol%g" % solve_tol).replace("-", "m") if solve_tol is not None else "") if s)
        R.append(dict(name="%s_N%d_dtx%s%s" % (case, N, ("%g" % dtx).replace(".", "p"), sfx), case=case, N=N, dtx=dtx,
                      frac=frac, integrator=integrator, solve_tol=solve_tol, tag=tag, item=item))
    for c in ("TGV", "TGC", "KH"):
        for f in (1.0, 0.5, 0.25):
            add(c, 64, f, "P1", "D1 (D6 for TGC dt)")
        for f in (1.0, 0.5):
            add(c, 128, f, "P1", "D2")
        add(c, 256, 1.0, "P1", "D3 / C")
        add(c, 256, 0.5, "P1", "D3 (dt/2, first 10 %)", frac=0.1)
        add(c, 64, 1.0, "P2", "D5 (tol x 1/100)", solve_tol=1e-14)
    for c in ("KH", "TGV"):
        add(c, 64, 1.0, "P2", "D4 (SSP-RK3 at h_RK3, first 10 %)", frac=0.1, integrator="rk3")
    for name, e in E_CASES.items():
        for N in e["grids"]:
            if name == "E1" and N == 256:
                continue                                    # E_ASSUMED: not in the overnight job
            add(name, N, 1.0, e["tag"], name)
    return R


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--out", default=None)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for r in campaign(("P1", "P2", "P3")):
            print(r["tag"], r["name"], r["item"])
        return 0
    import grid_study as gs
    rows = verify_params(gs)
    for r in rows:
        print("%-22s %-4s spec %-14s config %-24s %-10s %s" % (r["quantity"], r["case"], r["spec"], r["config"],
                                                            ("%.3g" % r["rel_diff"]) if r["rel_diff"] != "" else "",
                                                            r["status"]))
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["quantity", "case", "spec", "config", "rel_diff", "status"])
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
