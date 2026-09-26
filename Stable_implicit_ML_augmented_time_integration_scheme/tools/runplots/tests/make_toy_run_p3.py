"""Write toy P3 runs (one per P3 geometry, both planar_x kinds) in the restructured layout the loader expects:
<base>/cases/toy_<lane>/runs/N32/{setup/case_toy_<lane>.json, setup/run_meta.json, tables/diagnostics.csv,
output/<case>/domain/data_<t>.h5}.  The case JSON carries the P3_DESIGN sec. 1 ICs as JAX-Fluids lambdas, so
tools/make_runjson.py (full mode + --add-setup-keys) derives run.json from it exactly as for a real P3 run; the
diagnostics.csv follows the P3_DESIGN sec. 4 contract (P2 generic column names + the geometry columns, computed here from
the toy fields by the contract definitions; string columns status/binding_field included, as in the real tables).

    python tools/runplots/tests/make_toy_run_p3.py <base> [--no-h5]      (--no-h5: case/meta/csv only, numpy only)
Lanes: TGV_k2 (periodic_3d), SLABp_k1 (planar_x, pressurized slab), KH_k1 (shear_y; N32 and a second grid N16 for the family
grid overlay), BLOB_k1 (planar_x, shock + hot blobs), BLOBc_k1 (planar_x, shock + cold dense clouds, sec. 7;
the csv carries V_hot AND V_cold/M_cold for both BLOB toys, so the per-family selection is exercised).
The fields after t = 0 are synthetic (smooth decay / front motion), not solutions: the toy tests the plotting contract.
numpy (+ h5py unless --no-h5); no runplots import.
"""
import csv, hashlib, json, os, sys
import numpy as np

G, R = 5.0 / 3.0, 0.6
PI = np.pi


def tanh_band(s, a, b, d):
    return 0.5 * (np.tanh((s - a) / d) - np.tanh((s - b) / d))


# ---- case ICs: lambda strings (what the case JSON carries) --------------------------------------------------------------
def ic_tgv():
    V0, p0, rho0, Tb, eps = 0.35, 0.6, 1.0, 1.0, 0.5
    P = f"({p0} + ({rho0}*{V0}**2/16.0)*(jnp.cos(4.0*jnp.pi*x) + jnp.cos(4.0*jnp.pi*y))*(jnp.cos(4.0*jnp.pi*z) + 2.0))"
    T = f"({Tb}*(1.0 + {eps}*jnp.cos(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)))"
    return dict(rho=f"lambda x, y, z: {P}/({R}*{T})", p=f"lambda x, y, z: {P}",
                u=f"lambda x, y, z: {V0}*jnp.sin(2.0*jnp.pi*x)*jnp.cos(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)",
                v=f"lambda x, y, z: -{V0}*jnp.cos(2.0*jnp.pi*x)*jnp.sin(2.0*jnp.pi*y)*jnp.cos(2.0*jnp.pi*z)", w=0.0), 0.05


def ic_slab():
    return dict(rho=1.0, u=0.0, v=0.0, w=0.0,
                p=f"lambda x, y, z: {R}*(1.0e-3 + 0.999*0.5*(jnp.tanh((x-0.45)*128.0) - jnp.tanh((x-0.55)*128.0)))"), 0.216


def ic_kh():
    s = "(0.5*(jnp.tanh((y-0.25)/0.03) - jnp.tanh((y-0.75)/0.03)))"
    return dict(p=0.6, rho=f"lambda x, y, z: 0.6/({R}*(1.0 + 3.0*{s}))", u=f"lambda x, y, z: 1.0*({s} - 0.5)",
                v="lambda x, y, z: 0.01*jnp.sin(4.0*jnp.pi*x)*(1.0 + 0.25*jnp.cos(2.0*jnp.pi*z))*"
                  "(jnp.exp(-(y-0.25)**2/(2.0*0.05**2)) + jnp.exp(-(y-0.75)**2/(2.0*0.05**2)))", w=0.0), 3e-3


BLOB_C = [(0.45, 0.50, 0.50), (0.62, 0.30, 0.35), (0.62, 0.70, 0.65)]


def ic_blobs(Tb=5.0):
    H = "(0.5*(jnp.tanh((x-0.1)*256.0) - jnp.tanh((x-0.3)*256.0)))"
    b = "+".join(f"0.5*(1.0 - jnp.tanh((jnp.sqrt((x-{c[0]})**2+(y-{c[1]})**2+(z-{c[2]})**2) - 0.08)*128.0))" for c in BLOB_C)
    rho2 = (G + 1) * 4 / ((G - 1) * 4 + 2); p2 = 0.6 * (2 * G * 4 - (G - 1)) / (G + 1); u2 = 2.0 * (1 - 1 / rho2)
    return dict(rho=f"lambda x, y, z: {H}*{rho2!r} + (1.0 - {H})*0.6/({R}*(1.0 + {Tb - 1.0}*({b})))",
                p=f"lambda x, y, z: {H}*{p2!r} + (1.0 - {H})*0.6", u=f"lambda x, y, z: {H}*{u2!r}", v=0.0, w=0.0), 3.6e-2


def ic_clouds():
    """P3_DESIGN sec. 7: cold dense clouds Tb = 0.2 (rho_b = 5), same slab and centres"""
    ic, _ = ic_blobs(Tb=0.2)
    return ic, 5.0e-2


def ev(e, X, Y, Z):
    if isinstance(e, (int, float)): return np.full(X.shape, float(e))
    return np.broadcast_to(np.asarray(eval(e, {"__builtins__": {}, "jnp": np})(X, Y, Z), dtype=float), X.shape).copy()


# ---- synthetic evolution (t > 0) ------------------------------------------------------------------------------------------
def fields(kind, ic, t, X, Y, Z):
    F = {k: ev(ic[k], X, Y, Z) for k in ("rho", "u", "v", "w", "p")}
    if t == 0.0: return F
    if kind == "tgv":
        a = np.exp(-t); F["u"] *= a; F["v"] *= a
        T = 1.0 * (1.0 + 0.5 * np.exp(-2 * t) * np.cos(2 * PI * X) * np.cos(2 * PI * Y) * np.cos(2 * PI * Z))
        F["p"] = 0.6 + 0.35 ** 2 * a * a / 16 * (np.cos(4 * PI * X) + np.cos(4 * PI * Y)) * (np.cos(4 * PI * Z) + 2)
        F["rho"] = F["p"] / (R * T)
    elif kind == "slab":
        w = 0.05 + 0.1 * t; xs = min(0.05 + 0.5 * t ** (2 / 3), 0.49)
        T = 1e-3 + 0.999 * np.exp(-3 * t) * tanh_band(X, 0.5 - w, 0.5 + w, 1 / 128)
        pulse = np.exp(-((np.abs(X - 0.5) - xs) / 0.02) ** 2)
        F["rho"] = 1.0 + pulse; F["p"] = R * F["rho"] * T + 0.2 * pulse; F["u"] = 0.4 * np.sign(X - 0.5) * pulse
    elif kind == "kh":
        a = 0.03 + 0.02 * t; s = tanh_band(Y, 0.25, 0.75, a)
        F["u"] = s - 0.5; F["rho"] = 0.6 / (R * (1 + 3 * s)); F["v"] *= (1 + 5 * t)
    elif kind in ("shock_blobs", "clouds"):
        rho2 = (G + 1) * 4 / ((G - 1) * 4 + 2); p2 = 0.6 * (2 * G * 4 - (G - 1)) / (G + 1); u2 = 2.0 * (1 - 1 / rho2)
        H = sum(tanh_band(X + k, 0.1 + 0.5 * u2 * t, 0.3 + 2.0 * t, 1 / 256) for k in (-1, 0, 1, 2))
        H = np.clip(H, 0.0, 1.0)
        Tb = 1.0 + 4.0 * np.exp(-5 * t) if kind == "shock_blobs" else 1.0 - 0.8 * np.exp(-2 * t)
        B = sum(0.5 * (1 - np.tanh((np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - 0.08) * 128)) for c in BLOB_C)
        F["rho"] = H * rho2 + (1 - H) * 0.6 / (R * (1 + (Tb - 1) * B)); F["p"] = H * p2 + (1 - H) * 0.6; F["u"] = H * u2
    return F


def curl2(F, d):
    D = lambda f, a: (np.roll(f, -1, axis=a) - np.roll(f, 1, axis=a)) / (2 * d)
    return (D(F["w"], 1) - D(F["v"], 2)) ** 2 + (D(F["u"], 2) - D(F["w"], 0)) ** 2 + (D(F["v"], 0) - D(F["u"], 1)) ** 2


def half_width(s, prof, level, xc=0.5):
    """mean over both sides of max{|s - xc| : prof >= level} (NaN if a side never reaches the level)"""
    out = []
    for side in (s > xc, s < xc):
        hit = side & (prof >= level)
        out.append(np.max(np.abs(s[hit] - xc)) if hit.any() else np.nan)
    return float(np.mean(out))


def write(base, lane, kind, N=32, nt=11, tend=1.0, h5=True):
    ic, k0 = {"tgv": ic_tgv, "slab": ic_slab, "kh": ic_kh, "shock_blobs": ic_blobs, "clouds": ic_clouds}[kind]()
    name = f"toy_{lane}"
    run = os.path.join(base, "cases", name, "runs", f"N{N}")
    for d in ("setup", "tables", "output"): os.makedirs(os.path.join(run, d), exist_ok=True)
    case = dict(general=dict(case_name=name, end_time=tend, save_dt=tend / (nt - 1)),
                domain={k: dict(cells=N, range=[0.0, 1.0]) for k in ("x", "y", "z")},
                boundary_conditions={f: dict(type="PERIODIC") for f in ("east", "west", "north", "south", "top", "bottom")},
                initial_condition=ic,
                material_properties=dict(equation_of_state=dict(model="IdealGas", specific_heat_ratio=G, specific_gas_constant=R),
                                         transport=dict(dynamic_viscosity=dict(model="CUSTOM", value=1.0e-6), bulk_viscosity=0.0,
                                                        thermal_conductivity=dict(model="CUSTOM", value=f"lambda T: {k0} * T**3"))))
    cp = os.path.join(run, "setup", f"case_{name}.json")
    with open(cp, "w") as fh: json.dump(case, fh, indent=2)
    json.dump(dict(case_sha256=hashlib.sha256(open(cp, "rb").read()).hexdigest(), N=N, status="toy", kappa0=k0, mu=1e-6,
                   gamma=G, R=R), open(os.path.join(run, "setup", "run_meta.json"), "w"), indent=1)
    g = (np.arange(N) + 0.5) / N; dx = 1.0 / N
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    dom = os.path.join(run, "output", name, "domain"); os.makedirs(dom, exist_ok=True)
    rows = []; M0 = E0 = Ek0 = None; xs_prev = None
    for t in np.linspace(0.0, tend, nt):
        F = fields(kind, ic, float(t), X, Y, Z)
        rho, p = F["rho"], F["p"]; T = p / (rho * R)
        vel = np.stack([F["u"], F["v"], F["w"]]); sp = np.sqrt((vel ** 2).sum(0)); c = np.sqrt(G * p / rho)
        if h5:
            import h5py
            with h5py.File(os.path.join(dom, f"data_{t:.4f}.h5"), "w") as h:
                h["time"] = t
                h["domain/gridX"] = g; h["domain/gridY"] = g; h["domain/gridZ"] = g
                h["primitives/density"] = rho.T; h["primitives/pressure"] = p.T; h["primitives/temperature"] = T.T
                h["primitives/velocity"] = vel.T
        cv = R / (G - 1); alpha = k0 * T ** 3 / (rho * cv)
        lam_ac = 3 * np.max(sp + c) / dx; lam_diff = 12 * np.max(alpha) / dx ** 2
        Ek = float(np.sum(0.5 * rho * sp ** 2) * dx ** 3); Et = float(np.sum(p / (G - 1) + 0.5 * rho * sp ** 2) * dx ** 3)
        M = float(np.sum(rho) * dx ** 3)
        if M0 is None: M0, E0, Ek0 = M, Et, Ek
        row = dict(t=float(t), status="ok", max_T=T.max(), min_T=T.min(), min_rho=rho.min(), max_rho=rho.max(), min_p=p.min(),
                   max_p=p.max(), max_mach=float((sp / c).max()), lambda_diff_cv=lam_diff, lambda_ac_3vmag=lam_ac,
                   ratio_cv_over_ac_3vmag=lam_diff / lam_ac, dt_used_next_row=0.5 / max(lam_ac, lam_diff / 10),
                   dt_acoustic=0.5 * dx / np.max(3 * sp + c), dt_viscous=(3 / 14) * dx ** 2 / np.max(1e-6 / rho),
                   dt_heat_cp=0.1 * dx ** 2 / np.max(alpha / G), binding_field="heat_cp", mass_rel=(M - M0) / M0,
                   E_total_rel=(Et - E0) / E0, n_interp_lim_interval=0, E_kinetic=Ek,
                   enstrophy=float(np.sum(curl2(F, dx)) * dx ** 3), E_kin_over_E_kin0=(Ek / Ek0 if Ek0 > 0 else ""))
        if kind == "tgv":
            row.update(T_rms=float(np.sqrt(np.mean((T - T.mean()) ** 2))), T_contrast=float(T.max() - T.min()),
                       c8_T=float(T[N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1].mean()))
        elif kind == "slab":
            Tp, pp, rp = T.mean(axis=(1, 2)), p.mean(axis=(1, 2)), rho.mean(axis=(1, 2))
            xT = half_width(g, Tp, 100 * 1e-3); xs = half_width(g, pp, 2 * R * 1.0 * 1e-3)
            row.update(x_T=xT if np.isfinite(xT) else "", x_s=xs if np.isfinite(xs) else "",
                       planarity=float(np.max(rho.std(axis=(1, 2)) / rp)))
        elif kind == "kh":
            ub, Tb_ = F["u"].mean(axis=(0, 2)), T.mean(axis=(0, 2))
            row.update(theta=float(np.sum(0.25 - ub ** 2) * dx / 2), theta_T=float(np.sum((Tb_ - 1) * (4 - Tb_) / 9) * dx / 2),
                       v_rms=float(np.sqrt(np.mean(F["v"] ** 2))), T_contrast_y=float(Tb_.max() - Tb_.min()))
        elif kind in ("shock_blobs", "clouds"):
            pp = p.mean(axis=(1, 2)); dp = np.abs(np.roll(pp, -1) - np.roll(pp, 1)); xs = float(g[int(np.argmax(dp))])
            if xs_prev is not None and xs < xs_prev - 0.5: xs += 1.0
            xs_prev = xs
            row.update(x_s=xs if t < 0.35 else "", V_hot=float(np.sum(T > 3) * dx ** 3), T_max_blob=float(T.max()),
                       V_cold=float(np.sum(T < 0.6) * dx ** 3), M_cold=float(np.sum(rho[T < 0.6]) * dx ** 3))
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(run, "tables", "diagnostics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return run


LANES = (("TGV_k2", "tgv"), ("SLABp_k1", "slab"), ("KH_k1", "kh"), ("BLOB_k1", "shock_blobs"), ("BLOBc_k1", "clouds"))

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    base = args[0] if args else "/tmp/toyruns_p3"
    for lane, kind in LANES:
        print("toy run", write(base, lane, kind, h5="--no-h5" not in sys.argv))
    print("toy run", write(base, "KH_k1", "kh", N=16, h5="--no-h5" not in sys.argv))     # 2nd grid: family grid overlay
