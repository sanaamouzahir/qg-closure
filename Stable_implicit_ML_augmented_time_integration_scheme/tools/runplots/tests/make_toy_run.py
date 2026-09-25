"""Write toy runs in the exact layout the loader expects (JAX-Fluids HDF5 + diagnostics.csv + run.json).

    python tools/runplots/tests/make_toy_run.py [<base>] [--old-layout]

Default = the restructured layout (2026-09-25, runplots/paths.py): <base>/cases/toy_<lane>/runs/N32/ with setup/run.json,
tables/diagnostics.csv, output/thermal_wave-1/domain/data_<t>.h5; <base> then plays the experiment dir (family figures go
to <base>/family_plots/).  --old-layout writes the pre-restructure flat run dirs <base>/C3_64, <base>/S_64 (run.json,
diagnostics.csv and thermal_wave-1/ directly inside) to exercise the paths.py fallbacks.
numpy + h5py only; no runplots import.
"""
import os, sys, json, numpy as np, h5py

def write(run_dir, lane="C3", N=32, kappa0=0.216, nt=13, tend=1.2, gamma=5/3, old_layout=False):
    sub = (lambda d: run_dir) if old_layout else (lambda d: os.path.join(run_dir, d))     # setup/, tables/, output/
    for d in ("setup", "tables", "output"): os.makedirs(sub(d), exist_ok=True)
    dom = os.path.join(sub("output"), "thermal_wave-1", "domain"); os.makedirs(dom, exist_ok=True)
    g = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij"); R = np.sqrt((X - .5)**2 + (Y - .5)**2 + (Z - .5)**2)
    R_gas = 1 / gamma
    rows = []
    for k, t in enumerate(np.linspace(0, tend, nt)):
        rs = 0.33 * max(t, 1e-3)**0.4
        T = 1e-3 + 1.0 / (1 + (t / 0.15)**1.5) * np.exp(-(R / (0.06 + 0.16 * t))**2) + 0.05 * np.exp(-((R - rs) / 0.02)**2)
        rho = 1.0 - 0.9 * np.exp(-(R / (0.08 + 0.3 * t))**2) * (t > 0) + 2.0 * np.exp(-((R - rs) / 0.015)**2) * (t > 0)
        p = rho * R_gas * T
        vr = 0.4 * np.exp(-((R - rs) / 0.03)**2) * (t > 0)
        vel = np.stack([vr * (X - .5) / np.maximum(R, 1e-9), vr * (Y - .5) / np.maximum(R, 1e-9), vr * (Z - .5) / np.maximum(R, 1e-9)])
        with h5py.File(os.path.join(dom, f"data_{t:.4f}.h5"), "w") as h:
            h["time"] = t
            h["domain/gridX"] = g; h["domain/gridY"] = g; h["domain/gridZ"] = g
            # JAX-Fluids stores buffer.T: (nz,ny,nx) and (nz,ny,nx,3); loaders.Run._read applies .T to get back (3,nx,ny,nz)
            h["primitives/density"] = rho.T; h["primitives/pressure"] = p.T; h["primitives/temperature"] = T.T; h["primitives/velocity"] = vel.T
        c = np.sqrt(gamma * p / rho); dx = 1 / N
        lam_ac = 3 * np.max(np.sqrt((vel**2).sum(0)) + c) / dx
        lam_diff = 12 * np.max(kappa0 * T**3 / (rho * R_gas / (gamma - 1))) / dx**2
        rows.append(dict(t=t, maxT=T.max(), minrho=rho.min(), minp=p.min(), maxmach=(np.sqrt((vel**2).sum(0)) / c).max(),
                         lam_diff_cv=lam_diff, lam_ac=lam_ac, ratio_cv=lam_diff / lam_ac, dt=0.5 / max(lam_ac, lam_diff / 10),
                         dt_ac=0.5 / lam_ac, dt_heat=0.1 * dx**2 / max(kappa0 * T.max()**3 / (rho.min() * gamma * R_gas / (gamma - 1)), 1e-12),
                         dt_visc=25.0, r_shock=rs, r_front=0.5 * rs, ekin_frac=0.25 * np.exp(-t), mass_drift=1e-14, energy_drift=1e-14, limiter_count=0))
    import csv
    with open(os.path.join(sub("tables"), "diagnostics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(dict(name=f"toy_{lane}_{N}", lane=lane, gamma=gamma, R=R_gas, kappa0=kappa0, kappa_exponent=3, mu=1e-6, N=N, T0=1e-3,
                   E0=1.93e-3, rho0=1.0, xi0=1.1517,
                   # setup keys (make_runjson.py --add-setup-keys writes them for real runs from the case JSON)
                   domain=[[0.0, 1.0]] * 3, bulk_viscosity=0.0, slice_planes_z=[0.5],
                   ic=dict(kind="ball", Ts=1.0, T0=1e-3, r0=0.08, delta=1 / 128, centre=[0.5, 0.5, 0.5], rho=1.0)), open(os.path.join(sub("setup"), "run.json"), "w"), indent=1)

if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--old-layout"]; old = "--old-layout" in sys.argv[1:]
    base = args[0] if args else "/tmp/toyruns"
    for lane, kappa0 in (("C3", 0.216), ("S", 0.0)):
        d = os.path.join(base, f"{lane}_64") if old else os.path.join(base, "cases", f"toy_{lane}", "runs", "N32")
        write(d, lane, 32, kappa0, old_layout=old)
        print("toy run", d)
