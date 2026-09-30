"""Readers for one run, through the project's runplots loader (group_meeting_plots_v2 adapter, 2026-09-29).

The three adapter blocks of animplots v1.0 (H5_KEYS, HIST_COLUMNS, RUN_KEYS) are replaced by runplots.loaders.Run,
which already maps every lane of the project:
  run.json            <run>/setup/run.json (runplots RUN_FILES)
  outputs             <run>/output/**/domain/data_*.h5, time from the h5 'time' dataset; JAX-Fluids stores buffer.T, so
                      every array is read with .T -> (nx, ny, nz) and velocity (3, nx, ny, nz)
  history             <run>/tables/diagnostics.csv through runplots HIST_COLUMNS / GEO_HIST_COLUMNS (lane ratio
                      lambda_diff/lambda_ac, max Mach, pressure-jump radius R_s, shock Mach number M_s with the runplots
                      front-gap rules)
Duplicate output times (restart-chain seams write the restart state again) are dropped: the first file of each time
(rounded to 1e-9) is kept, and the dropped files are reported.
"""
import os

import numpy as np

RUN_KEYS = ("gamma", "R", "kappa0", "kappa_exponent", "mu", "N", "T0", "E0", "rho0", "xi0", "lane", "name")


def load_run(run_dir):
    from runplots.loaders import Run
    rp = Run(run_dir)
    raw = rp.params
    run = {k: raw[k] for k in RUN_KEYS if raw.get(k) is not None}
    run.setdefault("gamma", 5.0 / 3.0)
    run.setdefault("R", 1.0 / run["gamma"])
    run.setdefault("kappa0", 0.0)
    run.setdefault("kappa_exponent", 3)
    run.setdefault("mu", 0.0)
    run.setdefault("T0", 1.0)
    run.setdefault("rho0", 1.0)
    if raw.get("heater"):
        run["Q0"] = float(raw["heater"]["Q0"])
    run["forced"] = bool(raw.get("Q_power")) or bool(raw.get("heater"))
    run["cv"] = run["R"] / (run["gamma"] - 1.0)
    run["cp"] = run["gamma"] * run["cv"]
    run["c0"] = float(np.sqrt(run["gamma"] * run["R"] * run["T0"]))
    run["p0"] = run["rho0"] * run["R"] * run["T0"]
    run["raw"] = raw
    run["rp"] = rp
    run["dir"] = os.path.abspath(run_dir)
    return run


def list_outputs(run):
    """sorted list of (t, path), duplicate times removed (first file kept)."""
    rp = run["rp"]
    out, seen, dropped = [], set(), []
    for t, f in zip(rp.times, rp.files):
        key = round(float(t), 9)
        if key in seen:
            dropped.append(f)
            continue
        seen.add(key)
        out.append((float(t), f))
    if dropped:
        print("duplicate output times dropped: %d files" % len(dropped), flush=True)
    run["dropped_duplicates"] = dropped
    return out


def load_output(path, run):
    """dict with rho, p, T, u, v, w (nx,ny,nz), x, y, z (1D cell centres), dx, and the domain box."""
    import h5py
    rp = run["rp"]
    rho = np.asarray(rp._read(path, "rho"), dtype=np.float64)
    p = np.asarray(rp._read(path, "p"), dtype=np.float64)
    T = rp._read(path, "T")
    T = np.asarray(T, dtype=np.float64) if T is not None else p / (rho * run["R"])
    vel = rp._read(path, "vel")
    if vel is not None and vel.ndim == 4:
        u, v, w = (np.asarray(vel[i], dtype=np.float64) for i in range(3))
    else:
        u, v, w = (np.asarray(rp._read(path, k), dtype=np.float64) for k in ("u", "v", "w"))
    with h5py.File(path, "r") as h:
        x = np.asarray(h["domain/gridX"], dtype=np.float64).ravel()
        y = np.asarray(h["domain/gridY"], dtype=np.float64).ravel()
        z = np.asarray(h["domain/gridZ"], dtype=np.float64).ravel()
    assert rho.shape == (len(x), len(y), len(z)), (rho.shape, len(x), len(y), len(z))
    dx = float(x[1] - x[0])
    box = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dx / 2, y[-1] + dx / 2, z[0] - dx / 2, z[-1] + dx / 2)
    return dict(rho=rho, p=p, T=T, u=u, v=v, w=w, x=x, y=y, z=z, dx=dx, box=box)


def load_history(run):
    """canonical history arrays from runplots: t, ratio, maxmach, Ms (shock Mach number) and r_shock (the front whose
    rate defines M_s: R_s for the blasts, x_s for planar runs), with their source columns."""
    rp = run["rp"]
    Hs = rp.history
    if not Hs:
        return None
    H = {"t": np.asarray(Hs["t"], dtype=float)}
    src = getattr(rp, "history_source", {})
    for k_out, k_rp in (("ratio", "ratio"), ("maxmach", "maxmach"), ("Ms", "shock_mach"), ("r_shock", "r_pjump")):
        if k_rp in Hs and np.isfinite(np.asarray(Hs[k_rp], dtype=float)).any():
            H[k_out] = np.asarray(Hs[k_rp], dtype=float)
    H["source"] = {k: src.get(k) for k in ("ratio", "maxmach", "shock_mach", "r_pjump", "x_s") if src.get(k)}
    return H
