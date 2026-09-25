"""P1 lane k0: post-processing diagnostics of one pilot run (P1_SPEC.md sec. 8).

Pure numpy/scipy/h5py/matplotlib/scikit-image -- NO jax import (safe on any node).

Usage (layout v2: cwd = <run>/code, --run-dir = the run root):
  python diagnostics.py --run-dir ..

Reads  <run-dir>/setup/run_meta.json, <run-dir>/tables/step_history.csv (written by run_pilot.py) and the
JAX-Fluids h5 outputs in run_meta["h5_dir"] if that folder exists, else <run-dir>/output/*/domain; the case /
numerical JSONs at run_meta's paths if they exist, else <run-dir>/setup/<same name>.  Writes <run-dir>/tables/:
  diagnostics.csv (one row per h5 file), fronts.csv, summary.json; PNGs directly to
  <run-dir>/plots/lane_diagnostics_png/ (PNG only).

Contract notes:
- Every run_meta key is read with [] (KeyError hard-fail, no numeric defaults; L011).
- Physics constants (gamma, R, mu, kappa(T), CFL) are read from the case / numerical JSONs.
- Population: the full periodic interior, N^3 cells (the h5 files carry no halos; L001).
- h5 arrays are stored transposed by the JAX-Fluids hdf5_writer (buffer.T) -> .T on read
  (stated by the task contract for JAX-Fluids 819edcd; not re-verified here).
- Non-finite fields at a time: that row gets status "nonfinite", its scalars NaN, and the
  script continues (L018).  Every float written to summary.json is checked with np.isfinite;
  non-finite values are written as null and listed in "null_fields" (L016).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

NOMINAL_TIMES = (0.0, 0.5, 1.0, 2.0)
LEVEL_LOW = 2.0                   # spec sec. 8; the high level (1+A)/2 is derived from run_meta A
DPI = 150
FIELD_INTERPOLATION = "gaussian"                    # every field canvas (imshow); user order 2026-09-25

CSV_COLS = ["t", "status", "step_count", "dt_used_last",
            "T_max", "T_min", "rho_min", "vmag_max", "mach_max", "p_max", "p_min", "p_mean",
            "dt_acoustic", "dt_heat_cp", "dt_heat_cv", "dt_viscous", "dt_formula", "binding",
            "mass", "momx", "momy", "momz", "energy",
            "mass_rel", "energy_rel", "mom_rel_x", "mom_rel_y", "mom_rel_z"]
FRONT_COLS = ["t", "level", "spot", "status", "radius", "n_cells"]
REL_COLS = ("mass_rel", "energy_rel", "mom_rel_x", "mom_rel_y", "mom_rel_z")


# ----------------------------------------------------------------------------- inputs
def load_meta(run_dir):
    with open(os.path.join(run_dir, "setup", "run_meta.json")) as fh:
        meta = json.load(fh)
    # layout v2 (2026-09-25): run_meta stores absolute pre-move paths; fall back to the moved locations
    if not os.path.isdir(meta["h5_dir"]):
        cands = sorted(glob.glob(os.path.join(run_dir, "output", "*", "domain")))
        if not cands:
            raise FileNotFoundError(f"run_meta h5_dir {meta['h5_dir']} missing and no {run_dir}/output/*/domain")
        meta["h5_dir"] = cands[0]
    for k in ("case_json", "numerical_json"):
        if not os.path.exists(meta[k]):
            meta[k] = os.path.join(run_dir, "setup", os.path.basename(meta[k]))
    out = {
        "h5_dir": meta["h5_dir"], "case_json": meta["case_json"],
        "numerical_json": meta["numerical_json"], "N": int(meta["N"]), "lane": str(meta["lane"]),
        "dt0": float(meta["dt0"]), "centres": np.asarray(meta["centres"], dtype=np.float64),
        "A": float(meta["A"]), "sigma": float(meta["sigma"]),
    }
    assert out["centres"].shape == (3, 3), out["centres"].shape
    return out


def load_physics(case_json, numerical_json):
    with open(case_json) as fh:
        case = json.load(fh)
    with open(numerical_json) as fh:
        numerical = json.load(fh)
    eos = case["material_properties"]["equation_of_state"]
    tr = case["material_properties"]["transport"]
    gamma = float(eos["specific_heat_ratio"])
    R = float(eos["specific_gas_constant"])
    c_v = R / (gamma - 1.0)
    return {
        "gamma": gamma, "R": R, "c_v": c_v, "c_p": gamma * c_v,
        "mu": float(tr["dynamic_viscosity"]["value"]),
        "kappa_str": tr["thermal_conductivity"]["value"],
        "kappa_fn": eval(tr["thermal_conductivity"]["value"], {"jnp": np}),
        "CFL": float(numerical["conservatives"]["time_integration"]["CFL"]),
        "ic_rho_str": case["initial_condition"]["rho"],
        "ic_p": float(case["initial_condition"]["p"]),
    }


def _float_or_nan(s):
    s = (s or "").strip()
    if s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_step_history(run_dir):
    cols = {"step": [], "t": [], "dt_used": [], "dt_next": [], "wall_step_s": []}
    with open(os.path.join(run_dir, "tables", "step_history.csv"), newline="") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in cols if c not in (rd.fieldnames or [])]
        if missing:
            raise KeyError(f"step_history.csv missing columns {missing}")
        for row in rd:
            for c in cols:
                cols[c].append(_float_or_nan(row[c]))
    return {c: np.asarray(v, dtype=np.float64) for c, v in cols.items()}


def list_h5(h5_dir):
    """All data_*.h5 files sorted by STORED time; exact duplicate times dropped (first kept)."""
    files = sorted(glob.glob(os.path.join(h5_dir, "data_*.h5")))
    if not files:
        raise FileNotFoundError(f"no data_*.h5 in {h5_dir}")
    items = []
    for f in files:
        with h5py.File(f, "r") as h:
            items.append((float(h["time"][()]), f))
    items.sort(key=lambda it: it[0])
    out, seen = [], set()
    for t, f in items:
        if t in seen:
            continue
        seen.add(t)
        out.append((t, f))
    return out, len(files)


def _cellsize(h, name):
    return float(np.min(np.asarray(h[name][()], dtype=np.float64)))


def read_h5(path, N):
    with h5py.File(path, "r") as h:
        d = {
            "t": float(h["time"][()]),
            "rho": np.asarray(h["primitives/density"][()], dtype=np.float64).T,
            "vel": np.asarray(h["primitives/velocity"][()], dtype=np.float64).T,
            "p": np.asarray(h["primitives/pressure"][()], dtype=np.float64).T,
            "T": np.asarray(h["primitives/temperature"][()], dtype=np.float64).T,
            "x": np.asarray(h["domain/gridX"][()], dtype=np.float64).ravel(),
            "y": np.asarray(h["domain/gridY"][()], dtype=np.float64).ravel(),
            "z": np.asarray(h["domain/gridZ"][()], dtype=np.float64).ravel(),
            "dx": _cellsize(h, "domain/cellsizeX"),
            "dy": _cellsize(h, "domain/cellsizeY"),
            "dz": _cellsize(h, "domain/cellsizeZ"),
        }
    for k in ("rho", "p", "T"):
        assert d[k].shape == (N, N, N), (k, d[k].shape, path)
    assert d["vel"].shape == (3, N, N, N), (d["vel"].shape, path)
    for k in ("x", "y", "z"):
        assert d[k].shape == (N,), (k, d[k].shape)
        assert np.all(np.diff(d[k]) > 0), f"grid{k.upper()} not increasing in {path}"
    # isotropic cube: the spec's dt formulas use one dx
    assert np.isclose(d["dx"], d["dy"], rtol=1e-12) and np.isclose(d["dx"], d["dz"], rtol=1e-12), \
        (d["dx"], d["dy"], d["dz"])
    return d


def fields_finite(d):
    return bool(all(np.all(np.isfinite(d[k])) for k in ("rho", "vel", "p", "T")))


# ----------------------------------------------------------------------------- scalars
def step_info(t, hist, dt0):
    """(number of steps with t_step <= t + 1e-12, dt_used of the last such step | dt0 if none)."""
    sel = hist["t"] <= t + 1e-12
    n = int(np.count_nonzero(sel))
    if n == 0:
        return n, dt0
    idx = np.nonzero(sel)[0]
    last = idx[np.argmax(hist["t"][idx])]
    return n, float(hist["dt_used"][last])


def field_scalars(d, ph):
    rho, vel, p, T = d["rho"], d["vel"], d["p"], d["T"]
    dx = d["dx"]
    gamma, R, CFL = ph["gamma"], ph["R"], ph["CFL"]
    vmag = np.sqrt(np.sum(vel ** 2, axis=0))
    c_T = np.sqrt(gamma * R * T)              # local Mach uses c(T) (spec)
    c_snd = np.sqrt(gamma * p / rho)          # acoustic limit uses c = sqrt(gamma p / rho) (spec)
    kap = np.asarray(ph["kappa_fn"](T), dtype=np.float64)
    s = {
        "T_max": float(T.max()), "T_min": float(T.min()), "rho_min": float(rho.min()),
        "vmag_max": float(vmag.max()), "mach_max": float(np.max(vmag / c_T)),
        "p_max": float(p.max()), "p_min": float(p.min()), "p_mean": float(p.mean()),
        "dt_acoustic": CFL * dx / float(np.max(np.sum(np.abs(vel), axis=0) + 3.0 * c_snd)),
        "dt_heat_cp": CFL * 0.1 * dx ** 2 / float(np.max(kap / (rho * ph["c_p"]))),
        "dt_heat_cv": CFL * 0.1 * dx ** 2 / float(np.max(kap / (rho * ph["c_v"]))),
        "dt_viscous": CFL * (3.0 / 14.0) * dx ** 2 / float(np.max(ph["mu"] / rho)),
    }
    lim = {"acoustic": s["dt_acoustic"], "heat_cp": s["dt_heat_cp"], "viscous": s["dt_viscous"]}
    s["binding"] = min(lim, key=lim.get)
    s["dt_formula"] = lim[s["binding"]]
    vol = d["dx"] * d["dy"] * d["dz"]
    s["mass"] = float(rho.sum() * vol)
    s["momx"], s["momy"], s["momz"] = (float((rho * vel[i]).sum() * vol) for i in range(3))
    s["energy"] = float((p / (gamma - 1.0) + 0.5 * rho * vmag ** 2).sum() * vol)
    s["_M_ref"] = float((rho * c_snd).sum() * vol)
    return s


def add_relatives(rows, ref):
    """ref = the t0 row (None if that row is non-finite -> all relatives NaN)."""
    for r in rows:
        if ref is None or r["status"] != "ok":
            for k in REL_COLS:
                r[k] = np.nan
            continue
        r["mass_rel"] = (r["mass"] - ref["mass"]) / ref["mass"]
        r["energy_rel"] = (r["energy"] - ref["energy"]) / ref["energy"]
        for a, k in zip("xyz", ("momx", "momy", "momz")):
            r[f"mom_rel_{a}"] = (r[k] - ref[k]) / ref["_M_ref"]


# ----------------------------------------------------------------------------- fronts
class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def periodic_components(mask):
    """6-connected labels of mask, merged across the three pairs of periodic faces.

    Returns (root_label_array, counts indexed by root label, set of roots that wrap a face)."""
    lab, n = ndimage.label(mask)          # default structure = 6-connectivity in 3D
    uf = _UF(n + 1)
    face_labels = set()
    for ax in range(3):
        a = np.take(lab, 0, axis=ax)
        b = np.take(lab, -1, axis=ax)
        both = (a > 0) & (b > 0)
        for la, lb in set(zip(a[both].tolist(), b[both].tolist())):
            uf.union(la, lb)
            face_labels.update((la, lb))
    roots = np.array([uf.find(i) for i in range(n + 1)], dtype=np.int64)
    root_lab = roots[lab]
    counts = np.bincount(root_lab.ravel(), minlength=n + 1)
    wraps = {int(roots[l]) for l in face_labels}
    return root_lab, counts, wraps


def nearest_index(grid, c):
    return int(np.argmin(np.abs(grid - c)))


def front_rows(d, centres, levels):
    rows = []
    vol = d["dx"] * d["dy"] * d["dz"]
    idx = [(nearest_index(d["x"], c[0]), nearest_index(d["y"], c[1]), nearest_index(d["z"], c[2]))
           for c in centres]
    for lev in levels:
        root_lab, counts, wraps = periodic_components(d["T"] >= lev)
        comp = [int(root_lab[i]) if d["T"][i] >= lev else 0 for i in idx]
        for s, c in enumerate(comp):
            if c == 0:
                rows.append({"t": d["t"], "level": lev, "spot": s + 1, "status": "below",
                             "radius": 0.0, "n_cells": 0})
                continue
            n_cells = int(counts[c])
            radius = (3.0 * n_cells * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
            status = "merged" if any(c == o for j, o in enumerate(comp) if j != s) else "ok"
            if c in wraps:
                status += "|wraps"
            rows.append({"t": d["t"], "level": lev, "spot": s + 1, "status": status,
                         "radius": float(radius), "n_cells": n_cells})
    return rows


# ----------------------------------------------------------------------------- self-checks
def self_check(d0, meta, ph, row0):
    """t0 checks (L003): EOS identity, and T_max vs two analytic references:
    (i) the case JSON's own rho lambda, T = p_IC/(rho R) -- the production IC string (L011);
    (ii) 1 + (A-1)*sum_k exp(-|x-x_k|^2/(2 sigma^2)) from run_meta (plain, non-periodic
         distance, as in the IC lambda).  The amplitude is A-1 = 9, not A: P1_SPEC sec. 2-3
         write T = 1 + 9*sum with peak T = A = 10; "1 + A*sum" would peak at 11.
    The EOS identity is weak evidence: JAX-Fluids likely derives the stored T from p and rho
    (not verified here), in which case it only tests round-off, not the physics (L008)."""
    X, Y, Z = np.meshgrid(d0["x"], d0["y"], d0["z"], indexing="ij")
    g = sum(np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2.0 * meta["sigma"] ** 2))
            for c in meta["centres"])
    T_meta = 1.0 + (meta["A"] - 1.0) * g
    rho_ic = np.asarray(eval(ph["ic_rho_str"], {"jnp": np})(X, Y, Z), dtype=np.float64)
    T_json = ph["ic_p"] / (rho_ic * ph["R"])
    out = {
        "t": d0["t"],
        "eos_max_abs_rhoRT_minus_p": float(np.max(np.abs(d0["rho"] * ph["R"] * d0["T"] - d0["p"]))),
        "T_max_h5": float(d0["T"].max()),
        "T_max_analytic_meta_1_plus_Aminus1_sum": float(T_meta.max()),
        "T_max_analytic_case_json_lambda": float(T_json.max()),
        "max_abs_T_h5_minus_T_case_json_lambda": float(np.max(np.abs(d0["T"] - T_json))),
        "max_abs_T_meta_minus_T_case_json_lambda": float(np.max(np.abs(T_meta - T_json))),
        "dt0_run_meta": meta["dt0"],
        "dt_formula_at_t0": row0["dt_formula"],
        "dt0_over_dt_formula_at_t0": meta["dt0"] / row0["dt_formula"],
    }
    out["T_max_h5_minus_analytic_meta"] = out["T_max_h5"] - out["T_max_analytic_meta_1_plus_Aminus1_sum"]
    out["T_max_h5_minus_analytic_case_json"] = out["T_max_h5"] - out["T_max_analytic_case_json_lambda"]
    faces = np.concatenate([np.take(d0["T"], i, axis=a).ravel() for a in range(3) for i in (0, -1)])
    out["face_max_abs_T_minus_1"] = float(np.max(np.abs(faces - 1.0)))
    return out


# ----------------------------------------------------------------------------- plots
def _extent(d):
    h = d["dx"] / 2.0
    return [d["x"][0] - h, d["x"][-1] + h, d["y"][0] - h, d["y"][-1] + h]


def plot_slice(d, field, k, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(d[field][:, :, k].T, origin="lower", extent=_extent(d), cmap="seismic",
                   interpolation=FIELD_INTERPOLATION,
                   aspect="equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _col(rows, k):
    return np.array([r[k] for r in rows], dtype=np.float64)


def plot_lines(path, t, series, ylabel, logy=False, symlog=False):
    fig, ax = plt.subplots(figsize=(6, 4))
    for lab, y in series:
        ax.plot(t, y, marker=".", label=lab)
    ax.set_xlabel("t")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    if symlog:
        nz = [np.abs(y[np.isfinite(y) & (y != 0)]) for _, y in series]
        nz = np.concatenate(nz) if nz else np.array([])
        linthresh = float(np.min(nz)) if nz.size else 1e-16
        ax.set_yscale("symlog", linthresh=max(linthresh, 1e-16))
    if len(series) > 1:
        ax.legend()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(out, rows, hist, fronts, levels):
    t = _col(rows, "t")
    plot_lines(os.path.join(out, "ts_T.png"), t,
               [("T_max", _col(rows, "T_max")), ("T_min", _col(rows, "T_min"))], "T")
    plot_lines(os.path.join(out, "ts_rho_min.png"), t, [("rho_min", _col(rows, "rho_min"))], "min rho")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    a1.plot(t, _col(rows, "mach_max"), marker=".")
    a1.set_ylabel("max local Mach")
    a2.plot(t, _col(rows, "vmag_max"), marker=".")
    a2.set_ylabel("max |v|")
    a2.set_xlabel("t")
    fig.savefig(os.path.join(out, "ts_mach.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    plot_lines(os.path.join(out, "ts_pressure.png"), t,
               [("p_max", _col(rows, "p_max")), ("p_min", _col(rows, "p_min")),
                ("p_mean", _col(rows, "p_mean"))], "p")
    fig, ax = plt.subplots(figsize=(6, 4))
    ok = np.isfinite(hist["t"]) & np.isfinite(hist["dt_used"])
    ax.plot(hist["t"][ok], hist["dt_used"][ok], lw=1, label="dt_used")
    for k in ("dt_acoustic", "dt_heat_cp", "dt_heat_cv", "dt_viscous"):
        ax.plot(t, _col(rows, k), marker="o", ms=3, label=k)
    ax.set_yscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("dt")
    ax.legend()
    fig.savefig(os.path.join(out, "ts_dt.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    plot_lines(os.path.join(out, "ts_conservation.png"), t,
               [(k, _col(rows, k)) for k in REL_COLS], "relative change", symlog=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for lev, ls in zip(levels, ("-", "--")):
        for spot in (1, 2, 3):
            fr = [f for f in fronts if f["level"] == lev and f["spot"] == spot
                  and f["status"] not in ("below", "nonfinite")]
            if fr:
                ax.plot([f["t"] for f in fr], [f["radius"] for f in fr], ls, marker=".",
                        label=f"T={lev:g} spot {spot}")
    ax.set_xlabel("t")
    ax.set_ylabel("front radius")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.savefig(os.path.join(out, "ts_fronts.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_iso(d, level, path):
    from skimage.measure import marching_cubes
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    verts, faces, _, _ = marching_cubes(d["T"], level=level, spacing=(d["dx"], d["dy"], d["dz"]))
    verts = verts + np.array([d["x"][0], d["y"][0], d["z"][0]])
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    mesh = Poly3DCollection(verts[faces], alpha=0.6, linewidths=0)
    mesh.set_facecolor(plt.get_cmap("seismic")(0.85))
    ax.add_collection3d(mesh)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- output
def write_csv(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(float(r[c])) if isinstance(r[c], (float, np.floating)) else r[c])
                        for c in cols})


def to_json(v, name, null_fields):
    """np.isfinite on every float (L016); non-finite -> null, path recorded in null_fields."""
    if isinstance(v, dict):
        return {k: to_json(x, f"{name}.{k}", null_fields) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_json(x, f"{name}[{i}]", null_fields) for i, x in enumerate(v)]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if np.isfinite(v):
            return float(v)
        null_fields.append(name)
        return None
    return v


def nearest_file(times, target):
    return int(np.argmin(np.abs(np.asarray(times) - target)))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-root", default=None,
                    help="write tables/ and plots/lane_diagnostics_png/ under this dir instead of <run-dir> "
                         "(re-checks of an archived run; inputs stay read-only). Default: <run-dir>")
    args = ap.parse_args()
    run_dir = args.run_dir
    out_root = run_dir if args.out_root is None else args.out_root
    out = os.path.join(out_root, "tables")                                # csv/json (layout v2)
    png_out = os.path.join(out_root, "plots", "lane_diagnostics_png")     # PNG-only folder
    os.makedirs(out, exist_ok=True)
    os.makedirs(png_out, exist_ok=True)

    meta = load_meta(run_dir)
    ph = load_physics(meta["case_json"], meta["numerical_json"])
    hist = load_step_history(run_dir)
    files, n_raw = list_h5(meta["h5_dir"])
    times = [t for t, _ in files]
    N = meta["N"]
    levels = ((1.0 + meta["A"]) / 2.0, LEVEL_LOW)     # (5.5, 2.0) for A = 10 (spec sec. 8)

    sel = {nt: nearest_file(times, nt) for nt in NOMINAL_TIMES}
    keep = set(sel.values())
    rows, fronts, kept, first = [], [], {}, None
    for i, (_, path) in enumerate(files):
        d = read_h5(path, N)
        if first is None:
            first = d
        n_steps, dt_last = step_info(d["t"], hist, meta["dt0"])
        row = {c: np.nan for c in CSV_COLS}
        row.update({"t": d["t"], "step_count": n_steps, "dt_used_last": dt_last, "binding": ""})
        if not fields_finite(d):
            row["status"] = "nonfinite"
            rows.append(row)
            for lev in levels:
                for s in (1, 2, 3):
                    fronts.append({"t": d["t"], "level": lev, "spot": s, "status": "nonfinite",
                                   "radius": np.nan, "n_cells": 0})
            print(f"t={d['t']:.6f} NONFINITE fields -- row skipped", flush=True)
            continue
        row["status"] = "ok"
        row.update(field_scalars(d, ph))
        rows.append(row)
        fronts.extend(front_rows(d, meta["centres"], levels))
        if i in keep:
            kept[i] = d
        print(f"t={d['t']:.6f} steps={n_steps} T_max={row['T_max']:.6g} binding={row['binding']}",
              flush=True)

    ref = rows[0] if rows[0]["status"] == "ok" else None
    add_relatives(rows, ref)
    write_csv(os.path.join(out, "diagnostics.csv"), rows, CSV_COLS)
    write_csv(os.path.join(out, "fronts.csv"), fronts, FRONT_COLS)

    # plots
    notes = []
    k_mid = nearest_index(first["z"], meta["centres"][0][2])   # z-plane through spot 1 (0.30)
    stored = {}
    for nt, i in sel.items():
        stored[f"{nt:.1f}"] = times[i]
        if i not in kept:
            notes.append(f"slices at nominal t={nt:.1f} skipped: fields non-finite")
            continue
        for field in ("T", "rho", "p"):
            plot_slice(kept[i], field, k_mid, os.path.join(png_out, f"slice_{field}_t{nt:.1f}.png"))
    plot_timeseries(png_out, rows, hist, fronts, levels)
    i_iso = sel[1.0]
    iso = {"t": times[i_iso], "level": LEVEL_LOW, "plotted": False}
    if i_iso not in kept:
        iso["skipped_reason"] = "fields non-finite"
    elif not kept[i_iso]["T"].max() >= LEVEL_LOW:
        iso["skipped_reason"] = f"T.max()={float(kept[i_iso]['T'].max())!r} < {LEVEL_LOW}"
    else:
        plot_iso(kept[i_iso], LEVEL_LOW, os.path.join(png_out, "iso_T2_t1.0.png"))
        iso["plotted"] = True

    # summary
    wall = hist["wall_step_s"]
    fin_w = np.isfinite(wall)
    late = fin_w & (hist["step"] >= 10)
    dts = hist["dt_used"][np.isfinite(hist["dt_used"])]
    all_finite = bool(all(r["status"] == "ok" for r in rows)
                      and all(np.isfinite(r[c]) for r in rows for c in CSV_COLS
                              if c not in ("status", "binding")))
    summary = {
        "lane": meta["lane"], "N": N, "h5_dir": meta["h5_dir"],
        "population": "full periodic interior, N^3 cells",
        "momentum_normalisation": ("mom_rel_i = (mom_i - mom_i(t0)) / M_ref, "
                                   "M_ref = sum(rho*c)*dx^3 at t0, c = sqrt(gamma*p/rho)"),
        "energy_definition": "sum(p/(gamma-1) + 0.5*rho*|v|^2)*dx^3",
        "physics_from_json": {k: ph[k] for k in ("gamma", "R", "c_v", "c_p", "mu", "kappa_str", "CFL")},
        "front_levels": list(levels),
        "n_h5_files": n_raw, "n_h5_unique_times": len(files), "stored_times": times,
        "nominal_to_stored_time": stored,
        "slice_z_index": k_mid, "slice_z": float(first["z"][k_mid]),
        "scalars_at_nominal_times": {f"{nt:.1f}": {c: rows[i][c] for c in CSV_COLS}
                                     for nt, i in sel.items()},
        "fronts_at_nominal_times": {f"{nt:.1f}": [f for f in fronts if f["t"] == times[i]]
                                    for nt, i in sel.items()},
        "wall_step_s_mean_step_ge_10": float(np.mean(wall[late])) if np.any(late) else np.nan,
        "wall_step_s_n_rows_step_ge_10": int(np.count_nonzero(late)),
        "wall_step_s_mean_all_rows": float(np.mean(wall[fin_w])) if np.any(fin_w) else np.nan,
        "wall_step_s_n_rows_all": int(np.count_nonzero(fin_w)),
        "total_steps": int(len(hist["step"])),
        "last_step_t": float(np.nanmax(hist["t"])) if len(hist["t"]) else np.nan,
        "dt_used_min": float(dts.min()) if dts.size else np.nan,
        "dt_used_max": float(dts.max()) if dts.size else np.nan,
        "all_finite": all_finite,
        "iso_surface": iso,
        "notes": notes,
        "self_check": (self_check(first, meta, ph, rows[0]) if rows[0]["status"] == "ok"
                       else {"skipped_reason": "t0 fields non-finite"}),
    }
    null_fields = []
    js = to_json(summary, "summary", null_fields)
    js["null_fields"] = null_fields
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(js, fh, indent=2, allow_nan=False)
    print(f"diagnostics written to {out}; all_finite={all_finite}; null_fields={len(null_fields)}")


if __name__ == "__main__":
    main()
