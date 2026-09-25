"""P1 lane 10k0: per-output-time diagnostics of the thermal-wave pilot (P1_SPEC.md sec. 2, 3, 5, 8).

NO jax / jaxfluids import: numpy, scipy.ndimage, h5py, matplotlib (Agg); skimage lazily (iso-surface only).

  python diagnostics.py --run-dir .. --case ../setup/case_10k0_64.json --numerical ../setup/numerical_setup.json   (cwd = <run>/code)

Inputs (under --run-dir = the run root, layout v2; alias --results; written by run_pilot.py):
  output/<case_name>*/domain/data_*.h5   JAX-Fluids primitives; scalar arrays stored (Nz,Ny,Nx), velocity (Nz,Ny,Nx,3)
  tables/step_log.csv             step,t,dt,dt_next,wall_step_s (one row per step; dt = dt USED by that
                                  step, dt_next = dt JAX-Fluids computed from the post-step state, so
                                  at an output time dt_next should equal min(limits) of that state)
  snapshots/cons_*.npy+.json      (5,N,N,N) conservatives from JAX-Fluids' own converter (used for conservation, L004)
Outputs: <results>/tables/{diagnostics.csv, step_history.csv, summary.json}; *.png directly to
<results>/plots/lane_diagnostics_png/ (PNG only).
All physical parameters come from the JSON artifacts (L011). Exit 0 unless inputs are missing/inconsistent
or the transposition guard fails.
"""
import argparse, csv, glob, json, math, os, re, sys

import numpy as np
from scipy import ndimage
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIELD_INTERPOLATION = "gaussian"                    # every field canvas (imshow); user order 2026-09-25
CENTRES = [(0.30, 0.30, 0.30), (0.70, 0.50, 0.40), (0.40, 0.70, 0.70)]   # spec sec. 3
MIRROR = (0.40, 0.50, 0.70)          # x2 with x<->z swapped: cold if the (x,y,z) order is right
LEVELS = {"55": 5.5, "20": 2.0}      # spec sec. 8: (1+A)/2 and 2.0
T_TARGETS = (0.0, 0.5, 1.0, 2.0)
TOL_T = 1e-12


def fail(msg, code=2):
    print("DIAGNOSTICS HARD FAIL:", msg, file=sys.stderr)
    sys.exit(code)


def load_params(case_path, num_path):
    case, num = json.load(open(case_path)), json.load(open(num_path))
    mp = case["material_properties"]
    kstr = mp["transport"]["thermal_conductivity"]["value"]
    m = re.fullmatch(r"\s*lambda\s+T\s*:\s*([-+0-9.eE]+)\s*\*\s*T\s*\*\*\s*3\s*", str(kstr))
    if m is None:
        fail(f"thermal_conductivity string not of the form 'lambda T: <float> * T**3': {kstr!r}")
    dom = case["domain"]
    n = int(dom["x"]["cells"])
    for a in "xyz":   # isotropic unit cube is assumed by dx = 1/N below; refuse anything else
        if int(dom[a]["cells"]) != n or [float(v) for v in dom[a]["range"]] != [0.0, 1.0]:
            fail(f"domain axis {a} is not {n} cells on [0,1]: {dom[a]}")
    g = float(mp["equation_of_state"]["specific_heat_ratio"])
    R = float(mp["equation_of_state"]["specific_gas_constant"])
    cv = R / (g - 1.0)
    return dict(case_name=case["general"]["case_name"], N=n, dx=1.0 / n, gamma=g, R=R, cv=cv, cp=g * cv,
                mu=float(mp["transport"]["dynamic_viscosity"]["value"]), kappa0=float(m.group(1)),
                CFL=float(num["conservatives"]["time_integration"]["CFL"]))


def nearest_cell(pt, n):
    # cell centres are (i+0.5)/n on [0,1]; nearest index = rint(x*n - 0.5), wrapped (periodic)
    return tuple(int(np.rint(c * n - 0.5)) % n for c in pt)


def find_case_dir(results, case_name):
    cands = [d for d in glob.glob(os.path.join(results, "output", case_name + "*"))
             if os.path.isfile(os.path.join(d, "output.log"))]
    if not cands:
        fail(f"no {case_name}* folder with output.log under {results}/output")
    d = max(cands, key=lambda d: os.path.getmtime(os.path.join(d, "output.log")))
    print(f"case folder: {d}  (of {len(cands)} candidate(s))")
    return d


def list_h5(case_dir):
    files = glob.glob(os.path.join(case_dir, "domain", "data_*.h5"))
    if not files:
        fail(f"no data_*.h5 in {case_dir}/domain")
    by_t = {}
    for f in sorted(files):   # deterministic choice among same-time duplicates
        with h5py.File(f, "r") as h:
            t = float(np.asarray(h["time"][()]).reshape(-1)[0])
        if not any(abs(t - t0) < TOL_T for t0 in by_t):   # duplicate final file: keep the first seen
            by_t[t] = f
    return sorted(by_t.items())


def read_h5(path):
    # hdf5_writer stores buffer.T -> .T restores (x,y,z) indexing; velocity (Nz,Ny,Nx,3).T -> (3,Nx,Ny,Nz)
    with h5py.File(path, "r") as h:
        return {k: np.asarray(h["primitives/" + k][()], dtype=np.float64).T
                for k in ("density", "pressure", "temperature", "velocity")}


def read_step_log(results):
    p = os.path.join(results, "tables", "step_log.csv")
    if not os.path.isfile(p):
        fail(f"missing {p}")
    rows = list(csv.DictReader(open(p, newline="")))
    if not rows:
        fail(f"{p} is empty")
    return {k: np.array([float(r[k]) for r in rows]) for k in ("step", "t", "dt", "wall_step_s")}


def read_snapshots(results, p):
    d = os.path.join(results, "snapshots")
    if not os.path.isdir(d):
        fail(f"missing {d}: conservation needs the pipeline's own conservatives (L004/L010, no fallback)")
    snaps = []
    for f in sorted(glob.glob(os.path.join(d, "cons_*.npy"))):
        side = f[:-4] + ".json"
        if not os.path.isfile(side):
            fail(f"missing sidecar {side}")
        meta = json.load(open(side))
        if int(meta["N"]) != p["N"]:
            fail(f"{side}: N={meta['N']} != case N={p['N']}")
        if "kappa0" in meta and not math.isclose(float(meta["kappa0"]), p["kappa0"], rel_tol=1e-12):
            fail(f"{side}: kappa0={meta['kappa0']} != case kappa0={p['kappa0']} (wrong lane?)")
        snaps.append((float(meta["t"]), f))
    if not snaps:
        fail(f"no cons_*.npy in {d}")
    return snaps


def periodic_label(mask):
    """6-connected labels (ndimage default structure), then union labels touching across opposite faces."""
    lab, n = ndimage.label(mask)
    parent = list(range(n + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ax in range(3):
        a, b = np.take(lab, 0, axis=ax), np.take(lab, -1, axis=ax)
        both = (a > 0) & (b > 0)
        for i, j in set(zip(a[both].tolist(), b[both].tolist())):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n + 1)])
    return roots[lab]


def front_radii(T, level, spot_idx, dx):
    lab = periodic_label(T > level)
    counts = np.bincount(lab.ravel())
    roots = [int(lab[ix]) for ix in spot_idx]
    out = []
    for s, r in enumerate(roots):
        if r == 0:
            out.append((float("nan"), "below"))
            continue
        group = [k + 1 for k, rr in enumerate(roots) if rr == r]
        rad = (3.0 * counts[r] * dx ** 3 / (4.0 * math.pi)) ** (1.0 / 3.0)
        out.append((rad, "ok" if len(group) == 1 else "merged:" + "-".join(map(str, group))))
    return out


def fmt(v):
    return v if isinstance(v, str) else "%.10e" % v


def sval(x, reason):
    """summary scalar: finite float, or the explicit string 'nan' plus a reason (L016)."""
    return (float(x), None) if (x is not None and np.isfinite(x)) else ("nan", reason)


def put(summary, key, x, reason):
    v, why = sval(x, reason)
    summary[key] = v
    if why is not None:
        summary[key + "_reason"] = why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", "--results", dest="results", required=True,
                    help="run root (layout v2: holds setup/ tables/ snapshots/ output/ plots/)")
    ap.add_argument("--case", required=True)
    ap.add_argument("--numerical", required=True)
    ap.add_argument("--out-root", default=None,
                    help="write tables/ and plots/lane_diagnostics_png/ under this dir instead of --run-dir "
                         "(re-checks of an archived run; inputs stay read-only). Default: --run-dir")
    a = ap.parse_args()
    p = load_params(a.case, a.numerical)
    N, dx, g, R, CFL = p["N"], p["dx"], p["gamma"], p["R"], p["CFL"]
    out_root = a.results if a.out_root is None else a.out_root
    outdir = os.path.join(out_root, "tables")                             # csv/json (layout v2)
    pngdir = os.path.join(out_root, "plots", "lane_diagnostics_png")      # PNG-only folder
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(pngdir, exist_ok=True)

    h5list = list_h5(find_case_dir(a.results, p["case_name"]))
    log = read_step_log(a.results)
    snaps = read_snapshots(a.results, p)
    spot_idx = [nearest_cell(c, N) for c in CENTRES]
    kz = nearest_cell((0.0, 0.0, 0.30), N)[2]
    times = np.array([t for t, _ in h5list])
    slice_ids = sorted({int(np.argmin(abs(times - t))) for t in T_TARGETS})
    iso_id = int(np.argmin(abs(times - 1.0)))

    rows, slices, T_iso = [], {}, None
    Q0 = None
    first_nonfinite = None
    for i, (t, f) in enumerate(h5list):
        d = read_h5(f)
        rho, pr, T, vel = d["density"], d["pressure"], d["temperature"], d["velocity"]
        if rho.shape != (N, N, N) or vel.shape != (3, N, N, N):
            fail(f"{f}: shapes rho {rho.shape} vel {vel.shape}, expected N={N}")
        finite = all(np.all(np.isfinite(x)) for x in (rho, pr, T, vel))
        if not finite and first_nonfinite is None:
            first_nonfinite = t
        if i == 0:   # transposition guard (mandatory): hot at the three centres, cold at the x<->z mirror
            if abs(t) > TOL_T:
                fail(f"first h5 output is at t={t}, not t=0")
            hot = [float(T[ix]) for ix in spot_idx]
            cold = float(T[nearest_cell(MIRROR, N)])
            if not (min(hot) > 9.0 and cold < 2.0):
                fail(f"transposition guard: T at centres {hot} (need >9), T at mirror {cold} (need <2)")
            print(f"transposition guard OK: T(centres)={['%.4f' % h for h in hot]} T(mirror)={cold:.4f}")
        speed = np.sqrt(np.sum(vel ** 2, axis=0))
        c = np.sqrt(g * R * T)
        faces = np.concatenate([np.abs(np.take(T, j, axis=ax) - 1.0).ravel() for ax in range(3) for j in (0, N - 1)])
        kap = p["kappa0"] * T ** 3
        # limits as in JAX-Fluids time_step_size.py (spec sec. 5), each including the CFL factor
        lim = {"acoustic": CFL * dx / np.max(np.sum(np.abs(vel), axis=0) + 3.0 * c),
               "heat_cp": CFL * 0.1 * dx ** 2 / np.max(kap / (rho * p["cp"])),
               "heat_cv": CFL * 0.1 * dx ** 2 / np.max(kap / (rho * p["cv"])),
               "viscous": CFL * (3.0 / 14.0) * dx ** 2 / np.max(p["mu"] / rho)}
        phys = {k: lim[k] for k in ("acoustic", "heat_cp", "viscous")}
        binding = min(phys, key=phys.get) if all(np.isfinite(v) for v in phys.values()) else "nonfinite"
        # step history: last step with t_step <= t_out (JAX-Fluids clips dt to land on save times)
        j = int(np.searchsorted(log["t"], t + 1e-10, side="right")) - 1
        dt_used = log["dt"][j] if j >= 0 else float("nan")
        dt_next = log["dt"][j + 1] if j + 1 < len(log["dt"]) else float("nan")
        nsteps = float(log["step"][j]) if j >= 0 else 0.0
        # conservation from the pipeline's conservatives (L004)
        ts, sf = min(snaps, key=lambda s: abs(s[0] - t))
        if abs(ts - t) >= TOL_T:
            fail(f"no snapshot within {TOL_T} of h5 t={t} (nearest {ts})")
        U = np.load(sf)
        if U.shape != (5, N, N, N):
            fail(f"{sf}: shape {U.shape}")
        Q = {"mass": U[0].sum() * dx ** 3, "mom": [U[m].sum() * dx ** 3 for m in (1, 2, 3)],
             "energy": U[4].sum() * dx ** 3, "absmom": sum(np.abs(U[m]).sum() for m in (1, 2, 3)) * dx ** 3}
        if Q0 is None:
            Q0 = Q
        mref = Q0["absmom"] + Q0["mass"] * 1.0   # reference velocity 1 = c0 (spec sec. 2)
        row = {"t": t, "file": os.path.basename(f), "row_finite": "1" if finite else "0",
               "max_T": T.max(), "min_T": T.min(), "min_rho": rho.min(), "max_speed": speed.max(),
               "max_mach": np.max(speed / c), "max_p": pr.max(), "min_p": pr.min(), "mean_p": pr.mean(),
               "face_max_absTm1": faces.max(),
               "dt_acoustic": lim["acoustic"], "dt_heat_cp": lim["heat_cp"], "dt_heat_cv": lim["heat_cv"],
               "dt_viscous": lim["viscous"], "binding_limit": binding,
               "ratio_acoustic_over_heatcp": lim["acoustic"] / lim["heat_cp"],
               "dt_used": dt_used, "dt_next": dt_next, "cum_steps": nsteps,
               "mass": Q["mass"], "mass_rel": (Q["mass"] - Q0["mass"]) / abs(Q0["mass"]),
               "energy": Q["energy"], "energy_rel": (Q["energy"] - Q0["energy"]) / abs(Q0["energy"])}
        for m, ax in enumerate("xyz"):
            row[f"mom_{ax}_abs"] = abs(Q["mom"][m])
            row[f"mom_{ax}_over_absmom0_plus_mass0c0"] = Q["mom"][m] / mref
        for lk, lv in LEVELS.items():
            for s, (rad, st) in enumerate(front_radii(T, lv, spot_idx, dx), start=1):
                row[f"r{lk}_s{s}"], row[f"r{lk}_s{s}_status"] = rad, st
        rows.append(row)
        if i in slice_ids:
            slices[i] = {"T": T[:, :, kz].copy(), "rho": rho[:, :, kz].copy(), "p": pr[:, :, kz].copy()}
        if i == iso_id:
            T_iso = T.copy()

    # ---- CSVs + summary FIRST (plots cannot kill them) ----
    cols = list(rows[0].keys())
    with open(os.path.join(outdir, "diagnostics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r[k]) for k in cols])
    cum = np.cumsum(log["wall_step_s"])
    with open(os.path.join(outdir, "step_history.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "t", "dt", "wall_step_s", "cum_wall_s"])
        for k in range(len(cum)):
            w.writerow([int(log["step"][k])] + [fmt(float(x)) for x in
                                                 (log["t"][k], log["dt"][k], log["wall_step_s"][k], cum[k])])

    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    tt = col("t")
    S = {"case_folder_params": p, "n_output_times": len(rows), "kz_slice": kz, "z_slice": (kz + 0.5) * dx,
         "spot_cells": spot_idx, "plot_errors": {},
         "column_notes": {"mom_*_over_absmom0_plus_mass0c0": "momentum / (sum|rho u_i| dx^3 at t=0 + mass0 * 1.0), "
                          "reference velocity 1 = c0", "*_rel": "(Q-Q0)/|Q0| from snapshots/ conservatives",
                          "dt_*": "explicit limits incl. CFL factor", "cum_steps": "step number of last step <= t",
                          "dt_used": "dt of last step with t_step <= t_out; dt_next = following step"}}
    wall = log["wall_step_s"]
    late = wall[log["step"] >= 2]
    put(S, "mean_wall_step_s_all", wall.mean(), "empty log")
    put(S, "mean_wall_step_s_steps_ge2", late.mean() if late.size else float("nan"), "no steps >= 2")
    S["n_steps_excluded_from_ge2_mean"] = int(np.sum(log["step"] < 2))
    S["total_steps"] = int(len(wall))
    put(S, "first_step_dt", log["dt"][0], "non-finite dt")
    put(S, "final_t_step_log", log["t"][-1], "non-finite t")
    put(S, "final_t_h5", tt[-1], "non-finite t")
    put(S, "first_nonfinite_t", first_nonfinite if first_nonfinite is not None else float("nan"),
        "all fields finite at every output time")
    bl = [r["binding_limit"] for r in rows]
    cross, why = float("nan"), "binding limit never changes from heat_cp to acoustic"
    for k in range(1, len(bl)):
        if bl[k - 1] == "heat_cp" and bl[k] == "acoustic":
            y0 = math.log(rows[k - 1]["dt_heat_cp"] / rows[k - 1]["dt_acoustic"])
            y1 = math.log(rows[k]["dt_heat_cp"] / rows[k]["dt_acoustic"])
            cross = tt[k - 1] + (tt[k] - tt[k - 1]) * (-y0) / (y1 - y0)   # zero of the log ratio (linear interp)
            S["crossover_bracket"] = [tt[k - 1], tt[k]]
            break
    put(S, "crossover_t_heatcp_to_acoustic", cross, why)
    for lk in LEVELS:
        tm = [r["t"] for r in rows if any(r[f"r{lk}_s{s}_status"].startswith("merged") for s in (1, 2, 3))]
        put(S, f"first_merged_t_T{lk}", tm[0] if tm else float("nan"), "no merge at any output time")
    fin = np.array([r["row_finite"] == "1" for r in rows])
    put(S, "global_min_rho", col("min_rho")[fin].min() if fin.any() else float("nan"), "no finite rows")
    put(S, "global_max_mach", col("max_mach")[fin].max() if fin.any() else float("nan"), "no finite rows")
    S["min_max_over_finite_rows_only"] = int(fin.sum())
    S["plot_key"] = {
        "ts_T.png": {"red": "max_T", "blue": "min_T"}, "ts_rho.png": {"black": "min_rho"},
        "ts_mach.png": {"black": "max_mach"}, "ts_p.png": {"red": "max_p", "blue": "min_p", "black": "mean_p"},
        "ts_conservation.png": {"black": "mass_rel", "red": "energy_rel"},
        "ts_fronts_55.png": {"blue": "spot 1", "red": "spot 2", "green": "spot 3"},
        "ts_fronts_20.png": {"blue": "spot 1", "red": "spot 2", "green": "spot 3"},
        "ts_dt.png": {"line black": "dt_used (step_log)", "blue o": "dt_acoustic", "red s": "dt_heat_cp",
                      "orange ^": "dt_heat_cv", "green x": "dt_viscous"},
        "slice_*.png": f"field[:,:,k={kz}].T at z={(kz + 0.5) * dx:.7f}, x horizontal, raw units",
        "iso_T2_t*.png": "T=2.0 iso-surface (marching cubes, vertices shifted by +dx/2 to cell centres)"}
    spath = os.path.join(outdir, "summary.json")

    def write_summary():
        with open(spath, "w") as fh:
            json.dump(S, fh, indent=2)
    write_summary()

    # ---- plots, each isolated ----
    def plot(name, fn):
        try:
            fig = fn()
            fig.savefig(os.path.join(pngdir, name), dpi=150)
            plt.close(fig)
        except Exception as e:   # recorded, never fatal
            S["plot_errors"][name] = f"{type(e).__name__}: {e}"
            plt.close("all")

    for i, sl in slices.items():
        for fld, arr in sl.items():
            def f_slice(arr=arr, fld=fld):
                fig, ax = plt.subplots(figsize=(5, 4.2))
                im = ax.imshow(arr.T, origin="lower", extent=[0, 1, 0, 1], aspect="equal", cmap="seismic",
                               interpolation=FIELD_INTERPOLATION)
                ax.set_xlabel("x"), ax.set_ylabel("y")
                fig.colorbar(im, ax=ax, label=fld)
                return fig
            plot(f"slice_{fld}_t{tt[i]:.2f}.png", f_slice)

    def ts(keys_colors, ylabel, logy=False):
        def fn():
            fig, ax = plt.subplots(figsize=(6, 3.8))
            for k, cc in keys_colors:
                ax.plot(tt, col(k), color=cc, marker=".")
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel("t"), ax.set_ylabel(ylabel)
            fig.tight_layout()
            return fig
        return fn
    plot("ts_T.png", ts([("max_T", "red"), ("min_T", "blue")], "T"))
    plot("ts_rho.png", ts([("min_rho", "black")], "min rho"))
    plot("ts_mach.png", ts([("max_mach", "black")], "max Mach"))
    plot("ts_p.png", ts([("max_p", "red"), ("min_p", "blue"), ("mean_p", "black")], "p"))
    plot("ts_conservation.png", ts([("mass_rel", "black"), ("energy_rel", "red")], "relative change"))
    for lk in LEVELS:
        plot(f"ts_fronts_{lk}.png", ts([(f"r{lk}_s{s}", cc) for s, cc in zip((1, 2, 3), ("blue", "red", "green"))],
                                       f"front radius T={LEVELS[lk]}"))

    def f_dt():
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(log["t"], log["dt"], color="black", lw=1)
        for k, cc, mk in (("dt_acoustic", "blue", "o"), ("dt_heat_cp", "red", "s"),
                          ("dt_heat_cv", "orange", "^"), ("dt_viscous", "green", "x")):
            ax.plot(tt, col(k), ls="none", color=cc, marker=mk)
        ax.set_yscale("log"), ax.set_xlabel("t"), ax.set_ylabel("dt")
        fig.tight_layout()
        return fig
    plot("ts_dt.png", f_dt)

    try:
        from skimage.measure import marching_cubes
    except ImportError as e:
        marching_cubes = None
        S["iso_surface"] = f"skipped: skimage missing ({e})"
    if marching_cubes is not None and T_iso is not None:
        def f_iso():
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            verts, faces_, _, _ = marching_cubes(T_iso, level=2.0, spacing=(dx, dx, dx))
            verts = verts + 0.5 * dx   # index 0 is the cell centre at dx/2
            fig = plt.figure(figsize=(6, 6))
            ax = fig.add_subplot(projection="3d")
            ax.add_collection3d(Poly3DCollection(verts[faces_], facecolor="tab:red", edgecolor="none", alpha=0.6))
            ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_zlim(0, 1), ax.set_box_aspect((1, 1, 1))
            ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
            return fig
        plot(f"iso_T2_t{tt[iso_id]:.2f}.png", f_iso)
        S.setdefault("iso_surface", f"iso_T2_t{tt[iso_id]:.2f}.png")
    write_summary()

    # ---- stdout table (sec. 8 scalars at t ~ 0, 0.5, 1, 2) ----
    keys = ["max_T", "min_T", "min_rho", "max_mach", "max_p", "min_p", "face_max_absTm1", "dt_acoustic",
            "dt_heat_cp", "dt_heat_cv", "dt_viscous", "binding_limit", "dt_used", "cum_steps", "mass_rel",
            "energy_rel", "r55_s1", "r55_s2", "r55_s3", "r20_s1", "r20_s2", "r20_s3", "r20_s1_status"]
    ids = [int(np.argmin(abs(tt - t))) for t in T_TARGETS]
    print("%-18s" % "t" + "".join("%14.4f" % tt[i] for i in ids))
    for k in keys:
        cells = [rows[i][k] for i in ids]
        print("%-18s" % k + "".join("%14s" % c if isinstance(c, str) else "%14.4e" % c for c in cells))
    if S["plot_errors"]:
        print("plot errors:", S["plot_errors"])
    print("wrote", outdir)


if __name__ == "__main__":
    main()
