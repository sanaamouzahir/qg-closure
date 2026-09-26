"""P2 lane K1_128: centre/cavity comparison of K1 at 64^3 (run ../N64_t1.2 of this case, read-only) and 128^3 (this run).
(Copy of the Q1_128 compare_centre.py; changes: kappa(T) from kappa_law.parse_kappa(run_meta["kappa"]) instead of the
hard-coded T^3 (L009 single source); per-output join of each run's own tables/diagnostics.csv columns (stiffness ratio,
max Mach, min rho, max T, shock radii, energy, limiter counts) and the 128/64 ratio of the stiffness ratios.)

Pure numpy (no jax).  Reads the conservative snapshots cons_t*.npy (5,N,N,N) float64 of both runs and, per output
time and per grid, computes on explicitly stated populations (L001):
  centre8   : the 8 cells touching the box centre (0.5,0.5,0.5) (even N: the centre is a cell corner);
              mean and min of rho, mean of T, mean and max of alpha_cv = kappa(T)/(rho c_v), kappa(T) = kappa_law.kappa_of.
  global    : min rho, max alpha_cv (and radius of its cell centre), max T, over ALL N^3 cells.
  shells    : shell means over bins of width dx_64 = 1/64 (SAME physical bins on both grids, so the two grids
              are compared on one population) at r in [0,1/64), [1/64,2/64), [2/64,3/64), [3/64,4/64), [6/64,7/64):
              rho, T, alpha_cv.
  mass_in   : sum(rho) dx^3 over cells with centre radius < 0.05 and < 0.10.
Physical constants (gamma, R, c_v, kappa law) come from each run's run_meta.json (L002/L009 single source).
  diag      : columns of each run's tables/diagnostics.csv (population: all N^3 cells, as that file states), matched on the
              output time; ratio_cv_over_ac_3vmag is lambda_diff(c_v)/lambda_ac(3|v|max+c).
Writes <r128>/tables/compare_centre_64_128.csv and .json (layout v2).
Usage (cwd = <run>/code): python compare_centre.py [--r64 ../../N64_t1.2] [--r128 ..]   (run roots)
"""
import argparse, glob, json, os, re
import csv, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Layout v2 (restructure 2026-09-25): this file lives in <run>/code/; RUN_ROOT = <run> holds setup/ (case +
# numerical JSONs, run_meta/conversion), tables/, snapshots/, output/ (JAX-Fluids h5), plots/, logs/.
RUN_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kappa_law import parse_kappa, kappa_of  # noqa: E402  (single source of kappa(T), L009)
DIAG_COLS = ("ratio_cv_over_ac_3vmag", "lambda_diff_cv", "lambda_ac_3vmag", "max_alpha_cv", "r_alpha_cv_max", "max_mach",
             "min_rho", "max_T", "shock_r_neggrad_axis_mean", "shock_r_pjump_axis_mean",
             "thermal_r_axis_mean", "E_total_rel", "mass_rel", "n_interp_lim_cum", "n_flux_lim_cum", "cum_steps")
EDGES = np.array([0, 1, 2, 3, 4, 6, 7]) / 64.0
BINS = [(0, 1), (1, 2), (2, 3), (3, 4), (6, 7)]      # in units of 1/64


def load_run(rdir):
    meta = json.load(open(os.path.join(rdir, "setup", "run_meta.json")))
    snaps = {}
    for p in sorted(glob.glob(os.path.join(rdir, "snapshots", "cons_t*.npy"))):
        t = float(re.search(r"cons_t([0-9.]+)\.npy", p).group(1))
        snaps[t] = p
    return meta, snaps


def metrics(cons, meta):
    g, R, cv = float(meta["gamma"]), float(meta["R"]), float(meta["cv"])
    k0, kn = parse_kappa(meta["kappa"])
    assert k0 == float(meta["kappa0"]) and kn == int(meta["kappa_exp"]), (meta["kappa"], meta["kappa0"], meta["kappa_exp"])
    N = cons.shape[1]
    dx = 1.0 / N
    rho = cons[0]
    ke = 0.5 * (cons[1]**2 + cons[2]**2 + cons[3]**2) / rho
    p = (g - 1.0) * (cons[4] - ke)
    T = p / (rho * R)
    a = kappa_of(T, k0, kn) / (rho * cv)
    x = (np.arange(N) + 0.5) * dx - 0.5
    r = np.sqrt(x[:, None, None]**2 + x[None, :, None]**2 + x[None, None, :]**2)
    h = N // 2
    c8 = (slice(h - 1, h + 1),) * 3
    m = {"N": N, "dx": dx,
         "c8_rho_mean": float(rho[c8].mean()), "c8_rho_min": float(rho[c8].min()),
         "c8_T_mean": float(T[c8].mean()), "c8_alpha_cv_mean": float(a[c8].mean()),
         "c8_alpha_cv_max": float(a[c8].max()),
         "min_rho": float(rho.min()), "r_min_rho": float(r.flat[np.argmin(rho)]),
         "max_alpha_cv": float(a.max()), "r_max_alpha_cv": float(r.flat[np.argmax(a)]),
         "max_T": float(T.max()), "min_p": float(p.min())}
    for lo, hi in BINS:
        sel = (r >= lo / 64.0) & (r < hi / 64.0)
        tag = f"sh{lo}_{hi}"
        m[f"{tag}_ncells"] = int(sel.sum())
        m[f"{tag}_rho"] = float(rho[sel].mean())
        m[f"{tag}_T"] = float(T[sel].mean())
        m[f"{tag}_alpha_cv"] = float(a[sel].mean())
    for R0 in (0.05, 0.10):
        m[f"mass_in_r{R0:.2f}"] = float(rho[r < R0].sum() * dx**3)
    assert all(np.isfinite(v) for v in m.values() if isinstance(v, float)), m
    return m


_BOOL_LITERALS = ("True", "False", "true", "false")


def check_diag_columns(path, fieldnames, rows, cols):
    """Runtime guard (L022, wrong-allowlist form; 2026-09-26 incident: an allowlist named the boolean column
    max_T_at_centre and the job died on float('True')).  Every column this script will cast to float must exist in
    the header of <path>, and each non-empty value must parse as a finite-or-nan float and not be a boolean literal.
    Empty cells are allowed (the caster maps them to NaN).  Raises ValueError naming file, column, first bad value."""
    import math
    header = set(fieldnames or ())
    for c in cols:
        if c not in header:
            raise ValueError(f"{path}: declared float column {c!r} is not in the header")
        for i, r in enumerate(rows):
            v = r[c]
            if v is None or v == "":
                continue
            s = v.strip()
            if s in _BOOL_LITERALS:
                raise ValueError(f"{path}: column {c!r} row {i}: boolean literal {v!r} in a declared float column")
            try:
                x = float(s)
            except ValueError:
                raise ValueError(f"{path}: column {c!r} row {i}: value {v!r} does not parse as float") from None
            if math.isinf(x):
                raise ValueError(f"{path}: column {c!r} row {i}: non-finite value {v!r} (only finite or nan allowed)")


def load_diag(rdir):
    """rows of <run>/tables/diagnostics.csv keyed by output time (floats; the status column kept as text)."""
    out = {}
    path = os.path.join(rdir, "tables", "diagnostics.csv")
    with open(path) as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
    check_diag_columns(path, rd.fieldnames, rows, ("t",) + DIAG_COLS)   # runtime L022 guard, before any cast
    for r in rows:
        # L022: diagnostics.csv mixes dtypes (status text, bool max_T_at_centre); cast ONLY the numeric DIAG_COLS,
        # an empty cell -> NaN (a gap, never 0; L016).  2026-09-26 fix: job 24020961 died on float('True').
        out[float(r["t"])] = {k: (float(r[k]) if r[k] != "" else float("nan")) for k in DIAG_COLS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r64", default=os.path.join(os.path.dirname(RUN_ROOT), "N64_t1.2"))   # K1 at 64^3 (same case)
    ap.add_argument("--r128", default=RUN_ROOT)
    ap.add_argument("--out-dir", default=None,
                    help="write the csv/json here instead of <r128>/tables (re-checks of the archived run)")
    a = ap.parse_args()
    m64, s64 = load_run(a.r64)
    m128, s128 = load_run(a.r128)
    d64, d128 = load_diag(a.r64), load_diag(a.r128)
    rows = []
    for t64 in sorted(s64):
        t128 = min(s128, key=lambda t: abs(t - t64)) if s128 else None
        if t128 is None or abs(t128 - t64) > 2e-3:
            continue
        A = metrics(np.load(s64[t64]), m64)
        B = metrics(np.load(s128[t128]), m128)
        row = {"t64": t64, "t128": t128}
        row.update({f"{k}_64": v for k, v in A.items()})
        row.update({f"{k}_128": v for k, v in B.items()})
        for k in ("c8_rho_mean", "c8_T_mean", "c8_alpha_cv_mean", "min_rho", "max_alpha_cv", "max_T",
                  "sh0_1_rho", "sh1_2_rho", "sh2_3_rho", "sh3_4_rho", "sh6_7_rho",
                  "sh0_1_alpha_cv", "sh1_2_alpha_cv", "sh2_3_alpha_cv", "mass_in_r0.05", "mass_in_r0.10"):
            row[f"{k}_ratio_128_64"] = B[k] / A[k]
        for tag, dd, tt in (("64", d64, t64), ("128", d128, t128)):
            td = min(dd, key=lambda t: abs(t - tt))
            # diagnostics.csv row = this snapshot: snapshot times come from the cons_t%.6f file names (rounded to 1e-6,
            # max error 5e-7) and outputs are 0.05 apart, so 1e-6 identifies the row uniquely
            assert abs(td - tt) <= 1e-6, (tag, td, tt)
            row.update({f"diag_{k}_{tag}": v for k, v in dd[td].items()})
        for k in ("ratio_cv_over_ac_3vmag", "lambda_diff_cv", "lambda_ac_3vmag", "max_alpha_cv", "max_mach"):
            den = row[f"diag_{k}_64"]                                  # max_mach = 0 at t = 0 -> NaN (undefined), never inf
            row[f"diag_{k}_ratio_128_64"] = row[f"diag_{k}_128"] / den if den != 0.0 else float("nan")
        rows.append(row)
        print(f"t={t64:.4f}  c8 rho {A['c8_rho_mean']:.4g}/{B['c8_rho_mean']:.4g}  min rho {A['min_rho']:.4g}/"
              f"{B['min_rho']:.4g}  max a_cv {A['max_alpha_cv']:.4g}/{B['max_alpha_cv']:.4g}  "
              f"shell[1,2)/64 rho {A['sh1_2_rho']:.4g}/{B['sh1_2_rho']:.4g}  ratio_cv {row['diag_ratio_cv_over_ac_3vmag_64']:.4g}/"
              f"{row['diag_ratio_cv_over_ac_3vmag_128']:.4g} (x{row['diag_ratio_cv_over_ac_3vmag_ratio_128_64']:.4f})", flush=True)
    od = os.path.join(a.r128, "tables") if a.out_dir is None else a.out_dir
    os.makedirs(od, exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(od, "compare_centre_64_128.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join("%.17g" % r[k] if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    json.dump({"populations": __doc__, "n_rows": len(rows), "rows": rows},
              open(os.path.join(od, "compare_centre_64_128.json"), "w"), indent=1)
    print(f"== wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
