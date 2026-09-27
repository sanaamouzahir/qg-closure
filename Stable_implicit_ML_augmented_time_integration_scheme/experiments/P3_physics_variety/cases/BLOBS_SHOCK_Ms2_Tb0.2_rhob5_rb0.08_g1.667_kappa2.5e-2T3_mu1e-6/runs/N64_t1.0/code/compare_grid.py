"""P3 grid test (P3_DESIGN sec. 3): compare one case at two grids (normally 64^3 and 128^3), pre-registered gates.
compare_centre-style (P2 blast_g1.667_kappa0.216T1 N128_t1.2/code/compare_centre.py), WITH its runtime
check_diag_columns guard (L022 wrong-allowlist form) run on every diagnostics.csv before any cast.

Pure numpy (no jax).  Inputs: the two run roots (each with tables/diagnostics.csv, setup/run_meta.json, snapshots/cons_t*.npy).
Matching: output times from the cons_t%.6f snapshot file names.  Between the two runs they are paired when
|t_f - t_c| <= 0.1 save_dt (JAX-Fluids writes each output at the first step at/after k*save_dt, so the two grids
differ by up to one step; the offset is recorded per row as dt_pair).  Each run's diagnostics.csv row is the row whose
t is within 1e-6 of that run's file time (the P3_DESIGN sec. 3 tolerance).  Outputs are >= 0.025 apart.
Per matched time: the DIAG_COLS of both runs (population as diagnostics.csv states: all N^3 cells, or the family's
plane/centre populations) and the fine/coarse ratios of the stiffness columns.
Binned profiles (SLAB: <rho>, <T>; BLOBS: <p>): plane averages over (y,z) of each run, averaged into the SAME physical
x-bins of width 1/N_coarse (1/64 for the 64/128 pair) -> one population on both grids (L001); agreement metric for a
profile = L1 relative difference sum|a_f - a_c| / sum|a_c| over the bins (definition chosen here; P3_DESIGN says
"within 10%" without a norm).
Gates (pre-registered, P3_DESIGN sec. 3):
  G1  ratio of ratios ratio_cv_over_ac_3vmag(fine)/(coarse) in [1.7, 2.3] at >= 80% of matched outputs t > 0
      (for a 64/128 pair; the expected value is N_f/N_c).
  G2  every gated family quantity within 10% (|a_f - a_c|/|a_c|) at >= 80% of matched outputs t > 0 in its window:
      TGV   c8_T, c8_rho (all t>0); E_kin_over_E_kin0 for t <= 2 t_c (t_c = 1/(2 pi V0)); enstrophy reported only
      SLAB  x_T, x_s (all t>0); binned <rho>, <T> (L1)
      KH    theta, theta_T for t <= 1 (post-roll-up reported only)
      BLOBS x_s for t < 0.35; V_hot (all t>0); binned <p> (L1)
      BLOBS_cold (P3_DESIGN sec. 7) x_s for t < 0.35; V_cold = V(T < 0.6), M_cold = M(T < 0.6) (all t>0); binned <p> (L1)
  A value that is null/NaN on either grid counts as NOT agreeing (L026: never default to pass); both exactly 0 counts
  as agreeing (reported as n_both_zero).  A gate with no outputs in its window is null -> the case does not PASS.
PASS = G1 and every G2 -> prints "P3 case ready for E3: <case>".
Usage (cwd = <run>/code): python compare_grid.py --coarse ../../N64_t<t_end> --fine .. [--out-dir DIR]
Smoke test (L022 rule of 2026-09-26): run it on REAL tables, e.g. a 32^3 run against itself (--coarse X --fine X).
"""
import argparse, csv, glob, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p3_cases  # noqa: E402

GENERIC = ("ratio_cv_over_ac_3vmag", "lambda_diff_cv", "lambda_ac_3vmag", "max_alpha_cv", "max_mach", "min_rho",
           "max_T", "min_T", "E_total_rel", "mass_rel", "n_interp_lim_cum", "n_flux_lim_cum", "cum_steps",
           "enstrophy", "E_kin_over_E_kin0")
FAMILY_COLS = {"TGV": ("c8_T", "c8_rho", "T_rms", "T_contrast"),
               "SLAB_iso": ("x_T", "x_s", "x_s_grad", "planarity"),
               "SLAB_pres": ("x_T", "x_s", "x_s_grad", "planarity"),
               "KH": ("theta", "theta_T", "v_rms", "T_contrast_y"),
               "BLOBS": ("x_s", "V_hot", "T_max_blob"),
               "BLOBS_cold": ("x_s", "V_cold", "M_cold", "T_min_cloud")}
RATIO_COLS = ("ratio_cv_over_ac_3vmag", "lambda_diff_cv", "lambda_ac_3vmag", "max_alpha_cv", "max_mach")
TOL_T = 1e-6
_BOOL_LITERALS = ("True", "False", "true", "false")


def check_diag_columns(path, fieldnames, rows, cols):
    """Runtime guard (L022, wrong-allowlist form; byte-for-byte logic of the P2 compare_centre.py template).  Every
    column this script will cast to float must exist in the header of <path>, and each non-empty value must parse as
    a finite-or-nan float and not be a boolean literal.  Empty cells are allowed (the caster maps them to NaN).
    Raises ValueError naming file, column, first bad value."""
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


def load_run(rdir):
    meta = json.load(open(os.path.join(rdir, "setup", "run_meta.json")))
    fam, i = p3_cases.by_lane(meta["lane"])
    snaps = {}
    for p in sorted(glob.glob(os.path.join(rdir, "snapshots", "cons_t*.npy"))):
        snaps[float(re.search(r"cons_t([0-9.]+)\.npy$", p).group(1))] = p
    cols = ("t",) + GENERIC + FAMILY_COLS[fam]
    path = os.path.join(rdir, "tables", "diagnostics.csv")
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
    check_diag_columns(path, rd.fieldnames, rows, cols)          # runtime L022 guard, before any cast
    diag = {}
    for r in rows:
        diag[float(r["t"])] = {k: (float(r[k]) if r[k] != "" else float("nan")) for k in cols[1:]}   # empty -> NaN (L016)
    return meta, fam, i, snaps, diag


def binned_planar(cons, meta, nbins):
    """plane averages over (y,z) of rho, T, p, averaged into nbins equal x-bins (N must be a multiple of nbins)."""
    g, R = float(meta["gamma"]), float(meta["R"])
    N = cons.shape[1]
    assert N % nbins == 0, (N, nbins)
    rho = cons[0]
    ke = 0.5 * (cons[1] ** 2 + cons[2] ** 2 + cons[3] ** 2) / rho
    p = (g - 1.0) * (cons[4] - ke)
    T = p / (rho * R)
    out = {}
    for nm, f in (("rho", rho), ("T", T), ("p", p)):
        out[nm] = f.mean(axis=(1, 2)).reshape(nbins, N // nbins).mean(axis=1)
    return out


def rel(a_f, a_c):
    if not (np.isfinite(a_f) and np.isfinite(a_c)):
        return float("nan")
    if a_c == 0.0:
        return 0.0 if a_f == 0.0 else float("inf")
    return abs(a_f - a_c) / abs(a_c)


def gate(values, thr, frac_needed, lo=None):
    """values: list of relative differences (or ratios if lo is given: pass iff lo <= v <= thr)."""
    n = len(values)
    if n == 0:
        return {"n": 0, "n_pass": 0, "frac": None, "pass": None, "n_nan": 0}
    ok = [(np.isfinite(v) and (lo <= v <= thr if lo is not None else v <= thr)) for v in values]
    frac = sum(ok) / n
    return {"n": n, "n_pass": int(sum(ok)), "frac": frac, "pass": bool(frac >= frac_needed),
            "n_nan": int(sum(1 for v in values if not np.isfinite(v) or v == float("inf")))}


def _clean(v):
    """non-finite floats -> null (L016), recursively."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", required=True, help="coarse run root (e.g. ../../N64_t<t_end>)")
    ap.add_argument("--fine", default=RUN_ROOT, help="fine run root (default: this run)")
    ap.add_argument("--out-dir", default=None, help="default <fine>/tables")
    a = ap.parse_args()
    mc, famc, ic, sc, dc = load_run(a.coarse)
    mf, famf, if_, sf, df = load_run(a.fine)
    if (famc, ic) != (famf, if_):
        raise ValueError(f"different cases: {mc['lane']} vs {mf['lane']}")
    fam = famc
    Nc, Nf = int(mc["N"]), int(mf["N"])
    nbins = min(Nc, Nf)
    sp = p3_cases.spec(fam, ic)
    t_c = 1.0 / (2.0 * math.pi * p3_cases.TGV["V0"])
    rows = []
    # CROSS-GRID matching (fix 2026-09-26, job 24045904): JAX-Fluids writes an output at the first step at/after each
    # multiple of save_dt, so the two grids' output times differ by up to one step (64^3 0.150191 vs 128^3 0.150045);
    # the 1e-6 tolerance is for file time <-> diagnostics.csv row only.  Grids are paired when |t_f - t_c| <= 0.1 save_dt
    # (unique: outputs are save_dt apart); the actual offset is recorded per row (dt_pair).
    tol_pair = 0.1 * float(mc["save_dt"])
    unmatched = []
    for tc in sorted(sc):
        tf = min(sf, key=lambda t: abs(t - tc)) if sf else None
        if tf is None or abs(tf - tc) > tol_pair:
            unmatched.append(tc)
            continue
        row = {"t": tc, "t_fine": tf, "dt_pair": tf - tc}
        for tag, dd, tt in (("c", dc, tc), ("f", df, tf)):
            td = min(dd, key=lambda t: abs(t - tt))
            if abs(td - tt) > TOL_T:
                raise ValueError(f"{tag}: no diagnostics.csv row within {TOL_T} of snapshot t={tt}")
            row.update({f"{k}_{tag}": v for k, v in dd[td].items()})
        for k in RATIO_COLS:
            den = row[f"{k}_c"]
            row[f"{k}_ratio_f_c"] = row[f"{k}_f"] / den if (np.isfinite(den) and den != 0.0) else float("nan")
        for k in FAMILY_COLS[fam] + ("E_kin_over_E_kin0", "enstrophy"):
            row[f"{k}_rel"] = rel(row[f"{k}_f"], row[f"{k}_c"])
        if fam in ("SLAB_iso", "SLAB_pres", "BLOBS", "BLOBS_cold"):
            Bc = binned_planar(np.load(sc[tc]), mc, nbins)
            Bf = binned_planar(np.load(sf[tf]), mf, nbins)
            for nm in ("rho", "T", "p"):
                den = float(np.sum(np.abs(Bc[nm])))
                row[f"bin_{nm}_L1rel"] = float(np.sum(np.abs(Bf[nm] - Bc[nm])) / den) if den > 0 else float("nan")
        rows.append(row)
        print(f"t={tc:.4f} ratio_cv {row['ratio_cv_over_ac_3vmag_c']:.4g}/{row['ratio_cv_over_ac_3vmag_f']:.4g} "
              f"(x{row['ratio_cv_over_ac_3vmag_ratio_f_c']:.4f})", flush=True)
    pos = [r for r in rows if r["t"] > 0.0]
    gates = {"G1_ratio_of_ratios_in_[1.7,2.3]": gate([r["ratio_cv_over_ac_3vmag_ratio_f_c"] for r in pos], 2.3, 0.8,
                                                     lo=1.7)}
    windows = {"TGV": [("c8_T", None), ("c8_rho", None), ("E_kin_over_E_kin0", 2.0 * t_c)],
               "SLAB_iso": [("x_T", None), ("x_s", None), ("bin_rho_L1rel", None), ("bin_T_L1rel", None)],
               "SLAB_pres": [("x_T", None), ("x_s", None), ("bin_rho_L1rel", None), ("bin_T_L1rel", None)],
               "KH": [("theta", 1.0), ("theta_T", 1.0)],
               "BLOBS": [("x_s", ("lt", 0.35)), ("V_hot", None), ("bin_p_L1rel", None)],
               "BLOBS_cold": [("x_s", ("lt", 0.35)), ("V_cold", None), ("M_cold", None), ("bin_p_L1rel", None)]}[fam]
    for q, w in windows:
        if w is None:
            sel = pos
        elif isinstance(w, tuple):
            sel = [r for r in pos if r["t"] < w[1]]
        else:
            sel = [r for r in pos if r["t"] <= w + 1e-12]
        key = q if q.startswith("bin_") else f"{q}_rel"
        g = gate([r[key] for r in sel], 0.10, 0.8)
        g["window"] = "all t>0" if w is None else (f"t < {w[1]}" if isinstance(w, tuple) else f"t <= {w:.6g}")
        g["n_both_zero"] = int(sum(1 for r in sel if not q.startswith("bin_")
                                   and r[f"{q}_c"] == 0.0 and r[f"{q}_f"] == 0.0))
        gates[f"G2_{q}_within_10pct"] = g
    passed = all(g["pass"] is True for g in gates.values())
    verdict = {"case": sp["case"], "family": fam, "N_coarse": Nc, "N_fine": Nf, "n_matched": len(rows),
               "n_coarse_outputs": len(sc), "n_fine_outputs": len(sf), "unmatched_coarse_t": unmatched,
               "pair_tolerance": tol_pair,
               "max_abs_dt_pair": max((abs(r["dt_pair"]) for r in rows), default=None),
               "n_matched_t_gt_0": len(pos), "gates": gates, "PASS": passed,
               "expected_ratio_of_ratios": Nf / Nc,
               "note": ("smoke/self comparison (same grid): G1 is expected to FAIL (ratio 1)" if Nc == Nf else "")}
    od = os.path.join(a.fine, "tables") if a.out_dir is None else a.out_dir
    os.makedirs(od, exist_ok=True)
    stem = f"compare_grid_{Nc}_{Nf}"
    if rows:
        keys = list(rows[0].keys())
        with open(os.path.join(od, stem + ".csv"), "w", newline="") as fh:
            fh.write(",".join(keys) + "\n")
            for r in rows:
                fh.write(",".join("%.17g" % r[k] if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    with open(os.path.join(od, stem + ".json"), "w") as fh:
        json.dump(_clean({"definitions": __doc__, "verdict": verdict, "rows": rows}), fh, indent=1, allow_nan=False)
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    if passed:
        print(f"P3 case ready for E3: {sp['case']}", flush=True)
    print(f"== wrote {len(rows)} rows to {od}/{stem}.*", flush=True)


if __name__ == "__main__":
    main()
