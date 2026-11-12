"""postprocess.py -- grid-convergence DATA from the saved grid_study.py outputs (numpy + matplotlib, no simulation).
Records numbers only: nothing here passes, fails or judges (Sanaa, 11 Nov). Tolerances live as notes in the plan file.
ONE FLOW PER CALL (--case): flows are never pooled.  Missing or unfinished runs are skipped and listed (runs_status.csv);
every table that can still be built is built.

Inputs: <root>/<CASE>_N<N>_dtx1/ {scalars.json, spectra.npz, field_<when>_N<N>.npy, field_<when>_restricted{64,128}.npy,
run_info.json, result.json, solves.json, guard_stopped.json} and, when present, <CASE>_N<N>_dtx0p5/ (same N at dt/2).
The nested schedule gives identical sample times on every grid and at dt/2 (asserted to 1e-12).
Shared routines are IMPORTED from grid_study.py (never copied): shell_grid, shell_spectra, restrict, kh_slab_rows,
SHELL_KEYS, SHELL_SCALARS, CASES.
Every table reads its inputs through typed column lists (typed_columns / per_sample_arrays: branch on the value type or
array dtype, never on position) and carries a 'population' column; POPULATION.csv indexes them.

Writes into OUT/<CASE>/ (the first eight are the original tables; their original columns and rows are unchanged, new
columns are appended at the right, new rows after the original ones):
  scalars_<N>.csv          every recorded scalar vs t (+ KH: d theta/dt) + B4 resolution columns + B7 consistency columns
  fields_diff.csv          every full-field time (now also t = 0) x common grid (64^3, 128^3) x pair of grids: rel l2 per
                           conserved variable and in all (original) + rel L-inf, velocity, temperature (B3)
  richardson.csv           every scalar vs t for EVERY consecutive grid triple (c, m, f): d1 = Q_c - Q_m, d2 = Q_m - Q_f,
                           p = log2(d1/d2) (blank when d1/d2 <= 0), Q_inf = Q_f + d2/(2^p - 1), est. rel. error of m and f
  pairwise.csv             every scalar vs t: |Q_N - Q_finest| / |Q_finest| for every N
  spectral_ratio_<name>.npz  E_N / E_finest per (t, k), each grid's OWN spectrum (every shell spectrum in the files)
  spectral_cutoff.csv      k_c = first shell k >= 1 with |E_N/E_finest - 1| > tol, tol in TOLS, every N, every t
  time_error.csv           same-N |u_dt - u_dt/2| x 8/7 (ARK3 order 3) at the full-field times, when the dt/2 run exists
  png/                     the plots
  t0_vs_stored_start.csv   B1: new 64^3 state at t0 against the 64^3 study's stored start, per conserved variable
  spectra_common<m>_<when>.npz, spectral_ratio_restricted.csv
                           B2: shell spectra of every grid's field RESTRICTED to the common grid m (numpy shell_spectra),
                           ratios for every pair, k_c per tol
  spectra_recompute_check.csv  B2 consistency: numpy shell_spectra of the own N^3 field vs the run's spectrum, same step
  time_error_scalars.csv   B6: dt vs dt/2 of every scalar at every common sample
  time_error_spectra.csv, time_error_spectra_N<N>.npz   B6: dt vs dt/2 of every per-sample array at every common sample
  spectral_ratio_1d_<name>.npz, spectral_cutoff_1d.csv  KH 1-D spectra (row and slab forms), every N vs the finest
  run_records.csv          every key of run_info.json / result.json (ledger, counters, profile, provenance) /
                           guard_stopped.json of every run of the flow, flattened (long form)
  solves_<tag>.csv         solves.json of every run (one row per labelled solve)
  runs_status.csv          every expected run of the flow: present, complete, status
  POPULATION.csv           file -> population
    python -B postprocess.py --root ROOT --case TGV --out OUT [--stored-start-root DIR] [--stored-start FILE]
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:                     # python -I does not put the script directory on sys.path
    sys.path.insert(0, CODE)
import grid_study as GS                      # noqa: E402  pure python at import (no jax)

TOLS = (0.01, 0.02, 0.05, 0.10)
WHEN = ("spinup_end_t0", "mid_window", "window_end_T")
WHEN_ALL = ("t0_initial",) + WHEN
VARS = ("rho", "rho_u", "rho_v", "rho_w", "E")
SPECS = ("E_u", "E_sqrtrho_u", "enstrophy_spectrum", "E_uu", "E_vv", "E_ww", "E_dilatational", "E_T", "E_rho")
BOOKKEEPING = ("step", "t", "dt")
TIME_ORDER = 3                               # ARK3: est. error of the dt run = (Q_dt - Q_dt/2) / (1 - 2^-3) = 8/7 (...)
TE_FACTOR = 1.0 / (1.0 - 2.0 ** -TIME_ORDER)
EXPECTED = ((64, "1"), (64, "0p5"), (128, "1"), (128, "0p5"), (256, "1"))
# B1: the 64^3 study's stored starts (the state at t0 the time study started from), per flow.  Root overridable.
STORED_START_ROOT = "/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work"
STORED_START_RUN = {"TGVL_64": "run_ltj2", "KHr_64": "run_ltj2", "TGC_64": "run_ltj1t"}
DISS_CUT_FIXED = 5                           # fixed shell cut of the dissipation-range fraction (= floor(64/12))

POP_ALL = "all N^3 cells of the periodic unit box (no mask exists); plain cell means"
POP_COMMON = ("all cells of the common grid m^3 (periodic unit box, no mask exists); grids N > m restricted by exact "
              "2^k block means of the CONSERVED variables (grid_study.restrict); velocity = (rho u)/rho and "
              "T = p/(rho R) computed pointwise from the restricted conserved fields")
POP_SHELL = ("shell sums over all modes of the field's grid, nearest-integer |k| shells 0..ceil(sqrt3 N/2)+1 "
             "(corner shells k > N/2 included); FFT / N^3 (Parseval)")


def run_dir(root, case, N, dtx="1"):
    return os.path.join(root, "%s_N%d_dtx%s" % (case, N, dtx))


def restrict(a, m):
    return GS.restrict(a, m)


def field_at(root, case, N, when, m, dtx="1"):
    d = run_dir(root, case, N, dtx)
    if N == m:
        return np.load(os.path.join(d, "field_%s_N%d.npy" % (when, N)))
    p = os.path.join(d, "field_%s_restricted%d.npy" % (when, m))
    return np.load(p) if os.path.exists(p) else restrict(np.load(os.path.join(d, "field_%s_N%d.npy" % (when, N))), m)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def rel_inf(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def richardson(qc, qm, qf):
    d1, d2 = qc - qm, qm - qf
    out = dict(d1=d1, d2=d2, ratio=(d1 / d2 if d2 != 0.0 else float("nan")), p="", Q_inf="", err_mid="", err_fine="")
    if d2 != 0.0 and d1 / d2 > 0.0 and d1 / d2 != 1.0:
        p = math.log2(d1 / d2)
        qi = qf + d2 / (2.0 ** p - 1.0)
        out.update(p=p, Q_inf=qi, err_mid=abs(qm - qi) / max(abs(qi), 1e-300), err_fine=abs(qf - qi) / max(abs(qi), 1e-300))
    return out


POP_INDEX = {}


def wcsv(path, rows, population=None):
    if not rows:
        return
    if population is not None:
        for r in rows:
            r.setdefault("population", population)
        POP_INDEX[os.path.basename(path)] = population
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    if "population" in keys:                                  # always the last column
        keys.remove("population")
        keys.append("population")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ typed readers
def kind_of(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if v is None:
        return "none"
    return "other"


def typed_columns(rows):
    """{column: kind} over EVERY row (not row 0 only), first-seen order; kinds: int, float, str, bool, none, other,
    mixed.  int and float together -> float; None never decides a kind"""
    kinds = {}
    for r in rows:
        for k, v in r.items():
            kd, prev = kind_of(v), kinds.get(k)
            if prev is None or prev == "none":
                kinds[k] = kd
            elif kd != "none" and kd != prev:
                kinds[k] = "float" if {prev, kd} == {"int", "float"} else "mixed"
    return kinds


def numeric_columns(rows):
    return [k for k, kd in typed_columns(rows).items() if kd in ("int", "float")]


def fnum(r, k):
    v = r.get(k)
    return float(v) if kind_of(v) in ("int", "float") else float("nan")


def per_sample_arrays(P):
    """{name: 2-D numeric array (n_samples, n_bins)} of a spectra.npz, by dtype and shape (meta_*, steps, t excluded)"""
    ns = len(P["steps"])
    out = {}
    for k in P.files:
        if k.startswith("meta_") or k in ("steps", "t"):
            continue
        a = P[k]
        if a.dtype.kind in "fiu" and a.ndim == 2 and a.shape[0] == ns:
            out[k] = np.asarray(a, dtype=np.float64)
    return out


def gas_of(info):
    g = info.get("gas")
    if isinstance(g, (list, tuple)) and len(g) == 2 and all(kind_of(x) in ("int", "float") for x in g):
        return float(g[0]), float(g[1])
    return None


def mu_of(info):
    m = info.get("mu")
    if isinstance(m, dict):
        m = m.get("value")
    try:
        return float(m)
    except (TypeError, ValueError):
        return float("nan")


def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def prim_np(u, g, R):
    rho = u[0]
    v = u[1:4] / rho
    p = (g - 1.0) * (u[4] - 0.5 * rho * np.sum(v * v, axis=0))
    return rho, v, p, p / (rho * R)


# ------------------------------------------------------------------------------------------------ B4 + B7 columns
def resolution_columns(row, arrs, i, N, mu):
    """B4 / B7 columns of ONE sample from the run's own scalars row and spectra row i.  Definitions:
    nu = mu / rho_mean; eps_dEkin = -dEkin_dt / rho_mean; eps_visc_spec = eps_visc / rho_mean; eta = (nu^3/eps)^(1/4)
    (nan when eps <= 0); kmax = pi N (physical, = 2 pi (N/2) / L, L = 1, no dealiasing);
    diss_range_frac_k_gt_N12 / _k_gt_5: share of sum(enstrophy_spectrum) in shells k > N/12 / k > 5 (shell index);
    L_int = (pi/2) sum_{k>=1} E_u/k_phys / sum_{k>=1} E_u (k_phys = 2 pi k, k = 0 mean-flow shell excluded);
    lambda_taylor = sqrt(10 sum_{k>=1} E_u / sum enstrophy_spectrum) (= sqrt(5 int E / int k^2 E), the per-mode exact
    k^2 of enstrophy_spectrum = 2 k_phys^2 E_u); corner_energy_share = sum_{k>N/2} E_u / sum_{k>=1} E_u;
    B7: parseval_rel_E_u = sum E_u / (v_rms^2/2) - 1 (also E_uu vs u_rms, E_T vs T_rms, E_rho vs rho_rms);
    enstrophy_FD_over_spectral = enstrophy / enstrophy_spectral (2nd-order differences vs exact spectral curl);
    gradv2_FD_over_spectral = grad_v_rms^2 / sum enstrophy_spectrum (|grad v|^2, both forms)"""
    out = {}
    rm = fnum(row, "rho_mean")
    nu = mu / rm
    kmax = math.pi * N
    out["nu"] = nu
    out["kmax_phys"] = kmax
    for lab, eps in (("dEkin", -fnum(row, "dEkin_dt") / rm), ("visc", fnum(row, "eps_visc") / rm)):
        eta = (nu ** 3 / eps) ** 0.25 if eps > 0 else float("nan")
        out["eps_%s" % lab] = eps
        out["eta_%s" % lab] = eta
        out["kmax_eta_%s" % lab] = kmax * eta
    k = None
    if "E_u" in arrs:
        E = arrs["E_u"][i]
        k = np.arange(E.size)
        e1 = float(np.sum(E[1:]))
        kp = 2.0 * math.pi * k[1:]
        out["L_int"] = (math.pi / 2.0) * float(np.sum(E[1:] / kp)) / e1 if e1 > 0 else float("nan")
        out["corner_energy_share"] = float(np.sum(E[k > N // 2])) / e1 if e1 > 0 else float("nan")
        if "enstrophy_spectrum" in arrs:
            W = arrs["enstrophy_spectrum"][i]
            ws = float(np.sum(W))
            out["lambda_taylor"] = math.sqrt(10.0 * e1 / ws) if ws > 0 else float("nan")
            for lab, cut in (("N12", N / 12.0), ("5", float(DISS_CUT_FIXED))):
                out["diss_range_frac_k_gt_%s" % lab] = float(np.sum(W[k > cut])) / ws if ws > 0 else float("nan")
            out["gradv2_FD_over_spectral"] = fnum(row, "grad_v_rms") ** 2 / ws if ws > 0 else float("nan")
    for spec, sc, fac in (("E_u", "v_rms", 0.5), ("E_uu", "u_rms", 0.5), ("E_T", "T_rms", 0.5), ("E_rho", "rho_rms", 0.5)):
        if spec in arrs:
            ref = fac * fnum(row, sc) ** 2
            out["parseval_rel_%s" % spec] = float(np.sum(arrs[spec][i])) / ref - 1.0 if ref > 0 else float("nan")
    es = fnum(row, "enstrophy_spectral")
    out["enstrophy_FD_over_spectral"] = fnum(row, "enstrophy") / es if es > 0 else float("nan")
    return out


POP_SCAL = (POP_ALL + "; scalars from scalars.json; B4/B7 columns from the SAME run's spectra.npz row at the same step "
            "(" + POP_SHELL + "); kmax = pi N; eps two ways (-dEkin_dt, eps_visc) / rho_mean; dissipation-range cuts "
            "k > N/12 and k > %d (shell index); integral/Taylor/corner shares over shells k >= 1" % DISS_CUT_FIXED)


# ------------------------------------------------------------------------------------------------ the tables
def runs_status(root, case):
    rows = []
    seen = set()
    for p in sorted(glob.glob(os.path.join(root, "%s_N*_dtx*" % case))):
        if os.path.isdir(p):
            b = os.path.basename(p)
            seen.add(b)
    want = ["%s_N%d_dtx%s" % (case, N, x) for N, x in EXPECTED]
    for b in want + sorted(seen - set(want)):
        d = os.path.join(root, b)
        res = load_json(os.path.join(d, "result.json"))
        rows.append(dict(run=b, present=os.path.isdir(d), scalars=os.path.exists(os.path.join(d, "scalars.json")),
                         complete=bool(res.get("complete")) if isinstance(res, dict) else False,
                         status=res.get("status", "") if isinstance(res, dict) else "no result.json",
                         steps_done=res.get("steps_done", "") if isinstance(res, dict) else "",
                         guard_stopped=os.path.exists(os.path.join(d, "guard_stopped.json"))))
    return rows


def flatten(obj, pre=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, "%s.%s" % (pre, k) if pre else str(k))
    elif isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
        for j, v in enumerate(obj):
            yield from flatten(v, "%s[%d]" % (pre, j))
    else:
        yield pre, obj


def run_records(root, case, out):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "%s_N*_dtx*" % case))):
        if not os.path.isdir(d):
            continue
        b = os.path.basename(d)
        for fn in ("run_info.json", "result.json", "guard_stopped.json"):
            obj = load_json(os.path.join(d, fn))
            if obj is None:
                continue
            for k, v in flatten(obj):
                kd = kind_of(v)
                rows.append(dict(run=b, file=fn, key=k, kind=kd,
                                 value=json.dumps(v) if kd in ("other", "none") else v))
        sv = load_json(os.path.join(d, "solves.json"))
        if sv is not None:
            if isinstance(sv, dict) and all(isinstance(v, list) for v in sv.values()):     # columns -> rows
                n = max((len(v) for v in sv.values()), default=0)
                sv = [{k: (v[j] if j < len(v) else None) for k, v in sv.items()} for j in range(n)]
            if isinstance(sv, dict):                                                       # {columns, note, rows}
                sv = next((sv[k] for k in ("rows", "solves") if isinstance(sv.get(k), list)), sv)
            if isinstance(sv, list):
                srows = [dict(x) if isinstance(x, dict) else dict(value=x) for x in sv]
                for r in srows:
                    for k, v in list(r.items()):
                        if kind_of(v) == "other":
                            r[k] = json.dumps(v)
                wcsv(os.path.join(out, "solves_%s.csv" % b), srows,
                     "every linear solve of this run (solves.json), one row per solve, in solve order")
    wcsv(os.path.join(out, "run_records.csv"), rows,
         "one row per key of run_info.json / result.json / guard_stopped.json of every run folder of this flow "
         "(per run, never pooled)")


def stored_start_path(a):
    if a.stored_start:
        return a.stored_start
    sc = GS.CASES[a.case]["study_case"]
    return os.path.join(a.stored_start_root, STORED_START_RUN.get(sc, ""), "reference_start", sc, "h4_000000.npy")


def t0_vs_stored(a, out):
    """B1: per conserved variable, all 64^3 cells: new run's field at t0 (dt and dt/2 runs when present) vs the stored
    64^3 study start.  Rows also when a file is missing (status says which)."""
    sp = stored_start_path(a)
    rows = []
    ref = None
    if os.path.exists(sp):
        ref = np.load(sp)
    for dtx in ("1", "0p5"):
        fp = os.path.join(run_dir(a.root, a.case, 64, dtx), "field_spinup_end_t0_N64.npy")
        base = dict(run="%s_N64_dtx%s" % (a.case, dtx), new_field=fp, stored_start=sp)
        if ref is None or not os.path.exists(fp):
            rows.append(dict(base, variable="", status="missing: %s" % (sp if ref is None else fp)))
            continue
        u = np.load(fp)
        if u.shape != ref.shape:
            rows.append(dict(base, variable="", status="shape %s vs stored %s" % (u.shape, ref.shape)))
            continue
        sha = GS.sha_file(sp)
        for j, v in enumerate(VARS + ("all",)):
            x, y = (u, ref) if v == "all" else (u[j], ref[j])
            rows.append(dict(base, variable=v, status="ok", rel_l2=rel(x, y), rel_linf=rel_inf(x, y),
                             abs_linf=float(np.max(np.abs(x - y))), norm_l2_stored=float(np.linalg.norm(y)),
                             stored_sha256=sha))
    wcsv(os.path.join(out, "t0_vs_stored_start.csv"), rows,
         "all 64^3 cells of the periodic unit box (no mask), per conserved variable (rho, rho u, rho v, rho w, E) and all "
         "together; new 64^3 run state at t0 (field_spinup_end_t0_N64) vs the 64^3 study's stored start (h4_000000)")


def b3_cols(A, B, gas):
    """B3 columns of one pair on the common grid: L-inf per conserved variable and in all, velocity and temperature"""
    c = dict(rel_linf_all=rel_inf(A, B), **{"rel_linf_%s" % v: rel_inf(A[j], B[j]) for j, v in enumerate(VARS)})
    if gas is not None:
        _, va, _, Ta = prim_np(A, *gas)
        _, vb, _, Tb = prim_np(B, *gas)
        c.update(vel_rel_l2=rel(va, vb), vel_rel_linf=rel_inf(va, vb), T_rel_l2=rel(Ta, Tb), T_rel_linf=rel_inf(Ta, Tb))
    else:
        c.update(vel_rel_l2="not recorded (no run_info gas)", vel_rel_linf="", T_rel_l2="", T_rel_linf="")
    return c


def spectra_restricted(a, out, grids, gas, info, P):
    """B2: numpy shell_spectra of each grid's field on the common grid m (own field when N = m, block-mean restricted
    when N > m), every full-field time; the ratio for every pair; and the recompute check of the own field vs the run's
    spectrum at the same step"""
    rows, chk = [], []
    if gas is None:
        return rows, chk
    for when in WHEN_ALL:
        for m in (64, 128):
            gs = [N for N in grids if N >= m and os.path.exists(os.path.join(run_dir(a.root, a.case, N),
                                                                             "field_%s_N%d.npy" % (when, N)))]
            if not gs:
                continue
            grid = GS.shell_grid(np, m)
            Sp = {}
            for N in gs:
                u = field_at(a.root, a.case, N, when, m)
                Sp[N] = {k: np.asarray(v, dtype=np.float64) for k, v in GS.shell_spectra(np, u, gas[0], gas[1], grid).items()
                         if np.ndim(v) == 1}
            names = [k for k in Sp[gs[0]] if all(k in Sp[N] for N in gs)]
            sv = dict(k=np.arange(grid[4]), k_phys=2 * math.pi * np.arange(grid[4]), grids=np.array(gs))
            for N in gs:
                for nm in names:
                    sv["%s__N%d" % (nm, N)] = Sp[N][nm]
            kmax = m // 2
            for i, A in enumerate(gs):
                for B in gs[i + 1:]:
                    for nm in names:
                        r = Sp[A][nm] / np.maximum(Sp[B][nm], 1e-300)
                        sv["ratio_%s__N%d_over_N%d" % (nm, A, B)] = r
                        for tol in TOLS:
                            bad = np.abs(r[1:kmax + 1] - 1.0) > tol
                            kc = int(np.argmax(bad)) + 1 if bad.any() else kmax
                            rows.append(dict(spectrum=nm, when=when, common_grid=m, grid=A, against=B, tol=tol, k_c=kc,
                                             k_c_phys=2 * math.pi * kc, k_c_over_kmax=kc / float(kmax)))
            np.savez(os.path.join(out, "spectra_common%d_%s.npz" % (m, when)), **sv)
            if m in gs and m in P:                       # own field recompute vs the run's own spectrum, same step
                stp = (info.get(m) or {}).get("schedule", {}).get("full_fields", {}).get(when)
                steps = list(P[m]["steps"]) if "steps" in P[m].files else []
                if stp is not None and stp in steps:
                    j = steps.index(stp)
                    for nm in names:
                        if nm in P[m].files and P[m][nm].ndim == 2:
                            ref = np.asarray(P[m][nm][j], dtype=np.float64)
                            chk.append(dict(grid=m, when=when, step=stp, spectrum=nm,
                                            rel_l2_numpy_vs_run=float(np.linalg.norm(Sp[m][nm] - ref) /
                                                                      max(np.linalg.norm(ref), 1e-300)),
                                            sum_run=float(np.sum(ref)), sum_numpy=float(np.sum(Sp[m][nm]))))
    return rows, chk


def time_error_samples(a, out, grids):
    """B6: dt vs dt/2 of every scalar and every per-sample array at every common sample time"""
    srows, prows = [], []
    for N in grids:
        d2 = run_dir(a.root, a.case, N, "0p5")
        if not (os.path.exists(os.path.join(d2, "scalars.json"))):
            continue
        S1 = json.load(open(os.path.join(run_dir(a.root, a.case, N), "scalars.json")))
        S2 = json.load(open(os.path.join(d2, "scalars.json")))
        t1 = np.array([fnum(r, "t") for r in S1])
        t2 = np.array([fnum(r, "t") for r in S2])
        pairs = []
        for i, tt in enumerate(t1):
            j = np.flatnonzero(np.abs(t2 - tt) < 1e-12)
            if j.size:
                pairs.append((i, int(j[0])))
        keys = [k for k in numeric_columns(S1) if k in set(numeric_columns(S2)) and k not in BOOKKEEPING]
        for k in keys:
            for i, j in pairs:
                q1, q2 = fnum(S1[i], k), fnum(S2[j], k)
                d = q1 - q2
                srows.append(dict(grid=N, quantity=k, t=t1[i], step_dt=fnum(S1[i], "step"), step_dt2=fnum(S2[j], "step"),
                                  Q_dt=q1, Q_dt2=q2, diff=d, rel_diff=abs(d) / max(abs(q2), 1e-300),
                                  est_time_error_dt=TE_FACTOR * d,
                                  est_time_error_rel=TE_FACTOR * abs(d) / max(abs(q2), 1e-300)))
        p1, p2 = os.path.join(run_dir(a.root, a.case, N), "spectra.npz"), os.path.join(d2, "spectra.npz")
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue
        A1, A2 = per_sample_arrays(np.load(p1)), per_sample_arrays(np.load(p2))
        sv = dict(t=np.array([t1[i] for i, _ in pairs]))
        for nm in A1:
            if nm not in A2 or A1[nm].shape[1] != A2[nm].shape[1]:
                continue
            if len(A1[nm]) < len(S1) or len(A2[nm]) < len(S2):
                continue
            D = np.array([A1[nm][i] - A2[nm][j] for i, j in pairs])
            sv["diff_%s" % nm] = D
            for (i, j), dd in zip(pairs, D):
                ref = A2[nm][j]
                prows.append(dict(grid=N, spectrum=nm, t=t1[i], n_bins=ref.size,
                                  rel_l2_over_bins=float(np.linalg.norm(dd) / max(np.linalg.norm(ref), 1e-300)),
                                  max_abs_diff_over_max_abs=float(np.max(np.abs(dd)) / max(np.max(np.abs(ref)), 1e-300)),
                                  est_time_error_rel_l2=TE_FACTOR * float(np.linalg.norm(dd) /
                                                                          max(np.linalg.norm(ref), 1e-300))))
        np.savez(os.path.join(out, "time_error_spectra_N%d.npz" % N), **sv)
    wcsv(os.path.join(out, "time_error_scalars.csv"), srows,
         "same N, dt run vs dt/2 run, every common sample time (|t - t'| < 1e-12); each scalar as recorded (" + POP_ALL +
         "); est_time_error = %.6g x (Q_dt - Q_dt/2) (ARK3 order %d)" % (TE_FACTOR, TIME_ORDER))
    wcsv(os.path.join(out, "time_error_spectra.csv"), prows,
         "same N, dt run vs dt/2 run, every common sample time; norms over ALL bins of each per-sample array (shell "
         "spectra: " + POP_SHELL + "; 1-D spectra: their rows/slab; histograms: all bins)")


def spectra_1d(out, grids, P, t, nt, fine):
    """KH 1-D spectra (E1x_*): every N vs the finest, k up to N/2 (k index of the 1-D rfft, k_phys = 2 pi k)"""
    rows = []
    names = sorted(k for k in per_sample_arrays(P[fine]) if k.startswith("E1x_"))
    for nm in names:
        if not all(nm in P[N].files for N in grids):
            continue
        Ef = np.asarray(P[fine][nm][:nt], dtype=np.float64)
        rat = {}
        for N in grids[:-1]:
            kmax = N // 2
            r = np.asarray(P[N][nm][:nt, :kmax + 1], dtype=np.float64) / np.maximum(Ef[:, :kmax + 1], 1e-300)
            rat["ratio_%d_over_%d" % (N, fine)] = r
            for i in range(nt):
                for tol in TOLS:
                    bad = np.abs(r[i, 1:] - 1.0) > tol
                    kc = int(np.argmax(bad)) + 1 if bad.any() else kmax
                    rows.append(dict(spectrum=nm, grid=N, against=fine, t=t[i], tol=tol, k_c=kc,
                                     k_c_phys=2 * math.pi * kc, k_c_over_kmax=kc / float(kmax),
                                     population=pop_1d(nm, N, fine, P)))
        np.savez(os.path.join(out, "spectral_ratio_1d_%s.npz" % nm), t=t, k=np.arange(Ef.shape[1]),
                 k_phys=2 * math.pi * np.arange(Ef.shape[1]), **rat)
    wcsv(os.path.join(out, "spectral_cutoff_1d.csv"), rows)
    if rows:
        POP_INDEX["spectral_cutoff_1d.csv"] = "per row (column population): the x-line rows / slab of each grid"


def pop_1d(nm, N, fine, P):
    if "slab" in nm:
        lab = nm.rsplit("_", 1)[-1]
        sl = {s[0]: s for s in GS.kh_slab_rows(N)}.get(lab)
        slf = {s[0]: s for s in GS.kh_slab_rows(fine)}.get(lab)
        if sl and slf:
            return ("x-rfft / N, x-mean removed, averaged over z and over rows j in [%d, %d) at N=%d (y in [%.6g, %.6g)) "
                    "vs rows [%d, %d) at N=%d (y in [%.6g, %.6g)): the same physical slab" %
                    (sl[1], sl[2], N, sl[4][0], sl[4][1], slf[1], slf[2], fine, slf[4][0], slf[4][1]))
    rows = {}
    for M in (N, fine):
        if "meta_kh_layer_rows" in P[M].files:
            rows[M] = [int(x) for x in np.ravel(P[M]["meta_kh_layer_rows"])]
    lab = nm.rsplit("_", 1)[-1]
    li = {"y025": 0, "y075": 1}.get(lab)
    if li is not None and N in rows and fine in rows:
        yN, yf = (rows[N][li] + 0.5) / N, (rows[fine][li] + 0.5) / fine
        return ("x-rfft / N on ONE cell row: j=%d at N=%d (y=%.6g) vs j=%d at N=%d (y=%.6g); offset %.3g: NOT the same "
                "physical row; averaged over z" % (rows[N][li], N, yN, rows[fine][li], fine, yf, yN - yf))
    return "x-rfft / N on the cell row(s) of the layer; averaged over z"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stored-start-root", default=os.environ.get("GS_STORED_START_ROOT", STORED_START_ROOT))
    ap.add_argument("--stored-start", default=None, help="explicit stored 64^3 start file (overrides the root)")
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args(argv)
    POP_INDEX.clear()
    out = os.path.join(a.out, a.case)
    os.makedirs(os.path.join(out, "png"), exist_ok=True)
    wcsv(os.path.join(out, "runs_status.csv"), runs_status(a.root, a.case),
         "every expected run folder of this flow (and any other present), one row each")
    run_records(a.root, a.case, out)
    t0_vs_stored(a, out)
    grids = sorted(int(os.path.basename(p).split("_N")[1].split("_")[0])
                   for p in glob.glob(os.path.join(a.root, "%s_N*_dtx1" % a.case))
                   if os.path.exists(os.path.join(p, "scalars.json")))
    if not grids:
        write_pop_index(out)
        print("no dt run with scalars.json for %s: only status/records/B1 written" % a.case, out)
        return 0
    S = {N: json.load(open(os.path.join(run_dir(a.root, a.case, N), "scalars.json"))) for N in grids}
    P = {N: np.load(os.path.join(run_dir(a.root, a.case, N), "spectra.npz")) for N in grids}
    INFO = {N: load_json(os.path.join(run_dir(a.root, a.case, N), "run_info.json")) or {} for N in grids}
    gas = next((gas_of(INFO[N]) for N in grids if gas_of(INFO[N]) is not None), None)
    nt = min(len(S[N]) for N in grids)                       # an incomplete grid: the common prefix of sample times
    t = np.array([fnum(r, "t") for r in S[grids[0]][:nt]])
    for N in grids:
        assert np.max(np.abs(np.array([fnum(r, "t") for r in S[N][:nt]]) - t), initial=0.0) < 1e-12, ("sample times differ", N)
    num = [set(numeric_columns(S[N])) for N in grids]
    keys = [k for k in numeric_columns(S[grids[0]]) if all(k in s for s in num) and k not in BOOKKEEPING]
    fine = grids[-1]
    # per-grid scalar tables (+ KH growth rate) + B4 / B7 columns
    for N in grids:
        rows = [dict(r) for r in S[N][:nt]]
        if "theta_momentum" in rows[0]:
            th = np.array([fnum(r, "theta_momentum") for r in rows])
            g = np.gradient(th, t) if nt > 1 else np.full(nt, np.nan)
            for r, gv in zip(rows, g):
                r["theta_momentum_growth_rate"] = float(gv)
        S[N] = [dict(r) for r in rows]                       # the old content, for the cross-grid tables
        arrs = per_sample_arrays(P[N])
        steps = list(P[N]["steps"])
        mu = mu_of(INFO[N])
        for r in rows:
            st = r.get("step")
            if st in steps:
                r.update(resolution_columns(r, arrs, steps.index(st), N, mu))
        wcsv(os.path.join(out, "scalars_%d.csv" % N), rows, POP_SCAL)
    if "theta_momentum_growth_rate" in S[fine][0]:
        keys.append("theta_momentum_growth_rate")
    # field differences on common grids, every pair (original WHEN rows first, then t = 0)
    frows = []
    for when in WHEN + ("t0_initial",):
        for m in (64, 128):
            gs = [N for N in grids if N >= m and os.path.exists(os.path.join(run_dir(a.root, a.case, N),
                                                                             "field_%s_N%d.npy" % (when, N)))]
            F = {N: field_at(a.root, a.case, N, when, m) for N in gs}
            for i, A in enumerate(gs):
                for B in gs[i + 1:]:
                    frows.append(dict(when=when, common_grid=m, grid=A, against=B, rel_l2_all=rel(F[A], F[B]),
                                      **{v: rel(F[A][j], F[B][j]) for j, v in enumerate(VARS)}, **b3_cols(F[A], F[B], gas)))
    wcsv(os.path.join(out, "fields_diff.csv"), frows, POP_COMMON)
    # Richardson for every consecutive triple, pairwise against the finest
    rrows, prows = [], []
    for c, m, f in zip(grids, grids[1:], grids[2:]):
        for k in keys:
            for i in range(nt):
                qc, qm, qf = fnum(S[c][i], k), fnum(S[m][i], k), fnum(S[f][i], k)
                rrows.append(dict(quantity=k, grids="%d-%d-%d" % (c, m, f), t=t[i], Q_c=qc, Q_m=qm, Q_f=qf,
                                  **richardson(qc, qm, qf)))
    for k in keys:
        for i in range(nt):
            prows.append(dict(quantity=k, t=t[i], **{"rel_diff_%d_vs_%d" % (N, fine): abs(fnum(S[N][i], k) -
                                                                                        fnum(S[fine][i], k)) /
                                                     max(abs(fnum(S[fine][i], k)), 1e-300) for N in grids[:-1]}))
    wcsv(os.path.join(out, "richardson.csv"), rrows, "each scalar as recorded per grid (" + POP_ALL + "), every sample")
    wcsv(os.path.join(out, "pairwise.csv"), prows, "each scalar as recorded per grid (" + POP_ALL + "), every sample")
    # spectral ratios and cutoffs (each grid's OWN spectrum): original SPECS first, then every other shell spectrum
    crows = []
    own = [nm for nm in SPECS] + [nm for nm in GS.SHELL_KEYS if nm not in SPECS]
    for nm in own:
        if nm not in P[fine].files or not all(nm in P[N].files for N in grids):
            continue
        Ef = P[fine][nm][:nt]
        rat = {}
        for N in grids[:-1]:
            kmax = N // 2
            r = P[N][nm][:nt, :kmax + 1] / np.maximum(Ef[:, :kmax + 1], 1e-300)
            rat["ratio_%d_over_%d" % (N, fine)] = r
            for i in range(nt):
                for tol in TOLS:
                    bad = np.abs(r[i, 1:] - 1.0) > tol
                    kc = int(np.argmax(bad)) + 1 if bad.any() else kmax
                    crows.append(dict(spectrum=nm, grid=N, against=fine, t=t[i], tol=tol, k_c=kc,
                                      k_c_phys=2 * math.pi * kc, k_c_over_kmax=kc / float(kmax)))
        np.savez(os.path.join(out, "spectral_ratio_%s.npz" % nm), t=t, k=np.arange(Ef.shape[1]),
                 k_phys=2 * math.pi * np.arange(Ef.shape[1]), **rat)
    wcsv(os.path.join(out, "spectral_cutoff.csv"), crows,
         "each grid's OWN shell spectrum (" + POP_SHELL + "), shells 1..N/2 of the coarser grid")
    # B2: restricted-field spectra on the common grids
    b2, chk = spectra_restricted(a, out, grids, gas, INFO, P)
    wcsv(os.path.join(out, "spectral_ratio_restricted.csv"), b2,
         "shell spectra (numpy grid_study.shell_spectra) of each grid's field on the common grid m: own field at N = m, "
         "exact block-mean restriction of the conserved variables at N > m; all m^3 modes; k_c over shells 1..m/2")
    wcsv(os.path.join(out, "spectra_recompute_check.csv"), chk,
         "own N^3 field at a full-field time: numpy shell_spectra vs the run's spectrum row at the same step, all shells "
         "(sum_run ~ 1e-29: the spectrum is round-off only, e.g. the dilatation of a divergence-free start; its relative "
         "difference is then round-off vs round-off)")
    # 1-D spectra (KH)
    if len(grids) > 1:
        spectra_1d(out, grids, P, t, nt, fine)
    # time-error size at fixed N
    trows = []
    for N in grids:
        if os.path.isdir(run_dir(a.root, a.case, N, "0p5")):
            for w in WHEN:
                try:
                    trows.append(dict(grid=N, when=w, est_time_error_rel_l2=8.0 / 7.0 * rel(
                        field_at(a.root, a.case, N, w, N), field_at(a.root, a.case, N, w, N, "0p5"))))
                except FileNotFoundError:
                    pass
    wcsv(os.path.join(out, "time_error.csv"), trows,
         "all N^3 cells, all 5 conserved variables together (no mask); dt run vs dt/2 run at the full-field times")
    time_error_samples(a, out, grids)
    write_pop_index(out)
    if not a.no_png:
        plots(out, a.case, grids, S, P, t, nt, keys, rrows, crows)
    print("written", out)
    return 0


def write_pop_index(out):
    rows = [dict(file=k, population=v) for k, v in sorted(POP_INDEX.items())]
    with open(os.path.join(out, "POPULATION.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "population"])
        w.writeheader()
        w.writerows(rows)


def plots(out, case, grids, S, P, t, nt, keys, rrows, crows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    png = os.path.join(out, "png")
    for k in keys:                                           # every scalar vs t, all grids
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        for N in grids:
            ax.plot(t, [fnum(S[N][i], k) for i in range(nt)], label=r"$N=%d$" % N)
        ax.set_xlabel(r"$t$"); ax.set_ylabel(k.replace("_", " ")); ax.legend()
        fig.savefig(os.path.join(png, "scalar_%s.png" % k), dpi=110); plt.close(fig)
    by = {}
    for r in rrows:
        by.setdefault((r["quantity"], r["grids"]), []).append(r)
    for (k, gname), rs in by.items():                        # observed order and estimated errors vs t
        fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        ax[0].plot([r["t"] for r in rs], [r["p"] if r["p"] != "" else np.nan for r in rs], "o-", ms=2)
        ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel(r"observed order $p$")
        for lab in ("err_mid", "err_fine"):
            ax[1].semilogy([r["t"] for r in rs], [r[lab] if r[lab] != "" else np.nan for r in rs], label=lab.replace("_", " "))
        ax[1].set_xlabel(r"$t$"); ax[1].set_ylabel("estimated relative error"); ax[1].legend()
        fig.suptitle("%s, grids %s" % (k.replace("_", " "), gname))
        fig.savefig(os.path.join(png, "richardson_%s_%s.png" % (k, gname)), dpi=110); plt.close(fig)
    fine = grids[-1]
    for nm in SPECS:                                          # spectra at the full-field times + ratios
        if nm not in P[fine].files:
            continue
        idx = [0, nt // 2, nt - 1]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        for a_, i in zip(ax, idx):
            for N in grids:
                E = P[N][nm][i]
                kk = np.arange(1, N // 2 + 1)
                a_.loglog(2 * math.pi * kk, E[1:N // 2 + 1], label=r"$N=%d$" % N)
            a_.set_xlabel(r"$k_{\mathrm{phys}}=2\pi k/L$"); a_.set_title(r"$t=%.3f$" % t[i]); a_.legend()
        fig.savefig(os.path.join(png, "spectrum_%s.png" % nm), dpi=110); plt.close(fig)
    for tol in (0.01, 0.05):
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        for N in grids[:-1]:
            rs = [r for r in crows if r["spectrum"] == "E_u" and r["grid"] == N and r["tol"] == tol]
            ax.plot([r["t"] for r in rs], [r["k_c"] for r in rs], label=r"$N=%d$ vs $%d$" % (N, fine))
        ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$k_c$ (shell index)"); ax.legend()
        fig.savefig(os.path.join(png, "cutoff_E_u_tol%g.png" % tol), dpi=110); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
