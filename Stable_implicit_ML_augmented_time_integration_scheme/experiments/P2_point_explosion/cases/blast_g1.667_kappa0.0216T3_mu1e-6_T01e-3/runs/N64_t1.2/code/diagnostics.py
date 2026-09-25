"""P2 lane C03_mu1em6 (C03 with mu = 1.0e-6): per-output-time diagnostics of the point-explosion pilot (P2_SPEC.md sec. 3, 6, 8).

NO jax / jaxfluids import: numpy, h5py, matplotlib (Agg); scipy.ndimage optional (trilinear ray
sampling; an own trilinear is used without it); skimage lazily (iso-surfaces only).
Sec. 8.5 (Sedov comparison) is lane S only and is NOT computed here.

  python diagnostics.py --run-dir .. --case ../setup/case_C03_mu1em6_64.json --numerical ../setup/numerical_setup.json   (cwd = <run>/code)

Inputs (under --run-dir = the run root, layout v2; alias --results; written by run_pilot.py):
  output/<case_name>*/domain/data_*.h5   JAX-Fluids primitives; hdf5_writer stores buffer.T, so [()].T restores
                                  (x,y,z) indexing and velocity (Nz,Ny,Nx,3).T -> (3,Nx,Ny,Nz) (as P1).
                                  The folder is run_summary.json["case_dir"] if it exists locally, else the
                                  newest <results>/output/<case_name>* folder that has a domain/ subfolder.
  tables/step_log.csv             one row per step: t = time after the step, dt = dt USED by the step,
                                  dt_next = dt JAX-Fluids computed from the post-step state; limiter counts
                                  are sums over the 3 RK stages; min_*_stages = min over the 3 stages.
  snapshots/cons_*.npy+.json      (5,N,N,N) conservatives from JAX-Fluids' own converter (conservation).
  tables/run_summary.json         t_f block, wall per step, conversion check (copied into summary.json).
Outputs: <results>/tables/{diagnostics.csv (one row per output time), summary.json}; *.png directly to
<results>/plots/lane_diagnostics_png/ (PNG only).

Conventions (stated once, used everywhere):
- Population: the full periodic interior, all N^3 cells (h5 and snapshots carry no halos).
- Physics parameters (gamma, R, mu, kappa0, CFL, N, domain) come from the JSON artifacts (L011). The only
  literals are the spec's geometry/level constants: centre (0.5,0.5,0.5), thermal-front level T=0.1,
  shock iso-level rho=2, background pressure p0=6e-4 (energy-budget note only; cross-checked against
  min p at t=0 and reported), and the spec's slice/iso target times.
- dt limits and stiffness rates: the same formulas as preflight.py limits()/rates() (copied, because
  preflight.py imports jax). c = sqrt(gamma p/rho); T is the h5 temperature buffer (its agreement with
  p/(rho R) is reported per row).
- Rays: the centre 0.5 lies on a cell FACE for even N, so no grid line passes through it. Every ray
  (+x,+y,+z,-x,-y,-z and the body diagonals +++, ++-, +-+, -++) is sampled by trilinear interpolation
  at r = (m+0.5)*dx, m = 0,1,..., up to the last r whose point stays inside the cell-centre hull
  [dx/2, 1-dx/2]^3. On an axis ray these samples are cell centres along the ray and exactly the
  average of the 2x2 central grid lines across it (trilinear weights 1/4 each).
- Shock radius on a ray: location of max |d rho/dr| of the ray profile (forward differences between
  consecutive samples, placed at the midpoints, then a 3-point parabolic vertex refinement clamped to
  +-dx/2); same for max |dp/dr|. NaN when the profile is flat (max |diff| <= 1e-12 * max |f|).
- Thermal front on a ray: outermost r with T >= 0.1, linearly interpolated to the crossing; NaN (with
  a note) if T < 0.1 on the whole ray or T >= 0.1 at the last sample.
- r_shock_*_axes / r_T01_axes = mean over +x,+y,+z; sphericity_* = max/min over all 10 rays.
- Mid-plane slices: linear interpolation in z to z = 0.5 (for even N: the mean of planes N//2-1 and
  N//2; |v| is computed in 3D first, then interpolated). imshow of field.T, x horizontal, raw units.
- Step matching: the output at time t is produced by the step whose logged t is nearest; the relative
  difference must be < 1e-10 (hard fail otherwise; t=0 has no step). Interval quantities cover the
  steps with t in (t_{k-1}, t_k].
- Every reported scalar goes through np.isfinite (L016); a non-finite value is written as nan and
  listed in summary.json["nonfinite_scalars"]; a row whose computation raises is kept with nan values
  and its error is listed in summary.json["row_errors"].
"""
import argparse, csv, glob, json, math, os, re, sys

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import ndimage as _ndi
except ImportError:          # own trilinear below
    _ndi = None

FIELD_INTERPOLATION = "gaussian"                    # every field canvas (imshow); user order 2026-09-25
CENTRE = (0.5, 0.5, 0.5)     # spec sec. 3
T_FRONT = 0.1                # spec sec. 8.3 (= 100 T0)
RHO_SHOCK = 2.0              # spec sec. 8.6 iso-level
P0_BG = 6.0e-4               # spec sec. 3 background pressure (energy-budget note only)
SLICE_TIMES = (0.1, 0.5, 1.0)
ISO_TIME = 0.5
MATCH_REL = 1e-10
_S3 = 1.0 / math.sqrt(3.0)
RAYS = {"px": (1, 0, 0), "py": (0, 1, 0), "pz": (0, 0, 1), "mx": (-1, 0, 0), "my": (0, -1, 0), "mz": (0, 0, -1),
        "dppp": (_S3, _S3, _S3), "dppm": (_S3, _S3, -_S3), "dpmp": (_S3, -_S3, _S3), "dmpp": (-_S3, _S3, _S3)}
AXES3 = ("px", "py", "pz")
NO_STEP_AT_T0 = ("dt_used", "dt_min_interval", "dt_max_interval", "interp_limiter_interval",
                 "flux_limiter_interval", "min_density_stages_interval", "min_pressure_stages_interval")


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
    for a in "xyz":   # dx = 1/N and the unit-cube centre are assumed below; refuse anything else
        if int(dom[a]["cells"]) != n or [float(v) for v in dom[a]["range"]] != [0.0, 1.0]:
            fail(f"domain axis {a} is not {n} cells on [0,1]: {dom[a]}")
    vol = 1.0
    for a in "xyz":
        lo, hi = (float(v) for v in dom[a]["range"])
        vol *= hi - lo
    g = float(mp["equation_of_state"]["specific_heat_ratio"])
    R = float(mp["equation_of_state"]["specific_gas_constant"])
    cv = R / (g - 1.0)
    return dict(case_name=case["general"]["case_name"], N=n, dx=1.0 / n, V=vol, gamma=g, R=R, cv=cv, cp=g * cv,
                mu=float(mp["transport"]["dynamic_viscosity"]["value"]), kappa0=float(m.group(1)),
                CFL=float(num["conservatives"]["time_integration"]["CFL"]),
                positivity=num["conservatives"].get("positivity"))


# ---------------- formulas (same as preflight.py limits()/rates()) ----------------------------
def limits(p, rho, u, v, w, pr, T):
    c = np.sqrt(p["gamma"] * pr / rho)
    kap = p["kappa0"] * T ** 3
    dx, CFL = p["dx"], p["CFL"]
    return {"dt_acoustic": CFL * dx / np.max(np.abs(u) + np.abs(v) + np.abs(w) + 3.0 * c),
            "dt_viscous": CFL * (3.0 / 14.0) * dx ** 2 / np.max(p["mu"] / rho),
            "dt_heat_cp": CFL * 0.1 * dx ** 2 / np.max(kap / (rho * p["cp"])),
            "dt_heat_cv": CFL * 0.1 * dx ** 2 / np.max(kap / (rho * p["cv"]))}


def rates(p, rho, u, v, w, pr, T, rcell):
    c = np.sqrt(p["gamma"] * pr / rho)
    kap = p["kappa0"] * T ** 3
    alpha_cv = kap / (rho * p["cv"])
    sc = np.sqrt(u ** 2 + v ** 2 + w ** 2) + c
    ia, ic = np.argmax(alpha_cv), np.argmax(sc)
    ld_cv = 12.0 * alpha_cv.flat[ia] / p["dx"] ** 2
    ld_cp = 12.0 * np.max(kap / (rho * p["cp"])) / p["dx"] ** 2
    lac = 3.0 * sc.flat[ic] / p["dx"]
    return {"lambda_diff_cv": ld_cv, "lambda_diff_cp": ld_cp, "lambda_ac": lac,
            "ratio_cv": ld_cv / lac, "ratio_cp": ld_cp / lac,
            "r_at_max_alpha": rcell.flat[ia], "r_at_max_ac": rcell.flat[ic]}


# ---------------- rays ------------------------------------------------------------------------
def trilinear(f, q):
    """f (N,N,N), q (3,M) index coordinates inside [0, N-1]; order-1 interpolation."""
    if _ndi is not None:
        return _ndi.map_coordinates(f, q, order=1, mode="nearest")
    n = np.array(f.shape)[:, None]
    i0 = np.clip(np.floor(q).astype(int), 0, n - 2)
    w = q - i0
    out = np.zeros(q.shape[1])
    for dx_ in (0, 1):
        for dy_ in (0, 1):
            for dz_ in (0, 1):
                wt = ((w[0] if dx_ else 1 - w[0]) * (w[1] if dy_ else 1 - w[1]) * (w[2] if dz_ else 1 - w[2]))
                out += wt * f[i0[0] + dx_, i0[1] + dy_, i0[2] + dz_]
    return out


def ray_geometry(N, dx):
    geo = {}
    for name, d in RAYS.items():
        d = np.asarray(d, float)
        d /= np.linalg.norm(d)
        rmax = (0.5 - 0.5 * dx) / np.max(np.abs(d))       # stay inside the cell-centre hull
        r = (np.arange(int(np.floor(rmax / dx - 0.5 + 1e-9)) + 1) + 0.5) * dx
        pts = np.asarray(CENTRE)[:, None] + d[:, None] * r[None, :]
        geo[name] = (r, pts / dx - 0.5)                     # physical x -> index coordinate
    return geo


def max_grad_radius(r, f):
    df = np.abs(np.diff(f))
    if not np.all(np.isfinite(df)) or df.max() <= 1e-12 * np.max(np.abs(f)):
        return float("nan")
    k = int(np.argmax(df))
    rm = 0.5 * (r[k] + r[k + 1])
    if 0 < k < len(df) - 1:
        a, b, c = df[k - 1], df[k], df[k + 1]
        den = a - 2.0 * b + c
        if den < 0:
            rm += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) * (r[k + 1] - r[k])
    return rm


def front_radius(r, f, level):
    idx = np.nonzero(f >= level)[0]
    if idx.size == 0:
        return float("nan"), "below"
    k = int(idx[-1])
    if k == len(f) - 1:
        return float("nan"), "beyond_ray_end"
    return r[k] + (level - f[k]) / (f[k + 1] - f[k]) * (r[k + 1] - r[k]), "ok"


def midplane(f, N, dx):
    q = CENTRE[2] / dx - 0.5
    k0 = int(np.floor(q))
    w = q - k0
    return f[:, :, k0].copy() if w < 1e-12 else (1.0 - w) * f[:, :, k0] + w * f[:, :, k0 + 1]


# ---------------- inputs ----------------------------------------------------------------------
def find_case_dir(results, case_name, rs):
    d = rs.get("case_dir")
    if d and os.path.isdir(os.path.join(str(d), "domain")):
        return d
    cands = [c for c in glob.glob(os.path.join(results, "output", case_name + "*")) if os.path.isdir(os.path.join(c, "domain"))]
    if not cands:
        fail(f"no {case_name}* folder with domain/ under {results}/output")
    return max(cands, key=lambda c: os.path.getmtime(os.path.join(c, "domain")))


def list_h5(case_dir):
    files = sorted(glob.glob(os.path.join(case_dir, "domain", "data_*.h5")))
    if not files:
        fail(f"no data_*.h5 in {case_dir}/domain")
    by_t = []
    for f in files:
        with h5py.File(f, "r") as h:
            t = float(np.asarray(h["time"][()]).reshape(-1)[0])
        if not any(abs(t - t0) <= 1e-12 * max(1.0, abs(t)) for t0, _ in by_t):   # duplicate final file
            by_t.append((t, f))
    return sorted(by_t)


def read_h5(path):
    with h5py.File(path, "r") as h:
        return {k: np.asarray(h["primitives/" + k][()], dtype=np.float64).T
                for k in ("density", "pressure", "temperature", "velocity")}


def read_step_log(results):
    path = os.path.join(results, "tables", "step_log.csv")
    if not os.path.isfile(path):
        fail(f"missing {path}")
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        fail(f"{path} is empty")
    keys = ("step", "t", "dt", "dt_next", "n_stages", "interp_limiter_count", "flux_limiter_count",
            "min_density_stages", "min_pressure_stages", "wall_host_s", "wall_their_s")
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


def read_snapshots(results, p):
    d = os.path.join(results, "snapshots")
    snaps = []
    for f in sorted(glob.glob(os.path.join(d, "cons_*.npy"))):
        meta = json.load(open(f[:-4] + ".json"))
        if int(meta["N"]) != p["N"]:
            fail(f"{f}: sidecar N={meta['N']} != case N={p['N']}")
        if not math.isclose(float(meta["kappa0"]), p["kappa0"], rel_tol=1e-12):
            fail(f"{f}: sidecar kappa0={meta['kappa0']} != case kappa0={p['kappa0']} (wrong lane?)")
        snaps.append((float(meta["t"]), f))
    if not snaps:
        fail(f"no cons_*.npy in {d}: conservation needs the pipeline's own conservatives (L004)")
    return snaps


# ---------------- one output time -------------------------------------------------------------
def compute_row(p, t, d, U, geo, rcell):
    N, dx, g = p["N"], p["dx"], p["gamma"]
    dV = dx ** 3
    rho, pr, T, vel = d["density"], d["pressure"], d["temperature"], d["velocity"]
    if rho.shape != (N, N, N) or vel.shape != (3, N, N, N) or U.shape != (5, N, N, N):
        raise ValueError(f"shapes rho {rho.shape} vel {vel.shape} cons {U.shape}, expected N={N}")
    u, v, w = vel
    row = {}
    lim = limits(p, rho, u, v, w, pr, T)
    row.update(lim)
    # NaN in any limit -> no binding verdict; +inf (a zero rate) is kept as "no limit from this term"
    phys = sorted((lim[k], k[3:]) for k in ("dt_acoustic", "dt_viscous", "dt_heat_cp"))
    if any(np.isnan(x) for x, _ in phys) or not np.isfinite(phys[0][0]):
        phys = []
    row["binding"] = phys[0][1] if phys else "nonfinite"
    row["binding_margin"] = phys[1][0] / phys[0][0] if len(phys) > 1 else float("nan")
    row["dt_formula_min"] = phys[0][0] if phys else float("nan")
    row.update(rates(p, rho, u, v, w, pr, T, rcell))
    c = np.sqrt(g * pr / rho)
    speed = np.sqrt(u ** 2 + v ** 2 + w ** 2)
    iT, ir = np.argmax(T), np.argmin(rho)
    row.update({"max_mach": np.max(speed / c), "max_T": T.flat[iT], "r_at_max_T": rcell.flat[iT], "min_T": T.min(),
                "min_rho": rho.flat[ir], "r_at_min_rho": rcell.flat[ir], "max_rho": rho.max(),
                "min_p": pr.min(), "max_p": pr.max(), "max_c": c.max(), "max_speed": speed.max(),
                "T_vs_p_over_rhoR_max_rel": np.max(np.abs(T - pr / (rho * p["R"])) / T)})
    ek = float(np.sum(0.5 * rho * speed ** 2) * dV)
    eth = float(np.sum(pr) / (g - 1.0) * dV)
    row.update({"E_kin": ek, "E_th": eth, "frac_kin": ek / (ek + eth), "frac_th": eth / (ek + eth)})
    mass, E = U[0].sum() * dV, U[4].sum() * dV
    row.update({"mass": mass, "energy": E, "mom_x": U[1].sum() * dV, "mom_y": U[2].sum() * dV,
                "mom_z": U[3].sum() * dV, "E_prim_vs_cons_rel": (ek + eth - E) / E})
    status = {}
    for name, (r, q) in geo.items():
        prof = {k: trilinear(f, q) for k, f in (("rho", rho), ("p", pr), ("T", T))}
        row[f"r_shock_rho_{name}"] = max_grad_radius(r, prof["rho"])
        row[f"r_shock_p_{name}"] = max_grad_radius(r, prof["p"])
        row[f"r_T01_{name}"], st = front_radius(r, prof["T"], T_FRONT)
        if st != "ok":
            status[name] = st
    for key in ("r_shock_rho", "r_shock_p", "r_T01"):
        vals = np.array([row[f"{key}_{n}"] for n in RAYS])
        row[f"{key}_axes"] = float(np.mean([row[f"{key}_{n}"] for n in AXES3]))
        row[f"sphericity_{key[2:]}"] = float(vals.max() / vals.min()) if np.all(np.isfinite(vals)) else float("nan")
    return row, status, {"T": midplane(T, N, dx), "rho": midplane(rho, N, dx), "p": midplane(pr, N, dx),
                         "speed": midplane(speed, N, dx)}


def fmt(v):
    return v if isinstance(v, str) else ("%.10e" % v if np.isfinite(v) else "nan")


def put(S, key, x, reason):
    if x is not None and np.isfinite(x):
        S[key] = float(x)
    else:
        S[key], S[key + "_reason"] = "nan", reason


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
    N, dx, g = p["N"], p["dx"], p["gamma"]
    out_root = a.results if a.out_root is None else a.out_root
    outdir = os.path.join(out_root, "tables")                             # csv/json (layout v2)
    pngdir = os.path.join(out_root, "plots", "lane_diagnostics_png")      # PNG-only folder
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(pngdir, exist_ok=True)
    rs_path = os.path.join(a.results, "tables", "run_summary.json")
    rs = json.load(open(rs_path)) if os.path.isfile(rs_path) else {}
    notes = [] if rs else [f"run_summary.json missing under {a.results}/tables: t_f / wall blocks not copied"]
    case_dir = find_case_dir(a.results, p["case_name"], rs)
    h5list = list_h5(case_dir)
    log = read_step_log(a.results)
    snaps = read_snapshots(a.results, p)
    times = np.array([t for t, _ in h5list])
    if abs(times[0]) > 1e-14:
        fail(f"first h5 output is at t={times[0]}, not t=0")
    xc = (np.arange(N) + 0.5) * dx
    X, Y, Z = np.meshgrid(xc, xc, xc, indexing="ij")
    rcell = np.sqrt((X - CENTRE[0]) ** 2 + (Y - CENTRE[1]) ** 2 + (Z - CENTRE[2]) ** 2)
    del X, Y, Z
    geo = ray_geometry(N, dx)
    slice_ids = {int(np.argmin(abs(times - t))) for t in SLICE_TIMES}
    iso_id = int(np.argmin(abs(times - ISO_TIME)))

    rows, row_errors, ray_status, slices, iso_fields = [], {}, {}, {}, {}
    Q0, j_prev = None, -1
    for i, (t, f) in enumerate(h5list):
        # ---- step-log matching (input consistency: hard fail) ----
        if i == 0:
            j = -1
        else:
            j = int(np.argmin(np.abs(log["t"] - t)))
            if abs(log["t"][j] - t) >= MATCH_REL * abs(t):
                fail(f"h5 t={t!r}: nearest step_log t={log['t'][j]!r} (rel diff >= {MATCH_REL})")
            if j <= j_prev:
                fail(f"h5 t={t!r} matched step row {j} <= previous {j_prev}")
        ts, sf = min(snaps, key=lambda s: abs(s[0] - t))
        if abs(ts - t) > 1e-12 * max(1.0, abs(t)):
            fail(f"no snapshot at h5 t={t!r} (nearest {ts!r})")
        sl = slice(j_prev + 1, j + 1)
        row = {"t": t, "file": os.path.basename(f), "cum_steps": float(log["step"][j]) if j >= 0 else 0.0,
               "dt_used": log["dt"][j] if j >= 0 else float("nan"),
               # at t=0: the dt computed at initialisation from the t=0 state = dt used by step 1
               "dt_next_logged": log["dt_next"][j] if j >= 0 else log["dt"][0],
               "n_steps_interval": float(j - j_prev)}
        if j >= 0:
            row.update({"dt_min_interval": log["dt"][sl].min(), "dt_max_interval": log["dt"][sl].max(),
                        "interp_limiter_interval": log["interp_limiter_count"][sl].sum(),
                        "flux_limiter_interval": log["flux_limiter_count"][sl].sum(),
                        "min_density_stages_interval": log["min_density_stages"][sl].min(),
                        "min_pressure_stages_interval": log["min_pressure_stages"][sl].min()})
        j_prev = j
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                d = read_h5(f)
                U = np.load(sf)
                r2, st, sl2 = compute_row(p, t, d, U, geo, rcell)
                row.update(r2)
                if Q0 is None:
                    Q0 = {k: row[k] for k in ("mass", "energy")}
                row["mass_rel"] = (row["mass"] - Q0["mass"]) / abs(Q0["mass"])
                row["energy_rel"] = (row["energy"] - Q0["energy"]) / abs(Q0["energy"])
                for ax in "xyz":   # reference momentum mass0 * 1.0 (c_s = 1, spec sec. 3)
                    row[f"mom_{ax}_over_mass0"] = row[f"mom_{ax}"] / (Q0["mass"] * 1.0)
                row["dt_next_rel_err"] = abs(row["dt_next_logged"] - row["dt_formula_min"]) / row["dt_formula_min"]
            if st:
                ray_status[f"{t:.6f}"] = st
            if i in slice_ids:
                slices[i] = sl2
            if i == iso_id:
                iso_fields = {"rho": d["density"].copy(), "T": d["temperature"].copy()}
        except Exception as e:     # one bad row never kills the table
            row_errors[f"{t:.6f}"] = f"{type(e).__name__}: {e}"
        rows.append(row)

    # ---- columns, finiteness guard, CSV ----
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    nonfinite, expected_nan = [], set()
    str_cols = {k for r in rows for k in r if isinstance(r[k], str)}
    for r in rows:
        for k in cols:
            if k not in r:
                r[k] = "nan" if k in str_cols else float("nan")
            if not isinstance(r[k], str):
                r[k] = float(r[k])
                if np.isfinite(r[k]) or (k in NO_STEP_AT_T0 and r["t"] == 0.0):
                    continue
                if k.startswith(("r_shock_rho", "sphericity_shock_rho")) and r.get("max_rho") == r.get("min_rho"):
                    expected_nan.add(k)     # uniform rho (t=0 IC): no density gradient to locate
                    continue
                nonfinite.append([r["t"], k])
    with open(os.path.join(outdir, "diagnostics.csv"), "w", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(cols)
        for r in rows:
            wr.writerow([fmt(r[k]) for k in cols])

    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    tt = col("t")

    def extreme(key, fn, extra=None):
        v = col(key)
        ok = np.isfinite(v)
        if not ok.any():
            return {"value": "nan", "reason": "no finite rows"}
        i = int(np.nanargmax(v) if fn == "max" else np.nanargmin(v))
        out = {"value": float(v[i]), "t": float(tt[i])}
        if extra:
            out[extra] = float(rows[i][extra]) if np.isfinite(rows[i][extra]) else "nan"
        return out

    S = {"params": {k: v for k, v in p.items()}, "case_dir": case_dir, "n_output_times": len(rows),
         "conventions": "see diagnostics.py docstring (rays, slices, step matching, guards)",
         "rays": {n: list(RAYS[n]) for n in RAYS}, "n_samples_per_ray": {n: int(len(geo[n][0])) for n in geo},
         "levels": {"T_front": T_FRONT, "rho_shock_iso": RHO_SHOCK, "p0_background": P0_BG},
         "plot_errors": {}, "row_errors": row_errors, "nonfinite_scalars": nonfinite,
         "ray_front_status_not_ok": ray_status}
    for k in ("t_f", "t_f_over_wall_step", "wall_step_their_mean_excl_first2_s", "wall_step_their_std_excl_first2_s",
              "wall_step_host_mean_excl_first2_s", "wall_step_first_s", "conv_check_t0_maxabs_vs_manager_buffer",
              "status", "n_steps", "t_final", "dt_init_exact", "commit", "case_sha256"):
        if k in rs:
            S["run_summary_" + k] = rs[k]
        elif rs:
            notes.append(f"run_summary.json has no '{k}'")
    ge10 = log["step"] >= 10
    for k in ("wall_their_s", "wall_host_s"):
        w_ = log[k][ge10]
        put(S, f"mean_{k}_steps_ge10", np.nanmean(w_) if np.isfinite(w_).any() else float("nan"),
            "no finite wall entries at steps >= 10")
    S["n_steps"] = int(len(log["step"]))
    put(S, "t_final_step_log", log["t"][-1], "non-finite t")
    put(S, "t_final_h5", tt[-1], "non-finite t")
    for key, fn, extra in (("max_mach", "max", None), ("max_T", "max", "r_at_max_T"), ("min_rho", "min", "r_at_min_rho"),
                           ("min_p", "min", None), ("max_c", "max", None), ("ratio_cv", "max", "r_at_max_alpha"),
                           ("ratio_cp", "max", "r_at_max_alpha"), ("max_rho", "max", None)):
        S[f"{fn}_over_time_{key}"] = extreme(key, fn, extra)
    S["binding_history"] = [[float(r["t"]), r["binding"], fmt(r["binding_margin"])] for r in rows]
    S["binding_changes"] = [[float(rows[k]["t"]), rows[k - 1]["binding"], rows[k]["binding"]]
                            for k in range(1, len(rows)) if rows[k]["binding"] != rows[k - 1]["binding"]]
    li, lf = float(np.sum(log["interp_limiter_count"])), float(np.sum(log["flux_limiter_count"]))
    put(S, "interp_limiter_total", li, "non-finite counts in step_log")
    put(S, "flux_limiter_total", lf, "non-finite counts in step_log")
    if li == 0.0 and lf == 0.0:
        notes.append("positivity limiters never activated (interpolation and flux counts are 0 at every step)")
    put(S, "min_density_stages_all_steps", np.min(log["min_density_stages"]), "non-finite")
    put(S, "min_pressure_stages_all_steps", np.min(log["min_pressure_stages"]), "non-finite")
    for k in ("mass_rel", "energy_rel", "mom_x_over_mass0", "mom_y_over_mass0", "mom_z_over_mass0",
              "E_prim_vs_cons_rel", "T_vs_p_over_rhoR_max_rel"):
        v = np.abs(col(k))
        put(S, f"max_abs_{k}", np.nanmax(v) if np.isfinite(v).any() else float("nan"), "no finite rows")
    v = col("dt_next_rel_err")
    put(S, "max_dt_next_vs_formula_rel_err", np.nanmax(v) if np.isfinite(v).any() else float("nan"),
        "no finite rows")
    if np.isfinite(v).any() and np.nanmax(v) > 1e-10:
        notes.append("dt_next logged by JAX-Fluids differs from the field-formula min by > 1e-10 rel at t = "
                     + ", ".join(f"{tt[k]:.6f}" for k in np.nonzero(v > 1e-10)[0]))
    # energy budget at t=0: background from the spec p0, excess = total - background
    E0 = rows[0].get("energy", float("nan"))
    E_bg = P0_BG / (g - 1.0) * p["V"]
    put(S, "E_total_t0", E0, "t=0 row failed")
    S["E_background_p0_over_gm1_V"] = E_bg
    put(S, "E_excess_t0", E0 - E_bg, "t=0 row failed")
    put(S, "min_p_t0_over_p0_background", rows[0].get("min_p", float("nan")) / P0_BG, "t=0 row failed")
    rA = rows[0].get("r_at_max_T", float("nan"))
    if np.isfinite(rA) and rA > math.sqrt(3.0) * dx:
        notes.append(f"t=0 max T sits at r={rA:.4g} > sqrt(3) dx from the centre (check h5 layout)")
    if row_errors:
        notes.append(f"{len(row_errors)} row(s) failed and were written as nan: see row_errors")
    if expected_nan:
        notes.append("nan by construction where rho is uniform (the t=0 IC): r_shock_rho_* / sphericity_shock_rho")
    if nonfinite:
        notes.append(f"{len(nonfinite)} non-finite scalar(s): see nonfinite_scalars")
    if ray_status:
        notes.append("thermal-front ray radius nan at some times (T<0.1 on the ray, or T>=0.1 at the ray end): "
                     "see ray_front_status_not_ok")
    S["notes"] = notes
    S["plot_key"] = {
        "slice_<field>_t<t>.png": "mid-plane z=0.5 (linear in z between planes N//2-1 and N//2), field.T, raw units; "
                                  "field in T, rho, p, speed=|v|",
        "ts_lambda_ratio.png": {"red": "ratio_cv", "blue": "ratio_cp"},
        "ts_dt.png": {"black line": "dt used per step (step_log)", "blue o": "dt_acoustic", "red s": "dt_heat_cp",
                      "orange ^": "dt_heat_cv", "green x": "dt_viscous"},
        "ts_extrema.png": {"top": "max_T", "middle": "min_rho", "bottom": "min_p"},
        "ts_radii.png": {"black": "r_shock_rho_axes", "grey": "r_shock_p_axes", "red": "r_T01_axes"},
        "ts_sphericity.png": {"black": "sphericity_shock_rho", "grey": "sphericity_shock_p", "red": "sphericity_T01"},
        "ts_energy.png": {"red": "E_th", "blue": "E_kin", "black": "E_kin + E_th"},
        "ts_conservation.png": {"black": "mass_rel", "red": "energy_rel", "blue/green/orange": "mom_x/y/z_over_mass0"},
        "ts_limiters.png": {"blue": "cumulative interpolation-limiter count vs t (step_log)",
                            "red": "cumulative flux-limiter count vs t (step_log)"},
        "iso_*.png": "marching cubes on cell-centre data, vertices shifted by +dx/2"}
    spath = os.path.join(outdir, "summary.json")

    def clean(o):   # strict JSON: every non-finite float becomes the string "nan" (L016)
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else "nan"
        if isinstance(o, np.integer):
            return int(o)
        return o

    def write_summary():
        with open(spath, "w", newline="\n") as fh:
            json.dump(clean(S), fh, indent=2, allow_nan=False)
    write_summary()   # before any plot: plots cannot kill the numbers

    # ---- plots, each isolated ----
    def plot(name, fn):
        try:
            fig = fn()
            fig.savefig(os.path.join(pngdir, name), dpi=150)
            plt.close(fig)
        except Exception as e:
            S["plot_errors"][name] = f"{type(e).__name__}: {e}"
            plt.close("all")

    for i, sl in sorted(slices.items()):
        for fld, arr in sl.items():
            def f_slice(arr=arr, fld=fld):
                fig, ax = plt.subplots(figsize=(5, 4.2))
                im = ax.imshow(arr.T, origin="lower", extent=[0, 1, 0, 1], aspect="equal", cmap="seismic",
                               interpolation=FIELD_INTERPOLATION)
                ax.set_xlabel("x"), ax.set_ylabel("y")
                fig.colorbar(im, ax=ax, label=fld)
                return fig
            plot(f"slice_{fld}_t{tt[i]:.4f}.png", f_slice)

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
    col_sum = {"E_tot": col("E_kin") + col("E_th")}
    plot("ts_lambda_ratio.png", ts([("ratio_cv", "red"), ("ratio_cp", "blue")], "lambda_diff / lambda_ac", logy=True))
    plot("ts_radii.png", ts([("r_shock_rho_axes", "black"), ("r_shock_p_axes", "grey"), ("r_T01_axes", "red")], "r"))
    plot("ts_sphericity.png", ts([("sphericity_shock_rho", "black"), ("sphericity_shock_p", "grey"),
                                  ("sphericity_T01", "red")], "max/min radius over rays"))
    plot("ts_conservation.png", ts([("mass_rel", "black"), ("energy_rel", "red"), ("mom_x_over_mass0", "blue"),
                                    ("mom_y_over_mass0", "green"), ("mom_z_over_mass0", "orange")], "relative change"))

    def f_energy():
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(tt, col("E_th"), color="red", marker=".")
        ax.plot(tt, col("E_kin"), color="blue", marker=".")
        ax.plot(tt, col_sum["E_tot"], color="black", marker=".")
        ax.set_xlabel("t"), ax.set_ylabel("energy")
        fig.tight_layout()
        return fig
    plot("ts_energy.png", f_energy)

    def f_extrema():
        fig, axs = plt.subplots(3, 1, figsize=(6, 7), sharex=True)
        for ax, k, lab in zip(axs, ("max_T", "min_rho", "min_p"), ("max T", "min rho", "min p")):
            ax.plot(tt, col(k), color="black", marker=".")
            ax.set_yscale("log"), ax.set_ylabel(lab)
        axs[-1].set_xlabel("t")
        fig.tight_layout()
        return fig
    plot("ts_extrema.png", f_extrema)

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

    def f_lim():
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(log["t"], np.cumsum(log["interp_limiter_count"]), color="blue")
        ax.plot(log["t"], np.cumsum(log["flux_limiter_count"]), color="red")
        ax.set_xlabel("t"), ax.set_ylabel("cumulative limiter count")
        fig.tight_layout()
        return fig
    plot("ts_limiters.png", f_lim)

    # ---- iso-surfaces at the output nearest ISO_TIME ----
    iso = {}
    try:
        from skimage.measure import marching_cubes
    except ImportError as e:
        marching_cubes = None
        iso["all"] = f"skipped: skimage missing ({e})"
    if marching_cubes is not None and not iso_fields:
        iso["all"] = f"skipped: fields at t={tt[iso_id]:.6f} unavailable (row failed)"
    elif marching_cubes is not None:
        for fld, level, color in (("rho", RHO_SHOCK, "tab:blue"), ("T", T_FRONT, "tab:red")):
            arr = iso_fields[fld]
            name = f"iso_{fld}_{level:g}_t{tt[iso_id]:.4f}.png"
            if not (np.isfinite(arr).all() and arr.min() < level < arr.max()):
                iso[fld] = f"skipped: level {level:g} not crossed (min {arr.min():.6g}, max {arr.max():.6g})"
                continue

            def f_iso(arr=arr, level=level, color=color):
                from mpl_toolkits.mplot3d.art3d import Poly3DCollection
                verts, faces, _, _ = marching_cubes(arr, level=level, spacing=(dx, dx, dx))
                verts = verts + 0.5 * dx   # index 0 is the cell centre at dx/2
                fig = plt.figure(figsize=(6, 6))
                ax = fig.add_subplot(projection="3d")
                ax.add_collection3d(Poly3DCollection(verts[faces], facecolor=color, edgecolor="none", alpha=0.6))
                ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_zlim(0, 1), ax.set_box_aspect((1, 1, 1))
                ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
                return fig
            plot(name, f_iso)
            iso[fld] = name if name not in S["plot_errors"] else "failed: see plot_errors"
    S["iso_surface"] = iso
    if any(str(v).startswith("skipped") for v in iso.values()):
        notes.append("iso-surface skipped: " + "; ".join(f"{k}: {v}" for k, v in iso.items()))
    write_summary()

    # ---- stdout table at the slice times ----
    keys = ["cum_steps", "dt_used", "dt_formula_min", "dt_next_rel_err", "binding", "binding_margin", "ratio_cv",
            "ratio_cp", "r_at_max_alpha", "max_mach", "max_T", "min_rho", "min_p", "r_shock_rho_axes",
            "r_shock_p_axes", "r_T01_axes", "sphericity_T01", "frac_kin", "mass_rel", "energy_rel"]
    ids = sorted({0} | slice_ids | {len(rows) - 1})
    print("%-18s" % "t" + "".join("%14.4f" % tt[i] for i in ids))
    for k in keys:
        cells = [rows[i][k] for i in ids]
        print("%-18s" % k + "".join("%14s" % c if isinstance(c, str) else "%14.4e" % c for c in cells))
    for n in notes:
        print("NOTE:", n)
    if S["plot_errors"]:
        print("plot errors:", S["plot_errors"])
    print("wrote", outdir)


if __name__ == "__main__":
    main()
