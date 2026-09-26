"""Data access for one run.  Everything downstream uses only the `Run` interface below.

Expected run directory = the run root <exp_dir>/cases/<case>/runs/<run>/ (restructure 2026-09-25; file locations are
defined in paths.py, with fallbacks for old-layout results_<N>/ dirs and the toy run):
    <run_dir>/
        setup/run.json                parameters (see REQUIRED_PARAMS) -- tools/make_runjson.py; see README for the keys
        output/<jaxfluids case>/domain/data_<t>.h5   JAX-Fluids HDF5 outputs (searched under output/ only)
        tables/diagnostics.csv        one row per output time; column names mapped through HIST_COLUMNS
        tables/fronts.csv             per-ray front flags (C3-family lanes), read from the directory of diagnostics.csv
Adjust HIST_COLUMNS (and, if a lane used other names, H5_KEYS) once; nothing else in the package touches file formats.
"""
import glob, json, os, re
import numpy as np
from .paths import run_file, h5_files

try:
    import h5py
except ImportError:                      # pragma: no cover
    h5py = None
try:
    import pandas as pd
except ImportError:                      # pragma: no cover
    pd = None

REQUIRED_PARAMS = ["lane", "gamma", "R", "kappa0", "kappa_exponent", "mu", "N", "T0"]

# canonical history names -> candidate column names in diagnostics.csv (first match wins)
HIST_COLUMNS = {
    "t":          ["t", "time"],
    "maxT":       ["maxT", "max_T", "T_max", "Tmax"],
    "minrho":     ["minrho", "min_rho", "rho_min", "rhomin"],
    "minp":       ["minp", "min_p", "p_min"],
    "maxmach":    ["maxmach", "max_mach", "mach_max", "Mach_max", "max_Mach"],
    "lam_diff":   ["lam_diff_cv", "lambda_diff_cv", "lam_diff", "lambda_diff"],
    "lam_ac":     ["lam_ac", "lambda_ac",
                   "lambda_ac_3vmag"],                                   # P2 C3-family lanes (3 max(|v|+c)/dx)
    "ratio":      ["ratio_cv", "lam_ratio_cv", "lambda_ratio_cv", "ratio", "lam_ratio",
                   "ratio_cv_over_ac_3vmag",                             # P2 C3-family lanes (reported lane ratio)
                   "ratio_diff_cv_over_ac"],                             # P2 S lanes
    "dt":         ["dt", "dt_used",
                   "dt_used_last",                                       # P1 k0 lane
                   "dt_used_next_row",                                   # P2 C3-family lanes
                   "dt_next_after_output"],                              # P2 S lanes
    "dt_ac":      ["dt_ac", "dt_acoustic"],
    "dt_heat":    ["dt_heat", "dt_heat_cp"],
    "dt_visc":    ["dt_visc", "dt_viscous"],
    "r_shock":    ["r_shock", "rs", "shock_radius",
                   "shock_r_mean",                                       # P2 S lanes: max(-d rho/dr)
                   "shock_r_neggrad_axis_mean",                          # P2 C3-family lanes: same definition as S (K1_30: see LANE_HIST_COLUMNS)
                   "r_shock_rho_axes"],                                  # P2 C03 lanes: max |d rho/dr|
    "r_front":    ["r_front", "rT", "front_radius", "r_T",
                   "thermal_r_axis_mean",                                # P2 C3-family lanes (C3_T0: level 100*T0 = 0.01)
                   "tfront_r_mean",                                      # P2 S lanes
                   "r_T01_axes"],                                        # P2 C03 lanes (T = 0.1)
    "ekin_frac":  ["ekin_frac", "kinetic_fraction", "KE_frac"],
    "mass_drift": ["mass_drift", "dmass", "mass_rel_err",
                   "mass_rel"],                                          # all P1/P2 lanes (signed; abs taken in _load_history)
    "energy_drift": ["energy_drift", "denergy", "energy_rel_err",
                   "E_total_rel_after_source",                           # P2 Q lanes: drift after the source budget
                   "energy_rel", "E_total_rel"],                         # P1, P2 S/C03 lanes; P2 C3-family lanes
    "limiter":    ["limiter_count", "limiter", "positivity_count",
                   "n_interp_lim_interval",                              # P2 C3-family lanes (interpolation limiter, per output interval)
                   "interp_limiter_interval",                            # P2 C03 lanes
                   "n_interp_interval"],                                 # P2 S lanes
    "E_kin":      ["E_kinetic", "E_kin"],                                # P2 lanes; ekin_frac = E_kin / E0 (run.json) in _load_history
    # pressure-jump radius R_s of the blast (axis mean), for the shock Mach number M_s = (dR_s/dt)/c_0 (user order
    # 2026-09-25, C).  P1 runs have none of these columns: no blast, no R_s, no M_s.
    "r_pjump":    ["shock_r_pjump_axis_mean",                            # P2 C3-family lanes: outermost p >= 2 p0 crossing, 6 axis lines
                   "pjump_r_mean",                                       # P2 S lanes: argmax(-dp/dr), 6 axis lines (r >= 2 dx)
                   "r_shock_p_axes"],                                    # P2 C03 lanes: argmax |dp/dr|, rays +x,+y,+z
}
# per-lane candidates tried BEFORE HIST_COLUMNS (key = base lane, conventions.base_lane), for lanes whose default column
# mixes two definitions over time.  One line per lane, with the reason.
LANE_HIST_COLUMNS = {
    # K1_30 (no shock, max rho 1.05): the neg-grad column jumps 0.039 -> 0.367 at t = 0.25 (inner feature -> outer
    # pressure wave) and falls to the first cell (r = dx/2) at t = 1.2; its README reports the p = 2 p0 radius.
    "K1_30": {"r_shock": ["shock_r_pjump_axis_mean"]},
}
# front radii: an undefined value (no front, edge-clipped, degenerate) is NaN in the history, a gap in every plot and null
# in the sidecars -- never 0, never forward-filled (lesson L016).  For the axis-mean columns of the C3-family lanes the
# per-ray flags are read from tables/fronts.csv (written by the lane's diagnostics.py, source 'axis_line'):
#   crossing radii (pjump, thermal): flag 'none' (level never reached) or 'edge' (still above the level in the last cell)
#   on any of the 6 axis rays -> NaN (the mean would mix clipped/absent rays);
#   argmax radii (neg-grad, abs-grad; the lane always flags them 'ok'): a ray radius on the first cell (r = dx/2:
#   argmax of an all-zero or centre-peaked slope, e.g. the uniform-rho IC) or the last cell -> NaN.
# r_shock at t = 0 is NaN for every lane (no shock in the initial state; the S and C03 lanes already write NaN there).
FRONT_KEYS = ("r_shock", "r_front", "r_pjump")
T0_UNDEFINED = ("r_shock", "r_pjump")                                   # no shock / pressure jump in the initial state
# argmax radius columns without per-ray fronts.csv rows but with per-ray (or max-ray) columns in diagnostics.csv: a ray
# radius within dx/2 of the last axis cell centre (r_last = L/2 - dx/2) means the front reached the face -> 'edge' (NaN)
RAY_COLUMNS = {
    "pjump_r_mean":   ["pjump_r_max"],
    "r_shock_p_axes": ["r_shock_p_px", "r_shock_p_py", "r_shock_p_pz"],
}
# the math definition of every radius column the histories can draw (the figure's definitions block prints it; a column
# without an entry leaves its symbol undefined and tools/check_plots.py FAILs the figure).  Read from each lane's
# diagnostics.py docstring/code (P2 S: peak_radius on the 6 axis lines, T_FRONT = 0.1 = 100 T0; C3 family:
# argmax(-drho/dr), outer_crossing(p, 2 p0), outer_crossing(T, T_FRONT = 100 T0) on the 6 axis lines; C03: max |d/dr| on
# the rays +x,+y,+z, T = 0.1 = 100 T0).
_AX6, _AX3 = r"\pm x,\pm y,\pm z", r"+x,+y,+z"
COLUMN_DEFS = {
    "shock_r_neggrad_axis_mean": r"\langle\arg\max_r(-\partial_r\rho)\rangle_{" + _AX6 + "}",
    "shock_r_mean":              r"\langle\arg\max_r(-\partial_r\rho)\rangle_{" + _AX6 + "}",
    "shock_r_absgrad_axis_mean": r"\langle\arg\max_r|\partial_r\rho|\rangle_{" + _AX6 + "}",
    "r_shock_rho_axes":          r"\langle\arg\max_r|\partial_r\rho|\rangle_{" + _AX3 + "}",
    "shock_r_pjump_axis_mean":   r"\langle\max\{r:\,p\geq2p_0\}\rangle_{" + _AX6 + "}",
    "pjump_r_mean":              r"\langle\arg\max_{r\geq2\Delta x}(-\partial_rp)\rangle_{" + _AX6 + "}",
    "r_shock_p_axes":            r"\langle\arg\max_r|\partial_rp|\rangle_{" + _AX3 + "}",
    "thermal_r_axis_mean":       r"\langle\max\{r:\,T\geq100T_0\}\rangle_{" + _AX6 + "}",
    "tfront_r_mean":             r"\langle\max\{r:\,T\geq100T_0\}\rangle_{" + _AX6 + "}",
    "r_T01_axes":                r"\langle\max\{r:\,T\geq100T_0\}\rangle_{" + _AX3 + "}",
}
# shock Mach number: M_s = (dR_s/dt)/c_0, c_0 = sqrt(gamma R T0).  dR_s/dt = slope at t_i of a least-squares quadratic in
# (t - t_i) over the SHOCK_MACH_WINDOW nearest defined outputs of the same contiguous defined segment of R_s (window
# centred where possible, shifted inside the segment at its ends); segments shorter than 3 outputs -> NaN.  Every R_s
# entry that is undefined (flags above) is a gap in M_s, and no fit crosses a gap.
SHOCK_MACH_WINDOW, SHOCK_MACH_DEGREE = 5, 2
SHOCK_MACH_METHOD = ("dR_s/dt at t_i = slope of the least-squares quadratic in (t - t_i) fitted to the 5 nearest defined "
                     "R_s outputs of the same contiguous defined segment (centred window, shifted inside the segment at its "
                     "ends; segment < 3 outputs -> null); M_s = (dR_s/dt)/c_0, c_0 = sqrt(gamma R T0) from run.json; "
                     "undefined R_s (csv NaN, fronts.csv 'none'/'edge' axis ray, argmax on the first/last cell, a ray within "
                     "dx/2 of the last cell, t = 0) = gap, never bridged")
FRONT_AXIS_QUANTITY = {                                                 # axis-mean column -> (fronts.csv quantity, kind)
    "shock_r_neggrad_axis_mean": ("shock_neggrad", "argmax"),
    "shock_r_absgrad_axis_mean": ("shock_absgrad", "argmax"),
    "shock_r_pjump_axis_mean":   ("pjump", "crossing"),
    "thermal_r_axis_mean":       ("thermal", "crossing"),
}
HIST_LABELS = {
    "maxT": r"$\max T$", "minrho": r"$\min\rho$", "minp": r"$\min p$", "maxmach": r"$\max|\mathbf{v}|/c$",
    "lam_diff": r"$\lambda_{\mathrm{diff}}$", "lam_ac": r"$\lambda_{\mathrm{ac}}$",
    "ratio": r"$\lambda_{\mathrm{diff}}/\lambda_{\mathrm{ac}}$", "dt": r"$\Delta t$",
    "dt_ac": r"$\Delta x/\,3\max(|\mathbf{v}|+c)$", "dt_heat": r"$0.1\,\Delta x^{2}/\alpha_{\max}$", "dt_visc": r"$0.1\,\Delta x^{2}/\nu_{\max}$",
    "r_shock": r"$r_s$", "r_front": r"$r_T$", "ekin_frac": r"$E_{\mathrm{kin}}/E_0$",
    "mass_drift": r"$|M(t)-M(0)|/M(0)$", "energy_drift": r"$|E(t)-E(0)|/E(0)$", "limiter": r"$n_{\mathrm{lim}}$",
    "r_pjump": r"$R_s$", "shock_mach": r"$M_s$",
}
# ---- P3 geometries (run.json "geometry"; P3_DESIGN sec. 4 diagnostics.csv contract).  Read ONLY for runs with a
# geometry, so the P1/P2 histories are unchanged.  Undefined fronts are NaN / gaps / null (L016), as for r_shock.
GEO_HIST_COLUMNS = {
    "x_T":        ["x_T"],                    # SLAB thermal-front half-width (<T>_yz >= 100 T0)
    "x_s":        ["x_s"],                    # SLAB pressure-jump half-width; BLOBS shock position (null after the wrap)
    "theta":      ["theta"],                  # KH momentum thickness
    "theta_T":    ["theta_T"],                # KH thermal thickness
    "v_rms":      ["v_rms"],                  # KH rms(v)
    "ekin_ratio": ["E_kin_over_E_kin0"],      # all P3 (null if E_kin0 = 0)
    "enstrophy":  ["enstrophy"],              # all P3: sum |curl v|^2 dx^3
    "T_rms":      ["T_rms"],                  # TGV rms(T - <T>)
    "V_hot":      ["V_hot"],                  # BLOBS hot blobs (sec. 1.4): volume with T > 3
    "V_cold":     ["V_cold"],                 # BLOBS cold clouds (sec. 7): volume with T < 0.6
    "M_cold":     ["M_cold"],                 # BLOBS cold clouds (sec. 7): mass with T < 0.6
    "planarity":  ["planarity"],              # SLAB max_x std_yz(rho)/mean_yz(rho)
}
GEO_FRONT_KEYS = ("x_T", "x_s")
# gap rules of the P3 fronts (the P2 rules transposed; tools/check_plots.py re-derives them independently):
#   csv NaN/empty/non-numeric -> 'csv_nan';  SLAB x_s at t = 0 -> 't0' (no shock in the initial state: the slab itself is
#   the p >= 2 p_bg region);  SLAB half-width on the last cell centre |x - x_c| >= L/2 - dx/2 -> 'edge' (the front reached
#   the periodic image: the two fronts collide).  BLOBS x_s: the csv itself is null after the first wrap (t >= 0.35).
GEO_SHOCK_MACH_METHOD = ("dx_s/dt at t_i = slope of the least-squares quadratic in (t - t_i) fitted to the 5 nearest defined "
                         "x_s outputs of the same contiguous defined segment (centred window, shifted inside the segment at "
                         "its ends; segment < 3 outputs -> null); M_s = (dx_s/dt)/c_0; c_0 = sqrt(gamma R T0) (SLAB) or "
                         "c_1 = sqrt(gamma p_1/rho_1) (BLOBS), from run.json; undefined x_s = gap, never bridged")
GEO_HIST_LABELS = {
    "x_T": r"$x_T$", "x_s": r"$x_s$", "theta": r"$\theta$", "theta_T": r"$\theta_T$", "v_rms": r"$\langle v^{2}\rangle^{1/2}$",
    "ekin_ratio": r"$E_{\mathrm{kin}}/E_{\mathrm{kin},0}$", "enstrophy": r"$\Omega$",
    "T_rms": r"$\langle(T-\langle T\rangle)^{2}\rangle^{1/2}$", "V_hot": r"$V_{\mathrm{hot}}$",
    "V_cold": r"$V_{\mathrm{cold}}$", "M_cold": r"$M_{\mathrm{cold}}$",
    "planarity": r"$\max_x\sigma_{yz}(\rho)/\langle\rho\rangle_{yz}$",
}
HIST_LABELS.update({k: v for k, v in GEO_HIST_LABELS.items() if k not in HIST_LABELS})
# HDF5 dataset names written by JAX-Fluids (primitives/<name>); alternatives searched in order
H5_KEYS = {
    "rho": ["primitives/density"],
    "p":   ["primitives/pressure"],
    "T":   ["primitives/temperature"],
    "vel": ["primitives/velocity"],                              # (3, nx, ny, nz)
    "u":   ["primitives/velocityX", "primitives/velocity_x"],   # fallbacks if written per component
    "v":   ["primitives/velocityY", "primitives/velocity_y"],
    "w":   ["primitives/velocityZ", "primitives/velocity_z"],
}


class Run:
    def __init__(self, run_dir):
        self.dir = os.path.abspath(run_dir)
        with open(run_file(self.dir, "run.json")) as fh:
            self.params = json.load(fh)
        missing = [k for k in REQUIRED_PARAMS if k not in self.params]
        if missing: raise KeyError(f"run.json in {run_dir} lacks {missing}")
        self.name = self.params.get("name", os.path.basename(self.dir))
        self.lane = self.params["lane"]
        self.files = self._find_h5()
        self.times = np.array([self._time_of(f) for f in self.files])
        order = np.argsort(self.times); self.files = [self.files[i] for i in order]; self.times = self.times[order]
        dts = np.diff(self.times)
        if len(dts): self.params["_dt_out"] = float(np.round(np.median(dts), 12))      # output interval (derived, not run.json)
        self.history = self._load_history()
        self._cache = {}

    # ---- h5 -----------------------------------------------------------------------------------------------------
    def _find_h5(self):
        fs = h5_files(self.dir)                                  # <run>/output/** only (paths.h5_files)
        if fs: return fs
        raise FileNotFoundError(f"no data_*.h5 under {self.dir}")

    def _time_of(self, f):
        if h5py is not None:
            with h5py.File(f, "r") as h:
                if "time" in h: return float(np.asarray(h["time"]))
        m = re.search(r"data_(?:proc\d+_)?([0-9.eE+-]+)\.h5$", os.path.basename(f))
        return float(m.group(1))

    def _read(self, f, key):
        with h5py.File(f, "r") as h:
            for k in H5_KEYS[key]:
                # JAX-Fluids hdf5_writer stores buffer.T ((nz,ny,nx) and (nz,ny,nx,3)); .T restores (nx,ny,nz) and
                # (3,nx,ny,nz). Verified: the lanes' diagnostics.py read_h5 uses the same .T and its h5-vs-buffer columns
                # h5_max_abs_drho/dv/dp are <= 5.6e-17 (P2 C3_mu1em6 results_64 =
                # cases/blast_g1.667_kappa0.216T3_mu1e-6_T01e-3/runs/N64_t1.2 since the 2026-09-25 restructure).
                if k in h: return np.asarray(h[k]).T
        return None

    def grid(self):
        with h5py.File(self.files[0], "r") as h:
            x = np.asarray(h["domain/gridX"]); y = np.asarray(h["domain/gridY"]); z = np.asarray(h["domain/gridZ"])
        return x.ravel(), y.ravel(), z.ravel()

    def fields(self, i):
        """primitive fields at output index i: dict with rho, u, v, w, p, T, c, mach (all (nx,ny,nz))."""
        if i in self._cache: return self._cache[i]
        f = self.files[i]
        rho = self._read(f, "rho"); p = self._read(f, "p"); T = self._read(f, "T")
        vel = self._read(f, "vel")
        if vel is not None and vel.ndim == 4:
            u, v, w = vel[0], vel[1], vel[2]
        else:
            u = self._read(f, "u"); v = self._read(f, "v"); w = self._read(f, "w")
        if T is None: T = p / (rho * self.params["R"])
        gamma = self.params["gamma"]
        c = np.sqrt(gamma * p / rho)
        speed = np.sqrt(u**2 + v**2 + w**2)
        out = dict(rho=rho, u=u, v=v, w=w, p=p, T=T, c=c, mach=speed / c, speed=speed)
        if len(self._cache) > 4: self._cache.clear()
        self._cache[i] = out
        return out

    def radial(self, i, name, center=None, nbins=None):
        """shell-averaged radial profile of a field (or of v_r) about the box centre."""
        F = self.fields(i); x, y, z = self.grid()
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        cx, cy, cz = center or (0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]), 0.5 * (z[0] + z[-1]))
        R = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)
        if name == "vr":
            val = (F["u"] * (X - cx) + F["v"] * (Y - cy) + F["w"] * (Z - cz)) / np.maximum(R, 1e-12)
        else:
            val = F[name]
        nb = nbins or (len(x) // 2)
        edges = np.linspace(0, 0.5 * (x[-1] - x[0]) * 1.0001 + (x[1] - x[0]), nb + 1)
        idx = np.digitize(R.ravel(), edges) - 1
        good = (idx >= 0) & (idx < nb)
        sums = np.bincount(idx[good], weights=val.ravel()[good], minlength=nb)
        cnts = np.bincount(idx[good], minlength=nb).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof = sums / cnts
        r = 0.5 * (edges[:-1] + edges[1:])
        return r[cnts > 0], prof[cnts > 0]

    # ---- history ------------------------------------------------------------------------------------------------
    def _load_history(self):
        p = run_file(self.dir, "diagnostics.csv")                # tables/diagnostics.csv (old: ./ or diagnostics/)
        if not os.path.exists(p) or pd is None: return None
        df = pd.read_csv(p)
        out = {}; self.history_source = {}
        from .conventions import base_lane
        lane_cols = LANE_HIST_COLUMNS.get(base_lane(self.lane), {})
        for canon, cands in HIST_COLUMNS.items():
            for c in list(lane_cols.get(canon, [])) + cands:
                if c in df.columns:                       # non-numeric entries (empty, flags) -> NaN, never 0
                    out[canon] = np.array(pd.to_numeric(df[c], errors="coerce"), dtype=float)   # own writable copy
                    self.history_source[canon] = c; break
        self.front_flags = self._front_flags(out, os.path.join(os.path.dirname(p), "fronts.csv"), df)
        if "r_pjump" in out:                                     # blast runs only (P1: no pressure-jump column)
            out["shock_mach"], self.shock_mach_info = self._shock_mach(out["t"], out["r_pjump"])
            self.history_source["shock_mach"] = self.history_source["r_pjump"]
            self.front_flags["shock_mach"] = self.front_flags["r_pjump"]
        if self.params.get("geometry"): self._geo_history(out, df)   # P3 columns, fronts and M_s (legacy runs: skipped)
        if "ratio" not in out and "lam_diff" in out and "lam_ac" in out:
            out["ratio"] = out["lam_diff"] / out["lam_ac"]
        for k in ("mass_drift", "energy_drift"):          # labels are |.|; the lanes write signed relative drifts
            if k in out: out[k] = np.abs(out[k])
        if "ekin_frac" not in out and "E_kin" in out and self.params.get("E0"):
            out["ekin_frac"] = out["E_kin"] / float(self.params["E0"])      # E_kin / E0, E0 = blast energy in run.json
        return out

    def _shock_mach(self, t, R, c0=None):
        """M_s = (dR_s/dt)/c_0 on the defined segments of R_s (SHOCK_MACH_METHOD); returns (values, info).  c0 given: the
        P3 planar_x call (front x_s, c_0 from conventions.shock_c0)"""
        t = np.asarray(t, dtype=float); R = np.asarray(R, dtype=float)
        g, Rg, T0 = float(self.params["gamma"]), float(self.params["R"]), float(self.params["T0"])
        geo = c0 is not None
        if not geo: c0 = float(np.sqrt(g * Rg * T0))
        M = np.full(len(t), np.nan)
        ok = np.isfinite(R) & np.isfinite(t)
        i = 0
        while i < len(t):
            if not ok[i]: i += 1; continue
            j = i
            while j + 1 < len(t) and ok[j + 1]: j += 1
            seg = np.arange(i, j + 1)
            if len(seg) >= SHOCK_MACH_DEGREE + 1:
                w = min(SHOCK_MACH_WINDOW, len(seg)); h = w // 2
                for m, k in enumerate(seg):
                    a = min(max(m - h, 0), len(seg) - w); idx = seg[a:a + w]
                    coef = np.polyfit(t[idx] - t[k], R[idx], min(SHOCK_MACH_DEGREE, w - 1))
                    M[k] = coef[-2] / c0                         # d/dt of the fit at t_k
            i = j + 1
        if geo:
            return M, dict(c0=c0, gamma=g, R=Rg, T0=T0, window=SHOCK_MACH_WINDOW, degree=SHOCK_MACH_DEGREE,
                           method=GEO_SHOCK_MACH_METHOD, source=self.history_source.get("x_s"), radius_key="x_s")
        return M, dict(c0=c0, gamma=g, R=Rg, T0=T0, window=SHOCK_MACH_WINDOW, degree=SHOCK_MACH_DEGREE,
                       method=SHOCK_MACH_METHOD, source=self.history_source.get("r_pjump"))

    # ---- P3 geometries ----------------------------------------------------------------------------------------------
    def _geo_history(self, out, df):
        """P3 columns (GEO_HIST_COLUMNS), front gaps (GEO_FRONT_KEYS rules) and, for planar_x runs with x_s, the shock
        Mach number M_s = (dx_s/dt)/c_0"""
        from .conventions import check_geometry, shock_c0
        geo = check_geometry(self.params); kind = self.params["ic"]["kind"]
        skip = set()
        if kind == "shock_blobs":                         # V_hot for the hot blobs, V_cold/M_cold for the cold clouds
            from .conventions import blobs_cold
            skip = {"V_hot"} if blobs_cold(self.params) else {"V_cold", "M_cold"}
        for canon, cands in GEO_HIST_COLUMNS.items():
            if canon in skip: continue
            for c in cands:
                if c in df.columns:                       # non-numeric entries -> NaN, never 0 (L022: per-column coerce)
                    out[canon] = np.array(pd.to_numeric(df[c], errors="coerce"), dtype=float)
                    self.history_source[canon] = c; break
        x = self.grid()[0]; dx = float(x[1] - x[0]); L = float(self.params["domain"][0][1]) - float(self.params["domain"][0][0])
        t = np.asarray(out["t"], dtype=float)
        for key in GEO_FRONT_KEYS:
            if key not in out: continue
            v = np.array(out[key], dtype=float)
            fl = np.array(["ok" if np.isfinite(a) else "csv_nan" for a in v], dtype=object)
            if kind == "slab":
                with np.errstate(invalid="ignore"):
                    fl[(fl == "ok") & (v >= 0.5 * L - 0.5 * dx - 1e-12)] = "edge"
                if key == "x_s": fl[t == 0.0] = "t0"
            v[fl != "ok"] = np.nan; out[key] = v
            self.front_flags[key] = fl.tolist()
        if geo == "planar_x" and "x_s" in out:
            out["shock_mach"], self.shock_mach_info = self._shock_mach(t, out["x_s"], c0=shock_c0(self.params))
            self.history_source["shock_mach"] = self.history_source["x_s"]
            self.front_flags["shock_mach"] = self.front_flags["x_s"]

    def line_location(self):
        """(y_c, z_c) of the cell-centre x-line nearest (y, z) = (0.5, 0.5) (periodic_3d profiles; the first of two
        equidistant centres, i.e. index N/2 - 1 on an even grid)"""
        _, y, z = self.grid()
        return float(y[int(np.argmin(np.abs(y - 0.5)))]), float(z[int(np.argmin(np.abs(z - 0.5)))])

    def _pfield(self, F, name):
        return F["speed"] if name == "speed" else F[name]

    def geo_profile(self, i, name):
        """profile of field `name` at output i by run.json geometry: (coordinate, values, info).
        planar_x: <f>_yz vs x;  shear_y: <f>_xz vs y ('vrms' = <v^2>_xz^(1/2));  periodic_3d: f along the x-line (y_c, z_c)"""
        from .conventions import check_geometry
        geo = check_geometry(self.params); F = self.fields(i); x, y, z = self.grid()
        if geo == "planar_x":
            return x, self._pfield(F, name).mean(axis=(1, 2)), dict(average="yz")
        if geo == "shear_y":
            if name == "vrms": return y, np.sqrt((F["v"] ** 2).mean(axis=(0, 2))), dict(average="xz")
            return y, self._pfield(F, name).mean(axis=(0, 2)), dict(average="xz")
        yc, zc = self.line_location()
        jy, jz = int(np.argmin(np.abs(y - 0.5))), int(np.argmin(np.abs(z - 0.5)))
        return x, self._pfield(F, name)[:, jy, jz], dict(line=[yc, zc], index=[jy, jz])

    def vorticity_magnitude(self, i):
        """|curl v| at output i, second-order central differences with periodic wrap (the enstrophy convention of
        P3_DESIGN sec. 4)"""
        F = self.fields(i); x, y, z = self.grid()
        d = [float(x[1] - x[0]), float(y[1] - y[0]), float(z[1] - z[0])]
        D = lambda f, a: (np.roll(f, -1, axis=a) - np.roll(f, 1, axis=a)) / (2.0 * d[a])
        u, v, w = F["u"], F["v"], F["w"]
        return np.sqrt((D(w, 1) - D(v, 2)) ** 2 + (D(u, 2) - D(w, 0)) ** 2 + (D(v, 0) - D(u, 1)) ** 2)

    def _front_flags(self, out, fronts_path, df=None):
        """per-output flag for r_shock / r_front ('ok' or why the value is undefined); undefined entries set to NaN in `out`"""
        flags = {}
        if not any(k in out for k in FRONT_KEYS): return flags
        fr = pd.read_csv(fronts_path) if os.path.exists(fronts_path) else None
        if fr is not None and {"source", "quantity", "radius", "flag"} <= set(fr.columns):
            fr = fr[fr["source"] == "axis_line"]
        else:
            fr = None                                            # no per-ray table (S, C03 lanes; P1's fronts.csv is another layout)
        x = self.grid()[0]; dx = float(x[1] - x[0]); r_first = 0.5 * dx; r_last = 0.5 * float(x[-1] - x[0])
        for key in FRONT_KEYS:
            if key not in out: continue
            v = np.array(out[key], dtype=float); out[key] = v; col = self.history_source[key]; t = out["t"]
            fl = np.array(["ok" if np.isfinite(a) else "csv_nan" for a in v], dtype=object)
            q = FRONT_AXIS_QUANTITY.get(col)
            if q is not None and fr is not None:
                sub = fr[fr["quantity"] == q[0]]
                for i, ti in enumerate(t):
                    rays = sub[np.abs(sub["t"].to_numpy(dtype=float) - ti) <= 1e-9 * max(1.0, abs(ti))]
                    if len(rays) == 0:
                        fl[i] = "no_rays" if fl[i] == "ok" else fl[i]; continue
                    rr = pd.to_numeric(rays["radius"], errors="coerce").to_numpy(dtype=float)
                    rf = rays["flag"].astype(str).to_numpy()
                    if q[1] == "crossing":
                        bad = [f for f in ("none", "edge") if np.any(rf == f)]
                        if bad: fl[i] = bad[0]
                    else:
                        if np.any(np.abs(rr - r_first) <= 1e-9): fl[i] = "first_cell"
                        elif np.any(np.abs(rr - r_last) <= 1e-9): fl[i] = "edge"
                    if not np.all(np.isfinite(rr)) and fl[i] == "ok": fl[i] = "ray_nan"
            rc = [c for c in RAY_COLUMNS.get(col, []) if df is not None and c in df.columns]
            if rc:                                               # a ray within dx/2 of the last axis cell: the face is reached
                rays = np.column_stack([np.array(pd.to_numeric(df[c], errors="coerce"), dtype=float) for c in rc])
                with np.errstate(invalid="ignore"):
                    hit = np.any(rays >= r_last - 0.5 * dx - 1e-12, axis=1)
                fl[hit & (fl == "ok")] = "edge"
            if key in T0_UNDEFINED: fl[np.asarray(t) == 0.0] = "t0"
            v[fl != "ok"] = np.nan
            flags[key] = fl.tolist()
        return flags


def load_runs(dirs):
    return [Run(d) for d in dirs]
