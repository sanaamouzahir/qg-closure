"""Data access for one run.  Everything downstream uses only the `Run` interface below.

Expected run directory (as produced by the P1/P2 lanes):
    <run_dir>/
        run.json                      parameters (see REQUIRED_PARAMS) -- written by the lane; see README for the keys
        <jaxfluids output>/domain/data_<t>.h5   JAX-Fluids HDF5 outputs (searched recursively)
        diagnostics.csv               one row per output time; column names mapped through HIST_COLUMNS
Adjust HIST_COLUMNS (and, if a lane used other names, H5_KEYS) once; nothing else in the package touches file formats.
"""
import glob, json, os, re
import numpy as np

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
                   "shock_r_neggrad_axis_mean",                          # P2 C3-family lanes: same definition as S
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
}
HIST_LABELS = {
    "maxT": r"$\max T$", "minrho": r"$\min\rho$", "minp": r"$\min p$", "maxmach": r"$\max|\mathbf{v}|/c$",
    "lam_diff": r"$\lambda_{\mathrm{diff}}$", "lam_ac": r"$\lambda_{\mathrm{ac}}$",
    "ratio": r"$\lambda_{\mathrm{diff}}/\lambda_{\mathrm{ac}}$", "dt": r"$\Delta t$",
    "dt_ac": r"$\Delta x/\,3\max(|\mathbf{v}|+c)$", "dt_heat": r"$0.1\,\Delta x^{2}/\alpha_{\max}$", "dt_visc": r"$0.1\,\Delta x^{2}/\nu_{\max}$",
    "r_shock": r"$r_s$", "r_front": r"$r_T$", "ekin_frac": r"$E_{\mathrm{kin}}/E_0$",
    "mass_drift": r"$|M(t)-M(0)|/M(0)$", "energy_drift": r"$|E(t)-E(0)|/E(0)$", "limiter": r"$n_{\mathrm{lim}}$",
}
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
        with open(os.path.join(self.dir, "run.json")) as fh:
            self.params = json.load(fh)
        missing = [k for k in REQUIRED_PARAMS if k not in self.params]
        if missing: raise KeyError(f"run.json in {run_dir} lacks {missing}")
        self.name = self.params.get("name", os.path.basename(self.dir))
        self.lane = self.params["lane"]
        self.files = self._find_h5()
        self.times = np.array([self._time_of(f) for f in self.files])
        order = np.argsort(self.times); self.files = [self.files[i] for i in order]; self.times = self.times[order]
        self.history = self._load_history()
        self._cache = {}

    # ---- h5 -----------------------------------------------------------------------------------------------------
    def _find_h5(self):
        pats = [os.path.join(self.dir, "**", "domain", "data_*.h5"), os.path.join(self.dir, "**", "data_*.h5")]
        for p in pats:
            fs = sorted(glob.glob(p, recursive=True))
            fs = [f for f in fs if "proc" not in os.path.basename(f) or "proc0_" in os.path.basename(f)]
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
                # h5_max_abs_drho/dv/dp are <= 5.6e-17 (P2 C3_mu1em6 results_64).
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
        p = os.path.join(self.dir, "diagnostics.csv")
        if not os.path.exists(p): p = os.path.join(self.dir, "diagnostics", "diagnostics.csv")   # P1/P2 lanes' layout
        if not os.path.exists(p) or pd is None: return None
        df = pd.read_csv(p)
        out = {}
        for canon, cands in HIST_COLUMNS.items():
            for c in cands:
                if c in df.columns: out[canon] = df[c].to_numpy(dtype=float); break
        if "ratio" not in out and "lam_diff" in out and "lam_ac" in out:
            out["ratio"] = out["lam_diff"] / out["lam_ac"]
        for k in ("mass_drift", "energy_drift"):          # labels are |.|; the lanes write signed relative drifts
            if k in out: out[k] = np.abs(out[k])
        if "ekin_frac" not in out and "E_kin" in out and self.params.get("E0"):
            out["ekin_frac"] = out["E_kin"] / float(self.params["E0"])      # E_kin / E0, E0 = blast energy in run.json
        return out


def load_runs(dirs):
    return [Run(d) for d in dirs]
