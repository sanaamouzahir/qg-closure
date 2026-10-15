"""Run access for v3: the v2 animplots readers and field formulas (imported unchanged), the run's history through
runplots (tables/diagnostics.csv, P3 columns), and small helpers shared by the case modules.

Reused (lessons L004/L011 -- never re-derive what the pipeline computes):
  animplots.loaders.load_run / list_outputs / load_output   h5 primitives, (nx, ny, nz) orientation, duplicate times
  animplots.fields.d4, mach, q_criterion, vorticity_mag, grad_rho_mag   4th-order periodic differences
  runplots Run.history  (theta, theta_T, v_rms, ekin_ratio, enstrophy, M_cold, V_cold, x_s, ratio, ...)
  tables/diagnostics.csv extra columns (T_min_cloud, max_rho) and tables/profiles_t*.csv (KH <T>_xz(y))
"""
import glob
import json
import os
import re
import sys

import numpy as np

HOME = os.environ.get("GMV3_HOME", os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme"))
V2CODE = os.environ.get("GMV3_V2CODE", os.path.join(HOME, "experiments", "group_meeting_plots_v2", "code"))
for _p in (V2CODE, os.path.join(HOME, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from animplots import loaders, fields  # noqa: E402  (v2 readers + field formulas, unchanged)

RUNS = {
    "clouds": "experiments/P3_physics_variety/cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N128_t1.0",
    "kh": "experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N128_t2.0",
    "tg": "experiments/group_meeting_plots_v2/reruns/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N128_t4.5",
}
V2NAME = {
    "clouds": "BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6__N128_t1.0",
    "kh": "KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6__N128_t2.0",
    "tg": "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6__N128_t4.5",
}
OUTNAME = {"clouds": "shock_cloud_interaction", "kh": "kelvin_helmholtz", "tg": "taylor_green"}


class Case:
    def __init__(self, run_dir, out_dir):
        self.run_dir = run_dir
        self.run = loaders.load_run(run_dir)
        self.outputs = loaders.list_outputs(self.run)
        self.times = np.array([t for t, _ in self.outputs])
        self.out = out_dir
        self.stills = os.path.join(out_dir, "stills")
        self.datadir = os.path.join(out_dir, "data")
        for d in (out_dir, self.stills, self.datadir):
            os.makedirs(d, exist_ok=True)
        rp = self.run["rp"]
        self.H = rp.history or {}
        self.hsrc = getattr(rp, "history_source", {})
        self.csv = self._csv()
        F0 = loaders.load_output(self.outputs[0][1], self.run)
        self.x, self.y, self.z, self.dx, self.box = F0["x"], F0["y"], F0["z"], F0["dx"], F0["box"]
        self.N = len(self.x)
        self.F0 = F0

    def _csv(self):
        from runplots.paths import run_file
        p = run_file(self.run_dir, "diagnostics.csv")
        if not os.path.exists(p):
            return None
        import pandas as pd
        return pd.read_csv(p)

    def col(self, name):
        """a diagnostics.csv column as float array (non-numeric -> NaN), or None"""
        if self.csv is None or name not in self.csv.columns:
            return None
        import pandas as pd
        return np.array(pd.to_numeric(self.csv[name], errors="coerce"), dtype=float)

    def hist(self, key):
        """canonical runplots history column (t, values) or None"""
        if key in self.H and "t" in self.H:
            return np.asarray(self.H["t"], dtype=float), np.asarray(self.H[key], dtype=float)
        return None

    def load(self, i):
        return loaders.load_output(self.outputs[i][1], self.run)

    def index_of(self, axis, coord):
        c = (self.x, self.y, self.z)[axis]
        j = int(np.argmin(np.abs(c - coord)))
        return j, float(c[j])

    def profiles(self):
        """tables/profiles_t<t>.csv of the pipeline: {t: DataFrame}"""
        import pandas as pd
        out = {}
        for p in sorted(glob.glob(os.path.join(self.run_dir, "tables", "profiles_t*.csv"))):
            m = re.search(r"profiles_t([0-9.]+)\.csv$", p)
            if m:
                out[float(m.group(1))] = pd.read_csv(p)
        return out

    def v2_definitions(self, case_key):
        """the definitions lines of the v2 animations (validated footer: every symbol defined, values from run.json)"""
        d = os.path.join(HOME, "experiments", "group_meeting_plots_v2", V2NAME[case_key], "json")
        for f in ("limits_animation3d.json", "limits_animation2d.json"):
            p = os.path.join(d, f)
            if os.path.exists(p):
                try:
                    return json.load(open(p)).get("definitions") or []
                except Exception:
                    pass
        return []

    def dump(self, name, obj):
        with open(os.path.join(self.datadir, name), "w") as fh:
            json.dump(obj, fh, indent=1, default=float)


def plane_slice(f, plane, j):
    """2D slice for imshow(origin='lower'): XY at z-index j -> rows y, cols x; XZ at y-index j -> rows z, cols x;
    YZ at x-index j -> rows z, cols y"""
    if plane == "XY":
        return np.ascontiguousarray(f[:, :, j].T)
    if plane == "XZ":
        return np.ascontiguousarray(f[:, j, :].T)
    return np.ascontiguousarray(f[j, :, :].T)


def plane_extent(case, plane):
    b = case.box
    return {"XY": (b[0], b[1], b[2], b[3]), "XZ": (b[0], b[1], b[4], b[5]), "YZ": (b[2], b[3], b[4], b[5])}[plane]


def plane_axes(plane):
    return {"XY": ("x/L", "y/L"), "XZ": ("x/L", "z/L"), "YZ": ("y/L", "z/L")}[plane]


def omega_z(F):
    """signed out-of-plane vorticity dv/dx - du/dy with the v2 4th-order periodic difference (fields.d4)"""
    return fields.d4(F["v"], 0, F["dx"]) - fields.d4(F["u"], 1, F["dx"])


def rel_change(a, b):
    """relative L2 change between two stacks of slices"""
    na = float(np.sqrt(np.mean(np.asarray(b, dtype=float) ** 2)))
    return float(np.sqrt(np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2)) / max(na, 1e-300))


def ke_spectrum(F):
    """shell-summed kinetic-energy spectrum E(k) of w = sqrt(rho) v (compressible convention), integer shells
    k - 1/2 <= |k| < k + 1/2 in units of 2 pi / L; sum_k E(k) = (1/2) <rho |v|^2> (Parseval, checked by the caller)"""
    N = F["rho"].shape[0]
    s = np.sqrt(F["rho"])
    kk = np.fft.fftfreq(N, d=1.0 / N)
    KX, KY, KZ = np.meshgrid(kk, kk, kk, indexing="ij")
    kmag = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    shell = np.rint(kmag).astype(int).ravel()
    E = np.zeros(int(shell.max()) + 1)
    for c in ("u", "v", "w"):
        wh = np.fft.fftn(s * F[c]) / N ** 3
        E += np.bincount(shell, weights=0.5 * np.abs(wh.ravel()) ** 2, minlength=len(E))
    parseval = float(0.5 * np.mean(F["rho"] * (F["u"] ** 2 + F["v"] ** 2 + F["w"] ** 2)))
    return np.arange(len(E)), E, parseval
