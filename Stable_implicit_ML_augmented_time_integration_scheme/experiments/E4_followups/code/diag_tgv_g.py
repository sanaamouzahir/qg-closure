"""TGVr_128 set-G wrapper-vs-stepper mismatch, normalized by the pre-cancellation face-flux magnitude (coordinator
L003 check 2026-09-28).  GPU job:  sbatch -t 00:30:00 run_py_gpu.slurm diag_tgv_g.py
For TGVr_128 and TGVr_64 (the latter passed): f_G of the wrapper at (t, h_RK3) vs the EULER stepper's
(u_new - u)/dt on set G, at the stepper dt and at dt x1000 (the builder's two checks).  G acts on the energy
equation only.  Pre-cancellation magnitude per cell: S = sum over the 6 faces |F_face|/dx with
F = kappa(T_face) (T_nb - T)/dx, T_face = mean of the two cells, kappa = the case's law (numpy; an independent
second-order estimate of the face-flux scale, not JAX-Fluids' own flux).  Writes results/L4/diag_TGVr_G.json.
"""
import json
import os
import sys

import numpy as np

import e4_common  # noqa: F401  (x64, E1/E2 code on sys.path)
import jax
from e4_paths import state_files, RESULTS_DIR, E3_CODE
from e2_wrapper import build_residual, numerical_setup_for, E2Residual
from e1_wrapper import Residual

sys.path.insert(0, E3_CODE)
import e3_common as C3  # noqa: E402

def run():
  out = {}
  for sid, N in (("TGVr", 128), ("TGVr", 64)):
      fs = state_files(sid, N)
      meta = json.load(open(fs["meta"]))
      d = os.path.dirname(fs["case"])
      case_ws = json.load(open(fs["case"]))
      case_rs = json.load(open(os.path.join(d, "case_restart.json")))
      num = json.load(open(fs["num"]))
      t, h = float(meta["t"]), float(meta["h_RK3"])
      R = E2Residual(case_rs, numerical_setup_for(num, "C", "on"), heater=False)
      u = np.asarray(R.state(), dtype=np.float64)
      assert np.array_equal(u, np.load(fs["u"])), "restored state != state.npy"
      res = {"t": t, "h_RK3": h}
      for scale in (1.0, 1000.0):
          dt = h * scale
          Rf = build_residual(case_ws, num, "G", "on", False, t, dt)
          fG = np.asarray(jax.jit(Rf.f)(jax.numpy.asarray(u)), dtype=np.float64)
          RE = Residual(case_rs, numerical_setup_for(num, "G", "on", integrator="EULER"))
          RE.set_state_from(R)
          tcv = RE.jxf.time_control_variables
          RE.jxf = RE.jxf._replace(time_control_variables=tcv._replace(physical_timestep_size=dt))
          un = np.asarray(RE.advance(1), dtype=np.float64)
          g = (un - u) / dt
          diff = g - fG
          res["scale_%g" % scale] = {"rel_l2_all": float(np.linalg.norm(diff) / np.linalg.norm(fG)),
                                     "max_abs_nonE_components": float(np.abs(diff[:4]).max()),
                                     "max_abs_fG_nonE": float(np.abs(fG[:4]).max())}
          if scale == 1000.0:
              dE, fE = diff[4], fG[4]
      g_, Rg = C3.eos_of_case(case_ws)
      T = C3.temperature(u, g_, Rg)
      kap = C3.kappa_of_case(case_ws)
      dx = 1.0 / N
      S = np.zeros_like(T)
      for ax in range(3):
          Tn = np.roll(T, -1, axis=ax)
          F = kap(0.5 * (T + Tn)) * (Tn - T) / dx          # flux on face i+1/2 along ax
          S += (np.abs(F) + np.abs(np.roll(F, 1, axis=ax))) / dx
      ratio = np.abs(dE) / np.maximum(S, 1e-300)
      res["G_mismatch_over_face_flux_sum"] = {
          "max": float(ratio.max()), "p99": float(np.percentile(ratio, 99)), "p50": float(np.percentile(ratio, 50)),
          "n_cells_above_1e-13": int((ratio > 1e-13).sum()), "n_cells": int(ratio.size)}
      res["norm_fG_E_over_mean_S"] = float(np.sqrt(np.mean(fE ** 2)) / np.mean(S))
      res["rms_fG_E"] = float(np.sqrt(np.mean(fE ** 2)))
      res["mean_S"] = float(np.mean(S))
      res["median_abs_fG_E_over_S"] = float(np.median(np.abs(fE) / np.maximum(S, 1e-300)))
      out["%s_%d" % (sid, N)] = res
      print("==", sid, N, json.dumps(res, indent=1), flush=True)
  os.makedirs(os.path.join(RESULTS_DIR, "L4"), exist_ok=True)
  json.dump(out, open(os.path.join(RESULTS_DIR, "L4", "diag_TGVr_G.json"), "w"), indent=1)
  return out


if __name__ == "__main__":
    run()
