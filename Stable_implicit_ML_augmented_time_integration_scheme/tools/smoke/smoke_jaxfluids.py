"""Smoke test: JAX-Fluids 1D Sod shock tube on whatever device JAX picks."""
import os, sys, numpy as np
import jax
from jaxfluids import InputManager, InitializationManager, SimulationManager
from jaxfluids_postprocess import load_data

print("devices:", jax.devices())
case = os.path.expanduser(
    "~/Stable_implicit_ML_augmented_time_integration_scheme/JAXFLUIDS/examples/examples_1D/02_sod_shock_tube")
os.chdir(case)
im = InputManager("sod.json", "numerical_setup.json")
init = InitializationManager(im)
sim = SimulationManager(im)
buffers = init.initialization()
sim.simulate(buffers)
path = sim.output_writer.save_path_domain
d = load_data(path, ["density", "velocity", "pressure"]).data
rho = np.asarray(d["density"])
ok = bool(np.isfinite(rho).all())
print("JAXFLUIDS sod: n_times=%d rho[min,max]=(%.4f, %.4f) finite=%s" % (rho.shape[0], rho.min(), rho.max(), ok))
sys.exit(0 if ok else 1)
