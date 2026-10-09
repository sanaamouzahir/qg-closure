"""C11: run one JAX-Fluids example case unchanged (their case + numerical setup JSON) to its own end time.

    python u1_run_example.py <example_dir> <out_dir>

The jaxfluids package is whatever PYTHONPATH provides (patched branch tree or unpatched main tree); the only change to
the case is general.save_path -> <out_dir> (absolute).  Prints the jaxfluids file in use and the WENO5Z source sha.
"""
import glob
import hashlib
import json
import os
import sys

ex, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
import jax  # noqa: E402,F401
import jaxfluids  # noqa: E402
from jaxfluids import InputManager, InitializationManager, SimulationManager  # noqa: E402
from jaxfluids.stencils.reconstruction.shock_capturing.weno import weno5_z  # noqa: E402

num_p = os.path.join(ex, "numerical_setup.json")
cases = [p for p in glob.glob(os.path.join(ex, "*.json")) if os.path.basename(p) != "numerical_setup.json"]
assert len(cases) == 1, cases
case = json.load(open(cases[0]))
num = json.load(open(num_p))
case["general"]["save_path"] = out
os.makedirs(out, exist_ok=True)
print("jaxfluids", jaxfluids.__file__, "weno5_z sha256",
      hashlib.sha256(open(weno5_z.__file__, "rb").read()).hexdigest(),
      "patched" if hasattr(weno5_z, "_weno5z_cell_face") else "stock", flush=True)
print("case", cases[0], "end_time", case["general"]["end_time"], flush=True)
im = InputManager(case, num)
init = InitializationManager(im)
sm = SimulationManager(im)
buf = init.initialization()
sm.simulate(buf)
print("DONE", flush=True)
