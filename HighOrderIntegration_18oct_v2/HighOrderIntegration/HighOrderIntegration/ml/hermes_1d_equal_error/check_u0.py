"""check_u0.py -- diagnostic (record only): does this machine's eq.u0() reproduce the bits of the stored references' u0 (refcache meta
u0_sha256, built on mseas)?  Per cell: sha match, and max |u0 - y0| (y0 = the stored Radau solution's initial state, sol.y[:, 0]) in
absolute value and in units of eps * max|u0|.  Run it under several NPY_DISABLE_CPU_FEATURES settings (numpy's SIMD dispatch of
exp / tanh / sin is CPU dependent).
  python check_u0.py --work W   (prints one line per cell + a summary line)"""
import os, sys, json, pickle, hashlib, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
HL = os.path.join(HERE, '..', 'hermlocked_1d')
sys.path.insert(0, HL)
import hl_driver as D            # noqa: E402
import hl_hermes_cases as C      # noqa: E402
import hermes_cases as HC        # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); a = ap.parse_args()
os.environ['HOI_REF_DIR'] = os.path.join(a.work, 'references')
from HighOrderIntegration.benchmark import refcache as RC
ex, nw = C.cells(); nbad = 0; worst = 0.0
for c in ex + nw:
    eq = HC.make_eq(c); p = RC.cache_path(eq)
    d = pickle.load(open(p, 'rb')); m = d['meta']; sol = d['sol']
    u0 = np.ascontiguousarray(eq.u0(), dtype=float); sh = hashlib.sha256(u0.tobytes()).hexdigest()
    y0 = np.asarray(sol.y[:, 0], float) if hasattr(sol, 'y') else np.asarray(sol.sol(0.0), float)
    dif = float(np.max(np.abs(u0 - y0))); ulp = dif / (np.finfo(float).eps * max(float(np.max(np.abs(u0))), 1e-300))
    ok = sh == m['u0_sha256']; nbad += (not ok); worst = max(worst, ulp)
    print(f"U0 {c['case_id']:32s} sha {'MATCH' if ok else 'DIFF '} y0==stored_u0? {hashlib.sha256(np.ascontiguousarray(y0).tobytes()).hexdigest() == m['u0_sha256']} max|u0-y0| {dif:.3e} ({ulp:.2f} eps*max|u0|)", flush=True)
print(f"U0 SUMMARY NPY_DISABLE_CPU_FEATURES={os.environ.get('NPY_DISABLE_CPU_FEATURES', '')!r}: {nbad} cell(s) differ; worst {worst:.2f} eps*max|u0|")
