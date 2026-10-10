"""Build and cache the developed small-grid states.  Usage: python p3_states.py NAME N [kappa_scale]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e29_jxf as JX
t0 = time.perf_counter()
S = JX.developed_state(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)
print(sys.argv[1:], "t", S.t, "h_rk3", S.h_rk3, "wall %.0f s" % (time.perf_counter() - t0), flush=True)
