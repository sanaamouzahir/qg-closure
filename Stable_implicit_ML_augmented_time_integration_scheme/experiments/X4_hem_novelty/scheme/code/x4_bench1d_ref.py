"""Driver (laptop) for the 1-D reference numbers quoted in x4_rbench1d_v2.py BENCH: runs bench1d's own production RHEM2 (rHEM2-E3 = hybrid functional loop)
from the extracted bundle (= drv/x4_bench_ref.py of the build session); print per-N error, solves/step, corrections. Usage: python -I x4_bench1d_ref.py <bench1d_dir> <case> <scheme> <N...>"""
import sys, json, time
bd = sys.argv[1]; sys.path.insert(0, bd)
import numpy as np
from runner import run_one
from problems import Heater1D, HotSpot1D, BurgersConduction1D
cases = {'heater128': lambda: Heater1D(M=128), 'hotspot128': lambda: HotSpot1D(M=128),
         'burgers_steep': lambda: BurgersConduction1D(M=128, kappa0=0.2, T=1.0, case='steep'),
         'burgers_conv': lambda: BurgersConduction1D(M=128, kappa0=0.02, T=1.0, case='smooth')}
p = cases[sys.argv[2]](); name = sys.argv[3]
out = []
for N in [int(x) for x in sys.argv[4:]]:
    t = time.perf_counter(); r = run_one(p, name, N)
    st = max(r['nsteps'], 1)
    d = dict(case=sys.argv[2], scheme=name, N=N, err=r['err'], nS_per_step=r['nS'] / st, nnewton_per_step=r['nnewton'] / st,
             npicard_per_step=r['npicard'] / st, nswitch=r['nswitch'], nkry=r['nkry'], nf=r['nf'], nJ=r['nJ'], nL=r['nL'], nS=r['nS'],
             nsteps=r['nsteps'], cost=r['cost'], cost_per_step=r['cost'] / st, wall=time.perf_counter() - t, fail=r['fail'])
    print(json.dumps(d), flush=True); out.append(d)
