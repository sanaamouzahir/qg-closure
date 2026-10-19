"""benchmark/run.py — command line: one run, one ladder, or one adaptive run; one CSV per run in results/testing/csv/rows/<group>/.

  python -m HighOrderIntegration.benchmark.run ladder   <group> <equation-spec> <scheme> [Nmin Nmax]
  python -m HighOrderIntegration.benchmark.run one      <group> <equation-spec> <scheme> <Nt>
  python -m HighOrderIntegration.benchmark.run adaptive <group> <equation-spec> <scheme> <tol>

<equation-spec> = Family:key=value,key=value  e.g.  F1:M=256,S=50,kappa0=1,n_exp=3   F3:case=steep,kappa0=0.2  F5:S=5
(keys are the constructor arguments of the family class; see equations/)."""
import sys, json, os
from ..equations import FAMILIES
from .. import paths
from ..io.naming import physics_label
from .protocols import run_one, ladder, run_adaptive, save_row, stability_limit

def parse_spec(spec):
    fam, _, kv = spec.partition(':'); kw = {}
    for item in filter(None, kv.split(',')):
        k, v = item.split('=')
        try: v = int(v)
        except ValueError:
            try: v = float(v)
            except ValueError: pass
        kw[k] = v
    return FAMILIES[fam](**kw)

def main(argv):
    mode, group, spec, scheme = argv[:4]; eq = parse_spec(spec)
    if mode == 'one':
        r = run_one(eq, scheme, int(argv[4])); print(save_row(r, group)); print(json.dumps({k: r[k] for k in ('label', 'err', 'cost', 'nsteps', 'stable')}, default=str))
    elif mode == 'ladder':
        Nmin = int(argv[4]) if len(argv) > 4 else 4; Nmax = int(argv[5]) if len(argv) > 5 else 2 ** 15
        rows = ladder(eq, scheme, Nmin=Nmin, Nmax=Nmax, group=group)        # also stores the bisection limit in results/testing/json/limits/<group>/ (read by figures.fig_D)
        print('dt_max', json.load(open(os.path.join(paths.results_dir('testing', 'json', 'limits', group), f"{physics_label(eq)}__N{getattr(eq, 'M', eq.n)}__{scheme}.json"))))
    elif mode == 'adaptive':
        r = run_adaptive(eq, scheme, float(argv[4])); print(save_row(r, group)); print(json.dumps({k: r[k] for k in ('label', 'err', 'cost', 'nsteps', 'nrej', 'stable')}, default=str))
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
