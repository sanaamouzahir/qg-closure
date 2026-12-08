"""missing_job.py -- runs the UNCHANGED ../hermes_1d_rerun/hermes_job.py (the driver of job 1904765: same rules g7_20261024, halves
fallback, same comparators, ladders, exact equal-error search, references, costing and JSON schema) on the missing-resolution cells
of hermes_cases.py in this folder, which shadows the rerun's case list. Nothing else is replaced.

  python missing_job.py <stage>|run <the hermes_job.py arguments>
    run = the stages refs, hermes, comparators, prices, assemble in that order, each one a hermes_job.main call (resumable by the
          rerun's own markers and run files). The rerun's 'plots' stage is NOT run: the plots of the merged campaign are rendered by
          herm_plots_v2.py on the campaign folder (README).
Exit as hermes_job: 0 ok; 1 a unit / stage failed (refs or hermes: stop); 2 a guard refused; 3 deadline (resubmit to resume)."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.abspath(os.environ.get('HERMES_RERUN_DIR') or os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun'))
os.environ['HERMES_RERUN_DIR'] = RERUN
STAGES = ('refs', 'hermes', 'comparators', 'prices', 'assemble')


def load():
    """import THIS folder's hermes_cases first, then the rerun's hermes_job (its 'import hermes_cases' then binds to ours)"""
    sys.path[:] = [HERE] + [p for p in sys.path if os.path.abspath(p or '.') not in (HERE, RERUN)]
    import hermes_cases as HC
    if os.path.dirname(os.path.abspath(HC.__file__)) != HERE: raise SystemExit(f'hermes_cases imported from {HC.__file__}, not {HERE}')
    sys.path.insert(1, RERUN)          # hermes_job, hermes_core, hermes_scheme: the rerun's files, unchanged
    import hermes_job as JB
    if os.path.dirname(os.path.abspath(JB.__file__)) != RERUN: raise SystemExit(f'hermes_job imported from {JB.__file__}, not {RERUN}')
    if JB.HC is not HC: raise SystemExit('hermes_job bound another hermes_cases')
    return HC, JB


def main(argv):
    if not argv: print(__doc__); return 2
    HC, JB = load()
    cases = HC.all_cases()
    print(f'missing-resolution tier {HC.tier()}: {len(cases)} cells: ' + ', '.join(c['case_id'] for c in cases), flush=True)
    if argv[0] != 'run': return JB.main(argv)
    worst = 0
    for st in STAGES:
        rc = JB.main([st] + argv[1:])
        print(f'missing_job: stage {st} exit {rc}', flush=True)
        if rc in (2, 3): return rc
        if rc == 1 and st in ('refs', 'hermes'): return 1
        worst = max(worst, rc)
    return worst


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
