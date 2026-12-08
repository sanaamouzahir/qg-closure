"""hermes_only_job.py -- runs the UNCHANGED ../hermes_1d_rerun/hermes_job.py (the driver of jobs 1904765 / 1906611: rules g7_20261024,
halves fallback, references, timed runs, costing and JSON schema) on the four cells of hermes_cases.py in this folder, HERMES ONLY:
the stages refs, hermes, prices, assemble. The 'comparators' stage is NOT run (Sanaa, 10 Nov: Picard only), nor 'plots' (the merged
campaign is replotted by herm_plots_v2.py, README).

The one addition: hermes_trace.install wraps hermes_core.run_record so that after each HERMES rung's record is made exactly as before,
one more traced run of the rung writes the per-step / per-attempt / per-pass / per-piece record (<work>/traces/...) and checks it
against the stored record (trace_identical). After the hermes stage, the 'trace_check' step lists every rung (record only: a
mismatch is reported and the job goes on; exit 1 at the end).

  python hermes_only_job.py <stage>|run <the hermes_job.py arguments>
    run = refs, hermes, trace_check, prices, assemble in that order (resumable by the rerun's own markers and run files).
Exit as hermes_job: 0 ok; 1 a unit / stage failed or a trace mismatch; 2 a guard refused; 3 deadline (resubmit to resume)."""
import os, sys, glob, json

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.abspath(os.environ.get('HERMES_RERUN_DIR') or os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun'))
os.environ['HERMES_RERUN_DIR'] = RERUN
STAGES = ('refs', 'hermes', 'prices', 'assemble')


def load():
    """import THIS folder's hermes_cases first, then the rerun's hermes_job (its 'import hermes_cases' binds to ours); install the
    trace wrapper on the rerun's hermes_core"""
    sys.path[:] = [HERE] + [p for p in sys.path if os.path.abspath(p or '.') not in (HERE, RERUN)]
    import hermes_cases as HC
    if os.path.dirname(os.path.abspath(HC.__file__)) != HERE: raise SystemExit(f'hermes_cases imported from {HC.__file__}, not {HERE}')
    sys.path.insert(1, RERUN)          # hermes_job, hermes_core, hermes_scheme: the rerun's files, unchanged
    import hermes_job as JB
    if os.path.dirname(os.path.abspath(JB.__file__)) != RERUN: raise SystemExit(f'hermes_job imported from {JB.__file__}, not {RERUN}')
    if JB.HC is not HC: raise SystemExit('hermes_job bound another hermes_cases')
    import hermes_core as CO, hermes_scheme as HS, hermes_trace as TR
    if os.path.dirname(os.path.abspath(TR.__file__)) != HERE: raise SystemExit(f'hermes_trace imported from {TR.__file__}, not {HERE}')
    TR.install(CO, HS)
    if JB.CO is not CO or not getattr(CO.run_record, '_hermes_trace', False): raise SystemExit('trace wrapper not installed on the driver\'s hermes_core')
    return HC, JB, CO, TR


def _arg(argv, name):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None


def trace_check(work, cases, TR, echo=print):
    """every HERMES rung of every cell: its run file carries a trace that matches the stored record; writes <work>/trace_check.json.
    Returns the number of rungs with no trace or a mismatch (record only)."""
    rows, bad = [], 0
    for c in cases:
        for Nt in c['ladder']:
            p = os.path.join(work, 'runs', c['case_id'], 'HERMES', f'Nt{int(Nt):08d}.json')
            if not os.path.isfile(p): rows.append(dict(case_id=c['case_id'], Nt=Nt, status='no run file')); bad += 1; continue
            r = json.load(open(p))
            ok = r.get('trace_identical') is True and r.get('trace_file') and os.path.isfile(os.path.join(work, r['trace_file']))
            bad += 0 if ok else 1
            rows.append(dict(case_id=c['case_id'], Nt=int(Nt), status=r.get('trace_status', 'no trace'), identical=r.get('trace_identical'),
                             err_l2=r.get('err_T_rel_l2'), err_linf=r.get('err_T_rel_linf'), q_map=r.get('q_map'), wall_s=r.get('wall_s'),
                             steps=r.get('trace_n_steps'), attempts=r.get('trace_n_attempts'), passes_main=r.get('trace_n_passes_main'),
                             pieces=r.get('trace_n_pieces'), piece_passes=r.get('trace_n_piece_passes'),
                             fallbacks=(r.get('counters') or {}).get('nsubfb'), trace_file=r.get('trace_file')))
            x = rows[-1]
            echo(f"trace_check {c['case_id']:28s} Nt={int(Nt):5d} {'OK ' if ok else 'BAD'} {x['status']}  steps {x['steps']} fallbacks {x['fallbacks']} "
                 f"passes {x['passes_main']} pieces {x['pieces']} ({x['piece_passes']} passes)")
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, 'trace_check.json'), 'w') as fh: json.dump(dict(trace_version=TR.TRACE_VERSION, bad=bad, rungs=rows), fh, indent=1)
    echo(f'trace_check: {len(rows)} rung(s), {bad} without a matching trace -> {os.path.join(work, "trace_check.json")}')
    return bad


def main(argv):
    if not argv: print(__doc__); return 2
    HC, JB, CO, TR = load()
    cases = HC.all_cases()
    print(f'HERMES-only lane: {len(cases)} cells: ' + ', '.join(c['case_id'] for c in cases) + '  (no comparator stage)', flush=True)
    work = _arg(argv, '--work')
    if work: os.environ[TR.ROOT_ENV] = os.path.abspath(work)
    if argv[0] == 'trace_check':
        return 1 if trace_check(work, cases, TR) else 0
    if argv[0] == 'preflight':
        from HighOrderIntegration.ml.validation import fullT as FT
        fname, ln = FT._v3_lines()          # the trace anchors exist in the pinned rhem3 (source inspection only)
        print(f'trace anchors in {fname}: ' + ', '.join(f'{k} {v if isinstance(v, int) else sorted(v)}' for k, v in ln.items()), flush=True)
    if argv[0] != 'run': return JB.main(argv)
    if not work: print('--work is required'); return 2
    worst = 0
    for st in STAGES:
        rc = JB.main([st] + argv[1:])
        print(f'hermes_only_job: stage {st} exit {rc}', flush=True)
        if rc in (2, 3): return rc
        if rc == 1 and st in ('refs', 'hermes'): return 1
        worst = max(worst, rc)
        if st == 'hermes':
            nbad = trace_check(work, cases, TR)
            print(f'hermes_only_job: trace_check {"OK" if not nbad else f"{nbad} rung(s) without a matching trace (record only; the job goes on)"}', flush=True)
            if nbad: worst = max(worst, 1)
    return worst


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
