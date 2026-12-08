"""withcmp_job.py -- runs the UNCHANGED ../hermes_1d_rerun/hermes_job.py (the driver of jobs 1904765 / 1906611: rules g7_20261024,
halves fallback, the 8 comparators with their doubling ladders and the exact integer equal-error search, Radau references, timed runs,
price tables, costing and JSON schema) on the four cells of hermes_cases.py in this folder: HERMES AND the comparators.

The one addition (record only, as the HERMES-only package of commit 39986302): hermes_trace.install wraps hermes_core.run_record so that
after each HERMES rung's record is made exactly as before, one more traced run of the rung writes the per-step / per-attempt / per-pass /
per-piece record (<work>/traces/...) and checks it against the stored record (trace_identical). Comparator runs pass through the wrapper
untouched (scheme != HERMES).

Two modes (HERMES_WITHCMP_MODE, set by the submit script):
  fresh   no earlier run of these cells: stages refs, hermes, trace_check, comparators, prices, assemble (a new run folder).
  reuse   the HERMES-only package (commit 39986302, run folder *_missingM_highq) already ran: its run folder is continued. Its
          references and HERMES runs are kept as they are (their stage markers skip refs and hermes; the HERMES stage must be complete);
          only comparators, then prices (the HERMES-only price marker is set aside, so keys the comparators charged are appended to the
          same tables) and assemble. The HERMES-only per-case JSONs are copied to <work>/json_hermes_only_before_comparators/ first and
          every HERMES row of the new JSON is checked equal to the old one (withcmp_check.json; record only).

  python withcmp_job.py <stage>|run <the hermes_job.py arguments>
Exit as hermes_job: 0 ok; 1 a unit / stage failed or a trace / HERMES-row mismatch; 2 a guard refused; 3 deadline (resubmit to resume)."""
import os, sys, glob, json, time, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.abspath(os.environ.get('HERMES_RERUN_DIR') or os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun'))
os.environ['HERMES_RERUN_DIR'] = RERUN
MODE_ENV = 'HERMES_WITHCMP_MODE'
STAGES = ('refs', 'hermes', 'comparators', 'prices', 'assemble')        # trace_check runs after hermes (record only)
BACKUP = 'json_hermes_only_before_comparators'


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


def mode():
    m = os.environ.get(MODE_ENV, '')
    if m not in ('fresh', 'reuse'): raise SystemExit(f'{MODE_ENV}={m!r}: fresh or reuse (the submit script sets it)')
    return m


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


def hermes_complete(work, cases):
    """[missing]: every HERMES rung of every cell has its run file and the hermes stage marker exists"""
    miss = [f"{c['case_id']} Nt={Nt}" for c in cases for Nt in c['ladder']
            if not os.path.isfile(os.path.join(work, 'runs', c['case_id'], 'HERMES', f'Nt{int(Nt):08d}.json'))]
    if not os.path.isfile(os.path.join(work, 'stage_markers', 'hermes.done')): miss.append('stage marker hermes.done')
    return miss


def backup_json(work, json_out, cases, HC, echo=print):
    """reuse mode: copy the HERMES-only per-case JSONs to <work>/BACKUP once (never overwritten)"""
    dst = os.path.join(work, BACKUP); os.makedirs(dst, exist_ok=True); n = 0
    for c in cases:
        fn = f"{HC.case_stem(c)}__M{c['M']}.json"; src = os.path.join(json_out, fn); d = os.path.join(dst, fn)
        if os.path.isfile(src) and not os.path.isfile(d): shutil.copyfile(src, d); n += 1
    echo(f'reuse: {n} HERMES-only per-case JSON(s) copied to {dst}')


def hermes_rows_check(work, json_out, cases, HC, echo=print):
    """reuse mode: every HERMES row of the new per-case JSON equals the HERMES-only one (all keys but equal_error_exact, which the
    comparators fill); writes <work>/withcmp_check.json. Returns the number of differing rows (record only)."""
    out, bad = [], 0
    for c in cases:
        fn = f"{HC.case_stem(c)}__M{c['M']}.json"; po = os.path.join(work, BACKUP, fn); pn = os.path.join(json_out, fn)
        if not (os.path.isfile(po) and os.path.isfile(pn)): out.append(dict(case_id=c['case_id'], status='missing file')); bad += 1; continue
        old = {r['Nt']: r for r in json.load(open(po))['rows'] if r.get('scheme') == 'HERMES'}
        new = {r['Nt']: r for r in json.load(open(pn))['rows'] if r.get('scheme') == 'HERMES'}
        for Nt in sorted(set(old) | set(new)):
            a = dict(old.get(Nt) or {}); b = dict(new.get(Nt) or {}); a.pop('equal_error_exact', None); b.pop('equal_error_exact', None)
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            bad += bool(diff); out.append(dict(case_id=c['case_id'], Nt=Nt, identical=not diff, differing_keys=diff))
    with open(os.path.join(work, 'withcmp_check.json'), 'w') as fh: json.dump(dict(bad=bad, rows=out), fh, indent=1)
    echo(f'withcmp_check: {len(out)} HERMES row(s), {bad} differing from the HERMES-only JSON -> {os.path.join(work, "withcmp_check.json")}')
    return bad


def main(argv):
    if not argv: print(__doc__); return 2
    HC, JB, CO, TR = load()
    cases = HC.all_cases()
    md = mode()
    print(f'HERMES + comparators lane ({md}): {len(cases)} cells: ' + ', '.join(c['case_id'] for c in cases)
          + f"; comparators per cell: {', '.join(HC.comparators_for(cases[0])) if cases else '-'}", flush=True)
    work = _arg(argv, '--work'); json_out = _arg(argv, '--json-out')
    if work: os.environ[TR.ROOT_ENV] = os.path.abspath(work)
    if argv[0] == 'trace_check':
        return 1 if trace_check(work, cases, TR) else 0
    if argv[0] == 'preflight':
        from HighOrderIntegration.ml.validation import fullT as FT
        fname, ln = FT._v3_lines()          # the trace anchors exist in the pinned rhem3 (source inspection only)
        print(f'trace anchors in {fname}: ' + ', '.join(f'{k} {v if isinstance(v, int) else sorted(v)}' for k, v in ln.items()), flush=True)
        if md == 'reuse':
            miss = hermes_complete(work, cases)
            print(f'reuse: HERMES-only run folder {work}: ' + ('HERMES stage complete' if not miss else f'INCOMPLETE: {miss[:8]}'), flush=True)
            if miss: return 2
    if argv[0] != 'run': return JB.main(argv)
    if not work or not json_out: print('--work and --json-out are required'); return 2
    if md == 'reuse':
        miss = hermes_complete(work, cases)
        if miss: print(f'reuse: the HERMES-only run is not complete ({miss[:8]}): refused (let it finish or resume it first)', flush=True); return 2
    worst = 0
    for st in STAGES:
        if st == 'prices' and md == 'reuse':
            mk = os.path.join(work, 'stage_markers', 'prices.done'); mine = os.path.join(work, 'stage_markers', 'prices_withcmp.done')
            if os.path.isfile(mk) and not os.path.isfile(mine):
                os.replace(mk, mk + '.hermes_only'); print(f'reuse: HERMES-only price marker set aside -> {mk}.hermes_only', flush=True)
        if st == 'assemble' and md == 'reuse': backup_json(work, json_out, cases, HC)
        rc = JB.main([st] + argv[1:])
        print(f'withcmp_job: stage {st} exit {rc}', flush=True)
        if rc in (2, 3): return rc
        if rc == 1 and st in ('refs', 'hermes'): return 1
        worst = max(worst, rc)
        if st == 'prices' and md == 'reuse' and rc == 0:
            open(os.path.join(work, 'stage_markers', 'prices_withcmp.done'), 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        if st == 'hermes':
            nbad = trace_check(work, cases, TR)
            print(f'withcmp_job: trace_check {"OK" if not nbad else f"{nbad} rung(s) without a matching trace (record only; the job goes on)"}', flush=True)
            if nbad: worst = max(worst, 1)
        if st == 'assemble' and md == 'reuse':
            if hermes_rows_check(work, json_out, cases, HC): worst = max(worst, 1)
    return worst


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
