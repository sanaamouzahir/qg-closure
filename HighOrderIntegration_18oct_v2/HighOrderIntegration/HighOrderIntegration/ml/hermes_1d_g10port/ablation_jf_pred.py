"""ablation_jf_pred.py -- why does g10 plain Picard need ~2.5-3x more Picard passes per step than g7 in 1-D? (6 Nov 2026)

Two hypotheses, one switch each, against the unchanged g10 control:
  A  the quintic Hermite predictor starts the corrections from a much larger error (~60x) than the rational one;
  B  the finite-difference J.f ([f(u + eps v) - f(u)] / eps) floors the Picard contraction rate.
Arms (g10_scheme switches, g10_scheme.py:36-40):
  plain_g10          G10_1D unchanged (the control; the job's own arm, g10_cases.py:41)
  abl_jf_exact       G10_1D with jf='exact': the complex-step tangent of the problem (integrators/base.py:155, equations/base.py:25)
  abl_pred_rational  G10_1D with pred='rational' and pred_after_fallback='rational': the rational predictor everywhere, also
                     on the step after a fallback (g10_scheme.py:15-16, rhem3.py:651-653)
Cells: F11_cubic_flux__M1024 at Nt = 32 and F3_sindecay_n0__M512 at Nt = 128 (both rungs of their job-1906277 ladders).
One traced run per (cell, arm) through g10_core._one_arm(case, arm, Nt, trace=True) (g10_core.py:33): the same record as the job's
arm runs (counters, ledger, q_map, passes_per_step_eval, q_per_pass_main = main passes [t_n, k, rate, |D_k|]). No wall protocol:
this is a pass-count ablation, not a timing.
References: read only from HOI_REF_DIR (the job-1906277 work folder's references/), HOI_REF_NOBUILD=1; nothing is built.
Optional --stored-runs W/runs (job 1906277): the control's counters are compared with the stored plain_g10 run at the same Nt
(identity check of the tree), and the stored g7 / g10 values are printed beside the new ones.
Outputs in --out (created; refused if it exists): one JSON per run <cell>__Nt<Nt>__<arm>.json, summary.csv, ref_spec_shim/.
Exit: 0 every run finished; 1 at least one run failed (the rest written); 2 a guard refused.

  python ablation_jf_pred.py --out DIR [--stored-runs W/runs] [--arms a,b] [--cells c1,c2]"""
import os, sys, csv, json, time, argparse, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.join(os.path.dirname(HERE), 'hermes_1d_rerun')
for _p in (HERE, RERUN):
    if _p not in sys.path: sys.path.insert(0, _p)
import hermes_core as CO
import g10_cases as GC
import g10_core as GK
import g10_scheme as G
import g10_refshim as RS

PIN = os.path.join(RERUN, 'pinned', '721cff9d_wt20261103')
CELLS = (('F11_cubic_flux__M1024', 32), ('F3_sindecay_n0__M512', 128))
CONTROL = 'plain_g10'
ABL = {
    'abl_jf_exact': dict(words='ablation B: plain Picard, g10-1d with the exact (complex-step) J.f instead of the FD one',
                         change=dict(jf='exact')),
    'abl_pred_rational': dict(words='ablation A: plain Picard, g10-1d with the rational predictor everywhere (also after a fallback)',
                              change=dict(pred='rational', pred_after_fallback='rational')),
}
ARM_ORDER = (CONTROL,) + tuple(ABL)
CSV_COLS = ('cell', 'Nt', 'arm', 'changed_switches', 'rule_set', 'status', 'q_map', 'q_iter', 'passes_per_step_eval', 'err_T_rel_l2',
            'err_T_rel_linf', 'nsubfb', 'nsteps', 'nnewton', 'n_jv_fd', 'step1_D0', 'step2_D0', 'step1_rates', 'step2_rates',
            'step1_passes', 'step2_passes', 'control_counters_match_stored', 'stored_g10_q_map', 'stored_g10_passes_per_step',
            'stored_g7_q_map', 'stored_g7_passes_per_step', 'wall_s', 'fail')


def echo(*a): print(*a, flush=True)


def inject_arms():
    """the two ablation arms in GC.ARMS (same keys as the job's arms, g10_cases.py:40-45); each = G10_1D + its declared change"""
    if dict(GC.ARMS[CONTROL]['g10']) != dict(G.G10_1D) or GC.ARMS[CONTROL]['opts']:
        raise RuntimeError(f'the control arm {CONTROL} is not G10_1D with no options: {GC.ARMS[CONTROL]}')
    for k, d in ABL.items():
        if k in GC.ARMS: raise RuntimeError(f'arm {k} already in g10_cases.ARMS')
        for s, v in d['change'].items():
            if v not in G.SWITCH_VALUES[s]: raise RuntimeError(f'{k}: switch {s}={v!r} not one of {G.SWITCH_VALUES[s]}')
        GC.ARMS[k] = dict(words=d['words'], g10=dict(G.G10_1D, **d['change']), opts={}, search=False, run=True)


def changed(arm):
    g = GC.ARMS[arm]['g10']
    return {k: g[k] for k in g if g[k] != G.G10_1D.get(k)}


def attempts(qpp):
    """main-pass trace [t_n, k, rate, |D_k|] split into correction attempts where k restarts at 0 (evaluate._q_stats rule)"""
    out, cur = [], []
    for e in qpp or []:
        if int(e[1]) == 0 and cur: out.append(cur); cur = []
        cur.append(e)
    if cur: out.append(cur)
    return out


def stored(stored_runs, cid, arm_dir, Nt):
    if not stored_runs: return None
    p = os.path.join(stored_runs, cid, arm_dir, f'Nt{int(Nt):08d}.json')
    return CO.read_json(p) if os.path.isfile(p) else None


def fmt(x, f='.3g'):
    try: return format(float(x), f)
    except (TypeError, ValueError): return 'null'


def guards():
    bad = []
    import HighOrderIntegration as _H
    pkg = os.path.dirname(os.path.abspath(_H.__file__))
    if not pkg.startswith(os.path.abspath(PIN) + os.sep): bad.append(f'HighOrderIntegration imported from {pkg}, not the pinned {PIN}')
    rd = os.environ.get('HOI_REF_DIR', '')
    if not rd or not os.path.isdir(rd): bad.append(f'HOI_REF_DIR={rd!r} is not a folder (the job-1906277 references/)')
    if os.environ.get('HOI_REF_NOBUILD') != '1': bad.append('HOI_REF_NOBUILD must be 1 (runs never build references)')
    if os.environ.get('HOI_REF_INLINE'): bad.append('HOI_REF_INLINE must be unset')
    bad += RS.pinned_problems(pkg)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--stored-runs', default='')
    ap.add_argument('--arms', default=','.join(ARM_ORDER))
    ap.add_argument('--cells', default=','.join(c for c, _ in CELLS))
    a = ap.parse_args(argv)
    if os.path.exists(a.out): echo(f'REFUSED: --out {a.out} already exists'); return 2
    arms = [x for x in a.arms.split(',') if x]
    want = [x for x in a.cells.split(',') if x]
    if any(x not in ARM_ORDER for x in arms): echo(f'REFUSED: --arms must be among {ARM_ORDER}'); return 2
    if any(x not in dict(CELLS) for x in want): echo(f'REFUSED: --cells must be among {[c for c, _ in CELLS]}'); return 2
    if a.stored_runs and not os.path.isdir(a.stored_runs): echo(f'REFUSED: --stored-runs {a.stored_runs} is not a folder'); return 2
    bad = guards()
    for b in bad: echo('GUARD: ' + b)
    if bad: return 2
    inject_arms()
    cells = {c['case_id']: c for c in GC.all_cells(want)}
    miss = [x for x in want if x not in cells]
    if miss: echo(f'REFUSED: cells not found by g10_cases.all_cells: {miss}'); return 2
    os.makedirs(a.out)
    os.environ[RS.LOG_ENV] = os.path.join(a.out, 'ref_spec_shim', 'uses.jsonl')
    RS.RefSpecShim.install()
    echo(f'ablation_jf_pred: out {a.out}; HOI_REF_DIR {os.environ["HOI_REF_DIR"]}; stored runs {a.stored_runs or "-"}')
    for arm in arms: echo(f'  arm {arm:18s} changed vs G10_1D: {changed(arm) or "none (control)"}; rule_set {G.rule_set(GC.ARMS[arm]["g10"])}')
    rows, nfail = [], 0
    for cid in want:
        Nt = dict(CELLS)[cid]; case = cells[cid]
        s10 = stored(a.stored_runs, cid, GC.arm_dir(CONTROL), Nt); s7 = stored(a.stored_runs, cid, GC.arm_dir(GC.STORED_ARM), Nt)
        for tag, s in (('stored g7 ', s7), ('stored g10', s10)):
            if s is not None:
                echo(f'{cid:24s} Nt={Nt:4d} {tag:18s} q_map={fmt(s.get("q_map"))} passes/step={fmt(s.get("passes_per_step_eval"))} '
                     f'err_l2={fmt(s.get("err_T_rel_l2"), ".3e")} fb={s.get("counters", {}).get("nsubfb")}')
        for arm in arms:
            t0 = time.time(); row = dict(cell=cid, Nt=Nt, arm=arm, changed_switches=json.dumps(changed(arm), sort_keys=True))
            try:
                rec, wall = GK._one_arm(case, arm, Nt, trace=True)
                att = attempts(rec.get('q_per_pass_main'))
                st = [dict(t_n=x[0][0], passes=len(x), D0=x[0][3], rates=[e[2] for e in x], D=[e[3] for e in x]) for x in att[:2]]
                match = None
                if arm == CONTROL and s10 is not None: match = bool(CO.jsafe_back(rec['counters']) == s10.get('counters'))
                rec['ablation'] = dict(script='ablation_jf_pred.py', cell=cid, Nt=Nt, arm=arm, changed_switches=changed(arm),
                                       first_two_attempts=st, control_counters_match_stored=match, wall_advance_s=wall,
                                       note='first_two_attempts: the first two main-step correction attempts after the start (split where k restarts at 0); '
                                            'rate of pass 0 = min(1, carried rate) (g10_core.py:75); D0 = |D_0|, the first correction = the predictor error proxy')
                CO.write_json(os.path.join(a.out, f'{cid}__Nt{Nt}__{arm}.json'), rec)
                c = rec['counters']
                row.update(rule_set=rec.get('rule_set'), status=rec.get('status'), q_map=rec.get('q_map'), q_iter=rec.get('q_iter'),
                           passes_per_step_eval=rec.get('passes_per_step_eval'), err_T_rel_l2=rec.get('err_T_rel_l2'),
                           err_T_rel_linf=rec.get('err_T_rel_linf'), nsubfb=c.get('nsubfb'), nsteps=c.get('nsteps'), nnewton=c.get('nnewton'),
                           n_jv_fd=rec.get('g10_counts', {}).get('n_jv_fd'), control_counters_match_stored=match, wall_s=wall,
                           fail=rec.get('fail') or '')
                for i in (0, 1):
                    if i < len(st):
                        row[f'step{i + 1}_D0'] = st[i]['D0']; row[f'step{i + 1}_passes'] = st[i]['passes']
                        row[f'step{i + 1}_rates'] = ' '.join(fmt(r) for r in st[i]['rates'])
                if rec.get('status') not in ('ok', 'rejected_regime'): nfail += 1
            except Exception as e:
                nfail += 1; row.update(status='exception', fail=f'{type(e).__name__}: {e}')
                CO.write_json(os.path.join(a.out, f'{cid}__Nt{Nt}__{arm}.FAILED.json'), dict(row, traceback=traceback.format_exc()[-3000:]))
            if s10 is not None: row.update(stored_g10_q_map=s10.get('q_map'), stored_g10_passes_per_step=s10.get('passes_per_step_eval'))
            if s7 is not None: row.update(stored_g7_q_map=s7.get('q_map'), stored_g7_passes_per_step=s7.get('passes_per_step_eval'))
            rows.append(row)
            echo(f'{cid:24s} Nt={Nt:4d} {arm:18s} q_map={fmt(row.get("q_map"))} passes/step={fmt(row.get("passes_per_step_eval"))} '
                 f'err_l2={fmt(row.get("err_T_rel_l2"), ".3e")} fb={row.get("nsubfb")} status={row.get("status")} '
                 f'step1 |D0|={fmt(row.get("step1_D0"), ".2e")} rates=[{row.get("step1_rates", "")}] '
                 f'step2 |D0|={fmt(row.get("step2_D0"), ".2e")} rates=[{row.get("step2_rates", "")}]'
                 + (f' control==stored:{row["control_counters_match_stored"]}' if row.get('control_counters_match_stored') is not None else '')
                 + (f' FAIL {row["fail"]}' if row.get('fail') else '') + f' ({time.time() - t0:.0f} s)')
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in CSV_COLS})
    echo(f'summary: {os.path.join(a.out, "summary.csv")}; {len(rows)} run(s), {nfail} failed')
    return 1 if nfail else 0


if __name__ == '__main__':
    sys.exit(main())
