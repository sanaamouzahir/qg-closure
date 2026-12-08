"""make_all.py -- the FULL plotting job (ORCD CPU, env_plots), through nn3d_plots.py (the same code that made the approved
samples).  NOT for the login node.  Writes PNGs + CAPTIONS.md per folder, and the plan / skips / checks as JSON in a
SEPARATE folder (PNG folders hold PNGs and CAPTIONS.md only).  Refuses to write into an existing non-empty --out.

  python -B make_all.py --si-root SI --out OUT --json JSONDIR [--rungs r1] [--nn nn1,nn2,nn3] [--gate FILE] [--dry-run]

Rulings 29 Oct (Sanaa): ONE case per equation family per folder, shown at the END of its run (the latest record).
NN2 (families KH, TGV, SLABp, HOT): the family's FIRST validation point (families.design(fam)['val'][0], the interior
     point at design fractions VAL_FRACTIONS[0] = (0.35, 0.6, 0.45); never trained on), then the second val point if the
     first has no finished run / no eligible record; rung from --rungs (r1).  Record = the LATEST eligible r_*.npz of
     that run: ordered by (t_step, pass k, record number), newest first; eligible = kind three, has_target 1,
     newton_ok 1, ustar + xN present, placeholder 0, 1 <= k <= 6, q_in present (k >= 1: the stored q_in is the net-fed
     value and d_{k-1} exists).  Every newer record passed over is logged with its reasons (plan json + caption); a
     record that is legitimately unplottable (SkipRecord) falls back to the next older eligible record, also logged.
     Runs only when the gate file (Job 1's data_oof.ok.json) exists; otherwise NN2 is skipped and the skip recorded.
NN1 (families KH, TGV, SLAB = SLABp, HEATER; HOT has no case with verified equations): per case with verified
     equations (nn3d_plots.E31_CASES): the middle dt folder (unchanged), its LATEST anchor s_*.npz (largest c0 = latest
     t_n) holding x, craw, s, y, meta; per family the case whose shown t_n is the latest.  A non-finite record
     (SkipRecord) falls back to the next older anchor, logged.
NN3 (same families as NN1): per case the middle M (unchanged), the LATEST step that has a finite target; per family the
     case whose shown t is the latest.  ONE PNG per case (scalar inputs only).
--dry-run: the selection and the plan only (scalars / meta read, nothing rendered)."""
import argparse
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn3d_plots as P  # noqa: E402
import numpy as np  # noqa: E402

NN2_ROOT = '/orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_base'
NN1_ROOT = '/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026/nn1'
NN1_MODEL = '/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026/models/nn1/manifest.json'
EST = os.path.join(os.path.expanduser('~'), 'Stable_implicit_ML_augmented_time_integration_scheme', 'experiments', 'S5_3d',
                   'warm_start_and_learned_estimate', 'run_20261025')
NN2_FAMILIES = ('KH', 'TGV', 'SLABp', 'HOT')
E31_FAMILIES = (('KH', 'KH'), ('TGV', 'TGV'), ('SLAB', 'SLABp'), ('HOT', 'HOT'), ('HEATER', 'HEATER'))  # (E31 family, label);
# HOT: no E31 case with verified equations (HOT_64 has none) -> a logged family skip; HEATER fills the 4th slot
RULE_NN2 = ('the first validation point of the family (design fractions 0.35, 0.6, 0.45; else the second val point), '
            'rung %s, the latest eligible record of the run')
RULE_E31 = ('the family\'s case whose latest record is the latest in time; %s')


def scalars(p):
    with np.load(p, allow_pickle=False) as z:
        sc = json.loads(str(z['_scalars']))
        sc['_files'] = list(z.files)
    return sc


def _num(p):
    m = re.search(r'_(\d+)\.npz$', os.path.basename(p))
    return int(m.group(1)) if m else -1


def nn2_ineligible(sc):
    """[] when the record is eligible, else the failed conditions (logged)"""
    bad = []
    if sc.get('kind', 'three') != 'three':
        bad.append('kind %s' % sc.get('kind'))
    if int(sc.get('placeholder', 1)) != 0:
        bad.append('placeholder')
    if int(sc.get('has_target', 0)) != 1:
        bad.append('no target')
    if float(sc.get('newton_ok', 0.0)) != 1.0:
        bad.append('newton_ok 0')
    for key in ('ustar', 'xN'):
        if key not in sc['_files']:
            bad.append('no %s' % key)
    k = int(sc.get('k', -1))
    if not 1 <= k <= 6:
        bad.append('pass k = %d outside 1..6' % k)
    if sc.get('q_in') is None:
        bad.append('no q_in')
    return bad


def nn2_latest(d):
    """(eligible records newest first [(path, scalars)], passed-over newer records [dict], n_records) of one run;
    newest = largest (t_step, k, record number)"""
    rows = [(p, scalars(p)) for p in glob.glob(os.path.join(d, 'r_*.npz'))]
    rows.sort(key=lambda r: (float(r[1].get('t_step', -1.0)), int(r[1].get('k', -1)), _num(r[0])), reverse=True)
    ok, passed = [], []
    for p, sc in rows:
        bad = nn2_ineligible(sc)
        if bad:
            if not ok:                                   # only the records NEWER than the first eligible one
                passed.append(dict(record=os.path.basename(p), t_step=sc.get('t_step'), k=sc.get('k'), reasons=bad))
        else:
            ok.append((p, sc))
    return ok, passed, len(rows)


def nn2_point_order(FA, fam):
    return [FA.point_id(fam, p) for p, _ in FA.design(fam)['val']]


def nn1_latest(cd):
    """(dt folder, eligible anchors newest first [(path, meta)], dt folder names, incomplete anchors) of one NN1 case
    dir"""
    dirs = sorted(glob.glob(os.path.join(cd, 'dt*')),
                  key=lambda x: float(os.path.basename(x)[2:].replace('p', '.').replace('m', '-')))
    if not dirs:
        return None, [], [], []
    d = dirs[len(dirs) // 2]
    rows, incomplete = [], []
    for p in glob.glob(os.path.join(d, 's_*.npz')):
        with np.load(p, allow_pickle=False) as z:
            if not all(k in z.files for k in ('x', 'craw', 's', 'y', 'meta')):
                incomplete.append(os.path.basename(p))
                continue
            rows.append((p, json.loads(str(z['meta']))))
    rows.sort(key=lambda r: (int(r[1]['c0']), _num(r[0])), reverse=True)
    return d, rows, [os.path.basename(x) for x in dirs], sorted(incomplete)


def nn1_tn(case, meta):
    cs = P.E31_CASES[case]
    return cs['t0'] + (int(meta['c0']) + 2 * int(meta['M'])) * cs['h']     # as plot_nn1 (nnj.history)


def nn3_latest_t(f):
    d = json.load(open(f))
    ts = [r['t'] for r in d['rows'] if r.get('y') is not None and all(math.isfinite(v) for v in r['feats'])
          and math.isfinite(r['y'])]
    return (max(ts) if ts else None), d


def _guard_out(out):
    if os.path.isdir(out) and os.listdir(out):
        raise SystemExit('REFUSED: --out %s exists and is not empty (nothing old is overwritten)' % out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--si-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--json', required=True)
    ap.add_argument('--rungs', default='r1')
    ap.add_argument('--nn', default='nn1,nn2,nn3')
    ap.add_argument('--gate', default=None)
    ap.add_argument('--est', default=EST)
    ap.add_argument('--nn2-root', default=NN2_ROOT)
    ap.add_argument('--nn1-root', default=NN1_ROOT)
    ap.add_argument('--nn1-model', default=NN1_MODEL)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--ignore-gate', action='store_true', help='dry run only: select NN2 on the finished Job 1 runs')
    a = ap.parse_args()
    if a.ignore_gate and not a.dry_run:
        raise SystemExit('REFUSED: --ignore-gate is a dry-run switch only (the real job keeps the strict gate)')
    if not a.dry_run:
        _guard_out(a.out)
    P._si(a.si_root)
    from ml3d.g7 import families as FA
    plan = dict(nn2=[], nn1=[], nn3=[], skipped=[])
    caps = dict(nn1=[], nn2=[], nn3=[])
    nns = a.nn.split(',')
    if 'nn2' in nns:
        if not a.ignore_gate and not (a.gate and os.path.isfile(a.gate)):
            plan['skipped'].append(dict(net='nn2', reason='gate file missing: %s' % a.gate))
        else:
            for rung in a.rungs.split(','):
                for fam in NN2_FAMILIES:
                    done, tried = False, []
                    for pid in nn2_point_order(FA, fam):
                        d = os.path.join(a.nn2_root, 'val', pid, rung)
                        if not os.path.exists(os.path.join(d, 'meta.json')):
                            tried.append(dict(point=pid, reason='run not finished'))
                            continue
                        ok, passed, n_rec = nn2_latest(d)
                        if not ok:
                            tried.append(dict(point=pid, reason='no eligible record', n_records=n_rec,
                                              passed_over=passed))
                            continue
                        for i, (rec, sc) in enumerate(ok):
                            sel = dict(family=fam, point=pid, split='val', rung=rung, record=rec,
                                       t_step=sc.get('t_step'), k=sc.get('k'), n_records=n_rec, passed_over=passed,
                                       rule=RULE_NN2 % rung, points_tried=tried)
                            if a.dry_run:
                                break
                            try:
                                c = P.plot_nn2(a.si_root, rec, os.path.join(d, 'meta.json'), pid, 'val',
                                               os.path.join(a.out, 'NN2'))
                            except P.SkipRecord as e:      # legitimately unplottable: logged, the next older record
                                print('SKIP nn2 %s %s %s: %s' % (fam, pid, os.path.basename(rec), e), flush=True)
                                passed.append(dict(record=os.path.basename(rec), t_step=sc.get('t_step'),
                                                   k=sc.get('k'), reasons=['unplottable: %s' % e]))
                                continue
                            c.update(rung=rung, selection=sel)
                            caps['nn2'].append(c)
                            break
                        else:
                            tried.append(dict(point=pid, reason='every eligible record unplottable',
                                              passed_over=passed))
                            continue
                        plan['nn2'].append(sel)
                        done = True
                        break
                    if not done:
                        plan['skipped'].append(dict(net='nn2', family=fam, rung=rung, reason='no plottable val point',
                                                    tried=tried))
    if 'nn1' in nns:
        cands = {}
        for cd in sorted(glob.glob(os.path.join(a.nn1_root, '*', '*'))):
            case = os.path.basename(cd)
            if case not in P.E31_CASES:
                plan['skipped'].append(dict(net='nn1', case=case, reason='no verified case equations'))
                continue
            d, rows, dts, incomplete = nn1_latest(cd)
            if incomplete:
                plan['skipped'].append(dict(net='nn1', case=case, reason='anchors without x/craw/s/y/meta',
                                            records=incomplete))
            if not rows:
                plan['skipped'].append(dict(net='nn1', case=case, reason='no complete record in %s' % d))
                continue
            cands.setdefault(P.E31_CASES[case]['family'], []).append(
                (nn1_tn(case, rows[0][1]), case, d, rows, dts))
        for fam, label in E31_FAMILIES:
            lst = sorted(cands.get(fam, []), key=lambda r: (-r[0], r[1]))
            if not lst:
                plan['skipped'].append(dict(net='nn1', family=label, reason='no case of this family with verified '
                                                                             'equations and records'))
                continue
            tn, case, d, rows, dts = lst[0]
            others = [dict(case=r[1], t_n=r[0]) for r in lst[1:]]
            passed = []
            for rec, meta in rows:
                sel = dict(family=label, case=case, record=rec, dt_folder=os.path.basename(d), dt_folders=dts,
                           c0=int(meta['c0']), t_n=nn1_tn(case, meta), n_anchors=len(rows), passed_over=passed,
                           other_cases=others, rule=RULE_E31 % 'the middle dt folder, its latest anchor')
                if a.dry_run:
                    break
                try:
                    c = P.plot_nn1(a.si_root, rec, a.nn1_model if os.path.exists(a.nn1_model) else None, case,
                                   os.path.join(a.out, 'NN1'))
                except P.SkipRecord as e:
                    print('SKIP nn1 %s %s: %s' % (case, os.path.basename(rec), e), flush=True)
                    passed.append(dict(record=os.path.basename(rec), c0=int(meta['c0']), reasons=[str(e)]))
                    continue
                c.update(selection=sel)
                caps['nn1'].append(c)
                break
            else:
                plan['skipped'].append(dict(net='nn1', family=label, case=case, reason='every anchor unplottable',
                                            passed_over=passed))
                continue
            plan['nn1'].append(sel)
    if 'nn3' in nns:
        files = sorted(glob.glob(os.path.join(a.est, 'json', 'estimate_data', '*_M*.json')))
        by = {}
        for f in files:
            if f.endswith('.error.json'):
                continue
            case = os.path.basename(f).split('_M')[0]
            by.setdefault(case, []).append((float(json.load(open(f))['M']), f))
        cands = {}
        for case, lst in sorted(by.items()):
            if case not in P.E31_CASES:
                plan['skipped'].append(dict(net='nn3', case=case, reason='no verified case equations'))
                continue
            lst.sort()
            M, f = lst[(len(lst) - 1) // 2]
            t_last, d = nn3_latest_t(f)
            if t_last is None:
                plan['skipped'].append(dict(net='nn3', case=case, M=M, reason='no step with a finite target'))
                continue
            cands.setdefault(P.E31_CASES[case]['family'], []).append((t_last, case, M, f))
        for fam, label in E31_FAMILIES:
            lst = sorted(cands.get(fam, []), key=lambda r: (-r[0], r[1]))
            if not lst:
                plan['skipped'].append(dict(net='nn3', family=label, reason='no case of this family with verified '
                                                                             'equations and estimate data'))
                continue
            t_last, case, M, f = lst[0]
            sel = dict(family=label, case=case, M=M, file=f, t_shown=t_last,
                       other_cases=[dict(case=r[1], t_last=r[0]) for r in lst[1:]],
                       rule=RULE_E31 % 'the middle M, its latest step with a finite target')
            plan['nn3'].append(sel)
            if not a.dry_run:
                c = P.plot_nn3(f, os.path.join(a.est, 'json', 'learned_estimate', 'a_priori.json'),
                               os.path.join(a.est, 'models', 'learned_estimate', 'manifest.json'), case,
                               os.path.join(a.out, 'NN3'))
                c.update(selection=sel)
                caps['nn3'].append(c)
    for k, sub in (('nn1', 'NN1'), ('nn2', 'NN2'), ('nn3', 'NN3')):
        if caps[k]:
            P.write_captions(os.path.join(a.out, sub), caps[k])
    os.makedirs(a.json, exist_ok=True)
    with open(os.path.join(a.json, 'plan%s.json' % ('_dry' if a.dry_run else '')), 'w') as fh:
        json.dump(dict(plan=plan, checks=[dict(names=c['names'], checks=c.get('checks')) for c in caps['nn2']]), fh,
                  indent=1, default=str)
    print('plan: nn2 %d, nn1 %d, nn3 %d, skipped %d%s' % (len(plan['nn2']), len(plan['nn1']), len(plan['nn3']),
                                                           len(plan['skipped']), ' (DRY RUN)' if a.dry_run else ''))
    for k in ('nn2', 'nn1', 'nn3'):
        for s in plan[k]:
            print('  %s %-6s %s  %s' % (k, s['family'], s.get('point') or s.get('case'),
                                        os.path.basename(s.get('record') or s.get('file'))), flush=True)


if __name__ == '__main__':
    main()
